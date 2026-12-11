"""Dependency-driven completion of component parameters and graph prototypes."""

from __future__ import annotations

from dataclasses import dataclass
from pydantic import BaseModel
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import jax.tree as jt

from feedbax.component_registry import (
    ComponentRegistry,
    format_missing_interior_message,
    required_interior_domain,
)
from feedbax.component_registry.declarations import (
    DeclaredComponent,
    InputPrototypeParameter,
    MissingPrototypeInput,
    split_lowering_metadata,
)
from feedbax._recent import Recent
from feedbax.contracts.identity import content_key
from feedbax.contracts.acausal import AcausalGraphSpec
from feedbax.contracts.acausal_interface import (
    SourcePayload,
    derive_acausal_interface,
    is_acausal_type,
    normalize_acausal_interfaces_for_graph,
)
from feedbax.contracts.domain import CAUSAL_DOMAIN_ID
from feedbax.contracts.graph import ComponentSpec, GraphSpec
from feedbax.contracts.model_delay import ModelDelayCarry
from feedbax.runtime.delay import DelayLayout
from feedbax.runtime.prototypes import zeros_prototype
from feedbax.compiler.prototypes import (
    DerivedDimensionConflict,
    DerivedDimensionError,
    STATEFUL_PROTOTYPE_TYPES,
    array_proto_from_shape,
    explicit_proto,
    shape_from_proto,
    subgraph_input_prototypes,
    validate_or_add_input_shape,
)
from feedbax.builtins.runtime.graph_channel_adapters import materialize_additive_channel_adapters


class ParameterResolutionError(ValueError):
    """A parameter or prototype constraint failure at one authored node."""

    def __init__(self, authored_path: str, cause: Exception):
        super().__init__(str(cause))
        self.authored_path = authored_path
        self.cause = cause


class ParameterResolutionErrors(ParameterResolutionError):
    """Every authored node whose parameters failed; it reads as the first where one failure is expected."""

    def __init__(self, errors: tuple[ParameterResolutionError, ...]):
        super().__init__(errors[0].authored_path, errors[0].cause)
        self.errors = errors


@dataclass(frozen=True)
class GraphParameterResolution:
    graph: GraphSpec
    node_inputs: dict[tuple[str, str], Any]
    node_outputs: dict[tuple[str, str], Any]
    errors: tuple[ParameterResolutionError, ...]
    subgraphs: dict[str, GraphParameterResolution]
    node_configs: dict[str, BaseModel]
    delay_layouts: dict[tuple[str, str], DelayLayout]

    def __post_init__(self) -> None:
        """A resolution is shared by later calls, so its errors keep what failed and not the frames of the call that
        found it, whose locals would otherwise live as long as the resolution is kept."""
        for error in self.errors:
            _drop_frames(error)

    @property
    def graph_outputs(self) -> dict[str, Any]:
        return {
            port: self.node_outputs[tuple(binding)]
            for port, binding in self.graph.output_bindings.items()
            if tuple(binding) in self.node_outputs
        }


def _declaration(
    type_id: str, registry: ComponentRegistry, declarations: dict[str, DeclaredComponent | None],
) -> DeclaredComponent | None:
    if type_id not in declarations:
        declarations[type_id] = registry.get(type_id)
    return declarations[type_id]


def resolve_component_node(
    node: ComponentSpec, registry: ComponentRegistry, *, declarations: dict[str, DeclaredComponent | None] | None = None,
) -> ComponentSpec:
    declarations = {} if declarations is None else declarations
    declaration = _declaration(node.type, registry, declarations)
    if registry.should_resolve_component_spec(node.type, revision=node.revision):
        params, lowering_metadata = split_lowering_metadata(node.type, node.params, declaration)
        resolution = registry.resolve_component_spec(
            node.type,
            params,
            revision=node.revision,
            complete_params=False,
        )
        return node.model_copy(
            update={
                "type": resolution.type_id,
                "params": {**resolution.params, **lowering_metadata},
                "revision": resolution.revision,
            }
        )
    if declaration is None:
        raise ValueError(
            f"Unregistered component type {node.type!r}. "
            f"Known component types: {registry.names()!r}"
        )
    return node


def _complete_component_node(
    node_name: str,
    node: ComponentSpec,
    declarations: Mapping[str, DeclaredComponent | None],
) -> tuple[ComponentSpec, BaseModel | None]:
    from feedbax.compiler.serialization import (
        _split_lowering_metadata,
        _validate_dynamic_component_ports,
    )

    if (meta := declarations[node.type]) is None:
        return node, None
    params, lowering_metadata = _split_lowering_metadata(node, meta)
    if meta.is_composite:
        return node.model_copy(update={"params": lowering_metadata}), None
    context = {
        key: value for key, value in params.items() if key in meta.params.build_context_fields
    }
    config = meta.params.require(
        {key: value for key, value in params.items() if key not in context}
    )
    effective = config.model_dump(mode="json")
    params = {**effective, **context}
    inputs, outputs = _validate_dynamic_component_ports(
        node_name,
        node.type,
        params,
        node.input_ports,
        node.output_ports,
        declaration=meta,
    )
    return node.model_copy(
        update={
            "params": {**params, **lowering_metadata},
            "input_ports": list(inputs),
            "output_ports": list(outputs),
        }
    ), config


def _prototype_signature(proto: Any) -> Any:
    leaves, structure = jt.flatten(proto)
    return structure, tuple(
        (getattr(leaf, "shape", None), getattr(leaf, "dtype", None)) for leaf in leaves
    )


def _prototype_key(prototypes: Mapping[tuple[str, str], Any]) -> Any:
    """What resolution reads of prototypes: the shapes and dtypes of array leaves, and other leaves' values."""
    leaves, structure = jt.flatten(dict(prototypes))
    return structure, tuple(
        (leaf.shape, leaf.dtype) if hasattr(leaf, "shape") else (type(leaf), leaf) for leaf in leaves
    )


class _Completion:
    def __init__(
        self,
        graph: GraphSpec,
        registry: ComponentRegistry,
        path: str,
        identities_resolved: bool,
        driven_boundary_ports: frozenset[str] = frozenset(),
        external_boundary_ports: frozenset[str] | None = None,
    ):
        self.path = path
        self.graph = normalize_acausal_interfaces_for_graph(graph)
        self.driven_inputs = {(wire.target_node, wire.target_port) for wire in self.graph.wires} | {
            tuple(binding)
            for port, binding in self.graph.input_bindings.items()
            if port in driven_boundary_ports
        }
        self.external_inputs = {
            tuple(binding)
            for port, binding in self.graph.input_bindings.items()
            if external_boundary_ports is None or port in external_boundary_ports
        }
        self.connected_inputs = self.driven_inputs | self.external_inputs
        self.nodes: dict[str, ComponentSpec] = {}
        self.metadata: dict[str, DeclaredComponent | None] = {}
        self.prototype_parameters: dict[str, InputPrototypeParameter] = {}
        self.completed: dict[str, ComponentSpec] = {}
        self.configs: dict[str, BaseModel] = {}
        self.inputs: dict[tuple[str, str], Any] = {}
        self.outputs: dict[tuple[str, str], Any] = {}
        self.published: set[str] = set()
        self.deferred: dict[str, ValueError] = {}
        self.children: dict[str, _Completion] = {}
        self.acausal_payloads: dict[str, dict[str, SourcePayload]] = {}
        self.errors: dict[str, ParameterResolutionError] = {}
        self.wires_from: dict[tuple[str, str], list[int]] = {}
        for index, wire in enumerate(self.graph.wires):
            self.wires_from.setdefault((wire.source_node, wire.source_port), []).append(index)
        self.initialized_wires = [
            (index, wire) for index, wire in enumerate(self.graph.wires) if wire.recurrent_initializer is not None
        ]
        self.fixed_initials: dict[int, Any] = {}
        self.fresh_outputs: list[tuple[str, str]] = []
        for name, node in self.graph.nodes.items():
            try:
                self.nodes[name] = (
                    node if identities_resolved else resolve_component_node(node, registry, declarations=self.metadata)
                )
            except (KeyError, TypeError, ValueError) as exc:
                self.fail(name, exc)
                self.nodes[name] = node
                continue
            type_id = self.nodes[name].type
            meta = _declaration(type_id, registry, self.metadata)
            if meta is not None and meta.compiler.input_prototype_parameter is not None:
                self.prototype_parameters[name] = meta.compiler.input_prototype_parameter
        for index, rule in enumerate(self.graph.derived_dimensions):
            node = self.nodes.get(rule.node)
            if node is None:
                reason = f"targets missing node {rule.node!r}"
            elif rule.source != "input_port":
                reason = f"uses unsupported source {rule.source!r}"
            elif rule.port not in node.input_ports:
                reason = f"targets missing input port {rule.node}.{rule.port}"
            else:
                continue
            self.errors.setdefault(
                rule.node,
                ParameterResolutionError(
                    f"{path}/derived_dimensions/{index}",
                    DerivedDimensionError(f"Derived dimension rule {index} {reason}", rule=rule),
                ),
            )
        for name, subgraph in (self.graph.subgraphs or {}).items():
            if isinstance(subgraph, GraphSpec):
                self.children[name] = _Completion(
                    subgraph,
                    registry,
                    f"{path}/subgraphs/{_token(name)}",
                    identities_resolved,
                    frozenset(
                        port
                        for port in subgraph.input_bindings
                        if (name, port) in self.driven_inputs
                    ),
                    external_boundary_ports=frozenset(
                        port
                        for port in subgraph.input_bindings
                        if (name, port) in self.external_inputs
                    ),
                )
            elif isinstance(subgraph, AcausalGraphSpec) and name in self.nodes:
                self.acausal_payloads[name] = derive_acausal_interface(subgraph).input_payloads
        self.dirty: set[str] = set(self.nodes)
        """Nodes whose visit may change something: those whose inputs were put, or whose subgraph changed, since their
        last visit. A visit to any other node repeats its last visit's outcome, which reads only the node's own inputs,
        completion and subgraph."""

    def fail(self, name: str, cause: Exception) -> None:
        self.errors[name] = (
            cause
            if isinstance(cause, ParameterResolutionError)
            else ParameterResolutionError(f"{self.path}/nodes/{_token(name)}", cause)
        )

    def put_input(self, key: tuple[str, str], proto: Any) -> bool:
        node, port = key
        payload = self.acausal_payloads.get(node, {}).get(port)
        if payload is not None:
            dims = shape_from_proto(proto)
            shape = tuple(dims) if dims is not None else None
            payload.validate_shape(f"{node}.{port}", shape)
        if key in self.inputs:
            existing = self.inputs[key]
            if existing is not proto and _prototype_signature(existing) != _prototype_signature(proto):
                old_shape, new_shape = shape_from_proto(existing), shape_from_proto(proto)
                kind = "shape" if old_shape != new_shape else "dtype"
                raise ValueError(
                    f"Graph wiring {kind} mismatch at {key[0]}.{key[1]}: "
                    f"existing prototype {existing!r}, source provides {proto!r}"
                )
            return False
        if node in self.completed and (rule := self.prototype_parameters.get(node)) is not None:
            if port == rule.port:
                rule.resolve(self.completed[node].params, proto)
        self.inputs[key] = proto
        self.dirty.add(node)
        return True

    def seed(self, external: Mapping[tuple[str, str], Any]) -> bool:
        changed = False
        for key, proto in external.items():
            if key[0] != "__graph__":
                try:
                    changed = self.put_input(key, proto) or changed
                except ValueError as exc:
                    self.fail(key[0], exc)
        for port, binding in self.graph.input_bindings.items():
            proto = external.get(("__graph__", port))
            if proto is not None:
                try:
                    changed = self.put_input(tuple(binding), proto) or changed
                except ValueError as exc:
                    self.fail(binding[0], exc)
        for index, wire in self.initialized_wires:
            proto = self.initial_prototype(index, wire.recurrent_initializer, external)
            if proto is not None:
                try:
                    changed = self.put_input((wire.target_node, wire.target_port), proto) or changed
                except ValueError as exc:
                    self.fail(wire.target_node, exc)
        return changed

    def initial_prototype(
        self, index: int, initial: Mapping[str, Any], external: Mapping[tuple[str, str], Any],
    ) -> Any:
        kind = initial.get("kind")
        if kind == "graph-input":
            return external.get(("__graph__", initial.get("source")))
        if kind == "node-output":
            return self.outputs.get((initial.get("source_node"), initial.get("source_port")))
        if kind == "zeros":
            reset = initial.get("reset_output") or initial.get("reset_evaluate")
            if initial.get("shape") is None and reset is not None:
                return self.outputs.get((reset["component"], reset["port"]))
        elif kind != "constant" or "value" not in initial:
            return None
        if index not in self.fixed_initials:
            self.fixed_initials[index] = (
                array_proto_from_shape(initial.get("shape"), dtype=initial.get("dtype"))
                if kind == "zeros"
                else jnp.zeros_like(jnp.asarray(initial["value"], dtype=initial.get("dtype")))
            )
        return self.fixed_initials[index]

    def dimensions(self, name: str) -> list[tuple[Any, int]] | None:
        result = []
        for index, rule in enumerate(self.graph.derived_dimensions):
            if rule.node != name:
                continue
            shape = shape_from_proto(self.inputs.get((name, rule.port)))
            if shape is None:
                return None
            axis = rule.axis if rule.axis >= 0 else len(shape) + rule.axis
            if not 0 <= axis < len(shape) or shape[axis] <= 0:
                raise DerivedDimensionError(
                    f"Derived dimension rule {index} for {name}.{rule.param} axis {rule.axis} "
                    f"cannot select a positive dimension from shape {shape!r}",
                    rule=rule,
                )
            result.append((rule, int(shape[axis])))
        return result

    def complete(self, name: str) -> bool:
        if name in self.completed:
            node = self.completed[name]
            if node.type in STATEFUL_PROTOTYPE_TYPES and (name, "input") in self.inputs:
                validate_or_add_input_shape(
                    node.params,
                    self.inputs[(name, "input")],
                    node_name=name,
                    node_type=node.type,
                )
            return False
        node = self.nodes[name]
        dimensions = self.dimensions(name)
        if dimensions is None:
            return False
        params = dict(node.params)
        for rule, derived in dimensions:
            if rule.param in params and params[rule.param] is None:
                raise DerivedDimensionConflict(
                    f"Derived dimension conflict for {name}.{rule.param}: declared null but derived {derived}; "
                    "omit the parameter when using derived_dimensions",
                    rule=rule,
                    declared=None,
                    derived=derived,
                )
            if rule.param not in params:
                params[rule.param] = derived
        prototype_parameter = self.prototype_parameters.get(name)
        connected_prototype = None
        if prototype_parameter is not None:
            key = (name, prototype_parameter.port)
            connected_prototype = self.inputs.get(key)
            if (
                connected_prototype is None
                and key in self.driven_inputs
                and params.get(prototype_parameter.parameter) is None
            ):
                return False

        prototype = None
        if node.type in STATEFUL_PROTOTYPE_TYPES:
            prototype = self.inputs.get((name, "input"))
            if prototype is None:
                prototype = explicit_proto(params, node_name=name, node_type=node.type)
            if prototype is None:
                return False
            params = validate_or_add_input_shape(
                params, prototype, node_name=name, node_type=node.type
            )
        final, config = _complete_component_node(
            name,
            node.model_copy(update={"params": params}),
            self.metadata,
        )
        for rule, derived in dimensions:
            declared = final.params.get(rule.param)
            if isinstance(declared, bool) or not isinstance(declared, int) or declared != derived:
                raise DerivedDimensionConflict(
                    f"Derived dimension conflict for {name}.{rule.param}: "
                    + (
                        f"declared {node.params[rule.param]!r}, "
                        if rule.param in node.params
                        else ""
                    )
                    + f"finalized {declared!r} "
                    f"but derived {derived} from {name}.{rule.port}; omit conflicting authored values "
                    "or correct the parameter normalizer",
                    rule=rule,
                    declared=declared,
                    derived=derived,
                )
        if prototype is not None:
            validate_or_add_input_shape(
                final.params, prototype, node_name=name, node_type=node.type
            )
        if prototype_parameter is not None:
            value = prototype_parameter.resolve(final.params, connected_prototype)
            final = final.model_copy(
                update={"params": {**final.params, prototype_parameter.parameter: value}}
            )
        if config is not None:
            if prototype_parameter is not None:
                config = config.model_copy(update={prototype_parameter.parameter: value})
            self.configs[name] = config
        self.completed[name] = final
        return True

    def publish(self, name: str) -> bool:
        if name in self.published or name not in self.completed:
            return False
        node = self.completed[name]
        domain = required_interior_domain(node.type, self.metadata)
        if domain is not None and name not in (self.graph.subgraphs or {}):
            if node.type == "feedbax.Network":
                raise ValueError(
                    f"Network node {name!r} requires a subgraph; no subgraph was provided. "
                    "Open it in Studio to generate the internal architecture, then save again."
                )
            raise ValueError(
                format_missing_interior_message(
                    node_name=name,
                    node_type=node.type,
                    domain_id=domain,
                )
            )
        if node.type in STATEFUL_PROTOTYPE_TYPES and (name, "input") in self.inputs:
            validate_or_add_input_shape(
                node.params,
                self.inputs[(name, "input")],
                node_name=name,
                node_type=node.type,
            )
        if name in self.children:
            outputs = self.children[name].graph_outputs()
        elif domain not in (None, CAUSAL_DOMAIN_ID):
            subgraph = (self.graph.subgraphs or {}).get(name)
            if isinstance(subgraph, AcausalGraphSpec) and subgraph.physical_domain == "planar_multibody":
                outputs = {
                    sensor.params.get("port_name", "y"): zeros_prototype((2,))
                    for sensor in subgraph.nodes.values()
                    if is_acausal_type(sensor.type, "SensorOutput")
                    and sensor.params.get("quantity", "position") in {"position", "velocity"}
                }
                outputs.update({
                    port: zeros_prototype(()) for port in node.output_ports if port not in outputs
                })
            else:
                outputs = {port: zeros_prototype(()) for port in node.output_ports}
        else:
            fn = meta.output_prototype_fn if (meta := self.metadata.get(node.type)) is not None else None
            if fn is None:
                if any(wire.source_node == name for wire in self.graph.wires):
                    raise ValueError(
                        f"Node {name!r} of component type {node.type!r} has no registered output prototype rule"
                    )
                self.published.add(name)
                return False
            inputs = {
                port: self.inputs[(name, port)]
                for port in node.input_ports
                if (name, port) in self.inputs
            }
            meta = self.metadata[node.type]
            if meta is not None and meta.compiler.prototype_depends_on_connected_inputs:
                pending_ports = [
                    port
                    for port in node.input_ports
                    if (name, port) in self.connected_inputs and port not in inputs
                ]
                if pending_ports:
                    self.deferred[name] = MissingPrototypeInput(
                        f"{node.type} node {name!r} needs prototypes for connected "
                        f"input ports {pending_ports!r}"
                    )
                    return False
            from feedbax.compiler.serialization import _materialize_component_param_value

            params = _materialize_component_param_value(node.params, declarations={}, path=())
            try:
                outputs = fn(params, inputs)
            except MissingPrototypeInput as exc:
                self.deferred[name] = ValueError(f"{node.type} node {name!r}: {exc}")
                return False
            if not isinstance(outputs, Mapping):
                raise TypeError(f"Output prototype rule for {node.type!r} must return a mapping")
        changed = False
        for port, proto in outputs.items():
            key = (name, port)
            if key not in self.outputs:
                self.outputs[key] = proto
                self.fresh_outputs.append(key)
                changed = True
            elif _prototype_signature(self.outputs[key]) != _prototype_signature(proto):
                raise ValueError(f"Output prototype changed after completion at {name}.{port}")
        if name not in self.children or all(port in outputs for port in node.output_ports):
            self.published.add(name)
        return changed

    def advance(self, external: Mapping[tuple[str, str], Any]) -> bool:
        """One round: seed, visit the dirty nodes in sorted order, then carry the round's new outputs along their wires
        in wire order. Its outcome is that of visiting every node and every wire."""
        changed = self.seed(external)
        visiting, self.dirty = self.dirty, set()
        for name in sorted(visiting):
            if name in self.errors:
                continue
            try:
                changed = self.complete(name) or changed
                if name in self.children:
                    child = self.children[name]
                    if child.advance(subgraph_input_prototypes(name, child.graph, self.inputs)):
                        self.dirty.add(name)
                        changed = True
                changed = self.publish(name) or changed
            except (KeyError, TypeError, ValueError) as exc:
                self.fail(name, exc)
        fresh, self.fresh_outputs = self.fresh_outputs, []
        for index in sorted(index for key in fresh for index in self.wires_from.get(key, ())):
            wire = self.graph.wires[index]
            if wire.target_node not in self.errors:
                try:
                    proto = self.outputs[wire.source_node, wire.source_port]
                    changed = self.put_input((wire.target_node, wire.target_port), proto) or changed
                except ValueError as exc:
                    self.fail(wire.target_node, exc)
        return changed

    def graph_outputs(self) -> dict[str, Any]:
        return {
            port: self.outputs[tuple(binding)]
            for port, binding in self.graph.output_bindings.items()
            if tuple(binding) in self.outputs
        }

    def finish(self) -> GraphParameterResolution:
        subgraphs = dict(self.graph.subgraphs or {})
        errors = list(self.errors.values())
        children = {name: child.finish() for name, child in self.children.items()}
        for name, child in children.items():
            subgraphs[name] = child.graph
            errors.extend(child.errors)
        for name, node in self.nodes.items():
            if name in self.errors:
                continue
            if name in self.completed:
                meta = self.metadata[node.type]
                ports = meta.compiler.build_output_prototypes.values() if meta else ()
                missing = next((port for port in ports if (name, port) not in self.outputs), None)
                if missing is not None:
                    cause = self.deferred.get(name) or ValueError(
                        f"{node.type} node {name!r} requires a resolved output "
                        f"prototype for port {missing!r}"
                    )
                    errors.append(
                        ParameterResolutionError(f"{self.path}/nodes/{_token(name)}", cause)
                    )
                continue
            for wire in self.graph.wires:
                if wire.target_node == name and wire.source_node in self.deferred:
                    errors.append(
                        ParameterResolutionError(
                            f"{self.path}/nodes/{_token(wire.source_node)}",
                            self.deferred[wire.source_node],
                        )
                    )
            rule = next(
                (
                    rule
                    for rule in self.graph.derived_dimensions
                    if rule.node == name
                    and shape_from_proto(self.inputs.get((name, rule.port))) is None
                ),
                None,
            )
            if rule is not None:
                cause = DerivedDimensionError(
                    f"Derived dimension for {name}.{rule.param} could not resolve a prototype "
                    f"for input port {rule.port!r}",
                    rule=rule,
                )
            else:
                prototype_parameter = self.prototype_parameters.get(name)
                port = prototype_parameter.port if prototype_parameter is not None else "input"
                parameter = (
                    prototype_parameter.parameter
                    if prototype_parameter is not None
                    else "input_shape"
                )
                cause = ValueError(
                    f"{node.type} node {name!r} port {port!r} requires an input prototype. "
                    f"Connect a completed source or provide {parameter}."
                )
            errors.append(ParameterResolutionError(f"{self.path}/nodes/{_token(name)}", cause))
        delay_layouts = {}
        for index, wire in enumerate(self.graph.wires):
            initializer = wire.recurrent_initializer or {}
            if "model_delay_id" not in initializer:
                continue
            try:
                delay = ModelDelayCarry.model_validate(initializer)
                source = self.outputs.get((wire.source_node, wire.source_port))
                if source is None and delay.reset_value is not None:
                    raise ValueError("A Delay Initial from a Task variable needs a known delayed signal shape.")
                layout = DelayLayout.from_prototype(source, delay.steps)
                if end := delay.reset_output or delay.reset_evaluate:
                    reset = self.outputs.get((end.component, end.port))
                    if _prototype_signature(reset) != _prototype_signature(source):
                        raise ValueError("Delay Initial does not fit the resolved signal layout.")
                elif delay.reset_value is None:
                    layout.validate_initial(delay.initial)
            except (TypeError, ValueError) as error:
                errors.append(ParameterResolutionError(f"{self.path}/wires/{index}/recurrent_initializer", error))
            else:
                delay_layouts[wire.target_node, wire.target_port] = layout
        graph = self.graph.model_copy(
            update={"nodes": {**self.nodes, **self.completed}, "subgraphs": subgraphs or None}
        )
        return GraphParameterResolution(
            graph, self.inputs, self.outputs, tuple(errors), children, self.configs, delay_layouts,
        )


def _drop_frames(error: BaseException) -> None:
    """Clear the tracebacks of ``error``, its cause and the exceptions chained to either."""
    seen: set[int] = set()
    pending: list[BaseException | None] = [error]
    while pending:
        if (current := pending.pop()) is None or id(current) in seen:
            continue
        seen.add(id(current))
        current.__traceback__ = None
        pending += [current.__cause__, current.__context__]
        if isinstance(current, ParameterResolutionError):
            pending.append(current.cause)


RESOLUTIONS: Recent[tuple, tuple[Any, GraphParameterResolution]] = Recent(256)
"""Parameter resolutions of graphs, by `resolve_graph_parameters`'s inputs, the registry by identity. Each is kept with
its registry, so that the registry's identity is not reused while the entry is kept."""


def _token(value: str) -> str:
    return value.replace("~", "~0").replace("/", "~1")


def resolve_graph_parameters(
    graph: GraphSpec,
    input_prototypes: Mapping[tuple[str, str], Any],
    component_registry: ComponentRegistry,
    *,
    identities_resolved: bool = False,
    allow_incomplete: bool = False,
) -> GraphParameterResolution:
    """Complete each node once and infer solely from its final parameter meaning.

    A resolution is shared by every call with the same registry, graph content, prototype shapes and dtypes, and
    precision; it is not changed by its readers.
    """
    registry = component_registry
    key = (
        id(registry), content_key(graph), _prototype_key(input_prototypes), identities_resolved,
        jax.config.jax_enable_x64,
    )
    if (kept := RESOLUTIONS.get(key)) is None:
        resolved = graph if identities_resolved else materialize_additive_channel_adapters(graph)
        state = _Completion(resolved, registry, "/graph", identities_resolved)
        while state.advance(input_prototypes):
            pass
        kept = registry, state.finish()
        RESOLUTIONS.put(key, kept)
    result = kept[1]
    if result.errors and not allow_incomplete:
        raise ParameterResolutionErrors(result.errors) from result.errors[0].cause
    return result
