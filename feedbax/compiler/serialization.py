from __future__ import annotations

from typing import Any, Mapping, Sequence

from jaxtyping import PRNGKeyArray
from feedbax.contracts.acausal import AcausalGraphSpec
from feedbax.contracts.artifact_custody import ArtifactBlobProvider
from feedbax.compiler.state_outputs import classify_state_outputs, has_state_sample_routes

from feedbax.runtime._graph_key_schedule import derive_key
from feedbax.runtime._signal_schedule import SignalSchedule
from feedbax.builtins.runtime.feedback import feedback_state_view
from feedbax.builtins.runtime.trial_history import trial_history_plan
from feedbax.runtime.graph import (
    ComponentBinding,
    Graph,
    GraphNode,
    InitialOrderError,
    Wire,
    _InterleavedGraph,
)
from feedbax.contracts.component import (
    DynamicPortPolicyError,
    derive_dynamic_port_layout,
    validate_dynamic_port_layout,
)
from feedbax.contracts.graph import (
    ComponentSpec,
    GraphSpec,
    require_causal_subgraph,
    validate_subgraph_domain,
)
from feedbax.contracts.array_values import (
    _parse_array_value_payload,
    materialize_array_value,
)
from feedbax.component_registry.declarations import split_lowering_metadata
from feedbax.component_registry import (
    format_missing_interior_message,
    required_interior_domain,
)
from feedbax.runtime.parameter_constraints import normalize_parameter_constraints
from feedbax.compiler.builders import (
    _unsupported_component_message,
    build_component,
    component_refusal,
)
from feedbax.compiler.domain_compilers import get_domain_compiler
from feedbax.compiler.resolution import GraphParameterResolution
from feedbax.compiler.prototypes import (
    prototypes_from_task_bindings,
    shape_from_proto,
)
from feedbax.component_registry import builtin_domain_registry
from feedbax.contracts.domain import CAUSAL_DOMAIN_ID

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from feedbax.component_registry import ComponentRegistry
    from feedbax.component_registry.declarations import DeclaredComponent


__all__ = ["prototypes_from_task_bindings"]


def _materialize_component_param_value(value: Any) -> Any:
    declaration = _parse_array_value_payload(value)
    if declaration is not None:
        return materialize_array_value(declaration)
    if isinstance(value, Mapping):
        return {key: _materialize_component_param_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_materialize_component_param_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_materialize_component_param_value(item) for item in value)
    return value


def _materialize_graph_component_params(spec: GraphSpec) -> GraphSpec:
    nodes = {
        node_id: node.model_copy(
            update={"params": {key: _materialize_component_param_value(value) for key, value in node.params.items()}}
        )
        for node_id, node in spec.nodes.items()
    }
    return spec.model_copy(update={"nodes": nodes})


def _subgraph_leaf_keys(
    node_name: str, keys: dict[tuple[str, ...], PRNGKeyArray]
) -> dict[tuple[str, ...], PRNGKeyArray]:
    if () in keys:
        raise ValueError(f"Initialization key for composite node {node_name!r} must name a leaf")
    return keys


def refuse_unbuildable_leaves(spec: GraphSpec, component_registry: ComponentRegistry) -> None:
    """Raise the registry refusal of the first causal leaf that `_instantiate_graph` could not build.

    It follows the same dispatch: interiors of other domains belong to their domain compilers, and causal
    subgraphs are walked in turn.
    """
    for node_name, node_spec in spec.nodes.items():
        subgraph = (spec.subgraphs or {}).get(node_name)
        required_domain = required_interior_domain(node_spec.type, component_registry)
        if required_domain is not None and required_domain != CAUSAL_DOMAIN_ID:
            continue
        if subgraph is not None:
            refuse_unbuildable_leaves(
                require_causal_subgraph(subgraph, node_name=node_name, node_type=node_spec.type, consumer="compile_graph"),
                component_registry,
            )
        elif required_domain is None and (refusal := component_refusal(node_name, node_spec.type, component_registry)):
            raise refusal


def _instantiate_graph(
    spec: GraphSpec,
    component_registry: ComponentRegistry,
    resolution: GraphParameterResolution,
    *,
    construction_key: PRNGKeyArray,
    initialization_keys: Mapping[tuple[str, ...], PRNGKeyArray] | None = None,
    artifact_provider: ArtifactBlobProvider | None = None,
    scoped_schedule: SignalSchedule | None = None,
    inherited_period: float | None = None,
) -> Graph:
    """Instantiate a resolved graph for the graph compiler."""
    period = spec.step_seconds if inherited_period is None else inherited_period
    if inherited_period is not None and spec.step_seconds is not None:
        raise ValueError("A nested graph cannot declare a second model period")
    keys_by_node: dict[str, dict[tuple[str, ...], PRNGKeyArray]] = {}
    for (node_name, *path), key in (initialization_keys or {}).items():
        keys_by_node.setdefault(node_name, {})[tuple(path)] = key
    execution_registry = component_registry
    metadata_registry = component_registry
    spec = _materialize_graph_component_params(spec)

    def nested(node_name: str, subgraph: GraphSpec, node_keys: dict[tuple[str, ...], PRNGKeyArray]) -> Graph:
        try:
            return _instantiate_graph(
                subgraph,
                metadata_registry,
                resolution.subgraphs[node_name],
                construction_key=derive_key(construction_key, "construction", node_name),
                initialization_keys=_subgraph_leaf_keys(node_name, node_keys),
                artifact_provider=artifact_provider,
                inherited_period=period,
            )
        except InitialOrderError as error:
            raise error.within(node_name) from error

    nodes: dict[str, GraphNode] = {}
    component_bindings: dict[str, ComponentBinding] = {}
    for node_name, node_spec in spec.nodes.items():
        node_keys = keys_by_node.pop(node_name, {})
        node_type = node_spec.type
        node_params, _ = _split_lowering_metadata(node_spec, metadata_registry.get(node_type))
        if node_spec.revision is not None:
            from feedbax.compiler.trainability import component_training_mode

            declaration = metadata_registry.get(node_type)
            component_bindings[node_name] = ComponentBinding(
                type_id=node_type,
                revision=node_spec.revision,
                owner_class=declaration.owner_class if declaration is not None else None,
                training_mode=component_training_mode(
                    node_spec, declaration, (spec.subgraphs or {}).get(node_name),
                ),
            )
        required_domain = required_interior_domain(node_type, metadata_registry)
        if required_domain is None and metadata_registry is not execution_registry:
            required_domain = required_interior_domain(node_type, execution_registry)
        if required_domain is None:
            unsupported_message = _unsupported_component_message(
                node_name,
                node_type,
                execution_registry,
            )
            if unsupported_message is not None:
                raise NotImplementedError(unsupported_message)
        params = node_params
        declared_input_ports, declared_output_ports = _validate_dynamic_component_ports(
            node_name,
            node_type,
            params,
            node_spec.input_ports,
            node_spec.output_ports,
            declaration=metadata_registry.get(node_type),
        )

        if required_domain is not None:
            subgraph = (spec.subgraphs or {}).get(node_name)
            if subgraph is None:
                if node_type == "feedbax.Subgraph":
                    raise ValueError(f"Missing subgraph spec for '{node_name}'")
                if node_type == "feedbax.Network":
                    raise ValueError(
                        f"Network node {node_name!r} has no subgraph. "
                        "Open it in Studio to generate the internal architecture, then save again."
                    )
                raise ValueError(
                    format_missing_interior_message(
                        node_name=node_name,
                        node_type=node_type,
                        domain_id=required_domain,
                    )
                )
            validate_subgraph_domain(
                subgraph,
                expected_domain=required_domain,
                node_name=node_name,
                node_type=node_type,
                consumer="compile_graph",
            )
            if required_domain != CAUSAL_DOMAIN_ID:
                if node_keys:
                    raise ValueError(
                        f"Cannot supply initialization keys to acausal node {node_name!r}"
                    )
                domain = builtin_domain_registry().get(required_domain)
                if domain is None:
                    raise ValueError(
                        f"Node {node_name!r} ({node_type}) requires unknown "
                        f"interior domain {required_domain!r}"
                    )
                if domain.compiler_id is None:
                    raise ValueError(
                        f"Interior domain {required_domain!r} for node {node_name!r} "
                        "has no compiler"
                    )
                if (
                    domain.interior_schema_id is not None
                    and getattr(subgraph, "schema_id", None) != domain.interior_schema_id
                ):
                    raise ValueError(
                        f"Node {node_name!r} ({node_type}) interior schema "
                        f"{getattr(subgraph, 'schema_id', None)!r} does not match "
                        f"domain {required_domain!r} schema {domain.interior_schema_id!r}"
                    )
                compiler = get_domain_compiler(domain.compiler_id)
                if isinstance(subgraph, AcausalGraphSpec):
                    if period is not None and subgraph.solver.dt != period:
                        raise ValueError(f"Solver period for {node_name!r} differs from the model root")
                    nodes[node_name] = compiler(
                        subgraph, node_name, execution_registry, artifact_provider=artifact_provider,
                    )
                else:
                    nodes[node_name] = compiler(subgraph, node_name, execution_registry)
                continue
            causal_subgraph = require_causal_subgraph(
                subgraph,
                node_name=node_name,
                node_type=node_type,
                consumer="compile_graph",
            )
            nodes[node_name] = nested(node_name, causal_subgraph, node_keys)
            continue
        if spec.subgraphs and node_name in spec.subgraphs:
            causal_subgraph = require_causal_subgraph(
                spec.subgraphs[node_name],
                node_name=node_name,
                node_type=node_type,
                consumer="compile_graph",
            )
            nodes[node_name] = nested(node_name, causal_subgraph, node_keys)
            continue
        meta = metadata_registry.get(node_type)
        if meta is not None and meta.compiler.build_output_prototypes:
            params = {
                **params,
                **{
                    parameter: resolution.node_outputs[(node_name, port)]
                    for parameter, port in meta.compiler.build_output_prototypes.items()
                },
            }
        if node_keys:
            if (
                node_keys.keys() != {()}
                or meta is None
                or "key" not in meta.params.build_context_fields
            ):
                raise ValueError(
                    f"Initialization keys at {node_name!r} must address a leaf accepting a key"
                )
            params = {**params, "key": node_keys[()]}
        elif meta is not None and "key" in meta.params.build_context_fields:
            params = {**params, "key": derive_key(construction_key, "construction", node_name)}
        config = resolution.node_configs.get(node_name)
        if config is not None:
            if period is not None:
                for name in ("dt", "control_dt"):
                    if name in type(config).model_fields and getattr(config, name) != period:
                        raise ValueError(f"Period for {node_name!r} differs from the model root")
            config = config.model_copy(
                update={
                    name: _materialize_component_param_value(getattr(config, name))
                    for name in type(config).model_fields
                }
            )
        component = build_component(
            node_name,
            node_type,
            params,
            component_registry=execution_registry,
            params_resolved=True,
            config=config,
        )
        # Only a constructed component knows its returned ports, so this comparison with its dynamic-port policy
        # is made when a run realizes the model, never by a plan read; a mismatch fails that run with this reason.
        if (
            tuple(component.input_ports) != declared_input_ports
            or tuple(component.output_ports) != declared_output_ports
        ):
            if meta is not None and meta.dynamic_port_policy is not None:
                raise DynamicPortPolicyError(
                    f"{node_type} node {node_name!r} runtime ports do not match its "
                    "policy-materialized GraphSpec namespace: "
                    f"runtime inputs={tuple(component.input_ports)!r}, "
                    f"outputs={tuple(component.output_ports)!r}; "
                    f"spec inputs={declared_input_ports!r}, outputs={declared_output_ports!r}"
                )
        nodes[node_name] = component

    if keys_by_node:
        raise ValueError(f"Initialization keys name unknown nodes: {sorted(keys_by_node)}")

    wires = tuple(
        Wire(
            wire.source_node,
            wire.source_port,
            wire.target_node,
            wire.target_port,
            "recurrent" if wire.is_recurrent else "instant",
            wire.recurrent_initializer,
            id=wire.id,
            delay_layout=resolution.delay_layouts.get((wire.target_node, wire.target_port)),
        )
        for wire in spec.wires
    )

    input_bindings = {
        name: (binding[0], binding[1]) for name, binding in spec.input_bindings.items()
    }
    output_bindings = {
        name: (binding[0], binding[1]) for name, binding in spec.output_bindings.items()
    }

    graph_fields = dict(
        step_seconds=spec.step_seconds,
        inherited_period=inherited_period,
        nodes=nodes,
        wires=wires,
        input_ports=tuple(spec.input_ports),
        output_ports=tuple(spec.output_ports),
        input_bindings=input_bindings,
        output_bindings=output_bindings,
        input_arrays={
            port: (tuple(shape), str(prototype.dtype))
            for port, binding in input_bindings.items()
            if (shape := shape_from_proto(prototype := resolution.node_inputs.get(binding))) is not None
        },
        parameter_constraints=normalize_parameter_constraints(spec.parameter_constraints),
        state_output_projection=classify_state_outputs(spec, component_registry, scoped_schedule).projection
        if inherited_period is None and has_state_sample_routes(spec) else None,
        component_bindings=component_bindings,
        state_consistency_fn=trial_history_plan(nodes, wires),
        state_view_fn=feedback_state_view(
            nodes, wires, input_bindings=input_bindings, output_bindings=output_bindings
        ),
    )
    if scoped_schedule is not None:
        return _InterleavedGraph(**graph_fields, schedule=scoped_schedule)
    return Graph(**graph_fields)


def _split_lowering_metadata(
    node_spec: ComponentSpec, declaration: DeclaredComponent | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate graph-level controls from the component's own parameters."""
    return split_lowering_metadata(node_spec.type, node_spec.params, declaration)


def _validate_dynamic_component_ports(
    node_name: str,
    node_type: str,
    params: Mapping[str, Any],
    input_ports: Sequence[str],
    output_ports: Sequence[str],
    *,
    declaration: DeclaredComponent | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    meta = declaration
    if meta is None or meta.dynamic_port_policy is None:
        return tuple(input_ports), tuple(output_ports)
    layout = derive_dynamic_port_layout(meta.dynamic_port_policy, params)
    declared_inputs = tuple(input_ports) or layout.input_ports
    declared_outputs = tuple(output_ports) or layout.output_ports
    try:
        validate_dynamic_port_layout(
            meta.dynamic_port_policy,
            params,
            input_ports=declared_inputs,
            output_ports=declared_outputs,
        )
    except DynamicPortPolicyError as exc:
        value = params.get(meta.dynamic_port_policy.count_param, "<missing>")
        raise DynamicPortPolicyError(
            f"{node_type} node {node_name!r} has invalid dynamic ports for "
            f"{meta.dynamic_port_policy.count_param}={value!r}: {exc}"
        ) from exc
    return declared_inputs, declared_outputs
