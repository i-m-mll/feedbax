"""Materialize a registered causal graph as an editable Model composite."""

from __future__ import annotations

from collections.abc import Mapping
from typing import get_args

from pydantic import JsonValue

from feedbax.compiler.model_document import lower_model_document
from feedbax.compiler.model_ports import BOUNDARY_PORT_PLACEMENT_REASON, WIRED_VECTOR_INPUT_TYPES, model_unstored_fields
from feedbax.component_registry import ComponentRegistry
from feedbax.component_registry.declarations import DeclaredComponent
from feedbax.contracts.acausal import EquationsDomain
from feedbax.contracts.acausal_interface import is_acausal_type
from feedbax.contracts.component import ComponentDefinition, PortTypeSpec
from feedbax.contracts.graph import GraphSpec, WireSpec
from feedbax.contracts.model_address import ComponentPortEnd, InputBoundaryEnd, OutputBoundaryEnd
from feedbax.contracts.model_document import (
    CompositeComponent, DelayAttachment, DelayInitialWire, GraphInterior, LeafComponent,
    InputDefault, ModelDocument, ModelPorts, ModelTime, ModelWire, SignalInput, SignalOutput, SignalType,
)
from feedbax.contracts.portable import GraphTemplate, graph_port_contract


def instantiate_model_template(name: str, registry: ComponentRegistry, period: float) -> CompositeComponent:
    declaration = registry.get(name)
    if declaration is None:
        raise ValueError(f"Unknown component definition {name!r}")
    return _template_component(declaration, registry, period)


def with_model_placement_reason(
    definition: ComponentDefinition, registry: ComponentRegistry,
) -> ComponentDefinition:
    """Annotate a Library definition with any intrinsic reason it cannot be placed in a Model."""
    declaration = registry.declaration_record(definition.name).value
    hidden = model_unstored_fields(declaration.name)
    definition = definition.model_copy(update={
        "default_params": {key: value for key, value in definition.default_params.items() if key not in hidden},
        "param_schema": [field for field in definition.param_schema if field.name not in hidden],
    })
    if declaration.name == "feedbax.AcausalSystem":
        return definition.model_copy(update={"equations_domains": get_args(EquationsDomain)})
    if is_acausal_type(declaration.name, "BoundaryPort"):
        return definition.model_copy(update={"placement_reason": BOUNDARY_PORT_PLACEMENT_REASON})
    if not isinstance(declaration.template_graph, GraphSpec):
        return definition
    try:
        _template_component(declaration, registry, None)
    except ValueError as error:
        return definition.model_copy(update={"placement_reason": str(error)})
    return definition


def _template_component(
    declaration: DeclaredComponent, registry: ComponentRegistry, period: float | None,
) -> CompositeComponent:
    graph = declaration.template_graph
    if not isinstance(graph, GraphSpec):
        if declaration.name == "feedbax.AcausalSystem":
            raise ValueError("Equations templates require an authored physical domain")
        raise ValueError(f"{declaration.name} does not declare a causal graph template")
    owner = declaration.owner_class
    is_graph_template = owner is not None and issubclass(owner, GraphTemplate)
    defaults = owner.model_input_defaults if is_graph_template else {}
    name = (owner.model_name if is_graph_template else None) or declaration.name.rsplit(".", 1)[-1]
    composite = _composite(name, graph, registry, period, input_defaults=defaults, port_types=declaration.port_types)
    if not is_graph_template:
        return composite
    members = dict(composite.interior.components)
    for key, label in owner.member_labels.items():
        members[key] = members[key].model_copy(update={"name": label})
    for key in owner.exposed_members:
        members[key] = members[key].model_copy(update={"exposed": True})
    bindings = {
        **{_binding_key("$inputs", port, *end): wire_id for port, end in graph.input_bindings.items()
           if (wire_id := owner.boundary_wire_ids.get(port))},
        **{_binding_key(*end, "$outputs", port): wire_id for port, end in graph.output_bindings.items()
           if (wire_id := owner.boundary_wire_ids.get(port))},
    }
    wires = {bindings.get(key, key): wire for key, wire in composite.interior.wires.items()}
    return composite.model_copy(update={"interior": composite.interior.model_copy(update={
        "components": members, "wires": wires,
    })})


def _binding_key(source_node: str, source_port: str, target_node: str, target_port: str) -> str:
    return WireSpec(
        source_node=source_node, source_port=source_port, target_node=target_node, target_port=target_port,
    ).authored_id()


def _bypass_boundary_relays(components: dict, wires: dict[str, ModelWire]) -> None:
    """A template's Input that only fans out one of its inputs becomes that input's own wires."""
    for node_id, component in tuple(components.items()):
        if not (isinstance(component, LeafComponent) and component.type == "feedbax.Input"):
            continue
        feeding = [(key, wire) for key, wire in wires.items() if getattr(wire.target, "component", None) == node_id]
        if len(feeding) != 1 or not isinstance(feeding[0][1].source, InputBoundaryEnd) or feeding[0][1].attachments:
            continue
        key, inlet = feeding[0]
        del wires[key], components[node_id]
        for other, wire in tuple(wires.items()):
            if getattr(wire.source, "component", None) == node_id:
                wires[other] = wire.model_copy(update={"source": inlet.source})


def _component_end(node: str, port: str) -> ComponentPortEnd:
    return ComponentPortEnd(owner="component", component=node, port=port)


def _composite(
    name: str, graph: GraphSpec, registry: ComponentRegistry, period: float | None,
    *, input_defaults: Mapping[str, JsonValue] | None = None, port_types: PortTypeSpec | None = None,
) -> CompositeComponent:
    if period is not None and graph.step_seconds not in (None, period):
        raise ValueError(f"The template {name} requires its own step length")
    unsupported = [
        field for field in (
            "additive_channel_adapters", "derived_dimensions", "barnacles", "user_ports",
            "taps", "retained_observables", "parameter_constraints",
        )
        if getattr(graph, field)
    ]
    if unsupported:
        raise ValueError(f"The template {name} has features Model composites cannot store: {', '.join(unsupported)}")
    if set(graph.input_ports) != graph.input_bindings.keys() or set(graph.output_ports) != graph.output_bindings.keys():
        raise ValueError(f"The template {name} does not bind every boundary port")
    defaults = {} if input_defaults is None else input_defaults
    if defaults.keys() - graph.input_bindings.keys():
        raise ValueError(f"The template {name} defaults a port that is not an input")
    subgraphs = graph.subgraphs or {}
    if subgraphs.keys() - graph.nodes.keys():
        raise ValueError(f"The template {name} has an interior without a component")

    driven_inputs = {(wire.target_node, wire.target_port) for wire in graph.wires} | set(graph.input_bindings.values())
    components = {}
    for node_id, node in graph.nodes.items():
        if node_id in subgraphs:
            child = subgraphs[node_id]
            if node.type != "feedbax.Subgraph" or node.params or not isinstance(child, GraphSpec):
                raise ValueError(f"The template {name} has an unsupported interior at {node_id}")
            components[node_id] = _composite(node_id, child, registry, period)
            continue
        fields = node.model_dump(mode="json")["params"]
        if node.type in WIRED_VECTOR_INPUT_TYPES and (node_id, "input") in driven_inputs:
            fields.pop("input_size", None)
        for key in ("dt", "control_dt"):
            if key in fields:
                step_length = fields.pop(key)
                if period is not None and step_length != period:
                    raise ValueError(f"The template {name} component {node_id} requires its own step length")
        policy = declaration.dynamic_port_policy if (declaration := registry.get(node.type)) else None
        port_counts = {}
        if policy is not None and policy.auto_resize_minimum is not None and policy.count_param in fields:
            count = fields.pop(policy.count_param)
            if count != declaration.params.default_params.get(policy.count_param):
                port_counts[policy.count_param] = count
        components[node_id] = LeafComponent(
            kind="leaf", name=node_id, type=node.type, revision=node.revision, fields=fields, port_counts=port_counts,
        )

    wires = {}
    recurrent_shapes = {}
    for wire in graph.wires:
        key = wire.authored_id()
        attachments = ()
        if wire.is_recurrent:
            reset = wire.recurrent_initializer or {}
            shape = reset.get("shape")
            kind = reset.get("kind")
            if reset.get("seed_channel_history"):
                raise ValueError(f"The template {name} initializes channel history from state, which Model Delay cannot store")
            if (
                kind not in ("zeros", "node-output") or reset.get("dtype", "float32") != "float32"
                or shape is None and kind == "zeros"
                or shape is not None and (
                    not isinstance(shape, (list, tuple)) or any(type(size) is not int or size <= 0 for size in shape)
                )
            ):
                raise ValueError(f"The template {name} has a recurrent reset that Model Delay cannot store")
            delay = DelayAttachment(kind="delay", id="delay", delay=ModelTime(value=1, unit="st"))
            if kind == "node-output":
                start_node, start_port = reset.get("source_node"), reset.get("source_port")
                if (
                    not isinstance(start_node, str) or start_node not in components
                    or not isinstance(start_port, str) or not start_port
                ):
                    raise ValueError(f"The template {name} has an invalid recurrent reset source")
                delay = delay.model_copy(update={
                    "initial_source": DelayInitialWire(kind="wire", source=_component_end(start_node, start_port)),
                })
            recurrent_shapes[key] = tuple(shape) if shape is not None else None
            attachments = (delay,)
        wires[key] = ModelWire(
            source=_component_end(wire.source_node, wire.source_port),
            target=_component_end(wire.target_node, wire.target_port),
            attachments=attachments,
        )
    for port, (node, target) in graph.input_bindings.items():
        key = _binding_key("$inputs", port, node, target)
        wires[key] = ModelWire(source=InputBoundaryEnd(owner="inputs", port=port), target=_component_end(node, target))
    for port, (node, source) in graph.output_bindings.items():
        key = _binding_key(node, source, "$outputs", port)
        wires[key] = ModelWire(source=_component_end(node, source), target=OutputBoundaryEnd(owner="outputs", port=port))
    if len(wires) != len(graph.wires) + len(graph.input_bindings) + len(graph.output_bindings):
        raise ValueError(f"The template {name} repeats a wire")
    _bypass_boundary_relays(components, wires)
    if port_types is None:
        port_types = graph_port_contract(graph, registry=registry).types
    component = CompositeComponent(
        kind="composite", name=name,
        ports=ModelPorts(
            inputs=tuple(
                SignalInput(
                    id=port, name=port_types.inputs[port].label, type=SignalType(),
                    default=InputDefault(value=defaults[port]) if port in defaults else None,
                )
                for port in graph.input_ports
            ),
            outputs=tuple(
                SignalOutput(id=port, name=port_types.outputs[port].label, type=SignalType())
                for port in graph.output_ports
            ),
        ),
        interior=GraphInterior(components=components, wires=wires),
    )

    if recurrent_shapes:
        # Shape qualification uses a delay in whole steps, independent of the receiving Model's period.
        validation_period = period if period is not None else graph.step_seconds or 1.0
        model = ModelDocument(step_seconds=validation_period, ports=component.ports, interior=component.interior)
        lowered = lower_model_document(model, registry).graph
        resolved = {
            wire.id: wire.recurrent_initializer.get("shape")
            for wire in lowered.wires
            if wire.id in recurrent_shapes and wire.recurrent_initializer is not None
        }
        if resolved.keys() != recurrent_shapes.keys() or any(
            shape is not None and (resolved[wire] is None or tuple(resolved[wire]) != shape)
            for wire, shape in recurrent_shapes.items()
        ):
            raise ValueError(f"The template {name} has a recurrent reset shape that Model Delay cannot preserve")
    return component
