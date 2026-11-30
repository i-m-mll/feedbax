"""Classify Model boundary outputs by their dependencies in the resolved graph."""

from dataclasses import dataclass
from functools import cache

from feedbax.component_registry import ComponentRegistry
from feedbax.contracts.acausal import AcausalGraphSpec
from feedbax.contracts.acausal_interface import PLANAR_STATE_ONLY_QUANTITIES, is_acausal_type
from feedbax.contracts.graph import ComponentSpec, GraphSpec
from feedbax.contracts.model_occurrence import graph_leaf_occurrences
from feedbax.runtime._signal_schedule import Scope, ScopedPort, SignalSchedule, resolve_signal_schedule
from feedbax.runtime._state_outputs import StateOutputProjection


def is_state_only_output(
    node: ComponentSpec, child: GraphSpec | AcausalGraphSpec | None, port: str, components: ComponentRegistry,
) -> bool:
    if isinstance(child, AcausalGraphSpec):
        return child.physical_domain == "planar_multibody" and any(
            is_acausal_type(sensor.type, "SensorOutput")
            and sensor.params.get("port_name") == port
            and sensor.params.get("quantity", "position") in PLANAR_STATE_ONLY_QUANTITIES
            for sensor in child.nodes.values()
        )
    if isinstance(child, GraphSpec):
        if port not in child.output_bindings:
            return False
        name, output = child.output_bindings[port]
        return is_state_only_output(child.nodes[name], (child.subgraphs or {}).get(name), output, components)
    definition = components.get(node.type)
    return definition is not None and port in definition.compiler.state_only_outputs


@dataclass(frozen=True)
class StateOutputs:
    names: frozenset[str]
    projection: StateOutputProjection | None


def classify_state_outputs(
    graph: GraphSpec, components: ComponentRegistry, schedule: SignalSchedule | None = None,
) -> StateOutputs:
    """Pass through the compiler's state sample relays only at the observed boundary."""
    if not graph.output_bindings:
        return StateOutputs(frozenset(), None)
    schedule = resolve_signal_schedule(graph) if schedule is None else schedule
    leaves = {path: (node, child) for path, node, child in graph_leaf_occurrences(graph)}

    @cache
    def owner(path: Scope) -> GraphSpec:
        if not path:
            return graph
        child = owner(path[:-1]).subgraphs[path[-1]]
        assert isinstance(child, GraphSpec)
        return child

    inputs = {port.node for _, port in schedule.inputs}
    predecessors = schedule.incoming_by_node

    @cache
    def state_dependencies(port: ScopedPort) -> frozenset[ScopedPort] | None:
        node, child = leaves[port.node]
        if is_state_only_output(node, child, port.port, components):
            return frozenset((port,))
        definition = components.get(node.type)
        if (
            definition is None or not definition.compiler.instantaneous
            or port.node in inputs or port.node[-1].startswith("_model_hold_")
        ):
            return None
        routes = predecessors.get(port.node, ())
        if not routes:
            return None
        deps = set()
        for route in routes:
            if route.temporality == "recurrent":
                wire = owner(route.wire.owner).wires[route.wire.index]
                if not (wire.recurrent_initializer or {}).get("model_state_sample"):
                    return None
            dependencies = state_dependencies(route.source)
            if dependencies is None:
                return None
            deps.update(dependencies)
        return frozenset(deps)

    names, projected, terminals, sampled = set(), [], set(), {}

    def append(port: ScopedPort, leaves: frozenset[ScopedPort]) -> None:
        if port in leaves or port.node in sampled:
            return
        bindings = tuple((route.target.port, route.source) for route in predecessors[port.node])
        for _, source in bindings:
            append(source, leaves)
        sampled[port.node] = bindings

    for name, port in schedule.outputs:
        dependencies = state_dependencies(port)
        if dependencies is None:
            continue
        names.add(name)
        if port not in dependencies:
            projected.append((name, port))
            terminals.update(dependencies)
            append(port, dependencies)
    projection = StateOutputProjection(
        tuple(sorted(terminals, key=lambda port: (port.node, port.port))), tuple(sampled.items()), tuple(projected),
    ) if projected else None
    return StateOutputs(frozenset(names), projection)


def has_state_sample_routes(graph: GraphSpec) -> bool:
    return any((wire.recurrent_initializer or {}).get("model_state_sample") for wire in graph.wires) or any(
        has_state_sample_routes(child) for child in (graph.subgraphs or {}).values() if isinstance(child, GraphSpec)
    )
