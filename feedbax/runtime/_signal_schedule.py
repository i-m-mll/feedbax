"""Resolve causal boundaries into a schedule of scoped leaf occurrences."""

from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
from functools import cached_property
from typing import Literal

from feedbax.contracts.acausal import AcausalGraphSpec
from feedbax.contracts.graph import GraphSpec
from feedbax.runtime._graph import detect_cycles_and_sort

Scope = tuple[str, ...]


def _pointer_token(value: str) -> str:
    return value.replace("~", "~0").replace("/", "~1")


def _graph_path(owner: Scope) -> str:
    segments = (token for name in owner for token in ("subgraphs", _pointer_token(name)))
    return "/".join(("", "graph", *segments))


@dataclass(frozen=True)
class ScopedPort:
    node: Scope
    port: str


@dataclass(frozen=True)
class ScopedWire:
    owner: Scope
    index: int

    @property
    def authored_path(self) -> str:
        return f"{_graph_path(self.owner)}/wires/{self.index}"


@dataclass(frozen=True)
class SignalRoute:
    source: ScopedPort
    target: ScopedPort
    wire: ScopedWire
    temporality: Literal["instant", "recurrent"]


@dataclass(frozen=True)
class SignalSchedule:
    order: tuple[Scope, ...]
    routes: tuple[SignalRoute, ...]
    inputs: tuple[tuple[str, ScopedPort], ...]
    input_aliases: tuple[tuple[ScopedPort, ScopedPort], ...]
    outputs: tuple[tuple[str, ScopedPort], ...]
    output_aliases: tuple[tuple[ScopedPort, ScopedPort], ...]

    @cached_property
    def incoming_by_node(self) -> dict[Scope, tuple[SignalRoute, ...]]:
        incoming: dict[Scope, list[SignalRoute]] = defaultdict(list)
        for route in self.routes:
            incoming[route.target.node].append(route)
        return {node: tuple(routes) for node, routes in incoming.items()}


class SignalScheduleError(ValueError):
    def __init__(
        self, message: str, authored_path: str, *, issue_type: str = "invalid_signal_route",
        cycle: tuple[ScopedWire, ...] = (),
    ):
        super().__init__(message)
        self.authored_path = authored_path
        self.issue_type = issue_type
        self.cycle = cycle


def needs_signal_schedule(graph: GraphSpec) -> bool:
    """Identify a topology that cannot be stepped in composite order."""
    children = tuple(
        child for child in (graph.subgraphs or {}).values() if isinstance(child, GraphSpec)
    )
    if not children:
        return False
    adjacency: dict[str, set[str]] = {node: set() for node in graph.nodes}
    for wire in graph.wires:
        if not wire.is_recurrent and wire.source_node in adjacency:
            adjacency[wire.source_node].add(wire.target_node)
    _, back_edges = detect_cycles_and_sort(adjacency)
    return bool(back_edges) or any(needs_signal_schedule(child) for child in children)


def resolve_signal_schedule(graph: GraphSpec) -> SignalSchedule:
    """Schedule all causal leaves, preserving wire identity across port aliases."""
    interiors = {(): graph}
    adjacency: dict[Scope, set[Scope]] = {}
    routes: list[SignalRoute] = []
    dependencies: dict[tuple[Scope, Scope], ScopedWire] = {}

    def collect(owner: Scope, interior: GraphSpec) -> None:
        for node in interior.nodes:
            scope = (*owner, node)
            child = (interior.subgraphs or {}).get(node)
            if isinstance(child, GraphSpec):
                interiors[scope] = child
                collect(scope, child)
            else:
                adjacency[scope] = set()

    def resolve(
        scope: Scope, port: str, direction: Literal["input", "output"], authored_path: str,
    ) -> ScopedPort:
        while (interior := interiors.get(scope)) is not None:
            bindings = interior.input_bindings if direction == "input" else interior.output_bindings
            if port not in bindings:
                raise SignalScheduleError(
                    f"Composite {scope!r} has no binding for {direction} port {port!r}",
                    authored_path,
                )
            node, port = bindings[port]
            scope = (*scope, node)
        if scope not in adjacency:
            raise SignalScheduleError(f"Signal route names unknown occurrence {scope!r}", authored_path)
        node = interiors[scope[:-1]].nodes[scope[-1]]
        physical = (interiors[scope[:-1]].subgraphs or {}).get(scope[-1])
        ports = node.input_ports if direction == "input" else node.output_ports
        if port not in ports and not isinstance(physical, AcausalGraphSpec):
            raise SignalScheduleError(
                f"Occurrence {scope!r} has no {direction} port {port!r}", authored_path,
            )
        return ScopedPort(scope, port)

    collect((), graph)
    inputs = tuple(
        (port, resolve((), port, "input", f"/graph/input_bindings/{_pointer_token(port)}"))
        for port in sorted(graph.input_bindings)
    )
    outputs = tuple(
        (port, resolve((), port, "output", f"/graph/output_bindings/{_pointer_token(port)}"))
        for port in sorted(graph.output_bindings)
    )
    drivers: set[ScopedPort] = set()
    for port, target in inputs:
        if target in drivers:
            raise SignalScheduleError(
                f"Multiple drivers for input {target!r}",
                f"/graph/input_bindings/{_pointer_token(port)}",
            )
        drivers.add(target)
    for owner, interior in sorted(interiors.items()):
        for index, wire in enumerate(interior.wires):
            reference = ScopedWire(owner, index)
            source = resolve((*owner, wire.source_node), wire.source_port, "output", reference.authored_path)
            target = resolve((*owner, wire.target_node), wire.target_port, "input", reference.authored_path)
            if target in drivers:
                raise SignalScheduleError(
                    f"Multiple drivers for input {target!r}", reference.authored_path,
                )
            drivers.add(target)
            if wire.is_recurrent and (
                (wire.recurrent_initializer or {}).get("kind") in {"graph-input", "node-output"}
            ):
                raise SignalScheduleError(
                    "Trial-input and node-output resets require a contiguous composite schedule",
                    reference.authored_path,
                )
            routes.append(SignalRoute(source, target, reference, "recurrent" if wire.is_recurrent else "instant"))
            if not wire.is_recurrent:
                adjacency[source.node].add(target.node)
                dependencies.setdefault((source.node, target.node), reference)

    order, back_edges = detect_cycles_and_sort(adjacency)
    if back_edges:
        source, target = back_edges[0]
        cycle = _cycle_wires(adjacency, dependencies, source, target)
        raise SignalScheduleError(
            f"Instant signal wires contain a same-step cycle at {source!r} → {target!r}",
            cycle[0].authored_path, issue_type="instant_cycle", cycle=cycle,
        )
    output_aliases = tuple(
        (ScopedPort(owner, port), resolve(
            owner, port, "output", f"{_graph_path(owner)}/output_bindings/{_pointer_token(port)}",
        ))
        for owner, interior in sorted(interiors.items()) if owner
        for port in sorted(interior.output_bindings)
    )
    input_aliases = tuple(
        (ScopedPort(owner, port), resolve(
            owner, port, "input", f"{_graph_path(owner)}/input_bindings/{_pointer_token(port)}",
        ))
        for owner, interior in sorted(interiors.items()) if owner
        for port in sorted(interior.input_bindings)
    )
    return SignalSchedule(tuple(order), tuple(routes), inputs, input_aliases, outputs, output_aliases)


def _cycle_wires(
    adjacency: dict[Scope, set[Scope]], dependencies: dict[tuple[Scope, Scope], ScopedWire],
    source: Scope, target: Scope,
) -> tuple[ScopedWire, ...]:
    previous: dict[Scope, Scope | None] = {target: None}
    pending = [target]
    while source not in previous:
        current = pending.pop()
        for following in sorted(adjacency[current] - previous.keys()):
            previous[following] = current
            pending.append(following)
    cycle = []
    current = source
    while (parent := previous[current]) is not None:
        cycle.append(dependencies[parent, current])
        current = parent
    return (dependencies[source, target], *reversed(cycle))
