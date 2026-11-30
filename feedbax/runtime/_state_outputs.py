"""A stateless slice of the graph evaluated at a state boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from feedbax.runtime._graph_key_schedule import derive_key
from feedbax.runtime._signal_schedule import Scope, ScopedPort

if TYPE_CHECKING:
    from feedbax.runtime.graph import Graph


@dataclass(frozen=True)
class StateOutputProjection:
    """Read each source once and evaluate shared cards in dependency order."""

    sources: tuple[ScopedPort, ...]
    cards: tuple[tuple[Scope, tuple[tuple[str, ScopedPort], ...]], ...]
    outputs: tuple[tuple[str, ScopedPort], ...]

    def read(self, graph: Graph, state, key) -> dict:
        def component(path):
            owner = graph
            for step in path:
                owner = owner.nodes[step]
            return owner

        values = {}
        source_outputs = {}
        for source in self.sources:
            if source.node not in source_outputs:
                node = component(source.node)
                source_outputs[source.node] = node.initial_outputs(node.state_view(state))
            values[source] = source_outputs[source.node][source.port]
        for path, bindings in self.cards:
            node = component(path)
            inputs = {port: values[source] for port, source in bindings}
            outputs, _ = node(inputs, state, key=derive_key(key, "state-output", *path))
            values.update({ScopedPort(path, port): value for port, value in outputs.items()})
        return {name: values[port] for name, port in self.outputs}
