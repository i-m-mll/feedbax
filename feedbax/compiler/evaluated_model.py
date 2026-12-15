"""The Model an evaluated graph runs, read from the graph and the Model it was changed from."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass

from feedbax.compiler.model_document import model_input_relay
from feedbax.contracts.graph import ComponentSpec, GraphSpec
from feedbax.contracts.model_address import ComponentPortEnd, InputBoundaryEnd, OutputBoundaryEnd, SignalSource, SignalTarget
from feedbax.contracts.model_attachment import is_trial_binding
from feedbax.contracts.model_document import (
    CompositeComponent, GraphInterior, HoldAttachment, LeafComponent, ModelComponent, ModelDocument, ModelPortAttachments,
    ModelPorts, ModelWire, SignalInput, SignalOutput, SignalType,
)


def evaluated_model(model: ModelDocument, graph: GraphSpec) -> ModelDocument:
    """``model`` with the ports, components, wires and clock of ``graph``.

    A member that ``graph`` still has keeps what ``model`` says of it: its name, its declared type, its attachments. A
    member only ``graph`` has is named by its key and declares no type, which the graph does not state.
    """
    ports, interior = _Scope(graph, model.ports, model.interior, root=True).read()
    if ports == model.ports and interior == model.interior and graph.step_seconds in (None, model.step_seconds):
        return model
    step = model.step_seconds if graph.step_seconds is None else graph.step_seconds
    return model.model_copy(update={"ports": ports, "interior": interior, "step_seconds": step})


def has_input(graph: GraphSpec, port: str) -> bool:
    """Whether a Model's graph has the public input ``port``, driven or at its default."""
    return port in graph.input_bindings or model_input_relay(port) in graph.nodes


def _is_generated(name: str) -> bool:
    """Whether the compiler names its own components so."""
    token = name.rpartition("_")[2]
    return is_trial_binding(name) or (
        name.startswith("_model_") and len(token) == 64 and all(char in "0123456789abcdef" for char in token)
    )


def _changes_signal(name: str) -> bool:
    return is_trial_binding(name) or name.startswith(("_model_attachment_", "_model_delay_", "_model_hold_"))


@dataclass
class _Scope:
    graph: GraphSpec
    ports: ModelPorts
    interior: GraphInterior
    root: bool = False

    def read(self) -> tuple[ModelPorts, GraphInterior]:
        ports = self.ports.model_copy(update={
            "inputs": tuple(self._inputs()), "outputs": tuple(self._outputs()),
        })
        components = {
            name: component for name, node in self.graph.nodes.items()
            if not self._added(name) and (component := self._component(name, node)) is not None
        }
        interior = self.interior.model_copy(update={
            "components": components, "wires": dict(self._wires(ports, components)),
        })
        return ports, interior

    def _added(self, name: str) -> bool:
        """Whether the compiler put this component in the graph. A Model lowered for its Task has some of its own."""
        return _is_generated(name) and name not in self.interior.components

    def _inputs(self) -> Iterator[SignalInput]:
        bindings = self.graph.input_bindings
        kept = [port for port in self.ports.inputs if is_trial_binding(port.id) or has_input(self.graph, port.id)
                or port.name in bindings]
        yield from kept
        known = {name for port in kept for name in (port.id, port.name)}
        for name in bindings:
            if name not in known and not is_trial_binding(name):
                yield SignalInput(id=name, name=name, type=SignalType())

    def _outputs(self) -> Iterator[SignalOutput]:
        kept = [port for port in self.ports.outputs if (port.name if self.root else port.id) in self.graph.output_ports]
        yield from kept
        known = {port.name if self.root else port.id for port in kept}
        for name in self.graph.output_ports:
            if name not in known:
                yield SignalOutput(id=name, name=name, type=SignalType())

    def _component(self, name: str, node: ComponentSpec) -> ModelComponent | None:
        known = self.interior.components.get(name)
        child = (self.graph.subgraphs or {}).get(name)
        if isinstance(child, GraphSpec):
            if not isinstance(known, CompositeComponent) or not isinstance(known.interior, GraphInterior):
                known = CompositeComponent(kind="composite", name=name, ports=ModelPorts(), interior=GraphInterior())
            assert isinstance(known.interior, GraphInterior)
            ports, interior = _Scope(child, known.ports, known.interior).read()
            if ports == known.ports and interior == known.interior:
                return known
            return known.model_copy(update={"ports": ports, "interior": interior})
        if child is not None:
            return known if isinstance(known, CompositeComponent) else None
        if isinstance(known, LeafComponent) and known.type == node.type:
            return known
        return LeafComponent(
            kind="leaf", name=name, type=node.type, revision=node.revision, fields=dict(node.params),
        )

    def _wires(self, ports: ModelPorts, components: Mapping[str, ModelComponent]) -> Iterator[tuple[str, ModelWire]]:
        feeds = {(wire.target_node, wire.target_port): (wire.source_node, wire.source_port) for wire in self.graph.wires}
        relays = {
            **{node: name for name, (node, _) in self.graph.input_bindings.items()},
            **{model_input_relay(port.id): port.id for port in ports.inputs},
        }

        def origin(node: str, port: str) -> tuple[SignalSource | None, bool]:
            changed = False
            while self._added(node):
                if node in relays:
                    return InputBoundaryEnd(owner="inputs", port=relays[node]), changed
                changed = changed or _changes_signal(node)
                inputs = self.graph.nodes[node].input_ports
                carried = "false_input" if "false_input" in inputs else next(iter(inputs), None)
                if carried is None or (feed := feeds.get((node, carried))) is None:
                    return None, changed
                node, port = feed
            return ComponentPortEnd(owner="component", component=node, port=port), changed

        outputs = {port.name if self.root else port.id: port.id for port in ports.outputs}
        ends: list[tuple[str, tuple[str, str], SignalTarget]] = [
            (wire.authored_id(), (wire.source_node, wire.source_port),
             ComponentPortEnd(owner="component", component=wire.target_node, port=wire.target_port))
            for wire in self.graph.wires if not self._added(wire.target_node)
        ]
        ends.extend(
            (f"output-{name}", feed, OutputBoundaryEnd(owner="outputs", port=outputs[name]))
            for name, feed in self.graph.output_bindings.items() if name in outputs
        )
        known = {wire.target.model_dump_json(): (key, wire) for key, wire in self.interior.wires.items()}
        for key, feed, target in ends:
            source, changed = origin(*feed)
            if source is None:
                continue
            key, wire = known.get(target.model_dump_json(), (key, None))
            if wire is None or wire.source != source:
                wire = ModelWire(source=source, target=target)
            if changed == _decorated(wire, components, self.interior.attachments):
                yield key, wire
            else:
                held = (HoldAttachment(kind="hold", id="changed"),) if changed else ()
                yield key, wire.model_copy(update={"attachments": held})


def _decorated(
    wire: ModelWire, components: Mapping[str, ModelComponent], boundary: ModelPortAttachments,
) -> bool:
    """Whether the Model changes the signal between the wire's ends."""
    source = wire.source
    chain: Iterable[object] = (
        boundary.sources.get(source.port, ()) if isinstance(source, InputBoundaryEnd)
        else component.attachments.sources.get(source.port, ())
        if (component := components.get(source.component)) is not None else ()
    )
    return bool(wire.attachments) or bool(tuple(chain))
