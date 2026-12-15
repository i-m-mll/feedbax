"""The Model an evaluated graph runs, read from the graph and the Model it was changed from."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Literal

from pydantic import Field, JsonValue, TypeAdapter

from feedbax.compiler.model_document import model_input_relay
from feedbax.contracts.base import SharedModel
from feedbax.contracts.graph import ComponentSpec, GraphSpec
from feedbax.contracts.manifest import OverridePatch
from feedbax.contracts.model_address import (
    ComponentElement, ComponentPortEnd, InputBoundaryEnd, ModelAddress, OutputBoundaryEnd, PortElement, SignalSource,
    SignalTarget, WireElement,
)
from feedbax.contracts.model_attachment import is_trial_binding
from feedbax.contracts.model_document import (
    CompositeComponent, GraphInterior, HoldAttachment, LeafComponent, ModelComponent, ModelDocument, ModelPortAttachments,
    ModelPorts, ModelWire, SignalInput,
)


class EvaluatedGraph(SharedModel):
    """The graph an Evaluate runs, with what it states of its ports."""

    graph: GraphSpec
    ports: dict[str, ModelPorts] = Field(default_factory=dict)
    """The port lists that differ from the subject's Model's, each by the dotted keys of the composites that hold it:
    the Model's own by the empty text."""


def evaluated_model(model: ModelDocument, evaluated: EvaluatedGraph) -> ModelDocument:
    """``model``, the subject's, with the ports, components, wires and clock of ``evaluated``.

    A member that the graph still has keeps its name in ``model``, and a member only the graph has is named by its
    key.
    """
    graph = evaluated.graph
    ports, interior = _Scope(graph, model.ports, model.interior, evaluated.ports, root=True).read()
    if ports == model.ports and interior == model.interior and graph.step_seconds in (None, model.step_seconds):
        return model
    step = model.step_seconds if graph.step_seconds is None else graph.step_seconds
    return model.model_copy(update={"ports": ports, "interior": interior, "step_seconds": step})


def evaluated_origins(graph: GraphSpec, model: ModelDocument) -> dict[tuple[str, ...], ModelAddress]:
    """Where the Model ``graph`` runs states each member of it. What the compiler adds stands for no member alone, but
    for an input's relay."""
    origins: dict[tuple[str, ...], ModelAddress] = {}

    def visit(current: GraphSpec, owner: ModelDocument | CompositeComponent, path: tuple[str, ...]) -> None:
        at = tuple(token for name in path for token in ("subgraphs", name))
        for port in owner.ports.inputs:
            origins[(*at, "nodes", model_input_relay(port.id))] = ModelAddress(composites=path, element=PortElement(
                kind="port", end=InputBoundaryEnd(owner="inputs", port=port.id),
            ))
        for name in owner.interior.components:
            origins[(*at, "nodes", name)] = ModelAddress(composites=path, element=ComponentElement(kind="component", id=name))
        for index, wire in enumerate(current.wires):
            if (key := wire.authored_id()) in owner.interior.wires:
                origins[(*at, "wires", str(index))] = ModelAddress(composites=path, element=WireElement(kind="wire", id=key))
        for name, child in (current.subgraphs or {}).items():
            if isinstance(child, GraphSpec) and (composite := _graph_composite(owner.interior.components.get(name))):
                visit(child, composite, (*path, name))

    visit(graph, model, ())
    return origins


def port_edits(subject: ModelDocument, evaluated: ModelDocument) -> Iterator[OverridePatch]:
    """Each port list of ``evaluated`` that differs from the one ``subject`` has at the same graph, stated whole."""
    def compare(
        old: ModelDocument | CompositeComponent | None, new: ModelDocument | CompositeComponent, path: tuple[str, ...],
    ) -> Iterator[OverridePatch]:
        stated = _stated_ports(new.ports)
        if stated != _stated_ports(ModelPorts() if old is None else old.ports):
            yield OverridePatch(path=".".join((*path, "ports")), op="replace", value=stated)
        known = {} if old is None else old.interior.components
        for name, component in new.interior.components.items():
            if _graph_composite(component) is not None:
                yield from compare(_graph_composite(known.get(name)), component, (*path, "subgraphs", name))

    yield from compare(subject, evaluated, ("graph",))


def read_ports(value: object) -> ModelPorts:
    """A port list as a request states it, each port named by its key."""
    stated = _PORT_LIST.validate_python(value)
    return ModelPorts(**{
        direction: tuple(
            {"id": key, "name": key, **port} for key, port in ports.items()
        ) for direction, ports in stated.items()
    })


_PORT_LIST: TypeAdapter[dict[Literal["inputs", "outputs"], dict[str, dict[str, JsonValue]]]] = TypeAdapter(
    dict[Literal["inputs", "outputs"], dict[str, dict[str, JsonValue]]],
)


def _stated_ports(ports: ModelPorts) -> dict[str, dict[str, JsonValue]]:
    """``ports`` without their names, which are labels, or their order, which says nothing."""
    return {
        direction: {
            port.id: {"type": port.type.model_dump(mode="json", exclude_none=True)} | (
                {"default": port.default.model_dump(mode="json")}
                if isinstance(port, SignalInput) and port.default is not None else {}
            ) for port in declared
        } for direction, declared in (("inputs", ports.inputs), ("outputs", ports.outputs))
    }


def _graph_composite(component: ModelComponent | None) -> CompositeComponent | None:
    return component if (
        isinstance(component, CompositeComponent) and isinstance(component.interior, GraphInterior)
    ) else None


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
    known: ModelPorts
    interior: GraphInterior
    stated: Mapping[str, ModelPorts]
    path: tuple[str, ...] = ()
    root: bool = False

    def read(self) -> tuple[ModelPorts, GraphInterior]:
        ports = self._ports()
        components = {
            name: component for name, node in self.graph.nodes.items()
            if not self._added(name) and (component := self._component(name, node)) is not None
        }
        wires = tuple(self._wires(ports))
        # A port changes its signal on the way out only where the graph changes what each wire takes from it.
        changed = {_source_key(wire.source) for _, wire, changed in wires if changed}
        components = {
            name: component if not component.attachments.sources else component.model_copy(update={
                "attachments": component.attachments.model_copy(update={"sources": {
                    port: chain for port, chain in component.attachments.sources.items() if (name, port) in changed
                }}),
            }) for name, component in components.items()
        }
        boundary = self.interior.attachments
        if boundary.sources:
            boundary = boundary.model_copy(update={"sources": {
                port: chain for port, chain in boundary.sources.items() if (None, port) in changed
            }})
        interior = self.interior.model_copy(update={
            "components": components, "attachments": boundary,
            "wires": {key: _as_changed(wire, changed, components, boundary) for key, wire, changed in wires},
        })
        return ports, interior

    def _ports(self) -> ModelPorts:
        declared = self.stated.get(".".join(self.path), self.known)
        if not self.root:
            return declared
        # A graph calls its Model's ports by the names it was trained with, or by their keys.
        names = {port.id: port.name for port in (*self.known.inputs, *self.known.outputs)}

        def called(ports, held):
            return tuple(
                port if port.name == (name := names.get(port.id, port.id) if names.get(port.id) in held else port.id)
                else port.model_copy(update={"name": name}) for port in ports
            )

        held = self.graph.input_bindings.keys() | {
            port.name for port in self.known.inputs if port.name not in self.graph.input_bindings
            and port.id not in self.graph.input_bindings
        }
        return declared.model_copy(update={
            "inputs": called(declared.inputs, held), "outputs": called(declared.outputs, self.graph.output_ports),
        })

    def _added(self, name: str) -> bool:
        """Whether the compiler put this component in the graph. A Model lowered for its Task has some of its own."""
        return _is_generated(name) and name not in self.interior.components

    def _component(self, name: str, node: ComponentSpec) -> ModelComponent | None:
        known = self.interior.components.get(name)
        child = (self.graph.subgraphs or {}).get(name)
        if isinstance(child, GraphSpec):
            if (composite := _graph_composite(known)) is None:
                composite = CompositeComponent(kind="composite", name=name, ports=ModelPorts(), interior=GraphInterior())
            assert isinstance(composite.interior, GraphInterior)
            ports, interior = _Scope(
                child, composite.ports, composite.interior, self.stated, (*self.path, name),
            ).read()
            return composite.model_copy(update={"ports": ports, "interior": interior})
        if child is not None:
            return known if isinstance(known, CompositeComponent) else None
        if isinstance(known, LeafComponent) and known.type == node.type:
            fields = {field: node.params.get(field, value) for field, value in known.fields.items()}
            return known.model_copy(update={"fields": fields, "revision": node.revision})
        return LeafComponent(
            kind="leaf", name=name, type=node.type, revision=node.revision, fields=dict(node.params),
        )

    def _wires(self, ports: ModelPorts) -> Iterator[tuple[str, ModelWire, bool]]:
        """Each wire of the Model that the graph was compiled from, and whether the graph changes its signal."""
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
            yield key, wire, changed


def _source_key(source: SignalSource) -> tuple[str | None, str]:
    return (None if isinstance(source, InputBoundaryEnd) else source.component), source.port


def _as_changed(
    wire: ModelWire, changed: bool, components: Mapping[str, ModelComponent], boundary: ModelPortAttachments,
) -> ModelWire:
    """``wire`` saying whether its signal is changed between its ends, with a Hold where the Model's own text does not."""
    name, port = _source_key(wire.source)
    sources = boundary.sources if name is None else components[name].attachments.sources if name in components else {}
    if changed == bool(wire.attachments or sources.get(port)):
        return wire
    return wire.model_copy(update={"attachments": (HoldAttachment(kind="hold", id="changed"),) if changed else ()})
