"""Apply authored Model differences and derive executable Evaluate patches."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from feedbax.component_registry import ComponentRegistry
from feedbax.component_registry.declarations import split_lowering_metadata
from feedbax.compiler.model_document import (
    LoweredModelDocument, ModelCompilationProblem, complete_model_fields, lower_model_document,
)
from feedbax.contracts.graph import GraphSpec, StudioTaskBindingSpec
from feedbax.contracts.manifest import OverridePatch
from feedbax.contracts.model_address import AttachmentElement, FieldElement, ModelAddress, WireElement
from feedbax.contracts.model_attachment import (
    AddModelAttachment, AddModelComponent, ChangeModelAttachment, ModelAttachmentDifference, ModelDifference,
    ModelWireDifference, SetField, is_generated_attachment_node, is_trial_binding,
)
from feedbax.contracts.model_document import InterventionAttachment, ModelDocument, ModelWire, PhysicalInterior
from feedbax.contracts.model_edit import ModelEditState
from feedbax.contracts.project import Document
from feedbax.contracts.project_sweep import TrialSetField
from feedbax.contracts.task_document import TaskDocument
from feedbax.contracts.stored_model import lower_model_attachment, lower_model_component, lower_model_field_value
from feedbax.compiler.model_edit import ModelEditDraft
from feedbax.compiler.model_ports import ModelRegistryPorts


def _chain(draft: dict, address: ModelAddress, ports: ModelRegistryPorts) -> list[dict]:
    graph = draft
    for name in address.composites:
        child = graph["interior"]["components"].get(name)
        if child is None or child["kind"] != "composite":
            raise ValueError("Attachment owner composite no longer exists")
        graph = child
    element = address.element
    if isinstance(element, WireElement):
        wire = graph["interior"]["wires"].get(element.id)
        if wire is None:
            raise ValueError("Attachment owner wire no longer exists")
        return wire["attachments"]
    end = element.end
    interior = graph["interior"]
    if end.owner in {"inputs", "outputs"}:
        if not any(port["id"] == end.port for port in graph["ports"][end.owner]):
            raise ValueError("Attachment owner port no longer exists")
        direction = "sources" if end.owner == "inputs" else "sinks"
        return interior["attachments"][direction].setdefault(end.port, [])
    if end.owner == "component":
        component = interior["components"].get(end.component)
        if component is not None and end.direction in {"input", "output"}:
            present = (
                ports.port(component, end.direction, end.port) is not None if component["kind"] == "leaf"
                else any(port["id"] == end.port for port in component["ports"][end.direction + "s"])
            )
            if present:
                direction = "sources" if end.direction == "output" else "sinks"
                return component["attachments"][direction].setdefault(end.port, [])
    raise ValueError("Attachment owner port no longer exists")


def _check_attachment_site(owner: ModelAddress, difference: ModelAttachmentDifference) -> None:
    if isinstance(owner.element, WireElement) or not isinstance(difference, (AddModelAttachment, ChangeModelAttachment)):
        return
    kind = difference.attachment.kind
    end = owner.element.end
    if kind == "delay":
        raise ValueError("A delay attaches to a wire")
    if kind == "intervention" and not (end.owner == "inputs" or end.owner == "component" and end.direction == "output"):
        raise ValueError("An intervention attaches to a source port")


@dataclass
class _Chain:
    original: list[dict]
    items: dict[str, dict] = field(init=False)
    positions: dict[str, tuple[str | None, ModelAddress]] = field(default_factory=dict)
    known: set[str] = field(init=False)

    def __post_init__(self):
        self.items = {item["id"]: item for item in self.original}
        self.known = set(self.items)

    def apply(self, difference: ModelAttachmentDifference) -> None:
        address = difference.address
        identity = address.element.id
        if isinstance(difference, AddModelAttachment):
            if identity in self.known:
                raise ValueError("Attachment ID repeats on this wire or port")
            self.known.add(identity)
        elif identity not in self.items:
            raise ValueError("The addressed attachment no longer exists")
        elif not isinstance(difference, ChangeModelAttachment):
            del self.items[identity]
            self.positions.pop(identity, None)
            return
        elif self.items[identity]["kind"] != difference.attachment.kind:
            raise ValueError("Changing an attachment must preserve its kind")
        self.items[identity] = lower_model_attachment(identity, difference.attachment).model_dump(mode="json")
        if "after" in difference.model_fields_set:
            self.positions.pop(identity, None)
            self.positions[identity] = (difference.after, address)

    def finish(self) -> None:
        children = {}
        for identity, (anchor, address) in self.positions.items():
            if anchor is not None and anchor not in self.items:
                raise ModelCompilationProblem(address, f"Attachment anchor {anchor!r} no longer exists on this wire or port")
            children.setdefault(anchor, []).append(identity)
        roots = [item["id"] for item in self.original if item["id"] in self.items and item["id"] not in self.positions]
        ordered = []
        pending = [*reversed(roots), *reversed(children.get(None, ()))]
        while pending:
            identity = pending.pop()
            ordered.append(identity)
            pending.extend(reversed(children.get(identity, ())))
        if unresolved := self.items.keys() - set(ordered):
            identity = next(name for name in self.positions if name in unresolved)
            raise ModelCompilationProblem(self.positions[identity][1], "Attachment positions form an anchor cycle")
        self.original[:] = [self.items[identity] for identity in ordered]


def lower_model_difference_values(
    model: ModelDocument, components: ComponentRegistry | None, differences: tuple[ModelDifference, ...],
) -> tuple[ModelDifference, ...]:
    """Lower addressed field values before they reach the typed Model compiler."""
    lowered = []
    for item in differences:
        if isinstance(item, SetField):
            try:
                value = lower_model_field_value(model, item.address, item.value, components)
                item = item.model_copy(update={"value": value})
            except ValueError as error:
                raise ModelCompilationProblem(item.address, str(error)) from error
        lowered.append(item)
    return tuple(lowered)


def resolve_effective_model(
    model: ModelDocument, components: ComponentRegistry,
    differences: tuple[ModelDifference, ...], *, functions=None,
) -> ModelDocument:
    if not differences:
        return model
    ports = ModelRegistryPorts(components)
    edit = ModelEditDraft(ModelEditState(document=model), ports.port)
    draft = edit.document
    chains: dict[str, _Chain] = {}

    def chain_for(element: AttachmentElement, address: ModelAddress) -> _Chain:
        owner = address.model_copy(update={"element": element.parent})
        key = owner.to_text()
        if key not in chains:
            chains[key] = _Chain(_chain(draft, owner, ports))
        return chains[key]

    for difference in differences:
        address = difference.address
        element = address.element
        try:
            if isinstance(difference, AddModelComponent):
                _, graph = edit.context(address)
                if element.id in graph["components"]:
                    raise ValueError("The addressed component already exists")
                graph["components"][element.id] = lower_model_component(difference.component, components).model_dump(
                    mode="json",
                )
                continue
            if isinstance(difference, ModelWireDifference):
                _, graph = edit.context(address)
                wires = graph["wires"]
                if difference.op == "add_wire":
                    if element.id in wires:
                        raise ValueError("The addressed wire already exists")
                    wires[element.id] = ModelWire(
                        source=difference.source, target=difference.target,
                    ).model_dump(mode="json")
                else:
                    if element.id not in wires:
                        raise ValueError("The addressed wire no longer exists")
                    wires[element.id].update(
                        source=difference.source.model_dump(mode="json"),
                        target=difference.target.model_dump(mode="json"),
                    )
                continue
            if isinstance(difference, SetField):
                if not isinstance(element, FieldElement):
                    raise ValueError("A Model difference must name a field")
                attachment = None
                if isinstance(element.parent, AttachmentElement):
                    attachment = chain_for(element.parent, address).items.get(element.parent.id)
                    if attachment is None:
                        raise ValueError("The addressed attachment no longer exists")
                elif element.parent.kind == "component":
                    _, graph = edit.context(address)
                    component = graph["components"].get(element.parent.id)
                    if component is not None and component["kind"] == "leaf" and len(element.path) > 1:
                        name = element.path[1]
                        declaration = components.get(component["type"])
                        declared = declaration is not None and name in declaration.params.model.model_fields
                        _, metadata = split_lowering_metadata(component["type"], {name: difference.value}, declaration)
                        if name not in component["fields"] and not declared and name not in metadata:
                            raise ValueError("The addressed component field no longer exists")
                edit.set_field(address, difference.value, functions=functions, attachment=attachment)
                continue
            owner = address.model_copy(update={"element": element.parent})
            _check_attachment_site(owner, difference)
            chain_for(element, address).apply(difference)
        except ValueError as error:
            raise ModelCompilationProblem(address, str(error)) from error
    for chain in chains.values():
        chain.finish()
    try:
        return ModelDocument.model_validate(draft)
    except ValueError as error:
        raise ModelCompilationProblem(differences[-1].address, str(error)) from error


def without_interventions(model: ModelDocument) -> ModelDocument:
    """``model`` with no intervention on any wire or port."""
    def ports(attachments):
        if not attachments.sources:
            return attachments
        return attachments.model_copy(update={"sources": {
            port: tuple(item for item in items if not isinstance(item, InterventionAttachment))
            for port, items in attachments.sources.items()
        }})

    def interior(scope):
        components = {}
        for key, component in scope.components.items():
            changes = {"attachments": ports(component.attachments)}
            if component.kind == "composite" and not isinstance(component.interior, PhysicalInterior):
                changes["interior"] = interior(component.interior)
            components[key] = component.model_copy(update=changes)
        return scope.model_copy(update={
            "components": components, "attachments": ports(scope.attachments),
            "wires": {
                key: wire.model_copy(update={"attachments": tuple(
                    item for item in wire.attachments if not isinstance(item, InterventionAttachment)
                )})
                for key, wire in scope.wires.items()
            },
        })

    return model.model_copy(update={"interior": interior(model.interior)})


def _graph_edits(before: GraphSpec, after: GraphSpec, path=("graph",)):
    def public(graph: GraphSpec):
        return tuple((name, graph.input_bindings.get(name)) for name in graph.input_ports if not is_trial_binding(name))

    projected = {"nodes", "wires", "output_bindings", "input_bindings", "input_ports", "subgraphs"}
    if any(
        getattr(before, field) != getattr(after, field) for field in type(before).model_fields.keys() - projected
    ) or public(before) != public(after):
        raise ValueError("This Model field changes the trained graph interface or clock")
    if before.input_ports != after.input_ports:
        yield OverridePatch(path=".".join((*path, "input_ports")), op="replace", value=after.input_ports)
    for member in ("nodes", "wires", "output_bindings", "input_bindings"):
        old = getattr(before, member)
        new = getattr(after, member)
        if member == "wires":
            old = {wire.authored_id(): wire for wire in old}
            new = {wire.authored_id(): wire for wire in new}
        for name in sorted(old.keys() | new.keys()):
            previous, current = old.get(name), new.get(name)
            if previous == current:
                continue
            target = ".".join((*path, member, name))
            if (
                member == "nodes" and previous is not None and current is not None
                and previous.type == "feedbax.Subgraph"
                and previous.model_copy(update={"input_ports": current.input_ports}) == current
            ):
                yield OverridePatch(path=f"{target}.input_ports", op="replace", value=current.input_ports)
                continue
            if (
                member == "nodes" and previous is not None and current is not None
                and not is_generated_attachment_node(name, previous.type)
                and previous.model_copy(update={"params": current.params}) == current
                and previous.params.keys() <= current.params.keys()
            ):
                for parameter, value in sorted(current.params.items()):
                    if parameter not in previous.params or previous.params[parameter] != value:
                        yield OverridePatch(
                            path=f"{target}.params.{parameter}", value=value,
                            op="replace" if parameter in previous.params else "add",
                        )
                continue
            if current is None:
                yield OverridePatch(path=target, op="remove")
            else:
                value = list(current) if isinstance(current, tuple) else current.model_dump(mode="json")
                yield OverridePatch(path=target, op="add" if previous is None else "replace", value=value)
    old_children, new_children = before.subgraphs or {}, after.subgraphs or {}
    if old_children.keys() != new_children.keys():
        raise ValueError("Evaluate must retain the trained composite owners")
    for name, child in old_children.items():
        new_child = new_children[name]
        if child == new_child:
            continue
        if not isinstance(child, GraphSpec) or not isinstance(new_child, GraphSpec):
            raise ValueError("Evaluate must retain the trained physical composites")
        yield from _graph_edits(child, new_child, (*path, "subgraphs", name))


if TYPE_CHECKING:
    from feedbax.compiler.set_fields import SetOrigins, TaskFieldLabels


@dataclass(frozen=True)
class LoweredEvaluateAttachments:
    before: LoweredModelDocument
    after: LoweredModelDocument
    edits: tuple[OverridePatch, ...]
    model: ModelDocument
    task: TaskDocument | None
    set_origins: SetOrigins


def lower_evaluate_attachments(
    trained: ModelDocument, evaluated: ModelDocument, binding: StudioTaskBindingSpec | None,
    components: ComponentRegistry, differences: tuple[ModelDifference, ...], *, functions=None,
    source_graph: GraphSpec | None = None,
    trained_task: TaskDocument | None = None, evaluated_task: TaskDocument | None = None,
    sets: tuple[Mapping[str, TrialSetField], Callable[[str], Document | None]] | None = None,
    labels: TaskFieldLabels | None = None,
) -> LoweredEvaluateAttachments:
    """Derive the scoped wire/port variation that turns ``trained`` into ``evaluated`` with ``differences``.

    Raises ValueError when the change alters the trained graph's interface and no difference names it.
    """
    from feedbax.compiler.set_fields import lower_trial_interventions, lower_trial_sets

    resolved = resolve_effective_model(evaluated, components, differences, functions=functions)
    trained_names = {port.id: port.name for port in trained.ports.inputs}
    inputs = tuple(
        port.model_copy(update={"name": trained_names[port.id]}) if port.id in trained_names else port
        for port in resolved.ports.inputs
    )
    # A checkpoint keeps the runtime names it trained with. The authored IDs still identify these inputs.
    resolved = resolved.model_copy(update={"ports": resolved.ports.model_copy(update={"inputs": inputs})})
    if trained_task is not None:
        trained, _ = lower_trial_interventions(trained, trained_task, components)
    set_origins: SetOrigins = {}
    if sets is not None:
        fields, read_document = sets
        assert evaluated_task is not None and functions is not None
        resolved, evaluated_task, set_origins = lower_trial_sets(
            resolved, evaluated_task, fields, read_document, components, functions=functions,
            pair_listed_trials=True, labels=labels,
        )
    elif evaluated_task is not None:
        resolved, evaluated_task = lower_trial_interventions(resolved, evaluated_task, components, labels=labels)
    # Placement edits apply before Evaluate pairs the defaulted relays with its own Task.
    supplied = frozenset(
        name for name in source_graph.input_bindings if not is_trial_binding(name)
    ) if source_graph is not None else frozenset()
    before = lower_model_document(complete_model_fields(trained, components), components, binding, supplied_inputs=supplied)
    after = lower_model_document(complete_model_fields(resolved, components), components, binding, supplied_inputs=supplied)
    try:
        derived = tuple(sorted(_graph_edits(before.graph, after.graph), key=lambda edit: edit.path))
    except ValueError as error:
        if not differences:
            raise
        raise ModelCompilationProblem(differences[-1].address, str(error)) from error
    return LoweredEvaluateAttachments(before, after, derived, resolved, evaluated_task, set_origins)
