"""One Set drawn on one step's Model: its entries, their members and variables, and each change they make."""

from __future__ import annotations

from collections.abc import Iterator

from pydantic import ValidationError

from feedbax.compiler.model_ports import ModelRegistryPorts
from feedbax.compiler.model_signals import _display_port_label
from feedbax.compiler.set_fields import TrialSwitchRefusal, trial_switch_refusals
from feedbax.component_registry import ComponentRegistry
from feedbax._recent import Recent
from feedbax.contracts.identity import content_key
from feedbax.contracts.member_family import FamilyProblem, family_selections
from feedbax.contracts.model_address import (
    AttachmentElement, ComponentElement, ComponentPortAddress, ComponentPortEnd, FieldElement, GraphElement,
    InputBoundaryEnd, ModelAddress, PhysicalConnectionElement, PortElement, WireElement,
)
from feedbax.contracts.model_document import CompositeComponent, InterventionAttachment, ModelDocument
from feedbax.contracts.project import (
    DifferenceNotApplied, Project, OrderDocumentMembers, Payload, RemoveDocumentValue, diff, json_pointer_parts, member_name,
    step_set_fields,
)
from feedbax.contracts.project_storage import apply_document_differences
from feedbax.contracts.request_specs import DocumentTrainingConfig
from feedbax.contracts.set_document import SetDocument, SetEntry, composed_set, read_set, step_models, step_training
from feedbax.contracts.train_settings import authored_train_settings_model, setting_schema_node
from feedbax.contracts.training_document import TRAINING_DOCUMENT_KEYS, TRAINING_DOCUMENT_SCHEMA_ID
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID, StoredModelDocument, model_keyed_collection
from feedbax.contracts.studio_sets import (
    SetChangeMark, StudioEntryKeys, StudioSetChange, StudioSetIndex, StudioSetIndexValue, StudioSetTrialFit,
    StudioSetTrialFitRequest, StudioSetVariable, StudioSetView, StudioSetViewEntry, StudioSetViewModel,
    StudioSetViewRequest,
)

from feedbax.planner.project_plan import RunKey
from feedbax.project_location import ProjectFolderInvalid

IN_TRIALS_PROBLEM = "This step uses the Set in trials, and this change applies only between runs."
MISSING_PROBLEM = "The Model this step reads does not have this part."
TRAINING_IN_TRIALS_PROBLEM = "This step uses the Set in trials, and a change of training applies only between runs."
NOT_TRAIN_PROBLEM = "Only a Train step has training to change."
MISSING_SETTING_PROBLEM = "The training this step reads does not have this setting."
_CONTAINERS = {"components", "wires", "connections", "attachments", "sources", "sinks", "inputs", "outputs", "physical"}


def set_view(folders, project_id: str, body: StudioSetViewRequest, components: ComponentRegistry) -> StudioSetView:
    """Read the Set ``body.set`` alone, and the step's Model; build only the entries asked for, and compile only the
    step, and only for a selection of its runs, whose uses of the Set in trials are read from its plan."""
    project, document = _shown_set(folders, project_id, body)
    keys = list(document.entries)
    if isinstance(body.entries, StudioEntryKeys):
        positions = {key: ordinal for ordinal, key in enumerate(keys)}
        shown = [(positions[key], key) for key in dict.fromkeys(body.entries.keys) if key in positions]
    else:
        stop = len(keys) if body.entries.count is None else body.entries.first + body.entries.count
        shown = list(enumerate(keys))[body.entries.first:stop]
    in_trials = _in_trials(folders, project_id, project, body)
    training = _Training(step_training(project, body.step), folders.registries.training_methods)
    labels: dict[str, None] = {}
    for entry in document.entries.values():
        labels.update(dict.fromkeys(variable.label for variable in entry.task_variables.values()))
    drawn = _drawn(project, body.step, components)
    return StudioSetView(
        set=body.set, label=project.documents[body.set].label, count=len(keys), variable_labels=list(labels),
        models=[StudioSetViewModel(
            document=name, label=project.documents[name].label if len(drawn) > 1 else None,
            entries=[
                _entry(ordinal, key, document.entries[key], base, training, in_trials) for ordinal, key in shown
            ],
        ) for name, base in drawn],
    )


def set_trial_fit(folders, project_id: str, body: StudioSetTrialFitRequest, components: ComponentRegistry) -> StudioSetTrialFit:
    """How many of the Set's entries make no change that applies only between runs, on every Model the step reads."""
    project, document = _shown_set(folders, project_id, body)
    between = entries_between_runs(project, body.step, body.set, components)
    return StudioSetTrialFit(entries=len(document.entries), fitting=len(document.entries) - len(between))


def _shown_set(folders, project_id: str, body: StudioSetViewRequest | StudioSetTrialFitRequest) -> tuple[Project, SetDocument]:
    project = folders.read(project_id, revision=body.revision).project
    if body.step not in project.steps:
        raise ProjectFolderInvalid("The step no longer exists.")
    try:
        return project, read_set(project.documents.get, body.set)
    except ValueError as error:
        raise ProjectFolderInvalid(f"{member_name(project.documents, body.set)} cannot be read as a Set.") from error


def _in_trials(folders, project_id: str, project: Project, body: StudioSetViewRequest) -> bool:
    """Whether the step, or the selected runs where ``body.run`` is given, use the Set in trials."""
    if body.run is None:
        uses = step_set_fields(project.steps, body.step)
    else:
        key = RunKey(body.run.variant, body.run.step, body.run.row)
        if key.step != body.step:
            raise ProjectFolderInvalid("The selected runs changed.")
        plan = folders.read_plan(project_id, revision=body.revision, steps={(key.variant, key.step)}).plan
        uses = plan.run_set_fields(key)
    return any(field.axis.set == body.set for field in uses.values())


_MODELS: Recent[tuple, _Model] = Recent(64)
"""Models a Set is drawn on, lowered, by their content."""
_CHANGES: Recent[tuple, tuple[StudioSetChange, ...]] = Recent(4096)
"""An entry's changes of a Model, by the Model's content, the entry's differences and whether the Set is in trials."""


def _drawn(project: Project, step: str, components: ComponentRegistry) -> list[tuple[str | None, _Model | None]]:
    """Each Model the step's runs read, lowered once for each content, or one draw on no Model."""
    drawn: list[tuple[str | None, _Model | None]] = []
    for name, payload in step_models(project, step):
        key = (components, content_key(payload))
        if (model := _MODELS.get(key)) is None:
            model = _Model(payload, components, key[1])
            _MODELS.put(key, model)
        drawn.append((name, model))
    return drawn or [(None, None)]


class _Model:
    def __init__(self, payload: Payload, components: ComponentRegistry, key):
        self.payload = payload
        self.components = components
        self.key = key
        self.lowered = StoredModelDocument.model_validate(payload).lower(components)
        self.ports = ModelRegistryPorts(components)


def _entry(
    ordinal: int, key: str, entry: SetEntry, base: _Model | None, training: _Training, in_trials: bool,
) -> StudioSetViewEntry:
    stored = entry.model_dump(mode="json")
    problems: list[str] = []
    indices = []
    for name, rule in (stored.get("over") or {}).items():
        if isinstance(rule, dict):
            values = [
                StudioSetIndexValue(key=value_key, label=value.get("label") or value_key, value=value["value"])
                if isinstance(value, dict) else StudioSetIndexValue(key=value_key, label=value_key, value=value)
                for value_key, value in rule.items()
            ]
            indices.append(StudioSetIndex(name=name, values=values))
        else:
            indices.append(StudioSetIndex(name=name, rule=rule))
    count = None
    if entry.over is not None:
        try:
            count = sum(1 for _ in family_selections(key, entry, unique_labels=True))
        except FamilyProblem as error:
            place = next((index for index in indices if error.path[:2] == ("over", index.name)), None)
            if place is not None:
                place.problem = str(error)
            else:
                problems.append(str(error))
    seen: set[str] = set()
    variables = []
    for variable_key, variable in entry.task_variables.items():
        twice = variable.label in seen
        seen.add(variable.label)
        variables.append(StudioSetVariable(
            key=variable_key, variable=variable,
            initializes=[field for field, linked in entry.task_links.items() if linked == variable_key],
            problem="Another variable of this entry has this name." if twice else None,
        ))
    changes = list(_kept_changes(entry, base, in_trials)) if base is not None else []
    if any(change.problem == MISSING_PROBLEM for change in changes):
        problems.append("The Model this step reads does not have a part this entry changes.")
    if any(change.problem == IN_TRIALS_PROBLEM for change in changes):
        problems.append("This step uses the Set in trials, and this entry changes the Model between runs.")
    changes += training.changes(entry, in_trials)
    return StudioSetViewEntry(
        ordinal=ordinal, key=key, label=entry.label, over=indices, combination=entry.combination,
        member_names=entry.member_label, member_count=count, variables=variables, changes=changes, problems=problems,
    )


def _kept_changes(entry: SetEntry, base: _Model, in_trials: bool) -> tuple[StudioSetChange, ...]:
    if not entry.differences:
        return ()
    key = (base.components, base.key, content_key(entry.differences), in_trials)
    if (changes := _CHANGES.get(key)) is None:
        changes = tuple(_changes(entry, base, in_trials))
        _CHANGES.put(key, changes)
    return changes


def _changes(entry: SetEntry, base: _Model, in_trials: bool) -> list[StudioSetChange]:
    try:
        applied = apply_document_differences(STORED_MODEL_DOCUMENT_SCHEMA_ID, base.payload, entry.differences)
    except DifferenceNotApplied as error:
        return [
            _named(base.lowered, base.ports, address, mark, between_runs=False, problem=MISSING_PROBLEM if path == error.path else None)
            for path, address, mark in _marked(base.payload, {
                path: record for path, record in entry.differences.items()
            })
        ]
    variant = StoredModelDocument.model_validate(applied).lower(base.components)
    refusals = trial_switch_refusals(base.lowered, variant, base.components)
    changes = []
    for _, address, mark in _marked(base.payload, diff(base.payload, applied, keyed_collection=model_keyed_collection)):
        between = _between_runs(address, refusals)
        changes.append(_named(
            base.lowered if mark == "removed" else variant, base.ports, address, mark, between_runs=between,
            problem=IN_TRIALS_PROBLEM if between and in_trials else None,
        ))
    return changes


class _Training:
    """The training of the Train step that reads a Set, which names its entries' changes of training by label."""

    def __init__(self, payload: Payload | None, methods):
        self.methods = methods
        self.document = {key: payload[key] for key in TRAINING_DOCUMENT_KEYS if key in payload} if payload else None
        method = self._method(self.document.get("method")) if self.document else None
        if method is not None and isinstance(self.document.get("settings"), dict):
            # A setting equal to its default is not stored; its entry's change is named against its effective value.
            try:
                settings = authored_train_settings_model(method.settings_model).model_validate(self.document["settings"])
                self.document["settings"] = settings.model_dump(mode="json")
            except ValidationError:
                pass

    def changes(self, entry: SetEntry, in_trials: bool) -> list[StudioSetChange]:
        if not entry.training:
            return []
        if self.document is None:
            return [self._change(path, None, None, NOT_TRAIN_PROBLEM) for path in entry.training]
        try:
            applied = apply_document_differences(TRAINING_DOCUMENT_SCHEMA_ID, self.document, entry.training)
        except DifferenceNotApplied as error:
            return [
                self._change(path, None, None, MISSING_SETTING_PROBLEM if path == error.path else None)
                for path in entry.training
            ]
        return [
            self._change(path, self.document, applied, TRAINING_IN_TRIALS_PROBLEM if in_trials else None)
            for path in entry.training
        ]

    def _change(self, path: str, before: Payload | None, after: Payload | None, problem: str | None) -> StudioSetChange:
        parts = json_pointer_parts(path)
        mark = (
            "removed" if after is not None and not _present(after, parts)
            else "changed" if before is not None and _present(before, parts) else "added"
        )
        record = after if after is not None and mark != "removed" else before or self.document or {}
        name, value = self._named(parts, record)
        return StudioSetChange(mark=mark, name=name, value=value, between_runs=True, problem=problem)

    def _named(self, parts: tuple[str, ...], record: Payload) -> tuple[str, str | None]:
        """The labels of the setting at ``parts`` and the label of its value in ``record``, where it has one."""
        root, *below = parts
        method = self._method(record.get("method"))
        if root == "method":
            return "Method", (method.label or None) if method is not None and not below else None
        if root == "training_config":
            schema = DocumentTrainingConfig.model_json_schema()
        elif method is not None:
            schema = authored_train_settings_model(method.settings_model).model_json_schema()
        else:
            schema = {}
        node: dict = schema
        held = record.get(root)
        names = []
        value = None
        for part in below:
            declared = node.get("properties", {}).get(part)
            if declared is None:
                return " › ".join(names) or "Settings", None
            names.append(declared.get("title") or part.replace("_", " ").capitalize())
            held = held.get(part) if isinstance(held, dict) else None
            chosen = setting_schema_node(schema, declared, held)
            value = (
                chosen.get("title") if isinstance(held, dict) and _tagged(schema, declared)
                else _number(held)
            )
            node = chosen
        return " › ".join(names) or ("Run controls" if root == "training_config" else "Settings"), value

    def _method(self, key):
        if not isinstance(key, str) or self.methods is None or key not in self.methods.keys():
            return None
        return self.methods.resolve(key)


def _tagged(schema: dict, node: dict) -> bool:
    """The setting declared by ``node`` holds one of several tagged classes, named by its title."""
    while "$ref" in node:
        node = schema["$defs"][node["$ref"].rsplit("/", 1)[-1]] | {k: v for k, v in node.items() if k != "$ref"}
    members = [member for member in node.get("anyOf", ()) if member.get("type") != "null"]
    return "discriminator" in node or len(members) == 1 and _tagged(schema, members[0])


def _number(value) -> str | None:
    return str(value) if type(value) in (int, float) else None


def _between_runs(address: ModelAddress, refusals: tuple[TrialSwitchRefusal, ...]) -> bool:
    path = address.stored_path()
    for refusal in refusals:
        refused = refusal.address.stored_path()
        if path[:len(refused)] == refused or refused[:len(path)] == path:
            return True
    return False


def _marked(base: Payload, differences) -> list[tuple[str, ModelAddress, SetChangeMark]]:
    """Each changed element of the Model once, with its mark, in the order of the differences."""
    found: dict[str, tuple[str, ModelAddress, SetChangeMark]] = {}
    for path, record in differences.items():
        if isinstance(record, OrderDocumentMembers):
            continue
        value = None if isinstance(record, RemoveDocumentValue) else record.value
        for parts, mark in _elements(base, json_pointer_parts(path), value, isinstance(record, RemoveDocumentValue)):
            address = _element(ModelAddress.at_stored_path(parts))
            text = address.to_text()
            if text not in found or found[text][2] == "changed" and mark != "changed":
                found[text] = (path, address, mark)
    return list(found.values())


def _elements(base: Payload, parts: tuple[str, ...], value, removed: bool) -> Iterator[tuple[tuple[str, ...], SetChangeMark]]:
    """The elements a write of ``value`` at ``parts`` adds, changes or removes; a write of a whole collection is a write
    of each of its members."""
    if parts and parts[-1] in _CONTAINERS and (isinstance(value, dict) or removed):
        before = _at(base, parts)
        after = {} if removed else value
        for key in (before if isinstance(before, dict) else {}).keys() | after.keys():
            if key not in after:
                yield from _elements(base, (*parts, key), None, True)
            elif not isinstance(before, dict) or key not in before or before[key] != after[key]:
                yield from _elements(base, (*parts, key), after[key], False)
        return
    present = _present(base, parts)
    yield parts, "removed" if removed else "changed" if present else "added"


def _at(payload, parts):
    value = payload
    for part in parts:
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _present(payload, parts) -> bool:
    value = payload
    for part in parts:
        if not isinstance(value, dict) or part not in value:
            return False
        value = value[part]
    return True


def _element(address: ModelAddress) -> ModelAddress:
    """The element a changed member belongs to: a component's field stays a field, anything else is its element."""
    element = address.element
    if isinstance(element, FieldElement) and not isinstance(element.parent, GraphElement) and not (
        isinstance(element.parent, ComponentElement) and element.path[:1] == ("fields",) and len(element.path) > 1
    ):
        return address.model_copy(update={"element": element.parent})
    return address


def _named(
    model: ModelDocument, ports: ModelRegistryPorts, address: ModelAddress, mark: SetChangeMark, *,
    between_runs: bool, problem: str | None,
) -> StudioSetChange:
    owner, path = model, []
    for name in address.composites:
        component = owner.interior.components.get(name) if owner is not None else None
        path.append(component.name if component is not None else name)
        owner = component if isinstance(component, CompositeComponent) else None
    element = address.element
    attachment = None
    field: list[str] = []
    if isinstance(element, AttachmentElement):
        attachment = _attachment_kind(owner, element)
        element = element.parent
    if isinstance(element, FieldElement) and isinstance(element.parent, ComponentElement):
        field = list(element.path[1:])
        element = element.parent
    text = _element_name(owner, element, ports) if owner is not None else _fallback(element)
    return StudioSetChange(
        address=address, mark=mark, name=" › ".join((*path, text)) if text else " › ".join(path),
        attachment=attachment, field=field, between_runs=between_runs, problem=problem,
    )


def _attachment_kind(owner, element: AttachmentElement) -> str | None:
    if owner is None:
        return None
    parent = element.parent
    if isinstance(parent, WireElement):
        wire = owner.interior.wires.get(parent.id)
        chain = wire.attachments if wire is not None else ()
    else:
        end = parent.end
        if isinstance(end, InputBoundaryEnd):
            chain = owner.interior.attachments.sources.get(end.port, ())
        elif isinstance(end, ComponentPortAddress):
            component = owner.interior.components.get(end.component)
            sides = component.attachments if component is not None else None
            chain = (sides.sources if end.direction == "output" else sides.sinks).get(end.port, ()) if sides else ()
        else:
            chain = owner.interior.attachments.sinks.get(end.port, ())
    item = next((item for item in chain if item.id == element.id), None)
    if isinstance(item, InterventionAttachment):
        return item.operation
    return item.kind if item is not None else None


def _end_name(owner, end, direction: str, ports: ModelRegistryPorts) -> str:
    try:
        label = _display_port_label(owner, end, direction, ports)
    except (KeyError, ValueError):
        label = None
    if isinstance(end, ComponentPortEnd | ComponentPortAddress):
        component = owner.interior.components.get(end.component)
        return f"{component.name if component is not None else end.component}.{label or end.port}"
    return label or end.port


def _element_name(owner, element, ports: ModelRegistryPorts) -> str:
    if isinstance(element, ComponentElement):
        component = owner.interior.components.get(element.id)
        return component.name if component is not None else element.id
    if isinstance(element, WireElement):
        wire = owner.interior.wires.get(element.id)
        if wire is None:
            return element.id
        return f"{_end_name(owner, wire.source, 'output', ports)} → {_end_name(owner, wire.target, 'input', ports)}"
    if isinstance(element, PortElement):
        end = element.end
        if isinstance(end, ComponentPortAddress):
            return _end_name(
                owner, ComponentPortEnd(owner="component", component=end.component, port=end.port), end.direction, ports,
            )
        return _end_name(owner, end, "input" if isinstance(end, InputBoundaryEnd) else "output", ports)
    if isinstance(element, PhysicalConnectionElement):
        return element.id
    return ""


def _fallback(element) -> str:
    return getattr(element, "id", "")


_BETWEEN_RUNS: Recent[tuple, tuple[str, ...]] = Recent(256)
"""The labels of a Set's entries that change something only between runs, by the Set's content and its Models'."""


def entries_between_runs(project, step: str, name: str, components: ComponentRegistry) -> list[str]:
    """The labels of the Set's entries with a change that applies only between runs on one of the step's Models. A
    family is judged by its rule: where a change applies follows the place it changes, not the value."""
    set_key, document = composed_set(project.documents.get, name)
    bases = [base for _, base in _drawn(project, step, components) if base is not None]
    key = (components, set_key, tuple(base.key for base in bases))
    if (labels := _BETWEEN_RUNS.get(key)) is None:
        labels = tuple(
            entry.label for entry in document.entries.values()
            if entry.training or any(change.between_runs for base in bases for change in _kept_changes(entry, base, False))
        )
        _BETWEEN_RUNS.put(key, labels)
    return list(labels)
