"""Set documents: named lists of entries, each a difference of the Model a step reads, of a Train step's training,
or both, used across runs or (Model differences only) in trials."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

from pydantic import Field, ValidationError, model_validator

from feedbax._recent import Recent
from feedbax.contracts.identity import content_key
from feedbax.contracts.base import StrictModel, diagnostic_detail
from feedbax.contracts.loaded_model import LOADED_MODEL_SCHEMA_ID
from feedbax.contracts.member_family import FamilyProblem, StoredNamedFamilyMember, expand_members
from feedbax.contracts.step_kinds import STEP_KINDS
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID
from feedbax.contracts.project import (
    DifferenceNotApplied, Document, EditDifferences, LoadedModelDocument, Payload, Project, RemoveDocumentValue,
    SetDocumentValue, check_disjoint, json_pointer_parts,
)
from feedbax.contracts.project_inputs import (
    InitialModelReference, LoadedModelReference, NonemptyText, StepReference, step_selections,
)
from feedbax.contracts.project_resolution import ProjectDiagnostic, ResolvedStep, compose_document, compose_step
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.project_sweep import (
    AxisCondition, AxisValue, NamedAxis, RemoveValue, SetAxis, SetValue, Sweep, SweepExpansionCode,
    SweepCoordinate, SweepExpansionError, sweep_value_labels,
)
from feedbax.contracts.stored_members import StoredMembers
from feedbax.contracts.task_document import StoredTaskAdditions
from feedbax.contracts.training_document import TRAINING_DOCUMENT_KEYS

SET_DOCUMENT_SCHEMA_ID = "feedbax.set_document.v2"
MODEL_SLOT = "payload.trial_documents.model"
"""Where a Train or Evaluate step reads its Model document."""


class SetEntry(StoredTaskAdditions, StoredNamedFamilyMember):
    label: NonemptyText
    differences: EditDifferences = Field(default_factory=dict)
    """Differences of the Model the step reads."""
    training: EditDifferences = Field(default_factory=dict)
    """Differences of a Train step's method, settings and run controls, as pointers into a training document."""

    @model_validator(mode="after")
    def _disjoint(self) -> SetEntry:
        check_disjoint(self.differences)
        check_disjoint(self.training)
        for path in self.training:
            if json_pointer_parts(path)[0] not in TRAINING_DOCUMENT_KEYS:
                raise ValueError(f"{path} is not a Train step's method, settings or run controls")
        return self


class SetDocument(StrictModel):
    entries: StoredMembers[SetEntry]

    @property
    def changes_training(self) -> bool:
        """Some entry changes a Train step's training, which applies only across runs of a Train step."""
        return any(entry.training for entry in self.entries.values())


TRAINING_SET_PROBLEM = "Entries that change training apply only across the runs of a Train step."


class SetMisfit(ValueError):
    """An entry whose difference at ``path`` does not apply to the Model."""

    def __init__(self, entry: str, path: str, detail: str):
        self.entry = entry
        self.path = path
        super().__init__(f"entry {entry!r} at {path}: {detail}")


def _payload_prefix(model: str) -> str:
    return f"documents.{model}.payload."


def entry_pointer(model: str, target: str) -> str:
    """The pointer into the Model payload that an inline axis patch ``target`` writes."""
    prefix = _payload_prefix(model)
    if not target.startswith(prefix):
        raise ValueError(f"{target!r} is not a patch into the payload of {model}")
    return pointer(tuple(target.removeprefix(prefix).split(".")))


def _target(model: str, path: str) -> str:
    parts = json_pointer_parts(path)
    if any(not part or "." in part for part in parts):
        raise ValueError(f"{path!r} has a key an inline axis cannot name")
    return _payload_prefix(model) + ".".join(parts)


def _present(payload: Payload, path: str) -> bool:
    value: object = payload
    for part in json_pointer_parts(path):
        if not isinstance(value, dict) or part not in value:
            return False
        value = value[part]
    return True


def check_fit(document: SetDocument, payload: Payload) -> None:
    """Raise SetMisfit for the first entry whose differences do not apply to ``payload``."""
    from feedbax.contracts.project_storage import apply_document_differences

    for key, entry in document.entries.items():
        try:
            apply_document_differences(STORED_MODEL_DOCUMENT_SCHEMA_ID, payload, entry.differences)
        except DifferenceNotApplied as error:
            raise SetMisfit(key, error.path, str(error)) from error


def _write(difference: SetDocumentValue | RemoveDocumentValue, present: bool) -> SetValue | RemoveValue:
    if isinstance(difference, SetDocumentValue):
        return SetValue(value=difference.value, op="replace" if present else "add")
    return RemoveValue(op="remove")


def axis_from_set(
    document: SetDocument, model: str, payload: Payload, where: AxisCondition | None = None, *,
    training: Payload | None = None,
) -> NamedAxis:
    """The inline axis that applies each entry's differences to ``payload``, the Model document ``model``, and its
    training differences to ``training``, the payload of the Train step that reads the Set.

    Raises ValueError when an entry changes training and no Train step reads the Set.
    """
    if document.changes_training and training is None:
        raise ValueError(TRAINING_SET_PROBLEM)
    values = {}
    for member in expand_members(document.entries, unique_labels=True):
        key, entry = member.key, member.value
        patches = {
            _target(model, path): _write(difference, _present(payload, path))
            for path, difference in entry.differences.items()
        } | {
            # A setting is replaced over the method's declared defaults, which the plan exposes for it.
            ".".join(json_pointer_parts(path)): _write(
                difference, json_pointer_parts(path)[0] == "settings" or _present(training, path),
            )
            for path, difference in entry.training.items() if training is not None
        }
        value = AxisValue(
            label=entry.label, patches=patches, task_variables=entry.task_variables, task_links=entry.task_links,
        )
        value._set_source_key = member.source_key
        value._set_source_label = document.entries[member.source_key].label
        values[key] = value
    return NamedAxis(values=values) if where is None else NamedAxis(values=values, where=where)


def set_from_axis(axis: NamedAxis, model: str, *, train: bool = False) -> SetDocument:
    """The Set document holding an inline axis's patches into ``model``'s payload as differences, and, on a Train
    step, its patches of the method, settings and run controls as training differences."""
    entries = {}
    values = ((key, value) for key, value in axis.values.items() if value is not None)
    for number, (key, value) in enumerate(values, 1):
        if value.value is not None:
            raise ValueError(f"value {key!r} carries a coordinate value a set entry cannot hold")
        differences: EditDifferences = {}
        training: EditDifferences = {}
        for target, write in value.patches.items():
            if write is None:
                continue
            difference = (
                SetDocumentValue(value=write.value) if isinstance(write, SetValue) else RemoveDocumentValue(op="remove")
            )
            parts = tuple(target.split("."))
            if train and parts[0] in TRAINING_DOCUMENT_KEYS:
                training[pointer(parts)] = difference
            else:
                differences[entry_pointer(model, target)] = difference
        coordinate = SweepCoordinate(key, value.label, number=number, explicit_null="value" in value.model_fields_set)
        _, label = sweep_value_labels(coordinate)
        entries[key] = SetEntry(
            label=label, differences=differences, training=training,
            task_variables=value.task_variables, task_links=value.task_links,
        )
    return SetDocument(entries=entries)


SETS: Recent[bytes, SetDocument] = Recent(256)
"""Set documents by the content of their composed payload."""


def read_set(read_document: Callable[[str], Document | None], name: str) -> SetDocument:
    """The composed Set document ``name``; raises ValueError when it is missing or not a Set."""
    return composed_set(read_document, name)[1]


def composed_set(read_document: Callable[[str], Document | None], name: str) -> tuple[bytes, SetDocument]:
    """The composed Set document ``name`` and the key of its content, shared with every reader of the same content.

    Raises ValueError when it is missing or not a Set.
    """
    composed = compose_document(read_document, name)
    if isinstance(composed, ProjectDiagnostic) or composed.schema_id != SET_DOCUMENT_SCHEMA_ID:
        if isinstance(composed, ProjectDiagnostic):
            raise ValueError(f"Set {name!r}: {composed.detail}")
        raise ValueError(f"{composed.label} is not a Set document")
    key = content_key(composed.payload)
    if (document := SETS.get(key)) is None:
        try:
            document = SetDocument.model_validate(composed.payload)
        except ValidationError as error:
            raise ValueError(f"{composed.label}: {diagnostic_detail(error)}") from error
        SETS.put(key, document)
    return key, document


class SetProblem(SweepExpansionError):
    """A Set axis blocked by content at an authored location in the Set."""

    def __init__(self, document: str, location: tuple[str, ...], path: str, detail: str):
        super().__init__(SweepExpansionCode.INVALID_SET, f"{path}.set", detail)
        self.document = document
        self.location = location


def resolve_set_axes(
    sweep: Sweep | None, read_document: Callable[[str], Document | None], model: tuple[str, Payload] | None,
    training: Payload | None = None,
) -> dict[str, NamedAxis]:
    """Each set axis of ``sweep`` as its inline axis against the step's Model document ``model`` and, on a Train
    step, its payload ``training``.

    Raises SweepExpansionError on the axis whose set is missing, does not fit, or has no Model to apply to.
    """
    resolved = {}
    for name, axis in (sweep.axes if sweep is not None else {}).items():
        if not isinstance(axis, SetAxis):
            continue
        path = f"sweep.axes.{name}"
        try:
            document = read_set(read_document, axis.set)
            if not document.entries and not axis.optional:
                raise SetProblem(axis.set, ("entries",), path, "A required Set has no entries.")
            if model is None:
                raise ValueError("the step reads no Model document")
            check_fit(document, model[1])
            authored = read_document(axis.set)
            assert authored is not None
            resolved[name] = axis_from_set(document, *model, axis.where, training=training).model_copy(
                update={"optional": axis.optional, "label": axis.label or authored.label},
            )
        except SetProblem:
            raise
        except SetMisfit as error:
            raise SetProblem(axis.set, ("entries", error.entry, "differences", error.path), path, str(error)) from error
        except FamilyProblem as error:
            raise SetProblem(axis.set, ("entries", error.source_key, *error.path), path, str(error)) from error
        except ValueError as error:
            raise SweepExpansionError(SweepExpansionCode.INVALID_SET, f"{path}.set", str(error)) from error
    return resolved


MODELS_DIFFER = "The members of its subject read different Models."


class ModelsDiffer(SweepExpansionError):
    """The members of an Evaluate's subject read different Model documents, so a Set has no one Model to apply to."""

    def __init__(self, path: str = "inputs.subject"):
        super().__init__(SweepExpansionCode.INVALID_SET, path, MODELS_DIFFER)


type StepModel = tuple[str, Payload]
"""A Model document's key, and its composed content."""

type _Selection = InitialModelReference | LoadedModelReference


def reference_model(subject: _Selection, read_document: Callable[[str], Document | None]) -> StepModel | None:
    """The Model document that one document selection reads: the document itself, or a Loaded Model's Model."""
    source = subject.source
    if source.pointer is not None or source.unresolved:
        return None
    name = source.document
    if isinstance(subject, LoadedModelReference):
        loaded = compose_document(read_document, name)
        if isinstance(loaded, ProjectDiagnostic) or loaded.schema_id != LOADED_MODEL_SCHEMA_ID:
            return None
        model = LoadedModelDocument.model_validate(loaded.payload).model
        if model.pointer is not None or model.unresolved:
            return None
        name = model.document
    root = compose_document(read_document, name)
    if isinstance(root, ProjectDiagnostic) or root.schema_id != STORED_MODEL_DOCUMENT_SCHEMA_ID:
        return None
    return (name, root.payload) if isinstance(root.payload, dict) else None


def _distinct(models: Iterable[StepModel | None]) -> tuple[StepModel, ...]:
    """The distinct Model documents, by key, of ``models``; empty when one of them is None."""
    found: dict[str, StepModel] = {}
    for model in models:
        if model is None:
            return ()
        found.setdefault(model[0], model)
    return tuple(found.values())


def _one(models: tuple[StepModel, ...], path: str) -> StepModel | None:
    if len(models) > 1:
        raise ModelsDiffer(path)
    return models[0] if models else None


def document_subject_models(
    resolved: ResolvedStep, read_document: Callable[[str], Document | None],
) -> tuple[StepModel, ...]:
    """Each Model document the members of an Evaluate's document subject read; empty for a subject of steps, or
    when a member reads none."""
    subject = resolved.inputs.get("subject")
    selections = subject if isinstance(subject, list) else [subject]
    if not selections or not all(isinstance(item, InitialModelReference | LoadedModelReference) for item in selections):
        return ()
    models: dict[tuple[str, str], StepModel | None] = {}
    for item in selections:
        at = (item.kind, item.source.document)
        if at not in models:
            models[at] = reference_model(item, read_document)
    return _distinct(models.values())


def document_subject_model(
    resolved: ResolvedStep, read_document: Callable[[str], Document | None], path: str = "inputs.subject",
) -> StepModel | None:
    """The Model document every member of an Evaluate's document subject reads; None for a subject of steps.

    Raises ModelsDiffer at ``path`` when its members read different Models.
    """
    return _one(document_subject_models(resolved, read_document), path)


def step_models(project: Project, step: str, _active: frozenset[str] = frozenset()) -> tuple[StepModel, ...]:
    """Each Model document the runs of a Train or Evaluate step read: the one it names itself, else those the
    selections of its subject read; empty when a run reads none."""
    authored = project.steps.get(step)
    if step in _active or authored is None or authored.kind not in ("train", "evaluate"):
        return ()
    template = compose_step(project, step)
    resolved = template if isinstance(template, ProjectDiagnostic) else template.resolve()
    if isinstance(resolved, ProjectDiagnostic):
        return ()
    model = model_slot(resolved.payload, resolved.document_ids, resolved.document_pointers)
    if model is not None or authored.kind != "evaluate":
        return (model,) if model is not None else ()
    subject = resolved.inputs.get("subject")
    selections = step_selections(subject) if isinstance(subject, StepReference | list) else ()
    if not selections:
        return document_subject_models(resolved, project.documents.get)
    active = _active | {step}
    read = [step_models(project, name, active) for name in dict.fromkeys(item.step for item in selections)]
    return () if not all(read) else _distinct(model for models in read for model in models)


def step_model(project: Project, step: str) -> StepModel | None:
    """The one Model document every run of a Train or Evaluate step reads; None when there is none.

    Raises ModelsDiffer when the selections of its subject read different Models.
    """
    return _one(step_models(project, step), "inputs.subject")


def step_training(project: Project, step: str) -> Payload | None:
    """The resolved payload of a Train step, which its Sets' training differences apply to; None for another step."""
    if project.steps[step].kind != "train":
        return None
    template = compose_step(project, step)
    resolved = template if isinstance(template, ProjectDiagnostic) else template.resolve()
    return None if isinstance(resolved, ProjectDiagnostic) else resolved.payload


def model_slot(
    payload: Payload, document_ids: Mapping[str, str], document_pointers: Mapping[str, str],
) -> tuple[str, Payload] | None:
    """The whole Model document a resolved step payload reads, with its content."""
    path = "payload." + ".".join(trial_model_path(payload))
    name = document_ids.get(path)
    slots = payload.get("trial_documents", payload)
    content = slots.get("model") if isinstance(slots, dict) else None
    if name is None or path in document_pointers or not isinstance(content, dict):
        return None
    return name, content


def trial_model_path(payload: Payload) -> tuple[str, ...]:
    """The Model slot of a Train or Synthesize payload."""
    return ("model",) if "trial_documents" not in payload and "model" in payload else ("trial_documents", "model")


def sets_offered(project: Project, step: str) -> tuple[str, ...]:
    """The Sets that fit a Train, Evaluate or Synthesize step: every change of every entry applies to each Model
    its runs read."""
    if not STEP_KINDS[project.steps[step].kind].sets_across_runs:
        return ()
    models = step_models(project, step)
    offered = []
    for name, document in project.documents.items():
        if document.schema_id != SET_DOCUMENT_SCHEMA_ID:
            continue
        try:
            for _, payload in models:
                check_fit(read_set(project.documents.get, name), payload)
        except ValueError:
            continue
        offered.append(name)
    return tuple(sorted(offered))
