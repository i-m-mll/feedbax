"""Static project resolution with explicit readers for external authorities."""

from __future__ import annotations

import re
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from functools import cached_property, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

from pydantic import JsonValue, TypeAdapter, ValidationError
from pydantic_core import to_json, to_jsonable_python

from feedbax._recent import Recent
from feedbax.contracts.code_validity import SourcePath
from feedbax.contracts.base import diagnostic_detail, sha256_bytes, validation_failures
from feedbax.contracts.expression_values import TextSpan
from feedbax.contracts.identity import content_key, freeze_json, read_payload
from feedbax.contracts.figure_document import STORED_FIGURE_DOCUMENT_SCHEMA_ID, is_figure_document_pin
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID
from feedbax.contracts.loaded_model import ImportedModelSource
from feedbax.contracts.matrix_core import (
    ExpressionNodePatch, ExpressionSite, KeyedPatchCollection, apply_stored_patch_in_place, prepare_stored_patch,
    replay_stored_patch_copy, resolve_segment, validate_stored_patch_path,
)
from feedbax.contracts.manifest import OverridePatch
from feedbax.contracts.model_attachment import MODEL_ATTACHMENTS, SetField
from feedbax.contracts.project_storage import (
    apply_document_differences, declared_basis, document_difference_basis, stored_document_model, stored_expression_site,
    stored_keyed_collection, stored_step_expression_site, stored_step_keyed_collection,
)
from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.project import (
    Differences,
    DifferenceNotApplied,
    BasedDocument,
    Document,
    RootDocument,
    base_chain,
    check_typed_payload,
    DocumentReference,
    ExternalBase,
    InlineBase,
    OrderDocumentMembers,
    Payload,
    Project,
    RunBase,
    SetDocumentValue,
    StepBase,
    StepKind,
    json_pointer_parts,
    value_at,
    member_name,
)
from feedbax.contracts.project_inputs import (
    InitialModelReference, InputBinding, LoadedModelReference, ObjectiveDocumentReference, SelectedAxisValue,
    SelectedAxisValueProblem, StepReference, TaskDocumentReference, document_member_keys, document_subject,
)
from feedbax.contracts.refusal import Name, Place, Refusal, declared_refusals
from feedbax.contracts.project_sources import (
    ExpressionSources,
    expression_source_leaves,
    SourceList,
    SourceObject,
    ValueSource,
    first_source,
    patch_source,
    place_source,
    pointer,
    source_at,
    source_shape,
)
from feedbax.contracts.project_sweep import (
    BaseRule,
    CheckpointRuleAxis,
    NamedAxis,
    SetAxis,
    ExpandedRow,
    ListedAxis,
    RangeAxis,
    SampledAxis,
    Sweep,
    SweepExpansionError,
    SweepInheritanceError,
    authored_row,
    inherit_sweep,
    input_binding_write,
    input_member_write,
    input_target,
    merge_named,
    patched_bindings,
    PatchValue,
    SetFieldTarget,
    TrialSetField,
    set_field_target,
    set_field_write,
    model_field_target,
    sweep_patch,
    sweep_value_identity_bytes,
)
from feedbax.contracts.run_matrix import CompositionDeltaError, apply_composition_deltas
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.strict_json import strict_json_loads
from feedbax.contracts.stored_regions import StoredRegionResolver
from feedbax.contracts.train_settings import TrainMethodSettings, TrainSettingsResolver, train_sweep_basis
from feedbax.contracts.training_document import TRAINING_DOCUMENT_SCHEMA_ID

if TYPE_CHECKING:
    from feedbax.contracts.effective_success import TerminalTrainSubject
    from feedbax.contracts.request_refs import RequestId
    from feedbax.contracts.request_specs import DocumentTrainingRequestSpec


class ResolutionCode(StrEnum):
    MISSING_STEP = "missing_step"
    STEP_CYCLE = "step_cycle"
    MISSING_DOCUMENT = "missing_document"
    DOCUMENT_CYCLE = "document_cycle"
    BAD_POINTER = "bad_pointer"
    BAD_REFERENCE = "bad_reference"
    MISSING_AUTHORITY = "missing_authority"
    BAD_EXTERNAL_CONTENT = "bad_external_content"
    INVALID_PAYLOAD = "invalid_payload"
    AUTHORED_GRAPH_VARIATION = "authored_graph_variation"
    INVALID_DELTA = "invalid_delta"
    INVALID_SWEEP = "invalid_sweep"
    UNKNOWN_ROW = "unknown_row"
    UNBOUND_REQUIRED = "unbound_required"
    UNKNOWN_SCHEMA = "unknown_schema"
    INVALID_DOCUMENT = "invalid_document"
    UNSUPPORTED_PLAN = "unsupported_plan"
    MODELS_DIFFER = "models_differ"
    """An Evaluate uses a Set while the members of its subject read different Models."""
    BLOCKED_INPUT = "blocked_input"
    MISSING_PACKAGE = "missing_package"
    """A row names a declaration of a package this process does not have; ``PACKAGE_UNAVAILABLE`` says why."""
    PACKAGE_UNAVAILABLE = "package_unavailable"
    """The project-level Problem of one unavailable package, which its ``MISSING_PACKAGE`` rows point at."""
    NO_SUCH_OUTPUT = "no_such_output"
    """A reader names a field that the output it reads does not hold; ``stated`` names both."""


@dataclass(frozen=True)
class RunKey:
    variant: str
    step: str
    row: str


@dataclass(frozen=True)
class ProjectDiagnostic:
    code: ResolutionCode
    path: str
    detail: str
    step: str | None = None
    layer: str | None = None
    document: str | None = None
    row: str | None = None
    variant: str | None = None
    element: str | None = None
    document_path: str | None = None
    model_address: ModelAddress | None = None
    authored_file: str | None = None
    authored_path: str | None = None
    variation_target: str | None = None
    """The dotted path the variation entry at ``path`` patches, which places the problem."""
    blocked_by: RunKey | None = None
    """For ``blocked_input``, the producer row that cannot run."""
    span: TextSpan | None = None
    selection_value: SelectedAxisValueProblem | None = None
    element_name: str | None = None
    missing_subject: str | None = None
    missing_key: str | None = None
    """The declaration key at ``path`` that no registered declaration provides."""
    package: str | None = None
    """The unavailable package of a ``MISSING_PACKAGE`` or ``PACKAGE_UNAVAILABLE`` Problem."""
    stated: Refusal | None = None
    """The Problem as a declared refusal whose parameters are its own and not a sentence; it is placed here."""


class SelectionValueMissing(Refusal, code="selection_value_missing", text="{axis} no longer has {label}."):
    """A selection names a value its axis no longer has; ``remaining`` are the values it has."""

    axis: Name
    label: Name
    """The missing value's name when it was selected."""
    clause: int
    missing: SelectedAxisValue
    remaining: tuple[SelectedAxisValue, ...]


def diagnostic_refusal(diagnostic: ProjectDiagnostic, *, declaration: str) -> Refusal:
    """The refusal a ``diagnostic`` states: its code, its sentence as ``detail``, and its place."""
    from feedbax.contracts.model_origin import ModelProductKey
    from feedbax.contracts.studio_place import definition_place, path_parts

    source = f"steps/{diagnostic.step}.json" if diagnostic.step else declaration
    # A document that is gone holds no place; its Problem is placed at the slot that names it.
    held = None if diagnostic.document == diagnostic.missing_subject else diagnostic.document
    at = Place(
        variant=diagnostic.variant, step=diagnostic.step, row=diagnostic.row, path=diagnostic.path or None,
        part=definition_place(
            path_parts(diagnostic.path), lambda _slot: held,
            element=diagnostic.element, element_name=diagnostic.element_name, member=diagnostic.model_address,
            variation=lambda _name: diagnostic.variation_target, held_path=diagnostic.document_path,
        ) if diagnostic.step else None,
        document_pointer=diagnostic.document_path, file=diagnostic.authored_file or source,
        pointer=diagnostic.authored_path, span=diagnostic.span,
    )
    if diagnostic.stated is not None:
        return diagnostic.stated.model_copy(update={"at": at})
    if (selection := diagnostic.selection_value) is not None:
        return SelectionValueMissing(
            axis=selection.axis, label=selection.missing.label, clause=selection.clause_index,
            missing=selection.missing, remaining=tuple(selection.remaining), at=at,
        )
    parameters: dict[str, object] = {"detail": diagnostic.detail}
    if diagnostic.missing_subject is not None:
        parameters["missing_subject"] = diagnostic.missing_subject
    if diagnostic.package is not None:
        parameters["package"] = diagnostic.package
    if diagnostic.blocked_by is not None:
        parameters["blocked_by"] = ModelProductKey.model_validate(diagnostic.blocked_by, from_attributes=True)
    return declared_refusals()[diagnostic.code].model_validate(parameters | {"at": at})


@dataclass(frozen=True)
class ResolvedStep:
    name: str
    kind: StepKind
    payload: Payload
    sweep: Sweep | None
    inputs: dict[str, InputBinding]
    sources: dict[str, ValueSource] | None = None
    document_ids: dict[str, str] = field(default_factory=dict)
    document_uses: frozenset[str] = frozenset()
    document_pointers: dict[str, str] = field(default_factory=dict)
    document_problems: tuple[ProjectDiagnostic, ...] = ()
    input_documents: dict[str, RootDocument] = field(default_factory=dict)
    set_fields: Mapping[str, TrialSetField] = field(default_factory=dict)
    """The Sets the run uses in trials: the step's, with the run's ``set_fields.…`` patches applied."""


@dataclass(frozen=True)
class StepReads:
    """What a step reads, as its base chain composes it: its inputs and its sweep."""

    inputs: Mapping[str, InputBinding]
    authors: Mapping[str, str]
    """Each role's author: the nearest step of the chain whose inputs bind it, or for a step based on a row, the step
    whose sweep wrote the row's binding."""
    sweep: Sweep | None

    def references(self) -> Iterator[StepReference]:
        """The step references of the inputs and of every input patch of the sweep's axes, rows and exceptions."""
        patched = (binding for _, binding in patched_bindings(self.sweep))
        for binding in (*self.inputs.values(), *patched):
            for reference in binding if isinstance(binding, list) else (binding,):
                if isinstance(reference, StepReference):
                    yield reference


@dataclass(frozen=True)
class _ResolvedTrial:
    authored: dict[str, Any]
    payload: Payload
    documents: frozenset[str]
    reads: frozenset[str]
    document_ids: dict[str, str]
    document_pointers: dict[str, str]


@dataclass
class _TrialResolution:
    """Successful untracked trial resolution for one step and variant."""

    previous: _ResolvedTrial | None = None

    def contains(self, payload: Any) -> bool:
        return self.previous is not None and self.previous.payload is payload

    def inline(
        self, documents: _Documents, payload: dict[str, Any], document_ids: dict[str, str],
        document_pointers: dict[str, str],
    ) -> Payload:
        result = {}
        for key, value in payload.items():
            path = f"payload.{key}"
            if key != "trial_documents" or not isinstance(value, dict):
                result[key] = documents.inline(
                    value, path, document_ids=document_ids, document_pointers=document_pointers,
                )
                continue
            trial = self.previous
            if trial is None or trial.authored is not value:
                uses = documents.used
                documents.used = set()
                ids: dict[str, str] = {}
                pointers: dict[str, str] = {}
                try:
                    resolved = documents.inline(
                        value, path, document_ids=ids, document_pointers=pointers,
                    )
                    assert isinstance(resolved, dict)
                    reads = frozenset(
                        member for name in documents.used for member in documents.chains.get(name, (name,))
                    )
                    trial = _ResolvedTrial(value, resolved, frozenset(documents.used), reads, ids, pointers)
                finally:
                    documents.used = uses
                self.previous = trial
            else:
                for document in trial.reads:
                    documents.read_document(document)
            documents.used.update(trial.documents)
            document_ids.update(trial.document_ids)
            document_pointers.update(trial.document_pointers)
            result[key] = trial.payload
        return result


@dataclass(frozen=True)
class TerminalTrainSource:
    request_id: RequestId
    subject: TerminalTrainSubject
    train: DocumentTrainingRequestSpec


def projection_path(source: ImportedModelSource) -> str:
    """Where under a project's folder the Model ``source`` pins is kept beside its archive."""
    return f"models/{source.model.sha256}.model.json"


@dataclass(frozen=True)
class LoadedModelRead:
    """The immutable source and the project's location for recovering its portable assets."""

    document: str
    archive: str
    source: ImportedModelSource

    @property
    def projection(self) -> str:
        """The project's asset that holds the Model the source pins."""
        return projection_path(self.source)

    @property
    def assets(self) -> tuple[str, str]:
        """The files under the project's folder the source is recovered from when the Store lacks its bytes."""
        return self.archive, self.projection

    def __hash__(self) -> int:
        source = self.source
        return hash((self.document, self.archive, source.model.sha256, source.weights.descriptor.sha256,
                     source.encoding.descriptor_sha256))


@dataclass(frozen=True)
class ResolvedImportedModel:
    model: ModelDocument
    replica_ids: tuple[str, ...]


_NOT_AN_INPUT = {"input": False}

FILE_READERS = frozenset({"external", "figure_external"})
"""The readers whose names are files under the project's folder; every other input reader reads the Store."""
PINNED_READERS = frozenset({"imported_model"})
"""The Store readers whose key fixes what a read returns, so that only a failure can read differently later; a
failure recovers from the key's ``assets``, files under the project's folder."""

type FileRead = SourcePath | Path
"""Where a file a compile read is: by scope and path under a known root, else by its absolute path."""


class FileFailure(StrEnum):
    """Why a file could not be read."""

    ABSENT = "absent"
    UNREADABLE = "unreadable"
    OUTSIDE = "outside"
    """Outside the directory the project's file readers may read, or inside its Store."""


type FileObservation = str | FileFailure
"""A file's content digest, or why it could not be read."""


class PlanFiles(Protocol):
    """Where the files the readers of `FILE_READERS` and the assets of `PINNED_READERS` name are, and what each
    holds now, under the authority the file readers apply."""

    def locate(self, name: str) -> FileRead:
        """The file a reader reads for ``name``, a path under the project's folder; asked before the reader reads it,
        so that a change made after is one the caller learns of."""
        ...

    def observe(self, file: FileRead) -> FileObservation:
        """``file``'s content digest now, or why it cannot be read."""
        ...


@dataclass(frozen=True)
class BaseReaders:
    """Read exact historical payloads and external bytes from caller-owned sources.

    Missing values return None. OSError from a reader becomes a diagnostic.
    External bytes are checked against the authored pin before parsing.
    Step bases and named Analyze figures use separate read-only authorities.
    """

    run: Callable[[str], Payload | None] | None = field(default=None, metadata=_NOT_AN_INPUT)
    external: Callable[[str], bytes | None] | None = None
    figure_external: Callable[[str], bytes | None] | None = None
    terminal_train: Callable[[str], TerminalTrainSource | None] | None = None
    imported_model: Callable[[LoadedModelRead], ResolvedImportedModel] | None = None
    stored_regions: StoredRegionResolver | None = field(default=None, metadata=_NOT_AN_INPUT)
    files: PlanFiles | None = field(default=None, metadata=_NOT_AN_INPUT)
    """Where the file readers' names are, which a compile that keeps its work records each file read by."""

    def inputs(self) -> dict[str, Callable[[Any], Any]]:
        """The readers of what a compile reads from outside the project, by field: every reader but those marked
        as selecting rows (``run``) or declaring regions (``stored_regions``, part of a compile's authority)."""
        return {
            item.name: reader for item in fields(self)
            if item.metadata.get("input", True) and (reader := getattr(self, item.name)) is not None
        }


def _at_sweep_origin(problem: ProjectDiagnostic, source: ValueSource) -> ProjectDiagnostic:
    if source.kind == "document":
        return replace(
            problem, document=source.name, document_path=source.path,
            authored_file=f"documents/{source.name}.json", authored_path="/payload" + source.path,
        )
    if source.step is not None:
        return replace(problem, authored_file=f"steps/{source.step}.json", authored_path=source.path)
    return problem


class _Problem(Exception):
    def __init__(
        self,
        code: ResolutionCode,
        path: str,
        detail: str,
        *,
        step: str | None = None,
        layer: str | None = None,
        document: str | None = None,
        document_path: str | None = None,
        model_address: ModelAddress | None = None,
        missing_subject: str | None = None,
        span: TextSpan | None = None,
    ):
        self.diagnostic = ProjectDiagnostic(
            code, path, detail, step, layer, document, document_path=document_path, model_address=model_address,
            missing_subject=missing_subject, span=span,
        )
        super().__init__(detail)


def _read_external(
    base: ExternalBase, external: Callable[[str], bytes | None] | None, path: str,
    *, step: str | None, document: str | None = None,
) -> JsonValue:
    def problem(code: ResolutionCode, field: str, detail: str) -> _Problem:
        return _Problem(
            code, f"{path}.{field}", detail, step=step, document=document,
            document_path=f"payload.{field}" if document is not None else None,
        )

    try:
        data = external(base.path) if external is not None else None
    except OSError as error:
        raise problem(ResolutionCode.MISSING_AUTHORITY, "path", str(error)) from error
    if data is None:
        raise problem(ResolutionCode.MISSING_AUTHORITY, "path", base.path)
    observed = sha256_bytes(data)
    if observed != base.sha256:
        raise problem(
            ResolutionCode.BAD_EXTERNAL_CONTENT, "sha256", f"expected {base.sha256}, got {observed}",
        )
    try:
        payload = strict_json_loads(data, ref=base.path)
    except (ValueError, UnicodeError) as error:
        raise problem(ResolutionCode.BAD_EXTERNAL_CONTENT, "path", str(error)) from error
    found, value = value_at(payload, json_pointer_parts(base.pointer))
    if not found:
        raise problem(ResolutionCode.BAD_POINTER, "pointer", base.pointer or "")
    return value


def _pack(value: Any, path: str, step: str | None) -> Any:
    """Treat document references as leaves for the shared patch engine."""
    if isinstance(value, dict):
        if "document" in value and value.keys() <= DocumentReference.model_fields.keys():
            try:
                return DocumentReference.model_validate(value)
            except ValidationError as error:
                raise _Problem(ResolutionCode.BAD_REFERENCE, path, diagnostic_detail(error), step=step) from error
        return {key: _pack(item, f"{path}.{key}", step) for key, item in value.items()}
    if isinstance(value, list):
        return [_pack(item, f"{path}.{index}", step) for index, item in enumerate(value)]
    return value


def reference_write_target(value: Any, parts: Sequence[str]) -> tuple[str, str] | None:
    """Name the document and the dotted path in its payload that a write at ``parts`` of ``value`` reaches.

    A path that passes through a document reference reaches the referenced document at the
    reference's pointer followed by the rest of the path. A path that ends at a reference
    replaces the reference, and a path that meets no reference stays where it is: both are ``None``.
    """
    for index, part in enumerate(parts):
        if isinstance(value, dict) and "document" in value and value.keys() <= DocumentReference.model_fields.keys():
            value = DocumentReference.model_validate(value)
        if isinstance(value, DocumentReference):
            return (
                None if value.unresolved
                else (value.document, ".".join((*json_pointer_parts(value.pointer), *parts[index:])))
            )
        if (key := resolve_segment(value, part, path=".".join(parts))) is None:
            return None
        value = value[key]
    return None


def document_write_target(payload: Any, path: str) -> tuple[str, str] | None:
    """Name the document a row's write at ``path`` of a step's payload changes, and where.

    A ``documents.<name>.payload.<path>`` target names it directly; any other path reaches a
    document only by passing through a reference in the payload.
    """
    parts = path.split(".")
    if len(parts) >= 4 and parts[0] == "documents" and parts[2] == "payload":
        return parts[1], ".".join(parts[3:])
    return reference_write_target(payload, parts)


_SUBJECT_TASK_ROLES = ("task", "python_task")


def _variation_name(target: str) -> str:
    parts = target.split(".")
    if all(re.fullmatch(r"[A-Za-z0-9_]+", part) for part in parts):
        return "-".join(parts)
    return "task-" + sha256_bytes(target.encode())[:16]


def subject_task_write(payload: Any, patch: OverridePatch) -> tuple[OverridePatch, int | None] | None:
    """The variation write that lowers an Evaluate's write at ``trial_documents.<task role>.<field>`` of the Task it
    runs from its subject, or ``None`` when the step names its own Task there.

    The write becomes the edit ``task.<field>``. It replaces an edit at the same target, and is otherwise added after
    the authored edits. A named variation holds no edit inside another's target, so there the variation becomes the
    list of its edits in name order followed by this one. A list is written as one value, with the
    returned index identifying the changed member for source tracking.
    """
    parts = patch.path.split(".")
    if len(parts) < 3 or parts[0] != "trial_documents" or parts[1] not in _SUBJECT_TASK_ROLES:
        return None
    slots = payload.get("trial_documents") if isinstance(payload, dict) else None
    if isinstance(slots, dict) and "task" in slots:
        return None
    if len(parts) > 3 and parts[2] == "links":
        raise ValueError(f"Link members require a JSON pointer: {patch.path!r}")
    params = payload.get("params") if isinstance(payload, dict) else None
    if not isinstance(params, dict):
        raise ValueError("A Task field write requires the Evaluate's params")
    target = ".".join(("task", *parts[2:]))
    edit = {"op": patch.op, "path": target, **({"value": patch.value} if patch.op != "remove" else {})}
    if "variation" not in params:
        return OverridePatch(op="add", path="params.variation", value={_variation_name(target): edit}), None
    variation = params["variation"]
    if not isinstance(variation, (dict, list)):
        raise ValueError("An Evaluate variation must be an object or an array")
    entries = list(variation.items()) if isinstance(variation, dict) else list(enumerate(variation))
    paths = {name: entry.get("path") for name, entry in entries if isinstance(entry, dict)}
    same = next((name for name, path in paths.items() if path == target), None)
    if isinstance(variation, list):
        index = same if same is not None else len(variation)
        ordered = [*variation[:index], edit, *variation[index + 1:]]
        return OverridePatch(op="replace", path="params.variation", value=ordered), index
    if same is not None:
        return OverridePatch(op="replace", path=f"params.variation.{same}", value=edit), None
    if any(isinstance(path, str) and (target.startswith(path + ".") or path.startswith(target + "."))
           for path in paths.values()):
        ordered = [variation[name] for name in sorted(variation)]
        return OverridePatch(op="replace", path="params.variation", value=[*ordered, edit]), len(ordered)
    name = _variation_name(target)
    while name in variation:
        name += "-field"
    return OverridePatch(op="add", path=f"params.variation.{name}", value=edit), None


def subject_model_read(project: Project, payload: Any, document: str) -> Any | None:
    """An Evaluate's payload reading ``document`` as its own Model, when a row writes into that Model document and
    the step names no Model of its own; the step then runs the subject's Model with the row's writes as its
    differences. ``None`` when the step already reads a Model, or ``document`` is not one."""
    entry = project.documents.get(document)
    if entry is None or entry.schema_id != STORED_MODEL_DOCUMENT_SCHEMA_ID or not isinstance(payload, dict):
        return None
    slots = payload.get("trial_documents")
    if isinstance(slots, dict) and "model" in slots:
        return None
    reference = DocumentReference(document=document)
    return payload | {"trial_documents": {**(slots if isinstance(slots, dict) else {}), "model": reference}}


def _figure_slot(path: str) -> str | None:
    parts = path.split(".")
    if len(parts) == 4 and parts[:2] == ["payload", "views"] and parts[3] == "figure":
        return parts[2]
    return None


def _written_sources(shape: Any, at: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], Any]]:
    """The places a variant wrote in a sparse source tree, each with the sources of the value it wrote there."""
    if isinstance(shape, (ValueSource, ExpressionSources)) or (
        isinstance(shape, (SourceObject, SourceList)) and shape.source is not None
    ):
        yield at, shape
    elif isinstance(shape, SourceObject):
        for key, child in shape.items():
            yield from _written_sources(child, (*at, key))


def composed_document_sources(project: Project, name: str, variant_sources: Any = None) -> Any:
    """Describe a document's authored origins before a variant changes its composition."""
    return _Documents(project, variant_sources=variant_sources).shape(name)


_INPUT_NAMES = {"loaded_model": "Loaded Model", "initial_model": "Model", "task": "Task", "objective": "Objective"}


def missing_document_detail(use: str) -> str:
    """What a Problem says of a document that is gone, named by what it was used as: it has no label to name it by."""
    return f"The {use} is missing."


def missing_slot_detail(role: str) -> str:
    """What a Problem says of a step's ``role`` slot that names no document."""
    return missing_document_detail(_slot_name(role))


def _slot_name(slot: str) -> str:
    from feedbax.contracts.document_kinds import document_kinds_by_name

    kind = document_kinds_by_name().get(slot)
    return kind.label if kind is not None else "document"


def _slot_use(path: str) -> str:
    return _slot_name(path.rsplit(".", 1)[-1])


_DIFFERENCES: TypeAdapter[Differences] = TypeAdapter(Differences)

_COMPOSED: Recent[tuple, tuple[JsonValue, tuple[str, ...]]] = Recent(1024)
"""Composed payloads of based documents, and the chains they were composed from, by `_Documents.composition_key`."""


def compose_placements(
    read_document: Callable[[str], Document | None], payload: JsonValue, *, regions: StoredRegionResolver | None = None,
) -> JsonValue | ProjectDiagnostic:
    """An Analysis payload with each composite composed as a step reads it: its base read, its ``differences`` applied
    and written as ``{"base": {"inline": ...}}``, so that one path reaches inside an inline or a named composite."""
    try:
        return _Documents(Project(), read_document=read_document, regions=regions).composed_elements(payload, "payload")
    except _Problem as error:
        return error.diagnostic


def compose_document(
    read_document: Callable[[str], Document | None], name: str, *, regions: StoredRegionResolver | None = None,
    use: str = "document",
) -> RootDocument | ProjectDiagnostic:
    """The document ``name`` as a root document holding its composed payload; ``use`` names what a missing one was."""
    document = read_document(name)
    if document is None:
        return ProjectDiagnostic(
            ResolutionCode.MISSING_DOCUMENT, "document", missing_document_detail(use), document=name,
            missing_subject=name,
        )
    if isinstance(document, RootDocument):
        return document
    try:
        payload = _Documents(Project(), read_document=read_document, regions=regions).payload(name, document, "document")
    except _Problem as error:
        return error.diagnostic
    return RootDocument.model_construct(schema_id=document.schema_id, label=document.label, payload=payload)


class _Documents:
    def __init__(
        self,
        project: Project,
        step: str | None = None,
        variant_sources: Any = None,
        read_document: Callable[[str], Document | None] | None = None,
        *,
        external: Callable[[str], bytes | None] | None = None,
        partial_figures: bool = False,
        row_patches: Mapping[str, tuple[_DocumentRowPatch, ...]] | None = None,
        regions: StoredRegionResolver | None = None,
        training_methods: TrainSettingsResolver[TrainMethodSettings] | None = None,
    ):
        self.step = step
        self.variant_sources = variant_sources
        self.read_document = project.documents.get if read_document is None else read_document
        self.row_patches = row_patches or {}
        self.regions = regions
        self.training_methods = training_methods
        self.used: set[str] = set()
        self.edited: dict[str, JsonValue] = {}
        self.edited_sources: dict[str, Any] = {}
        self.edited_patches: dict[str, list[_PreparedDocumentPatch]] = {}
        self.external = external
        self.pinned: dict[str, tuple[ExternalBase, JsonValue]] = {}
        self.partial_figures = partial_figures
        self.figure_problems: dict[str, ProjectDiagnostic] = {}
        self.composed: dict[str, JsonValue] = {}
        self.chains: dict[str, tuple[str, ...]] = {}
        self.shapes: dict[str, Any] = {}
        self.analyses: dict[str, JsonValue] = {}
        """Each Analysis document placed as an element, with its own composites composed, by name."""

    def display_name(self, name: str) -> str:
        document = self.find(name, packaged=True)
        return document.label if document is not None else "a missing document"

    def payload(self, name: str, document: Document, path: str, active: tuple[str, ...] = ()) -> JsonValue:
        """The document's payload composed with its base chain."""
        if isinstance(document, RootDocument):
            self.chains[name] = (name,)
            return document.payload
        if name in self.composed:
            return self.composed[name]
        if (kept := _COMPOSED.get(key := self.composition_key(name, document))) is not None:
            payload, chain = kept
            self.composed[name] = payload
            self.chains[name] = chain
            return payload

        def problem(
            code: ResolutionCode, document_path: str, detail: str, *, missing_subject: str | None = None,
        ) -> _Problem:
            return _Problem(
                code, path, detail, step=self.step, document=name, document_path=document_path,
                missing_subject=missing_subject,
            )

        base_name = document.base.document
        missing_base = f"The base of {document.label} is missing."
        if document.base.unresolved:
            raise problem(
                ResolutionCode.MISSING_DOCUMENT, "base.document", missing_base, missing_subject=base_name,
            )
        if base_name in (*active, name):
            chain = " -> ".join(self.display_name(item) for item in (*active, name, base_name))
            raise problem(ResolutionCode.DOCUMENT_CYCLE, "base.document", chain)
        base = self.read_document(base_name)
        if base is None:
            raise problem(
                ResolutionCode.MISSING_DOCUMENT, "base.document", missing_base, missing_subject=base_name,
            )
        label = base.label
        if base.schema_id != document.schema_id:
            raise problem(
                ResolutionCode.INVALID_DOCUMENT, "schema",
                f"{document.schema_id} differs from the schema {base.schema_id} of its base {label}",
            )
        content = self.payload(base_name, base, path, (*active, name))
        if not isinstance(content, dict):
            raise problem(ResolutionCode.INVALID_DOCUMENT, "base.document", f"{label} is not an object")
        try:
            payload = freeze_json(
                apply_document_differences(document.schema_id, content, document.differences, registries=self.regions),
            )
        except DifferenceNotApplied as error:
            raise problem(ResolutionCode.INVALID_DELTA, f"differences.{error.path}", str(error)) from error
        try:
            check_typed_payload(document.schema_id, payload)
        except ValidationError as error:
            raise problem(ResolutionCode.INVALID_DOCUMENT, "differences", diagnostic_detail(error)) from error
        self.composed[name] = payload
        self.chains[name] = (name, *self.chains[base_name])
        _COMPOSED.put(key, (payload, self.chains[name]))
        return payload

    def composed_elements(self, payload: Any, path: str, active: tuple[str, ...] = ()) -> Any:
        """An Analysis payload with each composite element's base read, its ``differences`` applied and its own
        composites composed, written as ``{"base": {"inline": ...}}`` with no differences, so that one path addresses a
        member inside whether the composite was inline or named a document. A placed document's views are not drawn,
        and are left out. ``payload`` is returned itself when it holds nothing to compose."""
        operations = payload.get("operations") if isinstance(payload, dict) else None
        if not isinstance(operations, dict):
            return payload
        composed: dict[str, Any] = {}
        for key, element in operations.items():
            if not isinstance(element, dict) or "base" not in element:
                continue
            at = f"{path}.operations.{key}"
            base = _pack(element["base"], at + ".base", self.step)
            if isinstance(base, DocumentReference):
                content = self.placed_analysis(base, at + ".base", active)
            elif isinstance(base, dict) and isinstance(inline := base.get("inline"), dict):
                content = self.composed_elements(inline, at + ".base.inline", active)
            else:
                continue
            if differences := element.get("differences"):
                try:
                    typed = _DIFFERENCES.validate_python(differences)
                    content = apply_document_differences(ANALYSIS_SCHEMA, content, typed, registries=self.regions)
                except ValidationError as error:
                    raise _Problem(
                        ResolutionCode.INVALID_DELTA, at + ".differences", diagnostic_detail(error), step=self.step,
                    ) from error
                except DifferenceNotApplied as error:
                    raise _Problem(
                        ResolutionCode.INVALID_DELTA, f"{at}.differences.{error.path}", str(error), step=self.step,
                    ) from error
                content = self.composed_elements(content, at + ".base.inline", active)
            if isinstance(content, dict) and "views" in content:
                content = {member: value for member, value in content.items() if member != "views"}
            if isinstance(base, dict) and content is base["inline"] and "differences" not in element:
                continue
            composed[key] = {
                member: value for member, value in element.items() if member != "differences"
            } | {"base": {"inline": content}}
        return payload | {"operations": operations | composed} if composed else payload

    def placed_analysis(self, reference: DocumentReference, path: str, active: tuple[str, ...]) -> Any:
        """The Analysis document ``reference`` names, as an element placed at ``path`` reads it."""
        name = reference.document
        if name in active:
            chain = " -> ".join(self.display_name(item) for item in (*active, name))
            raise _Problem(ResolutionCode.DOCUMENT_CYCLE, path, chain, step=self.step, document=name)
        if not reference.pointer and (known := self.analyses.get(name)) is not None:
            if "." not in name:
                self.used.add(name)
            return known
        content = self.select(reference, path, "Analysis", packaged=True)
        document = self.find(name, packaged=True)
        assert document is not None
        if document.schema_id != ANALYSIS_SCHEMA or not isinstance(content, dict):
            raise _Problem(
                ResolutionCode.INVALID_DOCUMENT, path, f"{document.label} is not an Analysis.", step=self.step,
                document=name,
            )
        content = self.composed_elements(content, path + ".inline", (*active, name))
        if not reference.pointer:
            self.analyses[name] = content
        return content

    def composition_key(self, name: str, document: BasedDocument) -> tuple:
        """What a based document's composed payload is a function of: each document of its chain, by content."""
        chain: list[tuple[str, Hashable]] = [(name, content_key(document))]
        current: Document | None = document
        while isinstance(current, BasedDocument) and not current.base.unresolved:
            base_name = current.base.document
            if any(base_name == seen for seen, _ in chain) or (current := self.read_document(base_name)) is None:
                break
            chain.append((base_name, content_key(current)))
        return self.regions, tuple(chain)

    def shape(self, name: str) -> Any:
        """Sources of a composed payload: a difference's document where it differs, the base's where inherited."""
        if name not in self.shapes:
            document = self.read_document(name)
            assert document is not None
            if isinstance(document, RootDocument):
                self.shapes[name] = source_shape(
                    document.payload, ValueSource("document", name),
                    source_at(self.variant_sources, ("documents", name, "payload")),
                )
            else:
                shape = self.shape(document.base.document)
                for path, difference in document.differences.items():
                    if isinstance(difference, OrderDocumentMembers):
                        continue
                    shape = place_source(shape, json_pointer_parts(path), (
                        source_shape(difference.value, ValueSource("document", name, path))
                        if isinstance(difference, SetDocumentValue) else None
                    ))
                for parts, source in _written_sources(source_at(self.variant_sources, ("documents", name, "payload"))):
                    if isinstance(source, ExpressionSources) and source.source is None:
                        source = replace(source, source=first_source(source_at(shape, parts)))
                    shape = place_source(shape, parts, source)
                self.shapes[name] = shape
        return self.shapes[name]

    def find(self, name: str, *, packaged: bool = False) -> Document | None:
        """The project's document ``name``; with ``packaged``, a name with a package's prefix is the document that
        package ships. A document is shipped whole and read-only, so it is not among the documents a step uses."""
        if packaged and "." in name:
            return self.regions.packaged_document(name) if self.regions is not None else None
        return self.read_document(name)

    def select(self, reference: DocumentReference, path: str, use: str | None = None, *, packaged: bool = False) -> Any:
        """The payload ``reference`` selects at ``path``; ``use`` names what the document is used as, where the path
        does not. ``packaged`` lets it name a document a package ships."""
        document = None if reference.unresolved else self.find(reference.document, packaged=packaged)
        if document is None:
            raise _Problem(
                ResolutionCode.MISSING_DOCUMENT,
                path,
                missing_document_detail(use or _slot_use(path)),
                step=self.step,
                document=reference.document,
                missing_subject=reference.document,
            )
        if "." not in reference.document:
            self.used.add(reference.document)
        payload = self.payload(reference.document, document, path)
        patches = self.row_patches.get(reference.document, ())
        if patches:
            if reference.document not in self.edited:
                draft = payload
                expression_site = partial(stored_expression_site, document.schema_id)
                keyed_collection = partial(stored_keyed_collection, document.schema_id)
                prepared = []
                for item in patches:
                    try:
                        if not isinstance(draft, dict):
                            raise ValueError("A variant writes into an object payload only")
                        basis = draft
                        if document.schema_id == TRAINING_DOCUMENT_SCHEMA_ID and item.patch.op == "replace":
                            basis = train_sweep_basis(basis, item.patch.path, self.training_methods)
                        parts = tuple(item.patch.path.split("."))
                        exposed = parts if item.patch.op == "replace" else parts[:-1]
                        basis = document_difference_basis(document.schema_id, basis, (exposed,), registries=self.regions)
                        physical, expression = prepare_stored_patch(
                            basis, item.patch, expression_site=expression_site, keyed_collection=keyed_collection,
                        )
                        prepared.append(_PreparedDocumentPatch(physical, expression, basis if basis is not draft else None))
                        draft = replay_stored_patch_copy(basis, physical)
                    except ValueError as error:
                        problem = _Problem(
                            ResolutionCode.INVALID_SWEEP, item.step_path, diagnostic_detail(error),
                            step=self.step, document=reference.document,
                            document_path=pointer(tuple(item.patch.path.split("."))),
                        )
                        origin, _ = item.located()
                        problem.diagnostic = _at_sweep_origin(problem.diagnostic, origin)
                        raise problem from error
                self.edited[reference.document] = draft
                self.edited_patches[reference.document] = prepared
            payload = self.edited[reference.document]
        if (
            document.schema_id == STORED_FIGURE_DOCUMENT_SCHEMA_ID
            and is_figure_document_pin(payload)
            and (self.step is None or _figure_slot(path) is not None)
        ):
            name = reference.document
            if name not in self.pinned:
                try:
                    pin = ExternalBase.model_validate(payload)
                except ValidationError as error:
                    failure = validation_failures(error)[0]
                    raise _Problem(
                        ResolutionCode.BAD_REFERENCE, failure.path(path), failure.message,
                        step=self.step, document=name, document_path=failure.path("payload"),
                    ) from error
                self.pinned[name] = (
                    pin, _read_external(pin, self.external, path, step=self.step, document=name),
                )
            payload = self.pinned[name][1]
        found, value = value_at(payload, json_pointer_parts(reference.pointer))
        if not found:
            raise _Problem(
                ResolutionCode.BAD_POINTER,
                path,
                reference.pointer or "",
                step=self.step,
                document=reference.document,
            )
        return value

    def _follow(
        self,
        reference: DocumentReference,
        path: str,
        active: tuple[tuple[str, str], ...],
    ) -> tuple[Any, tuple[tuple[str, str], ...]]:
        key = reference.document, reference.pointer or ""
        if key in active:
            chain = " -> ".join(f"{self.display_name(name)}#{pointer}" for name, pointer in (*active, key))
            raise _Problem(
                ResolutionCode.DOCUMENT_CYCLE,
                path,
                chain,
                step=self.step,
                document=reference.document,
            )
        return _pack(self.select(reference, path), path, self.step), (*active, key)

    def base(self, reference: DocumentReference) -> tuple[Any, DocumentReference]:
        """Follow root aliases before patching; nested references remain atomic."""
        value: Any = reference
        active: tuple[tuple[str, str], ...] = ()
        while isinstance(value, DocumentReference):
            reference = value
            value, active = self._follow(value, "base", active)
        return value, reference

    def source(self, reference: DocumentReference, value: Any) -> Any:
        parts = json_pointer_parts(reference.pointer)
        if reference.document in self.pinned:
            pin, _ = self.pinned[reference.document]
            return source_shape(
                value, ValueSource("document", pin.path, pointer((*json_pointer_parts(pin.pointer), *parts))),
            )
        name = reference.document
        patches = self.row_patches.get(name, ())
        variant = source_at(self.variant_sources, ("documents", name, "payload"))
        based = name in self.composed
        if not patches:
            if based:
                return source_at(self.shape(name), parts)
            return source_shape(
                value, ValueSource("document", name, pointer(parts)), source_at(variant, parts),
            )
        if name not in self.edited_sources:
            document = self.read_document(name)
            assert document is not None and self.step is not None
            shape = (
                self.shape(name) if based
                else source_shape(cast(RootDocument, document).payload, ValueSource("document", name), variant)
            )
            for item, prepared in zip(patches, self.edited_patches[name], strict=True):
                if prepared.default_basis is not None:
                    shape = source_shape(prepared.default_basis, None, shape)
                source = source_shape(item.patch.value, *item.located())
                shape = patch_source(shape, prepared.physical, source, expression=prepared.expression)
            self.edited_sources[name] = shape
        return source_at(self.edited_sources[name], parts)

    def inline_sources(
        self, value: Any, shape: Any, path: str, active: tuple[tuple[str, str], ...] = ()
    ) -> Any:
        if isinstance(value, DocumentReference):
            selected, active = self._follow(value, path, active)
            return self.inline_sources(selected, self.source(value, selected), path, active)
        if isinstance(value, dict):
            return SourceObject(
                first_source(shape) if not isinstance(shape, SourceObject) else shape.source,
                {
                    key: self.inline_sources(
                        item, source_at(shape, (key,)), f"{path}.{key}", active
                    )
                    for key, item in value.items()
                },
            )
        if isinstance(value, list):
            return SourceList(
                first_source(shape) if not isinstance(shape, SourceList) else shape.source,
                (
                    self.inline_sources(item, source_at(shape, (str(i),)), f"{path}.{i}", active)
                    for i, item in enumerate(value)
                ),
                value,
            )
        return shape

    def source_leaves(
        self,
        value: Any,
        shape: Any,
        path: str,
        output: str = "",
        active: tuple[tuple[str, str], ...] = (),
    ) -> Iterator[tuple[str, ValueSource]]:
        if path in self.figure_problems:
            return
        if isinstance(value, DocumentReference):
            selected, active = self._follow(value, path, active)
            yield from self.source_leaves(
                selected, self.source(value, selected), path, output, active
            )
        elif isinstance(shape, ExpressionSources):
            if shape.source is not None:
                yield output, shape.source
            for parts, source in expression_source_leaves(shape.nodes, shape.source):
                yield output + pointer(parts), source
        elif isinstance(value, dict) and value:
            for key, item in value.items():
                yield from self.source_leaves(
                    item, source_at(shape, (key,)), f"{path}.{key}",
                    output + pointer((key,)), active,
                )
        elif isinstance(value, list) and value:
            for i, item in enumerate(value):
                index = str(i)
                yield from self.source_leaves(
                    item, source_at(shape, (index,)), f"{path}.{index}", f"{output}/{index}", active
                )
        else:
            container = (isinstance(value, dict) and isinstance(shape, SourceObject)
                         or isinstance(value, list) and isinstance(shape, SourceList))
            source = shape.source if container else first_source(shape)
            if source is not None:
                yield output, source

    def source_leaf(
        self, value: Any, shape: Any, parts: tuple[str, ...], path: str = "payload",
        active: tuple[tuple[str, str], ...] = (),
    ) -> ValueSource | None:
        if isinstance(value, DocumentReference):
            selected, active = self._follow(value, path, active)
            if (
                value.document not in self.pinned
                and value.document not in self.composed
                and value.document not in self.row_patches and self.variant_sources is None
            ):
                return self.source_leaf(selected, ValueSource(
                    "document", value.document, value.pointer or "",
                ), parts, path, active)
            return self.source_leaf(selected, self.source(value, selected), parts, path, active)
        if isinstance(shape, ExpressionSources):
            return first_source(source_at(shape, parts))
        if not parts:
            if isinstance(shape, (SourceObject, SourceList)):
                return shape.source
            return first_source(shape)
        part, *rest = parts
        found, child = value_at(value, (part,))
        if not found:
            return None
        child_shape = shape.child(part) if isinstance(shape, ValueSource) else source_at(shape, (part,))
        return self.source_leaf(child, child_shape, tuple(rest), f"{path}.{part}", active)

    def inline(
        self,
        value: Any,
        path: str,
        active: tuple[tuple[str, str], ...] = (),
        *,
        document_ids: dict[str, str] | None = None,
        document_pointers: dict[str, str] | None = None,
    ) -> JsonValue:
        if isinstance(value, DocumentReference):
            try:
                selected, active = self._follow(value, path, active)
            except _Problem as error:
                element = _figure_slot(path)
                if not self.partial_figures or element is None:
                    raise
                problem = error.diagnostic
                self.figure_problems[path] = replace(problem, element=element)
                if document_ids is not None and problem.document is not None:
                    document_ids[path] = problem.document
                return None
            if document_ids is not None:
                document_ids[path] = value.document
            if document_pointers is not None:
                if value.pointer:
                    document_pointers[path] = value.pointer
                else:
                    document_pointers.pop(path, None)
            return self.inline(
                selected, path, active, document_ids=document_ids, document_pointers=document_pointers,
            )
        if isinstance(value, dict):
            return {
                key: self.inline(
                    item, f"{path}.{key}", active,
                    document_ids=document_ids, document_pointers=document_pointers,
                )
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [
                self.inline(
                    item, f"{path}.{i}", active, document_ids=document_ids, document_pointers=document_pointers,
                )
                for i, item in enumerate(value)
            ]
        return cast(JsonValue, value)


@dataclass(frozen=True)
class _DocumentRowPatch:
    patch: OverridePatch
    step_path: str
    located: Callable[[], tuple[ValueSource, Any]]
    """The value's authored place and its variant override, which are read of the step only where they are asked for."""


@dataclass(frozen=True)
class _PreparedDocumentPatch:
    physical: OverridePatch
    expression: ExpressionNodePatch | None
    default_basis: dict[str, JsonValue] | None
    """The verified read basis when the patch entered an omitted declared default."""


@dataclass
class _StepState:
    kind: StepKind
    payload: dict[str, Any] | DocumentReference
    sweep: Sweep | None = None
    inputs: dict[str, InputBinding] = field(default_factory=dict)
    requires: tuple[str, ...] = ()
    written: set[str] = field(default_factory=set)
    origins: Any = None
    document_uses: frozenset[str] = frozenset()
    root_document: str | None = None
    row_document_patches: Mapping[str, tuple[_DocumentRowPatch, ...]] = field(default_factory=dict)
    root_pointer: tuple[str, ...] = ()
    set_fields: Mapping[str, TrialSetField] = field(default_factory=dict)
    input_authors: Mapping[str, str] = field(default_factory=dict)
    """Each input role's author, as `StepReads.authors` gives it."""


def _base_entry(name: str, base: StepBase, own: Sweep | None, parent: Sweep | None) -> BaseRule | None:
    """What step ``name`` does to the runs it inherits from its base, or None when it takes them all.

    It does not take the optional axes of its base unless its base says ``optional``; an optional axis it authors,
    even one that redefines the base's by name, is its own.
    """
    untaken = frozenset() if base.optional or parent is None else frozenset(
        axis for axis, value in parent.axes.items()
        if isinstance(value, NamedAxis | SetAxis) and value.optional and (own is None or axis not in own.axes)
        and axis not in parent.untaken_axes
    )
    where = base.where
    if not untaken and where is None:
        return None
    inherited = frozenset(row for row, value in parent.rows.items() if value) if where and parent else frozenset()
    return BaseRule(name, where.rule if where else "", inherited, untaken)


class _Resolver:
    def __init__(
        self,
        project: Project,
        readers: BaseReaders,
        track_sources: bool = False,
        variant_sources: Any = None,
        read_document: Callable[[str], Document | None] | None = None,
        inline_origin: Callable[[Payload, ValueSource], Any] = source_shape,
        *, training_methods: TrainSettingsResolver[TrainMethodSettings] | None = None,
    ):
        self.project = project
        self.readers = readers
        self.track_sources = track_sources
        self.variant_sources = variant_sources
        self.read_document = read_document
        self.inline_origin = inline_origin
        self.training_methods = training_methods
        self._reads: dict[str, StepReads] = {}

    def documents(self, step: str) -> _Documents:
        return _Documents(self.project, step, self.variant_sources, self.read_document, regions=self.readers.stored_regions)

    def base_origins(
        self, name: str, base: InlineBase | RunBase | ExternalBase, payload: Any
    ) -> Any:
        if isinstance(base, RunBase):
            return source_shape(payload, ValueSource("upstream", base.run))
        if isinstance(base, ExternalBase):
            return source_shape(payload, ValueSource("document", base.path, base.pointer or ""))
        path = ("steps", name, "base", "inline")
        source = ValueSource("step", name, pointer(path[2:]), step=name)
        override = source_at(self.variant_sources, path)
        return (
            self.inline_origin(payload, source)
            if override is None else source_shape(payload, source, override)
        )

    def patch_sites(self, state: _StepState, kind: StepKind) -> tuple[ExpressionSite, KeyedPatchCollection]:
        if state.root_document is not None:
            read = self.read_document or self.project.documents.get
            if (document := read(state.root_document)) is not None:
                return (
                    lambda path: stored_expression_site(document.schema_id, (*state.root_pointer, *path)),
                    lambda path: stored_keyed_collection(document.schema_id, (*state.root_pointer, *path)),
                )
        return partial(stored_step_expression_site, kind), partial(stored_step_keyed_collection, kind)

    def state(self, name: str, active: tuple[str, ...] = ()) -> _StepState:
        if name in active:
            raise _Problem(
                ResolutionCode.STEP_CYCLE,
                "base.step",
                " -> ".join(member_name(self.project.steps, item) for item in (*active, name)),
                step=active[-1],
            )
        step = self.project.steps.get(name)
        if step is None:
            raise _Problem(
                ResolutionCode.MISSING_STEP, "base.step", name,
                step=active[-1] if active else name, missing_subject=name,
            )
        base = step.base
        if isinstance(base, StepBase):
            if base.unresolved:
                raise _Problem(
                    ResolutionCode.MISSING_STEP, "base.step", base.step,
                    step=name, missing_subject=base.step,
                )
            parent = self.state(base.step, (*active, name))
            if base.row is not None:
                parent = self.select_row(name, base, parent)
        else:
            root_document = None
            root_pointer = ()
            document_uses = frozenset()
            documents = self.documents(name)
            if isinstance(base, DocumentReference):
                payload, reference = documents.base(base)
                origins = documents.source(reference, payload) if self.track_sources else None
                root_document = reference.document
                root_pointer = json_pointer_parts(reference.pointer)
            else:
                payload = self.read_base(name, base)
                origins = self.base_origins(name, base, payload) if self.track_sources else None
            if not isinstance(payload, dict):
                raise _Problem(
                    ResolutionCode.INVALID_PAYLOAD,
                    "base",
                    "step base must select an object",
                    step=name,
                )
            if step.kind == "analyze":
                payload = documents.composed_elements(payload, "payload")
            document_uses = frozenset(documents.used)
            parent = _StepState(
                step.kind,
                payload
                if isinstance(base, (DocumentReference, RunBase))
                else _pack(payload, "payload", name),
                origins=origins,
                document_uses=document_uses,
                root_document=root_document,
                root_pointer=root_pointer,
            )
        payload = parent.payload
        written = parent.written
        origins = parent.origins
        for i, layer in enumerate(step.deltas):
            if not isinstance(payload, dict):
                raise _Problem(
                    ResolutionCode.INVALID_DELTA,
                    layer.patches[0].path if layer.patches else "base",
                    "a root document reference is atomic",
                    step=name,
                    layer=layer.layer_id,
                )
            patches = [
                patch.model_copy(update={"value": _pack(patch.value, patch.path, name)})
                if patch.op != "remove"
                else patch
                for patch in layer.patches
            ]
            expressions: list[ExpressionNodePatch | None] = []
            expression_site, keyed_collection = self.patch_sites(parent, step.kind)

            try:
                payload, _, written = apply_composition_deltas(
                    payload,
                    [layer.model_copy(update={"patches": patches})],
                    ancestor_written_paths=written,
                    apply_patch=partial(
                        _apply_recording, expressions, expression_site=expression_site, keyed_collection=keyed_collection,
                    ),
                )
            except CompositionDeltaError as error:
                raise _Problem(
                    ResolutionCode.INVALID_DELTA,
                    error.path,
                    str(error),
                    step=name,
                    layer=error.layer,
                ) from error
            except ValueError as error:
                raise _Problem(
                    ResolutionCode.INVALID_DELTA,
                    "deltas",
                    diagnostic_detail(error),
                    step=name,
                    layer=layer.layer_id,
                ) from error
            if origins is not None:
                for j, (patch, expression) in enumerate(zip(patches, expressions, strict=True)):
                    path = ("deltas", str(i), "patches", str(j), "value")
                    source = ValueSource("step", name, pointer(path), step=name)
                    override = source_at(self.variant_sources, ("steps", name, *path))
                    origins = patch_source(
                        origins, patch, source_shape(patch.value, source, override), expression=expression,
                    )
        reads = self.reads(name, active)
        return _StepState(
            step.kind,
            payload,
            reads.sweep,
            dict(reads.inputs),
            tuple(dict.fromkeys((*parent.requires, *step.requires))),
            written,
            origins,
            parent.document_uses,
            parent.root_document,
            root_pointer=parent.root_pointer,
            set_fields=merge_named(parent.set_fields, step.set_fields),
            input_authors=reads.authors,
        )

    def reads(self, name: str, active: tuple[str, ...] = ()) -> StepReads:
        """What step ``name`` reads, as its base chain composes it."""
        if (found := self._reads.get(name)) is not None:
            return found
        if name in active:
            raise _Problem(
                ResolutionCode.STEP_CYCLE,
                "base.step",
                " -> ".join(member_name(self.project.steps, item) for item in (*active, name)),
                step=active[-1],
            )
        step = self.project.steps.get(name)
        if step is None:
            raise _Problem(
                ResolutionCode.MISSING_STEP, "base.step", name,
                step=active[-1] if active else name, missing_subject=name,
            )
        base = step.base
        parent = StepReads({}, {}, None)
        if isinstance(base, StepBase):
            if base.unresolved:
                raise _Problem(
                    ResolutionCode.MISSING_STEP, "base.step", base.step,
                    step=name, missing_subject=base.step,
                )
            parent = self.reads(base.step, (*active, name))
            if base.row is not None:
                parent = self.row_reads(name, base, parent)
        try:
            sweep = inherit_sweep(parent.sweep, step.sweep, author=name)
        except SweepInheritanceError as error:
            raise _Problem(
                ResolutionCode.INVALID_SWEEP, f"sweep.rows.{error.row}.from", str(error), step=name
            ) from error
        if isinstance(base, StepBase) and base.row is None and (
            entry := _base_entry(name, base, step.sweep, parent.sweep)
        ):
            sweep = (sweep or Sweep()).with_base_rule(entry)
        authors = merge_named(parent.authors, {role: None if binding is None else name for role, binding in step.inputs.items()})
        reads = self._reads[name] = StepReads(merge_named(parent.inputs, step.inputs), authors, sweep)
        return reads

    def row_reads(self, child: str, base: StepBase, parent: StepReads) -> StepReads:
        """What row ``base.row`` of ``base.step`` reads, as step ``child`` based on it inherits it: no sweep."""
        assert base.row is not None
        try:
            row = authored_row(parent.sweep, base.row)
        except SweepExpansionError as error:
            raise _Problem(
                ResolutionCode.INVALID_SWEEP, error.path, error.detail, step=error.author or base.step, span=error.span,
            ) from error
        if row is None:
            raise _Problem(ResolutionCode.UNKNOWN_ROW, "base.row", base.row, step=child, missing_subject=base.row)
        inputs = dict(parent.inputs)
        authors = dict(parent.authors)
        for path, write in row.patches.items():
            if (target := input_target(path)) is None:
                continue
            authors[target.role] = row.patch_authors.get(path, base.step)
            if target.member is None:
                try:
                    inputs[target.role] = input_binding_write(target.role, write)
                except ValueError as error:
                    raise _Problem(
                        ResolutionCode.INVALID_SWEEP, path, diagnostic_detail(error), step=base.step, layer=row.id,
                    ) from error
        return StepReads(_member_writes(_row_bindings(inputs, row), row, base.step), authors, None)

    def read_base(self, step: str, base: InlineBase | RunBase | ExternalBase) -> JsonValue:
        if isinstance(base, InlineBase):
            return base.inline
        if isinstance(base, RunBase):
            try:
                payload = self.readers.run(base.run) if self.readers.run is not None else None
            except OSError as error:
                raise _Problem(
                    ResolutionCode.MISSING_AUTHORITY, "base.run", str(error), step=step
                ) from error
            if payload is None:
                raise _Problem(ResolutionCode.MISSING_AUTHORITY, "base.run", base.run, step=step)
            return payload
        return _read_external(base, self.readers.external, "base", step=step)

    def select_row(self, child: str, base: StepBase, parent: _StepState) -> _StepState:
        assert base.row is not None
        try:
            row = authored_row(parent.sweep, base.row)
        except SweepExpansionError as error:
            raise _Problem(
                ResolutionCode.INVALID_SWEEP, error.path, error.detail, step=error.author or base.step, span=error.span,
            ) from error
        if row is None:
            raise _Problem(ResolutionCode.UNKNOWN_ROW, "base.row", base.row, step=child, missing_subject=base.row)
        state = self.apply_row(base.step, parent, row)
        state = replace(state, inputs=_member_writes(state.inputs, row, base.step))
        documents = self.row_documents(base.step, state)
        selected = self.finish(base.step, state, documents=documents)
        origins = (
            documents.inline_sources(state.payload, state.origins, "payload")
            if state.origins is not None
            else source_shape(
                selected.payload, ValueSource("upstream", base.step, step=base.step, row=base.row)
            )
            if self.track_sources
            else None
        )
        return _StepState(
            state.kind, selected.payload, inputs=selected.inputs, origins=origins, document_uses=selected.document_uses,
            root_document=state.root_document,
            root_pointer=state.root_pointer,
            set_fields=parent.set_fields,
        )

    def row_source(self, author: str, row: ExpandedRow, path: str) -> tuple[ValueSource, Any]:
        kind, *ids = row.patch_origins[path]
        match kind:
            case "sweep_value":
                axis, value = ids
                sweep = self.project.steps[author].sweep
                authored_axis = sweep.axes[axis] if sweep is not None else None
                axis_path = ("sweep", "axes", axis)
                match authored_axis:
                    case ListedAxis(values=values):
                        identity = sweep_value_identity_bytes(row.coordinates[axis].value)
                        index = next(
                            i
                            for i, item in enumerate(values)
                            if sweep_value_identity_bytes(item) == identity
                        )
                        target = (*axis_path, "values", str(index))
                    case SampledAxis():
                        target = (*axis_path, "draws", value)
                    case RangeAxis():
                        target = (*axis_path, "range")
                    case CheckpointRuleAxis():
                        target = (*axis_path, "checkpoint_rule")
                    case _:
                        target = (*axis_path, "values", value, "patches", path, "value")
                source = ValueSource(
                    "sweep_value", value, pointer(target), step=author, axis=axis, value=value
                )
                if isinstance(authored_axis, (ListedAxis, RangeAxis, SampledAxis)):
                    target_override = source_at(self.variant_sources, ("steps", author, *target))
                    path_override = source_at(
                        self.variant_sources, ("steps", author, *axis_path, "path")
                    )
                    return source, first_source(target_override) or path_override
            case "set_entry":
                axis, value, document = ids
                difference = pointer(tuple(path.split(".")[3:]))
                target = ("entries", value, "differences", difference, "value")
                source = ValueSource(
                    "document", document, pointer(target), step=author, axis=axis, value=value,
                )
                return source, source_at(self.variant_sources, ("documents", document, "payload", *target))
            case "exception":
                (exception,) = ids
                target = ("sweep", "exceptions", exception, "patches", path, "value")
                source = ValueSource("exception", exception, pointer(target), step=author)
            case _:
                (row_id,) = ids
                target = ("sweep", "rows", row_id, "patches", path, "value")
                source = ValueSource("step", author, pointer(target), step=author)
        return source, source_at(self.variant_sources, ("steps", author, *target))

    def apply_row(
        self,
        name: str,
        state: _StepState,
        row: ExpandedRow,
    ) -> _StepState:
        payload = state.payload
        inputs = state.inputs
        origins = state.origins
        documents: dict[str, list[_DocumentRowPatch]] = {}
        path = "sweep"
        address = None
        model_document = None
        fields = []
        document_uses = state.document_uses
        set_fields = state.set_fields
        expression_site, keyed_collection = self.patch_sites(state, state.kind)
        try:
            for path, write in row.patches.items():
                address = None
                model_document = None
                if (target := input_target(path)) is not None:
                    # A write to a member reaches the selection the run reads, which planning makes.
                    if target.member is None:
                        inputs = {**inputs, target.role: input_binding_write(target.role, write)}
                    continue
                if (use := set_field_target(path)) is not None:
                    set_fields = self.write_set_field(name, state, set_fields, use, write)
                    continue
                patch = sweep_patch(path, write)
                if isinstance(patch, SetField):
                    address = patch.address
                    target = model_field_target(path)
                    assert target is not None
                    model_document = target.document
                    if target.scope is not None:
                        raise ValueError("Use an unscoped Model field target in a step sweep")
                    fields.append((path, patch))
                    continue
                authored = patch.path
                validate_stored_patch_path(payload, authored)
                variation_index = None
                if state.kind == "evaluate" and (
                    lowered := subject_task_write(payload, patch)
                ) is not None:
                    patch, variation_index = lowered
                elif (target := document_write_target(payload, patch.path)) is not None:
                    document, document_path = target
                    if state.kind == "evaluate" and (
                        read := subject_model_read(self.project, payload, document)
                    ) is not None:
                        if origins is not None:
                            held = isinstance(source_at(origins, ("trial_documents",)), SourceObject)
                            slot = "trial_documents.model" if held else "trial_documents"
                            value = read["trial_documents"]["model"] if held else read["trial_documents"]
                            origins = patch_source(
                                origins, OverridePatch(op="add", path=slot, value=None), source_shape(value, None),
                            )
                        payload = read
                    documents.setdefault(document, []).append(_DocumentRowPatch(
                        patch.model_copy(update={"path": document_path}), authored,
                        partial(self.row_source, row.patch_authors.get(authored, name), row, authored),
                    ))
                    continue
                if not isinstance(payload, dict):
                    raise ValueError("a root document reference is atomic")
                if patch.path == MODEL_ATTACHMENTS or patch.path.startswith(MODEL_ATTACHMENTS + "."):
                    raise ValueError(
                        f"A sweep writes no {MODEL_ATTACHMENTS}; a Model difference is a patch into the Model document's"
                        " payload",
                    )
                if patch.op != "remove":
                    patch = patch.model_copy(update={"value": _pack(patch.value, patch.path, name)})
                variation = payload["params"]["variation"] if variation_index is not None else None
                train_setting = (
                    state.kind == "train" and patch.op == "replace"
                    and patch.path.startswith("settings.")
                )
                if train_setting:
                    payload = train_sweep_basis(payload, patch.path, self.training_methods)
                elif patch.op == "replace":
                    payload = self.declared_basis(state, payload, tuple(patch.path.split(".")))
                physical, expression = prepare_stored_patch(
                    payload, patch, expression_site=expression_site, keyed_collection=keyed_collection,
                )
                payload = replay_stored_patch_copy(payload, physical)
                if origins is not None:
                    author = row.patch_authors.get(authored, name)
                    source, override = self.row_source(author, row, authored)
                    if authored == patch.path or patch.path == "params.variation" and variation_index is None:
                        shape = source_shape(patch.value, source, override)
                    else:
                        edit = patch.value[variation_index] if variation_index is not None else patch.value
                        shape = SourceObject(source, {
                            key: source_shape(value, source, override) if key == "value" else source
                            for key, value in edit.items()
                        })
                    if variation is not None:
                        held = source_at(origins, ("params", "variation"))
                        previous_keys = sorted(variation) if isinstance(variation, dict) else map(str, range(len(variation)))
                        children = [source_at(held, (entry,)) for entry in previous_keys]
                        children[variation_index:variation_index + 1] = [shape]
                        shape = SourceList(getattr(held, "source", None), iter(children), patch.value)
                    parts = tuple(patch.path.split("."))
                    if train_setting and source_at(origins, parts) is None:
                        origins = place_source(origins, parts, shape)
                    else:
                        origins = patch_source(origins, patch, shape, expression=expression)
            if fields:
                if not isinstance(payload, dict):
                    raise ValueError("a root document reference is atomic")
                batches = payload.get(MODEL_ATTACHMENTS, {})
                if not isinstance(batches, dict):
                    raise ValueError("Model differences must be named batches")
                batch = "row-fields"
                while batch in batches:
                    batch += "-"
                records = [patch.model_dump(mode="json") for _, patch in fields]
                if origins is not None:
                    if MODEL_ATTACHMENTS not in payload:
                        origins = patch_source(origins, OverridePatch(
                            path=MODEL_ATTACHMENTS, op="add", value={},
                        ), source_shape({}, None))
                    sources = []
                    for path, patch in fields:
                        author = row.patch_authors.get(path, name)
                        sources.append(source_shape(patch.model_dump(mode="json"), *self.row_source(author, row, path)))
                    origins = patch_source(origins, OverridePatch(
                        path=f"{MODEL_ATTACHMENTS}.{batch}", op="add", value=records,
                    ), SourceList(None, iter(sources), records))
                payload = payload | {MODEL_ATTACHMENTS: batches | {batch: records}}
        except ValueError as error:
            # A refused use of a Set in trials is its author's: the steps based on it read it there.
            author = row.patch_authors.get(path, name) if set_field_target(path) is not None else name
            problem = _Problem(
                ResolutionCode.INVALID_SWEEP, path, diagnostic_detail(error), step=author, layer=row.id,
                document=model_document, model_address=address,
            )
            if path in row.patch_origins:
                origin, _ = self.row_source(row.patch_authors.get(path, name), row, path)
                problem.diagnostic = _at_sweep_origin(problem.diagnostic, origin)
            raise problem from error
        return _StepState(
            state.kind, payload, inputs=_row_bindings(inputs, row), requires=state.requires, origins=origins, document_uses=document_uses,
            root_document=state.root_document, root_pointer=state.root_pointer, row_document_patches={
                document: tuple(patches) for document, patches in documents.items()
            }, set_fields=set_fields,
        )

    def write_set_field(
        self, name: str, state: _StepState, fields: Mapping[str, TrialSetField], target: SetFieldTarget,
        write: PatchValue,
    ) -> Mapping[str, TrialSetField]:
        """The run's Sets in trials after a sweep patch at ``set_fields.<name>…``."""
        from feedbax.contracts.set_document import SET_DOCUMENT_SCHEMA_ID

        match state.kind:
            case "analyze":
                raise ValueError("An Analyze step cannot use a Set in trials.")
            case "report":
                raise ValueError("A Report step cannot use a Set in trials.")
        if state.sweep is not None and state.sweep.axes.get(target.name) is not None:
            raise ValueError("The step has an axis of this name.")
        fields = set_field_write(fields, target, write)
        if (use := fields.get(target.name)) is not None and not target.within:
            document = (self.read_document or self.project.documents.get)(use.axis.set)
            if document is None or document.schema_id != SET_DOCUMENT_SCHEMA_ID:
                raise ValueError("Choose a Set document.")
        return fields

    def declared_basis(self, state: _StepState, payload: Payload, path: tuple[str, ...]) -> Payload:
        """The payload with the declared default a sweep replaces at ``path`` exposed, where the payload omits it."""
        from feedbax.contracts.stored_regions import step_inline_model

        if state.root_document is None:
            model = step_inline_model(state.kind, payload)
        elif not state.root_pointer and (document := (self.read_document or self.project.documents.get)(
            state.root_document,
        )) is not None:
            model = stored_document_model(document.schema_id)
        else:
            model = None
        return declared_basis(model, payload, (path,), registries=self.readers.stored_regions) if model else payload

    def row_documents(self, name: str, state: _StepState, *, partial_figures: bool = False) -> _Documents:
        return _Documents(
            self.project, name, self.variant_sources, self.read_document,
            external=self.readers.figure_external if state.kind == "analyze" else None,
            partial_figures=partial_figures,
            row_patches=state.row_document_patches, training_methods=self.training_methods, regions=self.readers.stored_regions,
        )

    def finish(
        self, name: str, state: _StepState, *, check_requires: bool = True, partial_figures: bool = False,
        documents: _Documents | None = None, trial_resolution: _TrialResolution | None = None,
    ) -> ResolvedStep:
        if documents is None:
            documents = self.row_documents(name, state, partial_figures=partial_figures)
        document_ids = {"payload": state.root_document} if state.root_document is not None else {}
        document_pointers: dict[str, str] = {}
        # A delta or a row may have placed a composite since the base was composed.
        authored = documents.composed_elements(state.payload, "payload") if state.kind == "analyze" else state.payload
        if (
            trial_resolution is not None and isinstance(authored, dict)
            and not state.row_document_patches and state.origins is None and not partial_figures
        ):
            payload = trial_resolution.inline(documents, authored, document_ids, document_pointers)
        else:
            payload = documents.inline(
                authored, "payload", document_ids=document_ids, document_pointers=document_pointers,
            )
        input_documents = {}
        input_problems = []
        for role, value in state.inputs.items():
            if not isinstance(value, (InitialModelReference, LoadedModelReference, TaskDocumentReference, ObjectiveDocumentReference)):
                continue
            reference = value.source
            path = f"inputs.{role}"
            try:
                selected = documents.select(reference, path, _INPUT_NAMES[value.kind])
                document = self.project.documents[reference.document]
                input_documents[role] = read_payload(
                    RootDocument, {"schema": document.schema_id, "label": document.label, "payload": selected},
                )
            except _Problem as error:
                if not partial_figures:
                    raise
                input_problems.append(error.diagnostic)
                continue
            except ValidationError as error:
                diagnostic = _Problem(
                    ResolutionCode.INVALID_DOCUMENT, path, diagnostic_detail(error), step=name,
                    document=reference.document,
                )
                if not partial_figures:
                    raise diagnostic from error
                input_problems.append(diagnostic.diagnostic)
                continue
            document_ids[path] = reference.document
            if reference.pointer is not None:
                document_pointers[path] = reference.pointer
        if unused := state.row_document_patches.keys() - documents.used:
            document = min(unused)
            raise _Problem(
                ResolutionCode.INVALID_SWEEP, f"documents.{document}",
                "The row does not read this named document", step=name, document=document,
            )
        if not isinstance(payload, dict):
            raise _Problem(
                ResolutionCode.INVALID_PAYLOAD,
                "payload",
                "step payload must be an object",
                step=name,
            )
        if check_requires:
            for path in state.requires:
                if value_at(payload, path.split("."))[1] is not None:
                    continue
                raise _Problem(
                    ResolutionCode.UNBOUND_REQUIRED,
                    path,
                    "required payload path is unbound",
                    step=name,
                )
        return ResolvedStep(
            name,
            state.kind,
            payload,
            state.sweep,
            state.inputs,
            (
                dict(
                    documents.source_leaves(state.payload, state.origins, "payload")
                )
                if state.origins is not None
                else None
            ),
            document_ids,
            state.document_uses.union(documents.used),
            document_pointers,
            (*documents.figure_problems.values(), *input_problems),
            input_documents,
            state.set_fields,
        )


def _apply_recording(
    expressions: list[ExpressionNodePatch | None], owned: dict, patch: OverridePatch, *,
    expression_site: ExpressionSite, keyed_collection: KeyedPatchCollection,
) -> None:
    """Apply ``patch`` to ``owned`` and record the expression node it wrote."""
    expressions.append(apply_stored_patch_in_place(
        owned, patch, expression_site=expression_site, keyed_collection=keyed_collection,
    ))


def _member_writes(inputs: dict[str, InputBinding], row: ExpandedRow, step: str) -> dict[str, InputBinding]:
    """The bindings an authored row reads, with its writes to their members, as a step based on the row inherits
    them. Planning a row writes its members into the selection the run reads instead."""
    written = dict(inputs)
    for path, write in row.patches.items():
        if (target := input_target(path)) is not None and target.member is not None:
            try:
                written[target.role] = input_member_write(written.get(target.role), target.member, write)
            except ValueError as error:
                raise _Problem(ResolutionCode.INVALID_SWEEP, path, str(error), step=step) from error
    return written


def _row_bindings(inputs: dict[str, InputBinding], row: ExpandedRow) -> dict[str, InputBinding]:
    """The bindings a run reads: a listed document role binds the document its input axis gives the run, or its one
    document."""
    bound = inputs
    for role, binding in inputs.items():
        if not isinstance(binding, list) or not document_subject(binding):
            continue
        members = dict(zip(document_member_keys(binding), binding, strict=True))
        key = row.input_keys.get(role)
        member = members.get(key) if key is not None else binding[0] if len(binding) == 1 else None
        if member is not None:
            bound = {**bound, role: member}
    return bound


@dataclass(frozen=True, eq=False)
class StepComposition:
    """Composed authored state, independent of the project used to resolve rows."""

    name: str
    _state: _StepState

    @cached_property
    def row_basis(self) -> str:
        """Hash what a row's payload is resolved from before its own patches: the ordered payload, the document it is read
        from and the required paths."""
        state = self._state
        return sha256_bytes(to_json((
            state.payload, state.requires, sorted(state.document_uses), state.root_document, state.root_pointer,
        )))

    @property
    def kind(self) -> StepKind:
        return self._state.kind

    @property
    def sweep(self) -> Sweep | None:
        return self._state.sweep

    @property
    def inputs(self) -> Mapping[str, InputBinding]:
        return self._state.inputs

    @property
    def requires(self) -> tuple[str, ...]:
        return self._state.requires

    @property
    def input_authors(self) -> Mapping[str, str]:
        """Each input role's author: the step whose authored text binds it."""
        return self._state.input_authors

    def bind(
        self,
        project: Project,
        *,
        readers: BaseReaders = BaseReaders(),
        variant_sources: Any = None,
        read_document: Callable[[str], Document | None] | None = None,
        training_methods: TrainSettingsResolver[TrainMethodSettings] | None = None,
    ) -> StepTemplate:
        return StepTemplate(
            self, _Resolver(
                project, readers, self._state.origins is not None, variant_sources, read_document,
                training_methods=training_methods,
            )
        )


@dataclass(frozen=True)
class StepTemplate:
    """Composed step whose requirements are checked on each final row."""

    composition: StepComposition
    _resolver: _Resolver

    @property
    def name(self) -> str:
        return self.composition.name

    @property
    def sweep(self) -> Sweep | None:
        return self.composition.sweep

    @property
    def inputs(self) -> Mapping[str, InputBinding]:
        return self.composition.inputs

    @property
    def requires(self) -> tuple[str, ...]:
        return self.composition.requires

    @property
    def input_authors(self) -> Mapping[str, str]:
        return self.composition.input_authors

    def authored_payload(self) -> Payload:
        """Read composed values before dereferencing their named documents."""
        payload = self.composition._state.payload
        if not isinstance(payload, dict):
            raise ValueError("A root document reference is not an editable payload.")
        return to_jsonable_python(payload, by_alias=True)

    def sweep_source(self, row: ExpandedRow, path: str) -> ValueSource:
        """The authored location of a named patch applied to this row."""
        source, _ = self._resolver.row_source(row.patch_authors.get(path, self.name), row, path)
        return source

    def source_leaf(self, row: ExpandedRow, parts: tuple[str, ...]) -> ValueSource | None:
        try:
            state = self._resolver.apply_row(self.name, self.composition._state, row)
            return self._resolver.row_documents(self.name, state).source_leaf(state.payload, state.origins, parts)
        except _Problem as error:
            raise ValueError(error.diagnostic.detail) from error

    def has_model_differences(self, row: ExpandedRow) -> bool:
        state = self._resolver.apply_row(self.name, self.composition._state, row)
        return isinstance(state.payload, dict) and bool(state.payload.get(MODEL_ATTACHMENTS))

    def resolve(
        self, row: ExpandedRow | None = None, *, include_sources: bool = False, partial_figures: bool = False,
        trial_resolution: _TrialResolution | None = None, check_requires: bool = True,
    ) -> ResolvedStep | ProjectDiagnostic:
        try:
            state = self.composition._state
            if not include_sources and state.origins is not None:
                state = replace(state, origins=None)
            if row is not None:
                state = self._resolver.apply_row(self.composition.name, state, row)
            return self._resolver.finish(
                self.composition.name, state, partial_figures=partial_figures, trial_resolution=trial_resolution,
                check_requires=check_requires,
            )
        except _Problem as error:
            if row is not None:
                return replace(error.diagnostic, row=row.id)
            return error.diagnostic


def compose_step(
    project: Project,
    step: str,
    *,
    readers: BaseReaders = BaseReaders(),
    track_sources: bool = False,
    variant_sources: Any = None,
    read_document: Callable[[str], Document | None] | None = None,
    inline_origin: Callable[[Payload, ValueSource], Any] = source_shape,
    training_methods: TrainSettingsResolver[TrainMethodSettings] | None = None,
) -> StepTemplate | ProjectDiagnostic:
    """Compose inherited layers and prepare a step for sweep expansion."""
    resolver = _Resolver(
        project, readers, track_sources, variant_sources, read_document, inline_origin, training_methods=training_methods,
    )
    try:
        state = resolver.state(step)
        return StepTemplate(StepComposition(step, state), resolver)
    except _Problem as error:
        return error.diagnostic


def compose_reads(project: Project, step: str) -> StepReads | ProjectDiagnostic:
    """What ``step`` reads, as its base chain composes it, without composing its payload."""
    try:
        return _Resolver(project, BaseReaders()).reads(step)
    except _Problem as error:
        return error.diagnostic


def resolve_step(
    project: Project, step: str, *, readers: BaseReaders = BaseReaders()
) -> ResolvedStep | ProjectDiagnostic:
    """Resolve one named step through base composition and static sweep refinement."""
    template = compose_step(project, step, readers=readers)
    return template if isinstance(template, ProjectDiagnostic) else template.resolve()


def validate_project_documents(
    project: Project,
    schemas: Mapping[str, Callable[[JsonValue], object]],
    *,
    readers: BaseReaders = BaseReaders(),
) -> tuple[ProjectDiagnostic, ...]:
    """Validate inlined document payloads using the caller's explicit schema authorities."""
    documents = _Documents(project, external=readers.figure_external, regions=readers.stored_regions)
    failures = []
    for name, document in project.documents.items():
        validator = schemas.get(document.schema_id)
        if validator is None:
            failures.append(
                ProjectDiagnostic(
                    ResolutionCode.UNKNOWN_SCHEMA, "schema", document.schema_id, document=name
                )
            )
            continue
        try:
            payload = documents.inline(DocumentReference(document=name), "payload")
            validator(payload)
        except _Problem as error:
            owner = error.diagnostic.document
            if owner != name and owner in base_chain(project.documents, name):
                continue
            failures.append(replace(error.diagnostic, document=name))
        except ValueError as error:
            if isinstance(error, ValidationError):
                failures.extend(
                    ProjectDiagnostic(
                        ResolutionCode.INVALID_DOCUMENT, failure.path("payload"), failure.message, document=name,
                    )
                    for failure in validation_failures(error)
                )
            else:
                failures.append(
                    ProjectDiagnostic(
                        ResolutionCode.INVALID_DOCUMENT,
                        "payload",
                        str(error),
                        document=name,
                    )
                )
    return tuple(failures)
