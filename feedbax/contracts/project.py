"""The semantic project shared by text authoring and Studio."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Annotated, Any, Literal, Protocol

from pydantic import Field, JsonValue, StringConstraints, TypeAdapter, ValidationError, field_validator, model_validator
from pydantic_core import PydanticCustomError

from feedbax.contracts.artifact_custody import ContentTreeRef
from feedbax.contracts.base import SharedModel, StrictModel
from feedbax.contracts.loaded_model import ImportedModelSource, LoadedModelAsset
from feedbax.contracts.model_checkpoint import SemanticModelEncoding
from feedbax.contracts.matrix_core import apply_value_patch_in_place, ensure_value_collection
from feedbax.contracts.model_attachment import MODEL_ATTACHMENTS
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.project_inputs import (
    DocumentReference as DocumentReference, InputBinding, NonemptyText, Pointer as Pointer, ProjectName,
)
from feedbax.contracts.project_sweep import PatchPath, SetAxis, Sweep, TrialSetField, merge_named
from feedbax.contracts.run_matrix import MatrixCompositionDelta
from feedbax.contracts.train_guard import Guard

type Payload = dict[str, JsonValue]
type DifferencePointer = Annotated[Pointer, StringConstraints(min_length=1)]
type KeyedCollectionPath = Callable[[tuple[str, ...]], bool]
type Sha256 = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
type StepKind = Literal["train", "synthesize", "evaluate", "analyze", "report"]
type ProjectModelArchive = Annotated[str, StringConstraints(pattern=r"^models/[A-Za-z0-9_][A-Za-z0-9_-]*\.feedbax-model$")]


class _LabelledMember(Protocol):
    @property
    def label(self) -> str: ...


def member_name(members: Mapping[str, _LabelledMember], key: str) -> str:
    """A member named outside its frame: a step by its group's path and its label, any other member by its label."""
    member = members.get(key)
    if member is None:
        return f"missing reference {key!r}"
    return member.name if isinstance(member, Step) else member.label


def json_pointer_parts(pointer: str | None) -> tuple[str, ...]:
    """Decode an already validated JSON Pointer."""
    if not pointer:
        return ()
    return tuple(token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/"))


def value_at(root: object, parts: Iterable[str]) -> tuple[bool, Any]:
    """Whether a JSON value holds a member at the decoded path ``parts``, and that member, or ``None``.

    A list member is named by its index without leading zeros, as in a JSON Pointer.
    """
    value = root
    for part in parts:
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and _is_index(part) and int(part) < len(value):
            value = value[int(part)]
        else:
            return False, None
    return True, value


def _is_index(part: str) -> bool:
    return part == "0" or (part.isascii() and part.isdigit() and not part.startswith("0"))


class SetProjectValue(StrictModel):
    op: Literal["add", "replace"]
    path: DifferencePointer
    value: JsonValue


class RemoveProjectValue(StrictModel):
    op: Literal["remove"]
    path: DifferencePointer


class OrderProjectValue(StrictModel):
    op: Literal["order"]
    path: DifferencePointer
    order: list[NonemptyText]

    @field_validator("order")
    @classmethod
    def _unique_keys(cls, order: list[str]) -> list[str]:
        if len(set(order)) != len(order):
            raise ValueError("A collection order cannot name a key more than once")
        return order


type ProjectValueEdit = Annotated[
    SetProjectValue | RemoveProjectValue | OrderProjectValue, Field(discriminator="op")
]


class EnsureDocumentCollection(StrictModel):
    op: Literal["ensure"]
    path: DifferencePointer
    collection: Literal["object", "array"]


type DocumentEdit = Annotated[
    SetProjectValue | RemoveProjectValue | OrderProjectValue | EnsureDocumentCollection, Field(discriminator="op")
]


def _no_keyed_collections(_parts: tuple[str, ...]) -> bool:
    return False


def apply_document_edit(
    root: dict[str, Any], edit: DocumentEdit, value: Any, *,
    keyed_collection: KeyedCollectionPath = _no_keyed_collections,
) -> None:
    parts = json_pointer_parts(edit.path)
    if isinstance(edit, EnsureDocumentCollection):
        ensure_value_collection(root, parts, value, path=edit.path)
    elif isinstance(edit, OrderProjectValue):
        _keyed_collection_parts(edit.path, keyed_collection)
        ordered = _ordered(_difference_object(root, parts, edit.path), edit.order)
        apply_value_patch_in_place(root, parts, "replace", ordered, path=edit.path)
    else:
        apply_value_patch_in_place(root, parts, edit.op, value, path=edit.path)


def document_edit_value(edit: DocumentEdit) -> JsonValue:
    if isinstance(edit, EnsureDocumentCollection):
        return {} if edit.collection == "object" else []
    return edit.value if isinstance(edit, SetProjectValue) else None


def apply_document_edits(
    root: dict[str, Any], edits: Sequence[DocumentEdit], *,
    keyed_collection: KeyedCollectionPath = _no_keyed_collections,
) -> None:
    for edit in edits:
        apply_document_edit(root, edit, document_edit_value(edit), keyed_collection=keyed_collection)


class LoadedModelDocument(StrictModel):
    model: DocumentReference
    """The Model's project address for navigation."""

    model_revision: LoadedModelAsset
    """The exact scientific Model projection at import."""

    weights: LoadedModelAsset
    """The canonical descriptor of the native weights tree."""

    encoding_sha256: Sha256
    archive: ProjectModelArchive | None = Field(default=None, exclude_if=lambda value: value is None)
    """A portable archive at a path other than the one implied by the document key."""

    def archive_path(self, document: str) -> str:
        return self.archive or f"models/{document}.feedbax-model"

    def lower(self) -> ImportedModelSource:
        descriptor = self.weights.lower()
        return ImportedModelSource(
            kind="imported",
            model=self.model_revision.lower(),
            weights=ContentTreeRef(descriptor=descriptor),
            encoding=SemanticModelEncoding(descriptor_sha256=self.encoding_sha256),
        )

    @classmethod
    def from_source(cls, model: DocumentReference, source: ImportedModelSource) -> LoadedModelDocument:
        return cls(
            model=model, model_revision=LoadedModelAsset.from_ref(source.model),
            weights=LoadedModelAsset.from_ref(source.weights.descriptor),
            encoding_sha256=source.encoding.descriptor_sha256,
        )


def check_document_schema(schema_id: str) -> None:
    from feedbax.contracts.document_kinds import document_kinds

    registry = document_kinds()
    if schema_id in registry:
        return
    family = schema_id.rsplit(".v", 1)[0]
    successor = next((name for name in registry if name.rsplit(".v", 1)[0] == family), None)
    if successor is not None:
        raise ValueError(f"Unsupported document schema {schema_id!r}. Expected {successor!r}.")
    raise ValueError(f"No registered stored document has schema {schema_id!r}.")


def check_typed_payload(schema_id: str, payload: JsonValue) -> None:
    from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA, check_analysis_labels
    from feedbax.contracts.document_kinds import document_kinds

    check_document_schema(schema_id)
    if schema_id == ANALYSIS_SCHEMA:
        check_analysis_labels(payload)
    elif not (kind := document_kinds()[schema_id]).drafts:
        kind.stored.model_validate(payload)


class RootDocument(SharedModel):
    """A document whose file holds its whole payload. ``label`` is only what Studio shows, and enters no request."""

    schema_id: NonemptyText = Field(alias="schema")
    label: NonemptyText
    payload: JsonValue

    @model_validator(mode="after")
    def _typed_payload(self) -> RootDocument:
        check_typed_payload(self.schema_id, self.payload)
        return self


class SetDocumentValue(SharedModel):
    value: JsonValue


class RemoveDocumentValue(SharedModel):
    op: Literal["remove"]


class OrderDocumentMembers(SharedModel):
    order: list[str]


type DocumentDifference = SetDocumentValue | RemoveDocumentValue | OrderDocumentMembers
type Differences = dict[DifferencePointer, DocumentDifference]
type EditDifferences = dict[DifferencePointer, SetDocumentValue | RemoveDocumentValue]


def check_disjoint(differences: Mapping[DifferencePointer, DocumentDifference]) -> None:
    """Refuse a difference inside a value replaced or removed by another difference."""
    paths = sorted((json_pointer_parts(path), difference) for path, difference in differences.items())
    for (outer, difference), (inner, _) in zip(paths, paths[1:]):
        if not isinstance(difference, OrderDocumentMembers) and inner[: len(outer)] == outer:
            raise ValueError(f"difference {pointer(inner)!r} lies under {pointer(outer)!r}")


class DocumentBase(SharedModel):
    document: ProjectName
    unresolved: Literal[True] | None = Field(default=None, exclude_if=lambda value: value is None)


class BasedDocument(SharedModel):
    """A document whose payload is its base's composed payload with ``differences`` applied.

    A difference sets or removes a value or orders a keyed collection at a JSON pointer. No difference
    lies under a set or remove, and none passes through a list. ``label`` belongs to this document and enters
    no request.
    """

    schema_id: NonemptyText = Field(alias="schema")
    label: NonemptyText
    base: DocumentBase
    differences: Differences = Field(default_factory=dict)

    @model_validator(mode="after")
    def _disjoint_differences(self) -> BasedDocument:
        check_document_schema(self.schema_id)
        check_disjoint(self.differences)
        return self


type Document = RootDocument | BasedDocument
DOCUMENT: TypeAdapter[Document] = TypeAdapter(Document)


class DifferenceNotApplied(ValueError):
    """A difference whose site the base no longer has."""

    def __init__(self, path: str, detail: str):
        self.path = path
        super().__init__(detail)


def diff(
    base: Payload, content: Payload, *, keyed_collection: KeyedCollectionPath = _no_keyed_collections,
    atomic_value: KeyedCollectionPath = _no_keyed_collections,
) -> Differences:
    """The member edits and collection orders that turn ``base`` into ``content``."""
    differences: Differences = {}
    orders: dict[DifferencePointer, OrderDocumentMembers] = {}

    def walk(before: dict[str, Any], after: dict[str, Any], parts: tuple[str, ...]) -> None:
        if parts and keyed_collection(parts):
            edited_keys = [key for key in before if key in after] + [key for key in after if key not in before]
            if edited_keys != list(after):
                orders[pointer(parts)] = OrderDocumentMembers(order=list(after))
        for key, value in after.items():
            child = (*parts, key)
            if key not in before:
                differences[pointer(child)] = SetDocumentValue(value=value)
            elif isinstance(value, dict) and isinstance(before[key], dict) and not atomic_value(child):
                walk(before[key], value, child)
            elif not same_json(before[key], value):
                differences[pointer(child)] = SetDocumentValue(value=value)
        for key in before:
            if key not in after:
                differences[pointer((*parts, key))] = RemoveDocumentValue(op="remove")

    walk(base, content, ())
    differences.update(sorted(orders.items(), key=lambda item: item[0].count("/")))
    return differences


def _difference_object(payload: Payload, parts: Sequence[str], path: str) -> Payload:
    value: JsonValue = payload
    for part in parts:
        value = value.get(part) if isinstance(value, dict) else None
    if not isinstance(value, dict):
        raise DifferenceNotApplied(path, f"the base has no object at {pointer(tuple(parts)) or '/'}")
    return value


def _keyed_collection_parts(path: str, keyed_collection: KeyedCollectionPath) -> tuple[str, ...]:
    parts = json_pointer_parts(path)
    if not keyed_collection(parts):
        raise DifferenceNotApplied(path, f"the document has no keyed collection at {path}")
    return parts


def _ordered(collection: Payload, order: Sequence[str]) -> Payload:
    return {key: collection[key] for key in order if key in collection} | collection


class SharedCopy:
    """A copy of a JSON object that shares every value with the original except the objects on paths written through it.

    Writing through `object_at` never changes the original or any value it shares with other trees.
    """

    def __init__(self, base: Payload):
        self.root: Payload = dict(base)
        self._owned = {id(self.root)}

    def object_at(self, parts: Sequence[str]) -> Payload | None:
        """The object at ``parts``, copied along with each object above it that is still shared; None if there is none."""
        parent = self.root
        for part in parts:
            child = parent.get(part)
            if not isinstance(child, dict):
                return None
            if id(child) not in self._owned:
                child = parent[part] = dict(child)
                self._owned.add(id(child))
            parent = child
        return parent


def apply_differences(
    base: Payload, differences: Mapping[DifferencePointer, DocumentDifference], *,
    keyed_collection: KeyedCollectionPath = _no_keyed_collections,
) -> Payload:
    """Apply edits in stored order, then apply collection orders from outermost to innermost.

    Neither ``base`` nor a difference's value is changed or copied: the result has new objects along each difference's
    path and shares every other value with them.
    """
    result = SharedCopy(base)

    def owned_object(parts: Sequence[str], path: str) -> Payload:
        if (found := result.object_at(parts)) is None:
            raise DifferenceNotApplied(path, f"the base has no object at {pointer(tuple(parts)) or '/'}")
        return found

    orders = []
    for path, difference in differences.items():
        if isinstance(difference, OrderDocumentMembers):
            orders.append((path, difference))
            continue
        *parents, key = json_pointer_parts(path)
        parent = owned_object(parents, path)
        if isinstance(difference, SetDocumentValue):
            parent[key] = difference.value
        else:
            parent.pop(key, None)
    for path, difference in sorted(orders, key=lambda item: item[0].count("/")):
        collection = owned_object(_keyed_collection_parts(path, keyed_collection), path)
        ordered = _ordered(collection, difference.order)
        collection.clear()
        collection.update(ordered)
    return result.root


def same_json(left: Any, right: Any) -> bool:
    """Authored edit equality, including the legacy distinction between integer and real literals."""
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(
            same_json(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list):
        return isinstance(right, list) and len(left) == len(right) and all(
            same_json(a, b) for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right


def base_chain(documents: Mapping[str, Document], name: str) -> tuple[str, ...]:
    """``name`` followed by its base, that document's base, and so on.

    The chain ends at a root document, at a missing document, or before a document it already holds;
    composing the document reports the last two.
    """
    chain: list[str] = []
    current: str | None = name
    while current is not None and current not in chain and (document := documents.get(current)) is not None:
        chain.append(current)
        current = document.base.document if isinstance(document, BasedDocument) and not document.base.unresolved else None
    return tuple(chain)


def based_on(documents: Mapping[str, Document], name: str) -> tuple[str, ...]:
    """The documents whose base is ``name``, by name."""
    return tuple(sorted(
        other for other, document in documents.items()
        if isinstance(document, BasedDocument) and not document.base.unresolved and document.base.document == name
    ))


class InlineBase(StrictModel):
    inline: Payload


class BaseRuns(StrictModel):
    """The runs of the base step a step keeps: those its run rule chooses, read against the base's axes."""

    rule: str

    @field_validator("rule")
    @classmethod
    def _has_terms(cls, rule: str) -> str:
        if not rule.strip():
            raise ValueError("A base run rule needs a term")
        return rule


class StepBase(StrictModel):
    """Another step this step is based on: one explicit row of it, or the runs a rule chooses, or every run.

    Without ``optional`` the step takes the base's own runs only: none with a value on an optional axis of the base.
    """

    step: ProjectName
    row: ProjectName | None = None
    where: BaseRuns | None = Field(default=None, exclude_if=lambda value: value is None)
    optional: bool = Field(default=False, exclude_if=lambda optional: not optional)
    unresolved: Literal[True] | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _row_or_runs(self) -> StepBase:
        if self.row is not None and self.where is not None:
            raise ValueError("A base names one row or a rule on its runs, not both")
        if self.row is not None and self.optional:
            raise ValueError("A base names one row or takes its optional runs, not both")
        return self


class RunBase(StrictModel):
    run: NonemptyText


class ExternalBase(StrictModel):
    path: NonemptyText
    sha256: Sha256
    pointer: Pointer | None = None


type Base = InlineBase | DocumentReference | StepBase | RunBase | ExternalBase


class StepNote(StrictModel):
    issue: str | None = None
    reason: str | None = None
    replaces: str | None = None


class Step(StrictModel):
    """A card. Its key (the dict key, or the file stem in a text project) is how the project refers to it;
    ``label`` is only what Studio and the CLI show, and enters no request, run key or reference."""

    kind: StepKind
    label: NonemptyText
    base: Base
    deltas: list[MatrixCompositionDelta] = Field(default_factory=list)
    sweep: Sweep | None = None
    set_fields: dict[ProjectName, TrialSetField | None] = Field(default_factory=dict, exclude_if=lambda value: not value)
    """The Sets the step uses in trials, as changes to those of the step it is based on: a field replaces the base's
    field of its name or adds one, and None removes it."""
    inputs: dict[ProjectName, InputBinding | None] = Field(default_factory=dict)
    requires: list[PatchPath] = Field(default_factory=list)
    note: StepNote | None = None
    group: list[NonemptyText] = Field(default_factory=list, exclude_if=lambda value: not value)
    """The path of the group the step is shown in, outermost first; empty for none. It enters no request, run key or
    reference."""
    guards: tuple[Guard, ...] = Field(default=(), exclude_if=lambda value: not value)
    """A Train's conditions on its metrics, checked as it runs. They enter no request and are not inherited."""
    keep: bool | None = None
    """Whether the Store keeps the outputs of an Analyze step's operations that do not set their own, or an Evaluate
    step's outputs that ``keep_outputs`` does not mark; None takes the setting of the step it is based on, and with
    none an Analyze step keeps them and an Evaluate step keeps its kind's default. It enters no request. A value
    equal to the one it would take is not held (``Project``)."""
    keep_outputs: dict[str, bool] = Field(
        default_factory=dict, exclude_if=lambda value: not value,
    )
    """An Evaluate step's exceptions to ``keep``, by output name or by a name prefix ending in ``/``; the longest
    entry that matches an output decides it. Entries are added to those of the step it is based on. It enters no
    request, and an entry equal to what it would inherit is not held (``Project``)."""

    @field_validator("group", mode="before")
    @classmethod
    def _group_is_a_path(cls, value: object) -> object:
        if isinstance(value, str):
            raise PydanticCustomError("group_path", "A group is written as a list of names, outermost first.")
        return value

    @property
    def name(self) -> str:
        """The step named outside its group's frame and outside a figure: its group's path and its label."""
        return step_text(self.group, self.label)

    @model_validator(mode="after")
    def _no_model_difference(self) -> Step:
        if self.guards and self.kind != "train":
            raise ValueError("Only a Train step has guards")
        if self.keep is not None and self.kind not in ("analyze", "evaluate"):
            raise ValueError("Only an Analyze or Evaluate step sets whether its results are kept")
        if self.keep_outputs and self.kind != "evaluate":
            raise ValueError("Only an Evaluate step marks its outputs kept one by one")
        if self.keep_outputs.get("summary") is False:
            raise ValueError("An Evaluate's summary is always kept")
        if isinstance(self.base, InlineBase) and isinstance(self.base.inline, dict) and MODEL_ATTACHMENTS in self.base.inline:
            raise ValueError(f"A step holds no {MODEL_ATTACHMENTS}; a Model change is a document based on the Model")
        if any(
            patch.path == MODEL_ATTACHMENTS or patch.path.startswith(MODEL_ATTACHMENTS + ".")
            for delta in self.deltas for patch in delta.patches
        ):
            raise ValueError(f"A step's deltas write no {MODEL_ATTACHMENTS}; a Model change is a document based on the Model")
        if not isinstance(self.base, StepBase) and None in self.set_fields.values():
            raise ValueError("Only a step based on another step removes a Set field")
        return self


PATH_SEPARATOR = " / "
"""Between the names of a group path shown as text. The text is for reading and is never parsed."""


def group_text(path: Sequence[str]) -> str:
    """A group named outside its frame: its path, joined ("Hold pilot / Test bank")."""
    return PATH_SEPARATOR.join(path)


def step_text(path: Sequence[str], label: str) -> str:
    """A step named outside its group's frame: its group's path and its label ("Hold pilot / Test bank / Responses").

    A figure, table or Report view prints a step's label alone, and a path only to tell apart two of its values that
    share a label (``printed_names``)."""
    return PATH_SEPARATOR.join((*path, label))


def _lineage_walk(steps: Mapping[str, Step], name: str) -> tuple[tuple[str, ...], str | None]:
    members: list[str] = []
    current = name
    while current not in members:
        if (step := steps.get(current)) is None:
            return tuple(members), current
        members.append(current)
        if not isinstance(step.base, StepBase) or step.base.unresolved:
            break
        current = step.base.step
    return tuple(members), None


def step_lineage(steps: Mapping[str, Step], name: str) -> tuple[str, ...]:
    """``name`` followed by the step it is based on, that step's base, and so on; a cycle, a missing step or a base
    marked unresolved ends it. The one walk of a step's base chain."""
    return _lineage_walk(steps, name)[0]


def step_lineage_reads(steps: Mapping[str, Step], name: str) -> tuple[str, ...]:
    """The names a composition of step ``name`` depends on: its lineage and the missing step that ends it, whose
    appearance would change the composition."""
    members, missing = _lineage_walk(steps, name)
    return members if missing is None else (*members, missing)


def step_set_fields(steps: Mapping[str, Step], name: str) -> dict[str, TrialSetField]:
    """The Sets step ``name`` uses in trials: those of its base step, changed by its own."""
    fields: dict[str, TrialSetField] = {}
    for member in reversed(step_lineage(steps, name)):
        fields = merge_named(fields, steps[member].set_fields)
    return fields


def step_sets(steps: Mapping[str, Step], name: str) -> frozenset[str]:
    """The Sets step ``name`` uses, through its bases: across runs, by an axis of a sweep, and in trials."""
    lineage = step_lineage(steps, name)
    return frozenset(
        {field.axis.set for field in step_set_fields(steps, name).values()}
        | {axis.set for member in lineage if (sweep := steps[member].sweep) is not None
           for axis in sweep.axes.values() if isinstance(axis, SetAxis)}
    )


def document_references(value: Any, at: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], DocumentReference]]:
    """Each reference to a document a stored value holds, with its path in the value."""
    if isinstance(value, dict):
        if isinstance(value.get("document"), str):
            try:
                yield at, DocumentReference.model_validate(value)
                return
            except ValidationError:
                pass
        for key, item in value.items():
            yield from document_references(item, (*at, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from document_references(item, (*at, str(index)))


def _chain_keep(steps: Mapping[str, Step], chain: Sequence[str]) -> bool | None:
    return next((keep for member in chain if (keep := steps[member].keep) is not None), None)


def step_keep(steps: Mapping[str, Step], name: str) -> bool:
    """Whether Analyze step ``name`` keeps the outputs of its operations that do not set their own: its own setting,
    else that of the nearest step in its base chain that has one, else kept."""
    keep = _chain_keep(steps, step_lineage(steps, name))
    return True if keep is None else keep


def step_kept_outputs(steps: Mapping[str, Step], name: str) -> tuple[bool | None, dict[str, bool]]:
    """Evaluate step ``name``'s ``keep``, from its base chain as ``step_keep`` reads it but None where no step sets
    it, and its ``keep_outputs`` added to those of its base chain."""
    chain = step_lineage(steps, name)
    marked: dict[str, bool] = {}
    for member in reversed(chain):
        marked |= steps[member].keep_outputs
    return _chain_keep(steps, chain), marked


def restated_keep(steps: Mapping[str, Step], names: Iterable[str] | None = None) -> dict[str, Step]:
    """Each step of ``steps``, or of its ``names``, that restates its ``keep`` or a ``keep_outputs`` entry, as it would
    be with neither restated: a value equal to the one it would take from its base chain, or the kind's default, is
    not held."""
    from feedbax.contracts.outputs import EVALUATE_STATES

    changed = {}
    for name in steps if names is None else names:
        step = steps[name]
        if step.keep is None and not step.keep_outputs:
            continue
        base = step.base
        if not isinstance(base, StepBase):
            keep, marked = (True if step.kind == "analyze" else None), {}
        elif base.unresolved or base.step not in steps:
            continue
        elif step.kind == "analyze":
            keep, marked = step_keep(steps, base.step), {}
        else:
            keep, marked = step_kept_outputs(steps, base.step)
        update: dict[str, Any] = {}
        if step.keep == keep:
            update["keep"] = None
        keep = keep if step.keep is None else step.keep
        own = dict(step.keep_outputs)
        for entry, value in step.keep_outputs.items():
            others = marked | {key: kept for key, kept in own.items() if key != entry}
            inherited = marked[entry] if entry in marked else EVALUATE_STATES.kept(entry, keep, others)
            if value == inherited:
                del own[entry]
        if own != step.keep_outputs:
            update["keep_outputs"] = own
        if update:
            changed[name] = step.model_copy(update=update)
    return changed


def set_field_changes(
    steps: Mapping[str, Step], name: str, fields: Mapping[str, TrialSetField],
) -> dict[str, TrialSetField | None]:
    """What step ``name`` stores so that it uses ``fields`` in trials: each field its base lacks or holds otherwise,
    and None for each one of the base's it does not use."""
    base = steps[name].base
    inherited = step_set_fields(steps, base.step) if isinstance(base, StepBase) and not base.unresolved else {}
    return {axis: field for axis, field in fields.items() if inherited.get(axis) != field} | {
        axis: None for axis in inherited if axis not in fields
    }


class Project(StrictModel):
    documents: dict[ProjectName, Document] = Field(default_factory=dict)
    steps: dict[ProjectName, Step] = Field(default_factory=dict)
    sweep: Sweep | None = None

    @model_validator(mode="after")
    def _check_project_variants(self) -> Project:
        if self.sweep is not None and any(row is None for row in self.sweep.rows.values()):
            raise ValueError("project variants have no inherited rows to remove")
        return self

    @model_validator(mode="after")
    def _inherited_keep(self) -> Project:
        """A step's ``keep`` or ``keep_outputs`` entry equal to the value it would take otherwise is not held, as a
        restated default is not."""
        self.steps.update(restated_keep(self.steps))
        return self
