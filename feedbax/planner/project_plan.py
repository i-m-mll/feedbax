"""Compile authored project requests and resolve explicit Store subjects."""

from __future__ import annotations

from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Collection, Hashable, Iterable, Iterator, Mapping, MutableMapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import cache, cached_property, partial
from itertools import chain, count
from types import EllipsisType, MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol, cast, get_args
from weakref import WeakValueDictionary, finalize

from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError
from pydantic_core import to_json, to_jsonable_python

from feedbax._recent import Recent
from feedbax.application.stored_regions import StoredRegionRegistries
from feedbax.checkpoint_coordinates import MAX_CHECKPOINT_COORDINATE
from feedbax.planner.collection import collecting_for_compile
from feedbax.plugins.declarations import UnknownDeclaration, missing_declaration
from feedbax.contracts import request_identity
from feedbax.contracts._request_codec import same_typed_value
from feedbax.contracts.analysis_document import (
    element_path, OperationDataset,
    AnalysisInputs, AnalyzeDatasetInput, AnalyzeDefinitionInput, AnalyzeInput, AnalyzeModelInput, AnalyzeTaskInput,
)
from feedbax.contracts.base import diagnostic_detail, sha256_bytes, validation_failures
from feedbax.contracts.canonical_json import CanonicalJsonError, canonical_json_v2_bytes
from feedbax.contracts.dataset import FieldDescriptor, replica_coordinate
from feedbax.contracts.expression_values import (
    Level, NameValue, Problem, ProblemCode, ScopedValue, TextSpan, UnresolvedValue, ValueBase,
)
from feedbax.contracts.figure_document import PLOTLY_FIGURE_ROLE, FigureDocument, PlotlyFigurePort
from feedbax.contracts.intent_diff import first_request_change
from feedbax.contracts.graph import GraphSpec
from feedbax.contracts.identity import content_digest, content_key, freeze_json, optional_digest, read_payload
from feedbax.contracts.loaded_model import IMPORTED_MODEL_MEDIA_TYPE, LOADED_MODEL_SCHEMA_ID, ImportedModelSource
from feedbax.contracts.model_address import AttachmentElement, ComponentElement, FieldElement, ModelAddress, WireElement
from feedbax.contracts.model_attachment import MODEL_ATTACHMENTS, MODEL_DIFFERENCE_BATCHES, SetField
from feedbax.contracts.matrix_core import apply_stored_patch_in_place, apply_value_patch_in_place
from feedbax.contracts.manifest import OverridePatch
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID, StoredModelDocument
from feedbax.contracts.stored_regions import step_inline_model
from feedbax.contracts.model_input import (
    DocumentInput, InitialModelSource, authored_document_input, decode_document_input, encode_document_input,
    model_port_reference,
)
from feedbax.contracts.member_family import (
    FamilyProblem, StoredFamilyMember, family_coordinate_names, family_reason, member_selections,
)
from feedbax.contracts.objective_document import (
    STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID, ObjectiveDocument, StoredObjectiveDocument, objective_weight_title,
)
from feedbax.contracts.model_values import model_owner_problem
from feedbax.contracts.operation import DatasetPort, ModelSelector
from feedbax.contracts.step_kinds import DEFINITION, STEP_KINDS, InputRole, Role
from feedbax.contracts.studio_place import StudioTaskStart, authored_task_link_path, path_parts, task_start, variation_targets
from feedbax.contracts.project import (
    Differences, Document, DocumentReference, InlineBase, LoadedModelDocument, Payload, Project, RootDocument, Step,
    StepBase, StepKind,
    apply_differences, base_chain, diff, json_pointer_parts, member_name, step_keep,
    step_kept_outputs, step_lineage_reads, step_set_fields,
    step_text, value_at,
)
from feedbax.contracts.run_rule import RuleRefusal, bind_metric_conditions, not_swept, swept_values
from feedbax.contracts.project_storage import (
    declared_basis, difference_parent_paths, document_difference_basis, stored_expression_site, stored_keyed_collection,
    stored_project_expression_site, stored_project_keyed_collection, stored_project_value,
)
from feedbax.contracts.expression_text import RuleBest
from feedbax.contracts.project_inputs import (
    BarrierCheckpoint,
    BatchCheckpoint,
    BestCheckpoint,
    CheckpointRule,
    CheckpointBatches,
    CheckpointCadence,
    DocumentInputReference,
    FollowedReference,
    FollowedValue,
    InitialModelReference,
    InputBinding,
    LoadedModelReference,
    NamedSubset,
    OmittedReference,
    ObjectiveDocumentReference,
    Reference,
    RunReference,
    BoundRank,
    SelectedAxisValueRefusal,
    StepReference,
    SubsetTerms,
    TaskDocumentReference,
    document_member_keys,
    document_subject,
    producer_member_key,
    select_step_rows,
)
from feedbax.contracts import refusal as refusal_codes
from feedbax.contracts.outputs import Produces, store_only_readers
from feedbax.contracts.refusal import PlanHasNoStep, Place, Refusal, Refused, declared_refusals
from feedbax.contracts.project_resolution import (
    FILE_READERS,
    PINNED_READERS,
    BaseReaders,
    FileFailure,
    FileObservation,
    FileRead,
    missing_document_detail,
    missing_slot_detail,
    LoadedModelRead,
    ProjectDiagnostic,
    ResolutionCode,
    ResolvedStep,
    RunKey,
    StepComposition,
    StepTemplate,
    ResolvedImportedModel, TerminalTrainSource,
    _TrialResolution,
    compose_document,
    composed_document_sources,
    compose_reads,
    compose_step,
    reference_write_target,
)
from feedbax.contracts.result_address import (
    ANALYSIS_SCHEMA, AddressProblem, ElementHolders, analyze_cards, payload_elements, shared_element_keys,
)
from feedbax.contracts.rollout import (
    ROLLOUT_TYPE, STATES_SCHEMA, CannotRun, RolloutParameters, RolloutSettings, VariationEdits,
    authored_rollout_settings, authored_variation, resolve_trial_ids,
)
from feedbax.contracts.member_stack import shared_dataset_port
from feedbax.contracts.rollout_dataset import UpdateAxis, rollout_update_axis
from feedbax.contracts.step_numbers import (
    STEP_LABELS, StepIdentity, StepLabel, StepNames, StepNumbers, member_numbers, request_numbers,
)
from feedbax.contracts.project_sweep import (
    SUBJECT_CHECKPOINT,
    CheckpointRuleAxis,
    DEFAULT_SWEEP_ROW,
    ExpandedRow,
    GeneratedAxis,
    InputAxis,
    NamedAxis,
    SetAxis,
    SetValue,
    Sweep,
    SweepCoordinate,
    SweepInputCoordinate,
    SweepExpansionCode,
    SweepExpansionError,
    SweepInputMember,
    TrialSetField,
    axis_coordinates,
    checkpoint_sweep_refusal,
    names_kept_run, numbered_run_name, sweep_row_name,
    sweep_value_name,
    expand_sweep,
    input_binding_write,
    input_member_write,
    input_target,
    model_field_target,
    sweep_patch,
    set_field_target,
)
from feedbax.contracts.project_sources import (
    ExpressionSources, ValueSource, changed_sources, patch_source, place_source, pointer, source_at, source_shape,
)
from feedbax.contracts.report_document import ReportDocument, ReportFigure, ReportTable
from feedbax.contracts.table_document import TABLE_ROLE, TableDocument, TablePort
from feedbax.contracts.set_document import (
    MODELS_DIFFER, ModelsDiffer, SetProblem, document_subject_model, model_slot, reference_model, resolve_set_axes,
    step_model, trial_model_path,
)
from feedbax.contracts.request_identity import EncodedRequest, RequestDocumentMemo
from feedbax.contracts.request_refs import (
    BarrierMember,
    BatchMember,
    BatchSetMember,
    BestMember,
    BestRank,
    ConditionalProduct,
    ContentRef,
    InputMember,
    RequestInputs,
    given,
    reads_alone,
    ALONE_KEY,
    LastMember,
    MemberLabel,
    ProductRef,
    ProductSelector,
    ReferenceValue,
    RequestId,
    RequestKind,
    UpdateCheckpoint,
    UpdateSeriesMember,
    axis_values_id,
    is_synthesized_model_product,
    first_update,
    series_updates,
)
from feedbax.contracts.request_specs import (
    DocumentTrainingConfig,
    DocumentTrainingRequestSpec,
    EvaluationRequestSpec,
    RenderRequestSpec,
    SynthesisRequestSpec,
    TrainContinuation,
    ReportPrintedNames,
    ReportRequestSpec,
    RequestSpec,
    TrialDocuments,
    saved_updates,
)
from feedbax.contracts.synthesis import SynthesisStepPayload
from feedbax.contracts.task_document import (TaskSource, 
    ValidationTrialProblem,
    PYTHON_TASK_SCHEMA_ID, STORED_TASK_DOCUMENT_SCHEMA_ID, PythonTaskSelection, StoredTaskDocument, StoredTaskDraftError,
    TaskAdditions, TaskDocument, Variable, add_to_task,
)
from feedbax.contracts.training import TrialSlotsInvalid, UnplacedTrialDocuments, lower_stored_trial_documents
from feedbax.contracts.train_guard import Guard
from feedbax.contracts.train_settings import (
    normalize_train_method, setting_field_title, settings_error_path, train_sweep_basis,
)
from feedbax.training.methods import metric_dataset_port
from feedbax.planner.trial_names import (
    TrialNameParts, TrialValueNames, listed_set_axis_labels, numbered_trial_parts, trial_coordinate_value_names,
    trial_name_parts, trial_value_names,
)

if TYPE_CHECKING:
    from feedbax.compiler.set_fields import TaskFieldLabels
    from feedbax.execution.evaluation_fields import EvaluationFields, FieldItems, KeptSize
    from feedbax.contracts.dataset_readers import DatasetInputNames
    from feedbax.execution.trial_resolution import TrialPair, TrialPairs
    from feedbax.objectives.document import ObjectiveExecutor
    from feedbax.planner.project_analyze import DatasetStepSource
    from feedbax.compiler.model_attachment import LoweredEvaluateAttachments
    from feedbax.compiler.set_fields import SetFieldProblem, SetOrigins
    from feedbax.tasks.document import TrialSource
    from feedbax.execution.trial_resolution import ResolvedTrialExecution
    from feedbax.analysis.operations import RegisteredOperation
    from feedbax.contracts.effective_success import TerminalTrainSubject
    from feedbax.contracts.request_specs import RequestSpec, TrialDocuments
    from feedbax.contracts.trial_bindings import InputDriver
    from feedbax.tasks.registry import PythonTaskRegistry
    from feedbax.training.evaluation_variant import EvaluationVariant
    from feedbax.training.methods import RegisteredTrainingMethod, TrainingMethodRegistry
    from feedbax.component_registry import ComponentRegistry
    from feedbax.compiler.model_document import LoweredModelDocument
    from feedbax.synthesis.methods import SynthesisMethodRegistry
    from feedbax.application.bundle import ApplicationRegistryBundle


@dataclass(frozen=True)
class ElementKey:
    """One request of an Analyze element: the element itself, or one combination of the labels it maps over."""

    run: RunKey
    name: str
    member: str | None = None

    def payload_path(self, kind: RequestKind) -> str:
        return element_path("operations" if kind == "analyze" else "views", self.name)


@dataclass(frozen=True)
class PlannedRankGroup:
    coordinates: Mapping[str, str]
    ranks: tuple[str, ...]


def best_rank_key(rank: int, group: Mapping[str, str]) -> str:
    """A ranked member's key: ``rank-k``, under its group's axis values when grouped (``seed=one/rank-1``)."""
    name = f"rank-{rank}"
    return f"{axis_values_id(group)}/{name}" if group else name


@dataclass(frozen=True)
class SubsetSource:
    """The authored selector and producer step shared by a step input's runs."""

    origin: ValueSource
    producer_step: str
    rows: tuple[BoundRank, ...] = ()


@dataclass(frozen=True)
class PlannedSubset:
    terms: SubsetTerms
    candidates: int
    members: tuple[RunKey, ...]
    document: str | None
    rank_groups: tuple[PlannedRankGroup, ...] = ()
    source: SubsetSource | None = None
    metric_conditions: Mapping[RunKey, ConditionalProduct] | None = None
    best: RuleBest | None = None
    """The rule's lowest or highest term, which ranks the members once they have run."""

    @property
    def conditional(self) -> bool:
        return self.metric_conditions is not None

    @property
    def ranks(self) -> tuple[str, ...]:
        return tuple(rank for group in self.rank_groups for rank in group.ranks)


RESERVED_LABELS = frozenset({*STEP_LABELS, "variant", "member"})


@dataclass(frozen=True)
class LabelName:
    """What a coordinate value names in the project."""

    key: str
    label: str | None = None
    kind: Literal["step", "row", "run", "document", "element"] = "step"
    card: str | None = None
    """The Analyze card holding an element, which tells apart elements of one key in two cards."""
    group: tuple[str, ...] = ()
    """A step's group path, outermost first, which a figure prints only to tell apart two steps of one label."""

    @property
    def printed(self) -> str:
        """The name alone, as a figure prints it when no other value of its label has the same name."""
        return self.label or {
            "step": "Step", "row": "Run", "run": "Recorded run", "document": "Document", "element": "Element",
        }[self.kind]

    @property
    def outside(self) -> str:
        """The name as text outside a figure prints it: a step with its group path."""
        return step_text(self.group, self.printed)


def step_label_name(step: Step, key: str) -> LabelName:
    """What a step-valued label names: the step ``key``, by its label and group path."""
    return LabelName(key, step.label, group=tuple(step.group))


def printed_names[K](names: Mapping[K, LabelName]) -> dict[K, str]:
    """What a figure, table or Report view prints for each value of one label: its name, and for values that share a
    name but not a group path, the part of each path after the prefix they share, then the name.

    A group's name is printed, and so enters a render's request, only where it tells two of the render's own values
    apart.
    """
    alike: dict[str, list[K]] = {}
    for key, name in names.items():
        alike.setdefault(name.printed, []).append(key)
    printed: dict[K, str] = {}
    for text, keys in alike.items():
        paths = {names[key].group for key in keys}
        shared = 0
        if len(paths) > 1:
            while all(len(path) > shared for path in paths) and len({path[shared] for path in paths}) == 1:
                shared += 1
        for key in keys:
            printed[key] = step_text(names[key].group[shared:], text) if len(paths) > 1 else text
    return printed


type LabelNames = Mapping[str, Mapping[str, LabelName]]
"""Each named coordinate's value IDs in one request, and what each names."""


type PlannedLabel = MemberLabel | StepIdentity
"""A member's label as Plan compares it: a value ID and its value, or the identity of a step label's value."""


def label_id(label: PlannedLabel) -> str:
    """What two values of one label are compared by."""
    if isinstance(label, MemberLabel):
        assert isinstance(label.value_id, str)
        return label.value_id
    return label


def label_value_names(labels: Mapping[str, PlannedLabel], names: LabelNames) -> dict[str, str]:
    """Each label's value by name: the key of the step or element a step-valued value names, else its value id."""
    return {
        label: named.key if (named := names.get(label, {}).get(label_id(value))) is not None else label_id(value)
        for label, value in labels.items()
    }


class ProducerRow(ReferenceValue):
    """A producer row by its variant, step and row: one that has no request yet, or one read only for its
    definition."""

    variant: str
    step: str
    row: str

    @property
    def run(self) -> RunKey:
        return RunKey(self.variant, self.step, self.row)


class PendingMember(ReferenceValue):
    """A member whose producer has no request: it keeps its key, and no request reads it."""

    key: str
    reference: ProducerRow


class DefinitionMember(ReferenceValue):
    """A producer row read only for its definition: a role fans out over it and follows it, and no request reads it,
    so a reader neither covers nor waits on its request."""

    key: str
    reference: ProducerRow


@dataclass(frozen=True)
class PlannedInput:
    producer: RunKey | None
    member: InputMember | PendingMember | DefinitionMember
    """The member without its labels, which a request states in its own numbers (`stated_inputs`)."""
    labels: Mapping[str, PlannedLabel] = field(default_factory=dict, kw_only=True)
    """The labels a stacked dataset holds the member under, when the role's members carry them."""
    held: StepNumbers = field(default_factory=dict, kw_only=True)
    """The numbers of the request that made the member's dataset, whose step labels hold them."""
    producer_element: str | None = None
    producer_member: str | None = None
    """The mapped request of ``producer_element`` this member reads, when the element maps over labels."""
    candidates: tuple[RunKey, ...] = ()
    terminal: TerminalTrainSubject | None = None
    coordinates: Mapping[str, SweepCoordinate] = field(default_factory=dict)
    """What the producer row is about, carried by an input axis and paired by a zip."""
    selection: StepReference | None = field(default=None, compare=False)
    """The authored selection that chose this member."""
    followed: FollowedReference | None = field(default=None, compare=False)
    """The authored follow that bound this member: its producer's binding, read through another role's member."""
    named: Mapping[StepLabel, LabelName] = field(default_factory=dict)
    """What the member's step labels name. The request identifies each by content (`_identified`)."""
    model_replicas: tuple[str, ...] | None = None
    """Replica IDs of a document-bound Model available before executing the operation."""
    model_document: ModelDocument | None = field(default=None, repr=False, compare=False)
    best_path: str = field(default="inputs.subject.where.rule", compare=False)
    """Where a ranked member's Best is authored: its role's, or its list item's."""
    ranked_per: tuple[str, ...] = ()
    """The axes a ranked member's Best groups its candidates by, whose values its producer rows share."""
    items: tuple[str, ...] = ()
    """The items the member reads of an Evaluate's ``states``: ``summary``, then each output that holds a field its
    reader names, in the receipt's order. Empty for a member of any other output."""

    @property
    def sources(self) -> tuple[RunKey, ...]:
        """The producer rows whose products a reader reads: none for a member read only for its definition."""
        if isinstance(self.member, DefinitionMember):
            return ()
        return (self.producer,) if self.producer is not None else self.candidates

    @property
    def request_member(self) -> InputMember:
        """The member the row reads. A row that reads a pending member is blocked and never lowered."""
        assert isinstance(self.member, InputMember), f"lowered a member waiting on {self.waits_on}"
        return self.member

    @property
    def steps(self) -> dict[str, StepIdentity]:
        """The member's step labels."""
        return {name: label for name, label in self.labels.items() if not isinstance(label, MemberLabel)}

    @property
    def waits_on(self) -> RunKey | None:
        """The producer row that has no request, when this member's product waits on one."""
        return self.member.reference.run if isinstance(self.member, PendingMember) else None

    @property
    def element(self) -> ElementKey | None:
        return (
            ElementKey(self.producer, self.producer_element, self.producer_member)
            if self.producer and self.producer_element else None
        )

    def reads(self, key: RunKey | ElementKey) -> bool:
        """Whether the member reads the outputs of row or element ``key``."""
        if isinstance(key, ElementKey):
            return self.element == key
        return self.element is None and key in self.sources


def stated_inputs(
    kind: StepKind | Literal["render"], inputs: Mapping[str, Sequence[PlannedInput]],
) -> tuple[RequestInputs, StepNumbers]:
    """What a request states of the members of each role, and its step numbers: what the role's reader is given
    (`given`), with each step label as its number and the request's number for each number the member's dataset holds."""
    numbers = request_numbers(
        ({} if reads_alone(kind, bindings) else binding.steps, binding.held)
        for _, bindings in sorted(inputs.items()) for binding in bindings
    )

    def member(binding: PlannedInput, alone: bool) -> InputMember:
        stated = binding.request_member
        if not alone and binding.labels:
            stated = stated.model_copy(update={"labels": {
                name: label if isinstance(label, MemberLabel) else MemberLabel(value_id=numbers[label])
                for name, label in binding.labels.items()
            }})
        if map := member_numbers(binding.held, numbers):
            stated = stated.model_copy(update={"numbers": map})
        return stated

    return {
        role: given(kind, tuple(member(binding, reads_alone(kind, bindings)) for binding in bindings))
        for role, bindings in inputs.items()
    }, numbers


def plan_document_input(
    reference: DocumentInputReference, document: RootDocument, objects: MutableMapping[str, bytes],
    *, python_tasks: PythonTaskRegistry, components: ComponentRegistry,
) -> PlannedInput:
    source = authored_document_input(reference, document, python_tasks=python_tasks, components=components)
    return _plan_document_content(source, objects, components=components)


def _plan_document_content(
    value: DocumentInput, objects: MutableMapping[str, bytes], *, components: ComponentRegistry,
) -> PlannedInput:
    if isinstance(value, InitialModelSource):
        from feedbax.compiler.model_document import complete_model_fields

        model = complete_model_fields(value.document, components)
        value = value.model_copy(update={"document": model})
    content, raw = encode_document_input(value)
    objects[content.sha256] = raw
    return PlannedInput(None, InputMember(key=DEFAULT_SWEEP_ROW, reference=content))


def _upstream_source(binding: PlannedInput) -> ValueSource | None:
    producer = binding.producer
    if producer is None:
        return None
    path = ""
    if binding.producer_element is not None and isinstance(binding.member.reference, ProductRef):
        path = pointer(("elements", binding.producer_element, "products", binding.member.reference.role))
    return ValueSource(
        "upstream", producer.step, path, step=producer.step, variant=producer.variant, row=producer.row,
    )


@dataclass(frozen=True)
class TrainFacts:
    """What a Train row's Task and run controls say, whether or not its request lowers."""

    task: TaskSource | None
    """None when the Task does not resolve."""
    origin: int | None
    """The completed-update count the run starts from: 0 when fresh; None when the run controls do not resolve."""
    target_total: int | None
    """The completed-update count at the run's end; None when the run controls do not resolve."""
    saved_updates: tuple[int, ...] | None = None
    """The updates the run's checkpoint rule states and its last, in order; a reader's single-update demand adds
    its update. None when the run controls do not resolve."""
    input_bindings: dict[str, str | None] = field(default_factory=dict)
    """Authored choices before implicit matches are bound in the Train request."""
    trial_names: TrialNameParts | None = None


_CHECKPOINT_INITIALIZATION: TypeAdapter[Literal["initialize_from"] | TrainContinuation | None] = TypeAdapter(
    Literal["initialize_from"] | TrainContinuation | None,
)


def _train_facts(payload: Payload, python_tasks: PythonTaskRegistry) -> TrainFacts:
    """Read the authored Task and run controls, resolving Python task selections."""
    from feedbax.tasks.registry import resolve_python_task_instance

    trial = payload.get("trial_documents")
    task: TaskSource | None = None
    bindings = {}
    names = None
    if isinstance(trial, dict):
        raw_bindings = trial.get("input_bindings", {})
        if isinstance(raw_bindings, dict):
            bindings = {
                port: signal for port, signal in raw_bindings.items()
                if isinstance(port, str) and (signal is None or isinstance(signal, str))
            }
        try:
            if trial.get("task") is not None:
                stored = read_payload(StoredTaskDocument, trial["task"])
                task = stored.lower()
                names = {id: (label,) for id, label in stored.validation_trial_labels().items()}
            elif trial.get("python_task") is not None:
                selection = PythonTaskSelection.model_validate(trial["python_task"])
                resolved = resolve_python_task_instance(selection, python_tasks)
                task = None if isinstance(resolved, tuple) else request_identity.canonical_python_task_selection(
                    resolved.selection(),
                )
        except (ValidationError, StoredTaskDraftError):
            task = None
    try:
        config = DocumentTrainingConfig.model_validate(payload.get("training_config"))
        start = _CHECKPOINT_INITIALIZATION.validate_python(payload.get("checkpoint_initialization"))
    except ValidationError:
        return TrainFacts(task, None, None, None, bindings, names)
    origin = start.source_completed_updates if isinstance(start, TrainContinuation) else 0
    total = origin + config.n_batches
    saved = saved_updates(config.checkpoints, origin=origin, target=total)
    return TrainFacts(task, origin, total, saved, bindings, names)


@dataclass(frozen=True)
class PlannedRow:
    """An expanded row, including a row whose request validation fails."""

    key: RunKey
    kind: StepKind
    label: str | None
    coordinates: Mapping[str, SweepCoordinate]
    axis_keys: Mapping[str, str] = field(default_factory=dict, kw_only=True)
    """Each axis of the row's sweep and its value id there, or for an input axis the member key, which an address's
    selector matches."""
    input_axes: Mapping[str, SweepInputCoordinate] = field(default_factory=dict, kw_only=True)
    """Each input axis's member on this row; ``axes`` terms select it by its key."""
    kept_axes: tuple[str, ...] = field(default=(), kw_only=True)
    """Optional axes for which this row is the unvalued member."""
    own_values: Mapping[str, SweepCoordinate] = field(default_factory=dict, kw_only=True)
    """The row's own value of each update axis's field that gives it no value, which a rule reads."""
    set_entries: Mapping[str, str] = field(default_factory=dict, kw_only=True)
    """The authored Set entry that owns this row's selected value on each axis."""

    step_name: str | None = field(default=None, kw_only=True)
    number: int = field(default=1, kw_only=True)
    """The display name of the step when this is its only row."""

    @property
    def name(self) -> str:
        return self.step_name or self.label or numbered_run_name(self.number)

    @property
    def selection_coordinates(self) -> dict[str, SweepCoordinate]:
        return axis_coordinates(self.coordinates, self.input_axes, self.kept_axes, self.own_values)

    document_ids: Mapping[str, str] = field(default_factory=dict, kw_only=True)
    document_uses: frozenset[str] = field(default=frozenset(), kw_only=True)
    # Documents an Evaluate row reads through its subject run rather than naming them.
    followed_documents: frozenset[str] = field(default=frozenset(), kw_only=True)
    train: TrainFacts | None = field(default=None, kw_only=True)
    resolved: bool = field(default=True, kw_only=True)
    """Whether the row's definition resolves; one whose own patches or documents are refused has none."""
    problems: tuple[RunProblem, ...] = field(default=(), kw_only=True)
    """Why the row cannot run, each at its own path: Problems in its documents, and its admission problems."""
    trial_names: TrialNameParts | None = field(default=None, kw_only=True)
    """Presentation data from the current trial rules, kept outside request identity."""
    followed_values: Mapping[str, JsonValue] = field(default_factory=dict, kw_only=True)
    """Each value this row follows from a producer row, by where it is authored: a sweep patch's target, or
    ``operations.<element>.params.<parameter>``."""
    set_fields: Mapping[str, TrialSetField] | None = field(default=None, kw_only=True)
    """The Sets the run uses in trials: its step's, with its sweep patches at ``set_fields.…`` applied; None until
    its row resolves."""


@dataclass(frozen=True)
class BlockedRow(PlannedRow):
    """A row an input of which waits on a producer row that has no request; it is never lowered."""

    inputs: Mapping[str, tuple[PlannedInput, ...]]
    blocked_by: RunKey


@dataclass(frozen=True)
class RunProblem:
    """A refusal that keeps a row from running, and what placing it needs that its site knows and the row does not."""

    refusal: Refusal
    """Its ``at.path`` is a path in the row's request, or in its definition's ``inputs``, as a JSON pointer or a
    dotted path."""
    model_address: ModelAddress | None = None
    variable: str | None = None
    """The Task variable a link at ``path`` belongs to."""
    start: StudioTaskStart | None = None
    """The Model value a link at ``path`` is missing for."""
    variation_target: str | None = None
    """The dotted path the variation entry at ``path`` patches, which places the problem."""
    sweep_source: ValueSource | None = None
    """The authored sweep member that supplied the Model field at this Problem."""

    @property
    def path(self) -> str:
        return self.refusal.at.path or ""

    @property
    def detail(self) -> str:
        """The refusal's text, as ``feedbax`` prints it."""
        return self.refusal.text()

    def moved(self, path: str) -> RunProblem:
        """This Problem at ``path``."""
        return replace(self, refusal=self.refusal.model_copy(update={"at": self.refusal.at.model_copy(update={"path": path})}))


def _at(path: str) -> Place:
    return Place(path=path)


def _expression_refusal(problem: Problem, path: str) -> Refusal:
    """An expression Problem's refusal at ``path``, under its own code."""
    return declared_refusals()[f"expression_{problem.code}"](detail=problem.reason, at=_at(path))


def _diagnostic_refusal(problem: ProjectDiagnostic) -> Refusal:
    """A diagnostic's refusal at its path: the one it states, else one under its own code."""
    if problem.stated is not None:
        return problem.stated.model_copy(update={"at": _at(problem.path)})
    return declared_refusals()[problem.code](detail=problem.detail, at=_at(problem.path))


@dataclass(frozen=True)
class PlannedRun(PlannedRow):
    request_id: RequestId
    inputs: Mapping[str, PlannedInput]
    omissions: Mapping[str, str]
    dataset_port: DatasetPort | None = None
    field_items: FieldItems | None = None
    """Which of an Evaluate's outputs hold each field of ``dataset_port``."""
    produces: Produces = field(default_factory=dict)
    """The outputs an Evaluate run makes: those its step marks kept (``EvaluationFields.produces``)."""
    kept_size: KeptSize | None = None
    """The bytes an Evaluate run stores of each output it can record, were it kept."""
    numbers: StepNumbers = field(default_factory=dict)
    """The request's step numbers, which a Synthesize's datasets can hold."""
    names: LabelNames = field(default_factory=dict)
    """What the step labels a Synthesize's datasets can hold name."""
    output_labels: Mapping[str, str] = field(default_factory=dict)
    """An Evaluate run's outputs' labels, ``summary`` excepted."""
    viewed: frozenset[str] = frozenset()
    """The outputs of an Evaluate run that Scene and trial replay cannot draw without (`EvaluationFields.viewed`)."""
    metric_names: frozenset[str] = frozenset()
    task_variable_labels: Mapping[str, str] = field(default_factory=dict)
    evaluation_trials: tuple[str, ...] = ()
    repeated: Mapping[str, tuple[PlannedInput, ...]] = field(default_factory=dict)
    """A Report's repeated roles, each with its members in run order; ``inputs`` holds the roles of one member."""

    @property
    def step_names(self) -> StepNames[LabelName]:
        """What the step labels in the outputs of ``request_id`` name."""
        return StepNames.planned(self.names, self.numbers)

    @property
    def input_groups(self) -> Mapping[str, tuple[PlannedInput, ...]]:
        """Every role's members."""
        return {**{role: (binding,) for role, binding in self.inputs.items()}, **self.repeated}

    @cached_property
    def kept_bytes(self) -> int | None:
        """The bytes an Evaluate run stores of the outputs its step marks kept."""
        return self.kept_size.kept(self.produces) if self.kept_size is not None else None

    @property
    def admission_problem(self) -> RunProblem | None:
        """The reason the run cannot be admitted: the first of its problems."""
        return self.problems[0] if self.problems else None


HEAVY_READERS = store_only_readers()
"""The row kinds whose workers read their inputs from the Store only, so not from an output the Store does not keep."""


def heavy_readers(rows: Iterable[PlannedRow]) -> dict[tuple[RunKey, str], frozenset[str]]:
    """The steps of the Train and Evaluate ``rows`` that read each Analyze element, by the element's run and name.
    Such an element's output must be kept, since their workers read only from the Store."""
    readers: dict[tuple[RunKey, str], set[str]] = {}
    for row in rows:
        if not isinstance(row, PlannedRun) or row.kind not in HEAVY_READERS:
            continue
        for bindings in row.input_groups.values():
            for binding in bindings:
                if (element := binding.element) is not None:
                    readers.setdefault((element.run, element.name), set()).add(row.key.step)
    return {key: frozenset(steps) for key, steps in readers.items()}


def common_train_metrics(rows: Iterable[PlannedRow]) -> frozenset[str]:
    names = [row.metric_names for row in rows if isinstance(row, PlannedRun) and row.kind == "train"]
    return frozenset.intersection(*names) if names else frozenset()


@dataclass(frozen=True)
class PlannedElement:
    key: ElementKey
    kind: Literal["analyze", "render"]
    request_id: RequestId
    inputs: Mapping[str, tuple[PlannedInput, ...]]
    outputs: Mapping[str, DatasetPort | PlotlyFigurePort | TablePort]
    names: LabelNames = field(default_factory=dict)
    """What the step-valued label values of this request and of the operations it reads name."""
    mapped: Mapping[str, PlannedLabel] = field(default_factory=dict)
    """The labels this request is one combination of, when its element maps over them; a reader's member carries
    them."""
    stack_key: str = field(default=ALONE_KEY, kw_only=True)
    """The key of a reader's member that reads this request: its mapped labels, each step label by its number among
    the members the element maps over. It is a name: nothing reads a number from it."""
    entries: tuple[SweepInputMember, ...] = ()
    """The labelled entries its dataset outputs carry from the stacked inputs it takes whole."""
    label: str | None = None
    """The operation's or figure's display label, which ``element`` prints for an output another card lists."""
    input_names: Mapping[str, DatasetInputNames] = field(default_factory=dict, kw_only=True)
    """Current labels by role, available to the worker outside the request's identity."""
    view_document: FigureDocument | TableDocument | None = None
    table_dataset: DatasetPort | None = None
    keep: bool = field(default=True, compare=False, kw_only=True)
    """Whether the Store keeps an operation's output: the operation's own setting, else its step's. A figure or table
    is always kept. It is no part of what the element computes or reads, so it does not take part in equality."""
    unopened: Mapping[str, Mapping[str, str]] = field(default_factory=dict, kw_only=True)
    """For each output that restricts an input, each field upstream of that input, with its label, that its job does
    not open: the output does not hold it, and a reader that names it is refused."""
    numbers: StepNumbers = field(default_factory=dict, kw_only=True)
    """The request's number for each step label's identity in ``names``, ``mapped``, ``entries`` and ``inputs``; its
    stored outputs hold the numbers."""

    @property
    def step_names(self) -> StepNames[LabelName]:
        """What the step labels in the outputs of ``request_id`` name."""
        return StepNames.planned(self.names, self.numbers)

    @property
    def member_labels(self) -> dict[str, str]:
        """Each label this request is one combination of, and the name of its value: a step or element key, or a
        sweep value id."""
        return label_value_names(self.mapped, self.names)

    @property
    def datasets(self) -> Mapping[str, DatasetPort]:
        return MappingProxyType({
            role: port for role, port in self.outputs.items() if isinstance(port, DatasetPort)
        })

    @property
    def path(self) -> str:
        return self.key.payload_path(self.kind)


def planned_input_groups(
    node: PlannedRun | PlannedElement,
) -> Mapping[str, tuple[PlannedInput, ...]]:
    if isinstance(node, PlannedElement):
        return node.inputs
    return node.input_groups


def request_keys(node: PlannedRun | PlannedElement) -> Mapping[str, tuple[str, ...]]:
    """Each role's member keys as ``node``'s request states them, in member order: a member read alone has the key
    that names no producer row (`given`)."""
    return {
        role: (ALONE_KEY,) if reads_alone(node.kind, bindings) else tuple(binding.member.key for binding in bindings)
        for role, bindings in planned_input_groups(node).items()
    }


def row_inputs(row: PlannedRow) -> Iterable[PlannedInput]:
    """What a row reads; nothing for a row that reads nothing."""
    if isinstance(row, PlannedRun):
        return chain.from_iterable(row.input_groups.values())
    if isinstance(row, (PlannedAnalyzeRun, BlockedRow)):
        return chain.from_iterable(row.inputs.values())
    return ()


@dataclass(frozen=True)
class PlannedAnalyzeRun(PlannedRow):
    elements: Mapping[ElementKey, PlannedElement]
    """Each request of each element, one per element unless the element maps over labels."""
    inputs: Mapping[str, tuple[PlannedInput, ...]]
    figures: Mapping[str, FigureDocument]
    dataset_inputs: Mapping[str, DatasetPort]
    """The resolved ports of this row's dataset inputs, including stack coordinates."""
    dataset_outputs: Mapping[str, Mapping[str, DatasetPort]]
    """Each operation's readable dataset products, with the labels of their stacked members."""
    objective_required: bool = False
    model_selector_choices: Mapping[str, Mapping[str, tuple[tuple[JsonValue, str], ...]]] = field(default_factory=dict)
    composites: Mapping[str, Mapping[str, OperationDataset]] = field(default_factory=dict)
    """Each top-level composite's outputs, as the flat operation and product that give each."""

    def requests(self, name: str) -> tuple[PlannedElement, ...]:
        """The requests of the element ``name``, in plan order."""
        return tuple(element for key, element in self.elements.items() if key.name == name)


@dataclass(frozen=True)
class ElementChange:
    """An authored change to a singleton run or element request."""

    state: Literal["unchanged", "changed", "added", "removed"]
    path: str | None = None
    upstream: ElementKey | None = None
    before_source: ValueSource | None = None
    after_source: ValueSource | None = None


@dataclass(frozen=True)
class PlannedStep:
    """Local inputs, resolved bindings, and the sweep projected for authoring."""

    kind: StepKind
    group: tuple[str, ...]
    """The path of the group the step is shown in, outermost first; empty for none."""
    authored_inputs: Mapping[str, InputBinding | None]
    inputs: Mapping[str, InputBinding] | None = None
    sweep: Sweep | None = field(default=None, compare=False)
    label: str = field(kw_only=True)
    can_sweep_checkpoint: bool = False
    unexpanded_axis_titles: Mapping[str, str] = field(default_factory=dict)
    exception_field_labels: Mapping[str, str] = field(default_factory=dict)
    base_runs: tuple[tuple[str, Mapping[str, SweepCoordinate]], ...] | None = None
    """When the step has a base rule, the runs it has without that rule, by row id, with the values a rule reads."""
    definition_roles: frozenset[str] = frozenset()
    """The roles its Analysis document declares read only for their definitions."""
    guards: tuple[Guard, ...] = ()
    """A Train's guards, which apply to every run of the step."""
    keep: bool = True
    """An Analyze step's effective setting for the operations that do not set whether their output is kept: its own,
    else its base chain's."""

    @property
    def name(self) -> str:
        """The step named outside its group's frame and outside a figure: its group's path and its label."""
        return step_text(self.group, self.label)


@dataclass(frozen=True)
class SelectedRunDefinition:
    payload: Payload
    sources: Mapping[str, ValueSource]
    document_ids: Mapping[str, str]
    document_uses: frozenset[str]
    document_pointers: Mapping[str, str] = field(default_factory=dict)
    document_problems: tuple[ProjectDiagnostic, ...] = ()
    input_documents: Mapping[str, RootDocument] = field(default_factory=dict)
    pinned_model: ModelDocument | None = None
    task_additions: tuple[TaskAdditions, ...] = ()
    subject_model: ModelDocument | None = None
    """The upstream row's unplaced Model with authored labels, for projecting Evaluate."""
    subject_task: StoredTaskDocument | None = None
    """The upstream row's authored Task, before request encoding strips its display names."""


@dataclass(frozen=True)
class SourceSweep:
    inputs: dict[str, tuple[SweepInputMember, ...]] = field(default_factory=dict)
    integer_sites: dict[str, bool] = field(default_factory=dict)
    sets: dict[str, NamedAxis] = field(default_factory=dict)


@cache
def _json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """``model``'s JSON schema, made once: generating one copies the model's whole schema."""
    return model.model_json_schema()


@dataclass(frozen=True)
class SourceSnapshot:
    project: Project
    variant_sites: dict[str, bool]
    sweeps: dict[tuple[str, str], SourceSweep]
    registries: ApplicationRegistryBundle = field(repr=False, compare=False)


@dataclass(frozen=True)
class PlanSourceIndex:
    snapshot: SourceSnapshot
    producers: Mapping[RunKey | ElementKey, Mapping[str, ValueSource]] = field(default_factory=dict)
    externals: Mapping[str, bytes] = field(default_factory=dict)

    @cached_property
    def _resolver(self) -> _Compiler:
        readers = BaseReaders(external=self.externals.get, figure_external=self.externals.get)
        return _Compiler(self.snapshot.project, readers, (), self.snapshot.registries)

    def variant_project(self, variant: str) -> Project:
        """The saved authored project after applying the named variant."""
        compiler = self._resolver
        if variant not in compiler.variants:
            compiler.source_variants = frozenset({variant})
            compiler.expand_variants(self.snapshot.variant_sites)
        return compiler.variants.inputs[variant].project

    def variant_label(self, variant: str) -> str:
        self.variant_project(variant)
        compiler = self._resolver
        return _variant_label(compiler.variant_rows[variant], compiler.variant_order.index(variant) + 1)

    @cached_property
    def _templates(self) -> Callable[[str, str], tuple[StepTemplate, dict[str, ExpandedRow]]]:
        @cache
        def template(variant: str, step: str):
            compiler = self._resolver
            project = self.variant_project(variant)
            template = compose_step(
                project, step, readers=compiler.readers, track_sources=True,
                variant_sources=compiler.variant_sources.get(variant), training_methods=compiler.registries.training_methods,
            )
            if isinstance(template, ProjectDiagnostic):
                raise ValueError(f"Cannot resolve saved source for {variant}/{step}: {template.detail}")
            sweep = self.snapshot.sweeps.get((variant, step), SourceSweep())
            rows = expand_sweep(
                template.sweep, inputs=sweep.inputs, integer_site=sweep.integer_sites.__getitem__,
                sets=sweep.sets,
            )
            return template, {row.id: row for row in rows}
        return template

    def source(self, key: RunKey | ElementKey, parts: tuple[str, ...]) -> ValueSource | None:
        if not parts:
            return None
        if parts[0] == "inputs":
            return self.producers.get(key, {}).get(parts[1]) if len(parts) == 2 else None
        run = key.run if isinstance(key, ElementKey) else key
        try:
            template, rows = self._templates(run.variant, run.step)
            row = rows[run.row]
            kind = self._resolver.variants[run.variant].steps[run.step].kind
            model = {"train": ("payload", "trial_documents", "model"), "synthesize": ("payload", "model")}.get(kind)
            if model is not None and parts[:len(model)] == model and template.has_model_differences(row):
                return self._model_field_source(template, run, row, parts)
            return template.source_leaf(row, parts[1:])
        except (KeyError, ValueError) as error:
            raise ValueError(f"Invalid saved source for {run.variant}/{run.step}/{run.row}: {diagnostic_detail(error)}") from error

    def expanded_step(self, variant: str, step: str) -> tuple[StepTemplate, Mapping[str, ExpandedRow]]:
        """The authored template and expanded rows used to resolve the step's sources."""
        return self._templates(variant, step)

    def _model_field_source(
        self, template: StepTemplate, run: RunKey, row: ExpandedRow, parts: tuple[str, ...],
    ) -> ValueSource | None:
        definition = self._resolver.project_definition(run, row, {}, composition=template.composition)
        if definition is None:
            raise ValueError("Cannot resolve the managed Model sources")
        payload, model = self._resolver.lower_producer_model(
            run, definition.payload, definition.document_ids, definition.document_pointers,
        )
        if isinstance(payload, ProjectDiagnostic):
            raise ValueError(payload.detail)
        if model is not None:
            definition = _producer_model_definition(definition, model, components=self._resolver.registries.components)
        return definition.sources.get(pointer(parts))


def own_task_variation(subject_task: TaskSource, task: Any, variation: Any) -> list[Any] | None:
    """The variation an Evaluate step that names its own Task, of content ``task``, runs: its authored ``variation``
    after a replacement of the subject's Task, or None when ``task`` is the subject's."""
    try:
        if type(subject_task).model_validate(task) == subject_task:
            return None
    except ValidationError:
        pass
    if isinstance(variation, dict):
        variation = [variation[name] for name in sorted(variation)]
    if not isinstance(variation, list):
        raise ValueError("Declare the variation as a list.")
    return [{"op": "replace", "path": "task", "value": task}, *variation]


_AUTHORED_EVALUATION_TASK = TypeAdapter(StoredTaskDocument | PythonTaskSelection)


def resolve_authored_evaluation_task(
    task: StoredTaskDocument | PythonTaskSelection, variation: VariationEdits,
) -> StoredTaskDocument | PythonTaskSelection:
    """Apply Evaluate Task edits in authored member order and address space."""
    for origin, edit in authored_variation(variation):
        root, _, relative = edit.path.partition(".")
        if root != "task":
            continue
        try:
            if not relative and edit.op == "replace":
                task = _AUTHORED_EVALUATION_TASK.validate_python(edit.value)
            elif relative and (isinstance(task, StoredTaskDocument) or relative.startswith("params.")):
                content = stored_project_value(task, keep_explicit=True)
                assert isinstance(content, dict)
                edited = {"task": content}
                stored = isinstance(task, StoredTaskDocument)
                apply_stored_patch_in_place(
                    edited, edit,
                    expression_site=_task_expression_site if stored else None,
                    keyed_collection=_task_keyed_collection if stored else None,
                )
                task = type(task).model_validate(edited["task"])
            else:
                raise ValueError("expected an addressed Task edit")
        except (ValueError, KeyError, OverflowError) as error:
            raise CannotRun(origin, diagnostic_detail(error)) from error
    return task


def _task_expression_site(path: tuple[str, ...]):
    return stored_expression_site(STORED_TASK_DOCUMENT_SCHEMA_ID, path[1:])


def _task_keyed_collection(path: tuple[str, ...]) -> bool:
    return bool(path) and stored_keyed_collection(STORED_TASK_DOCUMENT_SCHEMA_ID, path[1:])


class _TaskEdits(NamedTuple):
    """An Evaluate's variation with its Task edits made one replacement."""

    variation: JsonValue
    """None when the variation stands as authored."""
    origins: Mapping[tuple[str, ...], str]
    """The authored place of each Task edit, by the member it writes."""
    task: StoredTaskDocument | None
    """The Task as authored, with the edits applied."""

    def applied(self, params: dict) -> dict:
        return params if self.variation is None else params | {"variation": self.variation}


def _lower_evaluation_task_edits(
    authored_edits: VariationEdits, source: TaskSource,
    stored_source: StoredTaskDocument | None, *, step_seconds: float | UnresolvedValue,
    subject_step_seconds: float | UnresolvedValue,
    selected: StoredTaskDocument | PythonTaskSelection | None = None,
) -> _TaskEdits:
    """The Task of an Evaluate's variation as one replacement of ``source``, the Task its subject's request states.

    The request states ``source`` on the subject's clock; the replacement is laid out on the evaluated Model's."""
    edits = tuple(authored_variation(authored_edits))
    task_edits = tuple((origin, edit) for origin, edit in edits if edit.path.partition(".")[0] == "task")
    if not task_edits and selected is None and step_seconds == subject_step_seconds:
        return _TaskEdits(None, {}, stored_source)
    if selected is None and stored_source is None and isinstance(source, TaskDocument):
        for origin, edit in task_edits:
            if edit.path == "task" and edit.op == "replace":
                break
            if edit.path.startswith("task.validation_trials."):
                raise CannotRun(origin, "Name a Task document to edit its authored validation trial keys.")
    authored = selected or stored_source
    if authored is None:
        authored = StoredTaskDocument.from_lowered(source, validation_trials={}) if isinstance(source, TaskDocument) else source
    resolved = resolve_authored_evaluation_task(authored, authored_edits)
    lowered = resolved.lower().for_execution(step_seconds=step_seconds) if isinstance(resolved, StoredTaskDocument) else resolved
    base = source.for_execution(step_seconds=subject_step_seconds) if isinstance(source, TaskDocument) else source
    if (
        selected is None and isinstance(base, TaskDocument) and isinstance(lowered, TaskDocument)
        and isinstance(resolved, StoredTaskDocument) and isinstance(authored, StoredTaskDocument)
    ):
        if resolved.validation_trials == authored.validation_trials:
            lowered = lowered.model_copy(update={
                "validation_trials": base.validation_trials, "validation_set_axes": base.validation_set_axes,
            })
        else:
            from feedbax.compiler.set_fields import cross_set_validation_trials

            lowered = cross_set_validation_trials(lowered, base.validation_set_choices())
    origins = {}
    for origin, edit in task_edits:
        if edit.path == "task":
            origins.clear()
        origins[tuple(edit.path.split("."))] = origin
    graph_edits = [edit.encoded(stated=True) for _, edit in edits
                   if edit.path.partition(".")[0] != "task"]
    if lowered != base:
        graph_edits.insert(0, {"op": "replace", "path": "task", "value": lowered.encoded()})
    return _TaskEdits(
        freeze_json(graph_edits), origins, resolved if isinstance(resolved, StoredTaskDocument) else None,
    )


def _restore_evaluation_task_origins(
    variant: EvaluationVariant, origins: Mapping[tuple[str, ...], str],
) -> EvaluationVariant:
    graph_origins = {target: origin for target, origin in variant.edit_origins.items() if target[0] != "task"}
    return replace(variant, edit_origins=graph_origins | dict(origins))


def _step_references(project: Project, name: str) -> Iterator[StepReference]:
    """The step references step ``name`` reads, as its base chain composes them: none when the chain does not
    compose."""
    reads = compose_reads(project, name)
    if not isinstance(reads, ProjectDiagnostic):
        yield from reads.references()


def _referenced_steps(project: Project, name: str) -> Iterator[str]:
    """The steps the step reads, whether or not they exist."""
    for reference in _step_references(project, name):
        yield reference.step


def authored_sources(variants: Mapping[str, Project], variant: str, name: str) -> Iterator[tuple[str, str]]:
    """The steps the step reads, which compile before it even when it cannot read them: what is shown of its inputs
    reads their rows."""
    for reference in _step_references(variants[variant], name):
        scope = variants if reference.variants == "all" else reference.variants or (variant,)
        for source in scope:
            if (project := variants.get(source)) is not None and reference.step in project.steps:
                yield source, reference.step


type AuthoredKind = Literal["document", "step"]


@dataclass(frozen=True)
class PartReads:
    """What a step's compile read: each authored document and step, each file and each Store read, with what each
    gave."""

    authored: Mapping[tuple[AuthoredKind, str], str | None] = field(default_factory=lambda: MappingProxyType({}))
    """Each document and each step of its chain, of the step's variant, by kind and name, with its digest."""
    files: Mapping[FileRead, FileObservation] = field(default_factory=lambda: MappingProxyType({}))
    """Each file, with the digest of its content or why it could not be read."""
    store: Mapping[StoreRead, object] = field(default_factory=lambda: MappingProxyType({}))
    """Each Store reader's read, with its value or its failure."""
    holdings: Mapping[HoldingRead, str | AddressProblem] = field(default_factory=lambda: MappingProxyType({}))
    """Each question of which Analyze card holds an element, with its answer."""


@dataclass(frozen=True)
class PlanPart:
    """What compiling one step produced: made once, when the step compiles, and shared by every later plan."""

    step: PlannedStep
    index: int = field(compare=False)
    """The step's place in the order its compile completed steps."""
    rows: tuple[PlannedRow, ...]
    """Every expanded row of the step, numbered within it."""
    runs: tuple[PlannedRun, ...]
    requests: Mapping[RequestId, bytes]
    """The requests this step's compile added; a request an earlier step added is that step's."""
    documents: Mapping[str, bytes]
    subsets: Mapping[tuple[str, str, str], PlannedSubset]
    diagnostics: tuple[ProjectDiagnostic, ...]
    """The Problems that arose while the step compiled, the steps it reads excepted."""
    exception_matches: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: MappingProxyType({}))
    reads: PartReads = field(default_factory=PartReads, compare=False, kw_only=True)
    sources: frozenset[tuple[str, str]] = field(default=frozenset(), compare=False, kw_only=True)
    """The steps the step reads."""

    @cached_property
    def rows_by_key(self) -> Mapping[RunKey, PlannedRow]:
        return MappingProxyType({row.key: row for row in self.rows})

    @cached_property
    def elements(self) -> Mapping[ElementKey, PlannedElement]:
        return MappingProxyType({
            key: element for row in self.rows if isinstance(row, PlannedAnalyzeRun) for key, element in row.elements.items()
        })

    @cached_property
    def light_requests(self) -> Mapping[RunKey | ElementKey, PlannedRun | PlannedElement]:
        return MappingProxyType({
            **{run.key: run for run in self.runs if run.kind not in HEAVY_READERS}, **self.elements,
        })

    @cached_property
    def held(self) -> frozenset[RequestId]:
        """The requests of the step's runs and light requests."""
        return frozenset(node.request_id for node in (*self.runs, *self.light_requests.values()))

    @cached_property
    def inputs(self) -> Mapping[RunKey | ElementKey, tuple[PlannedInput, ...]]:
        """What each row and element of the step reads: its edges upstream."""
        return MappingProxyType({
            **{row.key: tuple(row_inputs(row)) for row in self.rows},
            **{key: tuple(chain.from_iterable(element.inputs.values())) for key, element in self.elements.items()},
        })

    @cached_property
    def read_from(self) -> Mapping[RunKey, tuple[RunKey | ElementKey, ...]]:
        """The rows and elements of the step that read each producer row: its edges downstream, by producer."""
        found: dict[RunKey, dict[RunKey | ElementKey, None]] = {}
        for reader, bindings in self.inputs.items():
            for binding in bindings:
                for source in binding.sources:
                    found.setdefault(source, {})[reader] = None
        return MappingProxyType({source: tuple(readers) for source, readers in found.items()})

    @cached_property
    def row_diagnostics(self) -> Mapping[RunKey, tuple[ProjectDiagnostic, ...]]:
        """The step's Problems of each of its rows."""
        problems: dict[RunKey, list[ProjectDiagnostic]] = {}
        for problem in self.diagnostics:
            if problem.variant is not None and problem.step is not None and problem.row is not None:
                problems.setdefault(RunKey(problem.variant, problem.step, problem.row), []).append(problem)
        return MappingProxyType({key: tuple(found) for key, found in problems.items()})


type EdgeKind = Literal["readers", "holders", "authored", "files", "holdings", "terminals", "packages"]
"""What a step is named for in `PlanEdges`."""


@dataclass(frozen=True, eq=False)
class PlanEdges:
    """A compile session's index of read edges: for each thing a step's compile read or made, the steps that did.

    One index serves every plan of the session, whatever its revision. A step is named for a key from when it compiles
    until the last of its parts that named the key ends, so an entry may name a step whose part in a given plan does not
    name the key. A plan's lookups return only the steps it holds whose own part still names the key
    (`ProjectPlan.readers_of` and the methods beside it).

    Only the session's compile thread changes it. A part can end on any thread, so it only queues its edges, and they
    are removed when the next step completes."""

    readers: dict[tuple[str, str], tuple[tuple[str, str], ...]] = field(default_factory=dict)
    """The steps that read each step."""
    holders: dict[RequestId, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    """The steps whose runs or light requests are each request."""
    authored: dict[tuple[str, AuthoredKind, str], tuple[tuple[str, str], ...]] = field(default_factory=dict)
    """The steps whose compile read each document and each step's file, by variant, kind and name."""
    files: dict[FileRead, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    """The steps whose compile read each file."""
    holdings: dict[tuple[str, str], tuple[tuple[str, str], ...]] = field(default_factory=dict)
    """The steps whose compile asked which Analyze card holds each element, by variant and element."""
    terminals: dict[RequestId, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    """The steps whose compile read what the Store gave for each Train request."""
    packages: dict[str, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    """The steps whose Problems name each unavailable package."""
    _parts: Counter[tuple[EdgeKind, Hashable, tuple[str, str]]] = field(default_factory=Counter)
    """How many parts alive name each edge."""
    _ended: deque[tuple[tuple[EdgeKind, Hashable, tuple[str, str]], ...]] = field(default_factory=deque)
    """The edges of each part that ended and is not yet removed."""

    def add(self, at: tuple[str, str], part: PlanPart, terminals: Iterable[RequestId]) -> None:
        """Record compiled step ``at``, whose compile read what the Store gave for ``terminals``. Each entry is replaced
        whole, so a reader on another thread sees it before or after, never in between."""
        while self._ended:
            for edge in self._ended.popleft():
                self._remove(edge)
        edges = tuple(dict.fromkeys((
            *(("readers", source, at) for source in part.sources),
            *(("holders", request, at) for request in part.held),
            *(("authored", (at[0], kind, name), at) for kind, name in part.reads.authored),
            *(("files", file, at) for file in part.reads.files),
            *(("holdings", (read.variant, read.element), at) for read in part.reads.holdings),
            *(("terminals", request, at) for request in terminals),
            *(("packages", problem.package, at) for problem in part.diagnostics if problem.package is not None),
        )))
        for edge in edges:
            kind, key, _ = edge
            if not self._parts[edge]:
                index = getattr(self, kind)
                index[key] = (*index.get(key, ()), at)
            self._parts[edge] += 1
        finalize(part, self._ended.append, edges)

    def _remove(self, edge: tuple[EdgeKind, Hashable, tuple[str, str]]) -> None:
        self._parts[edge] -= 1
        if self._parts[edge]:
            return
        del self._parts[edge]
        kind, key, at = edge
        index = getattr(self, kind)
        if left := tuple(named for named in index[key] if named != at):
            index[key] = left
        else:
            del index[key]


@dataclass(frozen=True, eq=False)
class ProjectPlan:
    """Named runs and deduplicated objects encoded by the shared request codec: one part per compiled step, in the order
    the compile completed them, and what belongs to no step.

    Two plans are equal when what they hold is, however their compiles divided it among the steps.
    """

    variants: tuple[str, ...]
    parts: Mapping[tuple[str, str], PlanPart]
    project_diagnostics: tuple[ProjectDiagnostic, ...]
    """The Problems that belong to no step."""
    selected_definitions: Mapping[RunKey, SelectedRunDefinition]
    source_snapshot: SourceSnapshot | None = field(default=None, repr=False, compare=False)
    variant_projects: Mapping[str, Project] = field(default_factory=dict, repr=False, compare=False)
    """Each variant's project, its row applied; a variant whose row does not apply has none."""
    variant_labels: Mapping[str, str] = field(default_factory=dict, repr=False, compare=False)
    uncompiled: frozenset[tuple[str, str]] = field(default=frozenset(), repr=False, compare=False)
    """The steps of a plan published mid-compile that it does not hold yet."""
    edges: PlanEdges = field(default_factory=PlanEdges, repr=False, compare=False)
    shared_documents: Mapping[str, bytes] | None = field(default=None, repr=False, compare=False)
    """The compile session's documents by digest, which every plan of the session looks a document up in; a plan
    may find one no part of it added, which is harmless since a digest names its content."""

    _definition_reader: Callable[[RunKey], SelectedRunDefinition | None] | None = field(
        default=None, repr=False, compare=False,
    )
    _derived: dict[Hashable, Any] = field(default_factory=dict, repr=False, compare=False)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ProjectPlan):
            return NotImplemented
        return all(_content(self, name) == _content(other, name) for name in PLAN_CONTENT)

    __hash__ = None  # type: ignore[assignment]

    def once[T](self, key: Hashable, derive: Callable[[], T]) -> T:
        """What ``derive`` gives from this compilation's rows, requests and documents, worked out once for ``key``.

        The plan's copies share it, since they differ only in their definitions and diagnostics. Another compilation
        starts with none. A failure is not kept.
        """
        if key not in self._derived:
            self._derived[key] = derive()
        return self._derived[key]

    @property
    def steps(self) -> Mapping[tuple[str, str], PlannedStep]:
        return self.once("steps", lambda: _PartsIndex(self.parts, lambda key: key, lambda part, key: part.step, (
            lambda parts: {at: part.step for at, part in parts.items()}
        )))

    @property
    def rows(self) -> tuple[PlannedRow, ...]:
        return self.once("rows", lambda: tuple(row for part in self.parts.values() for row in part.rows))

    @property
    def runs(self) -> tuple[PlannedRun, ...]:
        return self.once("runs", lambda: tuple(run for part in self.parts.values() for run in part.runs))

    @property
    def requests(self) -> Mapping[RequestId, bytes]:
        return self.once("requests", lambda: _joined(part.requests for part in self.parts.values()))

    @property
    def documents(self) -> Mapping[str, bytes]:
        """Each document by digest: the session's when the plan has one, else its parts' joined."""
        return self.shared_documents if self.shared_documents is not None else self.part_documents

    @property
    def part_documents(self) -> Mapping[str, bytes]:
        """The documents the plan's parts added, by which plans compare."""
        return self.once("documents", lambda: _joined(part.documents for part in self.parts.values()))

    @property
    def subsets(self) -> Mapping[tuple[str, str, str], PlannedSubset]:
        return self.once("subsets", lambda: _PartsIndex(
            self.parts, lambda key: (key[0], key[1]), lambda part, key: part.subsets[key],
            lambda parts: _joined(part.subsets for part in parts.values()),
        ))

    @property
    def exception_matches(self) -> Mapping[tuple[str, str], Mapping[str, tuple[str, ...]]]:
        return self.once("exception matches", lambda: _PartsIndex(
            self.parts, lambda key: key, _exception_matches, lambda parts: MappingProxyType({
                at: part.exception_matches for at, part in parts.items() if part.exception_matches
            }),
        ))

    @cached_property
    def diagnostics(self) -> tuple[ProjectDiagnostic, ...]:
        """The Problems that belong to no step, then each step's, each once: a step compiled after the steps beside it
        may report again a Problem of a step it reads. A copy has its own, since copies' diagnostics can differ."""
        return tuple(dict.fromkeys(
            (*self.project_diagnostics, *(problem for part in self.parts.values() for problem in part.diagnostics)),
        ))

    @property
    def holds_definitions(self) -> bool:
        """Whether `with_definitions` can give the definition of any run, not only those already selected."""
        return self._definition_reader is not None

    def with_definitions(self, keys: Iterable[RunKey]) -> ProjectPlan:
        """The plan holding the definitions of ``keys``, shared with the compile: no caller changes one."""
        read = self._definition_reader
        if read is None:
            return self
        return replace(self, _definition_reader=None, selected_definitions=MappingProxyType({
            key: definition for key in keys if (definition := read(key)) is not None
        }))

    def row(self, key: RunKey) -> PlannedRow | None:
        part = self.parts.get((key.variant, key.step))
        return part.rows_by_key.get(key) if part is not None else None

    def light_request(self, key: RunKey | ElementKey) -> PlannedRun | PlannedElement | None:
        """Light request ``key``: a Report's or Synthesize's run, or an Analyze element's request."""
        run = key.run if isinstance(key, ElementKey) else key
        part = self.parts.get((run.variant, run.step))
        return part.light_requests.get(key) if part is not None else None

    def inputs_of(self, key: RunKey | ElementKey) -> tuple[PlannedInput, ...]:
        """What row or element ``key`` reads."""
        run = key.run if isinstance(key, ElementKey) else key
        part = self.parts.get((run.variant, run.step))
        return part.inputs.get(key, ()) if part is not None else ()

    def readers_of(self, key: RunKey) -> Iterator[RunKey | ElementKey]:
        """The compiled rows and elements that read row ``key``."""
        at = key.variant, key.step
        for reader in (at, *self.step_readers(at)):
            if (part := self.parts.get(reader)) is not None:
                yield from part.read_from.get(key, ())

    def readings_of(self, key: RunKey | ElementKey) -> Iterator[tuple[RunKey | ElementKey, PlannedInput]]:
        """The compiled rows and elements that read row or element ``key``, each with the member it reads it through.
        An Analyze row is read for through its elements, which carry the items they read."""
        run = key.run if isinstance(key, ElementKey) else key
        at = run.variant, run.step
        for reader in (at, *self.step_readers(at)):
            if (part := self.parts.get(reader)) is None:
                continue
            for consumer, bindings in part.inputs.items():
                if isinstance(part.rows_by_key.get(consumer), PlannedAnalyzeRun):
                    continue
                for binding in bindings:
                    if binding.reads(key):
                        yield consumer, binding

    def step_readers(self, at: tuple[str, str]) -> Iterator[tuple[str, str]]:
        """The compiled steps that read step ``at``."""
        return _step_readers(self.edges, self.parts, at)

    def row_problems(self, key: RunKey) -> tuple[ProjectDiagnostic, ...]:
        """The Problems of row ``key``."""
        part = self.parts.get((key.variant, key.step))
        return part.row_diagnostics.get(key, ()) if part is not None else ()

    def holding_steps(self, requests: Collection[RequestId]) -> set[tuple[str, str]]:
        """The compiled steps whose runs or light requests are one of ``requests``."""
        return {
            at for request in requests for at in self.edges.holders.get(request, ())
            if (part := self.parts.get(at)) is not None and request in part.held
        }

    def reading_steps(self, steps: Collection[tuple[str, str]]) -> set[tuple[str, str]]:
        """``steps`` and the compiled steps that read them, transitively."""
        found = set(steps)
        pending = list(steps)
        while pending:
            for reader in self.step_readers(pending.pop()):
                if reader not in found:
                    found.add(reader)
                    pending.append(reader)
        return found

    def set_fields(self, variant: str, step: str) -> Mapping[str, TrialSetField]:
        """The Sets the step uses in trials in ``variant``, its base step's included."""
        return self.once(("set fields", variant, step), lambda: step_set_fields(self.variant_projects[variant].steps, step))

    def run_set_fields(self, key: RunKey) -> Mapping[str, TrialSetField]:
        """The Sets run ``key`` uses in trials: its step's with its sweep patches applied, or its step's when its
        definition does not resolve."""
        row = self.row(key)
        if row is not None and row.set_fields is not None:
            return row.set_fields
        return self.set_fields(key.variant, key.step)

    def closure(self, at: tuple[str, str]) -> tuple[tuple[str, str], ...]:
        """``at`` and the steps it reads, each after the steps it reads: the steps compiling ``at`` compiles."""
        found: dict[tuple[str, str], None] = {}
        if (project := self.variant_projects.get(at[0])) is None or at[1] not in project.steps:
            raise Refused(PlanHasNoStep(at=Place(variant=at[0], step=at[1])))

        def visit(step: tuple[str, str], chain: tuple[tuple[str, str], ...]) -> None:
            if step in found:
                return
            for source in authored_sources(self.variant_projects, *step):
                if source not in chain:
                    visit(source, (*chain, step))
            found[step] = None

        visit(at, ())
        return tuple(found)

    def parts_of(self, steps: Collection[tuple[str, str]] | None) -> Iterable[tuple[tuple[str, str], PlanPart]]:
        """The parts of the compiled steps of ``steps`` in plan order, or every part."""
        if steps is None:
            return self.parts.items()
        if len(steps) == 1:
            return [(at, part) for at in steps if (part := self.parts.get(at)) is not None]
        return sorted(
            ((at, part) for at in steps if (part := self.parts.get(at)) is not None), key=lambda item: item[1].index,
        )

    def steps_of(self, steps: Collection[tuple[str, str]] | None) -> Iterable[tuple[tuple[str, str], PlannedStep]]:
        """The compiled steps of ``steps`` in plan order, or every compiled step."""
        if steps is None:
            return self.steps.items()
        return [(at, part.step) for at, part in self.parts_of(steps)]

    def rows_of(self, steps: Collection[tuple[str, str]] | None) -> Sequence[PlannedRow]:
        """The rows of ``steps`` in plan order, or every row: the cost follows the rows returned."""
        if steps is None:
            return self.rows
        return tuple(row for _, part in self.parts_of(steps) for row in part.rows)

    def runs_of(self, steps: Collection[tuple[str, str]] | None) -> Sequence[PlannedRun]:
        """The runs of ``steps`` in plan order, or every run."""
        if steps is None:
            return self.runs
        return tuple(run for _, part in self.parts_of(steps) for run in part.runs)

    def elements_of(self, steps: Collection[tuple[str, str]] | None) -> Iterator[PlannedElement]:
        """The elements of the Analyze rows of ``steps`` in plan order, or every element."""
        for _, part in self.parts_of(steps):
            yield from part.elements.values()

    def light_requests_of(
        self, steps: Collection[tuple[str, str]] | None,
    ) -> Mapping[RunKey | ElementKey, PlannedRun | PlannedElement]:
        """`light_requests` of ``steps``, or all of them."""
        if steps is None:
            return self.light_requests
        return _joined(part.light_requests for _, part in self.parts_of(steps))

    @property
    def elements(self) -> Mapping[ElementKey, PlannedElement]:
        return self.once("elements", lambda: _joined(part.elements for part in self.parts.values()))

    @property
    def light_requests(self) -> Mapping[RunKey | ElementKey, PlannedRun | PlannedElement]:
        return self.once("light requests", lambda: _joined(part.light_requests for part in self.parts.values()))

    def document_users(self, variant: str, document: str) -> frozenset[str]:
        """The steps of ``variant`` whose rows read ``document``. The plan must hold every step of ``variant``: a
        reader asks for them (`ProjectFolder.read_variant_plan`) before it asks for their users."""
        if any(at[0] == variant for at in self.uncompiled):
            raise AssertionError(f"A plan without every step of variant {variant!r} cannot list a document's users.")
        return frozenset(
            row.key.step for row in self.rows
            if row.key.variant == variant and document in row.document_uses - row.followed_documents
        )

    @property
    def sources(self) -> Mapping[RunKey, Mapping[str, ValueSource]]:
        return MappingProxyType(
            {key: definition.sources for key, definition in self.selected_definitions.items()}
        )


PLAN_CONTENT = (
    "variants", "steps", "rows", "runs", "requests", "part_documents", "diagnostics", "subsets", "selected_definitions",
    "exception_matches",
)
"""What a plan holds, by which plans compare."""


def _content(plan: ProjectPlan, name: str) -> object:
    """What ``plan`` holds of ``name`` as plans compare it: rows and runs by key, since their order is the order the
    steps compiled in."""
    held = getattr(plan, name)
    return {row.key: row for row in held} if name in ("rows", "runs") else held


class _PartsIndex[K, V](Mapping[K, V]):
    """An index of a plan's parts: a lookup reads only the part of the key's step, and only iterating it reads every
    part."""

    __slots__ = ("_parts", "_step", "_value", "_join", "_joined")

    def __init__(
        self, parts: Mapping[tuple[str, str], PlanPart], step: Callable[[Any], tuple[str, str]],
        value: Callable[[PlanPart, Any], V], join: Callable[[Mapping[tuple[str, str], PlanPart]], Mapping[K, V]],
    ) -> None:
        self._parts = parts
        self._step = step
        self._value = value
        self._join = join
        self._joined: Mapping[K, V] | None = None

    def __getitem__(self, key: K) -> V:
        try:
            part = self._parts[self._step(key)]
        except (KeyError, IndexError, TypeError):
            raise KeyError(key) from None
        return self._value(part, key)

    def __contains__(self, key: object) -> bool:
        try:
            self[key]  # type: ignore[index]
        except KeyError:
            return False
        return True

    def _all(self) -> Mapping[K, V]:
        if self._joined is None:
            self._joined = self._join(self._parts)
        return self._joined

    def __iter__(self) -> Iterator[K]:
        return iter(self._all())

    def __len__(self) -> int:
        return len(self._all())


def _exception_matches(part: PlanPart, at: tuple[str, str]) -> Mapping[str, tuple[str, ...]]:
    if not part.exception_matches:
        raise KeyError(at)
    return part.exception_matches


def _joined[K, V](mappings: Iterable[Mapping[K, V]]) -> Mapping[K, V]:
    joined: dict[K, V] = {}
    for mapping in mappings:
        joined.update(mapping)
    return MappingProxyType(joined)


def _variant_label(row: ExpandedRow, number: int) -> str:
    return row.label or ("Default" if row.id == DEFAULT_SWEEP_ROW else f"Variant {number}")


_ANALYZE_TASK_ROLE = InputRole(required=True, gathers=False, producers=[], documents=["task"], checkpoint_sets=False)


def _analyze_role(name: str, declaration: AnalyzeInput) -> Role | None:
    """The role an Analyze document's input declares; a Task input reads only a Task document and has none."""
    match declaration:
        case AnalyzeModelInput():
            return Role(
                name, True, "train", "checkpoint", gathers=True, documents=("model", "loaded_model"), checkpoint_sets=True,
            )
        case AnalyzeDatasetInput():
            return Role(name, True, "evaluate", "states", gathers=True, operation_outputs=True)
        case AnalyzeDefinitionInput():
            return Role(name, True, "train", DEFINITION, definition=True)
        case AnalyzeTaskInput():
            return None


def analyze_input_roles() -> dict[str, InputRole]:
    """The input an Analyze document's declaration of each kind gives its step."""
    roles = {}
    for kind in ("model", "dataset", "task", "definition"):
        role = _analyze_role(kind, _ANALYZE_INPUT.validate_python({"kind": kind}))
        roles[kind] = role.entry if role is not None else _ANALYZE_TASK_ROLE
    return roles
_ANALYZE_INPUTS = TypeAdapter(AnalysisInputs)
_ANALYZE_INPUT: TypeAdapter[AnalyzeInput] = TypeAdapter(AnalyzeInput)
DOCUMENTS: TypeAdapter[dict[str, Document]] = TypeAdapter(dict[str, Document])

type _CompiledRun = PlannedRun | PlannedAnalyzeRun
type _Members = tuple[tuple[PlannedInput, PlannedRow | None], ...]


def subject_model(
    variants: Mapping[str, Project], run: PlannedRow,
) -> tuple[RunKey | None, LabelName] | None:
    """What an Evaluate row's ``model`` names: its subject's Train step or stored run, or its untrained Model."""
    if run.kind != "evaluate":
        return None
    subject = (
        run.inputs.get("subject") if isinstance(run, PlannedRun)
        else next(iter(run.inputs.get("subject", ())), None) if isinstance(run, BlockedRow) else None
    )
    if subject is not None and subject.producer is not None:
        producer = subject.producer
        return producer, step_label_name(variants[producer.variant].steps[producer.step], producer.step)
    if subject is not None and "source" in subject.named:
        return None, subject.named["source"]
    if subject is not None and isinstance(trained := subject.member.reference, ProductRef):
        return None, LabelName(trained.request_id, kind="run")
    if (
        subject is not None and isinstance(reference := subject.member.reference, ContentRef)
        and reference.media_type == IMPORTED_MODEL_MEDIA_TYPE
        and (document := run.document_ids.get("inputs.subject")) is not None
    ):
        return None, LabelName(document, variants[run.key.variant].documents[document].label, kind="document")
    if (document := run.document_ids.get(EVALUATION_MODEL)) is not None:
        return None, LabelName(document, variants[run.key.variant].documents[document].label, kind="document")
    return None


def _identified(
    members: _Members, *, labelled: bool,
) -> tuple[_Members, dict[tuple[str, LabelName], StepIdentity]]:
    """Give each step-valued label value an ID that digests the references of the members sharing it.

    The ID names no step, so a new step key or label leaves every request alone, while members from one step still
    share one value. Two values whose members are the same requests, such as a step and its duplicate, are told
    apart by their order. A ``labelled`` role's members carry the IDs as labels, ahead of their other labels.
    """
    sharing: dict[tuple[str, LabelName], set[str]] = {}
    for binding, _ in members:
        reference = canonical_json_v2_bytes(binding.member.reference.model_dump(mode="json")).decode()
        for label, name in binding.named.items():
            sharing.setdefault((label, name), set()).add(reference)
    ids: dict[tuple[str, LabelName], StepIdentity] = {}
    taken: Counter[tuple[str, str]] = Counter()
    for (label, name), references in sharing.items():
        digest = "members-" + sha256_bytes(canonical_json_v2_bytes(sorted(references)))
        taken[label, digest] += 1
        ids[label, name] = StepIdentity(digest if taken[label, digest] == 1 else f"{digest}-{taken[label, digest]}")
    if not labelled:
        return members, ids
    return tuple(
        (replace(binding, labels={
            **{label: ids[label, name] for label, name in binding.named.items()}, **binding.labels,
        }), run) if binding.named else (binding, run)
        for binding, run in members
    ), ids


def _member_label(
    binding: PlannedInput, group: Mapping[str, SweepCoordinate], printed: Mapping[tuple[str, LabelName], str],
) -> str:
    """What a member no row produces reads as, with ``printed`` the figure names of its role's named values.

    Ranks are distinguished by rank before a producer is chosen. Grouped and listed ranks also name their source.
    """
    rank = binding.member.reference
    if isinstance(rank, BestRank):
        label = f"Rank {rank.rank}"
        if binding.member.key != best_rank_key(rank.rank, {}) and "source" in binding.named:
            values = (sweep_value_name(group[axis]) for axis in binding.ranked_per)
            return " · ".join((printed["source", binding.named["source"]], *values, label))
        return label
    return next((printed[label, name] for label, name in binding.named.items()), "Input")


def _role_printed_names(items: Iterable[PlannedInput]) -> dict[tuple[str, LabelName], str]:
    """The figure names of the values the members of one role name, by label."""
    values: dict[str, dict[LabelName, LabelName]] = {}
    for item in items:
        for label, name in item.named.items():
            values.setdefault(label, {})[name] = name
    return {(label, name): text for label, names in values.items() for name, text in printed_names(names).items()}


def _labelled(role: Role, members: _Members) -> bool:
    """Whether a role's members carry their labels: an Evaluate's always, and operation outputs when several
    elements are listed.

    One operation output read alone is the dataset the same wire reads inside one card, so a Split that cuts the
    wire changes no request.
    """
    if role.producer_kind == "train":
        return role.product_role == "metrics"
    if role.producer_kind != "evaluate":
        return False
    if any(binding.producer_element is None for binding, _ in members):
        return True
    return len({(binding.producer, binding.producer_element) for binding, _ in members}) > 1


def _row_read(role: Role, read: _Members) -> tuple[PlannedInput, ...]:
    """What a row reads of ``role``: the members it reads, with step-valued labels identified over them alone."""
    return tuple(binding for binding, _ in _identified(read, labelled=_labelled(role, read))[0])


def _train_checkpoint(member: InputMember | PendingMember) -> bool:
    reference = member.reference
    return isinstance(member, PendingMember) or isinstance(reference, ProductRef) and reference.role == "checkpoint"


def _checkpoint(
    rule: CheckpointRule | None, *, first: int = 0, horizon: int | None = None,
) -> ProductSelector | None:
    match rule:
        case None:
            return None
        case "last":
            return LastMember()
        case BestCheckpoint(best_by=metric):
            return BestMember(metric=metric)
        case BatchCheckpoint(at=batch):
            return BatchMember(batch=batch)
        case CheckpointBatches(batches=batches):
            return BatchSetMember(batches=batches)
        case CheckpointCadence():
            return BatchSetMember(batches=rule.coordinates(), cadence=rule)
        case tuple():
            return UpdateSeriesMember(rule=rule, updates=series_updates(rule, first=first, horizon=horizon))
        case BarrierCheckpoint(barrier=name):
            return BarrierMember(name=name)
        case UnresolvedValue():
            raise ValueError("Expected a checkpoint rule.")


def _own_checkpoint(rule: CheckpointRule | None) -> JsonValue:
    """A selection's checkpoint as a rule on an update axis reads it: ``last``, or its one update."""
    match rule:
        case None | "last":
            return "last"
        case BatchCheckpoint(at=update):
            return update
        case (UpdateCheckpoint(at=update),):
            return update
    return None


def _update_outside_run(rule: CheckpointRule | None, first: int, total: int) -> int | None:
    """The first update an At or List rule selects outside a run that saves updates ``first`` to ``total``."""
    match rule:
        case BatchCheckpoint(at=batch):
            updates: tuple[int, ...] = (batch,)
        case CheckpointBatches(batches=listed):
            updates = tuple(listed)
        case tuple():
            updates = tuple(clause.at for clause in rule if isinstance(clause, UpdateCheckpoint))
        case _:
            return None
    return next((update for update in updates if not first <= update <= total), None)


def _own_key(binding: PlannedInput) -> PlannedInput:
    """A Model member keyed as its selection alone keys it, so another selection in its list changes no request."""
    if binding.producer is None or binding.selection is None or isinstance(binding.member.reference, BestRank):
        return binding
    producer = binding.producer
    key = producer_member_key(producer.variant, producer.row, gathers_variants=binding.selection.variants is not None)
    return replace(binding, member=binding.member.model_copy(update={"key": key}))


def _selection_path(authored: object, role: str, selection: StepReference | None) -> str:
    """Where a member's selection is authored: its role, or its item of a listed role."""
    if isinstance(authored, list) and selection is not None and selection in authored:
        return f"inputs.{role}.{authored.index(selection)}"
    return f"inputs.{role}"


def _paired_checkpoint_step(step: Step, reference: InputBinding | None) -> str | None:
    if (
        step.kind == "train"
        and isinstance(step.base, StepBase)
        and not step.base.unresolved
        and step.base.row is None
        and isinstance(reference, StepReference)
        and not reference.unresolved
        and reference.step == step.base.step
        and reference.variants is None
    ):
        return reference.step
    return None


type _DocumentStamp = tuple[str, str | None]


def _composed_digest(step: Step) -> str:
    """The digest of what a step's composition reads of it: all of it but its group and its keep settings."""
    return content_digest({
        name: value for name, value in step.__dict__.items() if name not in ("group", "keep", "keep_outputs")
    })


class _AuthoredInputs:
    """A variant's project as authored, and the digest of each of its documents and steps, each made once."""

    def __init__(self, project: Project):
        self.project = project
        self._stamps: dict[tuple[AuthoredKind, str], str | None] = {}

    def stamp(self, kind: AuthoredKind, name: str) -> str | None:
        """The digest of document or step ``name``, None when there is none; of all of them when ``name`` is
        `EVERY`. A step's leaves out what no composition reads of it."""
        key = kind, name
        if key not in self._stamps:
            members = self.project.documents if kind == "document" else self.project.steps
            if name == EVERY:
                self._stamps[key] = content_digest({member: self.stamp(kind, member) for member in members})
            elif (member := members.get(name)) is None:
                self._stamps[key] = None
            else:
                self._stamps[key] = content_digest(member) if kind == "document" else _composed_digest(member)
        return self._stamps[key]

    def document_stamp(self, name: str) -> str | None:
        return self.stamp("document", name)

    def step_chain(self, name: str) -> tuple[tuple[str, str | None], ...]:
        return tuple((member, self.stamp("step", member)) for member in step_lineage_reads(self.project.steps, name))


@dataclass(frozen=True, eq=False)
class _SharedEntry[T]:
    """Work that other work used, and what it read."""

    result: T
    documents: tuple[tuple[str, Hashable], ...]
    """Each document the computation read, with the key of its content, in the order read."""
    reads: tuple[tuple[_FrameRead, _Observed], ...]
    """What it read through the input readers and the variants' documents and steps."""
    uses: tuple[_SharedEntry, ...]
    """The shared work it used, held while it is."""


type _Uses = dict[Hashable, _SharedEntry]
"""The shared work used while something was computed, by its key."""


@dataclass(frozen=True)
class _WorkEntry[T]:
    stamp: tuple[object, ...]
    documents: tuple[_DocumentStamp, ...]
    result: T
    reads: tuple[tuple[_FrameRead, _Observed], ...] = ()
    """What the entry's computation read through the input readers and the variants' documents and steps, and what
    each read gave."""


type _WorkKind = Literal["compositions", "sweeps", "rows", "analyze_rows", "reports", "initial_rows"]
WORK_KINDS: tuple[_WorkKind, ...] = get_args(_WorkKind.__value__)


@dataclass
class _StepWork:
    """One step's work entries, by kind and key. A step's group is written while the step compiles, and not after."""

    compositions: dict[tuple[str, str], _WorkEntry[StepComposition | ProjectDiagnostic]] = field(default_factory=dict)
    sweeps: dict[tuple[str, str], _WorkEntry[_ExpandedSweep]] = field(default_factory=dict)
    rows: dict[RunKey, _WorkEntry[_LoweredRow]] = field(default_factory=dict)
    analyze_rows: dict[RunKey, _WorkEntry[_LoweredAnalyzeRow]] = field(default_factory=dict)
    reports: dict[tuple[str, str], _WorkEntry[ReportDocument | tuple[ProjectDiagnostic, ...]]] = field(default_factory=dict)
    initial_rows: dict[RunKey, _WorkEntry[_InitialEvaluate]] = field(default_factory=dict)
    entry_uses: dict[tuple[_WorkKind, Hashable], tuple[_SharedEntry, ...]] = field(default_factory=dict)
    """The shared work each entry's computation used, by the entry's kind and key. Not kept on disk: an entry read from
    there has none."""
    uses: _Uses = field(default_factory=dict)
    """The shared work the step's compile used outside its entries. Not kept on disk."""
    computed: int = 0
    """The entries this compile computed rather than took from earlier work. Not kept."""

    def copy(self) -> _StepWork:
        return _StepWork(
            **{kind: dict(getattr(self, kind)) for kind in WORK_KINDS}, entry_uses=dict(self.entry_uses),
            uses=dict(self.uses), computed=self.computed,
        )

    def kept(self) -> dict[_WorkKind, dict[Hashable, _WorkEntry]]:
        """The entries of each kind that has any, in containers of their own."""
        return {kind: dict(entries) for kind in WORK_KINDS if (entries := getattr(self, kind))}

    def entries(self) -> tuple[_WorkEntry, ...]:
        return tuple(entry for kind in WORK_KINDS for entry in getattr(self, kind).values())


@contextmanager
def _collected(using: list[_Uses], uses: _Uses | None = None) -> Iterator[_Uses]:
    """Collect in ``uses``, or a new mapping, the shared work used until the block ends."""
    uses = uses if uses is not None else {}
    using.append(uses)
    try:
        yield uses
    finally:
        using.pop()


def _work[K: RunKey | tuple[str, str], T](
    previous: _StepWork | None,
    current: _StepWork,
    kind: _WorkKind,
    key: K,
    stamp: tuple[object, ...],
    inputs: _AuthoredInputs,
    reads: _PlanReads,
    using: list[_Uses],
    compute: Callable[[Callable[[str], Document | None]], T],
) -> T:
    """The result kept for ``key``, this compile's or else ``previous``'s, while its stamp, every document it read and
    everything it read through the input readers are unchanged; else computed and kept in ``current``, and counted in
    ``current.computed``, with the shared work it used, which ``using`` collects. A result is computed at most once per
    compile, so a stamp that holds it (a composition, compared by identity) matches it in this compile and in the
    next."""
    held: dict[K, _WorkEntry[T]] = getattr(current, kind)
    entry = found = held.get(key)
    if entry is None or entry.stamp != stamp:
        entry = getattr(previous, kind).get(key) if previous is not None else None
    if entry is not None and entry.stamp == stamp and all(
        inputs.document_stamp(name) == digest for name, digest in entry.documents
    ) and reads.same(entry.reads):
        if entry is not found:
            held[key] = entry
            assert previous is not None
            if (used := previous.entry_uses.get((kind, key))) is not None:
                current.entry_uses[kind, key] = used
        reads.record(entry.reads)
        return entry.result
    dependencies = {}

    def read_document(name: str) -> Document | None:
        dependencies[name] = inputs.document_stamp(name)
        return inputs.project.documents.get(name)

    with reads.frame() as read, _collected(using) as uses:
        result = compute(read_document)
    held[key] = _WorkEntry(stamp, tuple(dependencies.items()), result, tuple(read.items()))
    current.entry_uses[kind, key] = tuple(uses.values())
    current.computed += 1
    return result


def _row_stamp(row: ExpandedRow, composition: StepComposition) -> bytes:
    """What lowering reads of a row itself and of its step's sweep, so that another row's edit leaves it as it was. A
    refusal, which names the place of the refused value in the sweep, reads the whole step for that."""
    axes = composition.sweep.axes if composition.sweep is not None else {}
    return to_json((
        tuple(row.patches.items()), tuple(row.patch_origins.items()), tuple(row.patch_authors.items()),
        tuple(row.input_keys.items()), tuple(row.set_variable_labels.items()),
        tuple(entry.model_dump(mode="json") for entry in row.task_additions),
        # A Set in trials is refused the name of an axis.
        tuple(path for path in row.patches if (use := set_field_target(path)) is not None and use.name in axes),
    ))


@dataclass(frozen=True)
class _ModelSource:
    document: str | None
    model: ModelDocument
    evaluation_problem: ProjectDiagnostic | None = None
    evaluation_graph: GraphSpec | None = None
    evaluation_trial: _TrialInputs | None = field(default=None, compare=False, repr=False)
    """What the Task the Model is evaluated with is prepared from; `_Compiler.evaluation_task` derives it."""
    trained: _TrainedSource | None = None
    unpaired: bool = False
    """The Train's Model, Task and Objective do not pair, so nothing evaluates what it would train."""
    trial: TrainFacts | None = None
    stored_task: StoredTaskDocument | None = None

    @cached_property
    def named(self) -> Hashable:
        """A key of what the source states that its request does not: its Model and Task as they are named, with the
        Task's trial rules and bindings."""
        trial = self.trial
        return content_key((
            self.document, self.model, trial.task if trial is not None else None,
            trial.input_bindings if trial is not None else None, self.stored_task,
        ))


@dataclass
class _Selection:
    """A step's members by role: authored roles, and followed roles resolved after the role each follows."""

    members: dict[str, _Members] = field(default_factory=dict)
    roles: dict[str, Role] = field(default_factory=dict)
    """How each role is declared, which decides whether the members a row reads carry their labels."""
    roots: dict[str, str] = field(default_factory=dict)
    """The authored role each role follows to; itself for an authored role."""
    owners: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """For each member, the key of its root role's member it was followed from."""
    refused: dict[str, dict[str, ProjectDiagnostic]] = field(default_factory=dict)
    """Why a root member's producer cannot be followed, by followed role and root member key."""
    problems: list[ProjectDiagnostic] = field(default_factory=list)
    _read: dict[tuple[str, tuple[str, ...]], tuple[PlannedInput, ...]] = field(default_factory=dict, repr=False)

    def add(self, role: str, members: _Members, declared: Role) -> None:
        self.members[role] = members
        self.roles[role] = declared
        self.roots[role] = role
        self.owners[role] = tuple(binding.member.key for binding, _ in members)

    def row_members(self, role: str, row: ExpandedRow) -> tuple[PlannedInput, ...]:
        """The members of ``role`` a row reads: its input axis's member, the members followed from its root role's
        axis member, or all of them; labelled over those members alone, so no other member of the role reaches the
        row's request."""
        members = self.members[role]
        root = self.roots[role]
        if (key := row.input_keys.get(role)) is not None:
            read = tuple(pair for pair in members if pair[0].member.key == key)
        elif root != role and (owner := row.input_keys.get(root)) is not None:
            read = tuple(pair for pair, member_owner in zip(members, self.owners[role], strict=True) if member_owner == owner)
        else:
            read = members
        identity = (role, tuple(binding.member.key for binding, _ in read))
        if identity not in self._read:
            self._read[identity] = _row_read(self.roles[role], read)
        return self._read[identity]

    def refusal(self, role: str, row: ExpandedRow) -> ProjectDiagnostic | None:
        """Why the row cannot read ``role``: a member it reads cannot be followed."""
        refused = self.refused.get(role)
        if not refused:
            return None
        key = row.input_keys.get(self.roots[role])
        return next(iter(refused.values())) if key is None else refused.get(key)


def _planned_bindings(row: PlannedRow | None) -> Mapping[str, tuple[PlannedInput, ...]] | None:
    """What a producer row bound at each role, when it is known: it has a request, or waits on one."""
    if isinstance(row, PlannedRun):
        return row.input_groups
    if isinstance(row, (PlannedAnalyzeRun, BlockedRow)):
        return row.inputs
    return None


def _followed_value_shape(value: object) -> FollowedValue | None:
    """A composed value of exactly the followed shape, which is never a literal where a value may follow."""
    if isinstance(value, FollowedValue):
        return value
    if isinstance(value, dict) and value.keys() == {"of", "value"}:
        try:
            return FollowedValue.model_validate(value)
        except ValidationError:
            return None
    return None


@dataclass
class _DefinitionInputs:
    row: ExpandedRow
    bindings: Mapping[str, tuple[PlannedInput, ...]]
    producer_model: _ModelSource | None = None
    pinned_model: ModelDocument | None = None


@dataclass(frozen=True)
class _TrainedSource:
    """What a Train run's checkpoint holds, as its plan knows it."""

    graph: GraphSpec
    method: str
    replicates: int


EVALUATION_MODEL = "payload.trial_documents.model"
EVALUATION_TASK = "payload.trial_documents.task"


@dataclass(frozen=True)
class _EvaluationModel:
    """The Model document an Evaluate step names, which it runs with its subject's values."""

    document: str
    model: ModelDocument
    changed: tuple[ModelAddress, ...] = ()
    """The fields the run's own sweep or Set writes in the document."""


def _model_differences(payload: Payload) -> tuple[Payload, tuple[SetField, ...]]:
    if MODEL_ATTACHMENTS not in payload:
        return payload, ()
    batches = MODEL_DIFFERENCE_BATCHES.validate_python(payload[MODEL_ATTACHMENTS])
    return (
        {name: value for name, value in payload.items() if name != MODEL_ATTACHMENTS},
        tuple(item for batch in batches.values() for item in batch),
    )


def _authored_variation_problem(problem: ProjectDiagnostic, names: tuple[str, ...]) -> ProjectDiagnostic:
    parts = json_pointer_parts(problem.path) if problem.path.startswith("/") else ()
    if len(parts) >= 3 and parts[:2] == ("params", "variation") and parts[2].isdigit():
        index = int(parts[2])
        if index < len(names):
            return replace(problem, path=pointer((*parts[:2], names[index], *parts[3:])))
    return problem


def _written_model_address(row: ExpandedRow, path: str, document: str | None) -> tuple[ModelAddress, ...]:
    """The members of the Model ``document`` the row's patch at ``path`` writes, by its address or its place in the
    file. A component that states no field is given its ``fields`` whole: each of them is a member written."""
    if (target := model_field_target(path)) is not None:
        return (target.address,) if target.scope in (None, ("documents", document)) else ()
    prefix = f"documents.{document}.payload."
    if not path.startswith(prefix):
        return ()
    parts = path[len(prefix):].split(".")
    address, patch = ModelAddress.at_stored_path(parts), row.patches.get(path)
    if (
        isinstance(element := address.element, FieldElement) and isinstance(element.parent, ComponentElement)
        and element.path == ("fields",) and isinstance(patch, SetValue) and isinstance(patch.value, dict)
    ):
        return tuple(ModelAddress.at_stored_path((*parts, name)) for name in patch.value)
    return (address,)


def _written_model_addresses(row: ExpandedRow, document: str | None) -> tuple[ModelAddress, ...]:
    """The members of the Model ``document`` the row's sweep or Set writes."""
    return tuple(address for path in row.patch_origins for address in _written_model_address(row, path, document))


def _raw_graph_target(value: object) -> bool:
    return isinstance(value, str) and (value == "graph" or value.startswith("graph."))


def _authored_graph_variation_problem(key: RunKey, payload: Payload) -> ProjectDiagnostic | None:
    params = payload.get("params")
    variation = params.get("variation") if isinstance(params, dict) else None
    entries = (
        sorted(variation.items()) if isinstance(variation, dict)
        else enumerate(variation) if isinstance(variation, list) else ()
    )
    for name, edit in entries:
        if isinstance(edit, dict) and _raw_graph_target(edit.get("path")):
            return ProjectDiagnostic(
                ResolutionCode.AUTHORED_GRAPH_VARIATION,
                pointer(("params", "variation", str(name), "path")),
                "Use an addressed Model operation for this saved Evaluate edit.",
                step=key.step, row=key.row, variant=key.variant,
            )
    return None


def _with_producer_model(
    payload: Payload, model: _ModelSource, document_ids: Mapping[str, str],
    document_pointers: Mapping[str, str], *, components: ComponentRegistry,
) -> Payload:
    data = StoredModelDocument.from_lowered(model.model, components).model_dump(mode="json", exclude_unset=True)
    draft = dict(payload)
    main = trial_model_path(payload)
    apply_value_patch_in_place(draft, main, "replace", data, path=pointer(main))
    for slot, name in document_ids.items():
        if name != model.document or not slot.startswith("payload."):
            continue
        path = tuple(slot.removeprefix("payload.").split("."))
        if path != main:
            found, selected = value_at(data, json_pointer_parts(document_pointers.get(slot)))
            if not found:
                raise KeyError(slot)
            apply_value_patch_in_place(draft, path, "replace", selected, path=slot)
    return draft


_MODEL_COLLECTION = partial(stored_keyed_collection, STORED_MODEL_DOCUMENT_SCHEMA_ID)


def _model_with_stored_differences(
    model: ModelDocument, differences: Differences, components: ComponentRegistry,
) -> ModelDocument:
    stored = StoredModelDocument.from_lowered(model, components).model_dump(mode="json", exclude_unset=True)
    content = apply_differences(stored, differences, keyed_collection=_MODEL_COLLECTION)
    return read_payload(StoredModelDocument, content).lower(components)


def _producer_model_definition(
    definition: SelectedRunDefinition, model: _ModelSource, *, components: ComponentRegistry,
) -> SelectedRunDefinition:
    payload = _with_producer_model(
        definition.payload, model, definition.document_ids, definition.document_pointers, components=components,
    )
    prefix = trial_model_path(definition.payload)
    sources = dict(definition.sources)
    batches = definition.payload.get(MODEL_ATTACHMENTS, {})
    for batch, differences in batches.items():
        for index, difference in enumerate(differences):
            address = ModelAddress.model_validate(difference["address"])
            source = sources.get(pointer(("payload", MODEL_ATTACHMENTS, batch, str(index), "value")))
            if source is None or address.element.parent.kind == "attachment":
                continue
            field = address.stored_path()
            for slot, name in definition.document_ids.items():
                if name != model.document or not slot.startswith("payload."):
                    continue
                root = json_pointer_parts(definition.document_pointers.get(slot))
                target = tuple(slot.split("."))
                if field[:len(root)] == root:
                    path = pointer((*target, *field[len(root):]))
                    sources[path] = source
                    if path + "/value" in sources:
                        sources[path + "/value"] = source
                elif root == (*field, "value"):
                    sources[pointer(target)] = source
            if not definition.document_ids.get("payload." + ".".join(prefix)):
                sources[pointer(("payload", *prefix, *field))] = source
    return replace(definition, payload=payload, sources=MappingProxyType(sources))


def _component_label(model: ModelDocument, path: tuple[str, ...]) -> str:
    """The component at ``path`` of a lowered graph by its label, after those of the composites that hold it."""
    names = []
    interior = model.interior
    for key in path:
        if (component := interior.components.get(key)) is None:
            break
        names.append(component.name)
        if component.kind != "composite":
            break
        interior = component.interior
    return " · ".join(names)


def _naming_component(
    model: ModelDocument, address: ModelAddress, detail: str, components: ComponentRegistry,
) -> str:
    """``detail`` after the label ``model`` gives the component, or the wire between two, that it is about."""
    from feedbax.compiler.model_ports import ModelRegistryPorts
    from feedbax.compiler.model_signals import authored_wire_label

    element = address.element
    while isinstance(element, (FieldElement, AttachmentElement)):
        element = element.parent
    if isinstance(element, WireElement):
        label = authored_wire_label(model, address.composites, element.id, ModelRegistryPorts(components))
        head, _, rest = detail.partition(": ")
        if label is not None and " → " in head:
            detail = rest  # The compiler names the wire by the keys of a Model it read without labels.
    else:
        end = element.id if isinstance(element, ComponentElement) else getattr(getattr(element, "end", None), "component", None)
        label = _component_label(model, (*address.composites, *(() if end is None else (end,))))
    return detail if not label or label in detail else f"{label}: {detail}"


def _evaluated_place(path: str, problem: Problem, *, named: bool, task: str = "/trial_documents/task") -> str:
    """Where an Evaluate's pairing Problem is fixed: an input nothing supplies in its Task, and what else does not fit
    in the Model it names."""
    if not path.startswith("/inputs/subject/model"):
        return path
    if problem.path[:2] == ("model", "inputs"):
        return task
    return "/trial_documents/model" if named else path


def _changed_in(component: tuple[str, ...], changed: Iterable[ModelAddress]) -> ModelAddress | None:
    """The first field an Evaluate itself ``changed`` of the component at path ``component``."""
    return next((
        address for address in changed if isinstance(element := address.element, FieldElement)
        and isinstance(element.parent, ComponentElement) and (*address.composites, element.parent.id) == component
    ), None)


def _model_difference_problem(
    key: RunKey, document: str | None, address: ModelAddress | None, detail: str, *, path: str | None = None,
) -> ProjectDiagnostic:
    return ProjectDiagnostic(
        ResolutionCode.INVALID_PAYLOAD, path or f"payload.{MODEL_ATTACHMENTS}", detail, key.step,
        row=key.row, variant=key.variant, document=document, model_address=address,
    )


def _sweep_problem(
    error: SweepExpansionError, *, step: str | None = None, variant: str | None = None,
    document: str | None = None,
) -> ProjectDiagnostic:
    if isinstance(error, ModelsDiffer):
        return ProjectDiagnostic(
            ResolutionCode.MODELS_DIFFER, error.path, error.detail, step=step, variant=variant,
            authored_file=f"steps/{step}.json" if step else None, authored_path=pointer(error.path.split(".")),
        )
    if isinstance(error, SetProblem):
        path = pointer(error.location)
        return ProjectDiagnostic(
            ResolutionCode.INVALID_SWEEP, error.path, error.detail, step=step, variant=variant,
            document=error.document, document_path=path,
            authored_file=f"documents/{error.document}.json", authored_path="/payload" + path,
        )
    address = None
    if error.target is not None:
        try:
            target = model_field_target(error.target)
            if target is not None:
                address = target.address
                document = target.document or document
                step = target.step or step
        except ValueError:
            pass  # The sweep diagnostic already reports the malformed target.
    return ProjectDiagnostic(
        ResolutionCode.INVALID_SWEEP, error.path, error.detail, step=step, variant=variant,
        document=document if address is not None else None, model_address=address, span=error.span,
        authored_file=f"steps/{step}.json" if step else None,
        authored_path=pointer(error.path.split(".")),
    )


def _model_parameter(model: ModelDocument, address: ModelAddress):
    from feedbax.contracts.model_document import CompositeComponent

    element = address.element
    if not isinstance(element, FieldElement) or not isinstance(element.parent, ComponentElement):
        return None, ()
    graph = model
    for name in address.composites:
        component = graph.interior.components.get(name)
        if not isinstance(component, CompositeComponent):
            return None, ()
        graph = component
    return graph.interior.components.get(element.parent.id), element.path


def _integer_model_site(
    model: ModelDocument, address: ModelAddress, components: ComponentRegistry,
) -> bool:
    from feedbax.contracts.model_document import CompositeComponent, LeafComponent

    component, path = _model_parameter(model, address)
    if isinstance(component, CompositeComponent):
        return path == ("substeps",)
    if not isinstance(component, LeafComponent) or len(path) != 2 or path[0] != "fields":
        return False
    declaration = components.get(component.type)
    return declaration is not None and any(
        parameter.name == path[1] and parameter.type == "int" for parameter in declaration.params.param_schema
    )


def _model_field_title(model: ModelDocument, address: ModelAddress, components: ComponentRegistry) -> str | None:
    from feedbax.contracts.model_document import CompositeComponent, LeafComponent

    element = address.element
    match element:
        case FieldElement(parent=AttachmentElement(), path=("operands", str(operand), "value")):
            return {"low": "Low", "high": "High", "initial": "Initial"}.get(operand)
        case FieldElement(parent=AttachmentElement(), path=("delay",)):
            return "Delay"
    component, path = _model_parameter(model, address)
    if isinstance(component, CompositeComponent) and path == ("substeps",):
        return "Substeps"
    if isinstance(component, LeafComponent) and len(path) == 2 and path[0] == "fields":
        declaration = components.get(component.type)
        if declaration is not None and path[1] in declaration.params.model.model_fields:
            return declaration.params.field_title(path[1])
    return None


def _integer_train_site(
    path: str, payload: Payload, python_tasks: PythonTaskRegistry,
    training_methods: TrainingMethodRegistry,
) -> bool:
    from feedbax.tasks.registry import python_task_parameter_site

    documents = payload.get("trial_documents")
    site = python_task_parameter_site(path, documents, python_tasks)
    if site is not None:
        return site.expected is not None and site.expected.base is ValueBase.INTEGER and not site.expected.shape
    segments = path.split(".")
    annotation = DocumentTrainingRequestSpec
    if segments[0] == "settings" and isinstance(payload.get("method"), str):
        try:
            annotation = training_methods.resolve(payload["method"]).settings_model
        except KeyError:
            return False
        segments = segments[1:]
    return _integer_schema_site(segments, annotation)


def _integer_schema_site(segments: Sequence[str], annotation: type) -> bool:
    for segment in segments:
        fields = getattr(annotation, "model_fields", {})
        if segment not in fields:
            return False
        annotation = fields[segment].annotation
        args = get_args(annotation)
        if len(args) == 2 and type(None) in args:
            annotation = next(arg for arg in args if arg is not type(None))
    return annotation is int


def _integer_subject_task_site(
    path: str, tasks: Iterable[TaskSource | None], python_tasks: PythonTaskRegistry,
) -> bool:
    """Whether ``path`` names an integer parameter of the Python Task an Evaluate runs from every subject."""
    from feedbax.tasks.registry import python_task_parameter_site

    sites = {
        site is not None and site.expected is not None and site.expected.base is ValueBase.INTEGER
        and not site.expected.shape
        for task in tasks
        for site in (python_task_parameter_site(path, {"python_task": task.model_dump(mode="json")}, python_tasks)
                     if isinstance(task, PythonTaskSelection) else None,)
    }
    return sites == {True}


@dataclass(frozen=True)
class _LoweredRow:
    request: EncodedRequest | None
    diagnostics: tuple[ProjectDiagnostic, ...]
    problems: tuple[RunProblem, ...] = ()
    document_ids: Mapping[str, str] = field(default_factory=dict)
    document_uses: frozenset[str] = frozenset()
    model_source: _ModelSource | None = None
    train: TrainFacts | None = None
    encoded_spec: RequestSpec | None = None
    numbers: StepNumbers = field(default_factory=dict)
    """The request's step numbers."""
    resolved: bool = True
    pinned_model: ModelDocument | None = None
    followed_documents: frozenset[str] = frozenset()
    evaluation: EvaluationFields | None = None
    """An Evaluate run's every recordable field, before its step's keep setting narrows them."""
    metric_names: frozenset[str] = frozenset()
    guard_scope: tuple[RegisteredTrainingMethod, DocumentTrainingRequestSpec] | None = None
    """A Train's method and request, which its step's guards are checked against."""
    trial_names: TrialNameParts | None = None
    task_variable_labels: Mapping[str, str] = field(default_factory=dict)
    document_inputs: Mapping[str, PlannedInput] = field(default_factory=dict)
    input_objects: Mapping[str, bytes] = field(default_factory=dict)
    evaluation_trials: tuple[str, ...] = ()
    set_fields: Mapping[str, TrialSetField] | None = None
    """The Sets the run uses in trials, once its row resolves."""


@dataclass(frozen=True)
class _LoweredAnalyzeRow:
    row: PlannedAnalyzeRun
    requests: tuple[EncodedRequest, ...]
    diagnostics: tuple[ProjectDiagnostic, ...]


@dataclass(frozen=True)
class _InitialEvaluate:
    """An initial-Model Evaluate row as lowered, with the document bytes its inputs add to the plan."""

    lowered: _LoweredRow
    inputs: Mapping[str, PlannedInput]
    objects: Mapping[str, bytes]


@dataclass(frozen=True)
class _EvaluationObjective:
    authored: StoredObjectiveDocument
    lowered: ObjectiveDocument

    @classmethod
    def lower(cls, source: RootDocument) -> _EvaluationObjective:
        if source.schema_id != STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID:
            raise ValueError("Objective input requires an Objective document")
        authored = read_payload(StoredObjectiveDocument, source.payload)
        return cls(authored, authored.lower())

    def problems(self, model: ModelDocument, compiled: ObjectiveExecutor | tuple[Problem, ...]) -> tuple[RunProblem, ...]:
        """The problems of this Objective ``compiled`` in the trials of ``model``."""
        if not isinstance(compiled, tuple):
            return ()
        authored = _authored_family_problems(compiled, objective=self.authored)
        return _trial_problems(authored, model, initial=True)


class _ReadDocuments(Mapping[str, Document]):
    """A variant's documents, each read through ``read`` so that compiler work records what it depends on."""

    def __init__(self, documents: Mapping[str, Document], read: Callable[[str], Document | None]):
        self._documents = documents
        self._read = read

    def get(self, name: str, default: Document | None = None) -> Document | None:  # type: ignore[override]
        document = self._read(name)
        return default if document is None else document

    def __getitem__(self, name: str) -> Document:
        if (document := self._read(name)) is None:
            raise KeyError(name)
        return document

    def __iter__(self) -> Iterator[str]:
        return iter(self._documents)

    def __len__(self) -> int:
        return len(self._documents)


@dataclass(frozen=True)
class _EvaluatePayload:
    """A managed Evaluate's lowered payload and declared Task dataset fields.

    ``payload`` is None when the Task does not resolve, so its trial rule does not lower."""

    payload: Payload | None
    problems: tuple[ProjectDiagnostic, ...] = ()
    evaluation: EvaluationFields | None = None
    trial_names: TrialNameParts | None = None
    task_variable_labels: Mapping[str, str] = field(default_factory=dict)
    evaluation_trials: tuple[str, ...] = ()


def _task_variable_labels(
    variables: Iterable[Variable | ScopedValue], authored: StoredTaskDocument | None,
) -> dict[str, str]:
    stored = authored.variables if authored is not None else {}
    return {var.id: stored[var.id].label if var.id in stored else var.name for var in variables}


def _task_field_labels(
    authored: StoredTaskDocument | None, set_variables: Mapping[str, str],
) -> TaskFieldLabels:
    from feedbax.compiler.set_fields import TaskFieldLabels

    variables = {key: item.label for key, item in authored.variables.items()} if authored is not None else {}
    signals = {key: item.label for key, item in authored.signals.items()} if authored is not None else {}
    return TaskFieldLabels(variables | dict(set_variables), signals)


def _task_signal_labels(task: TaskSource, labels: TaskFieldLabels) -> dict[str, str]:
    names = dict(labels.signals)
    if isinstance(task, TaskDocument):
        for signal in task.signals:
            if signal.id in names or signal.name != signal.id:
                continue
            value = signal.cells[0].value if len(signal.cells) == 1 else None
            if isinstance(value, NameValue) and (name := labels.variables.get(value.reference)) is not None:
                names[signal.id] = name
    return names


def _evaluation_field_port(
    pairing: TrialPair, update_axis: UpdateAxis | None, *,
    components: ComponentRegistry, objective: ObjectiveDocument | None,
    compiled: ObjectiveExecutor | tuple[Problem, ...] | None, trials: tuple[str, ...], task: TaskSource,
    task_labels: TaskFieldLabels, variable_labels: Mapping[str, str],
    value_labels: Mapping[str, Mapping[str, str]], replicate: FieldDescriptor | None, copies: int,
    display: ModelDocument,
) -> EvaluationFields:
    """Every field the Evaluate can record, with the bytes of each output for its ``copies`` Models (replicates
    times updates). It reads no rollout setting, so runs that differ in them share it. ``compiled`` is ``objective``
    compiled in its trials. Its outputs are labelled from ``display``, the authored Model the pairing's is lowered from:
    a compiled Model names its members by their keys."""
    from dataclasses import replace as replaced

    from feedbax.compiler.model_ports import ModelRegistryPorts
    from feedbax.compiler.model_signals import model_measure_scope, model_signal_paths
    from feedbax.contracts.semantic_values import semantic_key
    from feedbax.contracts.expression_units import canonical_unit
    from feedbax.contracts.outputs import SUMMARY
    from feedbax.execution.evaluation_fields import declare_evaluation_fields, rollout_places
    from feedbax.planner.model_state import state_name

    model = pairing.document
    scope = model_measure_scope(model, pairing.model.signals)
    labels: dict[str, str] = {}
    units: dict[str, str | None] = {}
    if isinstance(compiled, tuple):
        problem = compiled[0]
        raise CannotRun(pointer(("inputs", "objective", *problem.path)), problem.reason)
    if objective is not None:
        for term in objective.terms:
            if term.enabled:
                labels.setdefault(term.report_key, term.name or f"Objective term {len(labels) + 1}")
                units.setdefault(term.report_key, canonical_unit(term.measure_type.dimensions))
    places = rollout_places(compiled, pairing.task, model, components, scope)
    fields = declare_evaluation_fields(
        pairing.task, STATES_SCHEMA, update_axis,
        documented_task=task if isinstance(task, TaskDocument) else None,
        trials=trials, objective=compiled, places=places, scope=scope,
        model_states=pairing.model.retained_state_fields, model_outputs=pairing.model.rollout_outputs,
        signal_labels=_task_signal_labels(task, task_labels), intervention_labels=task_labels.interventions,
        variable_labels=variable_labels, objective_labels=labels, objective_units=units,
        output_labels={port.id: port.name for port in (*model.ports.outputs, *display.ports.outputs)},
        value_labels=value_labels,
        opaque_owners=pairing.model.retained_state.opaque_owners,
    )
    port = fields.port.with_replicate_axis(replicate, after=update_axis) if replicate is not None else fields.port
    authority = ModelRegistryPorts(components)
    signals = {
        semantic_key("model", "output", (), leaf.address.to_text()): " · ".join(path)
        for leaf, path in model_signal_paths(display, pairing.model.signals.leaves, authority=authority)
    }
    labels = {
        name: label for name in fields.size.fields if name != SUMMARY
        if (label := state_name(display, name, authority) or signals.get(name)
            or _field_label(fields.port.variables.get(name))) is not None
    }
    return replaced(fields, port=port, size=fields.size.times(copies), labels=MappingProxyType(labels))


def _field_label(field: FieldDescriptor | None) -> str | None:
    return None if field is None else field.label or field.quantity


def _shared_evaluation(evaluations: Sequence[EvaluationFields]) -> EvaluationFields:
    """The fields Plan knows across the candidates a Best Evaluate may evaluate, at the largest size of each."""
    from dataclasses import replace as replaced
    from functools import reduce

    first, *_ = evaluations
    return replaced(
        first, port=shared_dataset_port([evaluation.port for evaluation in evaluations])[0],
        size=reduce(lambda size, other: size.most(other), (evaluation.size for evaluation in evaluations)),
        opaque=tuple(dict.fromkeys(prefix for evaluation in evaluations for prefix in evaluation.opaque)),
        labels=MappingProxyType({
            name: label for evaluation in reversed(evaluations) for name, label in evaluation.labels.items()
        }),
        viewed=frozenset().union(*(evaluation.viewed for evaluation in evaluations)),
    )


def _map_problem[T](
    result: T | ProjectDiagnostic | _EvaluatePayload, move: Callable[[ProjectDiagnostic], ProjectDiagnostic],
) -> T | ProjectDiagnostic | _EvaluatePayload:
    """Place the problem of a lowered Evaluate payload with ``move``."""
    if isinstance(result, ProjectDiagnostic):
        return move(result)
    if isinstance(result, _EvaluatePayload) and result.problems:
        return replace(result, problems=tuple(map(move, result.problems)))
    return result


@dataclass(frozen=True)
class _TrialInputs:
    """The arguments of `_Compiler.prepare_train_trial`."""

    documents: TrialDocuments
    verify_objective: bool
    input_driver: InputDriver | None


@dataclass(frozen=True)
class _TrainPreparation:
    trial: _TrialInputs = field(compare=False, repr=False)
    checkpoint_problem: RunProblem | None
    evaluation: GraphSpec | ProjectDiagnostic
    graph: GraphSpec
    lowered: LoweredModelDocument
    evaluation_task: TrialSource = field(compare=False, repr=False)


TRAIN_PREPARATIONS: Recent[tuple, _TrainPreparation | tuple[Problem, ...]] = Recent(64)
"""Each Model, Task and Objective prepared for training in this process, with the registries and JAX mode it used.

A Python Task's code runs again in each compile.
"""


@dataclass(frozen=True)
class _PreparedTrainRow:
    documents: TrialDocuments
    preparation: _TrainPreparation
    model: _ModelSource
    input_driver: InputDriver | None


@dataclass
class _TrainRows:
    resolution: _TrialResolution = field(default_factory=_TrialResolution)
    prepared: tuple[Payload, _PreparedTrainRow] | None = None


def _trial_place(problem: Problem) -> tuple[str, tuple[str, ...]]:
    """The trial document a pairing Problem lies in, and its path in that document."""
    match problem.path:
        case ("model" | "task" | "python_task" | "objective" | "set_fields" | "method" as role, *parts):
            pass
        case ("terms", *_):
            role, parts = "objective", problem.path
        case _:
            role, parts = "task", problem.path
    return str(role), tuple(map(str, parts))


def _family_origins(
    members: Mapping[str, StoredFamilyMember], keys: set[str],
) -> dict[str, tuple[str, Mapping[str, str]]]:
    if not any(member.over for member in members.values()):
        return {}
    origins = {}
    for member in member_selections(members):
        if member.key in keys:
            if member.coordinates:
                origins[member.key] = member.source_key, member.coordinate_names
            keys.remove(member.key)
            if not keys:
                break
    return origins


def _authored_family_problems(
    problems: tuple[Problem, ...], *, task: object = None, objective: object = None,
) -> tuple[Problem, ...]:
    """Relocate generated Objective terms and present validation coordinates with authored names."""
    authored_task = None
    if task is not None and any(isinstance(problem, ValidationTrialProblem) for problem in problems):
        authored_task = task if isinstance(task, StoredTaskDocument) else read_payload(StoredTaskDocument, task)
    locations = tuple(_trial_place(problem) for problem in problems)
    keys = {path[1] for role, path in locations if role == "objective" and path[:1] == ("terms",) and len(path) > 1}
    origins = _family_origins(read_payload(StoredObjectiveDocument, objective).terms, keys) if objective is not None and keys else {}
    placed = []
    for problem, (role, path) in zip(problems, locations, strict=True):
        if isinstance(problem, ValidationTrialProblem) and authored_task is not None:
            rule = authored_task.validation_trials.get(path[1])
            if rule is not None and rule.over is not None:
                coordinates = family_coordinate_names(rule, problem.coordinates)
                problem = problem.model_copy(update={
                    "path": ("task", *path), "reason": family_reason(problem.expression_reason, coordinates),
                })
        key = origins.get(path[1]) if role == "objective" and path[:1] == ("terms",) and len(path) > 1 else None
        if key is not None:
            source, coordinates = key
            problem = problem.model_copy(update={
                "path": (role, path[0], source, *path[2:]), "reason": family_reason(problem.reason, coordinates),
            })
        placed.append(problem)
    return tuple(placed)


def _objective_family_problem(
    key: RunKey, error: FamilyProblem, slot: str, document_ids: Mapping[str, str], document_pointers: Mapping[str, str],
) -> ProjectDiagnostic:
    path = ".".join((slot, "terms", error.source_key, *error.path))
    document, document_path = _payload_document(path, document_ids, document_pointers)
    return ProjectDiagnostic(
        ResolutionCode.INVALID_PAYLOAD, path, family_reason(str(error), error.coordinates), key.step,
        row=key.row, variant=key.variant, document=document, document_path=document_path,
    )


def _trial_problems(
    problems: Iterable[Problem], model: ModelDocument | None, *, initial: bool = False, synthesis: bool = False,
) -> tuple[RunProblem, ...]:
    """Each Problem pairing a row's trial documents with ``model``, at its path in the request, or for an Evaluate of an
    initial Model in its definition's ``inputs``."""
    placed = []
    for problem in problems:
        role, parts = _trial_place(problem)
        if role == "task":
            parts = authored_task_link_path(parts)
        if role in {"set_fields", "method"}:
            slot = (role,)
        elif initial:
            slot = ("inputs", "subject" if role == "model" else "task" if role == "python_task" else role)
        elif synthesis:
            slot = ("task" if role == "python_task" else role,)
        else:
            slot = ("trial_documents", role)
        start = (
            task_start(model, problem.model_address)
            if model is not None and problem.model_address is not None and role == "task" and parts[:1] == ("links",)
            else None
        )
        placed.append(RunProblem(
            _expression_refusal(problem, pointer((*slot, *parts))), problem.model_address, problem.variable, start=start,
        ))
    return tuple(placed)


def _set_placement(problem: Problem, origins: SetOrigins | None) -> str | None:
    role, path = _trial_place(problem)
    if role == "task" and origins and len(path) > 1 and (place := origins.get((path[0], path[1]))):
        return pointer(place)
    return None


def _set_problems(problems: Iterable[RunProblem], origins: SetOrigins) -> tuple[RunProblem, ...]:
    """Report Problems of the Task members Sets in trials generate where they were authored: a selection on the Set's
    condition, an entry's link on that entry."""
    if not origins:
        return tuple(problems)
    placed = []
    reported = set()
    for problem in problems:
        parts = json_pointer_parts(problem.path) if problem.path.startswith("/") else ()
        place = None
        if len(parts) > 3 and parts[:2] == ("trial_documents", "task"):
            member = ModelAddress.from_authored_text(parts[3]).to_text() if parts[2] == "links" else parts[3]
            place = origins.get((parts[2], member))
        if place is None:
            placed.append(problem)
        elif place not in reported:
            placed.append(problem.moved(pointer(place)))
            reported.add(place)
    return tuple(placed)


def _owner_graph_path(path: tuple[str, ...]) -> tuple[str, ...]:
    return ("graph", *(token for name in path[:-1] for token in ("subgraphs", name)), "nodes", path[-1])


def _checkpoint_fit_problem(
    source: _TrainedSource, preparation: _TrainPreparation, spec: DocumentTrainingRequestSpec,
    components: ComponentRegistry,
) -> RunProblem | None:
    from feedbax.compiler.checkpoint_fit import Misfit, checkpoint_transfer
    from feedbax.contracts.model_occurrence import graph_leaf_specs
    from feedbax.contracts.model_values import component_model_facts

    if source.replicates != spec.training_config.replicates:
        return RunProblem(refusal_codes.CheckpointReplicatesDiffer(
            replicates=source.replicates, at=_at("/training_config/replicates"),
        ))
    continuation = spec.continuation
    preserve = continuation is not None and continuation.state == "preserve"
    if preserve and source.method != spec.method:
        return RunProblem(refusal_codes.CheckpointMethodNeeded(method=source.method, at=_at("/method")))
    misfit = checkpoint_transfer(source.graph, preparation.graph, components)
    if not isinstance(misfit, Misfit):
        nodes = dict(graph_leaf_specs(preparation.graph))
        if preserve and (misfit.fresh or any(
            (facts := component_model_facts(nodes[path], components)) is not None
            and not facts.is_fixed_configuration(nodes[path])
            and any(value.kind == "parameter" for value in facts.values)
            for path in misfit.added
        )):
            return RunProblem(refusal_codes.CheckpointStateMismatch(at=_at("/checkpoint_initialization/state")))
        return None
    if not misfit.path:
        return RunProblem(refusal_codes.CheckpointMisfit(detail=misfit.reason, at=_at("/trial_documents/model")))
    graph_path = _owner_graph_path(misfit.path)
    address = preparation.lowered.source_address(pointer(graph_path))
    path = ("trial_documents", "model", *address.stored_path()) if address is not None else graph_path
    return RunProblem(refusal_codes.CheckpointMisfit(detail=misfit.reason, at=_at(pointer(path))), address)


class _PayloadProblems(Exception):
    """Problems at dotted payload paths found while lowering a row."""

    def __init__(self, problems: tuple[tuple[str, str], ...], *, missing_key: str | None = None):
        super().__init__(problems)
        self.problems = problems
        self.missing_key = missing_key
        """The declaration key no registered declaration provides, when that is the one problem."""

    @classmethod
    def unknown(cls, path: str, error: UnknownDeclaration) -> _PayloadProblems:
        return cls(((path, str(error.args[0])),), missing_key=error.key)


def _place_trial(
    documents: TrialDocuments, placed: tuple[ModelDocument, TaskDocument] | None,
) -> TrialDocuments:
    if placed is None or placed == (documents.model, documents.task):
        return documents
    assert documents.task is not None
    model, task = placed
    return documents.model_copy(update={
        "model": model, "task": task,
        "unplaced": UnplacedTrialDocuments(model=documents.model, task=documents.task),
    })


def _synthesis_request(
    payload: Payload, methods: SynthesisMethodRegistry, python_tasks: PythonTaskRegistry,
    *, components: ComponentRegistry, placed: tuple[ModelDocument, TaskDocument] | None = None,
) -> SynthesisRequestSpec:
    from feedbax.tasks.registry import resolve_python_task_instance

    authored = SynthesisStepPayload.model_validate(payload)
    if isinstance(authored.model, DocumentReference):
        raise _PayloadProblems((("model", "Choose a Model document."),))
    if isinstance(authored.objective, DocumentReference):
        raise _PayloadProblems((("objective", "Choose an Objective document."),))
    authored_task = authored.task
    if isinstance(authored_task, DocumentReference):
        raise _PayloadProblems((("task", "Choose a Task document."),))
    model, objective = authored.model.lower(components), authored.objective.lower()
    if isinstance(authored_task, PythonTaskSelection):
        resolved = resolve_python_task_instance(authored_task, python_tasks)
        if isinstance(resolved, tuple):
            raise _PayloadProblems(tuple(("task", problem.reason) for problem in resolved))
        documents = TrialDocuments(
            model=model, task=None, python_task=resolved.selection(), objective=objective,
            input_bindings=authored.input_bindings,
        )
    else:
        documents = TrialDocuments(
            model=model, task=authored_task.lower(), objective=objective, input_bindings=authored.input_bindings,
        )
    try:
        method = methods.resolve(authored.method)
    except UnknownDeclaration as error:
        raise _PayloadProblems.unknown("method", error) from error
    try:
        settings = method.declaration.settings_model.model_validate(authored.settings).model_dump(mode="json")
    except ValidationError as error:
        raise _PayloadProblems(tuple(
            (".".join(("settings", *settings_error_path(method.declaration.settings_model, failure.loc))), failure.message)
            for failure in validation_failures(error)
        )) from error
    return SynthesisRequestSpec(
        trial_documents=_place_trial(documents, placed), method=method.key, settings=settings, target=authored.target,
    )


def _unregistered_component(payload: Payload, components: ComponentRegistry) -> _Unregistered | None:
    """The first leaf component of the row's Model that no package registers."""
    slot = trial_model_path(payload)
    model = payload.get(slot[0])
    if len(slot) == 2:
        model = model.get(slot[1]) if isinstance(model, dict) else None
    return _unregistered_leaf(model, slot, components)


@dataclass(frozen=True)
class _Unregistered:
    """A leaf component no package registers: its dotted payload path, its member of the Model, and its type."""

    path: str
    address: ModelAddress
    type_key: str


def _unregistered_leaf(model: object, slot: tuple[str, ...], components: ComponentRegistry) -> _Unregistered | None:
    """The first leaf component of ``model``, at ``slot`` of the payload, that no package registers."""

    def walk(owner: object, at: tuple[str, ...]) -> _Unregistered | None:
        interior = owner.get("interior") if isinstance(owner, dict) else None
        members = interior.get("components") if isinstance(interior, dict) else None
        for name, component in (members.items() if isinstance(members, dict) else ()):
            here = (*at, "interior", "components", name)
            if not isinstance(component, dict):
                continue
            if component.get("kind") == "leaf":
                if isinstance(type_key := component.get("type"), str) and components.get(type_key) is None:
                    return _Unregistered(".".join(here), ModelAddress.at_stored_path(here[len(slot):]), type_key)
            elif (found := walk(component, here)) is not None:
                return found
        return None

    return walk(model, slot)


def _encode_row(
    key: RunKey,
    kind: StepKind,
    payload: Payload,
    inputs: Mapping[str, PlannedInput],
    encode: Callable[[RequestSpec, RequestInputs, Mapping[str, VariationEdits]], EncodedRequest],
    read_rollout: Callable[[JsonValue], RolloutParameters],
    prepare_trial: Callable[..., _TrainPreparation | tuple[Problem, ...]],
    document_ids: Mapping[str, str],
    python_tasks: PythonTaskRegistry,
    training_methods: TrainingMethodRegistry,
    components: ComponentRegistry,
    synthesis_methods: SynthesisMethodRegistry,
    model_source: _ModelSource | None = None,
    prepared_train: _PreparedTrainRow | None = None,
    remember_train: Callable[[_PreparedTrainRow], None] | None = None,
    document_pointers: Mapping[str, str] = MappingProxyType({}),
    checkpoint_source: _TrainedSource | None = None,
    placed: tuple[ModelDocument, TaskDocument] | None = None,
    printed_names: ReportPrintedNames | None = None,
    repeated: Mapping[str, tuple[PlannedInput, ...]] = MappingProxyType({}),
    repeat_names: Mapping[str, Mapping[str, str]] = MappingProxyType({}),
) -> _LoweredRow:
    if STEP_KINDS[kind].produces_model and (
        unregistered := _unregistered_component(payload, components)
    ) is not None:
        place = f"payload.{unregistered.path}"
        document, document_path = _payload_document(place, document_ids, document_pointers)
        return _LoweredRow(None, (ProjectDiagnostic(
            ResolutionCode.INVALID_PAYLOAD, place, missing_declaration("component", unregistered.type_key), key.step,
            row=key.row, variant=key.variant, document=document, document_path=document_path,
            model_address=unregistered.address, missing_key=unregistered.type_key,
        ),))
    checkpoint_problem = None
    metric_names = frozenset()
    guard_scope = None
    pairing_problems: tuple[RunProblem, ...] = ()
    preparation: _TrainPreparation | None = None
    unresolved_task: tuple[Problem, ...] = ()
    early_prepared: _TrainPreparation | tuple[Problem, ...] | None = None
    stored_trial = payload.get("trial_documents")
    input_driver = None
    if prepared_train is not None:
        payload = payload | {"trial_documents": prepared_train.documents}
        preparation = prepared_train.preparation
        checkpoint_problem = preparation.checkpoint_problem
        model_source = prepared_train.model
    elif kind == "train":
        from feedbax.tasks.registry import resolve_python_task_instance
        try:
            authored = lower_stored_trial_documents(stored_trial, components=components)
            if model_source is not None and authored.task is not None:
                assert isinstance(stored_trial, dict)
                stored_task = read_payload(StoredTaskDocument, stored_trial["task"])
                model_source = replace(model_source, stored_task=stored_task)
            authored = _place_trial(authored, placed)
            if authored.python_task is not None:
                resolved = resolve_python_task_instance(authored.python_task, python_tasks)
                if isinstance(resolved, tuple):
                    unresolved_task = resolved
                else:
                    authored = authored.model_copy(update={"python_task": resolved.selection()})
            payload = payload | {"trial_documents": authored}
            method_key = payload.get("method")
            registered_method = None
            if isinstance(method_key, str):
                try:
                    registered_method = training_methods.resolve(method_key)
                except UnknownDeclaration:
                    registered_method = None  # The request validation below reports the missing method.
            if registered_method is None or not registered_method.driven_inputs:
                early_prepared = unresolved_task or prepare_trial(authored)
        except StoredTaskDraftError as error:
            return _LoweredRow(None, (_task_draft_problem(
                key, error, EVALUATION_TASK, document_ids, document_pointers,
            ),))
        except FamilyProblem as error:
            return _LoweredRow(None, (_objective_family_problem(
                key, error, "payload.trial_documents.objective", document_ids, document_pointers,
            ),))
        except TrialSlotsInvalid as error:
            return _LoweredRow(None, (
                *(ProjectDiagnostic(
                    ResolutionCode.MISSING_DOCUMENT, f"payload.trial_documents.{role}", missing_slot_detail(role),
                    key.step, row=key.row, variant=key.variant,
                ) for role in error.missing),
                *(ProjectDiagnostic(
                    ResolutionCode.INVALID_PAYLOAD, failure.path("payload", "trial_documents"), failure.message,
                    key.step, row=key.row, variant=key.variant,
                ) for failure in error.failures),
            ))
        except ValueError as error:
            return _LoweredRow(None, (ProjectDiagnostic(
                ResolutionCode.INVALID_PAYLOAD, "payload.trial_documents", diagnostic_detail(error), key.step,
                row=key.row, variant=key.variant,
            ),))
    missing_key = None
    try:
        if kind == "report":
            document = ReportDocument.model_validate(payload)
            expected = document.product_roles
            invalid = [
                (ResolutionCode.INVALID_PAYLOAD, "payload.blocks", "The report has no blocks."),
            ] if not document.blocks else []
            bound = {**{role: (binding,) for role, binding in inputs.items()}, **repeated}
            invalid += [
                (ResolutionCode.BAD_REFERENCE, f"inputs.{role}", f"required {expected[role]} input is missing")
                for role in sorted(expected.keys() - bound.keys())
            ] + [
                (ResolutionCode.BAD_REFERENCE, f"inputs.{role}", "unknown Report view role")
                for role in sorted(bound.keys() - expected.keys())
            ] + [
                (ResolutionCode.BAD_REFERENCE, f"payload.blocks.{index}.{role}", f"Choose a {role} for this block.")
                for index, block in enumerate(document.blocks)
                if isinstance(block, (ReportFigure, ReportTable))
                and (role := "figure" if isinstance(block, ReportFigure) else "table")
                and any(
                    isinstance(reference := binding.member.reference, ProductRef) and reference.role != role
                    for binding in bound.get(getattr(block, role), ())
                )
            ]
            if invalid:
                return _LoweredRow(
                    None,
                    tuple(ProjectDiagnostic(
                        code, path, detail, key.step, row=key.row, variant=key.variant,
                    ) for code, path, detail in invalid),
                )
            spec = ReportRequestSpec(
                document=document, printed_names=printed_names or {},
                repeat_names={role: dict(names) for role, names in repeat_names.items()},
            )
        elif kind == "synthesize":
            spec = _synthesis_request(
                payload, synthesis_methods, python_tasks, components=components, placed=placed,
            )
            documents = spec.trial_documents
            prepared = prepare_trial(documents)
            evaluation = prepared.evaluation if isinstance(prepared, _TrainPreparation) else None
            product_model = documents.product_documents().model
            authored = model_source or _ModelSource(document_ids.get("payload.model"), product_model)
            model_source = replace(
                authored,
                evaluation_problem=evaluation if isinstance(evaluation, ProjectDiagnostic) else None,
                evaluation_graph=evaluation if isinstance(evaluation, GraphSpec) else None,
                evaluation_trial=prepared.trial if isinstance(prepared, _TrainPreparation) else None,
                unpaired=isinstance(prepared, tuple),
                stored_task=(read_payload(StoredTaskDocument, payload["task"]) if documents.task is not None else None),
            )
            if isinstance(prepared, tuple):
                problems = _authored_family_problems(
                    prepared, task=payload.get("task"), objective=payload.get("objective"),
                )
                pairing_problems = _trial_problems(problems, documents.model, synthesis=True)
            else:
                if (problem := prepared.checkpoint_problem) is not None:
                    checkpoint_problem = problem.moved(problem.path.removeprefix("/trial_documents"))
        else:
            spec = request_identity.REQUEST_KINDS[kind].spec_type.model_validate(payload)
        if isinstance(spec, DocumentTrainingRequestSpec):
            if (spec.checkpoint_initialization is None) != ("checkpoint" not in inputs):
                raise ValueError("/inputs/checkpoint: a predecessor and initialization policy must be declared together")
            if (
                (start := inputs.get("checkpoint")) is not None
                and isinstance(reference := start.member.reference, ContentRef)
                and reference.media_type == IMPORTED_MODEL_MEDIA_TYPE
                and spec.checkpoint_initialization != "initialize_from"
            ):
                raise ValueError("/inputs/checkpoint: a Loaded Model supports only initialize_from.")
            if (start := inputs.get("checkpoint")) is not None and is_synthesized_model_product(start.member.reference):
                if spec.checkpoint_initialization != "initialize_from":
                    raise ValueError("/inputs/checkpoint: a Synthesize model supports only initialize_from.")
                if spec.training_config.replicates != 1:
                    raise ValueError("/training_config/replicates: A Synthesize model contains one replica.")
            try:
                training_methods.resolve(spec.method)
            except UnknownDeclaration as error:
                raise _PayloadProblems.unknown("method", error) from error
            try:
                spec, method, settings = normalize_train_method(spec, training_methods)
                metric_names = method.metric_names
                guard_scope = method, spec
            except ValidationError as error:
                model = training_methods.resolve(spec.method).settings_model
                raise _PayloadProblems(tuple(
                    (".".join(("settings", *settings_error_path(model, failure.loc))), failure.message)
                    for failure in validation_failures(error)
                )) from error
            try:
                input_driver = method.input_driver(settings)
            except ValueError as error:
                raise _PayloadProblems((("method", diagnostic_detail(error)),)) from error
            if prepared_train is None or prepared_train.input_driver != input_driver:
                assert model_source is not None and isinstance(stored_trial, dict)
                documents = spec.trial_documents
                prepared = early_prepared or unresolved_task or prepare_trial(documents, input_driver=input_driver)
                if isinstance(prepared, tuple):
                    problems = _authored_family_problems(
                        prepared, task=stored_trial.get("task"), objective=stored_trial.get("objective"),
                        )
                    pairing_problems = _trial_problems(problems, documents.model)
                    preparation = None
                    checkpoint_problem = None
                    model_source = replace(model_source, unpaired=True, evaluation_graph=None, evaluation_problem=None)
                else:
                    preparation = prepared
                    checkpoint_problem = prepared.checkpoint_problem
                    evaluation = prepared.evaluation
                    model_source = replace(
                        model_source,
                        evaluation_graph=evaluation if isinstance(evaluation, GraphSpec) else None,
                        evaluation_trial=prepared.trial,
                        evaluation_problem=replace(evaluation, document=model_source.document)
                        if isinstance(evaluation, ProjectDiagnostic) else None,
                    )
        params_from: dict[str, VariationEdits] = {}
        if isinstance(spec, EvaluationRequestSpec) and spec.evaluation_type == ROLLOUT_TYPE and "trial_set" in spec.params:
            settings = read_rollout(spec.params)
            params_from["variation"] = settings.variation

            def patch_value(edit: OverridePatch) -> Payload:
                # A removal states its path and its operation, and no value.
                return edit.encoded(stated=edit.op == "remove")

            variation = (
                {name: patch_value(edit) for name, edit in settings.variation.items()}
                if isinstance(settings.variation, dict) else [patch_value(edit) for edit in settings.variation]
            )
            params = spec.params | {"trial_policy": settings.trial_policy, "variation": variation}
            if not settings.input_bindings:
                params.pop("input_bindings", None)
            spec = spec.model_copy(update={"params": freeze_json(params)})
        if isinstance(spec, (DocumentTrainingRequestSpec, SynthesisRequestSpec)):
            from feedbax.compiler.model_document import complete_model_fields

            documents = spec.trial_documents
            registry = components
            model = complete_model_fields(documents.model, registry)
            task = documents.task.with_paired_epoch_steps(model.step_seconds) if documents.task is not None else None
            documents = documents.model_copy(update={"model": model, "task": task})
            if (unplaced := documents.unplaced) is not None:
                product_model = complete_model_fields(unplaced.model, registry)
                documents = documents.model_copy(update={"unplaced": UnplacedTrialDocuments(
                    model=product_model, task=unplaced.task.with_paired_epoch_steps(product_model.step_seconds),
                )})
            spec = spec.model_copy(update={"trial_documents": documents})
        stated, numbers = stated_inputs(
            kind, {**{role: (binding,) for role, binding in inputs.items()}, **repeated},
        )
        encoded = encode(spec, stated, params_from)
    except ValidationError as error:
        problems = tuple((failure.path(), failure.message) for failure in validation_failures(error))
    except _PayloadProblems as error:
        problems = error.problems
        missing_key = error.missing_key
    except StoredTaskDraftError as error:
        return _LoweredRow(None, (_task_draft_problem(
            key, error, "payload.task", document_ids, document_pointers,
        ),))
    except FamilyProblem as error:
        return _LoweredRow(None, (_objective_family_problem(
            key, error, "payload.objective", document_ids, document_pointers,
        ),))
    except ValueError as error:
        problems = (("", str(error)),)
    else:
        if remember_train is not None and preparation is not None:
            assert isinstance(spec, DocumentTrainingRequestSpec) and model_source is not None
            remember_train(_PreparedTrainRow(spec.trial_documents, preparation, model_source, input_driver))
        if isinstance(spec, DocumentTrainingRequestSpec) and preparation is not None:
            assert model_source is not None
            model_source = replace(model_source, trained=_TrainedSource(
                preparation.graph, spec.method, spec.training_config.replicates,
            ))
            if checkpoint_problem is None and checkpoint_source is not None:
                checkpoint_problem = _checkpoint_fit_problem(checkpoint_source, preparation, spec, components)
        documents = spec.trial_documents if isinstance(spec, (DocumentTrainingRequestSpec, SynthesisRequestSpec)) else None
        if pairing_problems:
            refusals = pairing_problems
        elif documents is not None and not documents.model.interior.components:
            refusals = (RunProblem(refusal_codes.ModelHasNoComponents(at=_at("/trial_documents/model/interior/components"))),)
        elif documents is not None and not any(term.enabled for term in documents.objective.terms):
            refusals = (RunProblem(refusal_codes.ObjectiveHasNoEnabledTerms(at=_at("/trial_documents/objective/terms"))),)
        elif isinstance(spec, EvaluationRequestSpec):
            from feedbax.contracts.rollout_request import check_rollout_request

            try:
                check_rollout_request(
                    spec, {role: (binding.request_member,) for role, binding in inputs.items()}, read=read_rollout,
                )
            except CannotRun as error:
                refusals = (RunProblem(refusal_codes.CannotRunRequest(detail=error.reason, at=_at(error.path))),)
            else:
                refusals = ()
        else:
            refusals = (checkpoint_problem,) if checkpoint_problem is not None else ()
        return _LoweredRow(
            encoded, (), problems=refusals, numbers=numbers,
            model_source=model_source, encoded_spec=spec if STEP_KINDS[kind].produces_model else None,
            metric_names=metric_names, guard_scope=guard_scope,
        )
    return _LoweredRow(
        None,
        tuple(
            ProjectDiagnostic(
                ResolutionCode.INVALID_PAYLOAD, place, message, key.step, row=key.row, variant=key.variant,
                document=document, document_path=document_path, missing_key=missing_key,
            )
            for path, message in problems
            for place in (f"payload.{path}" if path else "payload",)
            for document, document_path in (_payload_document(place, document_ids, document_pointers),)
        ),
    )


def _payload_document(
    path: str, document_ids: Mapping[str, str], document_pointers: Mapping[str, str],
) -> tuple[str | None, str | None]:
    """Name the document that supplies the value at ``path`` and the pointer to it in that document's payload."""
    parts = tuple(path.split("."))
    for length in range(len(parts), 1, -1):
        slot = ".".join(parts[:length])
        if (document := document_ids.get(slot)) is not None:
            return document, pointer((*json_pointer_parts(document_pointers.get(slot)), *parts[length:]))
    return None, None


def _task_draft_problem(
    key: RunKey, error: StoredTaskDraftError, slot: str, document_ids: Mapping[str, str],
    document_pointers: Mapping[str, str] = MappingProxyType({}),
) -> ProjectDiagnostic:
    path = ".".join((slot, *error.path))
    document, document_path = _payload_document(path, document_ids, document_pointers)
    return ProjectDiagnostic(
        ResolutionCode.INVALID_PAYLOAD, path, str(error), key.step, row=key.row, variant=key.variant,
        document=document, document_path=document_path,
    )


@dataclass(frozen=True)
class _ExpandedSweep:
    rows: tuple[ExpandedRow, ...] | ProjectDiagnostic
    exceptions: dict[str, tuple[str, ...]] = field(default_factory=dict)
    axis_titles: dict[str, str] = field(default_factory=dict)
    exception_field_labels: dict[str, str] = field(default_factory=dict)
    base_runs: tuple[tuple[str, Mapping[str, SweepCoordinate]], ...] | None = None


class EarlierGroups(dict[tuple[str, str], _StepWork]):
    """The work each step's compile starts from. A step with none here is asked of ``load`` once, which gives None when
    it has none either."""

    def __init__(
        self, load: Callable[[tuple[str, str]], _StepWork | None],
        groups: Mapping[tuple[str, str], _StepWork] = MappingProxyType({}),
    ) -> None:
        super().__init__(groups)
        self.load = load

    def get(self, at: tuple[str, str], default: object = None) -> _StepWork:  # type: ignore[override]
        if at not in self:
            self[at] = self.load(at) or _StepWork()
        return self[at]


@dataclass
class _PlanWork:
    groups: dict[tuple[str, str], _StepWork] = field(default_factory=dict)
    """Each step's work entries."""
    open: set[tuple[str, str]] = field(default_factory=set)
    """The steps whose groups their compile may still write: every other group is finished, and shared by copies."""
    inline_origins: OrderedDict[ValueSource, tuple[str, Any]] = field(default_factory=OrderedDict)
    request_documents: RequestDocumentMemo = field(default_factory=RequestDocumentMemo)
    shared: WeakValueDictionary[Hashable, _SharedEntry] = field(default_factory=WeakValueDictionary)
    """The work that rows share, by its key (`_Compiler.share`): one table for this work and all that starts from it. An
    entry lasts while a step's group that used it does."""

    def group(self, at: tuple[str, str]) -> _StepWork:
        """The group of ``at``, which its compile writes: a new one if ``at`` has none."""
        group = self.groups.get(at)
        if group is None:
            group = self.groups[at] = _StepWork()
            self.open.add(at)
        return group

    def finish(self, at: tuple[str, str]) -> None:
        """Mark the group of compiled step ``at`` finished: nothing writes it after."""
        self.group(at)
        self.open.discard(at)

    def copy(self) -> _PlanWork:
        """The work so far, in containers the compile that goes on writing this work does not change: finished groups
        are shared."""
        groups = dict(self.groups)
        for at in self.open:
            groups[at] = groups[at].copy()
        return _PlanWork(
            groups, set(self.open), OrderedDict(self.inline_origins), self.request_documents.fork(),
            self.shared,
        )


type StoreRead = tuple[str, Hashable]
"""A Store reader's read: the reader's field in `BaseReaders` and what it was asked."""
type PlanRead = FileRead | StoreRead
"""What a compile read from outside the project's documents."""


class AuthoredRead(NamedTuple):
    """A read of one of a variant's documents or step files, or of all of them as `EVERY`, made through the project
    the compiler resolves from. A Store read is a plain pair; this is a triple."""

    variant: str
    kind: AuthoredKind
    name: str


@dataclass(frozen=True)
class HoldingRead:
    """The question which Analyze card of a variant holds ``element``: ``card`` when it does, else the one that does
    (`ElementHolders.card_of`). What answers it is read for the answer alone, so a change that leaves the answer as it
    was changes nothing for the step that asked."""

    variant: str
    card: str | None
    element: str


type _FrameRead = PlanRead | AuthoredRead | HoldingRead
type _Observed = FileObservation | tuple[type[Exception], str] | object
"""What a read gave: a file's observation, a Store reader's value, its failure, or the card that holds an element."""


class _PlanReads:
    """What a compile reads through its input readers and its variants' documents and steps, recorded on the work
    that read it.

    Every read is recorded in each open frame, innermost to outermost: the entries being computed and the step being
    compiled. A read made with no frame open must be one the finished step's part names, as `named` states; a
    document or step read with neither a frame open nor a finished step's part named is the compiler's own, between
    steps, and is not recorded. A recorded read is verified by reading it again, each once per compile: a file by its
    present observation, a Store reader by its value, a document or step by its digest, the card that holds an element by
    its name. A reader of `PINNED_READERS`
    is recorded only when it fails, with the asset files a success would recover from."""

    def __init__(self, readers: BaseReaders, holding: Callable[[HoldingRead], str | AddressProblem]) -> None:
        self.files = readers.files
        self._holding = holding
        self._readers = readers.inputs()
        self.frames: list[dict[_FrameRead, _Observed]] = []
        self.expected: PartReads | None = None
        """The reads of the finished step that `named` is open for, which every read made outside a frame must be."""
        self.expected_variant: str | None = None
        self.inputs: Mapping[str, _AuthoredInputs] = MappingProxyType({})
        """Each variant's project as authored, by whose digests a document or step read is verified."""
        self.recorded = False
        """Whether the compile's readers record what they read."""
        self._observed: dict[_FrameRead, _Observed] = {}
        self._located: dict[str, FileRead] = {}

    def recording(self, readers: BaseReaders) -> BaseReaders:
        """``readers`` with each input reader recording what it reads."""
        if self._readers.keys() & (FILE_READERS | PINNED_READERS) and self.files is None:
            raise AssertionError("A compile that keeps its work reads files only through readers that name them.")
        self.recorded = True
        return replace(readers, **{
            kind: partial(self._read_file if kind in FILE_READERS else self._read_store, kind, reader)
            for kind, reader in self._readers.items()
        })

    @contextmanager
    def frame(self) -> Iterator[dict[_FrameRead, _Observed]]:
        """A frame that every read made while it is open is recorded in."""
        frame: dict[_FrameRead, _Observed] = {}
        self.frames.append(frame)
        try:
            yield frame
        finally:
            self.frames.pop()

    @contextmanager
    def _within(
        self, frames: list[dict[_FrameRead, _Observed]], expected: PartReads | None, variant: str | None,
    ) -> Iterator[None]:
        held = self.frames, self.expected, self.expected_variant
        self.frames, self.expected, self.expected_variant = frames, expected, variant
        try:
            yield
        finally:
            self.frames, self.expected, self.expected_variant = held

    @contextmanager
    def named(self, variant: str, reads: PartReads) -> Iterator[None]:
        """Reads made for a finished step of ``variant``, each of which its part's ``reads`` must name, and none
        recorded in a frame open for another step."""
        with self._within([], reads, variant):
            yield

    @contextmanager
    def apart(self) -> Iterator[dict[_FrameRead, _Observed]]:
        """A frame whose reads no open frame records: what is computed in it is itself what a step reads."""
        frame: dict[_FrameRead, _Observed] = {}
        with self._within([frame], None, None):
            yield frame

    def record(self, reads: Iterable[tuple[_FrameRead, _Observed]]) -> None:
        """Record ``reads`` in every open frame, as work that made them is used."""
        for read, observed in reads:
            for frame in self.frames:
                frame[read] = observed

    def same(self, reads: Iterable[tuple[_FrameRead, _Observed]]) -> bool:
        """Whether each of ``reads`` gives what it gave when it was recorded."""
        return all(self.now(read) == observed for read, observed in reads)

    def holding(self, read: HoldingRead) -> str | AddressProblem:
        """The answer to ``read``, recorded in every open frame; with none open, refused when a finished step's part
        does not name it."""
        if not self.frames and (expected := self.expected) is not None and read not in expected.holdings:
            raise AssertionError(f"{read!r} was asked for a finished step whose record does not name it.")
        answer = cast("str | AddressProblem", self.now(read))
        self.record(((read, answer),))
        return answer

    def authored(self, read: AuthoredRead) -> None:
        """Record ``read`` in every open frame; with none open, refuse it when a finished step's part does not name
        it."""
        if self.frames:
            observed = self.inputs[read.variant].stamp(read.kind, read.name)
            for frame in self.frames:
                frame[read] = observed
        elif (expected := self.expected) is not None and (
            read.variant != self.expected_variant or (read.kind, read.name) not in expected.authored
        ):
            raise AssertionError(f"{read!r} was read for a finished step whose record does not name it.")

    def now(self, read: _FrameRead) -> _Observed:
        """What ``read`` gives in this compile."""
        if read not in self._observed:
            if isinstance(read, HoldingRead):
                self._observed[read] = self._holding(read)
            elif isinstance(read, AuthoredRead):
                inputs = self.inputs.get(read.variant)
                self._observed[read] = None if inputs is None else inputs.stamp(read.kind, read.name)
            elif isinstance(read, tuple):
                kind, key = read
                try:
                    self._observed[read] = self._readers[kind](key)
                except (OSError, ValueError) as error:
                    self._observed[read] = type(error), str(error)
            else:
                assert self.files is not None
                self._observed[read] = self.files.observe(read)
        return self._observed[read]

    def _made(self, read: PlanRead, observed: _Observed) -> None:
        if not self.frames and (
            (expected := self.expected) is None
            or read not in (expected.store if isinstance(read, tuple) else expected.files)
        ):
            raise AssertionError(f"{read!r} was read outside every step, and no step's record holds it.")
        self._observed.setdefault(read, observed)
        self.record(((read, observed),))

    def _file(self, name: str) -> FileRead:
        assert self.files is not None
        if (file := self._located.get(name)) is None:
            file = self._located[name] = self.files.locate(name)
        return file

    def _read_file(self, kind: str, reader: Callable[[str], bytes | None], name: str) -> bytes | None:
        assert self.files is not None
        file = self._file(name)
        try:
            value = reader(name)
        except (OSError, ValueError):
            observed = self.files.observe(file)
            self._made(file, observed if isinstance(observed, FileFailure) else FileFailure.UNREADABLE)
            raise
        self._made(file, FileFailure.ABSENT if value is None else sha256_bytes(value))
        return value

    def _read_store(self, kind: str, reader: Callable[[Hashable], object], key: Hashable) -> object:
        read = kind, key
        try:
            value = reader(key)
        except (OSError, ValueError) as error:
            self._made(read, (type(error), str(error)))
            if kind in PINNED_READERS:
                assert self.files is not None
                for name in cast(LoadedModelRead, key).assets:
                    file = self._file(name)
                    self._made(file, self.files.observe(file))
            raise
        if kind not in PINNED_READERS:
            self._made(read, value)
        return value


def compiler_authority(registries: ApplicationRegistryBundle) -> tuple[object, ...]:
    """Identify the compiler code and registries whose output a memoized plan depends on."""
    return (
        compose_step, StepTemplate.resolve, expand_sweep, source_shape, tuple(STEP_KINDS.items()),
        request_identity.request_codec_authority(), registries,
    )


class _Added[V](dict[str, V]):
    """What one step's compile added to a `_SessionMap`, which holds each entry at least as long as this lives."""

    keys_added: list[str]


class _SessionMap[V](dict[str, V]):
    """A map by content that a session's compiles share. An entry ends with the last step output that holds it.

    Only the session's compile thread changes it. An output can end on any thread, so it only queues its keys, and
    they are removed when the next step starts."""

    def __init__(self) -> None:
        super().__init__()
        self._outputs: Counter[str] = Counter()
        self._ended: deque[list[str]] = deque()

    def step_output(self) -> _Added[V]:
        """The entries of a step that starts to compile."""
        while self._ended:
            for key in self._ended.popleft():
                self._outputs[key] -= 1
                if not self._outputs[key]:
                    del self._outputs[key]
                    del self[key]
        added = _Added[V]()
        added.keys_added = []
        finalize(added, self._ended.append, added.keys_added)
        return added

    def add(self, key: str, value: V, output: _Added[V]) -> None:
        if key not in output:
            output.keys_added.append(key)
            self._outputs[key] += 1
        output[key] = self[key] = value


@dataclass
class _StepOutput:
    """What one step's compile has added, the steps it compiles meanwhile excepted."""

    requests: _Added[bytes] = field(default_factory=_Added)
    documents: _Added[bytes] = field(default_factory=_Added)
    diagnostics: list[ProjectDiagnostic] = field(default_factory=list)
    sources: set[tuple[str, str]] = field(default_factory=set)
    """The steps whose rows its selections read, whether or not they selected any."""


class _Recorded[V](MutableMapping[str, V]):
    """A compile session's mapping by content, shared by its compiles; each entry a step's compile sets is also
    recorded in that step's output, whether or not another step set it before."""

    def __init__(
        self, held: _SessionMap[V], outputs: list[_StepOutput], name: Literal["requests", "documents"],
    ) -> None:
        self.held = held
        self._outputs = outputs
        self._name = name

    def __getitem__(self, key: str) -> V:
        return self.held[key]

    def __contains__(self, key: object) -> bool:
        return key in self.held

    def get(self, key: str, default: Any = None) -> Any:
        return self.held.get(key, default)

    def __setitem__(self, key: str, value: V) -> None:
        if len(self._outputs) == 1:
            if key not in self.held:
                raise AssertionError(f"Only a step's compile adds {self._name}.")
        else:
            self.held.add(key, value, getattr(self._outputs[-1], self._name))

    def __delitem__(self, key: str) -> None:
        raise AssertionError(f"A compile does not remove {self._name}.")

    def __iter__(self) -> Iterator[str]:
        return iter(self.held)

    def __len__(self) -> int:
        return len(self.held)

    def update(self, other: Mapping[str, V]) -> None:  # type: ignore[override]
        for key, value in other.items():
            self[key] = value


class _RecordedProblems(list[ProjectDiagnostic]):
    """A compile's Problems, each also recorded in the output of the step being compiled, or of none."""

    def __init__(self, outputs: list[_StepOutput]) -> None:
        super().__init__()
        self._outputs = outputs

    def append(self, problem: ProjectDiagnostic) -> None:
        super().append(problem)
        self._outputs[-1].diagnostics.append(problem)

    def extend(self, problems: Iterable[ProjectDiagnostic]) -> None:
        for problem in problems:
            self.append(problem)


@dataclass(eq=False)
class _StepRecord:
    """What one step's compile adds to the compiler that later steps' compiles read, carried with the step's part.

    Each field holds this step's entries of the compiler's index of that name, keyed by a row or a step of this step.
    It is written while the step compiles, and after that only by the memos of `_MEMOS`, each a function of this record:
    a step that reads nothing changed keeps its record, and every later compile reads it in place."""

    rows: dict[RunKey, PlannedRow] = field(default_factory=dict)
    runs: dict[tuple[str, str], tuple[_CompiledRun, ...]] = field(default_factory=dict)
    steps: dict[tuple[str, str], PlannedStep] = field(default_factory=dict)
    expanded: dict[RunKey, ExpandedRow] = field(default_factory=dict)
    """Each planned row's expanded sweep row, its followed values resolved, which a follower composes."""
    model_sources: dict[RunKey, _ModelSource] = field(default_factory=dict)
    definition_rows: dict[RunKey, _DefinitionInputs] = field(default_factory=dict)
    waiting: dict[RunKey, RunKey] = field(default_factory=dict)
    """Each row with a ``blocked_input``, and the producer it names."""
    excluded_checkpoint_rows: dict[RunKey, None] = field(default_factory=dict)
    swept_step_axes: dict[tuple[str, str], tuple[str, ...]] = field(default_factory=dict)
    exception_matches: dict[tuple[str, str], Mapping[str, tuple[str, ...]]] = field(default_factory=dict)
    subsets: dict[tuple[str, str, str], PlannedSubset] = field(default_factory=dict)
    terminal_sources: dict[RequestId, TerminalTrainSource] = field(default_factory=dict)
    """What the Store gave for each Train run the step's compile read, by its request; the step's recorded Store reads
    cover it."""
    analyze_sources: dict[RunKey, DatasetStepSource] = field(default_factory=dict)
    definitions: dict[RunKey, SelectedRunDefinition | None] = field(default_factory=dict)
    definition_templates: dict[tuple[str, str], StepComposition | ProjectDiagnostic] = field(default_factory=dict)
    followed_payloads: dict[RunKey, Payload | None] = field(default_factory=dict)
    """Each row's composed payload that something follows, composed once."""
    finished: bool = False


_MEMOS = frozenset({"analyze_sources", "definitions", "definition_templates", "followed_payloads"})
"""The indices written after their step has compiled: each entry is derived from the step's record alone."""


class _Records:
    """Each step's record that a compile reads: the records it carried, and those of the steps it compiles."""

    def __init__(self, carried: Mapping[tuple[str, str], _StepRecord] = MappingProxyType({})) -> None:
        self.of: dict[tuple[str, str], _StepRecord] = dict(carried)

    def written(self, at: tuple[str, str], index: str) -> _StepRecord:
        record = self.of.get(at)
        if record is None:
            record = self.of[at] = _StepRecord()
        elif record.finished and index not in _MEMOS:
            raise AssertionError(f"Step {at!r} is compiled; its {index} do not change.")
        return record


class _ByStep[K, V](MutableMapping[K, V]):
    """A compiler's index keyed by a step, or by a row or a subset of one: each entry is in its step's record."""

    __slots__ = ("_of", "_records", "_index", "_rows")

    def __init__(self, records: _Records, index: str, *, rows: bool) -> None:
        self._records = records
        self._of = records.of
        self._index = index
        self._rows = rows
        """Whether a key is a `RunKey`; else a tuple whose first two fields are its step's."""

    # Each method finds the record itself: these are the compiler's most frequent lookups.
    def __getitem__(self, key: Any) -> V:
        record = self._of.get((key.variant, key.step) if self._rows else (key[0], key[1]))
        if record is None:
            raise KeyError(key)
        return getattr(record, self._index)[key]

    def get(self, key: Any, default: Any = None) -> Any:
        record = self._of.get((key.variant, key.step) if self._rows else (key[0], key[1]))
        return getattr(record, self._index).get(key, default) if record is not None else default

    def __contains__(self, key: Any) -> bool:
        record = self._of.get((key.variant, key.step) if self._rows else (key[0], key[1]))
        return record is not None and key in getattr(record, self._index)

    def __setitem__(self, key: Any, value: V) -> None:
        at = (key.variant, key.step) if self._rows else (key[0], key[1])
        record = self._of.get(at)
        if record is None or record.finished:
            record = self._records.written(at, self._index)
        getattr(record, self._index)[key] = value

    def __delitem__(self, key: K) -> None:
        raise AssertionError(f"A compile does not remove its {self._index}.")

    def __iter__(self) -> Iterator[K]:
        raise AssertionError(f"The compiler's {self._index} are read by their step, not whole.")

    def __len__(self) -> int:
        raise AssertionError(f"The compiler's {self._index} are read by their step, not whole.")

    def add(self, key: K) -> None:
        """Hold ``key``, for an index that is a set."""
        self[key] = None  # type: ignore[assignment]


class _Terminals(MutableMapping[RequestId, TerminalTrainSource]):
    """What the Store gave for each Train run read, stored with the step whose compile read it, and found from the
    other steps by the session's index of read edges, or while that step still compiles."""

    def __init__(self, records: _Records, compiling: list[tuple[str, str]], edges: PlanEdges) -> None:
        self._records = records
        self._compiling = compiling
        self._edges = edges

    def __getitem__(self, request: RequestId) -> TerminalTrainSource:
        for at in (*reversed(self._compiling), *self._edges.terminals.get(request, ())):
            if (record := self._records.of.get(at)) is not None and (found := record.terminal_sources.get(request)) is not None:
                return found
        raise KeyError(request)

    def __setitem__(self, request: RequestId, terminal: TerminalTrainSource) -> None:
        self._records.written(self._compiling[-1], "terminal_sources").terminal_sources[request] = terminal

    def __delitem__(self, request: RequestId) -> None:
        raise AssertionError("A compile does not remove what the Store gave.")

    def __iter__(self) -> Iterator[RequestId]:
        raise AssertionError("What the Store gave is read by request, not whole.")

    def __len__(self) -> int:
        raise AssertionError("What the Store gave is read by request, not whole.")


@dataclass(eq=False)
class CompileShared:
    """What every compile of one session shares, whatever its revision: the maps keyed by content, whose entries are
    the same for any compile that makes them, and the index of read edges."""

    requests: _SessionMap[bytes] = field(default_factory=_SessionMap)
    documents: _SessionMap[bytes] = field(default_factory=_SessionMap)
    decoded_specs: WeakValueDictionary[RequestId, RequestSpec] = field(default_factory=WeakValueDictionary)
    """Each request's decoded form that a compile holds."""
    edges: PlanEdges = field(default_factory=PlanEdges)
    numbers: Iterator[int] = field(default_factory=count)
    """Numbers parts in the order they complete, across the session's compiles."""


class PackageProblems(Protocol):
    """How a compile reports the declarations of packages the process cannot use."""

    @property
    def failed(self) -> frozenset[str]:
        """The packages the environment declares that failed to load."""
        ...

    def needing(self, found: tuple[ProjectDiagnostic, ...]) -> tuple[ProjectDiagnostic, ...]:
        """``found`` with each Problem that needs an unavailable package pointing at it; ``found`` itself when none
        does."""

    def unavailable(self, packages: Iterable[str]) -> tuple[ProjectDiagnostic, ...]:
        """One Problem for each of ``packages``, saying why it is unavailable."""


def _variant_reads(project: Project, row: ExpandedRow) -> Iterator[tuple[AuthoredKind, str]]:
    """The documents and step files applying variant ``row`` reads: each that a patch writes, and what each is based
    on."""
    for path in row.patches:
        family, _, rest = path.partition(".")
        name = rest.split(".", 1)[0].removeprefix("?")
        if family == "documents":
            yield "document", name
            yield from (("document", base) for base in base_chain(project.documents, name))
        elif family == "steps":
            yield from (("step", member) for member in step_lineage_reads(project.steps, name))


EVERY = "*"
"""The name a read of a whole family of the project records: any change of that kind is one it read."""


class _ReadNames(dict[str, Any]):
    """A project's documents or steps, recording each name read, and `EVERY` once they are read whole."""

    def __init__(self, held: Mapping[str, Any], kind: AuthoredKind, names: dict[tuple[AuthoredKind, str], None]) -> None:
        super().__init__(held)
        self._kind = kind
        self._names = names

    def __getitem__(self, name: str) -> Any:
        self._names[self._kind, name] = None
        return super().__getitem__(name)

    def get(self, name: str, default: Any = None) -> Any:  # type: ignore[override]
        self._names[self._kind, name] = None
        return super().get(name, default)

    def __contains__(self, name: object) -> bool:
        self._names[self._kind, cast(str, name)] = None
        return super().__contains__(name)

    def __iter__(self) -> Iterator[str]:
        self._names[self._kind, EVERY] = None
        return super().__iter__()

    def keys(self):  # type: ignore[override]
        self._names[self._kind, EVERY] = None
        return super().keys()

    def values(self):  # type: ignore[override]
        self._names[self._kind, EVERY] = None
        return super().values()

    def items(self):  # type: ignore[override]
        self._names[self._kind, EVERY] = None
        return super().items()


class _RecordedMembers(dict[str, Any]):
    """A variant's documents or steps, whose reads go to the compile's record: a keyed read by its name, a read of the
    whole map by `EVERY`."""

    def __init__(self, held: Mapping[str, Any], reads: _PlanReads, variant: str, kind: AuthoredKind) -> None:
        super().__init__(held)
        self._reads = reads
        self._variant = variant
        self._kind = kind

    def __getitem__(self, name: str) -> Any:
        if (reads := self._reads).frames or reads.expected is not None:
            reads.authored(AuthoredRead(self._variant, self._kind, name))
        return super().__getitem__(name)

    def get(self, name: str, default: Any = None) -> Any:  # type: ignore[override]
        if (reads := self._reads).frames or reads.expected is not None:
            reads.authored(AuthoredRead(self._variant, self._kind, name))
        return super().get(name, default)

    def __contains__(self, name: object) -> bool:
        if (reads := self._reads).frames or reads.expected is not None:
            reads.authored(AuthoredRead(self._variant, self._kind, cast(str, name)))
        return super().__contains__(name)

    def _whole(self) -> None:
        if (reads := self._reads).frames or reads.expected is not None:
            reads.authored(AuthoredRead(self._variant, self._kind, EVERY))

    def __iter__(self) -> Iterator[str]:
        self._whole()
        return super().__iter__()

    def keys(self):  # type: ignore[override]
        self._whole()
        return super().keys()

    def values(self):  # type: ignore[override]
        self._whole()
        return super().values()

    def items(self):  # type: ignore[override]
        self._whole()
        return super().items()


class _Variants(dict[str, Project]):
    """Each variant's project as the compiler resolves from it: in a compile that records its reads, its documents and
    steps record their reads in ``reads``. ``inputs`` holds each as it was given."""

    def __init__(self, reads: _PlanReads) -> None:
        super().__init__()
        self._reads = reads
        self.inputs: dict[str, _AuthoredInputs] = {}
        reads.inputs = self.inputs

    def authored(self, variant: str) -> Project | None:
        """``variant``'s project as it was given, None when the compile has no such variant."""
        inputs = self.inputs.get(variant)
        return None if inputs is None else inputs.project

    def __setitem__(self, variant: str, project: Project) -> None:
        self.inputs[variant] = _AuthoredInputs(project)
        if not self._reads.recorded:
            super().__setitem__(variant, project)
            return
        super().__setitem__(variant, project.model_copy(update={
            "documents": _RecordedMembers(project.documents, self._reads, variant, "document"),
            "steps": _RecordedMembers(project.steps, self._reads, variant, "step"),
        }))

    def pop(self, variant: str, default: Any = None) -> Any:  # type: ignore[override]
        self.inputs.pop(variant, None)
        return super().pop(variant, default)


def _reading(project: Project, names: dict[tuple[AuthoredKind, str], None]) -> Project:
    """``project``, with each document and step file read through it recorded in ``names``."""
    return project.model_copy(update={
        "documents": _ReadNames(project.documents, "document", names),
        "steps": _ReadNames(project.steps, "step", names),
    })


@dataclass(eq=False)
class _Holdings:
    """The Analyze cards of one variant, and what each card a step has asked about holds."""

    cards: tuple[str, ...]
    elements: dict[str, tuple[frozenset[str], Mapping[_FrameRead, _Observed]]] = field(default_factory=dict)
    """By card, its elements and what composing it read."""


@dataclass(eq=False)
class _Expansion:
    """What expanding the project's variants read, and the Problems it reported, so that a later revision expands
    again only what a change reaches."""

    sites: dict[tuple[AuthoredKind, str], None] = field(default_factory=dict)
    """The documents and step files read to type the sweep's values."""
    rows: dict[str, dict[tuple[AuthoredKind, str], None]] = field(default_factory=dict)
    """For each variant row with patches, the documents and step files its application read."""
    problems: dict[str | None, ProjectDiagnostic] = field(default_factory=dict)
    """Each row's Problem by its id, and the sweep's by None."""
    shared_keys: tuple[ProjectDiagnostic, ...] = ()


class _Compiler:
    def __init__(
        self,
        project: Project,
        readers: BaseReaders,
        source_runs: Iterable[RunKey],
        registries: ApplicationRegistryBundle,
        previous: _PlanWork | None = None,
        *,
        capture_sources: bool = False,
        retain_definitions: bool = False,
        shared: CompileShared | None = None,
        packages: PackageProblems | None = None,
    ):
        self.project = project
        self.registries = registries
        self.regions = StoredRegionRegistries(registries)
        self.plan_reads = _PlanReads(readers, self._card_of)
        self.readers = replace(
            self.plan_reads.recording(readers) if previous is not None else readers, stored_regions=self.regions,
        )
        self.packages = packages
        self.prepared_reads: dict[_FrameRead, _Observed] = {}
        """What the compile read before any step, which every step's part counts as its own."""
        self.previous = previous
        self.source_sweeps: dict[tuple[str, str], SourceSweep] | None = {} if capture_sources else None
        self.variant_sites: dict[str, bool] = {}
        self.source_variants: frozenset[str] = frozenset()
        self.trial_preparations: dict[tuple[bool, InputDriver | None, bytes], _TrainPreparation | tuple[Problem, ...]] = {}
        self.work = _PlanWork()
        if previous is not None:
            self.work.inline_origins.update(previous.inline_origins)
            self.work.request_documents = previous.request_documents.fork()
            self.work.shared = previous.shared
        self.wanted_sources = frozenset(source_runs)
        self.retain_definitions = retain_definitions
        self.shared_maps = shared = shared if shared is not None else CompileShared()
        self.variants = _Variants(self.plan_reads)
        self.authored_inputs = self.variants.inputs
        self._set_fields: dict[tuple[str, str], Mapping[str, TrialSetField]] = {}
        self.variant_order: tuple[str, ...] = ()
        self.variant_sources: dict[str, Any] = {}
        self.variant_rows: dict[str, ExpandedRow] = {}
        self.expansion = _Expansion()
        self.outputs: list[_StepOutput] = [_StepOutput()]
        """What the steps being compiled have produced, innermost last, above what belongs to no step."""
        self.compiling: list[tuple[str, str]] = []
        """The steps being compiled, innermost last."""
        self.records = records = _Records()
        self.rows: _ByStep[RunKey, PlannedRow] = _ByStep(records, "rows", rows=True)
        self.excluded_checkpoint_rows: _ByStep[RunKey, None] = _ByStep(records, "excluded_checkpoint_rows", rows=True)
        self.waiting: _ByStep[RunKey, RunKey] = _ByStep(records, "waiting", rows=True)
        self.runs: _ByStep[tuple[str, str], tuple[_CompiledRun, ...]] = _ByStep(records, "runs", rows=False)
        self.steps: _ByStep[tuple[str, str], PlannedStep] = _ByStep(records, "steps", rows=False)
        self.swept_step_axes: _ByStep[tuple[str, str], tuple[str, ...]] = _ByStep(records, "swept_step_axes", rows=False)
        self.exception_matches: _ByStep[tuple[str, str], Mapping[str, tuple[str, ...]]] = _ByStep(
            records, "exception_matches", rows=False,
        )
        self.subsets: _ByStep[tuple[str, str, str], PlannedSubset] = _ByStep(records, "subsets", rows=False)
        self.model_sources: _ByStep[RunKey, _ModelSource] = _ByStep(records, "model_sources", rows=True)
        self.analyze_sources: _ByStep[RunKey, DatasetStepSource] = _ByStep(records, "analyze_sources", rows=True)
        self.step_labels: dict[tuple[str, str], LabelName] = {}
        """The name of each step an Analyze row reads a run of, read before the row is compiled: the row reads no more
        of that step's file."""
        self.definition_rows: _ByStep[RunKey, _DefinitionInputs] = _ByStep(records, "definition_rows", rows=True)
        self.definitions: _ByStep[RunKey, SelectedRunDefinition | None] = _ByStep(records, "definitions", rows=True)
        self.definition_templates: _ByStep[tuple[str, str], StepComposition | ProjectDiagnostic] = _ByStep(
            records, "definition_templates", rows=False,
        )
        self.expanded: _ByStep[RunKey, ExpandedRow] = _ByStep(records, "expanded", rows=True)
        self.followed_payloads: _ByStep[RunKey, Payload | None] = _ByStep(records, "followed_payloads", rows=True)
        self.terminal_sources = _Terminals(records, self.compiling, shared.edges)
        self.requests: MutableMapping[RequestId, bytes] = _Recorded(shared.requests, self.outputs, "requests")
        self.decoded_specs: dict[RequestId, RequestSpec] = {}
        self.using: list[_Uses] = [{}]
        """The shared work used by each computation in progress, innermost last, above what no step used."""
        self.documents: MutableMapping[str, bytes] = _Recorded(shared.documents, self.outputs, "documents")
        self.diagnostics: list[ProjectDiagnostic] = _RecordedProblems(self.outputs)
        self.guard_problems: set[ProjectDiagnostic] = set()
        self.guard_checks: dict[tuple, list[tuple[str, str]]] = {}
        """Each distinct guard check's problems, by its method, guards, target and the identity of its Objective."""
        self.holdings: dict[str, _Holdings] = {}
        """By variant, which Analyze cards hold which elements, as far as a step has asked."""
        self.parts: dict[tuple[str, str], PlanPart] = {}
        """Each compiled step's part: the parts carried, then the steps this compile completed, in that order."""
        self.edges = shared.edges
        self.order_steps: frozenset[tuple[str, str]] = frozenset()

    @cached_property
    def trial_pairs(self) -> TrialPairs:
        """The Models and Tasks this compile has paired. `work` is kept for later compiles, so this is not part of it."""
        from feedbax.execution.trial_resolution import TrialPairs

        return TrialPairs()

    def expand_variants(self, known_sites: Mapping[str, bool] | None = None) -> None:
        components = self.registries.components
        project = _reading(self.project, self.expansion.sites)

        def integer_site(path: str) -> bool:
            if (target := model_field_target(path)) is not None:

                address = target.address
                if target.step is not None:
                    step = project.steps.get(target.step)
                    if step is None or not STEP_KINDS[step.kind].trial_documents:
                        return False
                    template = compose_step(project, target.step, readers=self.readers)
                    if isinstance(template, ProjectDiagnostic):
                        return False
                    resolved = template.resolve()
                    if isinstance(resolved, ProjectDiagnostic):
                        return False
                    if STEP_KINDS[step.kind].produces_model:
                        _, source = self.lower_producer_model(
                            RunKey(DEFAULT_SWEEP_ROW, target.step, DEFAULT_SWEEP_ROW),
                            resolved.payload, resolved.document_ids, resolved.document_pointers,
                        )
                        model = source.model if source is not None else None
                    elif isinstance(reference := resolved.inputs.get("subject"), InitialModelReference):
                        _, differences = _model_differences(resolved.payload)
                        model = self.initial_model_source(reference, resolved.input_documents["subject"], differences).document
                    else:
                        return False
                    return model is not None and _integer_model_site(
                        model, address, components,
                    )
                if target.document is None:
                    raise ValueError("A project Model field target must name a step or document")
                entry = compose_document(project.documents.get, target.document, regions=self.regions)
                return isinstance(entry, RootDocument) and entry.schema_id == STORED_MODEL_DOCUMENT_SCHEMA_ID and _integer_model_site(
                    read_payload(StoredModelDocument, entry.payload).lower(components), address, components,
                )
            parts = path.split(".", 4)
            if len(parts) == 5 and parts[0] == "steps" and parts[2:4] == ["base", "inline"]:
                step = project.steps.get(parts[1])
                if step is not None and step.kind == "train" and isinstance(step.base, InlineBase):
                    return _integer_train_site(parts[4], step.base.inline, self.registries.python_tasks, self.registries.training_methods)
            return False

        def capture_site(path: str) -> bool:
            self.variant_sites[path] = answer = integer_site(path)
            return answer

        try:
            variants = expand_sweep(
                self.project.sweep,
                integer_site=known_sites.__getitem__ if known_sites is not None
                else capture_site if self.source_sweeps is not None else integer_site,
            )
        except SweepExpansionError as error:
            self.expansion.problems[None] = problem = _sweep_problem(error)
            self.diagnostics.append(problem)
            return
        self.variant_order = tuple(row.id for row in variants)
        for row in variants:
            if self.source_variants and row.id not in self.source_variants:
                continue
            self.variant_rows[row.id] = row
            if not row.patches:
                self.variants[row.id] = self.project
                continue
            self.apply_row(row)

    def apply_row(self, row: ExpandedRow) -> None:
        """Apply variant ``row``, recording the documents and step files its application read."""
        read = self.expansion.rows[row.id] = {}
        applied = self.apply_variant(row, track=row.id in self.source_variants, read=read)
        self.expansion.problems.pop(row.id, None)
        if isinstance(applied, ProjectDiagnostic):
            self.expansion.problems[row.id] = applied
            self.variants.pop(row.id, None)
            self.diagnostics.append(applied)
        else:
            self.variants[row.id], self.variant_sources[row.id] = applied

    def apply_variant(
        self, row: ExpandedRow, *, track: bool, read: dict[tuple[AuthoredKind, str], None] | None = None,
    ) -> tuple[Project, Any] | ProjectDiagnostic:
        from feedbax.compiler.model_attachment import lower_model_difference_values, resolve_effective_model

        components = self.registries.components
        if read is not None:
            read.update(dict.fromkeys(_variant_reads(self.project, row)))

        def write_model_field(data: JsonValue, patch: SetField) -> JsonValue:
            model = read_payload(StoredModelDocument, data).lower(components)
            model = resolve_effective_model(
                model, components, lower_model_difference_values(model, components, (patch,)),
                functions=self.registries.expression_functions,
            )
            return StoredModelDocument.from_lowered(model, components).model_dump(mode="json", exclude_unset=True)

        data = self.project.model_dump(mode="json", by_alias=True, exclude_unset=True)
        data.pop("sweep", None)
        data.setdefault("documents", {})
        data.setdefault("steps", {})
        origins = source_shape(data, None) if track else None
        path = "sweep"
        address = None
        document = None
        step_name = None
        try:
            from feedbax.compiler.model_document import ModelCompilationProblem

            based_writes: dict[str, list[tuple[str, OverridePatch | SetField]]] = {}
            for path, write in row.patches.items():
                address = None
                document = None
                step_name = None
                patch = sweep_patch(path, write)
                if isinstance(patch, SetField):
                    address = patch.address
                    target = model_field_target(path)
                    assert target is not None
                    step_name, document = target.step, target.document
                    if document is None:
                        raise ValueError("A project Model field target names a Model document")
                    entry = data["documents"].get(document)
                    if entry is None or entry["schema"] != STORED_MODEL_DOCUMENT_SCHEMA_ID:
                        raise ValueError("The addressed Model document does not exist")
                    if "payload" not in entry:
                        based_writes.setdefault(document, []).append((path, patch))
                        if origins is not None:
                            source = ValueSource("variant", row.id, pointer(("sweep", path)), variant=row.id)
                            origins = place_source(
                                origins, ("documents", document, "payload", *patch.address.stored_path()),
                                source_shape(patch.value, source),
                            )
                        continue
                    before = entry["payload"]
                    entry["payload"] = write_model_field(before, patch)
                    if origins is not None:
                        source = ValueSource("variant", row.id, pointer(("sweep", path)), variant=row.id)
                        authored = origins["documents"][document]
                        authored["payload"] = changed_sources(before, entry["payload"], authored["payload"], source)
                    continue
                parts = tuple(path.split("."))
                if len(parts) < 2 or parts[0] not in {"documents", "steps"}:
                    raise ValueError("a variant must patch a named document or step")
                if parts[0] == "steps" and (
                    reached := reference_write_target(data["steps"], parts[1:])
                ) is not None:
                    step_name = parts[1]
                    raise ValueError(
                        "A variant cannot write through a step's document reference; "
                        f"write documents.{reached[0]}.payload.{reached[1]}"
                    )
                if len(parts) >= 4 and parts[0] == "documents" and parts[2] == "payload" and (
                    "base" in data["documents"].get(parts[1], {})
                ):
                    based_writes.setdefault(parts[1], []).append((path, patch))
                    continue
                expression = None
                if parts[0] == "steps" and parts[2:] == ("deltas", "-"):
                    from feedbax.contracts.run_matrix import MatrixCompositionDelta

                    step_name = parts[1]
                    step = data["steps"].get(step_name)
                    if patch.op != "add" or step is None:
                        raise ValueError("A variant layer can only be appended to an existing step.")
                    layer = MatrixCompositionDelta.model_validate(patch.value)
                    if layer.layer_id != "variant":
                        raise ValueError("An appended variant layer needs layer_id 'variant'.")
                    deltas = step.get("deltas", [])
                    if not isinstance(deltas, list):
                        raise ValueError("A variant layer needs the step's ordered deltas.")
                    if origins is not None and "deltas" not in step:
                        origins = place_source(origins, parts[:-1], source_shape([], None))
                    step["deltas"] = [*deltas, patch.value]
                else:
                    expression = apply_stored_patch_in_place(
                        data, patch, expression_site=partial(stored_project_expression_site, data),
                        keyed_collection=partial(stored_project_keyed_collection, data),
                    )
                if origins is not None:
                    source = ValueSource("variant", row.id, pointer(parts), variant=row.id)
                    origins = patch_source(origins, patch, source_shape(patch.value, source), expression=expression)
            for document in sorted(based_writes, key=lambda name: len(base_chain(
                DOCUMENTS.validate_python(data["documents"]), name,
            ))):
                path = based_writes[document][0][0]
                documents = DOCUMENTS.validate_python(data["documents"])
                base = compose_document(documents.get, documents[document].base.document, regions=self.regions)
                if isinstance(base, ProjectDiagnostic):
                    raise ValueError(base.detail)
                keyed = partial(stored_keyed_collection, base.schema_id)
                differences = documents[document].differences
                basis = document_difference_basis(
                    base.schema_id, base.payload, difference_parent_paths(differences), registries=self.regions,
                )
                content = {"documents": {document: {"payload": apply_differences(
                    basis, differences, keyed_collection=keyed,
                )}}}
                for path, patch in based_writes[document]:
                    if isinstance(patch, SetField):
                        entry = content["documents"][document]
                        entry["payload"] = write_model_field(
                            entry["payload"], patch,
                        )
                    else:
                        expression = apply_stored_patch_in_place(
                            content, patch, expression_site=partial(stored_project_expression_site, data),
                            keyed_collection=partial(stored_project_keyed_collection, data),
                        )
                        if origins is not None:
                            parts = tuple(patch.path.split("."))
                            source = ValueSource("variant", row.id, pointer(parts), variant=row.id)
                            shape = source_shape(patch.value, source)
                            if expression is not None:
                                field = expression.field
                                if not isinstance(source_at(origins, field), ExpressionSources):
                                    document_origins = composed_document_sources(self.project, document, origins)
                                    inherited = source_at(document_origins, field[3:])
                                    origins = place_source(origins, field, inherited)
                                origins = patch_source(origins, patch, shape, expression=expression)
                            elif patch.op != "remove":
                                origins = place_source(origins, parts, shape)
                data["documents"][document]["differences"] = {
                    at: difference.model_dump(mode="json") for at, difference in diff(
                        basis, content["documents"][document]["payload"], keyed_collection=keyed,
                    ).items()
                }
            return Project.model_validate(data), origins
        except ValueError as error:
            if isinstance(error, ModelCompilationProblem):
                address = error.address
            return ProjectDiagnostic(
                ResolutionCode.INVALID_SWEEP, path, diagnostic_detail(error), step=step_name, variant=row.id,
                document=document, model_address=address,
            )

    def plan(self) -> ProjectPlan:
        with collecting_for_compile(from_nothing=self.previous is None):
            self.prepare()
            for at in self.order():
                self.step(*at, ())
            plan = self.snapshot()
            self.trial_preparations.clear()
            return plan if self.retain_definitions else plan.with_definitions(self.wanted_sources)

    def prepare(self) -> None:
        """Expand the variants and report what reads only documents, before any step compiles."""
        with self.plan_reads.frame() as self.prepared_reads:
            self.expand_variants()
        self.expansion.shared_keys = shared = tuple(self.shared_key_diagnostics())
        self.diagnostics.extend(shared)

    def order(self) -> tuple[tuple[str, str], ...]:
        """Every step of every variant, in the order a compile with nothing asked visits them."""
        return tuple((variant, name) for variant, project in self.variants.items() for name in sorted(project.steps))

    def compiled(self, variant: str, name: str) -> bool:
        return (variant, name) in self.runs

    def snapshot(
        self, definitions: Callable[[RunKey], SelectedRunDefinition | None] | None = None,
    ) -> ProjectPlan:
        """The plan of the steps compiled so far, sharing every compiled step's part and nothing the compiler goes on
        to change.

        Call it between steps. ``definitions`` reads a run's definition in place of the compiler's own reader.
        """
        if not self.order_steps:
            self.order_steps = frozenset(self.order())
        parts = MappingProxyType(dict(self.parts))
        return ProjectPlan(
            self.variant_order,
            parts,
            self.project_diagnostics(parts),
            MappingProxyType({}),
            SourceSnapshot(
                # A project changes by replacing its documents and steps, which are never changed in place.
                self.project.model_copy(update={
                    "documents": dict(self.project.documents), "steps": dict(self.project.steps),
                }), self.variant_sites, self.source_sweeps, self.registries,
            ) if self.source_sweeps is not None else None,
            MappingProxyType({variant: inputs.project for variant, inputs in self.variants.inputs.items()}),
            MappingProxyType({
                name: _variant_label(self.variant_rows[name], number)
                for number, name in enumerate(self.variant_order, 1) if name in self.variant_rows
            }),
            _definition_reader=(
                (definitions or self.run_definition) if self.retain_definitions or self.wanted_sources else None
            ),
            uncompiled=self.order_steps - self.parts.keys(),
            edges=self.edges,
            shared_documents=self.shared_maps.documents if self.previous is not None else None,
        )

    def project_diagnostics(self, parts: Mapping[tuple[str, str], PlanPart]) -> tuple[ProjectDiagnostic, ...]:
        """The Problems that belong to no step: one for each package the environment failed to load and each other
        unavailable package that a Problem of ``parts`` or of the project names, first, then the project's own."""
        found = tuple(self.outputs[0].diagnostics)
        if self.packages is None:
            return found
        found = self.packages.needing(found)
        named = {problem.package for problem in found if problem.package is not None} | self.packages.failed
        named.update(
            package for package, steps in self.edges.packages.items() if package not in named and any(
                (part := parts.get(at)) is not None and any(problem.package == package for problem in part.diagnostics)
                for at in steps
            )
        )
        return (*self.packages.unavailable(sorted(named)), *found) if named else found

    def _card_of(self, read: HoldingRead) -> str | AddressProblem:
        holdings = self.holdings.get(read.variant)
        if holdings is None:
            project = self.variants.authored(read.variant)
            assert project is not None
            holdings = self.holdings[read.variant] = _Holdings(analyze_cards(project))
        return ElementHolders(
            holdings.cards, partial(self._elements_of, read.variant, holdings),
        ).card_of(read.card, read.element)

    def _elements_of(self, variant: str, holdings: _Holdings, card: str) -> frozenset[str]:
        if (known := holdings.elements.get(card)) is None:
            with self.plan_reads.apart() as reads:
                elements = self.card_elements(variant, self.variants[variant], card)
            known = holdings.elements[card] = elements, reads
        return known[0]

    def carry_holdings(
        self, variant: str, base: _Holdings, named: Collection[tuple[str, str]], files: Collection[FileRead] | None,
    ) -> set[str]:
        """Take what ``base``, the holdings of an earlier revision's ``variant``, knows of each card whose composition
        read none of the documents and steps ``named`` nor of ``files`` (None for any file), and learn the others again:
        the elements a card gained or lost."""
        project = self.variants.authored(variant)
        assert project is not None
        kinds = {kind for kind, _ in named}

        def changed(read: _FrameRead) -> bool:
            if isinstance(read, AuthoredRead):
                return (read.kind, read.name) in named or read.name == EVERY and read.kind in kinds
            return isinstance(read, tuple | HoldingRead) or files is None or read in files

        self.holdings[variant] = holdings = _Holdings(analyze_cards(project) if "step" in kinds else base.cards)
        cards = frozenset(holdings.cards)
        again: list[str] = []
        for card, known in base.elements.items():
            if card in cards and not any(map(changed, known[1])):
                holdings.elements[card] = known
            else:
                again.append(card)
        if holdings.cards is not base.cards:
            again.extend(cards.difference(base.cards))
        moved: set[str] = set()
        for card in again:
            before = base.elements[card][0] if card in base.elements else frozenset()
            moved |= before ^ (self._elements_of(variant, holdings, card) if card in cards else frozenset())
        return moved

    def card_elements(self, variant: str, project: Project, card: str) -> frozenset[str]:
        """The elements Analyze card ``card`` holds, its composition's documents and steps read as the open frames'
        own."""
        composition = self.compose(variant, card)
        if self.previous is not None:
            for name, _ in self.work.group((variant, card)).compositions[variant, card].documents:
                self.plan_reads.authored(AuthoredRead(variant, "document", name))
            for name, _ in self.authored_inputs[variant].step_chain(card):
                self.plan_reads.authored(AuthoredRead(variant, "step", name))
        if isinstance(composition, ProjectDiagnostic):
            return frozenset()
        try:
            return payload_elements(composition.bind(project).authored_payload())
        except ValueError:
            return frozenset()

    def shared_key_diagnostics(self) -> list[ProjectDiagnostic]:
        """A diagnostic on each Analysis document holding a key an unrelated document holds, once for every variant
        that shares it."""
        found = {variant: shared_element_keys(project, regions=self.regions) for variant, project in self.variants.items()}
        everywhere = set.intersection(*(set(keys) for keys in found.values())) if found else set()
        problems = []
        for variant, keys in found.items():
            for key in keys:
                if key in everywhere and variant != self.variant_order[0]:
                    continue
                problems.append(ProjectDiagnostic(
                    ResolutionCode.INVALID_DOCUMENT, f"payload.{key.family}.{key.element}",
                    f"{member_name(self.variants[variant].documents, key.holder)} holds the same key in an unrelated document.",
                    document=key.document, element=key.element,
                    variant=None if key in everywhere else variant,
                ))
        return problems

    def step(
        self, variant: str, name: str, active: tuple[tuple[str, str], ...]
    ) -> tuple[_CompiledRun, ...]:
        key = variant, name
        if key not in self.runs:
            chain = (*active, key)
            for source in authored_sources(self.variants, variant, name):
                if source not in chain:
                    self.step(*source, chain)
            shared = self.shared_maps
            output = _StepOutput(shared.requests.step_output(), shared.documents.step_output())
            self.outputs.append(output)
            self.compiling.append(key)
            uses = self.work.group(key).uses if self.previous is not None else self.using[0]
            with self.plan_reads.frame() as reads, _collected(self.using, uses):
                self.runs[key] = runs = self.compile_step(variant, name, chain)
            self.compiling.pop()
            self.outputs.pop()
            self.parts[key] = part = self.part(key, runs, output, reads)
            self.edges.add(key, part, self.records.of[key].terminal_sources)
            self.work.finish(key)
        return self.runs[key]

    def part(
        self, at: tuple[str, str], runs: tuple[_CompiledRun, ...], output: _StepOutput,
        reads: Mapping[_FrameRead, _Observed],
    ) -> PlanPart:
        """Compiled step ``at``'s part: its rows numbered within it, and what its compile read."""
        step = self.steps[at]
        record = self.records.of[at]
        rows = record.rows
        inputs = self.authored_inputs[at[0]]
        project = inputs.project
        group = self.work.groups.get(at)
        authored: dict[tuple[AuthoredKind, str], str | None] = {
            ("document", name): digest
            for entry in (group.entries() if group is not None else ()) for name, digest in entry.documents
        }
        for row in rows.values():
            for name in row.document_uses:
                authored.setdefault(("document", name), inputs.document_stamp(name))
        authored.update((("step", name), digest) for name, digest in inputs.step_chain(at[1]))
        authored.update(dict.fromkeys(
            ("step", name) for name in _referenced_steps(project, at[1]) if name not in project.steps
        ))
        external = {**self.prepared_reads, **reads}
        files: dict[FileRead, FileObservation] = {}
        store: dict[StoreRead, object] = {}
        holdings: dict[HoldingRead, str | AddressProblem] = {}
        for made, observed in external.items():
            if isinstance(made, AuthoredRead | HoldingRead) and made.variant != at[0]:
                raise AssertionError(f"Step {at!r} read {made!r} of another variant.")
            if isinstance(made, HoldingRead):
                holdings[made] = cast("str | AddressProblem", observed)
            elif isinstance(made, AuthoredRead):
                authored.setdefault((made.kind, made.name), cast(str | None, observed))
            elif isinstance(made, tuple):
                store[made] = observed
            else:
                files[made] = cast(FileObservation, observed)
        read = PartReads(
            MappingProxyType(authored), MappingProxyType(files), MappingProxyType(store), MappingProxyType(holdings),
        )
        numbered = {
            key: replace(row, number=number, step_name=step.name if len(rows) == 1 else None)
            for number, (key, row) in enumerate(rows.items(), 1)
        }
        record.finished = True
        matches = record.exception_matches.get(at)
        diagnostics = tuple(output.diagnostics)
        if self.packages is not None:
            diagnostics = self.packages.needing(diagnostics)
        part = PlanPart(
            step, next(self.shared_maps.numbers), tuple(numbered.values()),
            tuple(cast(PlannedRun, numbered[run.key]) for run in runs if isinstance(run, PlannedRun)),
            MappingProxyType(output.requests), MappingProxyType(output.documents), MappingProxyType(record.subsets),
            diagnostics, *((matches,) if matches is not None else ()), reads=read,
        )
        return replace(part, sources=frozenset((
            *authored_sources(self.variants, *at), *output.sources,
            *((source.variant, source.step) for source in part.read_from),
        )) - {at})

    def step_rows(self, variant: str, name: str) -> tuple[PlannedRow, ...]:
        """Every expanded row of a step, whether or not it can run."""
        record = self.records.of.get((variant, name))
        return tuple(record.rows.values()) if record is not None else ()

    def kept_work[K: RunKey | tuple[str, str], T](
        self, kind: _WorkKind, at: tuple[str, str], key: K, stamp: tuple[object, ...], inputs: _AuthoredInputs,
        compute: Callable[[Callable[[str], Document | None]], T],
    ) -> T:
        """`_work` for ``key`` of step ``at``, in the step's group."""
        assert self.previous is not None
        return _work(
            self.previous.groups.get(at), self.work.group(at), kind, key, stamp, inputs, self.plan_reads, self.using,
            compute,
        )

    def inline_origin(self, payload: Payload, source: ValueSource) -> Any:
        if self.previous is None:
            return source_shape(payload, source)
        cache = self.work.inline_origins
        stamp = sha256_bytes(to_json(payload))
        entry = cache.get(source)
        if entry is None or entry[0] != stamp:
            entry = stamp, source_shape(payload, source)
            cache[source] = entry
        cache.move_to_end(source)
        if len(cache) > 16:
            cache.popitem(last=False)
        return entry[1]

    def compose(self, variant: str, name: str) -> StepComposition | ProjectDiagnostic:
        project = self.variants[variant]

        def compose(read_document=None):
            template = compose_step(
                project, name, readers=self.readers, read_document=read_document, inline_origin=self.inline_origin,
            )
            return template if isinstance(template, ProjectDiagnostic) else template.composition

        if self.previous is None:
            return compose()
        inputs = self.authored_inputs[variant]
        return self.kept_work("compositions", (variant, name), (variant, name), (inputs.step_chain(name),), inputs, compose)

    def set_fields(self, variant: str, step: str) -> Mapping[str, TrialSetField]:
        """The Sets the step uses in trials in ``variant``, its base step's included."""
        at = variant, step
        if (fields := self._set_fields.get(at)) is None:
            fields = self._set_fields[at] = step_set_fields(self.variants[variant].steps, step)
        return fields

    def definition_template(
        self, variant: str, step: str, read_document: Callable[[str], Document | None] | None = None,
    ) -> StepComposition | ProjectDiagnostic:
        at = (variant, step)
        if at not in self.definition_templates:
            row = self.variant_rows[variant]
            if row.patches and self.variant_sources.get(variant) is None:
                applied = self.apply_variant(row, track=True)
                assert not isinstance(applied, ProjectDiagnostic)
                _, self.variant_sources[variant] = applied
            template = compose_step(
                self.variants[variant], step, readers=self.readers, track_sources=True,
                variant_sources=self.variant_sources.get(variant), inline_origin=self.inline_origin,
                read_document=read_document,
            )
            self.definition_templates[at] = template if isinstance(template, ProjectDiagnostic) else template.composition
        return self.definition_templates[at]

    def run_label_name(self, row: PlannedRow) -> LabelName:
        """A run as a figure names it: its step, by label and group path, when the step has one run, else the run."""
        if len(self.step_rows(row.key.variant, row.key.step)) == 1:
            return step_label_name(self.variants[row.key.variant].steps[row.key.step], row.key.step)
        return LabelName(row.key.row, self.run_name(row), kind="row")

    def run_name(self, row: PlannedRow) -> str:
        rows = self.step_rows(row.key.variant, row.key.step)
        step = self.variants[row.key.variant].steps[row.key.step]
        if len(rows) == 1:
            return replace(row, step_name=step.name).name
        number = next(i for i, candidate in enumerate(rows, 1) if candidate.key == row.key)
        return replace(row, number=number).name

    def report_sweep_problem(self, problem: ProjectDiagnostic) -> None:
        """Report a refusal to expand a step's runs once, on the step that wrote it: a base rule's refusal is the
        author's, and the steps based on it read it there."""
        if problem not in self.diagnostics:
            self.diagnostics.append(problem)

    def expand_rows(
        self,
        variant: str,
        name: str,
        composition: StepComposition,
        members: Mapping[str, _Members], *, sweep: Sweep | None = None,
        documents: Mapping[str, tuple[SweepInputMember, ...]] = MappingProxyType({}),
    ) -> tuple[ExpandedRow, ...] | ProjectDiagnostic:
        """The step's runs, fanning out each input axis over its role's members, or over the members of a listed
        document role in ``documents``."""
        sweep = sweep if sweep is not None else composition.sweep
        kind = self.variants[variant].steps[name].kind
        update_roles = {
            axis.role for axis in composition.sweep.axes.values() if isinstance(axis, CheckpointRuleAxis)
        } if composition.sweep is not None else set()

        def member(role: str, item: PlannedInput, producer: PlannedRow | None) -> SweepInputMember:
            updated = role in update_roles
            horizon = producer.train.target_total \
                if updated and producer is not None and producer.train is not None else None
            own = _own_checkpoint(item.selection.checkpoint) if updated and item.selection is not None else None
            step = item.producer.step if item.producer is not None else None
            if producer is not None and item.producer is not None:
                return SweepInputMember(
                    item.member.key, item.coordinates, produced[role][producer.key], horizon, step=step, checkpoint=own,
                )
            group = {
                axis: producer.coordinates[axis] for axis in item.ranked_per
            } if producer is not None and isinstance(item.member.reference, BestRank) else {}
            return SweepInputMember(
                item.member.key, group, _member_label(item, group, printed[role]), horizon, step=step, checkpoint=own,
            )

        printed = {role: _role_printed_names(item for item, _ in bindings) for role, bindings in members.items()}
        produced = {
            role: printed_names({
                producer.key: self.run_label_name(producer)
                for item, producer in bindings if producer is not None and item.producer is not None
            })
            for role, bindings in members.items()
        }
        fanout = {
            role: tuple(member(role, item, producer) for item, producer in bindings)
            for role, bindings in members.items()
        } | dict(documents)
        subjects = tuple(
            self.model_sources.get(key)
            for item, _ in members.get("subject", ())
            for key in item.sources
        ) if kind == "evaluate" else ()
        subject_tasks = tuple(
            producer.train.task for _, producer in members.get("subject", ())
            if producer is not None and producer.train is not None
        )

        def expand(read_document=None):
            @cache
            def resolved_definition():
                return self.resolve_row(
                    composition, RunKey(variant, name, DEFAULT_SWEEP_ROW),
                    ExpandedRow(DEFAULT_SWEEP_ROW, None, {}, {}, {}), read_document,
                )

            @cache
            def producer_model():
                resolved = resolved_definition()
                if isinstance(resolved, ProjectDiagnostic):
                    return None
                _, model = self.lower_producer_model(
                    RunKey(variant, name, DEFAULT_SWEEP_ROW), resolved.payload, resolved.document_ids, resolved.document_pointers,
                )
                return model

            def model_sites() -> tuple[tuple[str | None, ModelDocument], ...]:
                if STEP_KINDS[kind].produces_model:
                    source = producer_model()
                    return ((source.document, source.model),) if source is not None else ()
                if isinstance(reference := composition.inputs.get("subject"), InitialModelReference):
                    resolved = resolved_definition()
                    if isinstance(resolved, ResolvedStep):
                        _, differences = _model_differences(resolved.payload)
                        source = self.initial_model_source(reference, resolved.input_documents["subject"], differences)
                        return ((resolved.document_ids.get("inputs.subject"), source.document),)
                return tuple((source.document, source.model) for source in subjects if source is not None)

            site_documents: dict[str, str | None] = {}

            def integer_site(path: str) -> bool:
                target = model_field_target(path)
                if target is None:
                    if kind == "evaluate":
                        return _integer_subject_task_site(path, subject_tasks, self.registries.python_tasks)
                    if not STEP_KINDS[kind].produces_model:
                        return False
                    resolved = resolved_definition()
                    if kind == "synthesize" and isinstance(resolved, ResolvedStep):
                        segments = path.split(".")
                        method = resolved.payload.get("method")
                        if segments[0] == "settings" and isinstance(method, str):
                            try:
                                settings = self.registries.synthesis_methods.resolve(method).declaration.settings_model
                            except KeyError:
                                return False
                            return _integer_schema_site(segments[1:], settings)
                        return False
                    return isinstance(resolved, ResolvedStep) and _integer_train_site(
                        path, resolved.payload, self.registries.python_tasks, self.registries.training_methods,
                    )
                if target.scope is not None:
                    raise ValueError("Use an unscoped Model field target in a step sweep")
                sources = model_sites()
                documents = {document for document, _ in sources}
                if len(documents) == 1:
                    site_documents[path] = documents.pop()
                types = {
                    _integer_model_site(
                        model, target.address, self.registries.components,
                    )
                    for _, model in sources
                }
                if len(types) > 1:
                    raise ValueError("The addressed range has different site types in the selected Train subjects")
                return True in types

            sites: dict[str, bool] = {}

            def capture_site(path: str) -> bool:
                sites[path] = answer = integer_site(path)
                return answer

            @cache
            def model_drafts():
                from feedbax.compiler.model_edit import ModelEditDraft
                from feedbax.contracts.model_edit import ModelEditState

                return tuple(ModelEditDraft(ModelEditState(document=model), lambda _: {}) for _, model in model_sites())

            @cache
            def field_title(path: str) -> str | None:
                target = model_field_target(path)
                if target is None:
                    parts = tuple(path.split("."))
                    if kind == "train" and parts[:2] == ("trial_documents", "objective"):
                        resolved = resolved_definition()
                        documents = resolved.payload.get("trial_documents") if isinstance(resolved, ResolvedStep) else None
                        return objective_weight_title(documents.get("objective"), parts[2:]) if isinstance(documents, dict) else None
                    if kind == "train" and parts == ("seed",):
                        return "Seed"
                    if kind == "train" and parts[0] == "training_config":
                        return setting_field_title(DocumentTrainingConfig.model_json_schema(), parts[1:], None)
                    if kind == "train" and parts[0] == "settings":
                        resolved = resolved_definition()
                        method = resolved.payload.get("method") if isinstance(resolved, ResolvedStep) else None
                        if isinstance(method, str):
                            try:
                                schema = _json_schema(self.registries.training_methods.resolve(method).settings_model)
                            except KeyError:
                                return None
                            return setting_field_title(schema, parts[1:], resolved.payload.get("settings"))
                    if kind == "evaluate" and parts[0] == "params":
                        resolved = resolved_definition()
                        if isinstance(resolved, ResolvedStep) and resolved.payload.get("evaluation_type") == ROLLOUT_TYPE:
                            return setting_field_title(
                                _json_schema(RolloutSettings), parts[1:], resolved.payload.get("params"),
                            )
                    return None
                labels = {
                    _model_field_title(model, target.address, self.registries.components)
                    for _, model in model_sites()
                }
                return labels.pop() if len(labels) == 1 else None

            @cache
            def field_unit(path: str) -> str | None:
                target = model_field_target(path)
                if target is None:
                    return None
                units = {
                    draft.field_unit(target.address, functions=self.registries.expression_functions) for draft in model_drafts()
                }
                return units.pop() if len(units) == 1 else None

            def unexpanded_titles(rows: tuple[ExpandedRow, ...]) -> dict[str, str]:
                if sweep is None:
                    return {}
                pending = {key for key, axis in sweep.axes.items()
                           if isinstance(axis, GeneratedAxis | NamedAxis) and axis.label is None}
                for row in rows:
                    pending.difference_update(row.coordinates)
                    if not pending:
                        return {}
                titles = {}
                for key in pending:
                    axis = sweep.axes[key]
                    if isinstance(axis, GeneratedAxis):
                        paths = {axis.path}
                    else:
                        assert isinstance(axis, NamedAxis)
                        paths = {path for value in axis.values.values() if value is not None
                                 for path, patch in value.patches.items() if patch is not None}
                    if len(paths) == 1 and (title := field_title(paths.pop())) is not None:
                        titles[key] = title
                return titles

            def with_field_presentation(row: ExpandedRow) -> ExpandedRow:
                styles: dict[str, set[tuple[str | None, str | None]]] = {}
                for path, origin in row.patch_origins.items():
                    if origin[0] not in {"sweep_value", "set_entry"}:
                        continue
                    axis = origin[1]
                    coordinate = row.coordinates.get(axis)
                    if coordinate is not None:
                        number = type(coordinate.value) in (int, float)
                        title = field_title(path) if number or origin[0] == "sweep_value" else None
                        style = title, field_unit(path) if number else None
                        if style != (None, None):
                            styles.setdefault(axis, set()).add(style)
                if not styles:
                    return row
                coordinates = dict(row.coordinates)
                for axis, choices in styles.items():
                    if len(choices) == 1:
                        (label, unit), = choices
                        coordinate = coordinates[axis]
                        authored = sweep.axes[axis] if sweep is not None else None
                        name = authored.label if authored is not None else None
                        coordinates[axis] = replace(coordinate, axis_label=name or label or coordinate.axis_label, unit=unit)
                choices = axis_coordinates(coordinates, row.input_axes, row.kept_axes)
                assert sweep is not None
                label = sweep_row_name(
                    choices[axis] for axis, authored in sweep.axes.items()
                    if axis in choices and (
                        axis in row.axis_value_ids or axis in row.kept_axes and authored is not None
                        and names_kept_run(authored)
                    )
                )
                return replace(row, coordinates=coordinates, label=label)

            def exception_field_labels() -> dict[str, str]:
                return {
                    path: title
                    for rule in sweep.exceptions.values() if rule is not None
                    for path, patch in rule.patches.items() if patch is not None
                    if model_field_target(path) is not None and (title := field_title(path)) is not None
                } if sweep is not None else {}

            try:
                sets = {}
                if composition.sweep is not None and any(
                    isinstance(axis, SetAxis) for axis in composition.sweep.axes.values()
                ):
                    resolved = resolved_definition()
                    if isinstance(resolved, ProjectDiagnostic):
                        return _ExpandedSweep(resolved)
                    read = read_document or self.variants[variant].documents.get
                    used = next(
                        f"sweep.axes.{name}.set" for name, axis in composition.sweep.axes.items() if isinstance(axis, SetAxis)
                    )
                    model = model_slot(resolved.payload, resolved.document_ids, resolved.document_pointers)
                    if model is None and kind == "evaluate":
                        model = document_subject_model(resolved, read, used)
                    if model is None and kind == "evaluate":
                        source_models = {source.document for source in subjects if source is not None and source.document is not None}
                        if len(source_models) > 1:
                            raise ModelsDiffer(used)
                        if source_models:
                            (document,) = source_models
                            # The row patches the composed document. Its stored key
                            # presence selects each strict Add or Replace.
                            composed = compose_document(read, document, regions=self.regions)
                            if not isinstance(composed, ProjectDiagnostic) and isinstance(composed.payload, dict):
                                model = document, composed.payload
                    sets = resolve_set_axes(
                        composition.sweep, read, model, resolved.payload if kind == "train" else None,
                    )
                for axis_name, axis in (composition.sweep.axes if composition.sweep is not None else {}).items():
                    if axis_name in RESERVED_LABELS and not isinstance(axis, InputAxis):
                        raise SweepExpansionError(
                            SweepExpansionCode.COORDINATE_CONFLICT, f"sweep.axes.{axis_name}",
                            f"{axis_name!r} is the name of a member label",
                        )
                exception_matches: dict[str, tuple[str, ...]] = {}
                own_rule = sweep is not None and bool(sweep.base_rules) and sweep.base_rules[-1].author == name
                unruled: list[ExpandedRow] | None = [] if own_rule else None
                rows = expand_sweep(
                    sweep, inputs=fanout,
                    integer_site=capture_site if self.source_sweeps is not None else integer_site,
                    exception_matches=exception_matches, sets=sets, unruled=unruled,
                )
                rows = tuple(with_field_presentation(row) for row in rows)
                if self.source_sweeps is not None:
                    axes = sweep.axes if sweep is not None else {}
                    roles = {axis.input for axis in axes.values() if isinstance(axis, InputAxis)}
                    roles |= update_roles
                    source = SourceSweep({
                        role: tuple(
                            replace(member, coordinates=dict(member.coordinates))
                            for member in members
                        )
                        for role, members in fanout.items() if role in roles
                    }, sites, sets)
                    if source.inputs or source.integer_sites or source.sets:
                        self.source_sweeps[variant, name] = source
                return _ExpandedSweep(
                    rows, exception_matches, unexpanded_titles(rows), exception_field_labels(),
                    tuple((row.id, axis_coordinates(row.coordinates, row.input_axes, row.kept_axes, row.own_values)) for row in unruled)
                    if unruled is not None else None,
                )
            except SweepExpansionError as error:
                document = site_documents.get(error.target) if error.target is not None else None
                return _ExpandedSweep(
                    _sweep_problem(error, step=error.author or name, variant=variant, document=document),
                    axis_titles=unexpanded_titles(()),
                )

        if self.previous is None:
            expanded = expand()
        else:
            expanded = self.kept_work(
                "sweeps",
                (variant, name),
                (variant, name),
                (
                    composition,
                    sweep,
                    tuple(
                        content_key((subject.document, subject.model)) if subject is not None else None
                        for subject in subjects
                    ),
                    to_json(tuple(
                        (role, tuple(
                            (
                                member.key, tuple(member.coordinates.items()), member.label, member.checkpoint_horizon,
                                member.step, member.document, member.checkpoint,
                            )
                            for member in bindings
                        ))
                        for role, bindings in sorted(fanout.items())
                    )),
                ),
                self.authored_inputs[variant],
                expand,
            )
        at = variant, name
        if expanded.exceptions:
            self.exception_matches[at] = MappingProxyType(expanded.exceptions)
        if expanded.axis_titles or expanded.exception_field_labels or expanded.base_runs is not None:
            self.steps[at] = replace(
                self.steps[at], unexpanded_axis_titles=MappingProxyType(expanded.axis_titles),
                exception_field_labels=MappingProxyType(expanded.exception_field_labels), base_runs=expanded.base_runs,
            )
        return expanded.rows

    def resolve_row(
        self,
        composition: StepComposition,
        key: RunKey,
        row: ExpandedRow,
        reader: Callable[[str], Document | None] | None,
        *,
        sources: bool = False,
        trial_resolution: _TrialResolution | None = None,
        check_requires: bool = True,
    ) -> ResolvedStep | ProjectDiagnostic:
        project = self.variants[key.variant]
        resolved = composition.bind(
            project,
            readers=self.readers,
            variant_sources=self.variant_sources.get(key.variant),
            read_document=reader, training_methods=self.registries.training_methods,
        ).resolve(
            row, include_sources=sources, partial_figures=composition.kind == "analyze",
            trial_resolution=trial_resolution, check_requires=check_requires,
        )
        if not row.task_additions or isinstance(resolved, ProjectDiagnostic):
            return resolved
        flat = resolved.kind == "synthesize"
        raw = resolved.payload if flat else resolved.payload.get("trial_documents")
        explicit = resolved.input_documents.get("task")
        if not isinstance(raw, dict) or "task" not in raw:
            if resolved.kind == "evaluate" and explicit is None:
                return resolved  # The selected checkpoint supplies the Task later.
            if explicit is None:
                return ProjectDiagnostic(
                    ResolutionCode.INVALID_PAYLOAD, "payload.task" if flat else "payload.trial_documents.task",
                    "A Set entry's Task variables and links need a Task document.", key.step, row=key.row, variant=key.variant,
                )
        path = "inputs.task" if explicit is not None else "payload.task" if flat else "payload.trial_documents.task"
        try:
            content = explicit.payload if explicit is not None else raw["task"]
            task = read_payload(StoredTaskDocument, content)
            selected = StoredTaskDocument.from_lowered(
                add_to_task(task.lower(), row.task_additions), validation_trials=task.validation_trials,
            ).encoded(stated=True)
        except ValueError as error:
            return ProjectDiagnostic(
                ResolutionCode.INVALID_PAYLOAD, path, diagnostic_detail(error), key.step, row=key.row, variant=key.variant,
            )
        if explicit is not None:
            return replace(resolved, input_documents=resolved.input_documents | {
                "task": explicit.model_copy(update={"payload": selected}),
            })
        writes = {"task": selected} if flat else {"trial_documents": raw | {"task": selected}}
        return replace(resolved, payload=resolved.payload | writes)

    def project_definition(
        self, key: RunKey, row: ExpandedRow, inputs: Mapping[str, tuple[PlannedInput, ...]],
        *, composition: StepComposition | None = None, read_document: Callable[[str], Document | None] | None = None,
    ) -> SelectedRunDefinition | None:
        if composition is None:
            composition = self.definition_template(key.variant, key.step, read_document)
        if isinstance(composition, ProjectDiagnostic):
            return None
        resolved = self.resolve_row(composition, key, row, read_document, sources=True, check_requires=False)
        if isinstance(resolved, ProjectDiagnostic) or resolved.sources is None:
            return None
        sources = {f"/payload{path}": source for path, source in resolved.sources.items()}
        for at, subset in self.input_subsets(key, composition, inputs):
            if subset.source is not None:
                sources[pointer((*at, "where"))] = subset.source.origin
        for role, bindings in inputs.items():
            if len(bindings) == 1 and (source := _upstream_source(bindings[0])) is not None:
                sources[pointer(("inputs", role))] = source
        return SelectedRunDefinition(
            resolved.payload, MappingProxyType(sources), MappingProxyType(resolved.document_ids), resolved.document_uses,
            MappingProxyType(resolved.document_pointers), resolved.document_problems,
            MappingProxyType(resolved.input_documents), task_additions=row.task_additions,
        )

    def input_subsets(
        self, key: RunKey, composition: StepComposition, inputs: Mapping[str, object],
    ) -> Iterator[tuple[tuple[str, ...], PlannedSubset]]:
        """The subset of each selection of the roles in ``inputs``, by the selection's authored path."""
        for role in inputs:
            binding = composition.inputs.get(role)
            items = (
                ((("inputs", role, str(index)), f"{role}.{index}") for index in range(len(binding)))
                if isinstance(binding, list) else ((("inputs", role), role),)
            )
            for at, input_id in items:
                if (subset := self.subsets.get((key.variant, key.step, input_id))) is not None:
                    yield at, subset

    def sweep_problem_source(
        self, problem: ProjectDiagnostic | RunProblem, composition: StepComposition, key: RunKey, row: ExpandedRow,
    ) -> ValueSource | None:
        if not row.patch_origins:
            return None
        paths = []
        if problem.model_address is not None:
            paths = [
                path for path in row.patch_origins
                if (target := model_field_target(path)) is not None and target.address == problem.model_address
                or isinstance(problem, ProjectDiagnostic)
                and problem.model_address in _written_model_address(row, path, problem.document)
            ]
        elif key.step and (setting := problem.path.removeprefix("payload.")).startswith("settings."):
            parts = setting.split(".")
            # A union validation path includes its selected class between the field and its parameter.
            paths = [
                path for path in row.patch_origins if path.startswith("settings.")
                and path.split(".")[-1] == parts[-1]
                and all(part in set(parts) for part in path.split("."))
            ]
        if len(paths) != 1:
            return None
        template = composition.bind(self.variants[key.variant], variant_sources=self.variant_sources.get(key.variant))
        return template.sweep_source(row, paths[0])

    def locate_sweep_problem(
        self, problem: ProjectDiagnostic, composition: StepComposition, key: RunKey, row: ExpandedRow,
    ) -> ProjectDiagnostic:
        if problem.authored_path is not None or (origin := self.sweep_problem_source(problem, composition, key, row)) is None:
            return problem
        return replace(self.locate_authored_problem(problem, origin), code=ResolutionCode.INVALID_SWEEP)

    def locate_sweep_run_problems(
        self, problems: tuple[RunProblem, ...], composition: StepComposition, key: RunKey, row: ExpandedRow,
    ) -> tuple[RunProblem, ...]:
        return tuple(
            replace(problem, sweep_source=source)
            if problem.model_address is not None
            and (source := self.sweep_problem_source(problem, composition, key, row)) is not None
            and source.kind == "sweep_value" else problem
            for problem in problems
        )

    def lower_row(
        self,
        composition: StepComposition,
        key: RunKey,
        row: ExpandedRow,
        kind: StepKind,
        inputs: Mapping[str, PlannedInput],
        basis: str | None,
        train_rows: _TrainRows | None = None,
        repeated: Mapping[str, tuple[PlannedInput, ...]] = MappingProxyType({}),
        repeat_names: Mapping[str, Mapping[str, str]] = MappingProxyType({}),
    ) -> _LoweredRow:
        step_fields = self.set_fields(key.variant, key.step)

        subject = inputs.get("subject") if kind == "evaluate" else None
        model_source = self.model_sources.get(subject.producer) if subject is not None and subject.producer else None
        if model_source is None and subject is not None and subject.terminal is not None:
            reference = subject.member.reference
            assert isinstance(reference, ProductRef)
            terminal = self.terminal_sources[reference.request_id]
            documents = terminal.train.trial_documents.product_documents()
            _, method, settings = normalize_train_method(terminal.train, self.registries.training_methods)
            preparation = self.prepare_train_trial(documents, verify_objective=False, input_driver=method.input_driver(settings))
            if isinstance(preparation, tuple):
                return _LoweredRow(None, tuple(ProjectDiagnostic(
                    ResolutionCode.INVALID_PAYLOAD, "inputs.subject", problem.reason,
                    key.step, row=key.row, variant=key.variant, model_address=problem.model_address,
                ) for problem in preparation))
            evaluation = preparation.evaluation
            model_source = _ModelSource(
                None, documents.model,
                evaluation_graph=evaluation if isinstance(evaluation, GraphSpec) else None,
                evaluation_trial=preparation.trial,
                evaluation_problem=evaluation if isinstance(evaluation, ProjectDiagnostic) else None,
            )
        source_models = (
            tuple(self.model_sources.get(producer) for producer in subject.candidates)
            if subject is not None and subject.candidates
            else (model_source,) if model_source is not None else ()
        )
        source_stamp = tuple(source.named if source is not None else None for source in source_models)
        source_problem = model_source.evaluation_problem if model_source is not None else None
        checkpoint = inputs.get("checkpoint") if kind == "train" else None
        trained = self.model_sources.get(checkpoint.producer) if checkpoint is not None and checkpoint.producer else None
        checkpoint_source = trained.trained if trained is not None else None
        printed_names = None
        if kind == "report":
            from feedbax.planner.figure_names import report_printed_names

            printed_names = report_printed_names(
                self.rows.get, {**{role: (binding,) for role, binding in inputs.items()}, **repeated},
            )

        def lower(reader=None):
            resolved = self.resolve_row(
                composition, key, row, reader,
                trial_resolution=train_rows.resolution if train_rows is not None else None,
            )
            if isinstance(resolved, ProjectDiagnostic):
                return _LoweredRow(None, (replace(resolved, variant=key.variant),), resolved=False)
            return replace(lower_resolved(resolved, reader), set_fields=resolved.set_fields)

        def lower_resolved(resolved: ResolvedStep, reader) -> _LoweredRow:
            fields = resolved.set_fields
            payload = freeze_json(resolved.payload)
            self.followed_payloads.setdefault(key, payload)
            document_ids = MappingProxyType(resolved.document_ids)
            document_uses = resolved.document_uses
            document_pointers = resolved.document_pointers
            input_documents = resolved.input_documents
            if fields:
                document_uses = document_uses | frozenset(field.axis.set for field in fields.values())
            authored_model = None
            prepared_train = None
            remember_train = None
            placed = None
            train = _train_facts(payload, self.registries.python_tasks) if kind == "train" else None
            has_differences = MODEL_ATTACHMENTS in payload
            objective = None
            document_inputs: dict[str, PlannedInput] = {}
            input_objects: dict[str, bytes] = {}
            if kind == "evaluate" and (entry := input_documents.get("objective")) is not None:
                slot = "inputs.objective"
                try:
                    if payload.get("evaluation_type") != ROLLOUT_TYPE:
                        raise ValueError("An Objective document scores a rollout Evaluate.")
                    objective = _EvaluationObjective.lower(entry)
                    document_inputs["objective"] = _plan_document_content(
                        objective.lowered, input_objects, components=self.registries.components,
                    )
                except FamilyProblem as error:
                    return _LoweredRow(None, (_objective_family_problem(
                        key, error, slot, document_ids, document_pointers,
                    ),), document_ids=document_ids, document_uses=document_uses)
                except ValueError as error:
                    return _LoweredRow(None, (ProjectDiagnostic(
                        ResolutionCode.INVALID_PAYLOAD, slot, diagnostic_detail(error), key.step,
                        row=key.row, variant=key.variant, document=document_ids.get(slot),
                    ),), document_ids=document_ids, document_uses=document_uses)
            bound_inputs = {**inputs, **document_inputs}
            if kind == "evaluate" and payload.get("evaluation_type") == ROLLOUT_TYPE:
                params = payload.get("params")
                managed_subject = model_source is not None and (
                    model_source.evaluation_graph is not None or source_problem is not None
                )
                if managed_subject or (isinstance(params, dict) and "trial_set" in params):
                    if problem := _authored_graph_variation_problem(key, payload):
                        return _LoweredRow(
                            None, (problem,), document_ids=document_ids, document_uses=document_uses,
                        )
            if source_problem is not None and payload.get("evaluation_type") == ROLLOUT_TYPE:
                return _LoweredRow(
                    None, (replace(source_problem, step=key.step, row=key.row, variant=key.variant),),
                    document_ids=document_ids, document_uses=document_uses,
                )
            set_origins = {}
            read = reader or self.variants[key.variant].documents.get
            trial_names = train.trial_names if train is not None else None
            if STEP_KINDS[kind].produces_model:
                flat = kind == "synthesize"
                trial = payload if flat else payload.get("trial_documents")
                if (
                    train_rows is not None and isinstance(trial, dict)
                    and train_rows.resolution.contains(trial) and not has_differences and not fields
                ):
                    if (entry := train_rows.prepared) is not None and entry[0] is trial:
                        prepared_train = entry[1]
                    else:
                        def remember_train(prepared):
                            train_rows.prepared = trial, prepared
                if prepared_train is None:
                    payload, authored_model = self.lower_producer_model(key, payload, document_ids, document_pointers)
                from feedbax.compiler.set_fields import SetFieldProblem, place_in_trials

                if isinstance(payload, dict) and authored_model is not None and fields:
                    trial = payload if flat else payload["trial_documents"]
                    try:
                        stored_task = read_payload(StoredTaskDocument, trial.get("task"))
                        model, task, set_origins = place_in_trials(
                            authored_model.model, stored_task.lower(), self.registries.components,
                            functions=self.registries.expression_functions, sets=(fields, read),
                        )
                    except StoredTaskDraftError as error:
                        problem = _task_draft_problem(
                            key, error, "payload.task" if flat else EVALUATION_TASK, document_ids, document_pointers,
                        )
                        return _LoweredRow(
                            None, (problem,), document_ids=document_ids, document_uses=document_uses,
                            train=train,
                        )
                    except (SetFieldProblem, ValidationError) as error:
                        if isinstance(error, SetFieldProblem):
                            problem = RunProblem(self.set_field_invalid(key, authored_model.document, error))
                        else:
                            problem = RunProblem(refusal_codes.SetNeedsTask(at=_at("/task" if flat else "/trial_documents/task")))
                        return _LoweredRow(
                            None, (), problems=(problem,), document_ids=document_ids,
                            document_uses=document_uses, train=train,
                        )
                    placed = model, task
                    trial_names = trial_name_parts(stored_task, task, read)
                    if train is not None:
                        authored_model = replace(authored_model, trial=train)
                        train = replace(train, task=task)
            elif kind == "evaluate":
                reference = subject.member.reference if subject is not None else None
                if isinstance(reference, BestRank):
                    assert subject is not None
                    payload = self.lower_best_evaluate(
                        key, payload, subject, reference, has_differences, document_ids, read, row,
                        objective=objective, fields=fields,
                    )
                else:
                    payload = self.lower_evaluate_payload(
                        key, payload, model_source, reference, has_differences, document_ids, read, row,
                        objective=objective, fields=fields,
                    )
            if isinstance(payload, ProjectDiagnostic):
                payload = self.locate_sweep_problem(payload, composition, key, row)
                return _LoweredRow(
                    None, (payload,), document_ids=document_ids, document_uses=document_uses,
                    train=train,
                )
            refusals: tuple[RunProblem, ...] = ()
            evaluation = None
            task_variable_labels = {}
            evaluation_trials = ()
            if isinstance(payload, _EvaluatePayload):
                evaluation = payload.evaluation
                task_variable_labels = payload.task_variable_labels
                trial_names = payload.trial_names
                evaluation_trials = payload.evaluation_trials
                refusals = tuple(
                    RunProblem(_diagnostic_refusal(problem), problem.model_address, problem.variation_target)
                    for problem in payload.problems
                )
                if payload.payload is None:
                    return _LoweredRow(
                        None, (),
                        problems=self.locate_sweep_run_problems(refusals, composition, key, row), document_ids=document_ids,
                        document_uses=document_uses, train=train,
                    )
                payload = payload.payload
            lowered = _encode_row(
                key, kind, payload, bound_inputs,
                self.encode_request, self.rollout_parameters, self.prepare_train_trial, document_ids,
                self.registries.python_tasks, self.registries.training_methods, model_source=authored_model, document_pointers=document_pointers,
                prepared_train=prepared_train, remember_train=remember_train,
                checkpoint_source=checkpoint_source, components=self.registries.components,
                synthesis_methods=self.registries.synthesis_methods, placed=placed, printed_names=printed_names,
                repeated=repeated, repeat_names=repeat_names,
            )
            if kind == "synthesize" and trial_names is None and isinstance(lowered.encoded_spec, SynthesisRequestSpec):
                task = lowered.encoded_spec.trial_documents.task
                stored = lowered.model_source.stored_task if lowered.model_source is not None else None
                if task is not None:
                    trial_names = trial_name_parts(stored, task, read)
            return replace(
                lowered,
                diagnostics=tuple(self.locate_sweep_problem(problem, composition, key, row)
                                  for problem in lowered.diagnostics),
                document_ids=document_ids,
                document_uses=document_uses,
                model_source=lowered.model_source or authored_model,
                train=train,
                problems=self.locate_sweep_run_problems(
                    (*refusals, *_set_problems(lowered.problems, set_origins)), composition, key, row,
                ),
                evaluation=evaluation, trial_names=trial_names,
                task_variable_labels=task_variable_labels,
                document_inputs=document_inputs, input_objects=input_objects, evaluation_trials=evaluation_trials,
            )

        if self.previous is None:
            return lower()
        return self.kept_work(
            "rows",
            (key.variant, key.step),
            key,
            (kind, basis, _row_stamp(row, composition), tuple(sorted(inputs.items())), source_stamp,
             printed_names, tuple(sorted(repeated.items())), tuple(sorted((role, tuple(names.items())) for role, names in repeat_names.items())),
             to_json(dict(sorted(composition.inputs.items()))),
             to_json({name: value.model_dump(mode="json") for name, value in step_fields.items()})),
            self.authored_inputs[key.variant],
            lower,
        )

    def prepare_train_trial(
        self, documents: TrialDocuments, *, verify_objective: bool = True,
        input_driver: InputDriver | None = None,
    ) -> _TrainPreparation | tuple[Problem, ...]:
        identity = verify_objective, input_driver, to_json(
            documents.model_dump(exclude_unset=True, round_trip=True), inf_nan_mode="constants",
        )
        if (prepared := self.trial_preparations.get(identity)) is not None:
            return prepared
        import jax

        shared = None if isinstance(documents.task_source, PythonTaskSelection) else (
            self.registries.components, self.registries.expression_functions,
            self.registries.python_tasks, jax.config.jax_enable_x64, *identity,
        )
        if shared is None or (prepared := TRAIN_PREPARATIONS.get(shared)) is None:
            prepared = self._prepare_train_trial(documents, verify_objective, input_driver)
            if shared is not None:
                TRAIN_PREPARATIONS.put(shared, prepared)
        self.trial_preparations[identity] = prepared
        return prepared

    def evaluation_task(self, source: _ModelSource) -> TrialSource | None:
        """The Task ``source``'s Model is evaluated with, prepared again from its inputs unless this compile has."""
        if (trial := source.evaluation_trial) is None:
            return None
        prepared = self.prepare_train_trial(
            trial.documents, verify_objective=trial.verify_objective, input_driver=trial.input_driver,
        )
        assert isinstance(prepared, _TrainPreparation)
        return prepared.evaluation_task

    def _prepare_train_trial(
        self, documents: TrialDocuments, verify_objective: bool, input_driver: InputDriver | None,
    ) -> _TrainPreparation | tuple[Problem, ...]:
        from feedbax.compiler.checkpoint_fit import Misfit, checkpoint_projection
        from feedbax.compiler.model_document import complete_model_fields
        from feedbax.execution.trial_resolution import resolve_trial_execution

        components = self.registries.components
        functions = self.registries.expression_functions

        def pair(trial: TrialDocuments, objective: ObjectiveDocument | None) -> ResolvedTrialExecution | tuple[Problem, ...]:
            return resolve_trial_execution(
                complete_model_fields(trial.model, components), trial.task_source, components, functions,
                python_tasks=self.registries.python_tasks, objective=objective, input_bindings=trial.input_bindings,
                keyed_root_ports=True, input_driver=input_driver, pairs=self.trial_pairs,
            )

        placed = pair(documents, documents.objective if verify_objective else None)
        if isinstance(placed, tuple):
            return placed
        product = placed
        if documents.unplaced is not None:
            product = pair(documents.product_documents(), None)
            if isinstance(product, tuple):
                return tuple(problem.model_copy(update={
                    "path": ("set_fields",), "reason": f"The published Model and Task do not pair. {problem.reason}",
                }) for problem in product)
            projection = checkpoint_projection(placed.graph.graph, product.graph.graph, components)
            if isinstance(projection, Misfit):
                address = None
                if projection.path:
                    owner = pointer(_owner_graph_path(projection.path))
                    address = placed.lowered.source_address(owner) or product.lowered.source_address(owner)
                return (Problem(
                    code=ProblemCode.STRUCTURE, path=("set_fields",), reason=projection.reason, model_address=address,
                ),)

        checkpoint_problem = None
        for pairing in (placed,) if product is placed else (placed, product):
            if problem := model_owner_problem(pairing.graph.graph, "checkpoint", components):
                address = pairing.lowered.source_address(pointer(problem.path))
                path = ("trial_documents", "model", *address.stored_path()) if address is not None else problem.path
                checkpoint_problem = RunProblem(
                    refusal_codes.ModelOwnerUnsupported(detail=problem.reason, at=_at(pointer(path))), address,
                )
                break
        graph = product.graph.graph
        evaluation: GraphSpec | ProjectDiagnostic = graph
        if problem := model_owner_problem(graph, "evaluate", components):
            address = product.lowered.source_address(pointer(problem.path))
            evaluation = ProjectDiagnostic(
                ResolutionCode.INVALID_PAYLOAD, pointer(("inputs", "subject", *problem.path)), problem.reason,
                model_address=address,
            )
        return _TrainPreparation(
            _TrialInputs(documents, verify_objective, input_driver), checkpoint_problem, evaluation, graph, product.lowered,
            product.execution.task,
        )

    def lower_producer_model(
        self, key: RunKey, payload: Payload, document_ids: Mapping[str, str], document_pointers: Mapping[str, str],
    ) -> tuple[Payload | ProjectDiagnostic, _ModelSource | None]:
        from feedbax.compiler.model_attachment import lower_model_difference_values, resolve_effective_model
        from feedbax.compiler.model_document import ModelCompilationProblem

        slot = trial_model_path(payload)
        raw = payload if len(slot) == 1 else payload.get("trial_documents")
        model_payload = raw.get("model") if isinstance(raw, dict) else None
        document = document_ids.get("payload." + ".".join(slot))
        address = None
        has_differences = MODEL_ATTACHMENTS in payload
        components = self.registries.components
        try:
            payload, differences = _model_differences(payload)
            if not isinstance(model_payload, dict) or "interior" not in model_payload:
                if differences:
                    address = differences[0].address
                    raise ValueError("Model differences require an authored Model")
                return payload, None
            model = read_payload(StoredModelDocument, model_payload).lower(components)
            if differences:
                model = resolve_effective_model(
                    model, components, lower_model_difference_values(model, components, differences),
                    functions=self.registries.expression_functions,
                )
            model_source = _ModelSource(document, model)
            if differences:
                payload = _with_producer_model(payload, model_source, document_ids, document_pointers, components=components)
            return payload, model_source
        except ModelCompilationProblem as error:
            address, detail = error.address, str(error)
        except (KeyError, ValueError) as error:
            if not has_differences:
                return payload, None  # The ordinary Train validator reports invalid model documents.
            detail = diagnostic_detail(error)
        return _model_difference_problem(key, document, address, detail), None

    def lower_evaluate_payload(
        self, key: RunKey, payload: Payload, model_source: _ModelSource | None,
        reference: object, has_differences: bool,
        document_ids: Mapping[str, str], read: Callable[[str], Document | None],
        row: ExpandedRow, *, objective: _EvaluationObjective | None,
        fields: Mapping[str, TrialSetField],
    ) -> Payload | ProjectDiagnostic | _EvaluatePayload:
        original = payload.get("params")
        slots = self.evaluation_slots(key, payload, model_source, reference, document_ids, read, row)
        if isinstance(slots, ProjectDiagnostic):
            return slots
        lowered, model, task, task_origins, authored_task = slots
        result = self._lower_evaluate_payload(
            key, lowered, model_source, reference, has_differences, model, read,
            task_origins=task_origins, authored_task=authored_task, objective=objective,
            task_labels=_task_field_labels(authored_task, row.set_variable_labels), fields=fields,
        )

        def move(problem: ProjectDiagnostic) -> ProjectDiagnostic:
            parts = path_parts(problem.path)
            if task and parts[:3] == ("params", "variation", "0"):
                return replace(
                    problem, path=f"/trial_documents/task{pointer(parts[3:])}", document=document_ids.get(EVALUATION_TASK),
                )
            if parts[:2] == ("params", "variation"):
                index = int(parts[2]) - task if len(parts) > 2 and parts[2].isdigit() else None
                target = variation_targets(original)(str(index) if index is not None else parts[2]) if len(parts) > 2 else None
                return replace(problem, variation_target=target)
            return problem

        return _map_problem(result, move)

    def evaluation_slots(
        self, key: RunKey, payload: Payload, model_source: _ModelSource | None, reference: object,
        document_ids: Mapping[str, str], read: Callable[[str], Document | None],
        row: ExpandedRow,
    ) -> tuple[
        Payload, _EvaluationModel | None, bool, dict[tuple[str, ...], str], StoredTaskDocument | None,
    ] | ProjectDiagnostic:
        """Lower an Evaluate step's own Model and Task documents against its subject run's.

        The Task slot becomes the task replacement ahead of the authored variation, or nothing when it is the
        subject's task. The Model slot is the Model that runs.
        """
        slots = payload.get("trial_documents", {})
        payload = {name: value for name, value in payload.items() if name != "trial_documents"}

        def problem(path: str, detail: str) -> ProjectDiagnostic:
            return ProjectDiagnostic(
                ResolutionCode.INVALID_PAYLOAD, path, detail, key.step, row=key.row, variant=key.variant,
                document=document_ids.get(path),
            )

        if not isinstance(slots, dict) or slots.keys() - {"model", "task"}:
            return problem("payload.trial_documents", "An Evaluate reads a Model and a Task document.")
        documents_read = self.evaluation_source_documents(reference) if isinstance(reference, ProductRef) else None
        if documents_read is None or model_source is None:
            if not slots and not row.task_additions:
                return payload, None, False, {}, None
            path = EVALUATION_MODEL if "model" in slots else EVALUATION_TASK
            return problem(path, "Requires a step that produced a Model.")
        model = None
        if "model" in slots:
            name = document_ids.get(EVALUATION_MODEL)
            content = slots["model"]
            if name is None or not isinstance(content, dict):
                return problem(EVALUATION_MODEL, "Name a Model document.")
            try:
                named = read_payload(StoredModelDocument, content).lower(self.registries.components)
            except ValueError as error:
                return problem(EVALUATION_MODEL, diagnostic_detail(error))
            if named != model_source.model:
                model = _EvaluationModel(name, named, _written_model_addresses(row, name))
        params = payload.get("params")
        has_task_slot = "task" in slots or bool(row.task_additions)
        if payload.get("evaluation_type") != ROLLOUT_TYPE or not isinstance(params, dict):
            if has_task_slot:
                return problem("payload.params", "Declare rollout parameters.")
            return payload, model, False, {}, None
        authored = model_source.trial.task if model_source.trial is not None else None
        inherited = authored or documents_read.task_source
        subject_step = documents_read.model.step_seconds
        stored_task = model_source.stored_task
        try:
            step_seconds = self.evaluated_step_seconds(
                model.model if model is not None else model_source.model, _model_differences(payload)[1],
            )
            if "task" in slots:
                selected = read_payload(_AUTHORED_EVALUATION_TASK, slots["task"])
            else:
                selected = stored_task
            if row.task_additions:
                task = selected.lower() if isinstance(selected, StoredTaskDocument) else inherited
                if not isinstance(task, TaskDocument) or isinstance(selected, PythonTaskSelection):
                    return problem(EVALUATION_TASK, "A Set entry's Task variables and links need a Task document.")
                trial_rules = selected.validation_trials if isinstance(selected, StoredTaskDocument) else {}
                selected = StoredTaskDocument.from_lowered(add_to_task(task, row.task_additions), validation_trials=trial_rules)
            if has_task_slot and selected is not None:
                chosen = (
                    selected.lower().for_execution(step_seconds=step_seconds)
                    if isinstance(selected, StoredTaskDocument) else selected
                )
                base = inherited.for_execution(step_seconds=subject_step) if isinstance(inherited, TaskDocument) else inherited
                if chosen == base:
                    has_task_slot = False
                    stored_task = selected if isinstance(selected, StoredTaskDocument) else None
            edits = self.evaluation_task_edits(
                params, inherited, stored_task, step_seconds, subject_step, selected if has_task_slot else None,
            )
            lowered, task_origins, authored_task = edits.applied(params), edits.origins, edits.task
            # A Task laid out again for the evaluated Model's clock stands where the Task slot's would.
            has_task_slot = has_task_slot or not task_origins and lowered is not params and lowered != params
        except CannotRun as error:
            return replace(problem(error.path, error.reason), variation_target=variation_targets(payload.get("params"))(
                path_parts(error.path)[-1],
            ))
        except StoredTaskDraftError as error:
            return _task_draft_problem(key, error, EVALUATION_TASK, document_ids)
        except ValueError as error:
            return problem(EVALUATION_TASK if has_task_slot else "payload.params.variation", diagnostic_detail(error))
        return payload | {"params": lowered}, model, has_task_slot, task_origins, authored_task

    def evaluation_task_edits(
        self, params: dict, source: TaskSource, stored_source: StoredTaskDocument | None,
        step_seconds: float | UnresolvedValue, subject_step_seconds: float | UnresolvedValue,
        selected: StoredTaskDocument | PythonTaskSelection | None = None,
    ) -> _TaskEdits:
        """`_lower_evaluation_task_edits` of the variation ``params`` state, once for the rows that state it."""
        variation = self.rollout_settings(params).variation
        return self.share(
            ("task edits", *map(content_key, (
                variation, source, stored_source, step_seconds, subject_step_seconds, selected,
            ))),
            lambda _: None, lambda _: _lower_evaluation_task_edits(
                variation, source, stored_source, step_seconds=step_seconds,
                subject_step_seconds=subject_step_seconds, selected=selected,
            ),
        )

    def evaluated_step_seconds(
        self, model: ModelDocument, differences: tuple[SetField, ...],
    ) -> float | UnresolvedValue:
        """The clock of ``model`` with a run's own field ``differences``."""
        from feedbax.compiler.model_attachment import lower_model_difference_values, resolve_effective_model

        clocked = tuple(
            item for item in differences if isinstance(item.address.element, FieldElement)
            and item.address.element.parent.kind == "graph" and item.address.element.path == ("step_seconds",)
        )
        components = self.registries.components
        return resolve_effective_model(
            model, components, lower_model_difference_values(model, components, clocked),
            functions=self.registries.expression_functions,
        ).step_seconds

    def _lower_evaluate_payload(
        self, key: RunKey, payload: Payload, model_source: _ModelSource | None,
        reference: object, has_differences: bool, model: _EvaluationModel | None,
        read: Callable[[str], Document | None], *, task_origins: Mapping[tuple[str, ...], str],
        authored_task: StoredTaskDocument | None, objective: _EvaluationObjective | None, task_labels: TaskFieldLabels,
        fields: Mapping[str, TrialSetField],
    ) -> Payload | ProjectDiagnostic | _EvaluatePayload:
        if not has_differences and model is None and not fields:
            return self.lower_evaluate_trials(
                key, payload, reference, model_source, task_origins=task_origins, authored_task=authored_task, read=read,
                objective=objective, task_labels=task_labels, fields=fields,
            )
        original = payload.get("params")
        lowered = self.lower_evaluate_model(
            key, payload, model_source, reference, model, read, task_labels=task_labels, fields=fields,
        )
        if isinstance(lowered, (ProjectDiagnostic, _EvaluatePayload)):
            return lowered
        varied, set_origins, settings = lowered
        result = self.lower_evaluate_trials(
            key, varied, reference, model_source, settings=settings, set_origins=set_origins,
            task_origins=task_origins, authored_task=authored_task, read=read, objective=objective, task_labels=task_labels,
            fields=fields, display=model.model if model is not None else None,
        )
        # Derived Model patches append to an ordered copy. Report a Task
        # refusal at the original named edit without changing request encoding.
        if isinstance(original, dict):
            named = original.get("variation")
            params = varied.get("params")
            if isinstance(named, dict) and isinstance(params, dict) and isinstance(params.get("variation"), list):
                return _map_problem(result, lambda problem: _authored_variation_problem(problem, tuple(sorted(named))))
        return result

    def initial_model_source(
        self, reference: InitialModelReference, document: RootDocument, differences: tuple[SetField, ...],
    ) -> InitialModelSource:
        from feedbax.compiler.model_attachment import lower_model_difference_values, resolve_effective_model

        components = self.registries.components
        source = authored_document_input(reference, document, components=components)
        assert isinstance(source, InitialModelSource)
        if not differences:
            return source
        model = resolve_effective_model(
            source.document, components, lower_model_difference_values(source.document, components, differences),
            functions=self.registries.expression_functions,
        )
        return source.model_copy(update={"document": model})

    def lower_initial_evaluate(
        self, template: StepComposition, key: RunKey, row: ExpandedRow,
    ) -> tuple[_LoweredRow, dict[str, PlannedInput]]:
        def lower(reader=None) -> _InitialEvaluate:
            objects: dict[str, bytes] = {}
            documents = self.variants[key.variant].documents
            lowered, inputs = self._lower_initial_evaluate(
                template, key, row, _ReadDocuments(documents, reader or documents.get), objects,
            )
            return _InitialEvaluate(lowered, inputs, objects)

        if self.previous is None:
            initial = lower()
        else:
            initial = self.kept_work(
                "initial_rows",
                (key.variant, key.step),
                key,
                (
                    template.row_basis,
                    _row_stamp(row, template),
                    to_json((
                        dict(template.inputs),
                        tuple(row.coordinates.items()),
                        {name: value.model_dump(mode="json")
                         for name, value in self.set_fields(key.variant, key.step).items()},
                    )),
                ),
                self.authored_inputs[key.variant],
                lower,
            )
        self.documents.update(initial.objects)
        return initial.lowered, dict(initial.inputs)

    def _lower_initial_evaluate(
        self, template: StepComposition, key: RunKey, row: ExpandedRow,
        documents: _ReadDocuments, objects: dict[str, bytes],
    ) -> tuple[_LoweredRow, dict[str, PlannedInput]]:
        resolved = self.resolve_row(template, key, row, documents.get)
        if isinstance(resolved, ProjectDiagnostic):
            return _LoweredRow(None, (replace(resolved, variant=key.variant),), resolved=False), {}
        lowered, inputs = self._lower_initial_resolved(template, key, row, resolved, documents, objects)
        return replace(lowered, set_fields=resolved.set_fields), inputs

    def _lower_initial_resolved(
        self, template: StepComposition, key: RunKey, row: ExpandedRow, resolved: ResolvedStep,
        documents: _ReadDocuments, objects: dict[str, bytes],
    ) -> tuple[_LoweredRow, dict[str, PlannedInput]]:
        from feedbax.compiler.model_document import ModelCompilationProblem, complete_model_fields
        from feedbax.compiler.set_fields import SetFieldProblem
        from feedbax.execution.trial_resolution import evaluation_conditions, model_compilation_problems
        from feedbax.contracts.rollout import CannotRun
        from feedbax.tasks.registry import resolve_python_task_instance
        from feedbax.tasks.document import DocumentTask
        from feedbax.training.evaluation_variant import resolve_evaluation_variant

        path = "inputs.subject"
        fields = resolved.set_fields
        document_ids = resolved.document_ids
        document_uses = resolved.document_uses | frozenset(field.axis.set for field in fields.values())
        components = self.registries.components
        followed = frozenset()
        replica_ids = ()
        pinned = None
        model_document = None
        try:
            if resolved.payload.get("evaluation_type") != ROLLOUT_TYPE:
                raise ValueError("An initial Model subject requires a rollout Evaluate")
            subject_ref = resolved.inputs["subject"]
            model_document = reference_model(subject_ref, documents.get)
            model_document = model_document[0] if model_document is not None else None
            payload, differences = _model_differences(resolved.payload)
            subject_document = resolved.input_documents["subject"]
            if isinstance(subject_ref, LoadedModelReference):
                source = authored_document_input(subject_ref, subject_document)
                assert isinstance(source, ImportedModelSource)
                imported = self.read_imported_model(subject_ref, subject_document, source)
                model, replica_ids = imported.model, imported.replica_ids
                pinned = model
                navigation = LoadedModelDocument.model_validate(subject_document.payload).model
                if (
                    EVALUATION_MODEL not in document_ids and not navigation.unresolved and navigation.pointer is None
                    and (nav := documents.get(navigation.document)) is not None
                    and nav.schema_id == STORED_MODEL_DOCUMENT_SCHEMA_ID
                ):
                    followed = frozenset({navigation.document})
                    document_ids = {**document_ids, EVALUATION_MODEL: navigation.document}
                    document_uses |= followed
            else:
                assert isinstance(subject_ref, InitialModelReference)
                if (unregistered := _unregistered_leaf(subject_document.payload, ("inputs", "subject"), components)):
                    document, document_path = _payload_document(unregistered.path, document_ids, {})
                    return _LoweredRow(None, (ProjectDiagnostic(
                        ResolutionCode.INVALID_PAYLOAD, unregistered.path, missing_declaration("component", unregistered.type_key),
                        key.step, row=key.row, variant=key.variant, document=document, document_path=document_path,
                        model_address=unregistered.address, missing_key=unregistered.type_key,
                    ),)), {}
                source = self.initial_model_source(subject_ref, subject_document, differences)
                model = source.document
                differences = ()
                # Set sweep resolution can also expose the same row's patched initial Model in the Model slot.
                if payload.get("trial_documents") == {"model": subject_document.payload}:
                    payload = {name: value for name, value in payload.items() if name != "trial_documents"}
            effective_model = model
            written = ()
            if isinstance(subject_ref, LoadedModelReference) and "trial_documents" in payload:
                path = EVALUATION_MODEL
                slots = payload["trial_documents"]
                payload = {name: value for name, value in payload.items() if name != "trial_documents"}
                if not isinstance(slots, dict) or slots.keys() != {"model"}:
                    raise ValueError("A Loaded Model rollout takes its Task from its Task input.")
                effective_model = read_payload(StoredModelDocument, slots["model"]).lower(components)
                if effective_model != model:
                    written = _written_model_addresses(row, document_ids.get(EVALUATION_MODEL))
            step_seconds = self.evaluated_step_seconds(effective_model, differences)
            functions = self.registries.expression_functions
            tasks = self.registries.python_tasks
            path = "inputs.task"
            task_ref = template.inputs.get("task")
            if not isinstance(task_ref, TaskDocumentReference):
                raise ValueError("Declare the Task document for the initial Model rollout")
            task_document = resolved.input_documents["task"]
            if task_document.schema_id == PYTHON_TASK_SCHEMA_ID:
                selection = PythonTaskSelection.model_validate(task_document.payload)
                if isinstance(unresolved := resolve_python_task_instance(selection, tasks), tuple):
                    # The Task's conditions are unknown, so its trial rule does not lower to a request.
                    return _LoweredRow(
                        None, (), problems=_trial_problems(unresolved, None, initial=True),
                        document_ids=document_ids, document_uses=document_uses, pinned_model=pinned,
                    ), {}
            task = authored_document_input(task_ref, resolved.input_documents["task"], python_tasks=tasks)
            assert isinstance(task, (TaskDocument, PythonTaskSelection))
            sources: dict[str, DocumentInput] = {
                "subject": source,
                "task": task.with_paired_epoch_steps(step_seconds) if isinstance(task, TaskDocument) else task,
            }
            objective = None
            if (entry := resolved.input_documents.get("objective")) is not None:
                path = "inputs.objective"
                objective = _EvaluationObjective.lower(entry)
                sources["objective"] = objective.lowered
            path = "payload.params"
            raw = payload["params"]
            if not isinstance(raw, dict) or "trial_set" not in raw or "trials" in raw:
                raise ValueError("Declare a trial-set rule for managed Evaluate")
            if problem := _authored_graph_variation_problem(key, payload):
                return _LoweredRow(None, (problem,), pinned_model=pinned), {}
            stored_task = (
                read_payload(StoredTaskDocument, task_document.payload) if isinstance(task, TaskDocument) else None
            )
            edits = self.evaluation_task_edits(raw, task, stored_task, step_seconds, step_seconds)
            raw, task_origins, authored_task = edits.applied(raw), edits.origins, edits.task
            payload = payload | {"params": raw}
            settings = self.rollout_settings(raw)
            runtime_model = complete_model_fields(model, components).with_keyed_root_ports()
            paired = self.trial_pairs.pair(
                runtime_model, task, components, functions,
                python_tasks=tasks, input_bindings=settings.input_bindings, keyed_root_ports=True,
                task_labels=(task_labels := _task_field_labels(authored_task, row.set_variable_labels)),
            )
            source_graph = None if isinstance(paired, tuple) else paired.lowered.graph
            if source_graph is not None and (learned := self.learned_difference(source_graph, effective_model, (
                *(item.address for item in differences), *written,
            ))) is not None:
                changed, detail = learned
                return _LoweredRow(None, (self.locate_sweep_problem(_model_difference_problem(
                    key, document_ids.get(EVALUATION_MODEL), changed, detail,
                ), template, key, row),), document_ids=document_ids, document_uses=document_uses, pinned_model=pinned), {}
            if (effective_model != model or differences) and not isinstance(paired, tuple):
                if misfit := self.values_without_place(
                    source_graph, model, effective_model, task, settings.input_bindings, documents.get,
                    prototypes=paired.prototypes, differences=differences,
                ):
                    component, detail = misfit
                    changed = _changed_in(component, (*(item.address for item in differences), *written))
                    return _LoweredRow(None, (self.locate_sweep_problem(_model_difference_problem(
                        key, document_ids.get(EVALUATION_MODEL), changed, detail, path=EVALUATION_MODEL if changed is None else None,
                    ), template, key, row),), document_ids=document_ids, document_uses=document_uses, pinned_model=pinned), {}
            set_origins = {}
            if fields or differences or effective_model != model:
                payload, settings, attached = self.evaluate_model_variation(
                    key, payload, settings, model, effective_model, differences, task, documents.get,
                    source_graph=source_graph, task_labels=task_labels, fields=fields,
                )
                set_origins = attached.set_origins
                raw = payload["params"]
            unpaired = paired if isinstance(paired, tuple) else paired.problems
            refusals = _trial_problems(_authored_family_problems(unpaired, task=stored_task), model, initial=True)
            effective_task = task
            conditions = evaluation_conditions(task, tasks) if isinstance(task, PythonTaskSelection) else ()
            # What the subject's own Model lacks is nothing to an Evaluate of another.
            if source_graph is not None and (not unpaired or effective_model != model):
                variant = resolve_evaluation_variant(
                    source_graph, task, settings.variation, components=components,
                )
                if task_origins:
                    variant = _restore_evaluation_task_origins(variant, task_origins)
                if variant.task != task or variant.graph != source_graph or variant.ports:
                    paired = self.trial_pairs.pair(
                        runtime_model, variant.task, components, functions,
                        python_tasks=tasks, input_bindings=settings.input_bindings, graph_override=variant.evaluated,
                        keyed_root_ports=True, task_labels=task_labels,
                        input_labels={port.id: port.name for port in effective_model.ports.inputs},
                    )
                    refusals = ()
                    effective_task = variant.task
                    conditions = evaluation_conditions(effective_task, tasks) if isinstance(effective_task, PythonTaskSelection) else ()
                    if isinstance(paired, tuple) or paired.problems:
                        problems = paired if isinstance(paired, tuple) else paired.problems
                        authored_problems = _authored_family_problems(
                            problems, task=authored_task,
                        )
                        refusals = tuple(
                            RunProblem(
                                _expression_refusal(
                                    authored, _set_placement(problem, set_origins)
                                    or (pointer(("inputs", *authored.path)) if authored is not problem
                                        else _evaluated_place(
                                            variant.task_refusal(problem).path, problem,
                                            named=effective_model != model, task="/inputs/task",
                                        )),
                                ),
                                problem.model_address,
                            )
                            for problem, authored in zip(problems, authored_problems, strict=True)
                        )
            if objective is not None and not isinstance(paired, tuple) and not paired.problems:
                refusals += objective.problems(
                    paired.document, self.objective_in_trials(objective.lowered, paired, documents.get),
                )
            cohort = paired.task if not isinstance(paired, tuple) and isinstance(paired.task, DocumentTask) else effective_task
            trials = resolve_trial_ids(raw["trial_set"], cohort, python_conditions=conditions)
            assert isinstance(trials, tuple)
            payload = payload | {"params": raw}
            inputs = {role: _plan_document_content(value, objects, components=self.registries.components) for role, value in sources.items()}
            narrowed = _encode_row(
                key, "evaluate", payload, inputs, self.encode_request,
                self.rollout_parameters, self.prepare_train_trial, document_ids, self.registries.python_tasks, self.registries.training_methods,
                self.registries.components, self.registries.synthesis_methods,
            )
            problems = (*refusals, *narrowed.problems) if narrowed.request is not None else narrowed.problems
            labels = {}
            task_document = effective_task if isinstance(effective_task, TaskDocument) else None
            axis_labels, trial_names, value_names, _ = self.trial_names(
                key.variant, authored_task, task_document, conditions, fields, documents.get,
            )
            if not isinstance(paired, tuple) and not paired.problems:
                labels = _task_variable_labels(paired.task.interface.variables, authored_task) | task_labels.variables
                labels.update(axis_labels)
            evaluation = _evaluation_field_port(
                paired, None, components=components,
                objective=objective.lowered if objective is not None else None,
                compiled=self.objective_in_trials(objective.lowered, paired, documents.get)
                if objective is not None else None,
                trials=trials, task=effective_task, task_labels=task_labels,
                variable_labels=labels, replicate=replica_coordinate(replica_ids) if len(replica_ids) > 1 else None,
                copies=max(len(replica_ids), 1),
                display=self.display_model(subject_document, effective_model, documents.get),
                value_labels=trial_coordinate_value_names(
                    value_names, dimension="trial", ids=trials, parts=trial_names,
                ),
            ) if not isinstance(paired, tuple) and not paired.problems and not refusals else None
            return replace(
                narrowed, document_ids=document_ids, document_uses=document_uses,
                problems=self.locate_sweep_run_problems(problems, template, key, row),
                pinned_model=pinned,
                followed_documents=followed,
                evaluation_trials=trials,
                trial_names=trial_names,
                evaluation=evaluation,
                task_variable_labels=labels,
            ), inputs
        except SetFieldProblem as error:
            return _LoweredRow(
                None, (), problems=(RunProblem(self.set_field_invalid(key, model_document, error)),),
                document_ids=document_ids, document_uses=document_uses,
                pinned_model=pinned,
                followed_documents=followed,
            ), {}
        except ModelCompilationProblem as error:
            problems = _trial_problems(model_compilation_problems(error), None, initial=True)
            return _LoweredRow(
                None, (), problems=self.locate_sweep_run_problems(problems, template, key, row),
                document_ids=document_ids, document_uses=document_uses, pinned_model=pinned,
            ), {}
        except StoredTaskDraftError as error:
            return _LoweredRow(None, (_task_draft_problem(
                key, error, "inputs.task", document_ids, resolved.document_pointers,
            ),), document_ids=document_ids, document_uses=document_uses, pinned_model=pinned), {}
        except FamilyProblem as error:
            return _LoweredRow(None, (_objective_family_problem(
                key, error, "inputs.objective", document_ids, resolved.document_pointers,
            ),), document_ids=document_ids, document_uses=document_uses, pinned_model=pinned), {}
        except (KeyError, OSError, ValueError) as error:
            return _LoweredRow(None, (ProjectDiagnostic(
                ResolutionCode.INVALID_PAYLOAD,
                error.path if isinstance(error, CannotRun) else path,
                error.reason if isinstance(error, CannotRun) else diagnostic_detail(error),
                key.step, row=key.row, variant=key.variant, document=resolved.document_ids.get(path),
            ),), document_ids=document_ids, document_uses=document_uses, pinned_model=pinned), {}

    def read_imported_model(
        self, reference: LoadedModelReference, document: RootDocument, source: ImportedModelSource,
    ) -> ResolvedImportedModel:
        if self.readers.imported_model is None:
            raise ValueError("A Loaded Model must resolve from the project Store.")
        loaded = LoadedModelDocument.model_validate(document.payload)
        key = reference.source.document
        return self.readers.imported_model(LoadedModelRead(key, loaded.archive_path(key), source))

    def lower_best_evaluate(
        self, key: RunKey, payload: Payload, subject: PlannedInput, rank: BestRank, has_differences: bool,
        document_ids: Mapping[str, str], read: Callable[[str], Document | None],
        row: ExpandedRow, *, objective: _EvaluationObjective | None,
        fields: Mapping[str, TrialSetField],
    ) -> Payload | ProjectDiagnostic | _EvaluatePayload:
        def problem(detail: str) -> ProjectDiagnostic:
            return ProjectDiagnostic(
                ResolutionCode.BAD_REFERENCE, subject.best_path, detail, key.step,
                row=key.row, variant=key.variant,
            )

        if payload.get("evaluation_type") != ROLLOUT_TYPE:
            return problem("Best requires managed rollout Evaluate.")
        common = None
        unpaired = None
        trial_names = None
        evaluation_trials = None
        variable_labels: set[tuple[str, str]] | None = None
        evaluations: list[EvaluationFields] = []
        candidate_tasks: dict[RequestId, object] = {}
        for producer, candidate in zip(subject.candidates, rank.candidates, strict=True):
            model = self.model_sources.get(producer)
            name = f"{producer.variant}/{producer.step}/{producer.row}"
            if model is None or model.evaluation_graph is None:
                message = model.evaluation_problem.detail if model and model.evaluation_problem else "no managed Model and Task"
                return problem(f"Best candidate {name}: {message}")
            if refusal := _authored_graph_variation_problem(key, payload):
                return refusal
            lowered = self.lower_evaluate_payload(
                key, payload, model, candidate, has_differences, document_ids, read, row,
                objective=objective, fields=fields,
            )
            if isinstance(lowered, ProjectDiagnostic):
                return replace(lowered, detail=f"Best candidate {name}: {lowered.detail}")
            if isinstance(lowered, _EvaluatePayload):
                if evaluation_trials is not None and lowered.evaluation_trials != evaluation_trials:
                    return problem(f"Best candidate {name} resolves a different Evaluate definition or trial order.")
                evaluation_trials = lowered.evaluation_trials
                if trial_names is None:
                    trial_names = lowered.trial_names
                labels = set(lowered.task_variable_labels.items())
                variable_labels = labels if variable_labels is None else variable_labels & labels
                if lowered.problems:
                    unpaired = unpaired or replace(
                        lowered, problems=tuple(
                            replace(problem, detail=f"Best candidate {name}: {problem.detail}") for problem in lowered.problems
                        ),
                    )
                if lowered.payload is None:
                    assert unpaired is not None
                    return unpaired
                if lowered.evaluation is not None:
                    evaluations.append(lowered.evaluation)
                lowered = lowered.payload
            try:
                parameters = RolloutParameters.model_validate(lowered["params"])
            except (KeyError, ValueError) as error:
                return problem(f"Best candidate {name}: {diagnostic_detail(error)}")
            remaining = []
            task = None
            for _, edit in authored_variation(parameters.variation):
                if edit.path == "task" and edit.op == "replace":
                    task = edit.value
                else:
                    remaining.append(edit.encoded(stated=True))
            if candidate.request_id in candidate_tasks and not same_typed_value(candidate_tasks[candidate.request_id], task):
                return problem(f"Best candidate {name} is the Train request of another candidate but has another Task.")
            candidate_tasks[candidate.request_id] = task
            lowered = lowered | {"params": lowered["params"] | {"variation": freeze_json(remaining)}}
            if common is not None and not same_typed_value(common, lowered):
                return problem(f"Best candidate {name} resolves a different Evaluate definition or trial order.")
            common = lowered
        assert common is not None
        if any(task is not None for task in candidate_tasks.values()):
            params = common["params"]
            first, *_ = candidate_tasks.values()
            if all(same_typed_value(task, first) for task in candidate_tasks.values()):
                params["variation"] = [{"op": "replace", "path": "task", "value": first}, *params["variation"]]
            else:
                params["best_variant_tasks"] = {
                    request: task for request, task in candidate_tasks.items() if task is not None
                }
        return _EvaluatePayload(
            common, unpaired.problems if unpaired is not None else (),
            _shared_evaluation(evaluations) if len(evaluations) == len(subject.candidates) else None,
            trial_names,
            dict(variable_labels or ()),
            evaluation_trials or (),
        )

    def lower_evaluate_trials(
        self, key: RunKey, payload: Payload, reference: object, model_source: _ModelSource | None,
        *, settings: RolloutSettings | None = None, set_origins: SetOrigins | None = None,
        task_origins: Mapping[tuple[str, ...], str], authored_task: StoredTaskDocument | None, read: Callable[[str], Document | None],
        objective: _EvaluationObjective | None, task_labels: TaskFieldLabels, fields: Mapping[str, TrialSetField],
        display: ModelDocument | None = None,
    ) -> Payload | ProjectDiagnostic | _EvaluatePayload:
        """Resolve the trials and fields of a rollout. ``display`` is the Model that labels its outputs, where the
        Evaluate names one."""
        from feedbax.compiler.evaluated_model import has_input
        from feedbax.compiler.interface_part import interface_model
        from feedbax.execution.trial_resolution import resolve_python_task
        from feedbax.tasks.document import DocumentTask
        from feedbax.contracts.rollout import CannotRun
        from feedbax.training.evaluation_variant import resolve_evaluation_task, resolve_evaluation_variant

        if (
            payload.get("evaluation_type") != ROLLOUT_TYPE or not isinstance(reference, ProductRef)
            or model_source is None or model_source.evaluation_graph is None
        ):
            return payload
        source = self.evaluation_source_spec(reference)
        if source is None:
            return payload
        source_documents = source.trial_documents.product_documents()
        raw = payload.get("params")
        if not isinstance(raw, dict):
            return payload
        location = "trial_set"
        try:
            if "trial_set" not in raw or "trials" in raw:
                raise ValueError("Declare a trial-set rule for managed Evaluate.")
            if settings is None:
                settings = self.rollout_settings(raw)
            documents = source_documents
            authored = model_source.trial
            if authored is not None and isinstance(authored.task, TaskDocument):
                documents = documents.model_copy(update={"task": authored.task, "input_bindings": authored.input_bindings})
            variant = resolve_evaluation_variant(
                model_source.evaluation_graph, documents.task_source, settings.variation,
                components=self.registries.components,
            )
            trained_bindings = {
                port: signal for port, signal in documents.input_bindings.items() if has_input(variant.graph, port)
            }
            if task_origins:
                variant = _restore_evaluation_task_origins(variant, task_origins)
            refusals = ()
            paired_task = None
            functions = self.registries.expression_functions
            pairing = self.trial_pairs.pair(
                documents.model, variant.task, self.registries.components, functions,
                python_tasks=self.registries.python_tasks, input_bindings=trained_bindings | settings.input_bindings,
                graph_override=variant.evaluated, task_labels=task_labels,
                input_labels={port.id: port.name for port in (display or model_source.model).ports.inputs},
            )
            problems = pairing if isinstance(pairing, tuple) else pairing.problems
            if problems:
                authored_problems = _authored_family_problems(
                    problems, task=authored_task,
                )
                refusals = tuple(
                    ProjectDiagnostic(
                        ResolutionCode.INVALID_PAYLOAD,
                        _set_placement(problem, set_origins) or (
                            pointer(authored.path) if authored is not problem
                            else _evaluated_place(variant.task_refusal(problem).path, problem, named=display is not None)
                        ),
                        authored.reason if display is None or problem.model_address is None
                        or problem.path[:2] == ("model", "inputs")
                        else _naming_component(
                            display, problem.model_address, authored.reason, self.registries.components,
                        ),
                        key.step, row=key.row, variant=key.variant, model_address=problem.model_address,
                    )
                    for problem, authored in zip(problems, authored_problems, strict=True)
                )
            else:
                assert not isinstance(pairing, tuple)
                paired_task = pairing.task
                if objective is not None:
                    refusals = tuple(ProjectDiagnostic(
                        ResolutionCode.INVALID_PAYLOAD, problem.path, problem.refusal.text(), key.step,
                        row=key.row, variant=key.variant, model_address=problem.model_address,
                    ) for problem in objective.problems(
                        pairing.document, self.objective_in_trials(objective.lowered, pairing, read),
                    ))
            compiled_task = paired_task if paired_task is not None else self.evaluation_task(model_source)
            variables = compiled_task.interface.variables if compiled_task is not None else ()
            if paired_task is not None:
                conditions, signals = paired_task.condition_ids, paired_task.interface.signals
            elif isinstance(variant.task, TaskDocument):
                conditions, signals = variant.task.condition_ids, variant.task.signals
            else:
                template = resolve_python_task(variant.task, self.registries.python_tasks)
                if isinstance(template, tuple):
                    if refusals:
                        return _EvaluatePayload(None, refusals)
                    raise ValueError(template[0].reason)
                conditions = template.condition_ids
                signals = tuple(ScopedValue(id=name, name=name, type=type_, level=Level.STEP)
                                for name, type_ in template.signals.items())
            cohort = paired_task if isinstance(paired_task, DocumentTask) else variant.task
            trial_rule = raw["trial_set"]
            # A compiled Task is the pairing's own, kept with the trials so that its identity names it. Only a Python
            # Task's conditions are not its own.
            _, trials, trials_key = self.share(
                ("trial ids", content_key(trial_rule), id(cohort) if cohort is paired_task else content_key(cohort),
                 content_key(conditions) if isinstance(cohort, PythonTaskSelection) else None),
                read, lambda _: (cohort, ids := resolve_trial_ids(trial_rule, cohort, python_conditions=conditions),
                                 content_key(ids)),
            )
            assert isinstance(trials, tuple)
            params = dict(raw)
            if authored is not None and isinstance(authored.task, TaskDocument):
                # Evaluate's Task can change implicit assignments. Send those differences to the worker, whose
                # Train admission fixes the original pairing by ID.
                resolved = documents.resolved_signal_bindings(
                    {signal.id for signal in signals}, settings.input_bindings,
                )
                runtime_task = resolve_evaluation_task(source_documents.task_source, settings.variation)
                runtime_signals = runtime_task.signals if isinstance(runtime_task, TaskDocument) else signals
                runtime = source_documents.resolved_signal_bindings({
                    signal.id for signal in runtime_signals
                })
                overrides = {
                    key: value for key, value in resolved.items() if (key not in runtime or runtime[key] != value)
                    and (key in settings.input_bindings or has_input(variant.graph, key))
                }
                if overrides:
                    params["input_bindings"] = overrides
                else:
                    params.pop("input_bindings", None)
            lowered = payload | {"params": params}
            replicate = (
                replica_coordinate()
                if isinstance(source, DocumentTrainingRequestSpec) and source.training_config.replicates > 1 else None
            )
            update_axis = rollout_update_axis(reference)
            labels = _task_variable_labels(variables, authored_task) | task_labels.variables
            task_document = variant.task if isinstance(variant.task, TaskDocument) else None
            axis_labels, trial_names, value_names, names_key = self.trial_names(
                key.variant, authored_task, task_document, conditions, fields, read,
            )
            labels.update(axis_labels)
            value_labels, value_labels_key = self.share(
                ("trial value labels", names_key, trials_key), read,
                lambda _: (labels := trial_coordinate_value_names(
                    value_names, dimension="trial", ids=trials, parts=trial_names,
                ), content_key(labels)),
            )
            replicates = source.training_config.replicates if isinstance(source, DocumentTrainingRequestSpec) else 1
            updates = len(reference.select.updates) if (
                isinstance(reference, ProductRef) and isinstance(reference.select, UpdateSeriesMember)
            ) else 1
            if not isinstance(pairing, tuple) and not refusals:
                scored = objective.lowered if objective is not None else source_documents.objective
                compiled = self.objective_in_trials(
                    scored, pairing, read, inherited=objective is None,
                ) if scored is not None else None
                shown = display or model_source.model
                _, evaluation = self.share(
                    ("evaluation port", id(pairing.model), id(pairing.task), content_key(interface_model(pairing.document)),
                     update_axis, content_key(scored), objective is None, trials_key, content_key(variant.task),
                     to_json(task_labels), content_key(labels), value_labels_key, replicates, updates,
                     content_key(interface_model(shown))),
                    read,
                    lambda _: (pairing, _evaluation_field_port(
                        pairing, update_axis,
                        components=self.registries.components,
                        objective=scored, compiled=compiled, trials=trials, task=variant.task,
                        task_labels=task_labels, variable_labels=labels, replicate=replicate,
                        copies=replicates * updates, value_labels=value_labels, display=shown,
                    )),
                )
            else:
                evaluation = None
            return _EvaluatePayload(lowered, refusals, evaluation, trial_names, labels, trials)
        except ValueError as error:
            return ProjectDiagnostic(
                ResolutionCode.INVALID_PAYLOAD,
                error.path if isinstance(error, CannotRun) else f"payload.params.{location}",
                error.reason if isinstance(error, CannotRun) else diagnostic_detail(error), key.step,
                row=key.row, variant=key.variant,
            )

    def trial_names(
        self, variant: str, authored_task: StoredTaskDocument | None, task: TaskDocument | None,
        conditions: tuple[str, ...], fields: Mapping[str, TrialSetField], read: Callable[[str], Document | None],
    ) -> tuple[Mapping[str, str], TrialNameParts, TrialValueNames, Hashable]:
        """The labels of the axes the Sets in an Evaluate's trials add, the name of each trial, those of its values, and
        a key of the last two. The trials of a Python Task, whose ``task`` is None, are its numbered ``conditions``."""
        def named(read: Callable[[str], Document | None]):
            parts = trial_name_parts(authored_task, task, read)
            values = trial_value_names(authored_task, task, read)
            return listed_set_axis_labels(task, read, fields), parts, values, content_key((parts, values))

        if task is None:
            return {}, numbered_trial_parts(conditions), {}, content_key(conditions)
        return self.share(
            ("trial names", variant, content_key(authored_task), content_key(task), content_key(fields)), read, named,
        )

    def evaluation_source_documents(self, reference: ProductRef) -> TrialDocuments | None:
        source = self.evaluation_source_spec(reference)
        return source.trial_documents.product_documents() if source is not None else None

    def evaluation_source_spec(self, reference: ProductRef) -> DocumentTrainingRequestSpec | SynthesisRequestSpec | None:
        if (terminal := self.terminal_sources.get(reference.request_id)) is not None:
            return terminal.train
        if reference.request_id not in self.requests:
            return None
        producer = self.decoded_spec(reference.request_id)
        return producer if isinstance(producer, (DocumentTrainingRequestSpec, SynthesisRequestSpec)) else None

    def decoded_spec(self, request_id: RequestId) -> RequestSpec:
        """The decoded form of a request, decoded once for the compiles that hold it."""
        if (spec := self.decoded_specs.get(request_id)) is None:
            decoded = self.shared_maps.decoded_specs
            if (spec := decoded.get(request_id)) is None:
                spec = decoded[request_id] = request_identity.restore_encoded_spec(
                    self.requests[request_id], self.documents.__getitem__,
                )
            self.decoded_specs[request_id] = spec
        return spec

    def set_field_invalid(self, key: RunKey, model: str | None, error: SetFieldProblem) -> refusal_codes.SetFieldInvalid:
        """The refusal of a run's use of a Set in trials, at the Set's use, naming ``model``, the Model document the
        run was checked against; a run's Model without a document is named by its step."""
        place = ("set_fields", error.axis)
        if error.condition:
            place = (*place, "condition")
        elif error.entry is not None:
            place = (*place, "entries", error.entry, *error.member_path)
        project = self.variants[key.variant]
        name = member_name(project.documents, model) if model is not None else member_name(project.steps, key.step)
        return refusal_codes.SetFieldInvalid(model=name, detail=str(error), at=_at(pointer(place)))

    def evaluate_model_variation(
        self, key: RunKey, payload: Payload, settings: RolloutSettings, source: ModelDocument, evaluated: ModelDocument,
        differences: tuple[SetField, ...], task: TaskSource,
        read: Callable[[str], Document | None], *, source_graph: GraphSpec | None, task_labels: TaskFieldLabels,
        fields: Mapping[str, TrialSetField],
    ) -> tuple[Payload, RolloutSettings, LoweredEvaluateAttachments]:
        """Lower an Evaluate's authored Model and Set fields to qualified rollout edits: the payload and its
        ``settings`` with those edits."""
        from feedbax.compiler.model_attachment import lower_evaluate_attachments, lower_model_difference_values
        from feedbax.compiler.set_fields import SetFieldProblem, TaskFieldLabels
        from feedbax.training.evaluation_variant import resolve_evaluation_task

        params = payload.get("params")
        assert isinstance(params, dict)
        prior = settings.variation
        edits = tuple(prior[name] for name in sorted(prior)) if isinstance(prior, dict) else prior
        chosen_task = resolve_evaluation_task(task, edits)
        if fields and not isinstance(chosen_task, TaskDocument):
            axis, field = next(iter(fields.items()))
            raise SetFieldProblem(axis, field.axis.set, None, "A Set field needs a Task document.")
        components = self.registries.components

        def attach(read: Callable[[str], Document | None]):
            labels = TaskFieldLabels(
                dict(task_labels.variables), dict(task_labels.signals), dict(task_labels.interventions),
            )
            attached = lower_evaluate_attachments(
                source.with_keyed_root_ports(), evaluated.with_keyed_root_ports(), None,
                components, lower_model_difference_values(evaluated, components, differences),
                functions=self.registries.expression_functions,
                source_graph=source_graph,
                trained_task=task if isinstance(task, TaskDocument) else None,
                evaluated_task=chosen_task if isinstance(chosen_task, TaskDocument) else None,
                sets=(fields, read) if fields else None, labels=labels,
            )
            variation = (*edits, *attached.edits)
            if attached.task is not None and attached.task != chosen_task:
                evaluated_task, step = attached.task, attached.model.step_seconds
                variation = (*variation, self.share(
                    ("task edit", content_key(evaluated_task), content_key(step)), read,
                    lambda _: OverridePatch(path="task", op="replace", value=evaluated_task.for_execution(
                        step_seconds=step,
                    ).encoded()),
                ))
            stored = freeze_json([edit.encoded(stated=True) for edit in variation])
            return attached, labels, variation, stored

        # The lowering adds the labels of what it adds to the Task; rows that share it add the same.
        attached, labels, variation, stored = self.share(
            ("attachments", key.variant, content_key(source), content_key(evaluated), content_key(differences),
             content_key(task), content_key(edits), content_key(source_graph), content_key(fields),
             to_json(task_labels)),
            read, attach,
        )
        task_labels.variables.update(labels.variables)
        task_labels.signals.update(labels.signals)
        task_labels.interventions.update(labels.interventions)
        if variation == edits:
            return payload, settings, attached
        return (
            payload | {"params": params | {"variation": stored}},
            settings.model_copy(update={"variation": variation}),
            attached,
        )

    def values_without_place(
        self, graph: GraphSpec, subject: ModelDocument, named: ModelDocument, task: TaskSource,
        bindings: Mapping[str, str | None], read: Callable[[str], Document | None],
        prototypes: Mapping[tuple[str, str], object] | None = None, differences: tuple[SetField, ...] = (),
    ) -> tuple[tuple[str, ...], str] | None:
        """The component at which the learned values of ``graph``, the subject run's, do not go into the Model ``named``
        with the run's own field ``differences``, and why, or None.

        ``prototypes`` are the inputs a graph not yet resolved is resolved for."""
        from feedbax.application.task_signals import matched_task_inputs, model_task_signals
        from feedbax.compiler.checkpoint_fit import learned_values_place
        from feedbax.compiler.model_attachment import lower_model_difference_values, resolve_effective_model, without_interventions
        from feedbax.compiler.model_document import complete_model_fields, lower_model_document, model_input_prototypes
        from feedbax.compiler.resolution import resolve_graph_parameters

        components = self.registries.components

        def check(_read: Callable[[str], Document | None]) -> tuple[tuple[str, ...], str] | None:
            evaluated = resolve_effective_model(
                named, components, lower_model_difference_values(named, components, differences),
                functions=self.registries.expression_functions,
            ) if differences else named
            # An intervention changes no shape, and its window lowers only with a Task.
            model = complete_model_fields(without_interventions(evaluated.with_keyed_root_ports()), components)
            lowered = lower_model_document(model, components)
            bound = matched_task_inputs(model, model_task_signals(task, self.registries.python_tasks), bindings)
            supplied = model_input_prototypes(lowered.graph, model, {port.name: signal.type for port, signal in bound})
            place = resolve_graph_parameters(lowered.graph, supplied, components, allow_incomplete=True).graph
            source = graph if prototypes is None else resolve_graph_parameters(
                graph, prototypes, components, allow_incomplete=True,
            ).graph
            if (found := learned_values_place(source, place, components)) is None:
                return None
            label = _component_label(subject if found.held else evaluated, found.path)
            if not found.held:
                return found.path, f"No values for {label}."
            return found.path, {
                "absent": f"No place for {label}.",
                "type": f"{label} is another type of component here.",
                "revision": f"{label} is another revision of its component here.",
                "shape": f"The values of {label} have other shapes here.",
                "dtype": f"The values of {label} have another number type here.",
            }[found.reason]

        return self.share(
            ("values place", content_key(graph), content_key(subject), content_key(named), content_key(task), to_json(bindings),
             content_key(differences), prototypes is None),
            read, check,
        )

    def learned_difference(
        self, graph: GraphSpec, evaluated: ModelDocument, changed: tuple[ModelAddress, ...],
    ) -> tuple[ModelAddress, str] | None:
        """The first field of those an Evaluate itself ``changed`` that states a value ``graph``, the subject run's,
        learned."""
        from feedbax.compiler.checkpoint_fit import is_learned_value

        components = self.registries.components
        for address in changed:
            element = address.element
            if not (
                isinstance(element, FieldElement) and isinstance(element.parent, ComponentElement)
                and element.path[:1] == ("fields",) and len(element.path) > 1
            ):
                continue
            path, field = (*address.composites, element.parent.id), str(element.path[1])
            if is_learned_value(graph, path, field, components):
                title = _model_field_title(evaluated, address, components)
                label = " · ".join(filter(None, (_component_label(evaluated, path), title)))
                return address, f"{label} is learned, and its value comes from the trained Model."
        return None

    def lower_evaluate_model(
        self, key: RunKey, payload: Payload, model_source: _ModelSource | None, reference: object,
        model: _EvaluationModel | None, read: Callable[[str], Document | None], *, task_labels: TaskFieldLabels,
        fields: Mapping[str, TrialSetField],
    ) -> tuple[Payload, SetOrigins, RolloutSettings] | ProjectDiagnostic | _EvaluatePayload:
        from feedbax.compiler.set_fields import MissingTaskVariable, SetFieldProblem
        from feedbax.compiler.model_document import ModelCompilationProblem, model_input_prototypes
        from feedbax.compiler.resolution import resolve_graph_parameters
        from feedbax.application.task_signals import matched_task_inputs, model_task_signals
        from feedbax.compiler.graph_schema import SchemaValidationIssue, validate_graph_connection_schema
        from feedbax.compiler.interface_part import interface_resolution, interface_resolution_key
        from feedbax.contracts.rollout import CannotRun
        from feedbax.training.evaluation_variant import resolve_evaluation_task, resolve_evaluation_variant

        address = None
        document = model_source.document if model_source is not None else None
        differences: tuple[SetField, ...] = ()
        try:
            stripped, differences = _model_differences(payload)
            if differences:
                address = differences[0].address
            else:
                document = model.document if model is not None else document
            if payload.get("evaluation_type") != ROLLOUT_TYPE:
                raise ValueError("Attachment differences require a rollout Evaluate with an authored Train Model")
            if not isinstance(reference, ProductRef):
                raise ValueError("Attachment differences require a planned Train subject")
            documents = self.evaluation_source_documents(reference)
            if documents is None:
                raise ValueError("Attachment differences require a model-producing request")
            if model_source is None:
                raise ValueError("Attachment differences need a saved Model document")
            components = self.registries.components
            evaluated = model_source.model if model is None else model.model
            params = self.rollout_settings(payload.get("params"))
            source_task = documents.task_source
            if model_source.evaluation_graph is not None and (
                learned := self.learned_difference(model_source.evaluation_graph, evaluated, (
                    *(item.address for item in differences),
                    *(model.changed if model is not None else ()),
                ))
            ) is not None:
                changed, detail = learned
                return _model_difference_problem(
                    key, model.document if model is not None and changed in model.changed else document, changed, detail,
                )
            fitted = (model is not None or differences) and model_source.evaluation_graph is not None
            if fitted and (misfit := self.values_without_place(
                model_source.evaluation_graph, model_source.model, evaluated,
                resolve_evaluation_task(source_task, params.variation), documents.input_bindings | params.input_bindings, read,
                differences=differences,
            )):
                component, detail = misfit
                changed = _changed_in(component, (
                    *(item.address for item in differences), *(model.changed if model is not None else ()),
                ))
                return _model_difference_problem(
                    key, document if model is None else model.document, changed, detail, path=EVALUATION_MODEL if changed is None else None,
                )
            stripped, settings, attached = self.evaluate_model_variation(
                key, stripped, params, model_source.model, evaluated, differences, source_task, read,
                source_graph=model_source.evaluation_graph, task_labels=task_labels, fields=fields,
            )
            if not attached.edits and settings is params:
                return stripped, attached.set_origins, settings
            bindings = documents.input_bindings | params.input_bindings

            def check(
                _read: Callable[[str], Document | None],
            ) -> tuple[LoweredEvaluateAttachments, SchemaValidationIssue | None]:
                effective = resolve_evaluation_variant(
                    attached.before.graph, source_task, settings.variation, components=components,
                )
                signals = model_task_signals(effective.task, self.registries.python_tasks)
                bound = matched_task_inputs(attached.model, signals, bindings)
                prototypes = model_input_prototypes(effective.graph, attached.model, {
                    port.name: signal.type for port, signal in bound
                })
                resolution = resolve_graph_parameters(effective.graph, prototypes, components, allow_incomplete=True)
                part = interface_resolution(resolution)

                def refusal(_read: Callable[[str], Document | None]) -> SchemaValidationIssue | None:
                    return next((issue for issue in validate_graph_connection_schema(
                        part.graph, "/graph", component_registry=components, _resolution=part,
                    ) if issue.severity == "error"), None)

                # An error's reason can state a number, so only a graph without errors shares its check.
                return attached, refusal(read) if resolution.errors else self.share(
                    ("connection schema", interface_resolution_key(part)), read, refusal,
                )

            _, issue = self.share(
                ("evaluated graph", id(attached), content_key(source_task), content_key(settings.variation),
                 to_json(bindings)),
                read, check,
            )
            if issue is not None:
                issue_path = (issue.location or {}).get("path", "/graph")
                address = attached.after.source_address(issue_path) or address
                raise ValueError(issue.message)
            return stripped, attached.set_origins, settings
        except SetFieldProblem as error:
            refusal = self.set_field_invalid(key, model_source.document if model_source is not None else None, error)
            return _EvaluatePayload(None, (ProjectDiagnostic(
                ResolutionCode.INVALID_PAYLOAD, refusal.at.path or "", refusal.detail, key.step, row=key.row,
                variant=key.variant, document=error.set_name, stated=refusal,
            ),))
        except ModelCompilationProblem as error:
            whole = model is not None and not differences
            return _EvaluatePayload(None, tuple(
                _model_difference_problem(
                    key, document, problem.address,
                    _naming_component(model.model, problem.address, problem.reason, self.registries.components)
                    if whole else problem.reason,
                    path="/trial_documents/model" if whole else pointer(problem.address.stored_path()),
                ) for problem in error.problems
            ))
        except MissingTaskVariable as error:
            return _model_difference_problem(key, None, None, str(error), path=EVALUATION_TASK)
        except CannotRun as error:
            return _model_difference_problem(key, document, address, error.reason, path=error.path)
        except ValueError as error:
            detail = diagnostic_detail(error)
        path = pointer(address.stored_path()) if address else EVALUATION_MODEL if not differences else None
        return _model_difference_problem(key, document, address, detail, path=path)

    def compile_step(
        self, variant: str, name: str, active: tuple[tuple[str, str], ...]
    ) -> tuple[_CompiledRun, ...]:
        project = self.variants[variant]
        authored = project.steps[name]
        kind = authored.kind
        step = PlannedStep(
            kind, tuple(authored.group), MappingProxyType(dict(authored.inputs)), label=authored.label,
            guards=authored.guards, keep=step_keep(project.steps, name),
        )
        self.steps[variant, name] = step
        template = self.compose(variant, name)
        if isinstance(template, ProjectDiagnostic):
            self.diagnostics.append(replace(template, variant=variant))
            return ()
        self.steps[variant, name] = replace(
            step, inputs=MappingProxyType(dict(template.inputs)), sweep=template.sweep,
            can_sweep_checkpoint=kind == "evaluate" and checkpoint_sweep_refusal(
                authored.inputs.get("subject"), template.sweep, project_swept=self.project.sweep is not None,
            ) is None,
        )
        sweep = template.sweep
        if sweep is not None:
            axes = tuple(axis for axis, value in sweep.axes.items() if value is not None)
            if axes or any(row is not None for row in sweep.rows.values()):
                self.swept_step_axes[variant, name] = axes
        if kind == "report":
            return self.compile_report_step(variant, name, template, active)
        if kind == "analyze":
            return self.compile_analyze_step(variant, name, template, active)
        if kind == "synthesize":
            return self.compile_synthesize_step(variant, name, template, active)
        record = STEP_KINDS[kind]
        role = record.role
        assert role is not None
        if kind == "evaluate" and (refused := self.models_differ(variant, name, sweep)):
            self.diagnostics.extend(refused)
            return ()
        initial = "model" in role.documents and document_subject(template.inputs.get(role.name))
        roles = {"subject", "task", "objective"} if initial else {declared.name for declared in record.roles}
        dataset_roles = self.training_inputs(variant, template) if kind == "train" else ()
        if dataset_roles:
            roles |= set(dataset_roles)
            missing = [name_ for name_ in dataset_roles if name_ not in template.inputs]
            if missing:
                self.diagnostics.extend(ProjectDiagnostic(
                    ResolutionCode.BAD_REFERENCE, f"inputs.{name_}", "Select the dataset this input reads.",
                    name, variant=variant,
                ) for name_ in missing)
                return ()
        extra_roles = sorted(template.inputs.keys() - roles)
        if extra_roles:
            self.diagnostics.extend(
                ProjectDiagnostic(
                    ResolutionCode.BAD_REFERENCE,
                    f"inputs.{extra}",
                    "unknown input role",
                    name,
                    variant=variant,
                )
                for extra in extra_roles
            )
            return ()
        if kind == "evaluate" and (objective := template.inputs.get("objective")) is not None and not isinstance(
            objective, ObjectiveDocumentReference,
        ):
            self.diagnostics.append(ProjectDiagnostic(
                ResolutionCode.BAD_REFERENCE, "inputs.objective", "Declare an Objective document input",
                name, variant=variant,
            ))
            return ()
        selected = ((), {}, {}) if initial else self.select_input(variant, name, template, role, active)
        if isinstance(selected, ProjectDiagnostic):
            self.diagnostics.append(replace(selected, variant=variant))
            return ()
        members, omissions, subsets = selected
        self.record_subsets(variant, name, subsets)

        def dataset_role_of(dataset_role: str) -> Role:
            return Role(dataset_role, True, "evaluate", "states", gathers=True, operation_outputs=True)

        static = _Selection()
        static.add(role.name, members, role)
        followed: dict[str, FollowedReference] = {}
        for dataset_role in dataset_roles:
            if isinstance(binding := template.inputs.get(dataset_role), FollowedReference):
                followed[dataset_role] = binding
                continue
            chosen_dataset = self.select_input(variant, name, template, dataset_role_of(dataset_role), active)
            if isinstance(chosen_dataset, ProjectDiagnostic):
                self.diagnostics.append(replace(chosen_dataset, variant=variant))
                return ()
            static.add(dataset_role, chosen_dataset[0], dataset_role_of(dataset_role))
            self.record_subsets(variant, name, chosen_dataset[2])
        self.follow_roles(variant, name, static, followed, dataset_role_of)
        if static.problems:
            self.diagnostics.extend(static.problems)
            return ()
        datasets = {dataset_role: static.members[dataset_role] for dataset_role in dataset_roles}
        patched_selections: dict[str, _Selection] = {}

        def select_patched(patched: Mapping[str, InputBinding]) -> _Selection:
            """The step's members with the roles a row's patches bind selected again, and every followed role
            followed again."""
            references = {
                dataset_role: binding for dataset_role in dataset_roles
                if isinstance(binding := patched.get(dataset_role, template.inputs.get(dataset_role)), FollowedReference)
            }
            selection = _Selection()
            for bound in (role.name, *dataset_roles):
                if bound in references:
                    continue
                declared = role if bound == role.name else dataset_role_of(bound)
                if bound not in patched:
                    selection.add(bound, static.members[bound], declared)
                    continue
                chosen = self.select_input(variant, name, template, declared, active, patched[bound])
                if isinstance(chosen, ProjectDiagnostic):
                    selection.problems.append(replace(chosen, variant=variant))
                    continue
                selection.add(bound, chosen[0], declared)
            self.follow_roles(variant, name, selection, references, dataset_role_of)
            return selection

        axis_roles = {
            axis.input for axis in (sweep.axes.values() if sweep is not None else ()) if isinstance(axis, InputAxis)
        }
        by_key = {item.member.key: item for item, _ in members}
        subject = template.inputs.get("subject") if kind == "evaluate" else None
        paired_step = _paired_checkpoint_step(authored, template.inputs.get(role.name))
        if any(subset.conditional for subset in subsets.values()):
            sweep = sweep or Sweep()
            if not any(isinstance(axis, InputAxis) and axis.input == role.name for axis in sweep.axes.values()):
                axis = role.name if role.name not in sweep.axes else next(
                    f"{role.name}-{index}" for index in range(2, len(sweep.axes) + 3)
                    if f"{role.name}-{index}" not in sweep.axes
                )
                sweep = sweep.model_copy(update={"axes": sweep.axes | {axis: InputAxis(input=role.name)}})
                self.swept_step_axes[variant, name] = tuple(sweep.axes)
        listed = template.inputs.get(role.name) if initial else None
        documents: dict[str, tuple[SweepInputMember, ...]] = {}
        if isinstance(listed, list):
            if len(listed) > 1 and role.name not in axis_roles:
                self.diagnostics.append(ProjectDiagnostic(
                    ResolutionCode.BAD_REFERENCE, f"inputs.{role.name}",
                    f"role requires one row; candidates are {', '.join(document_member_keys(listed))}",
                    name, variant=variant,
                ))
                return ()
            documents[role.name] = tuple(
                SweepInputMember(key, label=member_name(project.documents, subject.source.document), document=True)
                for key, subject in zip(document_member_keys(listed), listed, strict=True)
            )
        rows = self.expand_rows(
            variant, name, template, {role.name: members, **datasets}, sweep=sweep, documents=documents,
        )
        if isinstance(rows, ProjectDiagnostic):
            self.report_sweep_problem(rows)
            return ()

        basis = template.row_basis if self.previous is not None else None
        train_rows = _TrainRows() if kind == "train" and len(rows) > 1 else None
        result = []
        static_members = members
        refused_patches: set[tuple[str, str | None, str | None]] = set()
        for row in rows:
            run_key = RunKey(variant, name, row.id)
            patched = self.patched_inputs(template, run_key, row, axis_roles, roles)
            if isinstance(patched, ProjectDiagnostic):
                if (place := (patched.path, patched.authored_file, patched.authored_path)) not in refused_patches:
                    refused_patches.add(place)
                    self.diagnostics.append(patched)
                continue
            selection, members, row_sets = static, static_members, datasets
            if patched and not initial:
                identity = to_json(sorted((bound, to_jsonable_python(binding)) for bound, binding in patched.items())).decode()
                if identity not in patched_selections:
                    patched_selections[identity] = select_patched(patched)
                    self.diagnostics.extend(
                        replace(problem, row=row.id) for problem in patched_selections[identity].problems
                    )
                selection = patched_selections[identity]
                if selection.problems:
                    continue
                members = selection.members[role.name]
                row_sets = {dataset_role: selection.members[dataset_role] for dataset_role in dataset_roles}
            by_key = {item.member.key: item for item, _ in members}
            key = None if initial else row.input_keys.get(role.name)
            chosen = by_key[key] if key is not None else None
            if chosen is None and paired_step is not None:
                parent_axes = self.swept_step_axes.get((variant, paired_step))
                inherited_id = (
                    DEFAULT_SWEEP_ROW if parent_axes is None else row.inherited_id(parent_axes)
                )
                if inherited_id is not None:
                    chosen = by_key.get(inherited_id)
                    producer_key = RunKey(variant, paired_step, inherited_id)
                    if chosen is None and (
                        producer_key in self.excluded_checkpoint_rows
                        or (subsets and isinstance(self.rows.get(producer_key), PlannedRun))
                    ):
                        # Carry an intentional subset exclusion through inherited checkpoint pairs.
                        self.excluded_checkpoint_rows.add(run_key)
                        continue
            coordinates = MappingProxyType(dict(row.coordinates))
            self.expanded[run_key] = row
            self.rows[run_key] = PlannedRow(
                run_key, kind, row.label, coordinates, axis_keys=MappingProxyType(dict(row.axis_value_ids)),
                input_axes=MappingProxyType(dict(row.input_axes)),
                kept_axes=row.kept_axes, own_values=row.own_values,
                set_entries=MappingProxyType(dict(row.set_entries)),
            )
            if initial:
                if SUBJECT_CHECKPOINT in row.patches:
                    self.diagnostics.append(ProjectDiagnostic(
                        ResolutionCode.BAD_REFERENCE, "inputs.subject", "Initial models have no checkpoint axis",
                        name, variant=variant,
                    ))
                    break
                lowered, inputs = self.lower_initial_evaluate(template, run_key, row)
                self.remember_definition(run_key, row, {name: (binding,) for name, binding in inputs.items()})
                if (definition := self.definition_rows.get(run_key)) is not None:
                    definition.pinned_model = lowered.pinned_model
                if (run := self.record_run(run_key, lowered, inputs, {})) is not None:
                    result.append(run)
                continue
            if chosen is None and (paired_step is not None or len(members) > 1):
                candidates = ", ".join(by_key) or "none"
                detail = f"role requires one row; candidates are {candidates}"
                if paired_step is not None:
                    detail = (
                        f"no inherited row in {paired_step!r} matches {row.id!r}. "
                        f"Candidates: {candidates}. Select one row or use a {role.name} input axis."
                    )
                self.diagnostics.append(
                    ProjectDiagnostic(
                        ResolutionCode.BAD_REFERENCE,
                        f"inputs.{role.name}",
                        detail,
                        name,
                        row=row.id,
                        variant=variant,
                    )
                )
                continue
            if chosen is None and members:
                chosen = members[0][0]
            bound_datasets = self.row_datasets(variant, name, row, row_sets, selection)
            if bound_datasets is None:
                continue
            followed_row = self.follow_patches(template, run_key, row, {
                role_: (binding,) for role_, binding in ({role.name: chosen} if chosen else {}).items()
            } | {role_: (binding,) for role_, binding in bound_datasets.items()})
            if isinstance(followed_row, ProjectDiagnostic):
                self.diagnostics.append(followed_row)
                continue
            row = self.expanded[run_key] = followed_row
            if (chosen is not None or bound_datasets) and self.block_row(
                run_key, template, row,
                {role_: (binding,) for role_, binding in ({role.name: chosen} if chosen else {}).items()}
                | {role_: (binding,) for role_, binding in bound_datasets.items()},
            ):
                if kind == "evaluate" and isinstance(
                    problem := self.checkpoint_selector(variant, name, row, chosen, patched.get("subject", subject)),
                    ProjectDiagnostic,
                ):
                    self.diagnostics.append(problem)
                continue
            if (
                kind == "evaluate" and chosen is not None
                and isinstance(chosen.member.reference, ProductRef) and chosen.member.reference.role == "checkpoint"
            ):
                reference = chosen.member.reference
                selector = self.checkpoint_selector(variant, name, row, chosen, patched.get("subject", subject))
                if isinstance(selector, ProjectDiagnostic):
                    self.diagnostics.append(selector)
                    continue
                chosen = replace(chosen, member=chosen.member.model_copy(update={
                    "reference": reference.model_copy(update={"select": selector}),
                }))
            inputs = {role.name: chosen} if chosen is not None else {}
            inputs.update(bound_datasets)
            definition_inputs = {role: (binding,) for role, binding in inputs.items()}
            self.remember_definition(run_key, row, definition_inputs)
            lowered = self.lower_row(template, run_key, row, kind, inputs, basis, train_rows)
            if len(lowered.diagnostics) == 1 and lowered.diagnostics[0].code == ResolutionCode.AUTHORED_GRAPH_VARIATION:
                (problem,) = lowered.diagnostics
                definition = self.project_definition(run_key, row, definition_inputs)
                origin = definition.sources.get("/payload" + problem.path) if definition is not None else None
                if origin is not None:
                    problem = self.locate_authored_problem(problem, origin)
                    lowered = replace(lowered, diagnostics=(problem,))
            if (run := self.record_run(run_key, lowered, inputs, omissions)) is not None:
                result.append(run)
        return tuple(result)

    def cannot_run(self, key: RunKey) -> bool:
        """Whether a planned row cannot run: it has no request, an admission problem, or a producer that cannot run."""
        row = self.rows.get(key)
        return (
            key in self.waiting
            or not isinstance(row, (PlannedRun, PlannedAnalyzeRun))
            or bool(row.problems)
        )

    def checkpoint_selector(
        self, variant: str, name: str, row: ExpandedRow, chosen: PlannedInput, subject: InputBinding | None,
    ) -> ProductSelector | None | ProjectDiagnostic:
        """The selector an Evaluate row's checkpoint rule makes, or why the rule does not parse or asks for an update
        outside its producer's run. Both need only the rule and the producer's extent, so a blocked row has them too.

        ``subject`` is the row's binding, with any checkpoint its sweep writes."""
        path = f"{_selection_path(subject, 'subject', chosen.selection)}.checkpoint"
        origin = row.patch_origins.get(SUBJECT_CHECKPOINT)
        authored_path = None
        if origin is not None:
            match origin:
                case ("sweep_value", axis, value):
                    authored = self.variants[variant].steps[row.patch_authors.get(SUBJECT_CHECKPOINT, name)].sweep
                    if authored is not None and isinstance(authored.axes.get(axis), CheckpointRuleAxis):
                        authored_path = pointer(("sweep", "axes", axis, "checkpoint_rule"))
                    else:
                        authored_path = pointer(("sweep", "axes", axis, "values", value, "patches", SUBJECT_CHECKPOINT, "value"))
                case ("exception", exception):
                    authored_path = pointer(("sweep", "exceptions", exception, "patches", SUBJECT_CHECKPOINT, "value"))
                case ("row", row_id):
                    authored_path = pointer(("sweep", "rows", row_id, "patches", SUBJECT_CHECKPOINT, "value"))
        author = row.patch_authors.get(SUBJECT_CHECKPOINT, name)

        def problem(detail: str, span: TextSpan | None = None) -> ProjectDiagnostic:
            return ProjectDiagnostic(
                ResolutionCode.BAD_REFERENCE, path, detail, name, row=row.id, variant=variant, span=span,
                authored_file=f"steps/{author}.json",
                authored_path=authored_path or pointer(tuple(path.split("."))),
            )

        selected_subject = chosen.selection if chosen.selection is not None else subject
        rule = (
            selected_subject.checkpoint if isinstance(selected_subject, StepReference)
            else "last" if isinstance(selected_subject, RunReference) else None
        )
        if isinstance(rule, UnresolvedValue):
            return problem("Expected a checkpoint rule.", TextSpan(start=0, end=len(rule.text)))
        facts = self.rows[chosen.producer].train if chosen.producer is not None else None
        if facts is not None and facts.origin is not None and facts.target_total is not None and (
            outside := _update_outside_run(rule, first_update(facts.origin), facts.target_total)
        ) is not None:
            assert chosen.producer is not None
            return problem(
                f"Update {outside} is outside {chosen.producer.step!r}, "
                f"which runs updates {first_update(facts.origin)} to {facts.target_total}.",
            )
        try:
            if facts is not None and facts.origin is not None:
                selector = _checkpoint(rule, first=first_update(facts.origin), horizon=facts.target_total)
            else:
                selector = _checkpoint(rule)
        except ValueError as error:
            return problem(diagnostic_detail(error))
        return selector

    def block_row(
        self, key: RunKey, template: StepComposition, row: ExpandedRow,
        inputs: Mapping[str, tuple[PlannedInput, ...]],
    ) -> bool:
        """Give ``key`` one ``blocked_input`` when a producer of its members cannot run, and report whether ``key``
        must stay unlowered because that producer has no request, or has one whose documents do not pair.

        A row left unlowered is a ``BlockedRow`` that keeps its own definition and documents, so it stays authorable.
        A row whose producer has a request is lowered as usual and keeps every problem of its own."""
        waiting = next((
            (role, binding, producer) for role, bindings in inputs.items() for binding in bindings
            if (producer := binding.waits_on) is not None
        ), None) or next((
            (role, binding, producer) for role, bindings in inputs.items() for binding in bindings
            for producer in binding.sources if self.cannot_run(producer)
        ), None)
        if waiting is None:
            return False
        role, binding, producer = waiting
        self.waiting[key] = producer
        self.diagnostics.append(ProjectDiagnostic(
            ResolutionCode.BLOCKED_INPUT, _selection_path(template.inputs.get(role), role, binding.selection),
            f"{producer.variant}/{producer.step}/{producer.row} cannot run",
            key.step, row=key.row, variant=key.variant, blocked_by=producer,
        ))
        source = self.model_sources.get(producer)
        if binding.waits_on is None and not (source is not None and source.unpaired):
            return False
        self.remember_definition(key, row, inputs)
        resolved = self.resolve_row(template, key, row, None)
        planned = self.rows[key]
        self.rows[key] = BlockedRow(
            planned.key, planned.kind, planned.label, planned.coordinates, MappingProxyType(dict(inputs)), producer,
            axis_keys=planned.axis_keys, input_axes=planned.input_axes, kept_axes=planned.kept_axes,
            own_values=planned.own_values,
            set_entries=planned.set_entries, followed_values=planned.followed_values,
            resolved=not isinstance(resolved, ProjectDiagnostic),
            **({} if isinstance(resolved, ProjectDiagnostic) else {
                "document_ids": MappingProxyType(dict(resolved.document_ids)),
                "document_uses": resolved.document_uses, "set_fields": resolved.set_fields,
            }),
        )
        return True

    def locate_authored_problem(self, problem: ProjectDiagnostic, origin: ValueSource) -> ProjectDiagnostic:
        if origin.kind == "document":
            if origin.name in self.project.documents:
                return replace(
                    problem, document=origin.name, document_path=origin.path,
                    authored_file=f"documents/{origin.name}.json", authored_path="/payload" + origin.path,
                )
        elif origin.step is not None and origin.step in self.project.steps:
            return replace(problem, authored_file=f"steps/{origin.step}.json", authored_path=origin.path)
        return problem

    def remember_definition(
        self, key: RunKey, row: ExpandedRow, inputs: Mapping[str, tuple[PlannedInput, ...]],
    ) -> None:
        if self.retain_definitions or key in self.wanted_sources:
            self.definition_rows[key] = _DefinitionInputs(row, dict(inputs))

    def run_definition(self, key: RunKey) -> SelectedRunDefinition | None:
        """The run's definition, composed once. On a finished step of a compile that records its reads, each document,
        step, file and Store read it makes must be one the step's part names: the definition is carried with the part,
        and a read the part does not name would leave it stale."""
        if key not in self.definition_rows:
            return None
        if key not in self.definitions:
            at = key.variant, key.step
            part = self.parts.get(at)
            if part is None or not self.plan_reads.recorded:
                self.definitions[key] = self._run_definition(key)
            else:
                with self.plan_reads.named(key.variant, part.reads):
                    self.definitions[key] = self._run_definition(key, self.variants[key.variant].documents.get)
        return self.definitions[key]

    def _run_definition(
        self, key: RunKey, read_document: Callable[[str], Document | None] | None = None,
    ) -> SelectedRunDefinition | None:
        inputs = self.definition_rows[key]
        if (definition := self.project_definition(key, inputs.row, inputs.bindings, read_document=read_document)) is None:
            return None
        subjects = inputs.bindings.get("subject", ())
        if self.steps[key.variant, key.step].kind == "evaluate" and len(subjects) == 1:
            (subject,) = subjects
            producer = subject.producer
            if producer is None and subject.candidates and "objective" in definition.input_documents:
                producer = subject.candidates[0]
            if producer is not None and (source := self.model_sources.get(producer)) is not None:
                definition = replace(definition, subject_model=source.model, subject_task=source.stored_task)
        if inputs.pinned_model is not None:
            definition = replace(definition, pinned_model=inputs.pinned_model)
        if (model := inputs.producer_model) is not None and MODEL_ATTACHMENTS in definition.payload:
            definition = _producer_model_definition(definition, model, components=self.registries.components)
        return definition

    def not_kept_inputs(
        self, inputs: Mapping[str, PlannedInput], repeated: Mapping[str, tuple[PlannedInput, ...]],
    ) -> tuple[RunProblem, ...]:
        """A Problem on each input role that reads an Analyze output or an Evaluate field not kept, which only a light
        job can read."""
        from feedbax.contracts.outputs import Custody, custody

        problems = {}
        for role, bindings in {**{role: (binding,) for role, binding in inputs.items()}, **repeated}.items():
            for binding in bindings:
                if role in problems:
                    continue
                if (element := binding.element) is None:
                    evaluate = self.rows.get(binding.producer) if binding.producer is not None else None
                    if isinstance(evaluate, PlannedRun) and evaluate.dataset_port is not None and (name := next((
                        item for item in binding.items if custody(evaluate.produces, item) is not Custody.KEPT
                    ), None)) is not None:
                        field = evaluate.dataset_port.variables.get(name)
                        problems[role] = RunProblem(refusal_codes.InputNotKept(
                            step=self.steps[evaluate.key.variant, evaluate.key.step].name,
                            output=field.label if field is not None and field.label else name, at=_at(f"/inputs/{role}"),
                        ))
                    continue
                producer = self.rows[element.run]
                if isinstance(producer, PlannedAnalyzeRun) and not producer.elements[element].keep:
                    label = producer.elements[element].label or element.name
                    problems[role] = RunProblem(refusal_codes.InputNotKept(
                        step=self.steps[element.run.variant, element.run.step].name, output=label,
                        at=_at(f"/inputs/{role}"),
                    ))
        return tuple(problems.values())

    def method_reads(self, spec: RequestSpec | None, inputs: Mapping[str, PlannedInput]) -> Mapping[str, PlannedInput]:
        """``inputs`` with each member of an Evaluate's ``states`` that a Train's or Synthesize's method reads reading
        the items of the fields its port for that role declares."""
        if isinstance(spec, SynthesisRequestSpec):
            ports = self.registries.synthesis_methods.resolve(spec.method).declaration.inputs
        elif isinstance(spec, DocumentTrainingRequestSpec):
            ports = self.registries.training_methods.resolve(spec.method).inputs
        else:
            return inputs
        read = dict(inputs)
        for role, port in ports.items():
            if (binding := inputs.get(role)) is None or binding.producer is None:
                continue
            producer = self.rows.get(binding.producer)
            if isinstance(producer, PlannedRun) and producer.field_items is not None:
                read[role] = replace(binding, items=producer.field_items.read((*port.variables, *port.coordinates)))
        return read

    def record_run(
        self, key: RunKey, lowered: _LoweredRow, inputs: Mapping[str, PlannedInput],
        omissions: Mapping[str, str], repeated: Mapping[str, tuple[PlannedInput, ...]] = MappingProxyType({}),
    ) -> PlannedRun | None:
        row = self.rows[key]
        inputs = self.method_reads(lowered.encoded_spec, inputs)
        if row.kind in HEAVY_READERS and (refused := self.not_kept_inputs(inputs, repeated)):
            lowered = replace(lowered, problems=(*lowered.problems, *refused))
        followed = lowered.followed_documents
        if row.kind == "evaluate" and (subject := inputs.get("subject")) is not None and subject.producer is not None:
            own = lowered.document_ids
            producer = self.rows[subject.producer]
            upstream = producer.document_ids
            if producer.kind == "synthesize":
                upstream = {f"payload.trial_documents.{name}": document for name in ("model", "task")
                            if (document := upstream.get(f"payload.{name}")) is not None}
            slots = {EVALUATION_MODEL: (EVALUATION_MODEL,), EVALUATION_TASK: (EVALUATION_TASK, "payload.trial_documents.python_task")}
            inherited = {
                path: upstream[path] for slot, paths in slots.items() if slot not in own
                for path in paths if path in upstream
            }
            followed = frozenset(inherited.values()) - lowered.document_uses
            lowered = replace(
                lowered, document_ids=MappingProxyType({**own, **inherited}),
                document_uses=lowered.document_uses | followed,
            )
        self.diagnostics.extend(
            replace(problem, document=lowered.document_ids.get("payload"))
            if row.kind == "report" and problem.document is None else problem
            for problem in lowered.diagnostics
            if problem.step == key.step or problem not in self.diagnostics
        )
        if (definition := self.definition_rows.get(key)) is not None:
            definition.producer_model = lowered.model_source
        if lowered.guard_scope is not None and (guards := self.variants[key.variant].steps[key.step].guards):
            method, spec = lowered.guard_scope
            objective = spec.trial_documents.objective
            check = (method.key, guards, spec.target_total, id(objective))
            if (problems := self.guard_checks.get(check)) is None:
                problems = self.guard_checks[check] = method.guard_problems(
                    guards, objective, target=spec.target_total,
                )
            for path, reason in problems:
                problem = ProjectDiagnostic(ResolutionCode.INVALID_PAYLOAD, path, reason, key.step, variant=key.variant)
                if problem not in self.guard_problems:
                    self.guard_problems.add(problem)
                    self.diagnostics.append(problem)
        if (encoded := lowered.request) is None:
            self.rows[key] = replace(
                row, document_ids=lowered.document_ids, document_uses=lowered.document_uses,
                set_fields=lowered.set_fields,
                followed_documents=followed, train=lowered.train,
                resolved=lowered.resolved, problems=lowered.problems,
                trial_names=lowered.trial_names if lowered.trial_names is not None else (
                    lowered.train.trial_names if lowered.train is not None else None
                ),
            )
            return None
        self.requests[encoded.id] = encoded.data
        self.documents.update(encoded.documents)
        self.documents.update(lowered.input_objects)
        inputs = {**inputs, **lowered.document_inputs}
        if lowered.model_source is not None:
            self.model_sources[key] = (
                lowered.model_source if lowered.model_source.trial is not None
                else replace(lowered.model_source, trial=lowered.train)
            )
        run = PlannedRun(
            key, row.kind, row.label, row.coordinates, encoded.id,
            MappingProxyType(dict(inputs)), MappingProxyType(dict(omissions)),
            axis_keys=row.axis_keys,
            input_axes=row.input_axes,
            kept_axes=row.kept_axes, own_values=row.own_values,
            set_entries=row.set_entries,
            problems=lowered.problems,
            document_ids=lowered.document_ids,
            document_uses=lowered.document_uses,
            set_fields=lowered.set_fields,
            followed_documents=followed,
            train=lowered.train,
            **self.kept_evaluation(key, lowered.evaluation),
            numbers=lowered.numbers, names=self.held_names(inputs) if row.kind == "synthesize" else {},
            metric_names=lowered.metric_names,
            task_variable_labels=lowered.task_variable_labels,
            trial_names=lowered.trial_names,
            evaluation_trials=lowered.evaluation_trials,
            followed_values=row.followed_values,
            repeated=MappingProxyType(dict(repeated)),
        )
        self.rows[key] = run
        return run

    def held_names(self, inputs: Mapping[str, PlannedInput]) -> LabelNames:
        """What each step label of ``inputs`` and of the datasets they read names."""
        names: dict[str, dict[str, LabelName]] = {}
        for binding in inputs.values():
            producer = self.rows.get(binding.producer) if binding.producer is not None else None
            if (element := binding.element) is not None and isinstance(producer, PlannedAnalyzeRun):
                producer = producer.elements[element]
            if isinstance(producer, (PlannedRun, PlannedElement)):
                for label in STEP_LABELS & producer.names.keys():
                    names.setdefault(label, {}).update(producer.names[label])
            for label, identity in binding.steps.items():
                if label in binding.named:
                    names.setdefault(label, {})[identity] = binding.named[label]
        return names

    def compile_report_step(
        self, variant: str, name: str, template: StepComposition, active: tuple[tuple[str, str], ...],
    ) -> tuple[PlannedRun, ...]:
        document = self.variants[variant].steps[name].base
        document_id = document.document if isinstance(document, DocumentReference) else None
        def read_report(read_document=None) -> ReportDocument | tuple[ProjectDiagnostic, ...]:
            try:
                authored = template.bind(self.variants[variant], read_document=read_document).authored_payload()
                return ReportDocument.model_validate(authored)
            except ValidationError as error:
                return tuple(
                    ProjectDiagnostic(
                        ResolutionCode.INVALID_PAYLOAD, failure.path("payload"),
                        failure.message, name, variant=variant, document=document_id,
                    )
                    for failure in validation_failures(error)
                )

        report = read_report() if self.previous is None else self.kept_work(
            "reports", (variant, name), (variant, name), (template.row_basis, document_id),
            self.authored_inputs[variant], read_report,
        )
        if isinstance(report, tuple):
            self.diagnostics.extend(report)
            return ()
        roles = report.product_roles
        repeats = report.repeats
        blocks: dict[str, str] = {}
        for index, block in enumerate(report.blocks):
            if isinstance(block, ReportFigure):
                blocks.setdefault(block.figure, f"payload.blocks.{index}")
            elif isinstance(block, ReportTable):
                blocks.setdefault(block.table, f"payload.blocks.{index}")
        selected = {}
        unknown_roles = sorted(template.inputs.keys() - roles.keys())
        for name_of_role in sorted(template.inputs.keys() & roles.keys()):
            role = Role(name_of_role, True, "analyze", roles[name_of_role])
            result = self.select_input(variant, name, template, role, active)
            if isinstance(result, ProjectDiagnostic):
                if roles[name_of_role] == "table":
                    result = replace(result, path=f"{blocks[name_of_role]}.table", document=document_id)
                self.diagnostics.append(replace(result, variant=variant))
                return ()
            members, _, subsets = result
            selected[role.name] = members
            self.record_subsets(variant, name, subsets)
        rows = self.expand_rows(variant, name, template, selected)
        if isinstance(rows, ProjectDiagnostic):
            self.report_sweep_problem(rows)
            return ()
        by_role = {
            role: {binding.member.key: binding for binding, _ in members}
            for role, members in selected.items()
        }
        basis = template.row_basis if self.previous is not None else None
        axis_roles = {
            axis.input for axis in (template.sweep.axes.values() if template.sweep is not None else ())
            if isinstance(axis, InputAxis)
        }
        patched_members: dict[str, dict[str, PlannedInput] | None] = {}
        runs = []
        for row in rows:
            key = RunKey(variant, name, row.id)
            coordinates = MappingProxyType(dict(row.coordinates))
            self.expanded[key] = row
            self.rows[key] = PlannedRow(
                key, "report", row.label, coordinates, axis_keys=MappingProxyType(dict(row.axis_value_ids)),
                input_axes=MappingProxyType(dict(row.input_axes)),
                kept_axes=row.kept_axes, own_values=row.own_values,
            )
            patched = self.patched_inputs(template, key, row, axis_roles, roles)
            if isinstance(patched, ProjectDiagnostic):
                self.diagnostics.append(patched)
                continue
            row_roles = dict(by_role)
            for name_of_role, binding in patched.items():
                identity = to_json((name_of_role, to_jsonable_python(binding))).decode()
                if identity not in patched_members:
                    chosen = self.select_input(
                        variant, name, template, Role(name_of_role, True, "analyze", roles[name_of_role]), active, binding,
                    )
                    if isinstance(chosen, ProjectDiagnostic):
                        self.diagnostics.append(replace(chosen, variant=variant, row=row.id))
                    patched_members[identity] = None if isinstance(chosen, ProjectDiagnostic) else {
                        binding.member.key: binding for binding, _ in chosen[0]
                    }
                row_roles[name_of_role] = patched_members[identity]
            if any(candidates is None for candidates in row_roles.values()):
                continue
            self.diagnostics.extend(
                ProjectDiagnostic(
                    ResolutionCode.BAD_REFERENCE, f"inputs.{role}", "unknown Report view role",
                    name, row=row.id, variant=variant, document=document_id,
                )
                for role in unknown_roles
            )
            inputs = {}
            repeated: dict[str, tuple[PlannedInput, ...]] = {}
            repeat_names: dict[str, dict[str, str]] = {}
            for role, candidates in row_roles.items():
                assert candidates is not None
                member = row.input_keys.get(role)
                if role in repeats:
                    members = (candidates[member],) if member is not None else tuple(candidates.values())
                    names = self.repeat_names(variant, members, repeats[role])
                    if isinstance(names, str):
                        self.diagnostics.append(ProjectDiagnostic(
                            ResolutionCode.BAD_REFERENCE, f"{blocks[role]}.repeat.axis", names,
                            name, row=row.id, variant=variant, document=document_id,
                        ))
                        break
                    repeated[role] = members
                    repeat_names[role] = names
                elif member is not None:
                    inputs[role] = candidates[member]
                elif len(candidates) == 1:
                    inputs[role] = next(iter(candidates.values()))
                else:
                    self.diagnostics.append(ProjectDiagnostic(
                        ResolutionCode.BAD_REFERENCE, f"{blocks[role]}.{roles[role]}",
                        f"{roles[role]} role requires one row; candidates are {', '.join(candidates) or 'none'}",
                        name, row=row.id, variant=variant, document=document_id,
                    ))
                    break
            else:
                groups = {**{role: (binding,) for role, binding in inputs.items()}, **repeated}
                if self.block_row(key, template, row, groups):
                    continue
                self.remember_definition(key, row, groups)
                lowered = self.lower_row(
                    template, key, row, "report", inputs, basis, repeated=repeated, repeat_names=repeat_names,
                )
                if unknown_roles:
                    lowered = replace(lowered, request=None)
                if (run := self.record_run(key, lowered, inputs, {}, repeated)) is not None:
                    runs.append(run)
        return tuple(runs)

    def repeat_names(
        self, variant: str, members: tuple[PlannedInput, ...], axis: str,
    ) -> dict[str, str] | str:
        """Each member's name on ``axis``, by member key; or why the members do not repeat over it: a member does not
        carry the axis, or two share a value."""
        rows = tuple(
            self.rows[binding.producer].selection_coordinates if binding.producer is not None else {}
            for binding in members
        )
        values = swept_values(rows).get(axis, [])
        if len(values) != len(members):
            producer = next((binding.producer.step for binding in members if binding.producer is not None), "")
            return not_swept((axis,), member_name(self.variants[variant].steps, producer))
        names = tuple(map(sweep_value_name, values))
        counts = Counter(coordinate.value_id for coordinate in values)
        if shared := next((coordinate for coordinate in values if counts[coordinate.value_id] > 1), None):
            return f"{counts[shared.value_id]} runs have {axis} {sweep_value_name(shared)}; choose one with the rule."
        return {binding.member.key: printed for binding, printed in zip(members, names, strict=True)}

    def row_datasets(
        self, variant: str, name: str, row: ExpandedRow, datasets: Mapping[str, _Members], selection: _Selection,
    ) -> dict[str, PlannedInput] | None:
        """The member a row reads for each Dataset role: its input axis's member, the member followed from its root
        role's member, or the one member of the role.

        None, with one Problem, when a role has several members and no axis chooses among them, or its member cannot
        be followed."""
        bound = {}
        for role in datasets:
            if (refusal := selection.refusal(role, row)) is not None:
                self.diagnostics.append(replace(refusal, row=row.id))
                return None
            candidates = selection.row_members(role, row)
            if len(candidates) != 1:
                self.diagnostics.append(ProjectDiagnostic(
                    ResolutionCode.BAD_REFERENCE, f"inputs.{role}",
                    f"role requires one row; candidates are {', '.join(item.member.key for item in candidates) or 'none'}. "
                    f"Select one row or use a {role} input axis.",
                    name, row=row.id, variant=variant,
                ))
                return None
            bound[role] = candidates[0]
        return bound

    def training_inputs(self, variant: str, template: StepComposition) -> tuple[str, ...]:
        """The Dataset input roles the Train step's method declares; none when the method is not known."""
        try:
            method = template.bind(self.variants[variant]).authored_payload().get("method")
        except ValueError:
            return ()
        if not isinstance(method, str):
            return ()
        try:
            return tuple(self.registries.training_methods.resolve(method).inputs)
        except UnknownDeclaration:
            return ()

    def synthesis_inputs(self, variant: str, template: StepComposition) -> tuple[str, ...]:
        """The Dataset input roles the step's method declares; none when the method is not known."""
        try:
            method = template.bind(self.variants[variant]).authored_payload().get("method")
        except ValueError:
            return ()
        if not isinstance(method, str):
            return ()
        try:
            return tuple(self.registries.synthesis_methods.resolve(method).declaration.inputs)
        except UnknownDeclaration:
            return ()

    def compile_synthesize_step(
        self, variant: str, name: str, template: StepComposition, active: tuple[tuple[str, str], ...],
    ) -> tuple[_CompiledRun, ...]:
        def problem(path: str, detail: str, row: str | None = None) -> None:
            self.diagnostics.append(ProjectDiagnostic(
                ResolutionCode.BAD_REFERENCE, path, detail, name, variant=variant, row=row,
            ))

        roles = self.synthesis_inputs(variant, template)
        for unknown in sorted(template.inputs.keys() - set(roles)):
            problem(f"inputs.{unknown}", "The method does not read this input.")

        def role_of(role_name: str) -> Role:
            return Role(role_name, True, "evaluate", "states", operation_outputs=True)

        static = _Selection()
        for role_name in roles:
            if role_name not in template.inputs:
                problem(f"inputs.{role_name}", "Select the dataset this input reads.")
                continue
            resolved = self.select_input(variant, name, template, role_of(role_name), active)
            if isinstance(resolved, ProjectDiagnostic):
                self.diagnostics.append(replace(resolved, variant=variant))
                continue
            members, _, subsets = resolved
            self.record_subsets(variant, name, subsets)
            static.add(role_name, members, role_of(role_name))
        if static.members.keys() != set(roles) or template.inputs.keys() - set(roles):
            return ()
        rows = self.expand_rows(variant, name, template, static.members)
        if isinstance(rows, ProjectDiagnostic):
            self.report_sweep_problem(rows)
            return ()
        result = []
        axis_roles = {
            axis.input for axis in (template.sweep.axes.values() if template.sweep is not None else ())
            if isinstance(axis, InputAxis)
        }
        patched_selections: dict[str, _Selection | None] = {}
        for row in rows:
            key = RunKey(variant, name, row.id)
            self.expanded[key] = row
            self.rows[key] = PlannedRow(
                key, "synthesize", row.label, MappingProxyType(dict(row.coordinates)),
                axis_keys=MappingProxyType(dict(row.axis_value_ids)), input_axes=MappingProxyType(dict(row.input_axes)),
                set_entries=MappingProxyType(dict(row.set_entries)),
            )
            patched = self.patched_inputs(template, key, row, axis_roles, roles)
            if isinstance(patched, ProjectDiagnostic):
                self.diagnostics.append(patched)
                continue
            selection: _Selection | None = static
            if patched:
                identity = to_json(sorted((role, to_jsonable_python(binding)) for role, binding in patched.items())).decode()
                if identity not in patched_selections:
                    selection = patched_selections[identity] = _Selection()
                    for role_name in roles:
                        if role_name not in patched:
                            selection.add(role_name, static.members[role_name], role_of(role_name))
                            continue
                        chosen = self.select_input(variant, name, template, role_of(role_name), active, patched[role_name])
                        if isinstance(chosen, ProjectDiagnostic):
                            self.diagnostics.append(replace(chosen, variant=variant, row=row.id))
                            patched_selections[identity] = None
                            break
                        selection.add(role_name, chosen[0], role_of(role_name))
                selection = patched_selections[identity]
            if selection is None:
                continue
            inputs = {}
            for role_name in roles:
                matching = selection.row_members(role_name, row)
                if len(matching) != 1:
                    candidates = ", ".join(binding.member.key for binding in matching)
                    problem(f"inputs.{role_name}", f"Select one member from {candidates}.", row.id)
                    break
                inputs[role_name] = matching[0]
            else:
                followed_row = self.follow_patches(template, key, row, {role: (binding,) for role, binding in inputs.items()})
                if isinstance(followed_row, ProjectDiagnostic):
                    self.diagnostics.append(followed_row)
                    continue
                row = self.expanded[key] = followed_row
                if self.block_row(key, template, row, {role: (binding,) for role, binding in inputs.items()}):
                    continue
                self.remember_definition(key, row, {role: (binding,) for role, binding in inputs.items()})
                lowered = self.lower_row(template, key, row, "synthesize", inputs, template.row_basis)
                if (run := self.record_run(key, lowered, inputs, {})) is not None:
                    result.append(run)
        return tuple(result)

    def models_differ(self, variant: str, name: str, sweep: Sweep | None) -> list[ProjectDiagnostic]:
        """One Problem on each use of a Set across runs by an Evaluate whose subject's members read different Models.

        A Set in trials is checked against each run's own Model when the run lowers."""
        uses = [
            ("sweep", "axes", axis, "set") for axis, value in (sweep.axes.items() if sweep is not None else ())
            if isinstance(value, SetAxis)
        ]
        if not uses:
            return []
        try:
            step_model(self.variants[variant], name)
        except ModelsDiffer:
            return [ProjectDiagnostic(
                ResolutionCode.MODELS_DIFFER, ".".join(path), MODELS_DIFFER, name, variant=variant,
                authored_file=f"steps/{name}.json", authored_path=pointer(path),
            ) for path in uses]
        return []

    def compile_analyze_step(
        self, variant: str, name: str, template: StepComposition, active: tuple[tuple[str, str], ...],
    ) -> tuple[PlannedAnalyzeRun, ...]:
        def problem(path: str, detail: str, row: str | None = None) -> None:
            self.diagnostics.append(ProjectDiagnostic(
                ResolutionCode.BAD_REFERENCE, path, detail, name, variant=variant, row=row,
            ))

        if fields := self.set_fields(variant, name):
            self.diagnostics.extend(ProjectDiagnostic(
                ResolutionCode.UNSUPPORTED_PLAN, pointer(("set_fields", axis)),
                "An Analyze step cannot use a Set in trials.", name, variant=variant,
            ) for axis in sorted(fields))
            return ()
        try:
            authored = template.bind(self.variants[variant]).authored_payload()
            declarations = _ANALYZE_INPUTS.validate_python(authored.get("inputs", {}))
        except ValidationError as error:
            for failure in validation_failures(error):
                location = tuple(part for part in failure.loc if part != "[key]")
                problem(".".join(map(str, ("payload", "inputs", *location))), failure.message)
            return ()
        except ValueError as error:
            problem("payload.inputs", diagnostic_detail(error))
            return ()
        for unknown in sorted(template.inputs.keys() - declarations.keys() - {"objective"}):
            problem(f"inputs.{unknown}", "The Analyze document does not declare this role.")
        self.steps[variant, name] = replace(self.steps[variant, name], definition_roles=frozenset(
            role for role, declaration in declarations.items() if isinstance(declaration, AnalyzeDefinitionInput)
        ))
        objective = template.inputs.get("objective")
        if objective is not None and not isinstance(objective, ObjectiveDocumentReference):
            problem("inputs.objective", "Declare an Objective document input")
            return ()

        def select(
            bindings: Mapping[str, InputBinding | None],
        ) -> tuple[_Selection, dict[str, DocumentInputReference], dict[str, PlannedSubset], bool]:
            """The members of every declared role under ``bindings``, and whether a selected axis value is missing,
            which refuses the step."""
            selection = _Selection()
            documents: dict[str, DocumentInputReference] = {"objective": objective} if objective is not None else {}
            subsets: dict[str, PlannedSubset] = {}
            followed: dict[str, FollowedReference] = {}

            def followed_role(name_of_role: str) -> Role:
                role = _analyze_role(name_of_role, declarations[name_of_role])
                assert role is not None, "a Task role cannot follow"
                return role

            for name_of_role, declaration in declarations.items():
                reference = bindings.get(name_of_role)
                if reference is None or isinstance(reference, OmittedReference):
                    continue
                path = f"inputs.{name_of_role}"

                def refuse(detail: str, at: str = path) -> None:
                    selection.problems.append(ProjectDiagnostic(
                        ResolutionCode.BAD_REFERENCE, at, detail, name, variant=variant,
                    ))

                if isinstance(reference, FollowedReference):
                    if isinstance(declaration, AnalyzeTaskInput):
                        refuse("A Task role requires a Task document reference.")
                    elif isinstance(declaration, AnalyzeDefinitionInput) and reference.input is not None:
                        refuse("A definition role reads the run another role came from: name only that role.")
                    elif not isinstance(declaration, AnalyzeDefinitionInput) and reference.input is None:
                        refuse("Name the input of that role's run to follow.")
                    else:
                        followed[name_of_role] = reference
                    continue
                if isinstance(declaration, AnalyzeDefinitionInput) and not isinstance(reference, StepReference):
                    refuse("Select a step's runs, or the run another role came from.")
                    continue
                if isinstance(reference, (InitialModelReference, LoadedModelReference, TaskDocumentReference)):
                    expected = AnalyzeTaskInput if isinstance(reference, TaskDocumentReference) else AnalyzeModelInput
                    if not isinstance(declaration, expected):
                        refuse(f"A document reference cannot supply a {declaration.kind} role of this kind.")
                        continue
                    documents[name_of_role] = reference
                    continue
                if isinstance(declaration, AnalyzeTaskInput):
                    refuse("A Task role requires a Task document reference.")
                    continue
                if isinstance(declaration, AnalyzeModelInput):
                    selections = reference if isinstance(reference, list) else [reference]
                    if not all(
                        isinstance(item, StepReference) and (
                            item.checkpoint in (None, "last") or isinstance(item.checkpoint, (BatchCheckpoint, tuple))
                        ) for item in selections
                    ):
                        refuse("Select an initial Model document or a Train row's terminal checkpoint or updates.")
                        continue
                    if (early := next((
                        index for index, item in enumerate(selections) if isinstance(item, StepReference)
                        and isinstance(item.checkpoint, BatchCheckpoint)
                        and not 0 <= item.checkpoint.at <= MAX_CHECKPOINT_COORDINATE
                    ), None)) is not None:
                        at = f"{path}.{early}" if isinstance(reference, list) else path
                        refuse("Select a completed Train update.", f"{at}.checkpoint")
                        continue
                role = _analyze_role(name_of_role, declaration)
                assert role is not None
                resolved = self.select_input(variant, name, template, role, active, reference)
                if isinstance(resolved, ProjectDiagnostic):
                    selection.problems.append(replace(resolved, variant=variant))
                    if resolved.selection_value is not None:
                        return selection, documents, subsets, True
                    continue
                members, _, chosen_subsets = resolved
                if isinstance(declaration, AnalyzeModelInput):
                    members = tuple((replace(binding, member=binding.member.model_copy(update={
                        "reference": binding.member.reference.model_copy(update={"select": LastMember()}),
                    })) if _train_checkpoint(binding.member) and (
                        binding.selection if isinstance(reference, list) else reference
                    ).checkpoint is None else binding, run) for binding, run in members)
                    if not self.model_members(members):
                        refuse("Select an initial Model document, a Synthesize step, or a Train row's checkpoint or updates.")
                        continue
                selection.add(name_of_role, members, role)
                subsets.update(chosen_subsets)
            self.follow_roles(variant, name, selection, followed, followed_role)
            for name_of_role in followed:
                members = selection.members.get(name_of_role)
                if members is not None and isinstance(declarations[name_of_role], AnalyzeModelInput) and not self.model_members(members):
                    del selection.members[name_of_role]
                    selection.problems.append(ProjectDiagnostic(
                        ResolutionCode.BAD_REFERENCE, f"inputs.{name_of_role}",
                        "The followed input is not a Model: follow a role's checkpoint or Model.", name, variant=variant,
                    ))
            return selection, documents, subsets, False

        static, static_documents, static_subsets, refused_step = select(template.inputs)
        self.diagnostics.extend(static.problems)
        if refused_step:
            return ()
        self.record_subsets(variant, name, static_subsets)
        static_problems = {(problem.path, problem.detail) for problem in static.problems}
        rows = self.expand_rows(variant, name, template, static.members)
        if isinstance(rows, ProjectDiagnostic):
            self.report_sweep_problem(rows)
            return ()
        axis_roles = {
            axis.input for axis in (template.sweep.axes.values() if template.sweep is not None else ())
            if isinstance(axis, InputAxis)
        }
        patched_selections: dict[str, tuple[_Selection, dict[str, DocumentInputReference]] | None] = {}
        runs = []
        for row in rows:
            key = RunKey(variant, name, row.id)
            coordinates = MappingProxyType(dict(row.coordinates))
            self.expanded[key] = row
            self.rows[key] = PlannedRow(
                key, "analyze", row.label, coordinates, axis_keys=MappingProxyType(dict(row.axis_value_ids)),
                input_axes=MappingProxyType(dict(row.input_axes)),
                kept_axes=row.kept_axes, own_values=row.own_values,
            )
            patched = self.patched_inputs(template, key, row, axis_roles, declarations.keys())
            if isinstance(patched, ProjectDiagnostic):
                self.diagnostics.append(patched)
                continue
            selection, document_refs = static, static_documents
            if patched:
                identity = to_json(sorted((role, to_jsonable_python(binding)) for role, binding in patched.items())).decode()
                if identity not in patched_selections:
                    chosen = select({**template.inputs, **patched})
                    patched_selections[identity] = None if chosen[3] else chosen[:2]
                    self.diagnostics.extend(
                        replace(problem, row=row.id) for problem in chosen[0].problems
                        if (problem.path, problem.detail) not in static_problems
                    )
                if (chosen_selection := patched_selections[identity]) is None:
                    continue
                selection, document_refs = chosen_selection
            inputs: dict[str, tuple[PlannedInput, ...]] = {}
            refused = next((
                refusal for role in selection.members if (refusal := selection.refusal(role, row)) is not None
            ), None)
            if refused is not None:
                self.diagnostics.append(replace(refused, row=row.id))
                continue
            for role in selection.members:
                members = selection.row_members(role, row)
                declaration = declarations[role]
                if (
                    role in row.input_keys or selection.roots[role] in row.input_keys
                    or isinstance(declaration, AnalyzeDefinitionInput)
                    or isinstance(declaration, AnalyzeDatasetInput) and declaration.cardinality == "many"
                    or len(members) == 1
                ):
                    inputs[role] = tuple(map(_own_key, members)) if isinstance(declaration, AnalyzeModelInput) else members
                else:
                    candidates = ", ".join(binding.member.key for binding in members)
                    problem(f"inputs.{role}", f"Select one member from {candidates}.", row.id)
            if inputs.keys() != selection.members.keys():
                continue
            followed_row = self.follow_patches(template, key, row, inputs)
            if isinstance(followed_row, ProjectDiagnostic):
                self.diagnostics.append(followed_row)
                continue
            row = self.expanded[key] = followed_row
            if self.block_row(key, template, row, inputs):
                continue
            self.remember_definition(key, row, inputs)
            resolved = self.resolve_row(template, key, row, None)
            if isinstance(resolved, ProjectDiagnostic):
                self.diagnostics.append(replace(resolved, variant=variant))
                continue
            payload, parameter_problems, misfits = self.follow_parameters(key, resolved.payload, inputs)
            if parameter_problems:
                self.diagnostics.extend(parameter_problems)
                continue
            resolved = replace(resolved, payload=payload)
            for role, reference in document_refs.items():
                if role not in resolved.input_documents:
                    continue
                try:
                    source = authored_document_input(
                        reference, resolved.input_documents[role], python_tasks=self.registries.python_tasks, components=self.registries.components,
                    )
                    ids = None
                    model_document = None
                    if isinstance(reference, LoadedModelReference):
                        assert isinstance(source, ImportedModelSource)
                        imported = self.read_imported_model(reference, resolved.input_documents[role], source)
                        ids, model_document = imported.replica_ids, imported.model
                    elif isinstance(reference, InitialModelReference):
                        ids = ("0",)
                    binding = replace(
                        _plan_document_content(source, self.documents, components=self.registries.components), model_replicas=ids,
                        model_document=model_document,
                    )
                except (OSError, ValueError) as error:
                    problem(f"inputs.{role}", diagnostic_detail(error), row.id)
                    continue
                inputs[role] = (binding,)
            lowered = self.memoized_analyze_row(template, key, inputs, resolved, objective_bound=objective is not None)
            self.diagnostics.extend(
                replace(problem, detail=misfit) if (misfit := next((
                    detail for path, detail in misfits.items()
                    if problem.path == path or problem.path.startswith(f"{path}.")
                ), None)) is not None else problem
                for problem in lowered.diagnostics
            )
            for request in lowered.requests:
                self.requests[request.id] = request.data
                self.documents.update(request.documents)
            self.rows[key] = lowered.row
            runs.append(lowered.row)
        return tuple(runs)

    @staticmethod
    def model_members(members: _Members) -> bool:
        return not any(
            isinstance(binding.member, InputMember) and not model_port_reference(binding.member.reference)
            for binding, _ in members
        )

    def patched_inputs(
        self, template: StepComposition, key: RunKey, row: ExpandedRow, axis_roles: Collection[str],
        roles: Collection[str],
    ) -> dict[str, InputBinding] | ProjectDiagnostic:
        """The bindings the row's sweep patches set, by role. A patch that does not bind is left to the row's
        resolution, which refuses it.

        A patch to a member of a binding (``inputs.<role>.checkpoint``) writes the selections of the run's binding,
        after any patch of the whole binding: the one place a run's checkpoint is written."""
        patched = {}
        members = []

        def refused(path: str, detail: str) -> ProjectDiagnostic:
            problem = ProjectDiagnostic(
                ResolutionCode.INVALID_SWEEP, path, detail, key.step, row=key.row, variant=key.variant,
            )
            origin = template.bind(
                self.variants[key.variant], variant_sources=self.variant_sources.get(key.variant),
            ).sweep_source(row, path)
            return self.locate_authored_problem(problem, origin)

        for path, write in row.patches.items():
            if (target := input_target(path)) is None:
                continue
            role = target.role
            if target.member is not None:
                members.append((path, target.role, target.member, write))
                continue
            try:
                binding = input_binding_write(role, write)
            except ValueError:
                continue
            detail = (
                "An input axis binds this input, so a sweep cannot set it." if role in axis_roles or role in row.input_keys
                else None if role in roles else "The step has no such input."
            )
            if detail is None and role == "subject" and document_subject(binding) != document_subject(
                template.inputs.get(role),
            ):
                detail = "A sweep cannot change a subject between a step and a document."
            if detail is not None:
                return refused(path, detail)
            patched[role] = binding
        for path, role, member, write in members:
            if role not in roles:
                return refused(path, "The step has no such input.")
            if member != "checkpoint" and (role in axis_roles or role in row.input_keys):
                return refused(path, "An input axis binds this input, so a sweep cannot set it.")
            try:
                patched[role] = input_member_write(patched.get(role, template.inputs.get(role)), member, write)
            except ValueError as error:
                return refused(path, diagnostic_detail(error))
        return patched

    def display_model(
        self, authored: RootDocument | None, compiled: ModelDocument, read: Callable[[str], Document | None],
    ) -> ModelDocument:
        """The Model that names ``compiled``'s members as they are authored: the Model document ``authored``, or for a
        Loaded Model the Model it was loaded from; ``compiled`` when neither can be read."""
        if authored is not None and authored.schema_id == LOADED_MODEL_SCHEMA_ID:
            reference = LoadedModelDocument.model_validate(authored.payload).model
            loaded = compose_document(read, reference.document, regions=self.regions)
            if not isinstance(loaded, ProjectDiagnostic):
                authored = loaded
        if authored is not None and authored.schema_id == STORED_MODEL_DOCUMENT_SCHEMA_ID:
            return read_payload(StoredModelDocument, authored.payload).lower(self.registries.components)
        return compiled

    def objective_in_trials(
        self, objective: ObjectiveDocument, pairing: TrialPair,
        read: Callable[[str], Document | None], *, inherited: bool = False,
    ) -> ObjectiveExecutor | tuple[Problem, ...]:
        """``objective`` compiled in the trials of ``pairing`` and the outputs of its Model;
        ``inherited`` rebinds the Objective its subject was trained with."""
        from feedbax.compiler.interface_part import interface_model
        from feedbax.compiler.model_signals import model_measure_scope
        from feedbax.execution.trial_resolution import compile_trial_objective
        from feedbax.objectives.document import ObjectiveUse

        use = ObjectiveUse.INHERITED if inherited else ObjectiveUse.TRAIN
        _, compiled = self.share(
            ("objective in trials", content_key(objective), content_key(interface_model(pairing.document)), id(pairing.model),
             id(pairing.task), use), read,
            lambda _: (pairing, compile_trial_objective(
                objective, model_measure_scope(pairing.document, pairing.model.signals), pairing.task,
                self.registries.expression_functions, use=use,
            )),
        )
        return compiled

    def share[T](
        self, key: Hashable, read_document: Callable[[str], Document | None],
        compute: Callable[[Callable[[str], Document | None]], T],
    ) -> T:
        """Work that rows share under ``key``, in this compile and in those that start from its work, computed
        again only where something it read has changed.

        ``key`` names the content the work depends on beside what it reads. A key that names a value by its ``id`` is
        one whose result holds that value. A row that reuses the work reads the documents its computation read, and
        records what it read through the input readers, so the row's memo stays exact.
        """
        entry = self.work.shared.get(key)
        # The documents are read in the computation's order up to the first that differs, which it would read too.
        if entry is None or not self.plan_reads.same(entry.reads) or not all(
            content_key(read_document(name)) == held for name, held in entry.documents
        ):
            documents: dict[str, Hashable] = {}

            def read(name: str) -> Document | None:
                document = read_document(name)
                documents[name] = content_key(document)
                return document

            with self.plan_reads.frame() as reads, _collected(self.using) as uses:
                result = compute(read)
            entry = _SharedEntry(result, tuple(documents.items()), tuple(reads.items()), tuple(uses.values()))
            self.work.shared[key] = entry
        else:
            self.plan_reads.record(entry.reads)
        self.using[-1][key] = entry
        return cast(T, entry.result)

    def encode_request(
        self, spec: RequestSpec, inputs: RequestInputs, params_from: Mapping[str, VariationEdits],
    ) -> EncodedRequest:
        """``spec`` and what the request states of its ``inputs``, encoded. ``params_from`` is each member of ``params``
        as the typed value it was dumped from."""
        def encoded(_) -> EncodedRequest:
            return request_identity.encode_request(
                spec, inputs, document_memo=self.work.request_documents,
                capture_train_task=isinstance(spec, DocumentTrainingRequestSpec), params_from=params_from,
            )

        try:
            key = "request", content_key(spec), content_key(inputs)
        except CanonicalJsonError:
            # The codec refuses the same value, and names its place.
            return encoded(None)
        return self.share(key, lambda _: None, encoded)

    def kept_evaluation(self, key: RunKey, evaluation: EvaluationFields | None) -> dict[str, Any]:
        """An Evaluate run's port, ``produces`` and output sizes under its step's keep setting, shared by the runs of
        a step that record the same fields."""
        if evaluation is None:
            return {}
        from feedbax.contracts.outputs import EVALUATE_STATES

        keep, marked = step_kept_outputs(self.variants[key.variant].steps, key.step)
        rule = keep, tuple(sorted(marked.items()))

        def kept_outputs(_) -> tuple[EvaluationFields, Mapping[str, bool | None]]:
            kept = partial(EVALUATE_STATES.kept, keep=keep, marked=marked)
            return evaluation, MappingProxyType(evaluation.produces(kept, marked))

        _, items = self.share(
            ("field items", id(evaluation)), lambda _: None, lambda _: (evaluation, evaluation.items()),
        )
        _, produces = self.share(("kept evaluation", id(evaluation), rule), lambda _: None, kept_outputs)
        return {
            "dataset_port": evaluation.port, "field_items": items, "kept_size": evaluation.size,
            "output_labels": evaluation.labels, "viewed": evaluation.viewed, "produces": produces,
        }

    def analyze_source(self, producer: RunKey, request_id: RequestId) -> DatasetStepSource:
        """What an Analyze row reads of a producer's request, shared by the rows that read it."""
        from feedbax.planner.project_analyze import DatasetStepSource

        if (known := self.analyze_sources.get(producer)) is not None:
            return known
        spec = self.decoded_spec(request_id)
        row = cast(PlannedRun, self.rows[producer])
        if isinstance(spec, SynthesisRequestSpec):
            ports = self.registries.synthesis_methods.resolve(spec.method).declaration.outputs
        elif isinstance(spec, DocumentTrainingRequestSpec):
            _, method, settings = normalize_train_method(spec, self.registries.training_methods)
            ports = {"metrics": metric_dataset_port(
                method.metric_descriptions(spec.trial_documents.objective, settings),
                tuple(map(str, range(spec.training_config.replicates))),
            )}
        else:
            ports = {"states": row.dataset_port} if row.dataset_port is not None else {}
        if (step := self.step_labels.get((producer.variant, producer.step))) is None:
            step = step_label_name(self.variants[producer.variant].steps[producer.step], producer.step)
        name = LabelName(row.key.row, row.label, kind="row")
        if isinstance(spec, DocumentTrainingRequestSpec):
            printed = step.label if row.key.row == DEFAULT_SWEEP_ROW else f"{step.label} · {row.label or 'Run'}"
            name = LabelName(row.key.row, printed, kind="row", group=step.group)
        source = self.analyze_sources[producer] = DatasetStepSource(
            spec, name, ports, step_text(step.group, step.label or ""), step, row.field_items,
            self.rollout_condition(spec) if isinstance(spec, EvaluationRequestSpec)
            and spec.evaluation_type == ROLLOUT_TYPE else None,
            row.names,
        )
        return source

    def rollout_settings(self, raw: object) -> RolloutSettings:
        """The rollout settings of an Evaluate's parameters, read once for the rows that state them."""
        return self.share(("rollout settings", content_key(raw)), lambda _: None, lambda _: authored_rollout_settings(raw))

    def rollout_parameters(self, params: JsonValue) -> RolloutParameters:
        """A rollout request's parameters, read once for the rows that state them."""
        return self.share(
            ("rollout parameters", content_key(params)), lambda _: None, lambda _: read_payload(RolloutParameters, params),
        )

    def rollout_condition(self, spec: EvaluationRequestSpec) -> str:
        """The condition a decoded rollout Evaluate ran in, derived once for the requests that share its edits."""
        params = spec.params
        # Decoded requests share equal edits, and the share keeps them, so their identity names them.
        edits = tuple(params.get(name) for name in ("variation", "best_variant_tasks"))
        _, condition = self.share(
            ("condition", *map(id, edits)), lambda _: None,
            lambda _: (edits, self.rollout_parameters(params).condition_id()),
        )
        return condition

    def analyze_model_identity(self, model: PlannedInput) -> Hashable:
        """What `analyze_pair` depends on of the Model input: its Model as it is named, which a request does not state
        whole, and the request it was evaluated under, if any."""
        reference = model.member.reference
        if model.producer is None and model.model_document is None:
            assert isinstance(reference, ContentRef)
            return "content", reference.sha256
        request = reference.request_id if model.producer is not None and isinstance(reference, ProductRef) else None
        return "document", content_key(self.analyze_model_document(model)), request

    def analyze_model_document(self, model: PlannedInput) -> ModelDocument:
        if model.producer is not None:
            if (producer := self.model_sources.get(model.producer)) is None:
                raise ValueError("The Model producer has no paired Task scope.")
            return producer.model
        if model.model_document is not None:
            return model.model_document
        bound = model.member.reference
        assert isinstance(bound, ContentRef)
        initial = decode_document_input(bound, self.documents[bound.sha256])
        assert isinstance(initial, InitialModelSource)
        return initial.document

    def analyze_pair(
        self, source: PlannedInput, model: PlannedInput, driver: InputDriver | None,
    ) -> tuple[TrialPair, ModelDocument]:
        """Resolve an Analyze operation's exact Model and Task, under the inputs it drives, before authoring its
        related fields."""
        from feedbax.compiler.model_document import complete_model_fields

        reference = source.member.reference
        assert isinstance(reference, ContentRef)
        task = decode_document_input(reference, self.documents[reference.sha256])
        assert isinstance(task, TaskDocument)
        components = self.registries.components
        document = self.analyze_model_document(model)
        input_bindings = {}
        if model.producer is not None:
            bound = model.member.reference
            if isinstance(bound, ProductRef) and (spec := self.evaluation_source_spec(bound)) is not None:
                input_bindings = spec.trial_documents.product_documents().bindings_for_same_task(task)
        paired = self.trial_pairs.pair(
            complete_model_fields(document, components), task, components,
            self.registries.expression_functions, python_tasks=self.registries.python_tasks,
            input_bindings=input_bindings, keyed_root_ports=True, input_driver=driver,
        )
        problems = paired if isinstance(paired, tuple) else paired.problems
        if problems:
            raise ValueError(problems[0].reason)
        assert not isinstance(paired, tuple)
        return paired, document

    def memoized_analyze_row(
        self, template: StepComposition, key: RunKey, inputs: Mapping[str, tuple[PlannedInput, ...]],
        resolved: SelectedRunDefinition | ResolvedStep, *, objective_bound: bool,
    ) -> _LoweredAnalyzeRow:
        project = self.variants[key.variant]
        keep = step_keep(project.steps, key.step)

        def lower(read_document):
            return self.lower_analyze_row(
                template, key, inputs, resolved, read_document, objective_bound=objective_bound, keep=keep,
            )

        if self.previous is None:
            return lower(project.documents.get)
        upstream = []
        source_facts = []
        for bindings in inputs.values():
            for binding in bindings:
                source_facts.append((binding.selection, binding.best_path, binding.model_document))
                if binding.producer is None or isinstance(binding.member, DefinitionMember):
                    continue
                if (element := binding.element) is not None:
                    upstream.append(self.rows[element.run].elements[element])
                else:
                    producer = cast(PlannedRun, self.rows[binding.producer])
                    model = self.model_sources.get(binding.producer)
                    step = producer.key.step
                    named = self.step_labels[key.variant, step] = step_label_name(project.steps[step], step)
                    upstream.append((
                        producer.dataset_port, producer.label, named, producer.names,
                        model.named if model is not None else None,
                    ))
        return self.kept_work(
            "analyze_rows", (key.variant, key.step), key,
            (
                self.rows[key], objective_bound, keep, tuple(inputs.items()),
                tuple(source_facts), tuple(upstream), resolved.payload, resolved.document_ids, resolved.document_pointers,
                resolved.document_uses, resolved.document_problems, resolved.input_documents,
            ),
            self.authored_inputs[key.variant], lower,
        )

    def lower_analyze_row(
        self,
        template: StepComposition,
        key: RunKey,
        inputs: Mapping[str, tuple[PlannedInput, ...]],
        resolved: SelectedRunDefinition | ResolvedStep,
        read_document: Callable[[str], Document | None],
        *,
        objective_bound: bool,
        keep: bool,
    ) -> _LoweredAnalyzeRow:
        from feedbax.compiler.model_document import inspect_model_signals, lower_model_document
        from feedbax.compiler.model_ports import ModelRegistryPorts
        from feedbax.compiler.model_signals import model_wire_paths
        from feedbax.planner.model_state import planned_state_field
        from feedbax.planner.project_analyze import lower_analyze
        from feedbax.trial_dataset_coordinates import planned_trial_variable_fields

        authority = ModelRegistryPorts(self.registries.components)

        def shared[T](
            kind: str, role: str, parts: tuple[Hashable, ...], compute: Callable[[Callable[[str], Document | None]], T],
        ) -> T:
            authored = optional_digest(resolved.input_documents.get(role))
            return self.share((kind, key.variant, authored, *parts), read_document, compute)

        def pair_key(task: PlannedInput, model: PlannedInput, driver: InputDriver | None) -> Hashable:
            reference = task.member.reference
            assert isinstance(reference, ContentRef)
            return reference.sha256, self.analyze_model_identity(model), driver

        def pair(task: PlannedInput, model: PlannedInput, driver: InputDriver | None) -> tuple[TrialPair, ModelDocument]:
            return self.share(
                ("pair", pair_key(task, model, driver)), read_document,
                lambda _: self.analyze_pair(task, model, driver),
            )

        def trial_fields(
            role: str, task: PlannedInput, model: PlannedInput, dimension: str, driver: InputDriver | None,
        ) -> tuple[dict[str, FieldDescriptor], TrialValueNames]:
            authored = resolved.input_documents[role]
            if authored.schema_id != STORED_TASK_DOCUMENT_SCHEMA_ID:
                return {}, {}

            def compute(read: Callable[[str], Document | None]) -> tuple[dict[str, FieldDescriptor], TrialValueNames]:
                paired, _ = pair(task, model, driver)
                task_document = paired.task_source
                assert isinstance(task_document, TaskDocument)
                authored_task = read_payload(StoredTaskDocument, authored.payload)
                trials = paired.task.condition_ids
                fields = planned_trial_variable_fields(
                    paired.task, (dimension,), task=task_document, trials=trials,
                    labels=_task_variable_labels(paired.task.interface.variables, authored_task),
                )
                members = trials or ("0",)
                names = trial_coordinate_value_names(
                    trial_value_names(authored_task, task_document, read),
                    dimension=dimension, ids=members, parts=trial_name_parts(authored_task, task_document, read),
                )
                return {
                    dimension: FieldDescriptor(dims=(dimension,), dtype="text", inline_values=members),
                    **fields,
                }, names

            return shared("trial", role, (pair_key(task, model, driver), dimension), compute)

        def display_model(role: str, display: ModelDocument, read: Callable[[str], Document | None]) -> ModelDocument:
            return self.display_model(resolved.input_documents.get(role), display, read)

        def state_field(
            role: str, task: PlannedInput, model: PlannedInput, dimension: str, driver: InputDriver | None,
        ) -> tuple[FieldDescriptor, dict[str, str]]:
            def compute(read: Callable[[str], Document | None]) -> tuple[FieldDescriptor, dict[str, str]]:
                paired, display = pair(task, model, driver)
                return planned_state_field(paired.model.retained_state, display_model(role, display, read), dimension, authority)

            return shared("state", role, (pair_key(task, model, driver), dimension), compute)

        def address_choices(
            role: str, task: PlannedInput | None, model: PlannedInput, operation: RegisteredOperation, setting: str,
            selector: ModelSelector, driver: InputDriver | None,
        ) -> tuple[tuple[JsonValue, str], ...]:
            def compute(read: Callable[[str], Document | None]) -> tuple[tuple[JsonValue, str], ...]:
                if task is None:
                    paired, resolved_model = None, self.analyze_model_document(model)
                else:
                    paired, resolved_model = pair(task, model, driver)
                display = display_model(role, resolved_model, read)
                if selector == "model_wires":
                    lowered = paired.lowered if paired is not None else lower_model_document(
                        resolved_model, authority.registry,
                        supplied_inputs=frozenset(port.name for port in resolved_model.ports.inputs),
                    )
                    return tuple(
                        (address.model_dump(mode="json"), label)
                        for address, label in model_wire_paths(display, lowered.graph, authority)
                    )
                table = paired.model.signals if paired is not None else inspect_model_signals(resolved_model, authority.registry)
                return operation.signal_choices(setting, display, table, authority)

            paired_with = pair_key(task, model, driver) if task is not None else self.analyze_model_identity(model)
            # Of the operation, only the setting's predicate decides which signals it offers.
            predicate = operation.signal_predicates.get(setting) if selector != "model_wires" else None
            return shared("address", role, (paired_with, selector, predicate), compute)

        def share[T](key: Hashable, compute: Callable[[], T]) -> T:
            return self.share(key, lambda _: None, lambda _: compute())

        datasets = {
            source.producer: self.analyze_source(source.producer, reference.request_id)
            for sources in inputs.values() for source in sources
            if source.producer is not None and isinstance(reference := source.member.reference, ProductRef)
            and reference.request_id.partition(":")[0] in {"evaluate", "synthesize", "train"}
        }
        (elements, encoded, problems, figures, dataset_inputs, dataset_outputs,
         objective_required, model_selector_choices, composites) = lower_analyze(
            key,
            resolved.payload,
            resolved.document_ids,
            resolved.document_pointers,
            read_document,
            tuple(replace(problem, row=key.row, variant=key.variant) for problem in resolved.document_problems),
            inputs,
            datasets,
            {
                producer: self.rows[producer.run].elements[producer]
                for sources in inputs.values() for source in sources
                if (producer := source.element) is not None
            },
            self.registries.operations,
            self.regions,
            figure_templates=self.registries.figure_templates,
            objective_bound=objective_bound,
            keep=keep,
            task_trial_fields=trial_fields,
            model_state_field=state_field,
            model_address_choices=address_choices,
            share=share,
        )
        original = self.rows[key]
        run = PlannedAnalyzeRun(
            key, original.kind, original.label, original.coordinates,
            MappingProxyType(elements), MappingProxyType(dict(inputs)), MappingProxyType(figures),
            MappingProxyType(dataset_inputs),
            MappingProxyType({name: MappingProxyType(ports) for name, ports in dataset_outputs.items()}),
            objective_required=objective_required,
            model_selector_choices=MappingProxyType(model_selector_choices),
            composites=MappingProxyType(composites),
            axis_keys=original.axis_keys,
            input_axes=original.input_axes,
            kept_axes=original.kept_axes, own_values=original.own_values,
            document_ids=MappingProxyType(dict(resolved.document_ids)),
            document_uses=resolved.document_uses,
            followed_values=original.followed_values,
        )
        return _LoweredAnalyzeRow(run, tuple(encoded), tuple(problems))

    def rank_input(
        self, name: str, template: StepComposition, role: Role, members: _Members,
        subset: PlannedSubset, reference: StepReference, at: str,
    ) -> tuple[_Members, dict[str, str], PlannedSubset] | ProjectDiagnostic:
        path = f"{at}.where"
        if role.name != "subject":
            reason = "Best currently binds saved Evaluate subjects."
        elif reference.checkpoint not in (None, "last"):
            reason = "Best requires the selected Train's last checkpoint."
        else:
            return self.rank_groups(name, template, role, members, subset, reference, f"{path}.rule")
        return ProjectDiagnostic(ResolutionCode.BAD_REFERENCE, f"{path}.rule", reason, name)

    def rank_groups(
        self, name: str, template: StepComposition, role: Role, members: _Members, subset: PlannedSubset,
        reference: StepReference, path: str,
    ) -> tuple[_Members, dict[str, str], PlannedSubset] | ProjectDiagnostic:
        best = subset.best
        assert best is not None
        written = subset.terms.rule[best.span.start:best.span.end]
        source = step_label_name(self.variants[members[0][1].key.variant].steps[reference.step], reference.step) \
            if members else None

        def refusal(detail: str, field: str = path) -> ProjectDiagnostic:
            return ProjectDiagnostic(ResolutionCode.BAD_REFERENCE, field, detail, name, span=best.span)

        axes = tuple(sorted(best.per))
        if len(set(axes)) != len(axes):
            return refusal(f"{written}: per names an axis twice.")
        if not members:
            return refusal("Best requires at least one candidate.")
        groups: dict[tuple[str, ...], list[tuple[PlannedInput, PlannedRow]]] = {}
        for item, producer in members:
            assert producer is not None
            for axis in axes:
                if axis not in producer.coordinates:
                    return refusal(f"{written}: {axis} is missing on {producer.key.variant}/{producer.key.row}.")
            group = tuple(producer.coordinates[axis].value_id for axis in axes)
            grouped = groups.setdefault(group, [])
            if grouped and any(
                not same_typed_value(producer.coordinates[axis].value, grouped[0][1].coordinates[axis].value)
                for axis in axes
            ):
                return refusal(f"{written}: group {dict(zip(axes, group, strict=True))!r} has conflicting axis values.")
            grouped.append((item, producer))
        if best.count * len(groups) > 1 and not (
            template.sweep is not None and any(
                isinstance(axis, InputAxis) and axis.input == role.name for axis in template.sweep.axes.values()
            )
        ):
            return refusal(f"{written}: more than one rank requires a subject input axis.")

        ranked = []
        planned_groups = []
        for group, grouped in groups.items():
            coordinates = dict(zip(axes, group, strict=True))
            if best.count > len(grouped):
                target = f" in group {coordinates!r}" if coordinates else ""
                return refusal(f"{written}: asks for {best.count} of {len(grouped)} runs{target}.")
            candidates = []
            keys = []
            waiting = next((producer.key for _, producer in grouped if self.cannot_run(producer.key)), None)
            for _, producer in grouped:
                keys.append(producer.key)
                if waiting is None:
                    assert isinstance(producer, PlannedRun)
                    candidates.append(
                        ProductRef(request_id=producer.request_id, role=role.product_role, select=LastMember()),
                    )
            ranks = []
            for position in range(1, best.count + 1):
                member: InputMember | PendingMember = (
                    InputMember(key=best_rank_key(position, coordinates), reference=BestRank(
                        metric=best.metric, order=best.order, count=best.count, rank=position, candidates=tuple(candidates),
                    )) if waiting is None else PendingMember(
                        key=best_rank_key(position, coordinates),
                        reference=ProducerRow(variant=waiting.variant, step=waiting.step, row=waiting.row),
                    )
                )
                ranks.append(member.key)
                ranked.append((PlannedInput(
                    None, member, candidates=tuple(keys), selection=reference,
                    named=MappingProxyType({"source": source}) if source is not None else MappingProxyType({}),
                    best_path=path, ranked_per=axes,
                ), grouped[0][1]))
            planned_groups.append(PlannedRankGroup(MappingProxyType(coordinates), tuple(ranks)))
        return tuple(ranked), {}, replace(subset, rank_groups=tuple(planned_groups))

    def subset_origin(
        self, variant: str, step: str, at: str, document: str | None, term: Literal["rule", "rows"],
    ) -> ValueSource:
        """Where the subset terms of the selection at ``at`` (``inputs.<role>`` or ``inputs.<role>.<i>``) are authored."""
        if document is not None:
            authored = ("documents", document, "payload", term)
            source = ValueSource("document", document, pointer((term,)))
        else:
            _, role, *item = at.split(".")
            composition = self.compose(variant, step)
            assert not isinstance(composition, ProjectDiagnostic), "A step's rows plan only when it composes."
            step = composition.input_authors.get(role, step)
            path = ("inputs", role, *item, "where", term)
            authored = ("steps", step, *path)
            source = ValueSource("step", step, pointer(path), step=step)
        for target in reversed(self.variant_rows[variant].patches):
            parts = tuple(target.split("."))
            shared = min(len(authored), len(parts))
            if authored[:shared] == parts[:shared]:
                return ValueSource("variant", variant, pointer(parts), variant=variant)
        return source

    def read_terminal_train(self, run: str) -> TerminalTrainSource | None:
        reader = self.readers.terminal_train
        if reader is None or (terminal := reader(run)) is None:
            return None
        return self.terminal_sources.setdefault(terminal.request_id, terminal)

    def member_coordinates(self, run: PlannedRow) -> dict[str, SweepCoordinate]:
        """What a gathered row is about: its coordinates, and for an Evaluate row the ``model`` it evaluates and the
        document its input axis gives it."""
        coordinates = dict(run.coordinates)
        if run.kind == "evaluate" and document_subject(self.steps[run.key.variant, run.key.step].inputs.get("subject")):
            coordinates.update(run.input_axes)
        if (model := subject_model(self.variants, run)) is None:
            return coordinates
        producer, name = model
        trained = self.rows[producer].coordinates if producer is not None else {}
        for label, coordinate in {"model": SweepCoordinate(name.key, name.label), **trained}.items():
            prior = coordinates.setdefault(label, coordinate)
            if prior.value_id != coordinate.value_id:
                project = self.variants[run.key.variant]
                step_name = member_name(project.steps, run.key.step)
                subject_name = member_name(project.documents, name.key) if name.kind == "document" else name.outside
                raise ValueError(
                    f"{step_name}/{run.key.row} and its subject {subject_name!r} "
                    f"give label {label!r} different values"
                )
        return coordinates

    def carried_names(self, run: PlannedRow) -> dict[StepLabel, LabelName]:
        """What the step labels that the row's input axes carried into it name: what they name on the members those
        axes chose."""
        bindings = _planned_bindings(run)
        expanded = self.expanded.get(run.key)
        if bindings is None or expanded is None:
            return {}
        return {
            label: name
            for role, key in expanded.input_keys.items()
            for binding in bindings.get(role, ()) if binding.member.key == key
            for label, name in binding.named.items() if label in binding.coordinates
        }

    def member_labels(
        self, run: PlannedRow, coordinates: Mapping[str, SweepCoordinate], *, gathers_variants: bool,
    ) -> tuple[dict[str, PlannedLabel], dict[StepLabel, LabelName]]:
        """The labels a stacked dataset carries: the content labels, and the step labels by what they name."""
        named: dict[StepLabel, LabelName] = {"source": step_label_name(self.variants[run.key.variant].steps[run.key.step], run.key.step)}
        if (model := subject_model(self.variants, run)) is not None:
            named["model"] = model[1]
        else:
            named |= {
                label: name for label, name in self.carried_names(run).items()
                if label in coordinates and label not in named
            }
        labels: dict[str, PlannedLabel] = {"variant": MemberLabel(value_id=run.key.variant)} if gathers_variants else {}
        for label, coordinate in coordinates.items():
            if label not in named:
                labels[label] = MemberLabel(value_id=coordinate.value_id, value=coordinate.value)
        return labels, named

    def select_input(
        self,
        variant: str,
        name: str,
        template: StepComposition,
        role: Role,
        active: tuple[tuple[str, str], ...],
        binding: InputBinding | None | EllipsisType = ...,
    ) -> tuple[_Members, dict[str, str], dict[str, PlannedSubset]] | ProjectDiagnostic:
        """The role's members and omissions, and the subset of each selection by its input ID: of its authored binding,
        or of ``binding``, which a sweep patch sets."""
        reference = template.inputs.get(role.name) if binding is ... else binding
        if isinstance(reference, list):
            return self.select_list(variant, name, template, role, active, reference)
        selected = self.select_reference(variant, name, template, role, active, reference, f"inputs.{role.name}")
        if isinstance(selected, ProjectDiagnostic):
            return selected
        members, omissions, subset = selected
        subsets = {role.name: subset} if subset is not None else {}
        return members, omissions, subsets

    def follow_roles(
        self, variant: str, name: str, selection: _Selection, references: Mapping[str, FollowedReference],
        role_of: Callable[[str], Role],
    ) -> None:
        """Resolve each followed role into ``selection`` after the role it follows.

        A followed member is the binding its root member's producer row gave the followed role, under that member's
        key; a member of a role read for its definition is the producer row itself. A member whose producer cannot be
        followed is refused, by its root member's key. The producer's labels stay with the producer: a row labels the
        followed members it reads as ``role_of`` labels an authored binding of them."""
        failed: set[str] = set()

        def problem(role: str, detail: str, **fields: Any) -> ProjectDiagnostic:
            return ProjectDiagnostic(
                ResolutionCode.BAD_REFERENCE, f"inputs.{role}", detail, name, variant=variant, **fields,
            )

        def resolve(role: str, chain: tuple[str, ...]) -> None:
            if role in selection.members or role in failed:
                return
            reference = references[role]
            source = reference.of
            if source == role or source in chain:
                failed.add(role)
                cycle = (*(chain[chain.index(source):] if source in chain else ()), role, source)
                selection.problems.append(problem(role, "Followed inputs form a cycle: " + " → ".join(cycle) + "."))
                return
            if source in references:
                resolve(source, (*chain, role))
            if source not in selection.members:
                failed.add(role)
                selection.problems.append(problem(role, f"{source!r} has no runs to follow."))
                return
            members: list[tuple[PlannedInput, PlannedRow | None]] = []
            owners: list[str] = []
            refused: dict[str, ProjectDiagnostic] = {}
            for (binding, run), owner in zip(selection.members[source], selection.owners[source], strict=True):
                producer = binding.producer
                key = binding.member.key
                if producer is None:
                    refused[owner] = problem(role, f"{source!r} member {key!r} is not made by a run of this project.")
                    continue
                if reference.input is None:
                    members.append((PlannedInput(
                        producer, DefinitionMember(
                            key=key, reference=ProducerRow(variant=producer.variant, step=producer.step, row=producer.row),
                        ),
                        coordinates=binding.coordinates, named=binding.named, followed=reference,
                    ), self.rows.get(producer)))
                    owners.append(owner)
                    continue
                producer_row = self.rows.get(producer)
                bindings = _planned_bindings(producer_row)
                if bindings is None:
                    refused[owner] = problem(
                        role, f"{self.row_title(producer)} has a Problem, so what it bound at {reference.input!r} is not known.",
                        blocked_by=producer,
                    )
                    continue
                found = bindings.get(reference.input, ())
                if not found:
                    refused[owner] = problem(role, f"{self.row_title(producer)} binds no input {reference.input!r}.")
                    continue
                for item in found:
                    member_key = key if len(found) == 1 else f"{key}/{item.member.key}"
                    members.append((
                        replace(
                            item, member=item.member.model_copy(update={"key": member_key}), labels={},
                            selection=None, followed=reference,
                        ),
                        self.rows.get(item.producer) if item.producer is not None else None,
                    ))
                    owners.append(owner)
            selection.members[role] = tuple(members)
            selection.roles[role] = role_of(role)
            selection.roots[role] = selection.roots[source]
            selection.owners[role] = tuple(owners)
            if refused:
                selection.refused[role] = refused

        for role in references:
            resolve(role, ())

    def row_title(self, key: RunKey) -> str:
        """The step and run a Problem names."""
        step = member_name(self.variants[key.variant].steps, key.step)
        row = self.rows.get(key)
        if row is None or len(self.step_rows(key.variant, key.step)) <= 1:
            return step
        return f"{step} · {self.run_name(row)}"

    def followed_payload(self, key: RunKey) -> Payload | None:
        """The producer row's composed payload, composed once however many rows follow it."""
        if key not in self.followed_payloads:
            self.followed_payloads[key] = self.compose_followed(key)
        return self.followed_payloads[key]

    def compose_followed(self, key: RunKey) -> Payload | None:
        template = self.compose(key.variant, key.step)
        row = self.expanded.get(key)
        if row is None or isinstance(template, ProjectDiagnostic):
            return None
        resolved = self.resolve_row(template, key, row, None, check_requires=False)
        return freeze_json(resolved.payload) if isinstance(resolved, ResolvedStep) else None

    def followed_value(
        self, inputs: Mapping[str, tuple[PlannedInput, ...]], value: FollowedValue,
    ) -> JsonValue | str:
        """The value a row's member of ``value.of`` has at the path, or why it has none."""
        members = inputs.get(value.of, ())
        if not members:
            return f"{value.of!r} has no run to follow."
        if len(members) != 1:
            return f"{value.of!r} has {len(members)} runs for this row; a value follows one."
        (member,) = members
        producer = member.producer
        if producer is None:
            return f"{value.of!r} is not made by a run of this project."
        payload = self.followed_payload(producer)
        if payload is None:
            return f"{self.row_title(producer)} has a Problem, so its {value.value} is not known."
        found, read = value_at(payload, value.value.split("."))
        if not found:
            kind = self.variants[producer.variant].steps[producer.step].kind
            basis = (
                train_sweep_basis(payload, value.value, self.registries.training_methods) if kind == "train"
                else declared_basis(step_inline_model(kind, payload), payload, (tuple(value.value.split(".")),),
                                    registries=self.regions)
            )
            found, read = value_at(basis, value.value.split("."))
        if not found:
            return f"{self.row_title(producer)} has no {value.value}."
        return read

    def follow_patches(
        self, template: StepComposition, key: RunKey, row: ExpandedRow, inputs: Mapping[str, tuple[PlannedInput, ...]],
    ) -> ExpandedRow | ProjectDiagnostic:
        """The row with each followed patch value resolved from its producer row, before the site validates it."""
        patches = dict(row.patches)
        for path, write in row.patches.items():
            if not isinstance(write, SetValue) or (followed := _followed_value_shape(write.value)) is None:
                continue
            value = self.followed_value(inputs, followed)
            if isinstance(value, str):
                problem = ProjectDiagnostic(
                    ResolutionCode.BAD_REFERENCE, path, value, key.step, row=key.row, variant=key.variant,
                )
                origin = template.bind(
                    self.variants[key.variant], variant_sources=self.variant_sources.get(key.variant),
                ).sweep_source(row, path)
                return self.locate_authored_problem(problem, origin)
            patches[path] = write.model_copy(update={"value": value})
            self.record_followed(key, path, value)
        return replace(row, patches=MappingProxyType(patches)) if patches != dict(row.patches) else row

    def record_followed(self, key: RunKey, at: str, value: JsonValue) -> None:
        row = self.rows[key]
        self.rows[key] = replace(row, followed_values=MappingProxyType({**row.followed_values, at: value}))

    def follow_parameters(
        self, key: RunKey, payload: Payload, inputs: Mapping[str, tuple[PlannedInput, ...]],
    ) -> tuple[Payload, tuple[ProjectDiagnostic, ...], dict[str, str]]:
        """The Analyze payload with each operation parameter that follows a producer row resolved to its value, the
        Problems of those that cannot, and what a Problem of each resolved one's type says instead of the validator,
        by its path. Inside a composite, ``of`` names the composite's input, read through the step input it is wired
        to."""
        problems: list[ProjectDiagnostic] = []
        misfits: dict[str, str] = {}

        def follow(payload: Payload, at: tuple[str, ...], roles: Mapping[str, str | None] | None, prefix: str) -> Payload:
            """``roles`` maps a composite's input to the step input it is wired to; ``None`` at the top level."""
            operations = payload.get("operations")
            if not isinstance(operations, dict):
                return payload

            def step_role(name: str) -> str | None:
                return name if roles is None else roles.get(name)

            resolved: dict[str, Any] = {}
            for element, operation in operations.items():
                if not isinstance(operation, dict):
                    continue
                here = (*at, "operations", element)
                if isinstance(base := operation.get("base"), dict) and isinstance(inline := base.get("inline"), dict):
                    wires = operation.get("inputs")
                    inner = {
                        role: step_role(wire["input"]) for role, wire in wires.items()
                        if isinstance(wire, dict) and isinstance(wire.get("input"), str)
                    } if isinstance(wires, dict) else {}
                    followed_inline = follow(inline, (*here, "base", "inline"), inner, f"{prefix}{element}/")
                    if followed_inline is not inline:
                        resolved[element] = operation | {"base": base | {"inline": followed_inline}}
                    continue
                params = operation.get("params")
                if not isinstance(params, dict):
                    continue
                followed = {
                    parameter: value for parameter, raw in params.items() if (value := _followed_value_shape(raw)) is not None
                }
                if not followed:
                    continue
                written = dict(params)
                for parameter, value in followed.items():
                    path = ".".join((*here, "params", parameter))
                    role = step_role(value.of)
                    read = (
                        self.followed_value(inputs, value.model_copy(update={"of": role})) if role is not None
                        else f"The composite does not wire its input {value.of!r} to a step input."
                    )
                    if isinstance(read, str):
                        problems.append(ProjectDiagnostic(
                            ResolutionCode.BAD_REFERENCE, f"payload.{path}", read,
                            key.step, row=key.row, variant=key.variant, element=prefix + element,
                        ))
                        continue
                    written[parameter] = read
                    self.record_followed(key, path, read)
                    misfits[f"payload.{path}"] = f"The {value.value} that {value.of!r}'s run has does not fit this parameter."
                resolved[element] = operation | {"params": written}
            return payload | {"operations": operations | resolved} if resolved else payload

        return follow(payload, (), None, ""), tuple(problems), misfits

    def record_subsets(self, variant: str, step: str, subsets: Mapping[str, PlannedSubset]) -> None:
        for input_id, subset in subsets.items():
            self.subsets[variant, step, input_id] = subset

    def select_list(
        self,
        variant: str,
        name: str,
        template: StepComposition,
        role: Role,
        active: tuple[tuple[str, str], ...],
        references: list[StepReference],
    ) -> tuple[_Members, dict[str, str], dict[str, PlannedSubset]] | ProjectDiagnostic:
        """Gather the members of several selections.

        Each selection is named by its source: its step's key, or the key of the operation output it reads. Outputs of
        one key read from different steps are named by their steps, so a member keeps its name, and anything that names
        it its member, when another selection is removed or moved. A second selection of one step takes the next suffix
        (``train-2``). A ranked
        member is qualified by its selection's name (``train/rank-1``), and a key two selections share is qualified the
        same way, so no edit of one selection renames another's members.
        """
        path = f"inputs.{role.name}"
        if not role.gathers:
            return ProjectDiagnostic(ResolutionCode.BAD_REFERENCE, path, "this input takes one selection", name)
        if not references:
            return ProjectDiagnostic(ResolutionCode.BAD_REFERENCE, path, "list at least one selection", name)
        selections = []
        subsets = {}
        owners: dict[str, list[object]] = {}
        qualifiers = {}
        element_steps: dict[str, set[str]] = {}
        for reference in references:
            if reference.element is not None:
                element_steps.setdefault(reference.element, set()).add(reference.step)
        for index, reference in enumerate(references):
            item = f"{path}.{index}"
            selected = self.select_reference(variant, name, template, role, active, reference, item)
            if isinstance(selected, ProjectDiagnostic):
                return selected
            members, _, subset = selected
            source = reference.element if reference.element is not None and len(element_steps[reference.element]) == 1 \
                else reference.step
            card = next((binding.producer.step for binding, _ in members if binding.producer is not None), reference.step)
            owner = index if subset is not None and subset.ranks else card
            named = owners.setdefault(source, [])
            if owner not in named:
                named.append(owner)
            position = named.index(owner)
            qualifier = source if position == 0 else f"{source}-{position + 1}"
            qualifiers.update({id(binding): qualifier for binding, _ in members})
            if subset is not None and subset.ranks:
                keys = {key: f"{qualifier}/{key}" for key in subset.ranks}
                members = tuple(
                    (replace(binding, member=binding.member.model_copy(update={"key": keys[binding.member.key]})), run)
                    for binding, run in members
                )
                qualifiers.update({id(binding): qualifier for binding, _ in members})
                subset = replace(subset, rank_groups=tuple(
                    replace(group, ranks=tuple(keys[key] for key in group.ranks)) for group in subset.rank_groups
                ))
            selections.extend(members)
            if subset is not None:
                subsets[item.removeprefix("inputs.")] = subset
        counts = Counter(binding.member.key for binding, _ in selections)
        qualified = []
        for binding, run in selections:
            key = binding.member.key
            if counts[key] > 1 and not isinstance(binding.member.reference, BestRank):
                key = f"{qualifiers[id(binding)]}/{key}"
            qualified.append((replace(binding, member=binding.member.model_copy(update={"key": key})), run))
        keys = [binding.member.key for binding, _ in qualified]
        if len(set(keys)) != len(keys):
            repeated = sorted(key for key, count in Counter(keys).items() if count > 1)
            return ProjectDiagnostic(
                ResolutionCode.BAD_REFERENCE, path, f"selections repeat the members {repeated!r}", name,
            )
        return tuple(qualified), {}, subsets

    def select_reference(
        self,
        variant: str,
        name: str,
        template: StepComposition,
        role: Role,
        active: tuple[tuple[str, str], ...],
        reference: Reference | None,
        path: str,
    ) -> (
        tuple[_Members, dict[str, str], PlannedSubset | None]
        | ProjectDiagnostic
    ):
        if reference is None or isinstance(reference, OmittedReference):
            if role.required:
                return ProjectDiagnostic(
                    ResolutionCode.BAD_REFERENCE, path, "required input is missing", name
                )
            return (), {role.name: reference.not_applicable} if reference else {}, None
        if isinstance(reference, RunReference) and role.name == "subject":
            try:
                terminal = self.read_terminal_train(reference.run)
                if terminal is None:
                    raise ValueError(f"No successful Train result for run {reference.run!r} in this project Store.")
                member = InputMember(
                    key=DEFAULT_SWEEP_ROW,
                    reference=ProductRef(request_id=terminal.request_id, role=role.product_role, select=LastMember()),
                )
            except (OSError, ValueError) as error:
                return ProjectDiagnostic(ResolutionCode.BAD_REFERENCE, path, diagnostic_detail(error), name)
            return ((PlannedInput(None, member, terminal=terminal.subject), None),), {}, None
        if isinstance(reference, LoadedModelReference) and role.name == "checkpoint" and role.producer_kind == "train":
            if reference.source.unresolved or reference.source.pointer:
                return ProjectDiagnostic(
                    ResolutionCode.BAD_REFERENCE, path, "Choose a Loaded Model document.", name,
                    missing_subject=reference.source.document if reference.source.unresolved else None,
                )
            document = compose_document(self.variants[variant].documents.get, reference.source.document, regions=self.regions, use="Loaded Model")
            if isinstance(document, ProjectDiagnostic):
                return replace(document, path=path, step=name)
            try:
                source = authored_document_input(reference, document)
                assert isinstance(source, ImportedModelSource)
                self.read_imported_model(reference, document, source)
            except (OSError, ValueError) as error:
                return ProjectDiagnostic(ResolutionCode.BAD_REFERENCE, path, diagnostic_detail(error), name)
            return ((_plan_document_content(source, self.documents, components=self.registries.components), None),), {}, None
        if not isinstance(reference, StepReference):
            return ProjectDiagnostic(
                ResolutionCode.UNSUPPORTED_PLAN,
                path,
                "a same-project step or row reference is required",
                name,
            )
        if reference.unresolved:
            target = reference.element or reference.step
            return ProjectDiagnostic(
                ResolutionCode.BAD_REFERENCE, path, "The input reference is unresolved.",
                name, missing_subject=target,
            )
        if role.definition and (
            reference.checkpoint is not None or reference.element is not None or reference.product is not None
        ):
            return ProjectDiagnostic(
                ResolutionCode.BAD_REFERENCE, path,
                "This role reads a step's runs, without a checkpoint, element or product.", name,
            )
        reads_train = role.operation_outputs and reference.element is None and getattr(
            self.variants[variant].steps.get(reference.step), "kind", None,
        ) == "train"
        if reads_train:
            if reference.product not in (None, "metrics"):
                return ProjectDiagnostic(
                    ResolutionCode.BAD_REFERENCE, path, "A Train step's dataset is its metrics.", name,
                )
            role = replace(role, producer_kind="train", product_role="metrics")
        synthesis_dataset = role.operation_outputs and reference.element is None and reference.product is not None and not reads_train
        product_dataset = synthesis_dataset or reads_train
        if role.operation_outputs and reference.product is not None and not reads_train:
            role = replace(role, producer_kind="synthesize" if synthesis_dataset else "analyze", product_role=reference.product)
        element_input = role.producer_kind == "analyze"
        if element_input:
            if reference.element is None or reference.product != role.product_role:
                return ProjectDiagnostic(
                    ResolutionCode.BAD_REFERENCE, path,
                    f"declare a render element and its {role.product_role!r} product", name,
                )
        elif not product_dataset and (reference.element is not None or reference.product is not None):
            return ProjectDiagnostic(
                ResolutionCode.BAD_REFERENCE, path,
                "this input selects a step row without an element or product", name,
            )
        if element_input:
            card = self.plan_reads.holding(HoldingRead(variant, reference.step, reference.element))
            if isinstance(card, AddressProblem):
                return ProjectDiagnostic(
                    ResolutionCode.BAD_REFERENCE, f"{path}.element", card.detail, name,
                    missing_subject=card.missing_subject,
                )
            reference = reference.model_copy(update={"step": card})
        if reference.checkpoint is not None and role.product_role != "checkpoint":
            return ProjectDiagnostic(
                ResolutionCode.BAD_REFERENCE, f"{path}.checkpoint",
                "this product does not take a Train checkpoint selector", name,
            )
        terms = reference.where
        subset_document = None
        if isinstance(terms, NamedSubset):
            subset_document = terms.subset
            if terms.unresolved:
                return ProjectDiagnostic(
                    ResolutionCode.MISSING_DOCUMENT, f"{path}.where", missing_document_detail("Subset"),
                    name, document=subset_document, missing_subject=subset_document,
                )
            document = compose_document(
                self.variants[variant].documents.get, subset_document, regions=self.regions, use="Subset",
            )
            if isinstance(document, ProjectDiagnostic):
                return replace(document, path=f"{path}.where", step=name)
            try:
                terms = SubsetTerms.model_validate(document.payload)
            except ValidationError as error:
                return ProjectDiagnostic(
                    ResolutionCode.INVALID_DOCUMENT,
                    f"{path}.where",
                    diagnostic_detail(error),
                    name,
                    document=subset_document,
                )
        variants = (
            (variant,)
            if reference.variants is None
            else self.variant_order
            if reference.variants == "all"
            else tuple(reference.variants)
        )
        if not variants or len(variants) != len(set(variants)):
            return ProjectDiagnostic(
                ResolutionCode.BAD_REFERENCE,
                f"{path}.variants",
                "variants must name a nonempty set of distinct variants",
                name,
            )
        if terms is not None and terms.bound_ranks:
            addressed_variants = tuple(dict.fromkeys(rank.variant for rank in terms.bound_ranks))
            if reference.variants is None:
                variants = addressed_variants
            elif outside := sorted(set(addressed_variants).difference(variants)):
                return ProjectDiagnostic(
                    ResolutionCode.BAD_REFERENCE, f"{path}.where.bound_ranks",
                    f"measured member variants outside reference scope: {outside!r}", name,
                )
        runs: tuple[PlannedRow, ...] = ()
        accepted = {producer.kind: producer.product for producer in role.producers}
        product_roles: set[str] = set()
        for source_variant in variants:
            target = source_variant, reference.step
            if target in active:
                chain = " -> ".join(f"{v}/{member_name(self.variants[v].steps, s)}" for v, s in (*active, target))
                return ProjectDiagnostic(ResolutionCode.STEP_CYCLE, path, chain, name)
            project = self.variants.get(source_variant)
            producer = project.steps.get(reference.step) if project is not None else None
            if producer is None or producer.kind not in accepted:
                label = member_name(project.steps if project is not None else self.project.steps, reference.step)
                return ProjectDiagnostic(
                    ResolutionCode.BAD_REFERENCE,
                    path,
                    f"{source_variant}/{label} must be a {' or '.join(accepted)} step",
                    name, missing_subject=reference.step if producer is None else None,
                )
            product_roles.add(accepted[producer.kind])
            self.step(*target, active)
            self.outputs[-1].sources.add(target)
            runs += self.step_rows(*target)
        if len(product_roles) != 1:
            return ProjectDiagnostic(ResolutionCode.BAD_REFERENCE, path, "The selected steps publish different products.", name)
        product_role, = product_roles
        if product_role == "model" and reference.checkpoint is not None:
            return ProjectDiagnostic(
                ResolutionCode.BAD_REFERENCE, f"{path}.checkpoint", "Synthesize publishes one model without checkpoints.", name,
            )
        candidate_count = len(runs)

        def member_key(run: PlannedRow) -> str:
            key = run.key
            return producer_member_key(key.variant, key.row, gathers_variants=reference.variants is not None)

        def rule_problem(error: RuleRefusal) -> ProjectDiagnostic:
            problem_path = pointer(tuple(error.path.split(".")))
            return ProjectDiagnostic(
                ResolutionCode.BAD_REFERENCE, f"{path}.where.{error.path}", error.detail, name, span=error.span,
                document=subset_document, variant=variant,
                document_path=problem_path if subset_document is not None else None,
                authored_file=f"documents/{subset_document}.json" if subset_document is not None else f"steps/{name}.json",
                authored_path=f"/payload{problem_path}" if subset_document is not None else pointer(
                    (*path.split("."), "where", *error.path.split(".")),
                ),
                selection_value=error.problem if isinstance(error, SelectedAxisValueRefusal) else None,
            )

        problems = []
        try:
            keyed_runs, best, conditions = select_step_rows(
                terms,
                runs,
                address=lambda run: (run.key.variant, run.key.row),
                member_key=member_key,
                coordinates=lambda run: run.selection_coordinates,
                coordinate_label=sweep_value_name,
                missing=problems.append,
                producer=member_name(self.variants[variants[0]].steps, reference.step),
                final_metrics=common_train_metrics if role.producer_kind == "train" and not role.definition else None,
            )
        except RuleRefusal as error:
            self.diagnostics.extend(map(rule_problem, problems))
            return rule_problem(error)
        if problems and not keyed_runs:
            self.diagnostics.extend(map(rule_problem, problems[1:]))
            return rule_problem(problems[0])
        self.diagnostics.extend(map(rule_problem, problems))
        if (product_role == "model" or synthesis_dataset or role.definition) and (best is not None or conditions):
            return ProjectDiagnostic(
                ResolutionCode.BAD_REFERENCE, f"{path}.where", "Metric conditions and Best require a Train step.", name,
            )
        expands_input = template.sweep is not None and any(
            isinstance(axis, InputAxis) and axis.input == role.name
            for axis in template.sweep.axes.values()
        )
        if not keyed_runs and not expands_input:
            return ProjectDiagnostic(
                ResolutionCode.BAD_REFERENCE,
                path,
                f"No rows of {member_name(self.variants[variants[0]].steps, reference.step)} are selected.",
                name,
            )
        rule = None if role.name == "subject" else reference.checkpoint
        if isinstance(rule, (CheckpointBatches, CheckpointCadence)) or (
            isinstance(rule, tuple) and not role.checkpoint_sets
        ):
            return ProjectDiagnostic(
                ResolutionCode.BAD_REFERENCE, f"{path}.checkpoint",
                "finite checkpoint sets require an Evaluate subject", name,
            )
        members = []
        for key, run in keyed_runs:
            try:
                facts = run.train
                if (
                    isinstance(rule, tuple) and facts is not None
                    and facts.origin is not None and facts.target_total is not None
                ):
                    first = first_update(facts.origin)
                    if (outside := _update_outside_run(rule, first, facts.target_total)) is not None:
                        producer_name = member_name(self.variants[run.key.variant].steps, run.key.step)
                        raise ValueError(
                            f"Update {outside} is outside {producer_name!r}, "
                            f"which runs updates {first} to {facts.target_total}.",
                        )
                    selector = _checkpoint(rule, first=first, horizon=facts.target_total)
                else:
                    selector = _checkpoint(rule)
            except ValueError as error:
                return ProjectDiagnostic(
                    ResolutionCode.BAD_REFERENCE, f"{path}.checkpoint", diagnostic_detail(error), name,
                )
            requests: tuple[tuple[RequestId, PlannedElement | None], ...] = ()
            # A composite's output is read from the operation inside it that gives it.
            given = run.composites.get(reference.element or "", {}).get(product_role) if isinstance(
                run, PlannedAnalyzeRun,
            ) else None
            source_element, source_product = (
                (given.element, given.product) if given is not None else (reference.element, product_role)
            )
            if isinstance(run, PlannedAnalyzeRun) and (elements := run.requests(source_element or "")):
                port = DatasetPort if role.operation_outputs else {PLOTLY_FIGURE_ROLE: PlotlyFigurePort, TABLE_ROLE: TablePort}[
                    role.product_role
                ]
                if not all(isinstance(element.outputs.get(source_product), port) for element in elements):
                    address = f"{run.key.variant}/{run.key.step}/{run.key.row}/{reference.element}"
                    return ProjectDiagnostic(
                        ResolutionCode.BAD_REFERENCE, f"{path}.element",
                        f"{address} has no planned {role.product_role!r} product", name,
                    )
                requests = tuple((element.request_id, element) for element in elements)
            elif isinstance(run, PlannedRun) and not element_input:
                requests = ((run.request_id, None),)
            try:
                coordinates = self.member_coordinates(run)
                labels, named = self.member_labels(run, coordinates, gathers_variants=reference.variants is not None)
                if role.operation_outputs and element_input:
                    del named["source"]
                    label = requests[0][1].label if requests and requests[0][1] is not None else None
                    named["element"] = LabelName(source_element, label, kind="element", card=run.key.step)
                elif role.producer_kind != "evaluate" and not product_dataset:
                    labels = {}
            except ValueError as error:
                return ProjectDiagnostic(ResolutionCode.BAD_REFERENCE, path, diagnostic_detail(error), name)
            if role.definition:
                members.append((
                    PlannedInput(
                        run.key,
                        DefinitionMember(
                            key=key, reference=ProducerRow(variant=run.key.variant, step=run.key.step, row=run.key.row),
                        ),
                        coordinates=MappingProxyType(coordinates), selection=reference, named=MappingProxyType(named),
                    ),
                    run,
                ))
                continue
            if not requests:
                members.append((
                    PlannedInput(
                        run.key,
                        PendingMember(
                            key=key,
                            reference=ProducerRow(variant=run.key.variant, step=run.key.step, row=run.key.row),
                        ),
                        labels=labels,
                        producer_element=source_element,
                        coordinates=MappingProxyType(coordinates),
                        selection=reference,
                        named=MappingProxyType(named),
                    ),
                    run,
                ))
                continue
            for request, element in requests:
                product = ProductRef(request_id=request, role=source_product, select=selector)
                if conditions:
                    assert terms is not None
                    product = ConditionalProduct(
                        request_id=product.request_id, role=product.role, select=product.select,
                        conditions=bind_metric_conditions(
                            terms.rule, conditions, run.selection_coordinates,
                        ),
                    )
                mapped = element.stack_key if element is not None and element.key.member is not None else None
                members.append((
                    PlannedInput(
                        run.key,
                        InputMember(
                            key=key if mapped is None else mapped if len(keyed_runs) == 1 else f"{key}/{mapped}",
                            reference=product,
                        ),
                        labels={**labels, **(element.mapped if element is not None else {})},
                        held=(
                            (element.numbers if role.operation_outputs else {}) if element is not None
                            else run.numbers if synthesis_dataset and isinstance(run, PlannedRun) else {}
                        ),
                        producer_element=source_element,
                        producer_member=element.key.member if element is not None else None,
                        coordinates=MappingProxyType(coordinates),
                        selection=reference,
                        named=MappingProxyType(named),
                    ),
                    run,
                ))
        source = None
        if terms is not None and role.name in {"subject", "states"}:
            if best is not None and role.name == "subject":
                source = SubsetSource(
                    self.subset_origin(variant, name, path, subset_document, "rule"), reference.step,
                )
            elif terms.bound_ranks is not None:
                source = SubsetSource(
                    self.subset_origin(variant, name, path, subset_document, "bound_ranks"), reference.step,
                    tuple(BoundRank(key=key, variant=run.key.variant, row=run.key.row) for key, run in keyed_runs),
                )
        subset = (
            PlannedSubset(
                terms, candidate_count,
                tuple(run.key for _, run in keyed_runs), subset_document,
                source=source,
                best=best, metric_conditions=MappingProxyType({
                    run.key: product for member, run in members
                    if isinstance((product := member.member.reference), ConditionalProduct)
                }) if conditions else None,
            )
            if terms is not None
            else None
        )
        if subset is not None and best is not None:
            return self.rank_input(name, template, role, tuple(members), subset, reference, path)
        return tuple(members), {}, subset


def project_variants(project: Project, registries: ApplicationRegistryBundle) -> dict[str, Project]:
    """Resolve authored variants without planning their runs or reading Store artifacts."""
    if project.sweep is None:
        return {DEFAULT_SWEEP_ROW: project}
    compiler = _Compiler(project, BaseReaders(), (), registries)
    compiler.expand_variants()
    return {variant: inputs.project for variant, inputs in compiler.variants.inputs.items()}


def compile_project(
    project: Project,
    registries: ApplicationRegistryBundle,
    *,
    readers: BaseReaders = BaseReaders(),
    source_runs: Iterable[RunKey] = (),
    previous: _PlanWork | None = None,
    capture_sources: bool = False,
    retain_definitions: bool = False,
    steps: Collection[tuple[str, str]] | None = None,
    packages: PackageProblems | None = None,
) -> ProjectPlan:
    """Plan static requests and value sources with the application's declaration registries.

    With ``previous``, each entry of it whose recorded reads still read the same is reused; a compile that captures
    sources, or reads per run, reuses nothing. With ``steps``, the plan holds only those steps and the steps they read.
    """
    if previous is None or capture_sources or readers.run is not None:
        compiler = _Compiler(
            project, replace(readers, **{kind: cache(reader) for kind, reader in readers.inputs().items()}),
            source_runs, registries, capture_sources=capture_sources, retain_definitions=retain_definitions,
            packages=packages,
        )
    else:
        compiler = open_compiler(
            project, readers, registries, previous, source_runs=source_runs, retain_definitions=retain_definitions,
            packages=packages,
        )
    if steps is None:
        plan = compiler.plan()
    else:
        with collecting_for_compile(from_nothing=compiler.previous is None):
            compiler.prepare()
            for at in steps:
                compiler.step(*at, ())
            plan = compiler.snapshot()
        plan = plan if retain_definitions else plan.with_definitions(compiler.wanted_sources)
    compiler.previous = None
    return plan


def open_compiler(
    project: Project, readers: BaseReaders, registries: ApplicationRegistryBundle, previous: _PlanWork | None, *,
    source_runs: Iterable[RunKey] = (), retain_definitions: bool = True, shared: CompileShared | None = None,
    packages: PackageProblems | None = None,
) -> _Compiler:
    """A compiler that reuses each entry of ``previous`` whose recorded reads still read the same, and records on each
    entry it computes what it read."""
    return _Compiler(
        project, replace(readers, **{kind: cache(reader) for kind, reader in readers.inputs().items()}), source_runs,
        registries, previous or _PlanWork(), retain_definitions=retain_definitions, shared=shared, packages=packages,
    )


@dataclass(frozen=True)
class ProjectChanges:
    """What changed from one compile's revision to the next."""

    authored: frozenset[tuple[str, str]] = frozenset()
    """Each project file changed, added or removed, by its kind (``document``, ``step``, ``variant`` or
    ``declaration``) and name."""
    members: bool = False
    """Whether a file was added or removed."""
    files: frozenset[FileRead] | None = frozenset()
    """Each file the file feed named; None when it could not say, and any may have changed."""
    steps: frozenset[tuple[str, str]] = frozenset()
    """Steps whose Store reads read differently now."""
    prepared: bool = False
    """Whether a Store read made before any step reads differently now."""


def _earlier_group(compiler: _Compiler, at: tuple[str, str]) -> _StepWork | None:
    """The latest work ``compiler`` holds of step ``at``: its own, else what it started from; nothing is read from
    disk."""
    group = compiler.work.groups.get(at)
    if group is None and compiler.previous is not None:
        group = dict.get(compiler.previous.groups, at)
    return group


def advance(
    base: _Compiler, project: Project, changes: ProjectChanges, readers: BaseReaders,
    held: Iterable[_Compiler] = (),
) -> _Compiler:
    """The compile of ``project``, the revision after ``base``'s, prepared: each step of ``base`` whose compile read
    only values that ``changes`` left as they were, as did each step it reads, is carried as the same part and record,
    and the others compile when asked, from ``base``'s work. A step ``base`` does not have compiles from the work of the
    first of ``held``, the session's other revisions, that has it. The compile holds no work of a step its project does
    not have, so a deleted step's work ends with the last revision that has it.

    ``base`` is not changed, and is not compiling while this runs. Variants are expanded again only when ``changes``
    names what the expansion read; a variant row whose application read nothing named keeps its project, with the
    changed documents and steps put in."""
    earlier = base.previous.groups if base.previous is not None else {}
    groups = EarlierGroups(
        earlier.load if isinstance(earlier, EarlierGroups) else lambda _: None, {**earlier, **base.work.groups},
    )
    compiler = open_compiler(
        project, readers, base.registries, _PlanWork(
            groups, inline_origins=base.work.inline_origins, request_documents=base.work.request_documents,
            shared=base.work.shared,
        ),
        retain_definitions=base.retain_definitions, shared=base.shared_maps, packages=base.packages,
    )
    families = {"document": (base.project.documents, project.documents), "step": (base.project.steps, project.steps)}
    named = {
        (kind, name) for kind, name in changes.authored
        if kind in families and families[kind][0].get(name) is not families[kind][1].get(name)
    }
    kinds = {kind for kind, _ in named}

    def reads_changed(read: Mapping[tuple[AuthoredKind, str], None]) -> bool:
        return any(name in read for name in named) or any((kind, EVERY) in read for kind in kinds)

    prepared_files = [read for read in base.prepared_reads if not isinstance(read, tuple)]
    expand = (
        changes.members or changes.prepared or not base.variant_order
        or any(kind in ("variant", "declaration") for kind, _ in changes.authored)
        or reads_changed(base.expansion.sites)
        or (changes.files is None and bool(prepared_files))
        or changes.files is not None and any(file in changes.files for file in prepared_files)
    )
    changed: dict[str, set[tuple[str, str]]] = {}
    if expand:
        compiler.prepare()
        everything = compiler.variant_order != base.variant_order or (
            (project.sweep is None) != (base.project.sweep is None)
        )
        for variant in compiler.variant_rows:
            changed[variant] = {*named, *_rewritten(base, compiler, variant)}
    else:
        everything = False
        compiler.variant_order = base.variant_order
        compiler.variant_sites = base.variant_sites
        compiler.prepared_reads = base.prepared_reads
        compiler.expansion.sites = base.expansion.sites
        compiler.expansion.problems = {
            row: problem for row, problem in base.expansion.problems.items() if row is None
        }
        for variant, row in base.variant_rows.items():
            compiler.variant_rows[variant] = row
            changed[variant] = set(named)
            if not row.patches:
                compiler.variants[variant] = project
            elif reads_changed(read := base.expansion.rows.get(variant, {})):
                compiler.apply_row(row)
                changed[variant].update(_rewritten(base, compiler, variant))
            else:
                compiler.expansion.rows[variant] = read
                if (problem := base.expansion.problems.get(variant)) is not None:
                    compiler.expansion.problems[variant] = problem
                else:
                    compiler.variants[variant] = _with_members(base.variants.inputs[variant].project, project, named)
        if any(
            kind == "document" and any(
                (document := within.documents.get(name)) is not None and document.schema_id == ANALYSIS_SCHEMA
                for within in (base.project, project)
            ) for kind, name in named
        ):
            compiler.expansion.shared_keys = tuple(compiler.shared_key_diagnostics())
        else:
            compiler.expansion.shared_keys = base.expansion.shared_keys
        compiler.diagnostics.extend((*compiler.expansion.problems.values(), *compiler.expansion.shared_keys))

    if expand:
        steps = {(variant, name) for variant, inputs in compiler.variants.inputs.items() for name in inputs.project.steps}
        for at in groups.keys() - steps:
            del groups[at]
        others = tuple(held)
        for at in steps - groups.keys():
            if (group := next(filter(None, (_earlier_group(other, at) for other in others)), None)) is not None:
                groups[at] = group

    parts = base.parts
    edges = base.edges
    if everything:
        dirty = set(parts)
    else:
        dirty = set(changes.steps)
        for variant, names in changed.items():
            for kind, name in names:
                dirty.update(_authored_readers(edges, parts, variant, cast(AuthoredKind, kind), name))
            for kind in {kind for kind, _ in names}:
                dirty.update(_authored_readers(edges, parts, variant, cast(AuthoredKind, kind), EVERY))
        if changes.files is None:
            dirty.update(at for at, part in parts.items() if part.reads.files)
        else:
            for file in changes.files:
                dirty.update(_file_readers(edges, parts, file))
        if expand:
            # Only an expansion, or a file added or removed, which expands, removes a variant or a step.
            dirty.update(
                at for at in parts
                if (variant_project := compiler.variants.get(at[0])) is None or at[1] not in variant_project.steps
            )
        for variant, holdings in base.holdings.items():
            if variant not in compiler.variants:
                continue
            for element in compiler.carry_holdings(variant, holdings, changed[variant], changes.files):
                dirty.update(
                    at for at, read, card in _holding_readers(edges, parts, variant, element)
                    if at not in dirty and compiler.plan_reads.now(read) != card
                )
        pending = list(dirty)
        while pending:
            for reader in _step_readers(edges, parts, pending.pop()):
                if reader not in dirty:
                    dirty.add(reader)
                    pending.append(reader)
    for at, part in parts.items():
        if at not in dirty:
            compiler.parts[at] = part
            compiler.records.of[at] = base.records.of[at]
            if (group := base.work.groups.get(at)) is not None:
                compiler.work.groups[at] = group
                compiler.work.open.discard(at)
    return compiler


def _rewritten(base: _Compiler, compiler: _Compiler, variant: str) -> Iterator[tuple[str, str]]:
    """The documents and steps that ``compiler``'s application of ``variant``'s row writes, whose content differs from
    ``base``'s variant project's: each that either revision's row for the variant writes."""
    before, after = base.variants.authored(variant), compiler.variants.authored(variant)
    written = dict.fromkeys(_variant_reads(compiler.project, compiler.variant_rows[variant]))
    if (old_row := base.variant_rows.get(variant)) is not None:
        written.update(dict.fromkeys(_variant_reads(base.project, old_row)))
    for kind, name in written:
        family = "documents" if kind == "document" else "steps"
        old = getattr(before, family).get(name) if before is not None else None
        new = getattr(after, family).get(name) if after is not None else None
        if old is not new and (old is None or new is None or old != new):
            yield kind, name


def _with_members(project: Project, saved: Project, names: Collection[tuple[str, str]]) -> Project:
    """``project`` with each of the documents and steps ``names`` as ``saved`` holds them."""
    families: dict[str, dict[str, Any]] = {}
    for kind, name in names:
        family = "documents" if kind == "document" else "steps"
        members = families.setdefault(family, dict(getattr(project, family)))
        if (member := getattr(saved, family).get(name)) is not None:
            members[name] = member
        else:
            members.pop(name, None)
    return project.model_copy(update=families) if families else project


def _step_readers(
    edges: PlanEdges, parts: Mapping[tuple[str, str], PlanPart], at: tuple[str, str],
) -> Iterator[tuple[str, str]]:
    for reader in edges.readers.get(at, ()):
        if (part := parts.get(reader)) is not None and at in part.sources:
            yield reader


def _authored_readers(
    edges: PlanEdges, parts: Mapping[tuple[str, str], PlanPart], variant: str, kind: AuthoredKind, name: str,
) -> Iterator[tuple[str, str]]:
    for at in edges.authored.get((variant, kind, name), ()):
        if (part := parts.get(at)) is not None and (kind, name) in part.reads.authored:
            yield at


def _file_readers(
    edges: PlanEdges, parts: Mapping[tuple[str, str], PlanPart], file: FileRead,
) -> Iterator[tuple[str, str]]:
    for at in edges.files.get(file, ()):
        if (part := parts.get(at)) is not None and file in part.reads.files:
            yield at


def _holding_readers(
    edges: PlanEdges, parts: Mapping[tuple[str, str], PlanPart], variant: str, element: str,
) -> Iterator[tuple[tuple[str, str], HoldingRead, str | AddressProblem]]:
    """Each step that asked which card of ``variant`` holds ``element``, with what it asked and was told."""
    for at in edges.holdings.get((variant, element), ()):
        if (part := parts.get(at)) is not None:
            for read, card in part.reads.holdings.items():
                if read.element == element:
                    yield at, read, card


@dataclass(frozen=True)
class PlanRequest:
    """The authored address and producer attribution of a planned request."""

    key: RunKey | ElementKey
    request_id: RequestId
    element_inputs: Mapping[str, ElementKey]

    @property
    def kind(self) -> RequestKind:
        return cast(RequestKind, self.request_id.split(":", 1)[0])

    @property
    def path(self) -> str:
        return self.key.payload_path(self.kind) if isinstance(self.key, ElementKey) else "payload"


@dataclass(frozen=True)
class PlanRequests:
    """The request objects and authored addresses used in a Plan comparison."""

    entries: Mapping[RunKey | ElementKey, PlanRequest]
    requests: Mapping[RequestId, bytes]
    documents: Mapping[str, bytes]
    subset_sources: Mapping[tuple[str, str, str], SubsetSource] = field(default_factory=dict)
    source_index: PlanSourceIndex | None = None

    @classmethod
    def from_plan(cls, plan: ProjectPlan) -> PlanRequests:
        return cls._from_requests(plan, (*plan.runs, *plan.elements.values()))

    @classmethod
    def _from_requests(
        cls, plan: ProjectPlan, requests: Iterable[PlannedRun | PlannedElement],
    ) -> PlanRequests:
        requests = tuple(requests)
        inputs = {request.key: planned_input_groups(request) for request in requests}
        entries = {
            request.key: PlanRequest(
                request.key,
                request.request_id,
                {
                    role: element
                    for role, bindings in inputs[request.key].items()
                    if len(bindings) == 1 and (element := bindings[0].element) is not None
                },
            )
            for request in requests
        }
        sources = {
            key: subset.source for key, subset in plan.subsets.items()
            if subset.source is not None
        }
        steps = {(key.variant, key.step) for key in entries if isinstance(key, RunKey)} if sources else set()
        subset_sources = {key: source for key, source in sources.items() if key[:2] in steps}
        source_index = None
        if plan.source_snapshot is not None:
            producers = {
                request.key: sources for request in requests
                if (sources := {
                    role: source for role, bindings in inputs[request.key].items()
                    if (source := (
                        _upstream_source(bindings[0]) if len(bindings) == 1 else
                        _analyze_subset_origin(plan, request.key)
                    )) is not None
                })
            }
            source_index = PlanSourceIndex(plan.source_snapshot, producers)
        return cls(entries, plan.requests, plan.documents, subset_sources, source_index)


def _analyze_subset_origin(plan: ProjectPlan, key: RunKey | ElementKey) -> ValueSource | None:
    row = key.run if isinstance(key, ElementKey) else key
    subset = plan.subsets.get((row.variant, row.step, "states"))
    return subset.source.origin if subset is not None and subset.source is not None else None


def diff_analyze_elements(before: ProjectPlan, after: ProjectPlan) -> Mapping[ElementKey, ElementChange]:
    """Compare element requests and locate the authored edit or changed input."""
    changes = diff_plan_requests(
        PlanRequests._from_requests(before, before.elements.values()),
        PlanRequests._from_requests(after, after.elements.values()),
    )
    return MappingProxyType({
        key: change for key, change in changes.items() if isinstance(key, ElementKey)
    })


def diff_plan_requests(
    before: ProjectPlan | PlanRequests, after: ProjectPlan | PlanRequests,
) -> Mapping[RunKey | ElementKey, ElementChange]:
    """Compare all authored request addresses in two plans."""
    if isinstance(before, ProjectPlan):
        before = PlanRequests.from_plan(before)
    if isinstance(after, ProjectPlan):
        after = PlanRequests.from_plan(after)
    changes = {}
    for key in dict.fromkeys((*before.entries, *after.entries)):
        left, right = before.entries.get(key), after.entries.get(key)
        if left is None:
            changes[key] = ElementChange("added")
        elif right is None:
            changes[key] = ElementChange("removed")
        elif left.request_id == right.request_id:
            changes[key] = ElementChange("unchanged")
        elif left.kind != right.kind:
            changes[key] = ElementChange("changed", right.path)
        else:
            changes[key] = _request_change(before, after, left, right)
    return MappingProxyType(changes)


def _request_change(
    before: PlanRequests, after: PlanRequests, left: PlanRequest, right: PlanRequest,
) -> ElementChange:
    old = request_identity.decode_request(before.requests[left.request_id], before.documents.__getitem__)
    new = request_identity.decode_request(after.requests[right.request_id], after.documents.__getitem__)
    path, parts = _authored_request_change(right.key, old, new)
    if parts[:1] == ("inputs",):
        role = parts[1]
        cause = right.element_inputs.get(role)
        if cause != left.element_inputs.get(role):
            cause = None
        row = right.key.run if isinstance(right.key, ElementKey) else right.key
        source_key = row.variant, row.step, role
        old_source = before.subset_sources.get(source_key) if isinstance(right.key, RunKey) else None
        new_source = after.subset_sources.get(source_key) if isinstance(right.key, RunKey) else None
        return ElementChange(
            "changed", path, cause,
            before_source=old_source.origin if old_source is not None else _review_source(before, left.key, parts),
            after_source=new_source.origin if new_source is not None else _review_source(after, right.key, parts),
        )
    return ElementChange(
        "changed", path,
        before_source=_review_source(before, left.key, parts) if parts else None,
        after_source=_review_source(after, right.key, parts) if parts else None,
    )


def authored_request_change(
    key: RunKey | ElementKey, old: request_identity.DecodedRequest, new: request_identity.DecodedRequest,
) -> tuple[str, tuple[str, ...]]:
    """Locate a canonical request change at its authored Plan address, as text and as keys."""
    if old.kind != new.kind:
        path = key.payload_path(new.kind) if isinstance(key, ElementKey) else "payload"
        return path, tuple(path.split("."))
    path, parts = _authored_request_change(key, old, new)
    return path, parts or tuple(path.split("."))


def _authored_request_change(
    key: RunKey | ElementKey, old: request_identity.DecodedRequest, new: request_identity.DecodedRequest,
) -> tuple[str, tuple[str, ...]]:
    change = first_request_change(old, new)
    base = key.payload_path(new.kind) if isinstance(key, ElementKey) else "payload"
    prefix = tuple(base.split("."))
    if change.path == "inputs":
        role = next(
            role for role in sorted(old.inputs.keys() | new.inputs.keys())
            if old.inputs.get(role) != new.inputs.get(role)
        )
        input_path = f"inputs.{role}"
        return (f"{base}.{input_path}" if isinstance(key, ElementKey) else input_path), ("inputs", role)
    if not change.parts:
        return f"{base}.{change.path}", ()
    relative = change.parts[1:]
    if relative == ("analysis_type",):
        relative = ("operation",)
    elif new.kind == "render" and relative[:1] == ("document",):
        assert isinstance(old.spec, RenderRequestSpec) and isinstance(new.spec, RenderRequestSpec)
        view = "table" if isinstance(new.spec.document, TableDocument) else "figure"
        relative = (view, *relative[1:])
        if view == "figure" and len(relative) > 2 and relative[1] in {"layout", "layers"} and relative[2].isdigit():
            index = int(relative[2])
            names = {
                members[index].name
                for spec in (old.spec, new.spec)
                if isinstance(spec.document, FigureDocument)
                and index < len(members := getattr(spec.document, relative[1]))
            }
            # Two different names at one index are a change to the collection's order or membership.
            relative = (*relative[:2], names.pop(), *relative[3:]) if len(names) == 1 else relative[:2]
    elif new.kind == "report":
        if len(relative) > 1 and relative[0] == "printed_names":
            role = relative[1]
            return f"inputs.{role}", ("inputs", role)
        if relative[:1] == ("document",):
            relative = relative[1:]
    parts = prefix + relative
    return ".".join(parts), parts


def _review_source(
    plan: PlanRequests, key: RunKey | ElementKey, parts: tuple[str, ...],
) -> ValueSource | None:
    if plan.source_index is None:
        return None
    return plan.source_index.source(key, parts)
