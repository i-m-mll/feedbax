"""Studio's typed job service and event-stream contract."""

from __future__ import annotations

from enum import StrEnum
import secrets
import sys
import traceback
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, ConfigDict, Field, FiniteFloat, JsonValue, SecretStr, model_validator

from feedbax.contracts.artifact_custody import ContentObjectRef, StoreTransferProgress
from feedbax.contracts.base import StrictModel
from feedbax.contracts.code_validity import AttemptProvenance
from feedbax.contracts.execution_target import (
    AttemptTarget, ExecutionTargets, LOCAL_TARGET, LOCAL_TARGET_ID, OpeningObservation, OpeningStep, TargetId,
)
from feedbax.contracts.loaded_model import ImportedModelProvenance
from feedbax.contracts.receipt_validity import ReceiptValidity, VersionNotice
from feedbax.contracts.project import StepKind
from feedbax.contracts.request_refs import Name, RequestKind
from feedbax.contracts.studio_api import TrainingTrajectoryPayload
from feedbax.contracts.train_guard import GuardViolation
from feedbax.contracts.model_origin import ModelOrigin, ModelProductKey
from feedbax.contracts.project_inputs import NonemptyText, ProjectName, StepReference, SubsetTerms
from feedbax.contracts.project_inputs import CheckpointRule
from feedbax.contracts.project_sources import SourceKind, ValueSource
from feedbax.contracts.project_sweep import SweepException
from feedbax.contracts.refusal import AnyRefusal, Bytes, Key, ObjectInTrash, Refusal, ServerText, absent, defect_ref
from feedbax.contracts.studio_place import StudioPlace
from feedbax.contracts.studio_refinements import validate_cross_field_refinements
from feedbax.contracts.trial_clock import TrialMeanSelection
from feedbax.contracts.validation_placement import ValidationPlacement
from feedbax.host.protocol import StopMode


Token = Annotated[str, Field(min_length=1, max_length=128)]
_DigestPattern = r"^[a-f0-9]{64}$"
JobAction = Literal["checkpoint", "force", "resume"]
type SeenStatus = Literal[
    "succeeded", "stale", "failed", "stopped", "interrupted", "corrupt", "not_run", "not_chosen",
]
"""The status of a run at rest, which a reopened project may show as last seen."""
type RunAction = Literal["submit", "live", "settled", "cannot"]


class JobStatus(StrEnum):
    NOT_RUN = "not_run"
    NOT_CHOSEN = "not_chosen"
    CANNOT_RUN = "cannot_run"
    STALE = "stale"
    QUEUED = "queued"
    AWAITING_AUTHORIZATION = "awaiting_authorization"
    BLOCKED = "blocked"
    WAITING = "waiting"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    COLLECTING = "collecting"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    STOPPED = "stopped"
    INTERRUPTED = "interrupted"
    CORRUPT = "corrupt"
    REMOVED = "removed"
    """A succeeded attempt whose result a retirement removed from the Store."""
    NOT_KNOWN = "not_known"
    """A succeeded attempt whose result is in a Store this release cannot read: one at another format, or one that
    cannot be opened."""


class JobDefect(StrictModel):
    """A job that failed on a defect of Feedbax: the ref its cause was logged under, in the job's log or the Host's."""

    defect: str


type JobFailure = Annotated[JobDefect | AnyRefusal, Field(union_mode="left_to_right")]
"""Why a job ended without its result: a declared refusal, or a defect."""


class HeldOutput(StrictModel):
    """An output a job made and the Store does not keep, which the Host holds from the job's scratch."""

    role: str
    name: str
    sha256: str
    size: int


class Answered(StrictModel):
    """A request the job answered: the receipt its worker wrote to the Store, the outputs of it that the Host holds,
    and the outputs it made again with other bytes than the result it superseded."""

    receipt: ContentObjectRef | None = None
    held: tuple[HeldOutput, ...] = ()
    differs: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _made_something(self) -> Answered:
        if self.receipt is None and not self.held:
            raise ValueError("An answered request has a receipt or held outputs.")
        return self


class Unanswered(StrictModel):
    """A request the job did not answer, and why: a refusal or a defect, as a job's own failure is stated."""

    error: JobFailure


type RequestOutcome = Answered | Unanswered
"""What a job's worker reports of one request it was delivered."""


def job_defect(error: BaseException, during: str) -> dict:
    """A worker's failure for ``error``, a defect: its traceback goes to standard error, the job's log, under a new
    ref, which is all the failure records."""
    ref = secrets.token_hex(4)
    print(f"Defect {ref} during {during}:", file=sys.stderr)
    traceback.print_exception(error, file=sys.stderr)
    sys.stderr.flush()
    return {"defect": ref}


def failure_text(failure: JobFailure) -> str:
    """A job's failure as ``feedbax`` and a status's reason state it."""
    from feedbax.contracts.train_guard import violation_sentence

    match failure:
        case JobDefect(defect=ref):
            return f"A defect in Feedbax failed this run; the log has {ref}."
        case GuardViolated(guard=guard):
            return violation_sentence(guard)
        case _:
            return failure.text()


def job_failed(refusal: Refusal, *, outcome: str = "failed") -> dict:
    """The outcome of a job that ended with ``refusal``."""
    return {"outcome": outcome, "error": refusal.model_dump(mode="json")}


def host_defect(error: BaseException, during: str) -> dict:
    """The Host's failure of a job for ``error``, a defect: its traceback goes to the Host's log under a new ref."""
    return {"defect": defect_ref(error, during)}


# The refusals a job ends with. Each is written by the workers, the launcher or the Host, and its record is stored as
# the job's failure.


class DependencyEnded(Refusal, code="dependency_ended", text="A run this waits for ended without its result."):
    prerequisite: Key | None = absent()
    """The job it waited for; none in a record from before it was named."""


class WorkerSpawnFailed(Refusal, code="worker_spawn", text="The worker could not start.", kind="unavailable"):
    pass


class WorkerSignal(Refusal, code="worker_signal", text="The worker stopped on a signal.", kind="unavailable"):
    pass


class WorkerInterrupted(Refusal, code="worker_interrupted", text="The worker was interrupted.", kind="unavailable"):
    pass


class WorkerExited(Refusal, code="worker_exit", text="The worker exited with an error.", kind="unavailable"):
    pass


class WorkerResultMissing(
    Refusal, code="worker_result_missing", text="The worker ended without reporting its result.", kind="unavailable",
):
    pass


class WorkerLost(
    Refusal, code="worker_lost", text="The worker ended without reporting how it ended.", kind="unavailable",
):
    pass


class WorkerLaunchFailed(
    Refusal, code="worker_launch_failed", text="The worker exited before it took the run.", kind="unavailable",
):
    pass


class WorkerImportFailed(
    Refusal, code="worker_import_failed", text="The project's packages could not be imported; the run's log has why.",
):
    pass


class EnvironmentChanged(
    Refusal, code="environment_lock_mismatch", text="The project's installed packages differ from its lock.",
):
    pass


class ServiceStopped(Refusal, code="service_stopped", text="Studio's run service stopped.", kind="unavailable"):
    pass


class PublicationFailed(
    Refusal, code="publication_failed", text="The result could not be saved.", kind="unavailable",
):
    pass


class MachineLost(
    Refusal, code="machine_lost", text="The machine was lost while this run was training.", kind="unavailable",
):
    pass


class MachineOff(
    Refusal, code="machine_off", text="The machine went off before the result reached this project.",
    kind="unavailable",
):
    pass


class HeldBesideResult(
    Refusal, code="result_changed_here",
    text="Held beside the result here, which changed after the machine was approved.", kind="conflict",
):
    """A collected success whose request's result here changed after its machine was approved: its attempt is held,
    and the result here stays."""


class OperationParametersInvalid(Refusal, code="operation_parameters_invalid", text="{detail}"):
    detail: ServerText


class OmittedDatasetField(Refusal, code="omitted_dataset_field", text="{detail}"):
    detail: ServerText


class MemoryExceedsBudget(
    Refusal, code="memory_exceeds_budget", text="Needs {needed} of memory; Memory for runs is {budget}.",
):
    needed: Bytes
    budget: Bytes


class OutputExceedsBudget(
    Refusal, code="output_exceeds_budget",
    text="Its output is estimated to need {needed} of memory; Memory for runs is {budget}. "
    "Place an Interval after it.",
):
    """One operation's output alone needs more memory than runs may use."""

    needed: Bytes
    budget: Bytes


class GuardViolated(Refusal, code="guard_violated", text="A guard did not hold."):
    guard: GuardViolation


class InputDamaged(Refusal, code="dependency_corrupt", text="An input this run reads is damaged or has changed."):
    pass


class NumericalFailure(
    Refusal, code="numerical_failure", text="A computed value became infinite or not a number.",
):
    pass


class ExplicitRunRequired(Refusal, code="explicit_run_required", text="This run starts only when it is run itself."):
    pass


class RunNotConfirmed(Refusal, code="run_not_confirmed", text="Not confirmed to start: {reason}."):
    reason: ServerText


class ProducerUnassigned(
    Refusal, code="producer_unassigned", text="The Train ended before this live Evaluate started.",
    kind="unavailable",
):
    pass


class NoResumableCheckpoint(
    Refusal, code="no_resumable_checkpoint", text="The Train ended without a checkpoint to continue from.",
):
    pass


class CheckpointsNotSaved(
    Refusal, code="checkpoints_not_saved", text="The Train ended without saving updates {updates}.",
):
    updates: tuple[int, ...]


class MetricMissing(
    Refusal, code="metric_missing", text="The Train's result has no final value of the metric the rule reads.",
):
    pass


class RequestInvalid(Refusal, code="invalid_request", text="{detail}"):
    """A Train's request refused as it was bound."""

    detail: ServerText


class PreparationFailed(Refusal, code="preparation_failed", text="{detail}"):
    """A Train's Model or Task refused as it was built."""

    detail: ServerText


class CompilationFailed(Refusal, code="compilation_failed", text="{detail}"):
    detail: ServerText


class CheckpointIncompatible(Refusal, code="incompatible_checkpoint", text="{detail}"):
    """A checkpoint a Train starts from refused as it was restored."""

    detail: ServerText


PHASE_REFUSALS: dict[str, type[RequestInvalid | PreparationFailed | CompilationFailed | CheckpointIncompatible]] = {
    "binding": RequestInvalid, "building": PreparationFailed, "compiling": CompilationFailed,
    "restoring": CheckpointIncompatible,
}
"""The refusal of a ``ValueError`` a Train raises with its own sentence in each phase that checks its request."""


class FailedBeforeConversion(Refusal, code="failed_before_conversion", text="{detail}"):
    """A failure recorded before failures were declared, in the words it was recorded with."""

    detail: ServerText


class JobProgress(StrictModel):
    """How much of an attempt's counted work is done, and about how long is left."""

    fraction: float = Field(ge=0, le=1)
    """The share of all its counted work, however deeply its counts nest."""
    completed: int = Field(ge=0)
    total: int = Field(ge=0)
    """The outermost count, of updates for a Train; 0 when the work has no count."""
    remaining_seconds: float | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    """Seconds left at the recent rate; none before the fraction first moves."""


class JobReceipt(StrictModel):
    manifest_id: str
    manifest_sha256: str = Field(pattern=_DigestPattern)


class StudioTrainCheckpointSource(StrictModel):
    job_id: str
    request_id: str
    completed_updates: int = Field(ge=0)


class StudioRunAttempt(StrictModel):
    """What a run's commands read of one of its attempts."""

    job_id: str
    status: JobStatus
    target: AttemptTarget = Field(default=LOCAL_TARGET, exclude_if=lambda value: value == LOCAL_TARGET)
    """Where the attempt runs or ran; absent for this Mac."""
    allowed_actions: list[JobAction] = Field(default_factory=list, exclude_if=lambda value: not value)


class StudioSavedTrainAttempt(StudioRunAttempt):
    reason: str | None
    progress: JobProgress | None
    successful_receipt: JobReceipt | None
    continues: str | None
    checkpoint_source: StudioTrainCheckpointSource | None
    guard: GuardViolation | None = Field(default=None, exclude_if=lambda value: value is None)
    """The guard a failed attempt did not meet; its reason states it."""


class StudioSavedTrainKey(ModelProductKey):
    pass


class StudioEvaluationCheckpointGap(StrictModel):
    update: int = Field(ge=0)
    reason: Literal["checkpoint_unavailable"]


class StudioEvaluationCheckpointSeries(StrictModel):
    subject: StudioSavedTrainKey
    requested: list[int]


class StudioEvaluationPendingCheckpoint(StrictModel):
    producer_job_id: str
    producer_request_id: str
    state: Literal["queued", "assigned", "running", "stopping", "resumable"]
    next_update: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    recovery_update: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)


CheckpointScore = Literal["scored", "failed"]


class StudioEvaluationPointProgress(StudioTrainCheckpointSource):
    publication_cursor: int = Field(gt=0)
    transaction_root_sha256: str = Field(pattern=_DigestPattern)
    status: CheckpointScore


class StudioEvaluationCheckpointAttempt(StrictModel):
    job_id: str
    placement: ValidationPlacement
    pending: StudioEvaluationPendingCheckpoint | None = Field(default=None, exclude_if=lambda value: value is None)
    points: list[StudioEvaluationPointProgress] = Field(default_factory=list, exclude_if=lambda value: not value)


class StudioBoundBestSubject(StrictModel):
    key: str
    variant: str
    row: str
    consumer_job_id: str
    producer_job_id: str
    producer_request_id: str
    completed_updates: int
    selection_sha256: str = Field(pattern=_DigestPattern)


class StudioTrialName(StrictModel):
    id: str
    name: str | None


class StudioSavedEvaluationResult(StrictModel):
    """A saved Evaluate result as its standing states it; what it recorded is its detail."""

    job_id: str
    request_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    revision: str | None = Field(default=None, pattern=_DigestPattern, exclude_if=lambda value: value is None)
    receipt: JobReceipt
    size_bytes: int = Field(ge=0)
    validity: ReceiptValidity | None = Field(default=None, exclude_if=lambda value: value is None)
    provenance: AttemptProvenance | None = Field(default=None, exclude_if=lambda value: value is None)


class StudioEvaluationResultDetail(StrictModel):
    """What a saved Evaluate result recorded, read from its objects when a run that shows it is shown."""

    trials: int = Field(ge=0)
    """How many trials the result recorded."""
    replicates: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)
    checkpoint_source: StudioTrainCheckpointSource | None
    loaded_model: ImportedModelProvenance | None = Field(default=None, exclude_if=lambda value: value is None)
    origin: ModelOrigin | None = Field(default=None, exclude_if=lambda value: value is None)
    checkpoint_sources: list[StudioTrainCheckpointSource] | None = Field(default=None, exclude_if=lambda value: value is None)
    checkpoint_gaps: list[StudioEvaluationCheckpointGap] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    placement: Literal["ordinary", "live"] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    bound_subject: StudioBoundBestSubject | None = Field(default=None, exclude_if=lambda value: value is None)


class StudioResultNotice(StrictModel):
    """What differs between the code and environment that made a shown result, the attempt ``job_id``, and the
    present ones."""

    job_id: str
    notice: int = Field(ge=0)
    """The place of the notice in the reply's ``notices``."""


class StudioRunDetail(StrictModel):
    """The detail of one run's results, read when a window shows the run: the notice of each of its results that was
    made differently from now; and for an Evaluate run, what its result and its address's previous one recorded, each
    absent when there is none or it cannot be read, and the Best subject its latest attempt is bound to."""

    key: StudioSavedTrainKey
    notices: list[StudioResultNotice] = Field(default_factory=list, exclude_if=lambda value: not value)
    result: StudioEvaluationResultDetail | None = Field(default=None, exclude_if=lambda value: value is None)
    previous: StudioEvaluationResultDetail | None = Field(default=None, exclude_if=lambda value: value is None)
    bound_subject: StudioBoundBestSubject | None = Field(default=None, exclude_if=lambda value: value is None)


class StudioRunDetailsRead(StrictModel):
    revision: str = Field(pattern=_DigestPattern)
    keys: list[StudioSavedTrainKey]


class StudioRunDetails(StrictModel):
    """The detail of the runs a window shows. Each distinct notice is stated once, in ``notices``."""

    runs: list[StudioRunDetail]
    notices: list[VersionNotice] = Field(default_factory=list, exclude_if=lambda value: not value)


class StudioPlanEvaluationRow(StrictModel):
    key: StudioSavedTrainKey
    request_id: str
    trials: int = Field(ge=0)
    """How many trials the run evaluates."""
    kept_bytes: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    """The bytes the run's result will store, as Plan expects them."""
    subject_rank_key: str | None = Field(default=None, exclude_if=lambda value: value is None)
    checkpoint_series: StudioEvaluationCheckpointSeries | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    checkpoint_rule: CheckpointRule | None = Field(default=None, exclude_if=lambda value: value is None)


class StudioSavedEvaluationRow(StudioPlanEvaluationRow):
    status: JobStatus
    reason: str | None
    can_run: bool
    result: StudioSavedEvaluationResult | None
    previous: StudioSavedEvaluationResult | None = Field(default=None, exclude_if=lambda value: value is None)
    checkpoint_attempt: StudioEvaluationCheckpointAttempt | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    attempt: StudioRunAttempt | None = Field(default=None, exclude_if=lambda value: value is None)
    """The run's latest attempt."""


class StudioStepTrials(StrictModel):
    """The trials of one step's runs at one revision, each distinct list once."""

    conditions: list[StudioTrialName]
    """The trials every run's Task states, in the order of the first run's."""
    recorded: list[list[StudioTrialName]]
    results: dict[str, int]
    """The index in ``recorded`` of the trials the result shown of each run asked recorded, by job."""


class StudioSavedEvaluationRead(StrictModel):
    revision: str = Field(pattern=_DigestPattern)
    key: StudioSavedTrainKey
    job_id: str


class ReplayTrial(StrictModel):
    kind: Literal["trial"]
    id: str


class ReplayTrials(StrictModel):
    kind: Literal["trials"]


class ReplayAggregate(StrictModel):
    kind: Literal["aggregate"]


class ReplayMean(TrialMeanSelection):
    kind: Literal["mean"]


type ReplaySelection = Annotated[
    ReplayTrial | ReplayTrials | ReplayAggregate | ReplayMean, Field(discriminator="kind"),
]


class StudioSavedEvaluationReplayRequest(StudioSavedEvaluationRead):
    show: ReplaySelection
    checkpoint: int | None = Field(default=None, ge=0)
    replicate: int | None = Field(default=None, ge=0)


class StudioEvaluationCheckpoint(StudioTrainCheckpointSource):
    transaction: JobReceipt
    transaction_root_sha256: str = Field(pattern=_DigestPattern)
    binding_sha256: str = Field(pattern=_DigestPattern)
    publication_cursor: int | None = Field(default=None, gt=0)


class StudioEvaluationObjectiveTerm(StrictModel):
    path: str = Field(pattern=r"^/(?:[^~/]|~[01])*$")
    name: str
    value: FiniteFloat
    coverage: int = Field(strict=True, ge=0)


class StudioEvaluationObjectivePoint(StrictModel):
    checkpoint: StudioEvaluationCheckpoint
    total: FiniteFloat
    terms: list[StudioEvaluationObjectiveTerm]


class StudioEvaluationObjectiveSeries(StrictModel):
    job_id: str
    request_id: str
    receipt: JobReceipt | None
    lineage: list[str]
    condition: str | None = Field(pattern=_DigestPattern)
    trials: list[str]
    seed: int
    objective: str = Field(pattern=_DigestPattern)
    requested: list[int]
    points: list[StudioEvaluationObjectivePoint]
    gaps: list[StudioEvaluationCheckpointGap]


class StudioSavedTrainResult(StrictModel):
    request_id: str
    job_id: str
    revision: str | None = Field(default=None, pattern=_DigestPattern, exclude_if=lambda value: value is None)
    receipt: JobReceipt
    progress: JobProgress | None
    validity: ReceiptValidity | None = Field(default=None, exclude_if=lambda value: value is None)
    provenance: AttemptProvenance | None = Field(default=None, exclude_if=lambda value: value is None)


class StudioDefinitionChange(StrictModel):
    """The first authored field that differs from the definition of a retained result."""

    path: str
    place: StudioPlace


class StudioSavedTrainChange(StudioDefinitionChange):
    before: JsonValue
    after: JsonValue


class StudioPlanTrainRow(StrictModel):
    key: StudioSavedTrainKey
    name: str
    label: str | None
    request_id: str


class StudioSavedTrainRow(StudioPlanTrainRow):
    attempts: list[StudioSavedTrainAttempt]
    status: JobStatus
    reason: str | None
    result: StudioSavedTrainResult | None
    previous: StudioSavedTrainResult | None
    change: StudioSavedTrainChange | None
    previous_attempts: list[StudioSavedTrainAttempt] = Field(default_factory=list, exclude_if=lambda value: not value)


class StudioProjectWindowMapCoordinate(StrictModel):
    """A row's value on one axis: its stored key, label and value, and the step's axis value it is."""

    value_id: str
    label: str | None
    value: JsonValue
    axis_value: str
    """The ID of the value of the step's axis that this coordinate is."""


class StudioProjectWindowMapInputAxis(StrictModel):
    """A row's member of one input axis, with the axes of the row's coordinates the member carries."""

    value_id: str
    label: str | None
    carries: list[str]
    axis_value: str
    """The ID of the value of the step's axis that this member is."""


class StudioSavedLightResult(StrictModel):
    job_id: str
    request_id: str
    revision: str | None = Field(default=None, pattern=_DigestPattern, exclude_if=lambda value: value is None)
    receipt: JobReceipt
    products: dict[str, str]
    """Product URLs by role. An Analyze operation's URL reads the product's DatasetDescriptor."""
    drawn_from: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    """For a figure, the attempts that made the data it was drawn from, read from its inputs' receipts."""
    origin: ModelOrigin | None = Field(default=None, exclude_if=lambda value: value is None)
    validity: ReceiptValidity | None = Field(default=None, exclude_if=lambda value: value is None)
    provenance: AttemptProvenance | None = Field(default=None, exclude_if=lambda value: value is None)
    size_bytes: int = Field(ge=0)
    """The bytes of the result's products, as its receipt records them."""
    not_kept: bool = Field(default=False, exclude_if=lambda value: not value)
    """The Store did not keep the result's output and the Host no longer holds it: Studio shows ``Not kept`` where the
    size is."""


class StudioSavedLightHistory(StrictModel):
    result: StudioSavedLightResult | None = None
    previous: StudioSavedLightResult | None = None
    changed: StudioDefinitionChange | None = Field(default=None, exclude_if=lambda value: value is None)


class StudioPlanMapRow(StrictModel):
    key: StudioSavedTrainKey
    name: str
    label: str | None
    coordinates: dict[str, StudioProjectWindowMapCoordinate]
    input_axes: dict[str, StudioProjectWindowMapInputAxis] = Field(
        default_factory=dict, exclude_if=lambda value: not value,
    )
    member_key: str | None = Field(default=None, exclude_if=lambda value: value is None)
    evaluation_conditions: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    """How many trials the run's Task states, none when it samples them; absent while its Task is unresolved."""
    origin: int | None = Field(default=None, exclude_if=lambda value: value is None)
    """A Train row's completed-update count at its start (0 when fresh); its readers select updates after it."""
    target_total: int | None = Field(default=None, exclude_if=lambda value: value is None)
    """A Train row's completed-update count at its end, which bounds the checkpoints its readers select."""
    resolved: bool = Field(default=True, exclude_if=lambda value: value)
    """Whether the row has a definition; a row whose own patches or documents are refused has none to show."""


class StudioProjectWindowMapRow(StudioPlanMapRow):
    status: JobStatus
    on_run: RunAction
    live_target: TargetId | None = Field(default=None, exclude_if=lambda value: value is None)
    reason: str | None = Field(default=None, exclude_if=lambda value: value is None)
    opening_step: OpeningStep | None = Field(default=None, exclude_if=lambda value: value is None)
    phase: str | None = Field(default=None, exclude_if=lambda value: value is None)
    """The phase the run's live attempt is in, such as waiting for memory before it runs."""
    progress: JobProgress | None = Field(default=None, exclude_if=lambda value: value is None)
    """What the run's latest attempt has done."""
    running_since_ms: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    """When the run's live attempt last entered its running phase, in Unix epoch milliseconds."""
    collection_progress: StoreTransferProgress | None = Field(default=None, exclude_if=lambda value: value is None)
    light: StudioSavedLightHistory | None = Field(default=None, exclude_if=lambda value: value is None)


class StudioBestRankGroup(StrictModel):
    coordinates: dict[str, str]
    ranks: list[str]


class StudioPlanSubset(StrictModel):
    terms: SubsetTerms
    count: int | None = Field(default=None, exclude_if=lambda value: value is None)
    """How many runs it chooses; absent here, and its members too, when their results decide."""
    total: int
    document: str | None
    members: list[StudioSavedTrainKey] | None = Field(default=None, exclude_if=lambda value: value is None)
    ranks: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    rank_groups: list[StudioBestRankGroup] = Field(default_factory=list, exclude_if=lambda value: not value)


class StudioProjectWindowMapSubset(StudioPlanSubset):
    count: int


class StudioPlanInput(StrictModel):
    id: str
    source_step_id: str
    subset: StudioPlanSubset | None
    checkpoint: CheckpointRule | None = Field(default=None, exclude_if=lambda value: value is None)
    checkpoint_axis: str | None = Field(default=None, exclude_if=lambda value: value is None)
    can_sweep_checkpoint: bool = Field(default=False, exclude_if=lambda value: not value)
    metric_names: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    """Final scalar metrics declared by every candidate Train method."""
    definition: bool = Field(default=False, exclude_if=lambda value: not value)
    """The role reads the source step's runs only for their definitions: its edge is not a product edge, and the
    step never waits on the source's runs."""
    patched: bool = Field(default=False, exclude_if=lambda value: not value)
    """A sweep value, row or exception binds this selection for the rows it applies to; ``id`` is then
    ``<role>:<n>``, numbering the role's patched selections."""


class StudioPlanFollowedInput(StrictModel):
    """A role bound to what another role's runs state: the binding each producer row gave its ``input``, or, without
    ``input``, the producer row itself, read for its definition. Each row's resolved members are on its inputs."""

    id: str
    of: str
    input: str | None = Field(default=None, exclude_if=lambda value: value is None)
    definition: bool = Field(default=False, exclude_if=lambda value: not value)
    patched: bool = Field(default=False, exclude_if=lambda value: not value)


class StudioProjectWindowMapInput(StudioPlanInput):
    subset: StudioProjectWindowMapSubset | None


class StudioProjectWindowMapException(StrictModel):
    id: str
    count: int
    rule: SweepException
    field_labels: dict[str, str] = Field(default_factory=dict, exclude_if=lambda value: not value)
    """Display names for Model fields, keyed by the exact exception patch path."""


class StudioProjectWindowMapAxisValue(StrictModel):
    """One value of a step's axis, gathering its runs' coordinates that are the same value: a number by number, a
    named value by name, an input's member by its key. Its ID is the coordinates' stored key when that key names this
    value alone in the step; otherwise, as when two producers store the same value under different keys, it is ``=``
    and the value, which no stored key can be."""

    id: str
    name: str
    value_label: str
    """The label under the axis heading, including the value's unit when present."""
    rule: str
    """The value as a run rule writes it."""


class StudioProjectWindowMapAxis(StrictModel):
    """A named sweep axis, with gathered values when expansion reaches it."""

    id: str
    name: str
    values: list[StudioProjectWindowMapAxisValue]
    kind: Literal["sweep", "set", "copies"] | None = None
    """What the step's runs vary along on an axis the step authors: a sweep, a Set used across runs, or copies of a
    run. None for an axis it does not author, such as an input's members."""
    optional: bool = Field(default=False, exclude_if=lambda optional: not optional)
    """Whether the axis adds runs beside the step's own runs, which a step based on it takes only when it asks."""


StudioStepEditor = Literal["trials", "subject_runs", "objective"]
"""An editor Studio draws for a step: its Trials rule, or each subject selection's runs."""


class StudioSetUse(StrictModel):
    """How a step uses the Set ``set``: across runs, as the axis ``axis`` of its runs, or in trials, as the use
    ``axis`` with its sampling. ``some_runs`` marks a use in trials that a sweep value, row or exception gives some of
    the step's runs."""

    set: ProjectName
    axis: ProjectName
    use: Literal["across_runs", "in_trials"]
    sampling: Literal["listed", "weighted", "cooccurring"] | None = Field(default=None, exclude_if=lambda value: value is None)
    some_runs: bool = Field(default=False, exclude_if=lambda value: not value)


class StudioPlanStep(StrictModel):
    variant: str
    step_id: str
    label: str
    kind: StepKind
    group: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    """The path of the group the step is shown in, outermost first; empty for none."""
    inputs: list[StudioPlanInput]
    followed: list[StudioPlanFollowedInput] = Field(default_factory=list, exclude_if=lambda value: not value)
    """The roles bound by following another role, with no source step of their own."""
    document_ids: dict[str, str]
    document_uses: list[str] = Field(default_factory=list)
    exceptions: list[StudioProjectWindowMapException] = Field(default_factory=list, exclude_if=lambda value: not value)
    axes: list[StudioProjectWindowMapAxis] = Field(default_factory=list, exclude_if=lambda value: not value)
    """Axes gathered from runs, followed by authored axes with no gathered values."""
    editors: list[StudioStepEditor] = Field(default_factory=list, exclude_if=lambda value: not value)
    """The editors of the step's own definition that apply to it as authored."""
    set_uses: list[StudioSetUse] = Field(default_factory=list, exclude_if=lambda value: not value)
    """The Sets the step uses, those across runs first, then in trials: the step's own uses, then those some of its
    runs have."""
    keep: bool = Field(default=True, exclude_if=lambda value: value)
    """An Analyze step's effective keep setting, for its operations that set none: its own, else its base chain's."""


class StudioProjectWindowMapStep(StudioPlanStep):
    inputs: list[StudioProjectWindowMapInput]
    status_counts: dict[str, int]
    rule_metrics: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    """The metrics the step's finished Train runs report, which a lowest or highest term ranks by."""


class StudioPlanEdge(StrictModel):
    from_key: StudioSavedTrainKey
    to_key: StudioSavedTrainKey
    outputs: list[Name] = Field(default_factory=list, exclude_if=lambda value: not value)
    """The outputs of an Evaluate producer that the reader reads, by name."""


class StudioProjectWindowMapEdge(StudioPlanEdge):
    settled: bool = Field(default=False, exclude_if=lambda value: not value)
    """The reader's requested updates are already held by this producer's current request."""


class StudioPlanRequestAddress(StrictModel):
    key: StudioSavedTrainKey
    element: str | None = None
    member: str | None = Field(default=None, exclude_if=lambda value: value is None)
    """The mapped request of ``element``, when the element maps over labels."""


class StudioPlanRequest(StudioPlanRequestAddress):
    request_id: str


class StudioPlanReviewSource(StrictModel):
    kind: SourceKind
    key: str
    name: str
    axis_name: str | None = Field(default=None, exclude_if=lambda value: value is None)
    member_count: int | None = Field(default=None, exclude_if=lambda value: value is None)
    path: str
    step: str | None = Field(default=None, exclude_if=lambda value: value is None)
    axis: str | None = Field(default=None, exclude_if=lambda value: value is None)
    value: str | None = Field(default=None, exclude_if=lambda value: value is None)
    variant: str | None = Field(default=None, exclude_if=lambda value: value is None)
    row: str | None = Field(default=None, exclude_if=lambda value: value is None)


    @classmethod
    def from_source(
        cls, source: ValueSource, *, name: str, kind: SourceKind | None = None,
        axis_name: str | None = None, member_count: int | None = None,
    ) -> StudioPlanReviewSource:
        return cls(
            kind=kind or source.kind, key=source.name, name=name, path=source.path, step=source.step,
            axis=source.axis, value=source.value, variant=source.variant, row=source.row,
            axis_name=axis_name, member_count=member_count,
        )


class StudioPlanReviewEntry(StudioPlanRequest):
    state: Literal["unchanged", "changed", "added", "removed"]
    path: str | None = None
    upstream: StudioPlanRequestAddress | None = None
    before_source: StudioPlanReviewSource | None = Field(default=None, exclude_if=lambda value: value is None)
    after_source: StudioPlanReviewSource | None = Field(default=None, exclude_if=lambda value: value is None)


class StudioFigureRole(StrictModel):
    id: str
    name: NonemptyText


class StudioProjectWindowMapFigure(StrictModel):
    key: StudioSavedTrainKey
    name: str
    data: list[StudioFigureRole]
    """The figure's data roles in order, each with the name Studio shows for it."""
    caption: str | None


class StudioPlanElementRequest(StrictModel):
    """One request of an Analyze element."""

    labels: dict[str, str] = Field(default_factory=dict, exclude_if=lambda value: not value)
    """The request's member id, when its element maps over labels: the names of the values of the labels that vary
    across the element's requests, by label, in label order."""
    request_id: str


class StudioProjectWindowMapRequest(StudioPlanElementRequest, StudioSavedLightHistory):
    status: JobStatus
    reason: str | None = Field(default=None, exclude_if=lambda value: value is None)


class StudioPlanElement(StrictModel):
    """An operation or view of an Analyze row, with its requests: one, or one per combination of the labels it
    maps over."""

    key: StudioSavedTrainKey
    name: str
    label: NonemptyText
    """The operation's or figure's label, as its step's share of the plan gives it."""
    kind: Literal["analyze", "render"]
    view: StepReference | None = Field(default=None, exclude_if=lambda value: value is None)
    requests: list[StudioPlanElementRequest] = Field(min_length=1)
    keep: bool = Field(default=True, exclude_if=lambda value: value)
    """Whether the Store keeps the element's output: the operation's own setting, else its step's."""


class StudioProjectWindowMapElement(StudioPlanElement):
    """A planned element whose status summarizes its requests'."""

    status: JobStatus
    reason: str | None = Field(default=None, exclude_if=lambda value: value is None)
    requests: list[StudioProjectWindowMapRequest] = Field(min_length=1)


class StudioProjectWindowMapVariant(StrictModel):
    id: str
    label: NonemptyText


class StudioPlanMap(StrictModel):
    """What the compiler says of a project. No member says anything of a result."""

    variants: list[StudioProjectWindowMapVariant]
    steps: list[StudioPlanStep]
    rows: list[StudioPlanMapRow]
    edges: list[StudioPlanEdge]
    problems: list[AnyRefusal]
    requests: list[StudioPlanRequest] = Field(default_factory=list)
    evaluations: list[StudioPlanEvaluationRow] = Field(default_factory=list)
    analysis_elements: list[StudioPlanElement] = Field(default_factory=list, exclude_if=lambda value: not value)
    analysis_figures: list[StudioProjectWindowMapFigure] = Field(default_factory=list, exclude_if=lambda value: not value)
    regroup_refused: list[str] = Field(default_factory=list)
    """Analyze cards whose Split and Merge are disabled: their document is shared or based, or they are swept."""


class StudioProjectWindowMap(StudioPlanMap):
    """A planned project with the status and results of each request, and the Problems its results raise."""

    steps: list[StudioProjectWindowMapStep]
    rows: list[StudioProjectWindowMapRow]
    edges: list[StudioProjectWindowMapEdge]
    evaluations: list[StudioSavedEvaluationRow] = Field(default_factory=list)
    analysis_elements: list[StudioProjectWindowMapElement] = Field(default_factory=list, exclude_if=lambda value: not value)


class StudioPlanStepAddress(StrictModel):
    variant: str
    step_id: str


class StudioPlanStepPart(StudioPlanStepAddress):
    """Which part of a step a message's lists hold, by its number; a later part of the step has a higher one.

    With ``since``, the lists complete the part of that number. They hold each run that differs from it, with all its
    items but the edges it had (``same_edges``); the step's record, with the Problems that name the step and none of
    its runs, when one of them differs; and nothing when the two parts are one. Without, they hold the whole part. A
    part differs only by what it says: a step compiled or checked again with the same outcome keeps its part.
    """

    part: int = Field(ge=1)
    since: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)
    rows: list[str] | None = Field(default=None, exclude_if=lambda value: value is None)
    """The step's runs in order, when they are not those of ``since`` in the same order: a run not named has ended."""
    same_edges: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    """The runs held by the lists whose edges are those they have in ``since``, which the lists leave out: a run that
    reads a whole project has an edge for each of its runs."""


class StudioPlanStructure(StrictModel):
    """A revision's plan before its results are read: the steps compiled so far, and the others pending."""

    revision: str
    rows: list[StudioPlanTrainRow]
    window_map: StudioPlanMap
    pending: list[StudioPlanStepAddress] = Field(default_factory=list, exclude_if=lambda value: not value)
    """Steps not compiled yet. Each arrives as a `plan_step` event, whose lists extend these."""
    order: list[StudioPlanStepAddress] = Field(default_factory=list, exclude_if=lambda value: not value)
    """Every step of the revision in pipeline order, which orders each list by step; a step's share has none."""
    parts: list[StudioPlanStepPart] = Field(default_factory=list, exclude_if=lambda value: not value)
    """The part of each step that is not pending."""


class StudioRunFollowedMember(StrictModel):
    run: StudioSavedTrainKey
    """The producer run this member came from."""
    element: str | None = Field(default=None, exclude_if=lambda value: value is None)
    """The producer's element whose product the member reads; none for a run read for its definition."""


class StudioRunFollowed(StrictModel):
    """What one run follows: the members of each role bound by following another role, read only for its
    definition, or bound by a sweep patch, by the run each came from; and each value it follows, by where the value is authored (a sweep patch's
    target, or ``operations.<element>.params.<parameter>``)."""

    project_id: ProjectName
    revision: str = Field(pattern=_DigestPattern)
    key: StudioSavedTrainKey
    roles: dict[str, list[StudioRunFollowedMember]] = Field(default_factory=dict)
    values: dict[str, JsonValue] = Field(default_factory=dict)


class StudioPlanStepCompiled(StrictModel):
    """One step's share of a revision's plan structure, sent on the event connection when the step compiles.

    Its structure holds the step, its rows, the edges that end at them, its Problems, requests, evaluations, Analyze
    elements and figures; no variants and no pending steps. It completes the part the structure before held of the
    step, when that is known.
    """

    project_id: ProjectName
    step: StudioPlanStepAddress
    structure: StudioPlanStructure


class StudioSeenRun(StrictModel):
    key: StudioSavedTrainKey
    status: SeenStatus


class StudioLastSeen(StrictModel):
    """What a project window on this computer last drew: a revision's structure, and each run at rest's status."""

    seen_at: AwareDatetime
    structure: StudioPlanStructure
    runs: list[StudioSeenRun]


class StudioStoppedCheckpoint(StrictModel):
    """The update a stopped Train job's checkpoint holds, which an Evaluate can start from; none without one."""

    at: int | None = Field(gt=0)


class StudioPlanStepCheck(StudioPlanStepAddress):
    check: int = Field(ge=1)
    """The check this step's statuses came from. A later check has a higher number, within one backend process."""


class StudioCheckFailure(StrictModel):
    """Why a check failed, in the form every boundary sends: the refusals it met, or the ref of the defect it hit."""

    refusals: list[AnyRefusal] | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)
    defect: str | None = Field(default=None, exclude_if=lambda value: value is None)
    """The ref under which the backend logged the defect."""

    @model_validator(mode="after")
    def _one_cause(self) -> "StudioCheckFailure":
        if (self.refusals is None) == (self.defect is None):
            raise ValueError("A failed check states its refusals or its defect, and not both")
        return self


class StudioPlanStepFailure(StudioPlanStepAddress, StudioCheckFailure):
    check: int = Field(ge=1)
    """The check that failed."""


class StudioSavedTrainRuns(StrictModel):
    """A revision's plan with the statuses and results of each step checked so far, the steps whose latest check
    failed, and the others pending. Each step is in exactly one of the three."""

    revision: str
    host_answered: bool
    rows: list[StudioSavedTrainRow]
    window_map: StudioProjectWindowMap | None = None
    review: list[StudioPlanReviewEntry] | None = None
    pending: list[StudioPlanStepAddress] = Field(default_factory=list, exclude_if=lambda value: not value)
    """Steps not checked yet. Each arrives as a `plan_step_checked` event, whose lists replace the step's."""
    step_checks: list[StudioPlanStepCheck] = Field(default_factory=list, exclude_if=lambda value: not value)
    """For each checked step, the check its share came from. A share from a later check replaces it."""
    failed: list[StudioPlanStepFailure] = Field(default_factory=list, exclude_if=lambda value: not value)
    """Steps whose latest check failed; a later check of the step replaces the failure."""
    started_check: int | None = None
    """The check the request started, which supersedes any check in progress. A step's outcome numbered at or above
    it was read after the request arrived."""
    order: list[StudioPlanStepAddress] = Field(default_factory=list, exclude_if=lambda value: not value)
    """Every step of the revision in pipeline order, which orders each list by step; a step's share has none."""
    parts: list[StudioPlanStepPart] = Field(default_factory=list, exclude_if=lambda value: not value)
    """The part of each checked step."""


class StudioPlanStepChecked(StrictModel):
    """One step's share of a revision's checked plan, sent on the event connection each time the step is checked.

    Its runs hold the step's Train rows and the step's part of the window map, with statuses and results; no variants.
    They complete the part the check before gave of the step, in this revision or an earlier one, when that is known.
    """

    project_id: ProjectName
    revision: str
    step: StudioPlanStepAddress
    check: int = Field(ge=1)
    runs: StudioSavedTrainRuns


class StudioPlanCheckFailed(StudioCheckFailure):
    """A check of some of a revision's steps failed, sent on the event connection in place of their shares."""

    project_id: ProjectName
    revision: str
    check: int = Field(ge=1)
    steps: list[StudioPlanStepAddress] = Field(min_length=1)


class StudioSavedMachineQuoteRequest(StrictModel):
    revision: str = Field(pattern=r"^[a-f0-9]{64}$")
    run_keys: list[StudioSavedTrainKey] = Field(min_length=1)
    target: TargetId = LOCAL_TARGET_ID
    continues: str | None = Field(default=None, exclude_if=lambda value: value is None)
    """A Resume: the attempt of the one Train row in ``run_keys`` that the machine continues."""
    until: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)
    """The update each Train attempt stops at; none runs it to the end."""


class StudioSavedTrainRunRequest(StudioSavedMachineQuoteRequest):
    token: Token
    confirmed: list[StudioSavedTrainKey] = Field(default_factory=list)
    """The long runs not in ``run_keys`` that the user confirmed to start."""
    again: bool = False
    """Run Again: run ``run_keys`` even if their results are current."""


class StudioMachineQuoteRow(StrictModel):
    key: StudioSavedTrainKey
    label: str
    axes: dict[str, JsonValue]


class StudioMachineQuote(StrictModel):
    id: UUID
    machine: str
    resources: dict[str, JsonValue]
    hourly_microusd: int = Field(ge=0)
    rows: list[StudioMachineQuoteRow] = Field(min_length=1)
    ceiling_microusd: int = Field(ge=0)
    expires_at_ms: int = Field(gt=0)
    idle_timeout_seconds: int | None = Field(gt=0)
    idle_with_results: Literal["on"]
    status: Literal["awaiting_authorization"]


class StudioMachineApproval(StrictModel):
    quote: UUID


class StudioMachineApprovalReceipt(StrictModel):
    session_id: UUID


class StudioSpendingEveryRun(StrictModel):
    """Every machine quote needs the owner's Touch ID."""

    mode: Literal["every_run"]


class StudioSpendingBudget(StrictModel):
    """One Touch ID allows machine spending up to ``budget_microusd`` until ``expires_at_ms``."""

    mode: Literal["budget"]
    budget_microusd: int = Field(gt=0)
    expires_at_ms: int = Field(gt=0)


StudioSpendingChange = Annotated[StudioSpendingEveryRun | StudioSpendingBudget, Field(discriminator="mode")]


class StudioSpendingGrant(StudioSpendingBudget):
    """The active budget and what runs admitted under it have spent and may still spend."""

    spent_microusd: int = Field(ge=0)
    """What finished machines cost: the provider's billing where it reports it, else billed time at the quoted rate."""
    held_microusd: int = Field(ge=0)
    """The cost ceilings of admitted machines that have not finished."""


StudioSpending = Annotated[StudioSpendingEveryRun | StudioSpendingGrant, Field(discriminator="mode")]


RunPodRoute = Literal["account", "balance"]
"""A RunPod route the connection check reads: ``GET /v2/account`` and ``GET /v2/billing/balance``."""


RunPodProblemCode = Literal[
    "rejected", "refused", "unreachable", "unexpected", "expired", "keychain", "machines_open",
    "email_rejected", "sign_in_refused", "wrong_code", "code_locked", "code_expired",
]
GpuStock = Literal["unreported", "none", "low", "medium", "high"]
PowerState = Literal["starting", "on", "off"]
RemoteSessionState = Literal["queued", "opening", "open", "closing", "unreachable", "off"]


class RunPodAccountFacts(StrictModel):
    """The RunPod account a key belongs to, as RunPod reported it."""

    email: str | None
    balance_microusd: int


class RunPodAccountProblem(StrictModel):
    """Why a RunPod account could not be checked, connected or disconnected.

    ``rejected``: RunPod does not accept the key. ``refused``: the key lacks the permission ``route`` needs.
    ``unreachable``: RunPod did not answer. ``unexpected``: RunPod answered in a form Studio does not read.
    ``expired``: the checked key is no longer held; check it again. ``keychain``: the Keychain refused.
    ``machines_open``: a machine on the account is not yet off.

    Of the email code: ``email_rejected``: RunPod does not send a code to this address. ``sign_in_refused``: the
    account signs in with SSO or two-factor, or belongs to an organization, and takes an API key instead.
    ``wrong_code``: not the code RunPod sent. ``code_locked``: five wrong codes ended the attempt.
    ``code_expired``: the attempt ended; send a new code.
    """

    problem: RunPodProblemCode
    route: RunPodRoute | None = Field(default=None, exclude_if=lambda value: value is None)


class RunPodAccountNone(StrictModel):
    state: Literal["none"]
    problem: RunPodAccountProblem | None = Field(default=None, exclude_if=lambda value: value is None)
    """Why Studio could not read a stored account."""


class RunPodAccountConnected(StrictModel):
    state: Literal["connected"]
    account: RunPodAccountFacts | None = Field(default=None, exclude_if=lambda value: value is None)
    """The account as RunPod reported it in this session; absent until Studio has checked it."""
    problem: RunPodAccountProblem | None = Field(default=None, exclude_if=lambda value: value is None)
    """Why this session's check of the stored key failed."""


RunPodAccount = Annotated[RunPodAccountNone | RunPodAccountConnected, Field(discriminator="state")]


class RunPodKeyMethod(StrictModel):
    """Connect with an API key the person created in RunPod's console and pasted."""

    method: Literal["api_key"]
    key: SecretStr = Field(min_length=1, max_length=1024)


class RunPodEmailCodeMethod(StrictModel):
    """Connect with the code RunPod emailed for an attempt Studio started; RunPod issues a new key for it."""

    method: Literal["email_code"]
    attempt: UUID
    code: SecretStr = Field(min_length=1, max_length=16)


RunPodConnectMethod = Annotated[RunPodKeyMethod | RunPodEmailCodeMethod, Field(discriminator="method")]


class RunPodEmailCode(StrictModel):
    """Ask RunPod to email a sign-in code; an address with no account gets a new one."""

    email: str = Field(min_length=1, max_length=254)


class RunPodEmailCodeSent(StrictModel):
    """An attempt whose code RunPod emailed; the service holds its verifier until it is used or ends."""

    attempt: UUID


class RunPodAccountCandidate(StrictModel):
    """A checked key the service holds until it is connected or expires."""

    candidate: UUID
    account: RunPodAccountFacts


class RunPodAccountConnect(StrictModel):
    candidate: UUID


class RunPodAccountOutcome(StrictModel):
    problem: RunPodAccountProblem | None = Field(default=None, exclude_if=lambda value: value is None)


class RunPodMachineOffer(StrictModel):
    """A GPU type RunPod offers for a one-GPU Secure Cloud machine on the release's CUDA version or newer, at its list price."""

    gpu: str = Field(min_length=1)
    """RunPod's identifier of the GPU type."""
    name: str = Field(min_length=1)
    memory_gb: int = Field(gt=0)
    hourly_microusd: int = Field(gt=0)
    stock: GpuStock
    """``unreported`` when RunPod gave no stock for the GPU type; ``none`` when it reported none free."""


class RunPodMachineOffers(StrictModel):
    offers: list[RunPodMachineOffer]
    """Cheapest first."""


class RunPodNoAccount(StrictModel):
    """No RunPod account is connected to read offers from; the RunPod account item states it."""

    state: Literal["no_account"]


GPU_COMPUTE_SLOTS = 1
"""How many compute jobs a GPU machine's Host runs at once when the machine does not say. One SISU run saturates an
A40 (issue 941c381: 4.42 updates/s at 1, 4.64 at 8), and the Host's shared compilation cache lets each later run of the
same program skip the compile that packed runs would each repeat."""

type ComputeSlots = Annotated[int, Field(ge=1, le=64, strict=True)]


class RunPodMachine(StrictModel):
    """A RunPod machine: a GPU type, the most an hour of it may cost, the most one approval may spend, and how many
    compute jobs its Host runs at once."""

    label: str = Field(min_length=1, max_length=80)
    gpu: str = Field(min_length=1)
    """RunPod's identifier of the GPU type."""
    hourly_microusd: int = Field(gt=0, strict=True)
    maximum_microusd: int | None = Field(default=None, gt=0, strict=True, exclude_if=lambda value: value is None)
    """One hour at ``hourly_microusd`` when absent."""
    compute_slots: ComputeSlots = Field(
        default=GPU_COMPUTE_SLOTS, exclude_if=lambda value: value == GPU_COMPUTE_SLOTS,
    )

    @property
    def session_maximum_microusd(self) -> int:
        return self.hourly_microusd if self.maximum_microusd is None else self.maximum_microusd


class RunPodMachineAdded(StrictModel):
    machine: str
    """The new machine's target."""


class JobOutcome(StrictModel):
    outcome: Literal["succeeded", "stopped", "failed", "interrupted", "blocked", "not_chosen"]
    error: JobFailure | None = None
    receipt: JobReceipt | None = None
    signal: int | None = None
    exit: int | None = None


class StudioSubmissionActor(StrictModel):
    model_config = ConfigDict(frozen=True)

    client: Literal["studio", "cli"]
    label: str | None = Field(default=None, exclude_if=lambda value: value is None)


class StudioActivityJob(StrictModel):
    job_id: str
    project_id: str
    request_id: str
    kind: RequestKind
    run_key: str
    stage_id: str
    scenario_id: str
    label: str
    coordinates: dict[str, JsonValue]
    status: JobStatus
    submitted_at_ms: int = Field(ge=0)
    """When this job was submitted, in Unix epoch milliseconds."""
    ended_at_ms: int | None = Field(ge=0)
    """When this job reached a terminal state, in Unix epoch milliseconds."""
    phase: str | None = None
    reason: str | None = None
    can_resume: bool = False
    allowed_actions: list[JobAction]
    continues: str | None = None
    unpublished: bool = False
    """Whether the attempt ended without success and has nothing a Resume can start from, so that it does not continue
    its predecessor."""
    admitted_over: ContentObjectRef | None = Field(default=None, exclude_if=lambda value: value is None)
    """The result of its request the attempt was admitted over, as its job states it (`predecessor_data`). A Resume
    of it is not taken once another result stands."""
    progress: JobProgress | None = None
    running_since_ms: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    """When the attempt last entered its running phase, in Unix epoch milliseconds."""
    outcome: JobOutcome | None = None
    earlier_definition: bool = False
    seen: bool = False
    actor: StudioSubmissionActor | None = Field(default=None, exclude_if=lambda value: value is None)
    placement: Literal["live", "ordinary"] | None = Field(default=None, exclude_if=lambda value: value is None)
    target: AttemptTarget = LOCAL_TARGET
    collection_progress: StoreTransferProgress | None = Field(default=None, exclude_if=lambda value: value is None)
    result_removed_at_ms: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    """When a retirement removed a succeeded attempt's result, in Unix epoch milliseconds."""
    trash: ObjectInTrash | None = Field(default=None, exclude_if=lambda value: value is None)
    """The removal whose trash holds an object the attempt made, which is then not read until a restore."""


class StudioLocalSession(StrictModel):
    id: Literal["local"] = "local"
    state: Literal["open"] = "open"


class StudioRemoteSession(StrictModel):
    id: UUID
    name: str
    profile: str = Field(min_length=1)
    state: RemoteSessionState
    hourly_microusd: int = Field(ge=0)
    estimated_cost_microusd: int = Field(ge=0)
    closes_at_ms: int = Field(gt=0)
    ceiling_microusd: int = Field(ge=0)
    idle_since_ms: int | None = Field(ge=0)
    job_ids: list[str]
    can_close: bool
    region: str | None = Field(default=None, exclude_if=lambda value: value is None)
    opening_observations: tuple[OpeningObservation, ...] = Field(default=(), exclude_if=lambda value: not value)
    opening_failure: str | None = Field(default=None, exclude_if=lambda value: value is None)
    billed_cost_microusd: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    provider_observed_at_ms: int | None = Field(default=None, gt=0, exclude_if=lambda value: value is None)
    power_state: PowerState | None = Field(default=None, exclude_if=lambda value: value is None)


class StudioVenueStream(StrictModel):
    session_id: UUID
    stream_id: str = Field(min_length=1)


class StudioVenueCursor(StudioVenueStream):
    cursor: int = Field(ge=0)


class RemoteMachine(StrictModel):
    """One machine as its owner last observed it; the estimated cost is taken at read time from the billing bounds."""

    session: StudioRemoteSession
    phase: Literal["opening", "open", "closing", "closed"]
    reachable: bool
    listed: bool
    billing_start_ms: int = Field(ge=0)
    billing_end_ms: int | None = Field(ge=0)
    """When billing stopped, or None while the machine is billing."""
    cutoff_ms: int = Field(gt=0)
    jobs: list[StudioActivityJob]
    stores: dict[str, str]
    """Each project's destination Store on this Mac."""


class RemoteOpeningRow(StrictModel):
    key: StudioSavedTrainKey
    request_id: str
    status: JobStatus
    reason: str | None
    opening_step: OpeningStep | None
    job_id: str | None


class RemoteOpening(StrictModel):
    """An approved selection before its runs are visible on the machine."""

    session_id: UUID
    profile: str
    project: str
    store: str
    rows: list[RemoteOpeningRow]
    continues: str | None = Field(default=None, exclude_if=lambda value: value is None)
    """The attempt this opening resumes, if it is a Resume."""


class RemoteRunsState(StrictModel):
    """Everything the owner of remote runs knows of its machines, approvals and account. The attempts a closed
    session's machine ran are in the controller's records (`recorded_held`), which every backend reads itself."""

    version: int = Field(ge=0)
    catalog_version: int = Field(ge=0)
    catalog: ExecutionTargets
    machines: list[RemoteMachine]
    queued: list[StudioRemoteSession]
    openings: list[RemoteOpening]
    cursors: list[StudioVenueCursor]
    spending: StudioSpending | None = Field(default=None, exclude_if=lambda value: value is None)
    """How machine spending is approved, where the owner can approve it."""
    runpod: RunPodAccount | None = Field(default=None, exclude_if=lambda value: value is None)
    """The RunPod account, where the owner can connect one."""


class RemoteQuoteRequest(StrictModel):
    """The plan-dependent part of a quote, sent by the backend that reads the project."""

    project: str
    target: TargetId
    rows: list[StudioMachineQuoteRow] = Field(min_length=1)
    environment: str | None
    continues: str | None = Field(default=None, exclude_if=lambda value: value is None)


class StudioUnreadableJob(StrictModel):
    """A run whose stored record Studio could not read into an Activity row."""

    project_id: str
    job_id: str
    label: str | None
    reason: str


class StudioCursor(StrictModel):
    """A place in the backend's change stream: ``instance`` is one backend process, ``position`` is ordered within it.

    The page stores a cursor and passes it back; only its follower compares two, and only of one instance."""

    instance: str = Field(min_length=1)
    position: int = Field(ge=0)


class StudioActivityAfter(StrictModel):
    """Where a read of the ended runs Activity lists continues: after the run that ended at ``ended_at_ms`` in the
    Host's ``position``, newest first."""

    ended_at_ms: int
    position: int


class StudioJobSnapshot(StrictModel):
    """What Activity lists: the runs that have not ended, the newest ended ones not yet seen, and every run an event
    told of since; with where a read of more ended ones continues while more remain."""

    jobs: list[StudioActivityJob]
    unreadable: list[StudioUnreadableJob]
    cursor: StudioCursor
    """The backend's cursor, taken before the rows were read: they hold every change up to it."""
    after: StudioActivityAfter | None = Field(default=None, exclude_if=lambda value: value is None)
    sessions: list[StudioLocalSession | StudioRemoteSession]
    remote_version: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    machine_catalog_version: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    venue_cursors: list[StudioVenueCursor] = Field(default_factory=list, exclude_if=lambda value: not value)
    spending: StudioSpending | None = Field(default=None, exclude_if=lambda value: value is None)
    runpod: RunPodAccount | None = Field(default=None, exclude_if=lambda value: value is None)


class StudioActivityRuns(StrictModel):
    """More of the ended runs Activity lists, older than those a window holds."""

    jobs: list[StudioActivityJob]
    unreadable: list[StudioUnreadableJob]
    after: StudioActivityAfter | None = Field(default=None, exclude_if=lambda value: value is None)


class StudioRunsDismissed(StrictModel):
    """The runs Dismiss All Runs marked seen."""

    job_ids: list[str]


class StudioSubmissionItem(StrictModel):
    run_key: str
    job_id: str | None = None
    disposition: Literal["admitted", "attached", "reused", "rejected"]
    reason: AnyRefusal | str | None = None
    """Why a run was rejected: a declared refusal, or a sentence not yet converted to one."""


class StudioJobSubmission(StrictModel):
    id: str
    token: str
    project_id: str
    items: list[StudioSubmissionItem]
    actor: StudioSubmissionActor | None = Field(default=None, exclude_if=lambda value: value is None)
    target: AttemptTarget = LOCAL_TARGET


class StudioJobStopRequest(StrictModel):
    job_ids: list[str] = Field(min_length=1)
    mode: StopMode


class StudioJobStopItem(StrictModel):
    job_id: str
    job: StudioActivityJob | None = None
    error: JobFailure | None = None


class StudioJobResumeRequest(StrictModel):
    run: StudioSavedTrainKey
    """The saved Train row the attempt is a run of; the Resume is refused when that row has changed since."""
    token: Token
    until: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)
    """The update the resumed attempt stops at; none runs it to the end."""


class StudioJobEvent(StrictModel):
    cursor: int = Field(ge=1)
    job_id: str
    project_id: str
    request_id: str
    kind: str
    data: dict[str, JsonValue]
    activity: StudioActivityJob | None = None
    unreadable: StudioUnreadableJob | None = Field(default=None, exclude_if=lambda value: value is None)
    venue: StudioVenueStream | None = Field(default=None, exclude_if=lambda value: value is None)


class StudioJobEventHistory(StrictModel):
    cursor: int = Field(ge=0)
    events: list[StudioJobEvent]


type TrainMetricValue = int | FiniteFloat | None | list[TrainMetricValue]
MAX_TRAIN_METRIC_INTERVALS = 1024


class StudioTrainMetricReduction(StrictModel):
    count: int = Field(gt=0)
    mean: FiniteFloat
    min: FiniteFloat
    max: FiniteFloat
    last: FiniteFloat


class StudioTrainMetricReading(StrictModel):
    """One labelled metric over one interval of a Train's progress: a scalar's reduction, or a vector's per element in
    row-major order; none where no value was finite."""

    path: list[str] = Field(min_length=1)
    label: str
    reduction: StudioTrainMetricReduction | list[StudioTrainMetricReduction | None] | None


class StudioTrainMetricInterval(StrictModel):
    """The ``metric_interval`` of a Train's progress event: its declared metrics in the order Studio shows them."""

    start_exclusive: int = Field(ge=0)
    end_inclusive: int = Field(gt=0)
    series: list[StudioTrainMetricReading]


class StudioTrainMetricSeries(StrictModel):
    path: list[str] = Field(min_length=1)
    label: str
    mean: list[TrainMetricValue]
    min: list[TrainMetricValue]
    max: list[TrainMetricValue]
    final: TrainMetricValue


class StudioTrainMetricHistory(StrictModel):
    """Checkpoint-bounded intervals of a successful Train attempt's retained metrics, its declared metrics in the
    order Studio shows them. ``attempt_start`` is the update the attempt started from; the history begins at its
    segment's start, before that update when the attempt resumed an earlier one."""

    job_id: str
    attempt_start: int = Field(ge=0)
    start_exclusive: int = Field(ge=0)
    ends: list[int] = Field(min_length=1)
    metrics: list[StudioTrainMetricSeries]

    @model_validator(mode="after")
    def _intervals(self) -> StudioTrainMetricHistory:
        validate_cross_field_refinements("StudioTrainMetricHistory", self)
        return self


class StudioRunEvents(StrictModel):
    """One run's events in order, read after the backend's ``cursor``: they hold every change up to it, and may hold
    later ones, which a reader applies by each event's own ``cursor`` (its identity within the run)."""

    cursor: StudioCursor
    events: list[StudioJobEvent]


class StudioJobFrame(StrictModel):
    """A Train attempt's latest frame: the trajectory of one sampled trial at an update. `job_id` made it: the attempt
    asked for, or the nearest attempt it continues that has a frame."""

    job_id: str
    completed_updates: int = Field(ge=0)
    trajectory: TrainingTrajectoryPayload


class StudioRunFrame(StrictModel):
    """The frame a run's scene shows; none before its lineage's first."""

    frame: StudioJobFrame | None


class StudioJobLog(StrictModel):
    """Part of a job's log over its deliveries: `text` from byte offset `start` to `end`."""

    text: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)


class StudioMachinesChanged(StrictModel):
    """The machines' state moved to ``version``: the machines display reads it again."""

    version: int = Field(ge=0)


class StudioEventWatermark(StrictModel):
    """The backend's cursor on a frame that carries no change: a wait that ended with nothing, or ``read_again``."""

    cursor: StudioCursor
