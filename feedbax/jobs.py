"""Admission and activity for local Studio training requests."""

from __future__ import annotations

import logging
import os
import shutil
import sys
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import timedelta
from functools import partial
from hashlib import sha256
from pathlib import Path
from threading import Lock
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast
from uuid import uuid4

from pydantic import JsonValue

from feedbax import phases
from feedbax._secure_fs import (
    SecurePathRigor,
    directory_chain,
    open_existing_file,
    recheck_directory_chain,
)
from feedbax.checkpoint_coordinates import finite_coordinates
from feedbax.contracts.artifact_custody import ArtifactBlobCustodyError, ContentObjectRef, StoreTransferProgress
from feedbax.contracts import outputs
from feedbax.contracts.base import StrictModel, diagnostic_detail
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.worker_environment import FORWARDED_KEYS
from feedbax.contracts.code_validity import AttemptProvenance
from feedbax.contracts.execution_target import (
    LOCAL_TARGET, AttemptTarget, ExecutionTargets,
    SessionTarget, attempt_target,
)
from feedbax.contracts.intent_diff import first_request_change
from feedbax.contracts.jobs import (
    JobError,
    JobOutcome,
    JobProgress,
    JobReceipt,
    JobStatus,
    StopMode,
    StudioActivityJob,
    StudioBoundBestSubject,
    StudioEvaluationCheckpointAttempt,
    StudioJobEvent,
    StudioUnreadableJob,
    StudioJobStopItem,
    StudioJobSubmission,
    StudioSubmissionActor,
    StudioSubmissionItem,
    StudioTrainCheckpointSource,
    StudioVenueStream,
)
from feedbax.contracts.model_origin import ModelProductKey
from feedbax.contracts.refusal import (
    AdmissionChanged, JobMissing, KeptOutput, NoSpace, ObjectInTrash, Place, Refused, RunsUnconfirmed,
)
from feedbax.contracts.live_evaluate import LIVE_EVALUATE_POINT, LiveEvaluationObservation
from feedbax.contracts.manifest import (
    TrainingRunManifest,
    canonical_manifest_path,
    load_manifest_bytes,
    training_run_manifest_id,
)
from feedbax.project_environment import WorkerRuntime
from feedbax.planner.project_plan import (
    ElementKey, PlannedAnalyzeRun, PlannedElement, PlannedRow, PlannedRun, ProjectPlan, RunKey, RunProblem,
    authored_sources, planned_input_groups,
)
from feedbax.contracts.project_resolution import ProjectDiagnostic
from feedbax.contracts.request_identity import DecodedRequest, decode_request
from feedbax.contracts.receipt_validity import InputDifference, ReceiptValidity, VersionNotice
from feedbax.contracts.outputs import SUMMARY, Custody, Produces, custody
from feedbax.contracts.effective_success import (
    BoundMember, EvaluationClosure, EvaluationSubjectValue, ExcludedProduct, HeldTrainSubject, MetricExclusion,
    TerminalTrainSubject,
)
from feedbax.contracts.request_refs import (
    BatchMember, BatchSetMember, BestRank, ConditionalProduct, ContentRef, LastMember, ProductRef, RequestId, RequestKind,
    UpdateSeriesMember,
    is_synthesized_model_product,
)
from feedbax.contracts.request_specs import DocumentTrainingRequestSpec, EvaluationRequestSpec
from feedbax.contracts.train_guard import NO_ATTEMPT_POLICY, Guard, GuardViolation, TrainAttempt
from feedbax.contracts.rollout import RolloutParameters
from feedbax.contracts.validation_placement import ValidationPlacement
from feedbax.feeds import Cursor, ReadAgain
from feedbax.host import Admission, AdmissionItem, Edge, HostClient, Job, Launch
from feedbax.host.live_evaluate import DELEGATION_EVENT
from feedbax.host.plan_history import plan_run_key
from feedbax.host.protocol import EVALUATE_ENTRYPOINT, JsonObject, LIGHT_ENTRYPOINT, TRAINING_ENTRYPOINT, HostCursor, ReusePolicy, can_resume_attempt
from feedbax.host.records import DeferredReuse, HeldState, JobsEvidence, KeptEvidence, TerminalReuse
from feedbax.orchestration.targets import TargetRegistry
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.store_format import StoreFormatError
from feedbax.persistence.evidence import EvidenceSegment
from feedbax.contracts.refusal import NoSuchOutput, ProducerHasNoResult, Refusal, UpdateNotSaved
from feedbax.contracts.dataset import OutputNotKept
from feedbax.persistence.outputs import (
    HostFacts, Last, Names, Pending, Read, Updates, can_still_publish, checkpoint_members, checkpoint_pin, checkpoint_read,
    launch_checkpoint, read_result, resolve, series_gaps,
)
from feedbax.persistence.store_damage import inspect_without_recording
from feedbax.result_accounts import (
    UNREAD, EvaluationDetail, ResultNotKnown, ResultRemoved, ResultView, Unread, project_best_subject, unread,
)
from feedbax.application.bundle import ApplicationRegistryBundle
from feedbax.validity.admission import LONG_RECEIPT_DURATION, QUICK_RECEIPT_DURATION, validity_reason
from feedbax.validity.kept import KeptValidity
from feedbax.host_evidence import KeptHostEvidence
from feedbax.persistence.canonical_evaluate import ROLLOUT_JAX_BACKEND, ROLLOUT_JAX_ENABLE_X64
from feedbax.persistence.canonical_train import (
    BoundStudioTrainingJobInput,
    CanonicalTrainRequestBinding,
    StoreTrainStart,
    bind_canonical_train,
)
from feedbax.persistence.shared_build import SharedBuild
from feedbax.persistence.train_start import store_train_start

if TYPE_CHECKING:
    from feedbax.contracts.effective_success import RequestObject, Success
    from feedbax.persistence.train_metric_intervals import TrainMetricIntervalHistory
    from feedbax.persistence.effective_success import PublishedSuccess
    from feedbax.result_accounts import ResultStanding
    from feedbax.validity.project_admission import ProjectValidity
    from feedbax.persistence.store_sync import StoreEndpoint
    from feedbax.training.validation_placement import ValidationQualification
    from feedbax.component_registry import ComponentRegistry
    from feedbax.persistence.canonical_evaluate import EvaluationResult, HeldObjects
    from feedbax.planner.compile_session import StepAt
    from feedbax.project_folder import PlanEdit, SavedProjectPlans, SettledProjectPlan


type AutomaticRun = Literal["all", "no_train", "off"]
type StepGuards = Callable[[str, str], Sequence[Guard]]
"""The guards of a project's step as saved now, by project and step; none for a step that is gone."""

DEFAULT_AUTOMATIC_RUN: AutomaticRun = "no_train"

_LIVE_STATES = frozenset({"queued", "assigned", "running", "stopping"})
_HOST_ONLY_EVENTS = frozenset({"dependency_bound", "continued", "kept"})
_CHECKPOINT_ACTIVITY_EVENTS = frozenset({LIVE_EVALUATE_POINT, DELEGATION_EVENT})
_ACTIVITY_EVENTS = frozenset(
    {
        "queued",
        "continued",
        "assigned",
        "accepted",
        "phase",
        "progress",
        "publication",
        "stopping",
        "blocked",
        "terminal",
        "reused",
    }
) | _CHECKPOINT_ACTIVITY_EVENTS
_ACTIVE_PLAN_STATUSES = frozenset({
    JobStatus.QUEUED, JobStatus.AWAITING_AUTHORIZATION, JobStatus.STARTING,
    JobStatus.RUNNING, JobStatus.STOPPING, JobStatus.COLLECTING,
})
EVALUATION_SUBJECT_REQUIRED = "select an unambiguous admitted Train subject"


_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class InvalidJobRecord:
    """A Studio job row that does not project to an Activity row."""

    project: str
    job_id: str
    label: str | None
    error: KeyError | ValueError

    def unreadable(self) -> StudioUnreadableJob:
        return StudioUnreadableJob(
            project_id=self.project, job_id=self.job_id, label=self.label, reason=repr(self.error),
        )


@dataclass(frozen=True, slots=True)
class ActivityEntry:
    """One visible host event and the Activity row it leaves, when it is the job's latest in its page."""

    event: Mapping[str, Any]
    activity: StudioActivityJob | InvalidJobRecord | None


@dataclass(frozen=True, slots=True)
class ActivitySnapshot:
    cursor: Cursor
    rows: tuple[StudioActivityJob | InvalidJobRecord, ...]


@dataclass(frozen=True, slots=True)
class ActivityPage:
    cursor: Cursor
    requests: frozenset[str]
    """The requests of every event the page read, shown or not: the names of the Host's change."""
    entries: tuple[ActivityEntry, ...]


def host_cursor(cursor: HostCursor) -> Cursor:
    return Cursor(cursor["instance"], cursor["position"])


def wire_cursor(cursor: Cursor | None) -> HostCursor | None:
    return None if cursor is None else {"instance": cursor.instance, "position": cursor.position}


def stream_events(
    entries: Sequence[ActivityEntry], *, projects: tuple[str, ...], machine: bool,
) -> list[StudioJobEvent]:
    """Project visible events for one stream: detail for its projects, Activity rows for every project on a machine stream."""
    events = []
    for entry in entries:
        event = entry.event
        if not machine and projects and event["project"] not in projects:
            continue
        detail = not machine or event["project"] in projects
        activity = entry.activity if isinstance(entry.activity, StudioActivityJob) else None
        unreadable = entry.activity.unreadable() if isinstance(entry.activity, InvalidJobRecord) else None
        if (detail and event["kind"] not in _HOST_ONLY_EVENTS) or entry.activity is not None:
            projected = _project_event(event, activity=activity, detail=detail)
            events.append(projected.model_copy(update={"unreadable": unreadable}) if unreadable else projected)
    return events


def job_missing(job: str) -> Refused:
    """The refusal of a job, attempt or machine that is not there."""
    return Refused(JobMissing(job=job))


class JobConflict(ValueError):
    pass


def runs_unconfirmed(keys: Sequence[RunKey]) -> Refused:
    """Long runs that would start without having been named or confirmed."""
    return Refused(RunsUnconfirmed(
        runs=tuple(ModelProductKey(variant=key.variant, step=key.step, row=key.row) for key in keys), at=Place(path="/runs"),
    ))


@dataclass(frozen=True)
class PlanRunAdmission:
    """Decisions for one explicit Run after selecting its upstream rows. A long run (see `is_long`) may start only
    when it is ``named`` (the user ran it or its step) or ``confirmed``; a current result is reused either way.
    ``to_confirm`` are the unnamed, unconfirmed Trains the plan already shows to start; other long runs are found at
    admission, from their last receipts."""

    targets: Collection[RunKey]
    named: Collection[RunKey]
    confirmed: Collection[RunKey]
    refused: Mapping[RunKey, str]
    to_confirm: tuple[RunKey, ...]


@dataclass(frozen=True)
class SideRunAdmission:
    """A side run admitted from its edit of the saved project: ``row`` is its row in the edited plan, ``address`` its
    run key, which no row of any sweep has, and ``record`` its record's id."""

    edit: PlanEdit
    row: RunKey
    address: str
    record: str


@dataclass(frozen=True, eq=False)
class ResultDetail:
    """The detail of an attempt's Evaluate result, read from the Store when a response first shows it."""

    view: ResultView
    ref: ContentObjectRef

    def read(self) -> EvaluationDetail | Unread | None:
        with self.view.lock:
            return self.view.detail(self.ref)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ResultDetail) and (self.view.store.root, self.ref) == (other.view.store.root, other.ref)

    def __hash__(self) -> int:
        return hash((self.view.store.root, self.ref.root))


@dataclass(frozen=True, eq=False)
class ResultNotice:
    """What differs between the code and environment that made an attempt's result and the present ones, read when a
    response first shows the result."""

    observer: ProjectValidity
    view: ResultView
    published: PublishedSuccess

    def read(self) -> VersionNotice | None:
        with self.view.lock:
            return self.observer.notice(self.view, self.published)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ResultNotice) and (self.view.store.root, self.published.ref) == (
            other.view.store.root, other.published.ref,
        )

    def __hash__(self) -> int:
        return hash((self.view.store.root, self.published.ref.root))


@dataclass(frozen=True, eq=False)
class ShownResult:
    """What of an attempt's result only a response that shows it reads: the result of a superseded Train attempt, or
    the validity of a result that a run's address holds for a request the read did not ask for."""

    job_id: str
    _read: Callable[[], PlanJobAttempt]
    _kept: list[PlanJobAttempt] = field(default_factory=list)

    def read(self) -> PlanJobAttempt:
        if not self._kept:
            self._kept.append(self._read())
        return self._kept[0]

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ShownResult) and self.job_id == other.job_id

    def __hash__(self) -> int:
        return hash(self.job_id)


@dataclass(frozen=True)
class PlanJobAttempt:
    job_id: str
    status: JobStatus
    phase: str | None
    progress: JobProgress | None
    reason: str | None
    successful_receipt: JobReceipt | None
    binding_sha256: str | None = None
    running_since_ms: int | None = None
    continues: str | None = None
    checkpoint_source: StudioTrainCheckpointSource | None = None
    output_size_bytes: int | None = None
    bound_subject: StudioBoundBestSubject | None = None
    """The Best subject an Evaluate attempt that has not succeeded is bound to; a result's is in its detail."""
    checkpoint_attempt: StudioEvaluationCheckpointAttempt | None = None
    light_success: Success | None = None
    train_request: RequestObject | None = None
    host_job: bool = True
    """Whether the attempt has a job on this Host; else it is the Store's result of an attempt made elsewhere."""
    collection_progress: StoreTransferProgress | None = None
    validity: ReceiptValidity | None = None
    notice: ResultNotice | None = None
    """What made the result differently from now, which only a response that shows it reads."""
    provenance: AttemptProvenance | None = None
    metric_names: tuple[str, ...] = ()
    """The numeric summary metrics a successful Train attempt reports, which a lowest or highest term can rank by."""
    metric_problem: str | None = None
    """What a Train attempt's method reports and does not declare, which Studio does not chart."""
    request_id: RequestId | None = None
    revision: str | None = None
    target: AttemptTarget = LOCAL_TARGET
    guard: GuardViolation | None = None
    """The guard a failed Train attempt did not meet."""
    trash: ObjectInTrash | None = None
    """The removal whose trash holds an object of the attempt's result, which is then not read."""
    evidence: EvidenceSegment | None = None
    """A light success's execution evidence, which says what code it ran."""
    detail: ResultDetail | None = None
    """An Evaluate result's detail, which only a response that shows it reads."""
    shown: ShownResult | None = None
    """What of the result only a response that shows it reads. Until then a superseded Train attempt has no receipt,
    validity or metric names, and the previous result of a run's address has no validity."""

    def read(self) -> PlanJobAttempt:
        """The attempt with all of its result read."""
        return self.shown.read() if self.shown is not None else self

    def evaluation_detail(self) -> EvaluationDetail | Unread | None:
        return self.detail.read() if self.detail is not None else None

    def bound(self) -> StudioBoundBestSubject | None:
        """The Best subject the attempt is bound to: its result's, or the Host's for one not yet succeeded."""
        if self.bound_subject is not None:
            return self.bound_subject
        detail = self.evaluation_detail()
        return detail.bound_subject if isinstance(detail, EvaluationDetail) else None


@dataclass(frozen=True)
class PlanJobAttempts:
    """Attempt evidence, keyed by canonical request ID."""

    by_request: Mapping[RequestId, tuple[PlanJobAttempt, ...]]
    host_answered: bool
    """Whether a Host answered; without one, only results the Store holds are known."""
    checkpoint_producers: frozenset[RequestId] = frozenset()
    checkpoint_catalogs: Mapping[RequestId, tuple[int, ...]] = field(default_factory=dict)
    """The updates each Train saves, by its rule and its readers' demand: its live job's, or else its newest
    attempt's."""
    finished_checkpoints: Mapping[RequestId, tuple[int, ...]] = field(default_factory=dict)
    """The checkpoint coordinates each Train producer published on its way to success, once no attempt of it is live."""
    retained_checkpoints: Mapping[RequestId, tuple[int, ...]] = field(default_factory=dict)
    by_address: Mapping[str, tuple[PlanJobAttempt, ...]] = field(default_factory=dict)
    held: Mapping[RequestId, Mapping[str, int]] = field(default_factory=dict)
    """The outputs the Host holds for the Store, by producer request, for the requests this evidence read: each one's
    size by its digest."""

    @property
    def held_facts(self) -> HostFacts:
        """What the Host holds, as the reading of a result takes it."""
        return HostFacts(scratch=frozenset(digest for held in self.held.values() for digest in held))

    def joined(self, later: PlanJobAttempts) -> PlanJobAttempts:
        """This evidence of some requests with ``later``'s of others: where both name one, ``later``'s. What the Host
        holds for a request is told by the read whose history of it is taken."""
        return PlanJobAttempts(
            MappingProxyType({**self.by_request, **later.by_request}),
            self.host_answered and later.host_answered,
            self.checkpoint_producers | later.checkpoint_producers,
            MappingProxyType({**self.checkpoint_catalogs, **later.checkpoint_catalogs}),
            MappingProxyType({**self.finished_checkpoints, **later.finished_checkpoints}),
            MappingProxyType({**self.retained_checkpoints, **later.retained_checkpoints}),
            MappingProxyType({**self.by_address, **later.by_address}),
            MappingProxyType({
                **{request: size for request, size in self.held.items() if request not in later.by_request},
                **later.held,
            }) if later.host_answered else self.held,
        )


@dataclass(frozen=True)
class AutomaticRuns:
    """Rows whose out-of-date results are quick to compute again, with the receipts and reasons that made them so."""

    keys: tuple[RunKey, ...] = ()
    receipts: Mapping[RequestId, str] = field(default_factory=dict)
    reasons: Mapping[RequestId, Any] = field(default_factory=dict)

    def __or__(self, other: AutomaticRuns) -> AutomaticRuns:
        return AutomaticRuns(
            (*self.keys, *other.keys), MappingProxyType({**self.receipts, **other.receipts}),
            MappingProxyType({**self.reasons, **other.reasons}),
        )


def host_absent(error: Refused) -> bool:
    """Whether ``error`` refused a call because no Host was running to answer it."""
    return isinstance(error.__cause__, (FileNotFoundError, ConnectionRefusedError))


@dataclass(frozen=True)
class StoreReads:
    """One request's view of a Store and of the project its results are checked against. An ``exact`` request stats
    the files a kept status read, so it answers for the files as they are; otherwise a kept status stands until the
    file feed names one of its files."""

    view: ResultView
    validity: ProjectValidity | None
    exact: bool = False


class PlanJobReader:
    """Read the existing Host snapshot and authenticate its saved result evidence."""

    def __init__(
        self, host: HostClient, *, components: ComponentRegistry | None = None,
        registries: ApplicationRegistryBundle | None = None,
    ) -> None:
        self.host = host
        self._evaluation_components = components
        self._validity_registries = registries
        self._result_locks: dict[Path, Lock] = {}
        self.kept_validity = KeptValidity()
        self._host_evidence = KeptHostEvidence()

    def _validity_observer(self, root: Path) -> ProjectValidity:
        from feedbax.validity.project_admission import RequestValidity

        assert self._validity_registries is not None
        return RequestValidity(root, self._validity_registries, self.kept_validity)

    def evaluation_parameters(
        self, plan: ProjectPlan, decoded: DecodedRequest,
    ) -> tuple[RolloutParameters, ProductRef | BestRank | ContentRef]:
        """Resolve the saved request capability shared by Plan and admission."""
        from feedbax.contracts.rollout import CannotRun
        from feedbax.contracts.rollout_request import check_rollout_request

        if not isinstance(decoded.spec, EvaluationRequestSpec):
            raise ValueError("Launch differs from the canonical Evaluate request.")
        params, checkpoint = check_rollout_request(decoded.spec, decoded.inputs)
        if isinstance(checkpoint, ProductRef) and checkpoint.request_id in plan.requests:
            if not outputs.produces_model(outputs.kind_of(checkpoint.request_id)):
                raise CannotRun("/inputs/subject", "Managed Evaluate needs a model product from resolved trial documents.")
        return params, checkpoint

    def open_store(
        self, store: Path, project_root: Path | None = None, plan: ProjectPlan | None = None, *, exact: bool = False,
    ) -> StoreReads:
        """A view of ``store`` for one request; with ``plan``, the requests it holds are read from it."""
        return StoreReads(ResultView(store, plan), (
            self._validity_observer(project_root)
            if project_root is not None and self._validity_registries is not None else None
        ), exact)

    @inspect_without_recording()
    def read_plan_attempts(
        self, *, project: str, store: Path, requests: Collection[RequestId],
        addresses: Collection[str] = (), project_root: Path | None = None, reads: StoreReads | None = None,
    ) -> PlanJobAttempts:
        """Read saved Plan attempts."""
        from feedbax.persistence.effective_success import PublishedSuccess

        reads = reads or self.open_store(store, project_root)
        view, observer = reads.view, reads.validity
        # Held for one result at a time, so reads that overlap open each receipt once and a small read does not wait
        # for a whole plan's. Each still decides which results are current.
        reading = self._result_locks.setdefault(view.store.root, Lock())
        manifest_root = str(store)
        store_id = view.read_store_id()
        host_answered = True
        try:
            snapshot = self._host_evidence.read(
                self.host, project=project, root=manifest_root, store_id=store_id, requests=requests,
                addresses=addresses,
            )
        except Refused as error:
            if not host_absent(error):
                raise
            host_answered = False
            snapshot = cast(KeptEvidence, {"jobs": []})
        phases.mark("results host", jobs=len(snapshot["jobs"]))
        asked = set(requests)
        wanted = set(requests)
        attempts: dict[RequestId, list[PlanJobAttempt]] = {}
        addressed_attempts: dict[str, list[PlanJobAttempt]] = {}
        by_id = {
            job["id"]: job for job in cast(list[dict[str, Any]], snapshot["jobs"])
            if job["data"].get("manifest_root") == manifest_root
            or (store_id is not None and job.get("store_id") == store_id and job["state"] in _LIVE_STATES)
        }
        catalogs = {request: tuple(catalog) for request, catalog in snapshot.get("checkpoint_catalogs", {}).items()}
        admitted_addresses = snapshot.get("attempt_addresses", {})
        wanted |= {
            job["request"] for job in by_id.values()
            if admitted_addresses.get(job["id"]) or job["data"].get("run_key") in addresses
        }
        shown: list[tuple[dict[str, Any], set[str]]] = []
        for job in by_id.values():
            if job["state"] == "reused":
                continue
            known = set(admitted_addresses.get(job["id"], ()))
            if (address := job["data"].get("run_key")) in addresses:
                known.add(address)
            if job["request"] in wanted or known:
                shown.append((job, known))
        read, previous = _results_read(view, shown, asked)

        def project(job: dict[str, Any], reads_result: bool, decides: bool) -> PlanJobAttempt:
            """The attempt ``job``, with its result's standing when ``reads_result``, and its validity when
            ``decides`` too; what is not read now is read when a response shows it."""
            with view.status_of(job["request"]):
                return projected(job, reads_result, decides)

        def projected(job: dict[str, Any], reads_result: bool, decides: bool) -> PlanJobAttempt:
            request_id = job["request"]
            light = _is_light_request(request_id)
            evaluate = request_id.startswith("evaluate:")
            succeeded = job["state"] == "succeeded"
            checkpoint_source = _train_checkpoint_source(job)
            standing = receipt = validity = notice = provenance = None
            failure: ResultRemoved | Unread | None = None
            metric_names: tuple[str, ...] = ()
            if succeeded and reads_result:
                with reading:
                    found = view.job_standing(job)
                    if isinstance(found, (ResultRemoved, *UNREAD)):
                        failure = found
                    elif request_id.startswith("train:"):
                        verified_train = _verified_training_receipt(job, view)
                        if verified_train is not None:
                            standing, (receipt, metric_names) = found, verified_train
                    else:
                        standing, receipt = found, found.receipt
                        checkpoint_source = found.checkpoint_source or checkpoint_source
                    if observer is not None and standing is not None and decides:
                        published = PublishedSuccess(standing.ref, standing.success)
                        try:
                            validity = observer.inspect(
                                view, published, checkpoint_differences=_checkpoint_differences(snapshot, job["id"]),
                                exact=reads.exact,
                            )
                            notice = ResultNotice(observer, view, published)
                            provenance = standing.provenance
                        except (KeyError, OSError, ValueError) as error:
                            failure, receipt = unread(error, f"Cannot assess the committed result: {error}"), None
            completion = (job.get("outcome") or {}).get("completion") or {}
            binding_sha256 = (
                completion.get("binding_sha256")
                if receipt is not None
                and completion.get("request_id") == request_id
                and completion.get("producer_job_id") == job["id"]
                and completion.get("receipt") == receipt.model_dump(mode="json")
                else None
            )
            intact = not succeeded or (
                receipt is not None if reads_result else view.attempt_ref(job["id"]) is not None
            )
            if not intact and not reads_result:
                failure = view.removal(job["id"])
            status, reason = _job_status(job, result=intact if failure is None else failure)
            evaluated = standing is not None and receipt is not None and standing.success.evaluation_manifest is not None
            return PlanJobAttempt(
                job["id"], status, _job_phase(job),
                _job_progress(job), reason, receipt, binding_sha256,
                running_since_ms=_running_since_ms(job),
                continues=job["continues"],
                checkpoint_source=checkpoint_source,
                output_size_bytes=standing.evaluated_size if evaluated else None,
                bound_subject=_best_subject(job, view) if evaluate and not succeeded else None,
                checkpoint_attempt=_evaluation_checkpoint_attempt(job) if evaluate else None,
                light_success=standing.success if light and standing is not None else None,
                validity=validity, notice=notice, provenance=provenance,
                metric_names=metric_names if receipt is not None else (),
                metric_problem=(job.get("progress") or {}).get("metric_problem"),
                request_id=request_id, revision=job["data"].get("revision"),
                target=attempt_target(job["data"].get("target")),
                guard=_guard_violation(job),
                trash=failure if isinstance(failure, ObjectInTrash) else None,
                evidence=standing.evidence if light and standing is not None else None,
                detail=ResultDetail(view, standing.ref) if evaluated else None,
                shown=ShownResult(job["id"], partial(project, job, True, True)) if succeeded and intact and (
                    job["id"] in previous or not reads_result and decides and request_id.startswith("train:")
                ) else None,
            )

        for job, known in shown:
            attempt = project(job, job["id"] in read, job["request"] in asked)
            attempts.setdefault(job["request"], []).append(attempt)
            for address in known:
                addressed_attempts.setdefault(address, []).append(attempt)

        def current_attempt(request: RequestId) -> None:
            """Add the request's current result to its history when no attempt the Host listed holds it. Every asked
            request has a history, empty for none, so that it replaces an earlier read's when joined to it."""
            history = attempts.setdefault(request, [])
            ref = view.authored_ref(request)
            if ref is None:
                history[:] = [row for row in history if row.status is not JobStatus.SUCCEEDED]
                return
            if any(
                row.successful_receipt is not None and view.attempt_ref(row.job_id) == ref
                for row in history
            ):
                return
            with reading:
                current = _retained_plan_attempt(view, request, ref, observer, exact=reads.exact)
            if current is None:
                history[:] = [row for row in history if row.status not in {JobStatus.SUCCEEDED, JobStatus.CORRUPT}]
                return
            if any(row.job_id == current.job_id for row in history):
                current = replace(current, host_job=True)
            history[:] = [
                row for row in history if row.job_id != current.job_id or row.status in _ACTIVE_PLAN_STATUSES
            ]
            history.append(current)

        for request in asked:
            with view.status_of(request):
                current_attempt(request)
        return PlanJobAttempts(
            MappingProxyType({request: tuple(rows) for request, rows in attempts.items()}),
            host_answered,
            frozenset(catalogs),
            MappingProxyType(catalogs),
            finished_checkpoints=MappingProxyType({
                request: tuple(coordinates)
                for request, coordinates in snapshot.get("finished_checkpoints", {}).items()
            }),
            retained_checkpoints=MappingProxyType({
                request: tuple(coordinates)
                for request, coordinates in snapshot.get("retained_checkpoints", {}).items()
            }),
            by_address=MappingProxyType({address: tuple(rows) for address, rows in addressed_attempts.items()}),
            held=MappingProxyType(snapshot["held"]["requests"] if "held" in snapshot else {}),
        )


def _results_read(
    view: ResultView, shown: Sequence[tuple[dict[str, Any], set[str]]], asked: Collection[RequestId],
) -> tuple[set[str], set[str]]:
    """The succeeded jobs whose results a read of ``asked`` reads, and the previous results of its addresses: each
    job's that holds its request's authored receipt is read, and at each address the latest such job of a request not
    asked is that address's previous result. A previous Evaluate result is known from the index, as a status needs
    only that it exists; the others are read, since a status reads what changed. A result an authored receipt has
    superseded is known from the index, and its receipt is not read."""
    read = set()
    previous: set[str] = set()
    addresses: set[str] = set()
    for job, known in reversed(shown):
        if job["state"] != "succeeded":
            continue
        request = job["request"]
        ref = view.attempt_ref(job["id"])
        if ref is None or ref != view.authored_ref(request):
            continue
        if request in asked:
            read.add(job["id"])
        elif fresh := known - addresses:
            addresses |= fresh
            previous.add(job["id"])
            if not request.startswith("evaluate:"):
                read.add(job["id"])
    return read, previous


def _checkpoint_differences(snapshot: JobsEvidence, attempt: str) -> tuple[InputDifference, ...]:
    difference = snapshot.get("checkpoint_differences", {}).get(attempt)
    return (InputDifference.model_validate(difference),) if difference is not None else ()


class JobService(PlanJobReader):
    """Bind authored requests to immutable worker launches over the durable host."""

    def __init__(
        self,
        host: HostClient,
        registries: ApplicationRegistryBundle,
        *,
        live_validation_qualifications: Sequence[ValidationQualification] = (),
        targets: TargetRegistry | None = None,
        automatic_run: AutomaticRun = DEFAULT_AUTOMATIC_RUN,
        quick_duration: timedelta = QUICK_RECEIPT_DURATION,
        long_duration: timedelta = LONG_RECEIPT_DURATION,
        runtime: WorkerRuntime | None = None,
    ) -> None:
        """``runtime`` is what workers run in; by default this process's own environment."""
        super().__init__(host, components=registries.components, registries=registries)
        self._automatic_run = automatic_run
        self._quick_duration = quick_duration
        self._long_duration = long_duration
        self.registries = registries
        self.targets = targets if targets is not None else TargetRegistry()
        self._live_validation_qualifications = {
            (entry.train_request, entry.evaluate_request): entry for entry in live_validation_qualifications
        }
        runtime = runtime if runtime is not None else WorkerRuntime.running()
        base_worker = Launch(
            argv=(str(runtime.interpreter),),
            env={
                key: os.environ[key]
                for key in sorted(FORWARDED_KEYS)
                if key in os.environ
            },
            cwd=str(Path.cwd()),
            environment_root=str(runtime.environment_root) if runtime.environment_root is not None else None,
            preload=("jax",),
        )
        self._training_worker = replace(
            base_worker,
            warm_entrypoint=TRAINING_ENTRYPOINT,
            preload=(*base_worker.preload, "feedbax.host.training_prewarm"),
        )
        self._evaluation_worker = replace(
            base_worker,
            env=base_worker.env | {
                "JAX_PLATFORMS": ROLLOUT_JAX_BACKEND,
                "JAX_ENABLE_X64": str(int(ROLLOUT_JAX_ENABLE_X64)),
            },
            warm_entrypoint=EVALUATE_ENTRYPOINT,
            preload=(*base_worker.preload, "feedbax.application.composition"),
        )
        self._light_worker = Launch(
            argv=(base_worker.argv[0],), cwd=base_worker.cwd, environment_root=base_worker.environment_root,
            warm_entrypoint=LIGHT_ENTRYPOINT,
        )
        self._launch_lock = Lock()
        self._accepting = True

    def execution_targets(self, kinds: Sequence[RequestKind] = ()) -> ExecutionTargets:
        return self.targets.catalog(kinds=kinds, session_submission=False)

    def admit_plan(
        self,
        folders: SavedProjectPlans,
        reviewed: SettledProjectPlan,
        *,
        run_keys: Sequence[RunKey],
        token: str,
        demanded: tuple[int, ...] = (),
        actor: StudioSubmissionActor = StudioSubmissionActor(client="studio"),
        again: Collection[RunKey | ElementKey] = (),
        viewed: Mapping[RunKey, Collection[str]] = MappingProxyType({}),
        placement: AttemptTarget = LOCAL_TARGET,
        automatic: bool = False,
        expanded: PlanRunAdmission | None = None,
        until: int | None = None,
        side_run: SideRunAdmission | None = None,
        steps: Collection[StepAt] | None = None,
        status: Callable[[str], None] = lambda text: None,
    ) -> StudioJobSubmission:
        """Admit selected rows from a server-issued saved Plan; each Train attempt stops at update ``until``. A row
        with a current result is reused, except the rows and Analyze elements ``again``, which execute. An Evaluate run
        that starts makes the outputs ``viewed`` names of it, for a window, as it makes those its readers read: not kept
        where its step does not keep them. ``status`` hears what the admission waits for, as it starts waiting.

        With ``steps``, ``reviewed`` is compiled for those steps and the steps they read, which hold every selected row.
        A Train that may launch also waits for the steps that read it and what those read, whose fixed updates its
        demand holds; the plan under the lock is compiled for the same steps.

        With ``side_run``, ``reviewed`` is the plan of its edit, compiled again under the lock, and its row is admitted
        at its own address, beside the rows.
        """
        selected = {
            side_run.address if side_run is not None and key == side_run.row
            else plan_run_key(key.variant, key.step, key.row): key
            for key in run_keys
        }
        if not selected or not token:
            raise JobConflict("Plan admission requires selected runs and a submission token.")
        project = reviewed.project_id
        selected_steps = {(key.variant, key.step) for key in selected.values()}
        before = {run.key: run for run in reviewed.plan.runs_of(selected_steps)}
        kinds = {before[key].kind for key in selected.values() if key in before}
        evaluate = "evaluate" in kinds
        train = "train" in kinds
        refused = expanded.refused if expanded is not None else {}
        targets = expanded.targets if expanded is not None else run_keys
        directly_selected = _selected_requests(reviewed.plan, set(targets) - refused.keys())
        again_requests = frozenset(_selected_requests(reviewed.plan, {key for key in again if _run_of(key) not in refused}))
        light = _planned_light_runs(reviewed.plan, selected.values(), follow_upstream=expanded is None)
        light = {key: node for key, node in light.items() if _run_of(key) not in refused}
        light_rows = {key.run for key in light if isinstance(key, ElementKey)}
        command = _saved_plan_command(
            "canonical_train" if train or not evaluate else "canonical_evaluate",
            reviewed.revision, reviewed.semantic_root, str(reviewed.store_path), {
                name: before[key].request_id if key in before else None
                for name, key in selected.items() if key not in light_rows and key not in light
            } | {plan_attempt_key(key): node.request_id for key, node in light.items()},
            until,
        )
        if again:
            command["again"] = sorted(plan_attempt_key(key) for key in again)
        if viewed:
            command["viewed"] = {plan_attempt_key(key): sorted(names) for key, names in viewed.items()}
        if automatic:
            command["automatic"] = True
        if expanded is not None and (tuple(targets) != tuple(run_keys) or expanded.confirmed):
            command["targets"] = [plan_attempt_key(key) for key in targets]
            command["confirmed"] = sorted(plan_attempt_key(key) for key in expanded.confirmed)
        if expanded is not None and set(expanded.named) != set(targets):
            command["named"] = sorted(plan_attempt_key(key) for key in expanded.named)
        if light:
            command["selected_runs"] = list(selected)
        if demanded:
            if evaluate and not train:
                raise JobConflict("/inputs/subject/checkpoint: a demand of updates belongs to Train.")
            demanded = finite_coordinates(demanded)
            command["demanded"] = list(demanded)
        previous = self._retry(token, project=project, continues=None, command=command, placement=placement)
        phases.mark("earlier submission")
        if previous:
            return previous
        if expanded is not None and expanded.to_confirm:
            raise runs_unconfirmed(expanded.to_confirm)
        launched = {
            (key.variant, key.step) for key in selected.values()
            if key in before and before[key].kind == "train" and key not in refused
            and (expanded is None or key in expanded.named or key in expanded.confirmed)
        }
        if steps is not None and side_run is None and launched:
            waited = admission_steps(reviewed.plan, steps, launched)
            if waited != frozenset(steps):
                added = {name for _, name in waited} - {name for _, name in steps}
                if added:
                    trains = listed(sorted({name for _, name in launched}))
                    status(f"Compiling the {counted(len(added), 'step')} that read{'s' * (len(added) == 1)} {trains}")
                reviewed = folders.read_plan(project, revision=reviewed.revision, steps=waited)
                before = {run.key: run for run in reviewed.plan.runs_of(selected_steps)}
                phases.mark("readers compile", steps=len(waited))
            steps = waited

        names_by_key = {key: name for name, key in selected.items()}
        status(f"Admitting {counted(len(set(selected.values()) - refused.keys()), 'run')}")

        def decide() -> _Decision:
            current = (
                folders.admission_plan(project, steps=steps) if side_run is None
                else folders.admission_plan(project, side_run.edit)
            )
            phases.mark("admission compile")
            items: dict[str, AdmissionItem | _Candidate] = {
                plan_attempt_key(key): _rejected(plan_attempt_key(key), reason) for key, reason in refused.items()
            }
            runs = {}
            checkpoints = {}
            synthesized: dict[str, tuple[RunKey | None, RequestId]] = {}
            datasets: dict[str, tuple[tuple[RunKey | ElementKey | None, RequestId], ...]] = {}
            known_facts: dict[RequestId, HostFacts] = {}
            if current.store_path != reviewed.store_path:
                raise JobConflict("The saved project's store changed since the reviewed Plan.")
            after = {run.key: run for run in current.plan.runs_of(selected_steps)}
            view = ResultView(current.store_path)
            store = view.store
            deferred: dict[str, _DeferredPin] = {}
            build = SharedBuild(store, current.plan.documents, planned=True)
            heavy_selection = {
                name: key for name, key in selected.items()
                if key not in refused and key not in light_rows and key not in light
            }

            def train_facts(request: RequestId) -> HostFacts:
                if request not in known_facts:
                    known_facts[request] = HostFacts.from_json(self.host.output_facts(
                        project=project, manifest_root=str(current.store_path), requests=(request,),
                    ))
                return known_facts[request]

            current_nodes = (
                _planned_light_runs(current.plan, selected.values(), follow_upstream=expanded is None) if light else {}
            )
            demand = _reader_demand(current_nodes.values())
            for name, key in heavy_selection.items():
                old, run = before.get(key), after.get(key)
                if (problem := _row_problem(current.plan, key)) is not None:
                    items[name] = _rejected(name, f"cannot_run {problem.path}: {problem.detail}")
                    continue
                if old is not None and old.kind == "evaluate":
                    if run is None:
                        items[name] = _rejected(name, "/runs: the reviewed Evaluate row is no longer runnable.")
                        continue
                    if old.request_id != run.request_id:
                        path = _changed_request_path(
                            reviewed.plan, old.request_id, current.plan, run.request_id,
                        )
                        items[name] = _rejected(name, f"The selected Evaluate request changed at {path}.")
                        continue
                    data = _plan_run_data(name, current.plan, run)
                    planned = run.inputs["subject"]
                    checkpoint = planned.member.reference
                    terminal = planned.terminal
                    reviewed_terminal = old.inputs["subject"].terminal
                    if reviewed_terminal is not None and reviewed_terminal != terminal:
                        items[name] = _rejected(name, "cannot_run /inputs/subject: the reviewed terminal Train receipt changed")
                        continue
                    held = None
                    waits = None
                    read = checkpoint_read(checkpoint) if terminal is None else None
                    if read is not None and planned.producer not in names_by_key:
                        try:
                            facts = train_facts(read.producer)
                            results = resolve(read, view, facts)
                            pin = checkpoint_pin(read, results, view, gaps=series_gaps(checkpoint), host=facts)
                        except (ValueError, KeyError, OSError) as error:
                            items[name] = _rejected(name, f"cannot_run /inputs/subject: {_refuse_trash(error)}")
                            continue
                        match pin:
                            case TerminalTrainSubject():
                                terminal = pin
                            case HeldTrainSubject():
                                held = pin
                            case Pending():
                                waits = pin.job
                            case UpdateNotSaved() | ProducerHasNoResult() if can_still_publish(
                                read, results, view, facts, gaps=series_gaps(checkpoint),
                            ):
                                waits = facts.jobs[read.producer].id if read.producer in facts.jobs else facts.attempts[read.producer]
                            case _:
                                items[name] = _rejected(name, f"cannot_run /inputs/subject: {pin.text()}")
                                continue
                    candidate = _Candidate(
                        name, uuid4().hex, run.request_id, data,
                        partial(self._evaluation_job, project, current.plan, run, build),
                        terminal=terminal, held=held, sizes=run.kept_size.fields if run.kept_size is not None else {},
                        produces=_demanded_outputs(run.produces, {*demand.get(key, ()), *viewed.get(key, ())}),
                        read=frozenset(demand.get(key, ())), viewed=frozenset(viewed.get(key, ())),
                        last_checkpoint=checkpoint.request_id if isinstance(checkpoint, ProductRef)
                        and isinstance(checkpoint.select, LastMember) else None,
                        edges=(Edge(waits, authenticated_completion=True),) if waits is not None else (),
                    )
                    if read is not None and planned.producer in names_by_key:
                        deferred[candidate.id] = _DeferredPin("subject", read, series_gaps(checkpoint))
                    if is_synthesized_model_product(checkpoint):
                        synthesized[name] = planned.producer, checkpoint.request_id
                    elif isinstance(checkpoint, BestRank):
                        checkpoints[name] = tuple(
                            (key, candidate.reference.request_id)
                            for key, candidate in zip(planned.candidates, checkpoint.candidates, strict=True)
                        )
                    elif read is not None and planned.producer in names_by_key:
                        checkpoints[name] = ((planned.producer, checkpoint.request_id),)
                    runs[name] = data | {"request_id": run.request_id}
                    items[name] = candidate
                    continue
                if old is None or old.kind != "train":
                    items[name] = _rejected(name, "The reviewed row has no runnable saved request.")
                    continue
                if run is None:
                    items[name] = _rejected(name, "The reviewed Train row is no longer runnable.")
                    continue
                if old.request_id != run.request_id:
                    path = _changed_request_path(reviewed.plan, old.request_id, current.plan, run.request_id)
                    items[name] = _rejected(name, f"The selected Train request changed at {path}.")
                    continue
                requested = _planned_demand(current.plan, run.request_id)
                if requested != _planned_demand(reviewed.plan, old.request_id):
                    items[name] = _rejected(name, "/demanded: the reviewed publication demand changed.")
                    continue
                data = _plan_run_data(name, current.plan, run)
                predecessor = run.inputs.get("checkpoint")
                reference = predecessor.member.reference if predecessor is not None else None
                checkpoint = (
                    reference if isinstance(reference, ProductRef) and reference.role == "checkpoint"
                    and reference.request_id.startswith("train:") and isinstance(reference.select, LastMember)
                    else None
                )
                candidate = _Candidate(
                    name, uuid4().hex, run.request_id, data, partial(
                        self._train_job, project, current.plan, run, build, guards=current.plan.steps[key.variant, key.step].guards,
                        until=until, demanded=demanded, requested=requested,
                    ),
                    checkpoint=checkpoint,
                )
                dataset_inputs = {
                    role: binding for role, binding in run.inputs.items()
                    if role != "checkpoint" and isinstance(binding.member.reference, ProductRef)
                }
                if dataset_inputs:
                    datasets[name] = tuple(
                        (binding.element or binding.producer, binding.member.reference.request_id)
                        for binding in dataset_inputs.values()
                    )
                if checkpoint is not None:
                    assert predecessor is not None
                    if predecessor.producer in names_by_key:
                        checkpoints[name] = ((predecessor.producer, checkpoint.request_id),)
                    else:
                        read = Read(checkpoint.request_id, "checkpoint", Last())
                        try:
                            facts = train_facts(read.producer)
                            results = resolve(read, view, facts)
                            pin = checkpoint_pin(read, results, view)
                            match pin:
                                case TerminalTrainSubject():
                                    candidate = replace(candidate, start=store_train_start(view, pin, checkpoint))
                                case Pending():
                                    candidate = replace(candidate, edges=(Edge(pin.job, authenticated_completion=True),))
                                case UpdateNotSaved() | ProducerHasNoResult() if can_still_publish(read, results, view, facts):
                                    waits = facts.jobs[read.producer].id if read.producer in facts.jobs else facts.attempts[read.producer]
                                    candidate = replace(candidate, edges=(Edge(waits, authenticated_completion=True),))
                                case _:
                                    items[name] = _rejected(name, f"cannot_run /inputs/checkpoint: {pin.text()}")
                                    continue
                        except (ValueError, KeyError, OSError) as error:
                            items[name] = _rejected(name, f"cannot_run /inputs/checkpoint: {_refuse_trash(error)}")
                            continue
                runs[name] = data | {"request_id": run.request_id}
                items[name] = candidate
            order = list(heavy_selection)
            if checkpoints:
                order = [
                    names_by_key[run.key] for run in current.plan.runs_of(selected_steps)
                    if names_by_key.get(run.key) in items
                ]
                order.extend(name for name, key in heavy_selection.items() if key not in after)
                for name in order:
                    if name not in checkpoints:
                        continue
                    anchors: dict[RequestId, str | None] = {}
                    refusal = None
                    for producer, request_id in checkpoints[name]:
                        if request_id in anchors:
                            continue
                        if producer in names_by_key:
                            source = items[names_by_key[producer]]
                            anchors[request_id] = source.id if isinstance(source, _Candidate) else None
                            refusal = refusal or (None if anchors[request_id] is not None else EVALUATION_SUBJECT_REQUIRED)
                            continue
                        read = Read(request_id, "checkpoint", Last())
                        try:
                            facts = train_facts(request_id)
                            results = resolve(read, view, facts)
                            pin = checkpoint_pin(read, results, view)
                        except (ValueError, KeyError, OSError) as error:
                            refusal = refusal or _refuse_trash(error)
                            continue
                        match pin:
                            case TerminalTrainSubject():
                                pass
                            case Pending():
                                anchors[request_id] = pin.job
                            case UpdateNotSaved() | ProducerHasNoResult() if can_still_publish(read, results, view, facts):
                                anchors[request_id] = (
                                    facts.jobs[request_id].id if request_id in facts.jobs else facts.attempts[request_id]
                                )
                            case _:
                                refusal = refusal or pin.text()
                    candidate = items[name]
                    assert isinstance(candidate, _Candidate)
                    if refusal is not None:
                        items[name] = _rejected(
                            name,
                            f"cannot_run /inputs/subject: {refusal}"
                            if candidate.request.startswith("evaluate:") else
                            "/inputs/checkpoint: select an unambiguous admitted Train predecessor",
                        )
                        runs.pop(name)
                    else:
                        items[name] = replace(candidate, edges=tuple(
                            Edge(anchor, authenticated_completion=True) for anchor in anchors.values()
                            if anchor is not None
                        ))
            if light:
                for key, old in light.items():
                    name = plan_attempt_key(key)
                    order.append(name)
                    node = current_nodes.get(key)
                    if node is None:
                        items[name] = _rejected(name, "The reviewed request is no longer runnable.")
                        continue
                    if old.request_id != node.request_id:
                        path = _changed_request_path(reviewed.plan, old.request_id, current.plan, node.request_id)
                        items[name] = _rejected(name, f"The selected request changed at {path}.")
                        continue
                    row = current.plan.row(_run_of(key))
                    assert row is not None
                    if (problem := _row_problem(current.plan, row.key)) is not None:
                        items[name] = _rejected(name, f"cannot_run {problem.path}: {problem.detail}")
                        continue
                    try:
                        candidate = self._light_candidate(project, current.plan, view, build, row, node, items)
                    except (ValueError, KeyError) as error:
                        items[name] = _rejected(name, f"cannot_run {error}")
                        continue
                    items[name] = candidate
                    runs[name] = candidate.data | {"request_id": node.request_id}
            synthesis_predecessors = set()
            for name, sources in datasets.items():
                if name not in runs:
                    continue
                edges = []
                pinned = {}
                for producer, request in sources:
                    candidate_name = plan_attempt_key(producer) if producer is not None else None
                    source = items.get(candidate_name) if candidate_name is not None else None
                    anchor = self._product_anchor(project, view, request, source)
                    if anchor is not None:
                        edges.append(Edge(anchor))
                        if source is not None:
                            synthesis_predecessors.add(candidate_name)
                    elif source is None and (receipt := _committed_receipt(view, request)) is not None:
                        pinned[request] = receipt
                    else:
                        break
                candidate = items[name]
                assert isinstance(candidate, _Candidate)
                if len(edges) + len(pinned) < len(sources):
                    items[name] = _rejected(name, "cannot_run /inputs: run the steps this Train reads first.")
                    runs.pop(name)
                else:
                    items[name] = replace(
                        candidate, edges=(*candidate.edges, *edges), dataset_receipts={**candidate.dataset_receipts, **pinned},
                    )
            for name, (producer, request) in synthesized.items():
                candidate_name = plan_attempt_key(producer) if producer is not None else None
                source = items.get(candidate_name) if candidate_name is not None else None
                anchor = self._product_anchor(project, view, request, source, include_success=False)
                candidate = items[name]
                assert isinstance(candidate, _Candidate)
                if anchor is not None:
                    items[name] = replace(candidate, edges=(Edge(anchor),), synthesized=producer)
                    if source is not None:
                        synthesis_predecessors.add(candidate_name)
                elif source is None and producer is not None and (receipt := _committed_receipt(view, request)) is not None:
                    items[name] = replace(candidate, retained={request: receipt}, synthesized=producer)
                else:
                    items[name] = _rejected(name, "cannot_run /inputs/subject: run the selected Synthesize first.")
                    runs.pop(name)
            if synthesis_predecessors:
                order.sort(key=lambda name: name not in synthesis_predecessors)
            if expanded is not None:
                ranks = {name: index for index, name in enumerate(selected)}
                ranks.update({plan_attempt_key(key): ranks[plan_attempt_key(_run_of(key))] for key in light})
                order.extend(plan_attempt_key(key) for key in refused)
                order.sort(key=ranks.__getitem__)
            record = {
                "project": project, "continues": None, "runs": runs, "command": command,
                "actor": actor.model_dump(mode="json"),
                "target": placement.model_dump(mode="json"),
            }
            candidates: list[AdmissionItem | _Candidate] = []
            for name in order:
                item = items[name]
                if isinstance(item, _Candidate):
                    side = {"side_run": side_run.record} if side_run is not None and name == side_run.address else {}
                    item = replace(
                        item, data=item.data | {"revision": current.revision} | side,
                        again=item.request in again_requests, project_root=current.project_root,
                    )
                candidates.append(item)
            phases.mark("items", items=len(candidates))
            return _Decision(
                current, candidates, record, build, deferred,
                reuse=bool(light) or expanded is not None
                or not all(item.again for item in candidates if isinstance(item, _Candidate)),
                unconfirmed={
                    name: _run_of(key) for name, key in (
                        *heavy_selection.items(), *((plan_attempt_key(key), key) for key in light),
                    )
                    if _run_of(key) not in expanded.named and _run_of(key) not in expanded.confirmed
                } if expanded is not None else None,
            )

        admitted = self._admit_decided(
            token, folders, decide, again=again_requests, automatic=automatic, directly_selected=directly_selected,
        )
        return self._submission_for_action(
            admitted, project=project, continues=None, command=command, placement=placement,
        )

    def _product_anchor(
        self, project: str, view: ResultView, request: RequestId, candidate: AdmissionItem | _Candidate | None,
        *, include_success: bool = True,
    ) -> str | None:
        store = view.store
        if candidate is not None:
            return candidate.id if isinstance(candidate, _Candidate) and candidate.request == request else None
        store_id = store.read_store_id()
        anchors = self.host.jobs_snapshot(project=project, request=request, live_store_id=store_id)["jobs"]
        return next((job["id"] for job in reversed(anchors) if (
            (job["data"].get("manifest_root") == str(store.root) or (
                store_id is not None and job.get("store_id") == store_id and job["state"] in _LIVE_STATES
            ))
            and (job["state"] in _LIVE_STATES | {"not_chosen"} or (
                include_success and job["state"] == "succeeded" and _result_intact(view, job) is True
            ))
        )), None)

    def _light_candidate(
        self, project: str, plan: ProjectPlan, view: ResultView, build: SharedBuild,
        row: PlannedRow, node: PlannedRun | PlannedElement, items: Mapping[str, AdmissionItem | _Candidate],
    ) -> _Candidate:
        if isinstance(row, PlannedRun) and (problem := row.admission_problem) is not None:
            raise ValueError(f"{problem.path}: {problem.detail}")
        job_id = uuid4().hex
        parents = {}
        excluded = {}
        retained = {}
        reads: list[Read] = []
        checkpoints: tuple[BoundMember, ...] = ()
        closure = None
        awaited = None
        for role, bindings in planned_input_groups(node).items():
            for binding in bindings:
                reference = binding.member.reference
                if not isinstance(reference, ProductRef):
                    continue
                source = binding.element or binding.producer
                candidate = items.get(plan_attempt_key(source)) if source is not None else None
                if reference.role == "checkpoint" and isinstance(reference.select, (BatchMember, UpdateSeriesMember)):
                    series = isinstance(reference.select, UpdateSeriesMember)
                    read = _CheckpointRead(role, binding.member.key, reference.request_id, (
                        reference.select.updates if isinstance(reference.select, UpdateSeriesMember)
                        else (reference.select.batch,)
                    ), series)
                    if candidate is not None:
                        anchor = self._product_anchor(project, view, reference.request_id, candidate, include_success=False)
                        if anchor is None:
                            raise ValueError(f"/inputs/{role}: no admitted exact producer for {reference.request_id}.")
                        parents.setdefault(reference.request_id, Edge(anchor, authenticated_completion=True))
                        awaited = read
                        continue
                    bound = self._resolve_checkpoints(project, view, read)
                    if isinstance(bound, Edge):
                        parents.setdefault(reference.request_id, bound)
                    else:
                        checkpoints, closure = bound
                    continue
                anchor = self._product_anchor(project, view, reference.request_id, candidate, include_success=False)
                if anchor is None:
                    if candidate is None and (ref := view.authored_ref(reference.request_id)) is not None:
                        retained[reference.request_id] = ref
                        if binding.items:
                            reads.append(Read(reference.request_id, reference.role, Names(binding.items)))
                        continue
                    absent = excluded.get(reference.request_id)
                    if absent is None:
                        absent = self._planned_metric_exclusion(plan, view, build, reference.request_id)
                    if absent is None:
                        raise ValueError(f"/inputs/{role}: no admitted exact producer for {reference.request_id}.")
                    excluded[reference.request_id] = absent
                    continue
                parents.setdefault(reference.request_id, Edge(anchor))

        name = plan_attempt_key(node.key)
        data = _plan_run_data(name, plan, row)
        if isinstance(node, PlannedElement):
            data["label"] = run_label(plan, row, node)
        return _Candidate(
            name, job_id, node.request_id, data, partial(self._light_job, project, plan, build, node),
            edges=tuple(parents.values()), excluded=excluded, retained=retained, reads=tuple(reads), checkpoints=checkpoints,
            closure=closure, awaited=awaited, keep=node.keep if isinstance(node, PlannedElement) else True,
        )

    def _resolve_checkpoints(
        self, project: str, view: ResultView, read: _CheckpointRead,
    ) -> tuple[tuple[BoundMember, ...], EvaluationClosure | None] | Edge:
        """The checkpoints ``read`` names, bound from the Store with the closure of a series' gaps, or the edge to the
        job that will publish one; a ``ValueError`` states the input's refusal."""
        facts = HostFacts.from_json(self.host.output_facts(
            project=project, manifest_root=str(view.store.root), requests=(read.request,),
        ))
        resolved = Read(read.request, "checkpoint", Updates(read.updates))
        bound = checkpoint_members(
            resolved, resolve(resolved, view, facts), read.key, view, facts, series=read.series,
        )
        if isinstance(bound, Pending):
            return Edge(bound.job, authenticated_completion=True)
        if isinstance(bound, Refusal):
            raise ValueError(f"/inputs/{read.role}: {bound.text()}")
        return bound

    def _light_job(
        self, project: str, plan: ProjectPlan, build: SharedBuild, node: PlannedRun | PlannedElement,
        candidate: _Candidate,
    ) -> Job:
        from feedbax.host.light_jobs import AdmittedDeclaration, LightDelivery, light_outputs, validate_light_request

        raw = plan.requests[node.request_id]
        try:
            decoded, _ = build.request(node.request_id, raw)
            role, operation = validate_light_request(
                decoded, registry=self.registries, read_document=build.document_input,
            )
        except (ValueError, KeyError) as error:
            raise _CannotStart(f"cannot_run {error}") from error
        build.store_document_inputs(decoded.inputs)
        for excluded in candidate.excluded.values():
            build.store_request(excluded.request.id, plan.requests[excluded.request.id])
        store = build.store
        payload = LightDelivery(
            input_names=dict(node.input_names) if isinstance(node, PlannedElement) else {},
            project_id=project, manifest_root=Path(store.root),
            request=build.store_request(node.request_id, raw),
            excluded=dict(candidate.excluded), retained=dict(candidate.retained), checkpoints=candidate.checkpoints,
            closure=candidate.closure,
            declaration=AdmittedDeclaration.of(operation) if operation is not None else None,
            items=_read_items(node),
            produces={
                name: (Custody.KEPT if candidate.keep or name != role else Custody.NOT_KEPT).stored
                for name in light_outputs(role, operation.value.definition if operation is not None else None)
            },
        )
        profile = self._light_worker
        slot = "light"
        if operation is not None:
            definition = operation.value.definition
            if (numerical := definition.numerical) is not None:
                profile = replace(profile, env=numerical.environment(), preload=("jax",))
                slot = "compute"
        launch = replace(profile, payload=payload.model_dump(mode="json"))
        return Job(
            id=candidate.id, project=project, request=node.request_id, launch=launch, slot=slot,
            data={"manifest_root": str(store.root), "runtime": launch.argv[0]},
        )

    @staticmethod
    def _planned_metric_exclusion(
        plan: ProjectPlan, view: ResultView, build: SharedBuild, request_id: RequestId,
    ) -> ExcludedProduct | None:
        """A settled false condition supplies evidence without an Evaluate attempt."""
        from feedbax.contracts.run_rule import metric_condition_holds

        raw = plan.requests.get(request_id)
        if raw is None or not request_id.startswith(("train:", "evaluate:")):
            return None
        decoded, _ = build.request(request_id, raw)
        conditions = [
            member.reference for members in decoded.inputs.values() for member in members
            if isinstance(member.reference, ConditionalProduct)
        ]
        if len(conditions) != 1:
            return None
        (condition,) = conditions
        if (ref := view.authored_ref(condition.request_id)) is None:
            return None
        held = view.standing(condition.request_id, ref)
        if isinstance(held, ObjectInTrash):
            raise Refused(held)
        if isinstance(held, str):
            raise ValueError(held)
        if metric_condition_holds(condition.conditions, view.final_train_metrics(ref, condition.request_id)):
            return None
        return ExcludedProduct(request=build.request_object(request_id, raw), cause=MetricExclusion(train=ref))

    def _evaluation_job(
        self, project: str, plan: ProjectPlan, run: PlannedRun, build: SharedBuild,
        candidate: _Candidate,
    ) -> Job:
        """The job of an Evaluate row that starts; raises `_CannotStart`."""
        from feedbax.contracts.rollout import CannotRun
        from feedbax.persistence.canonical_evaluate import (
            BoundEvaluationJobInput, EvaluationRequestBinding, SynthesizedSubjectBinding,
        )

        raw = plan.requests[run.request_id]
        try:
            decoded, _ = build.request(run.request_id, raw)
            params, subject = self.evaluation_parameters(plan, decoded)
            if run.inputs["subject"].member.reference != subject:
                raise ValueError("The saved Plan disagrees with the encoded Evaluate subject.")
        except (ValueError, KeyError, CannotRun) as error:
            raise _CannotStart(f"cannot_run {error}") from error
        store = build.store
        build.store_document_inputs(decoded.inputs)
        payload = BoundEvaluationJobInput(
            project_id=project,
            request_id=run.request_id,
            manifest_root=store.root,
            produces=dict(candidate.produces),
            canonical_request=EvaluationRequestBinding(
                request=build.imports.add(raw),
                checkpoint=subject if not isinstance(subject, ContentRef) and not is_synthesized_model_product(subject) else None,
                model=subject if is_synthesized_model_product(subject) else None,
                initial_model=subject if isinstance(subject, ContentRef) else None,
                terminal=candidate.terminal,
                held=candidate.held,
                synthesized=SynthesizedSubjectBinding(
                    receipt=candidate.retained[subject.request_id],
                    key=ModelProductKey(variant=key.variant, step=key.step, row=key.row),
                ) if (key := candidate.synthesized) is not None and subject.request_id in candidate.retained else None,
            ),
        )
        launch = replace(self._evaluation_worker, payload=payload.model_dump(mode="json", by_alias=True))
        data: dict[str, Any] = {"manifest_root": str(store.root), "runtime": launch.argv[0]}
        if (
            isinstance(subject, ProductRef) and not isinstance(subject, ConditionalProduct)
            and isinstance(subject.select, UpdateSeriesMember) and not params.variation
        ):
            qualification = self._live_validation_qualifications.get((subject.request_id, run.request_id))
            if qualification is not None:
                data["validation_qualification"] = qualification.model_dump(mode="json")
        return Job(id=candidate.id, project=project, request=run.request_id, launch=launch, data=data)

    def _train_job(
        self, project: str, plan: ProjectPlan, run: PlannedRun, build: SharedBuild,
        candidate: _Candidate, *, guards: Sequence[Guard], until: int | None, demanded: tuple[int, ...],
        requested: Collection[int] | None,
    ) -> Job:
        """The job of a Train row that starts; raises `_CannotStart`."""
        try:
            spec, binding = bind_canonical_train(
                run.request_id, plan.requests[run.request_id], build, registries=self.registries,
            )
        except (ValueError, KeyError) as error:
            raise _CannotStart(diagnostic_detail(error)) from error
        if binding.checkpoint != candidate.checkpoint:
            raise ValueError("The saved Plan disagrees with the encoded checkpoint input.")
        attempt = self._train_attempt(spec, guards, until)
        if isinstance(attempt, str):
            raise _CannotStart(attempt)
        if requested:
            try:
                demanded = finite_coordinates(tuple(sorted(set(demanded) | set(requested))))
            except ValueError as error:
                raise _CannotStart(f"/demanded: {error}") from error
        binding = binding.model_copy(update={
            "start": candidate.start, "dataset_receipts": dict(candidate.dataset_receipts),
            "dataset_items": {role: items for role, named in _read_items(run).items() for items in named.values()},
        })
        item = self._training_item(
            project, run.request_id, {"run_key": candidate.run_key}, build.store.root,
            canonical_request=binding, demanded=demanded, attempt=attempt,
        )
        assert item.job is not None
        return replace(item.job, id=candidate.id)

    def read_train_metric_history(
        self, *, store: Path, job_id: str, intervals: int,
    ) -> TrainMetricIntervalHistory:
        """Read the retained metric product of one successful Train attempt."""
        from feedbax.contracts.effective_success import read_success_request
        from feedbax.persistence.effective_success import SuccessView
        from feedbax.persistence.train_metric_intervals import metric_interval_history
        from feedbax.persistence.train_job import attempt_start
        from feedbax.persistence.train_metrics import read_metric_prefix, train_metrics_ref

        try:
            provider = ImmutableArtifactBlobProvider(store)
            view = SuccessView(provider)
            ref = view.attempt_ref(job_id)
            if ref is None:
                raise job_missing(job_id)
            receipt = view.read_receipt(ref)
            if receipt.attempt != job_id or not receipt.request.id.startswith("train:") or not receipt.products.get("metrics"):
                raise job_missing(job_id)
            if receipt.continuation is None:
                raise ValueError("The exact Train receipt has no final update coordinate")
            clock = receipt.continuation.clock
            history = read_metric_prefix(
                provider, train_metrics_ref(receipt), completed=clock.completed_updates, origin=clock.segment_start,
            )
            spec = read_success_request(receipt.request, provider.get_object).spec
            if not isinstance(spec, DocumentTrainingRequestSpec):
                raise ValueError("A Train receipt names a request that is not a Train.")
            labels = self.registries.training_methods.resolve(spec.method).metric_labels(spec.trial_documents.objective)
            return metric_interval_history(
                provider, history, job_id=job_id, attempt_start=attempt_start(provider, receipt),
                intervals=intervals, labels=labels,
            )
        except (KeyError, OSError, TypeError, ValueError) as exc:
            raise JobConflict("The completed Train metric history is unreadable.") from exc

    def read_evaluation_result(self, *, store: Path, job_id: str) -> EvaluationResult:
        """Locate an authenticated Evaluate result by exact Store and attempt, for a window that shows its outputs: an
        output the Store does not keep is read under the window's hold, which the read renews."""
        return self._retained_store_evaluation(job_id, ResultView(store))

    def read_listed_evaluation_result(self, *, project: str, store: Path, job_id: str) -> EvaluationResult:
        """`read_evaluation_result` for a read that lists what the outputs hold: it renews no hold."""
        return self._retained_store_evaluation(
            job_id, ResultView(store), lambda provider, request: self._held_facts(project, store, request),
        )

    @inspect_without_recording()
    def read_saved_evaluation_result(
        self, *, plan: SettledProjectPlan, run: PlannedRun, job_id: str,
    ) -> EvaluationResult:
        """Read a current request's result or the latest readable prior result for this row."""
        view = ResultView(plan.store_path)
        if (ref := view.attempt_ref(job_id)) is not None and ref == view.authored_ref(run.request_id):
            try:
                return self._retained_store_evaluation(job_id, view)
            except JobConflict as error:
                raise job_missing(job_id) from error

        store = str(plan.store_path)
        address = plan_attempt_key(run.key)
        snapshot = self.host.jobs_snapshot(
            project=plan.project_id, start_host=False, attempt_addresses=(store, [address]),
        )
        addresses = snapshot.get("attempt_addresses", {})
        candidates = [
            job for job in snapshot["jobs"]
            if job["state"] == "succeeded" and job["request"].startswith("evaluate:")
            and job["data"].get("manifest_root") == store
        ]
        if (selected := next((job for job in candidates if job["id"] == job_id), None)) is None:
            raise job_missing(job_id)
        if selected["request"] == run.request_id:
            try:
                return self._retained_evaluation(selected, view)
            except JobConflict as error:
                raise job_missing(job_id) from error

        def is_addressed(job: dict[str, Any]) -> bool:
            return job["data"].get("run_key") == address or address in addresses.get(job["id"], ())

        if is_addressed(selected):
            for job in reversed(candidates):
                if job["request"] == run.request_id or not is_addressed(job):
                    continue
                try:
                    result = self._retained_evaluation(job, view)
                except JobConflict:
                    if job["id"] == job_id:
                        break
                    continue
                if job["id"] == job_id:
                    return result
                break
        raise job_missing(job_id)

    @inspect_without_recording()
    def read_evaluation_objective_attempt(
        self, *, project: str, store: Path, job_id: str, request_id: str,
    ) -> EvaluationResult | LiveEvaluationObservation:
        rows = self.host.jobs_snapshot(
            job_id=job_id, project=project, start_host=False, include_launch=True,
            checkpoint_objective_root=str(store),
        )["jobs"]
        if not rows:
            raise job_missing(job_id)
        (job,) = rows
        if job["request"] != request_id or job["data"].get("manifest_root") != str(store):
            raise job_missing(job_id)
        if job["state"] == "succeeded":
            return self._retained_evaluation(job, ResultView(store))
        if job.get("checkpoint_objective_error"):
            raise JobConflict("The live Evaluate checkpoint evidence could not be authenticated.")
        evidence = job.get("checkpoint_objective")
        if evidence is None:
            raise job_missing(job_id)
        return LiveEvaluationObservation.model_validate(evidence)

    def _retained_store_evaluation(
        self, job_id: str, view: ResultView,
        held: Callable[[ImmutableArtifactBlobProvider, RequestId], HeldObjects | None] | None = None,
    ) -> EvaluationResult:
        ref = view.attempt_ref(job_id)
        if ref is None:
            raise job_missing(job_id)
        try:
            success = view.read_receipt(ref)
            if success.attempt != job_id or not success.request.id.startswith("evaluate:"):
                raise job_missing(job_id)
            standing = view.standing(success.request.id, ref)
        except (OSError, TypeError, ValueError, KeyError) as error:
            raise JobConflict(f"The completed Evaluate receipt cannot be authenticated: {_refuse_trash(error)}") from error
        return _evaluation_result(view, standing, held or self._held_objects)

    def _retained_evaluation(self, job: dict[str, Any], view: ResultView) -> EvaluationResult:
        standing = view.job_standing(job)
        if isinstance(standing, ResultRemoved):
            raise job_missing(job["id"])
        return _evaluation_result(view, standing, self._held_objects)

    def hold(self, store: ImmutableArtifactBlobProvider, requests: Iterable[RequestId], *, start_host: bool = False) -> None:
        """Place or renew a viewer's hold on the outputs of ``requests`` in ``store``. With no Host running, nothing is
        held and nothing needs holding, unless ``start_host``."""
        try:
            for request in requests:
                self.host.hold_output(store.store_id, request, start_host=start_host)
        except Refused as error:
            if start_host or not host_absent(error):
                raise

    def _held_objects(self, store: ImmutableArtifactBlobProvider, request: RequestId) -> HeldObjects | None:
        """What the Host holds of ``request``'s outputs for ``store``, for a window that shows them: the hold is renewed
        as the window's own renewal would. None with no Host running."""
        from feedbax.host.held_outputs import HELD_DIRECTORY
        from feedbax.persistence.canonical_evaluate import HeldObjects

        try:
            held = self.host.hold_output(store.read_store_id(), request, start_host=False)
        except Refused as error:
            if host_absent(error):
                return None
            raise
        return HeldObjects(
            ImmutableArtifactBlobProvider(self.host.root / HELD_DIRECTORY),
            HostFacts(scratch=frozenset(Path(path).name for path in held.get("states", {}).values())),
        )

    def _held_facts(self, project: str, store: Path, request: RequestId) -> HeldObjects | None:
        """What the Host holds of ``request``'s outputs in ``store``, for a read that renews no hold. None with no Host
        running."""
        from feedbax.host.held_outputs import HELD_DIRECTORY
        from feedbax.persistence.canonical_evaluate import HeldObjects

        try:
            facts = HostFacts.from_json(self.host.output_facts(
                project=project, manifest_root=str(store), requests=(request,), start_host=False,
            ))
        except Refused as error:
            if host_absent(error):
                return None
            raise
        return HeldObjects(ImmutableArtifactBlobProvider(self.host.root / HELD_DIRECTORY), facts)

    def _training_item(
        self,
        project: str,
        request_id: str,
        data: dict[str, Any],
        root: Path,
        *,
        canonical_request: CanonicalTrainRequestBinding,
        demanded: tuple[int, ...] = (),
        attempt: TrainAttempt = NO_ATTEMPT_POLICY,
    ) -> AdmissionItem:
        payload = BoundStudioTrainingJobInput(
            project_id=project,
            request_id=request_id,
            manifest_root=root,
            canonical_request=canonical_request,
            demanded=demanded,
            attempt=attempt,
        ).model_dump(mode="json", exclude_none=True)
        launch = replace(self._training_worker, payload=payload)
        return AdmissionItem(
            run_key=data["run_key"],
            job=Job(
                id=uuid4().hex,
                project=project,
                request=request_id,
                launch=launch,
                data=data | {"manifest_root": str(root), "runtime": launch.argv[0]},
            ),
        )

    def _train_attempt(
        self, spec: DocumentTrainingRequestSpec, guards: Sequence[Guard], until: int | None, *, start: int | None = None,
    ) -> TrainAttempt | str:
        """How an attempt of ``spec`` from update ``start`` (by default its first) runs: to ``until`` under ``guards``;
        or why it cannot."""
        method = self.registries.training_methods.resolve(spec.method)
        target = spec.target_total
        if problems := method.guard_problems(guards, spec.trial_documents.objective, target=target):
            path, reason = problems[0]
            return f"cannot_run {path}: {reason}"
        start = spec.origin if start is None else start
        if until is not None and until >= target:
            until = None
        if until is None:
            return TrainAttempt(guards=tuple(guards))
        if until <= start:
            return f"cannot_run /until: already at update {start}."
        return TrainAttempt(until=until, guards=tuple(guards))

    def choose_automatic_runs(
        self, plan: SettledProjectPlan, attempts: PlanJobAttempts, reads: StoreReads,
        steps: Collection[tuple[str, str]] | None = None,
    ) -> AutomaticRuns:
        """Choose the quick automatic runs of the rows of ``steps``, or of every row, whose results ``attempts``
        read as out of date. Admits none of them: see `admit_automatic`."""
        from feedbax.persistence.effective_success import PublishedSuccess
        from feedbax.validity.project_admission import is_quick

        if self._automatic_run == "off":
            return AutomaticRuns()
        view = reads.view
        results = {
            request: result for request, history in attempts.by_request.items()
            if (result := next((item for item in reversed(history) if item.validity is not None), None)) is not None
        }
        holds = plan.configuration.settings.get("run_only_on_request", [])
        held_steps = set(holds) if isinstance(holds, list) and all(isinstance(name, str) for name in holds) else set()
        automatic = []
        sources = {}

        def authorized_success(request: RequestId) -> PublishedSuccess | None:
            if (current := results.get(request)) is None or current.validity is None:
                return None
            ref = current.validity.receipt
            if view.authored_ref(request) != ref:
                return None
            return PublishedSuccess(ref, view.read_receipt(ref))

        for row in plan.plan.rows:
            if steps is not None and (row.key.variant, row.key.step) not in steps:
                continue
            if row.key.step in held_steps or (row.kind == "train" and self._automatic_run == "no_train"):
                continue
            needed = [
                request for request in _selected_requests(plan.plan, {row.key})
                if (attempt := results.get(request)) is None or attempt.validity is None
                or attempt.validity.state != "current"
            ]
            if needed and all(
                (candidate := authorized_success(request)) is not None
                and is_quick(candidate.receipt, self._quick_duration, view)
                and attempts.by_request[request][-1] is results.get(request)
                for request in needed
            ):
                automatic.append(row.key)
                sources.update({request: results[request].validity.receipt.sha256 for request in needed})
        return AutomaticRuns(
            tuple(automatic), MappingProxyType(sources),
            MappingProxyType({request: results[request].validity.model_dump(mode="json") for request in sources}),
        )

    def admit_automatic(self, folders: SavedProjectPlans, plan: SettledProjectPlan, runs: AutomaticRuns) -> None:
        """Admit the quick automatic runs that maintenance chose, of the whole plan ``plan``."""
        if not runs.keys:
            return
        identity = sha256(canonical_json_v2_bytes({
            "revision": plan.revision, "receipts": dict(runs.receipts), "reasons": dict(runs.reasons),
        })).hexdigest()
        self.admit_plan(
            folders, plan, run_keys=list(runs.keys), token=f"automatic:{identity}", automatic=True,
        )

    def _admit_decided(
        self, token: str, folders: SavedProjectPlans, decide: Callable[[], _Decision], *,
        again: Collection[RequestId], automatic: bool, directly_selected: Collection[RequestId],
    ) -> Admission:
        """Admit what ``decide`` decides from the saved plan, which it compiles with no lock held. The submit holds
        off saves and is made only if the plan's revision is still the saved one; when it moved, or the Host answers
        that its evidence changed, the admission decides again."""
        decision: _Decision | None = None
        for attempt in range(3):
            if decision is None:
                decision = decide()
            current = decision.current
            chosen, admission_record = (
                self._reuse(
                    decision, attempt, again=again, automatic=automatic, directly_selected=directly_selected,
                ) if decision.reuse else (
                    _built(_within_volumes(decision.candidates, current.store_path, self.host.root), decision),
                    decision.record,
                )
            )
            with folders.holding_revision(current.project_id, current.revision) as unchanged:
                phases.mark(f"admission {attempt + 1} revision")
                if unchanged:
                    try:
                        return self._admit(token, chosen, admission_record)
                    except Refused as refused:
                        if not isinstance(refused.refusals[0], AdmissionChanged) or attempt == 2:
                            raise
                        continue
            decision = None
        raise JobConflict("The saved project changed each time its runs were decided; run them again.")

    def _reuse(
        self, decision: _Decision, attempt: int, *, again: Collection[RequestId], automatic: bool,
        directly_selected: Collection[RequestId],
    ) -> tuple[list[AdmissionItem], dict[str, Any]]:
        """The items of ``decision`` and the admission's record, reusing every current result except those of the
        requests ``again``, and building the jobs of only the rows that start. A run in ``decision.unconfirmed`` that
        is long and not current refuses the whole admission."""
        from feedbax.persistence.effective_success import PublishedSuccess

        current, candidates, record, deferred = decision.current, decision.candidates, decision.record, decision.deferred
        unconfirmed = decision.unconfirmed
        requested = {candidate.request for candidate in candidates if isinstance(candidate, _Candidate)}
        # A light run's earlier attempts at its address, whose results estimate its size when its request changed.
        light_addresses = sorted({
            candidate.run_key for candidate in candidates
            if isinstance(candidate, _Candidate) and _is_light_request(candidate.request)
        })
        own = {candidate.id for candidate in candidates if isinstance(candidate, _Candidate)}
        anchors = {
            edge.job_id for candidate in candidates if isinstance(candidate, _Candidate) for edge in candidate.edges
        } - own
        reads = self.open_store(current.store_path, current.project_root, current.plan)
        view, observer = reads.view, reads.validity
        assert observer is not None
        store_id = view.read_store_id()

        def evidence(
            store_id: str | None = store_id, attempt: int = attempt,
        ) -> tuple[KeptEvidence, dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
            """The Host's evidence of the requested runs, by request and by job."""
            snapshot = self._host_evidence.read(
                self.host, project=record["project"], root=record["command"]["store"], store_id=store_id,
                requests=requested, addresses=light_addresses,
            )
            rows = cast(list[dict[str, Any]], snapshot["jobs"])
            if missing := sorted(anchors - {row["id"] for row in rows}):
                rows = [*rows, *self.host.jobs_snapshot(
                    project=record["project"], job_ids=missing, live_store_id=store_id,
                )["jobs"]]
            phases.mark(f"admission {attempt + 1} evidence", jobs=len(rows))
            history: dict[str, list[dict[str, Any]]] = {}
            attempts: dict[str, dict[str, Any]] = {}
            for row in rows:
                if _is_studio_job(row) and (
                    row["data"].get("manifest_root") == record["command"]["store"]
                    or (store_id is not None and row.get("store_id") == store_id and row["state"] in _LIVE_STATES)
                ):
                    history.setdefault(row["request"], []).append(row)
                    attempts[row["id"]] = row
            return snapshot, history, attempts

        snapshot, history, attempts = evidence()
        facts: dict[RequestId, HostFacts] = {}

        def scratch(request: RequestId) -> HostFacts:
            """What the Host holds of ``request``'s outputs not kept, read once in the admission."""
            if request not in facts:
                facts[request] = HostFacts.from_json(self.host.output_facts(
                    project=record["project"], manifest_root=record["command"]["store"], requests=(request,),
                ))
            return facts[request]

        # A reused producer whose output the Store does not keep, read by a run that is not reused, is reserved
        # instead: the Host runs it only if a reader will execute. Its readers then keep their edges to it.
        demand: set[str] = set()
        # A reused Evaluate whose detail a run that is not reused cannot read runs again in the same submission.
        unreadable: set[str] = set()
        while True:
            decided: list[AdmissionItem | _Candidate] = []
            needs_confirmation: dict[RunKey, str] = {}
            reused = {}
            checkpoint_roots = {}
            runs = {key: dict(run) for key, run in record["runs"].items()}
            decisions: dict[str, tuple[int | None, DeferredReuse | None]] = {}
            for candidate in candidates:
                if not isinstance(candidate, _Candidate):
                    decided.append(candidate)
                    continue
                reused_parents = {
                    result.receipt.attempt: result
                    for edge in candidate.edges if not edge.authenticated_completion
                    if (result := reused.get(edge.job_id)) is not None
                }
                if reused_parents:
                    pinned = {result.receipt.request.id: result.ref for result in reused_parents.values()}
                    candidate = replace(
                        candidate,
                        edges=tuple(
                            edge for edge in candidate.edges if edge.authenticated_completion or edge.job_id not in reused
                        ),
                        **(
                            {"dataset_receipts": {**candidate.dataset_receipts, **pinned}}
                            if candidate.request.startswith("train:")
                            else {"retained": {**candidate.retained, **pinned}}
                        ),
                    )
                if (wanted := deferred.get(candidate.id)) is not None and (held_edge := next((
                    edge for edge in candidate.edges
                    if edge.authenticated_completion and edge.job_id in reused
                    and reused[edge.job_id].receipt.request.id == wanted.read.producer
                ), None)) is not None:
                    producer = reused[held_edge.job_id]
                    try:
                        pin = checkpoint_pin(
                            wanted.read, resolve(wanted.read, view, at={wanted.read.producer: producer.ref}), view,
                            gaps=wanted.gaps, host=HostFacts.from_json(self.host.output_facts(
                                project=record["project"], manifest_root=record["command"]["store"],
                                requests=(wanted.read.producer,),
                            )) if wanted.gaps else None,
                        )
                    except (OSError, KeyError, ValueError) as error:
                        decided.append(_rejected(candidate.run_key, f"cannot_run /inputs/{wanted.role}: {_refuse_trash(error)}"))
                        continue
                    edges = tuple(edge for edge in candidate.edges if edge is not held_edge)
                    match pin:
                        case HeldTrainSubject():
                            candidate = replace(candidate, held=pin, edges=edges)
                        case TerminalTrainSubject():
                            candidate = replace(candidate, terminal=pin, edges=edges)
                        case _:
                            assert not isinstance(pin, Pending)
                            decided.append(_rejected(candidate.run_key, f"cannot_run /inputs/{wanted.role}: {pin.text()}"))
                            continue
                if (awaited := candidate.awaited) is not None and (awaited_edge := next((
                    edge for edge in candidate.edges
                    if edge.authenticated_completion and edge.job_id in reused
                    and reused[edge.job_id].receipt.request.id == awaited.request
                ), None)) is not None:
                    try:
                        bound = self._resolve_checkpoints(record["project"], view, awaited)
                    except ValueError as error:
                        decided.append(_rejected(candidate.run_key, f"cannot_run {error}"))
                        continue
                    candidate = replace(
                        candidate, awaited=None,
                        edges=tuple(
                            bound if edge is awaited_edge else edge for edge in candidate.edges
                            if edge is not awaited_edge or isinstance(bound, Edge)
                        ),
                        **({} if isinstance(bound, Edge) else {"checkpoints": bound[0], "closure": bound[1]}),
                    )
                if candidate.checkpoint is not None and (start_edge := next((
                    edge for edge in candidate.edges
                    if edge.authenticated_completion and edge.job_id in reused and edge.job_id not in checkpoint_roots
                ), None)) is not None:
                    read = Read(candidate.checkpoint.request_id, "checkpoint", Last())
                    try:
                        pin = checkpoint_pin(read, resolve(read, view, at={read.producer: reused[start_edge.job_id].ref}), view)
                        if not isinstance(pin, TerminalTrainSubject):
                            assert not isinstance(pin, Pending)
                            raise ValueError(pin.text())
                        start = store_train_start(view, pin, candidate.checkpoint)
                    except (OSError, KeyError, ValueError) as error:
                        decided.append(_rejected(candidate.run_key, f"cannot_run /inputs/checkpoint: {_refuse_trash(error)}"))
                        continue
                    candidate = replace(
                        candidate, start=start, edges=tuple(edge for edge in candidate.edges if edge is not start_edge),
                    )
                candidate = replace(candidate, edges=tuple(
                    replace(edge, job_id=checkpoint_roots.get(edge.job_id, edge.job_id)) if edge.authenticated_completion
                    else edge
                    for edge in candidate.edges
                ))
                selected = candidate.request in directly_selected
                eligible = candidate.request not in again
                pin = candidate.terminal
                producer_request = candidate.last_checkpoint
                if any(edge.authenticated_completion and edge.job_id in reused for edge in candidate.edges):
                    decided.append(_rejected(
                        candidate.run_key, "cannot_run /inputs: this run cannot read checkpoints of the reused Train.",
                    ))
                    continue
                unstated = unconfirmed is not None and candidate.run_key in unconfirmed
                reusable = None
                stale = "it is selected to run again"
                if eligible and candidate.id in unreadable:
                    stale = "its result cannot be read"
                elif eligible:
                    policy = (
                        "unconfirmed" if unstated
                        else "prerequisite" if not selected and unconfirmed is None
                        else "automatic" if automatic else "selected"
                    )
                    reusable = self._reusable(
                        candidate, history.get(candidate.request, ()), view=view, observer=observer,
                        attempts=attempts, snapshot=snapshot, policy=policy,
                        reused_parents=reused_parents, terminal=pin,
                        requires_terminal=producer_request is not None,
                    )
                    if not automatic and isinstance(reusable, PublishedSuccess) and (
                        later := _later_attempt(
                            candidate.produces, reusable, view, candidate.viewed,
                            scratch(candidate.request) if candidate.viewed else None,
                        )
                    ) is not None:
                        candidate = replace(candidate, produces=later)
                        reusable = "it has not made an output its readers read"
                    if candidate.id in demand and isinstance(reusable, PublishedSuccess):
                        reusable = self._on_demand(reusable, attempts, policy)
                    if automatic and isinstance(reusable, DeferredReuse) and read_result(view, reusable.receipt).not_kept():
                        # Whether the output is still held is known only when the Host settles the reservation; if
                        # it is not, a run is demanded, and an automatic admission starts only quick runs.
                        reusable = self._reservation(reusable.attempt, reusable.receipt, "automatic")
                    if isinstance(reusable, str):
                        stale, reusable = reusable, None
                if automatic and selected and reusable is None:
                    from feedbax.validity.project_admission import is_quick

                    latest = view.authored_ref(candidate.request)
                    if latest is None or not is_quick(view.read_receipt(latest), self._quick_duration, view):
                        decided.append(_rejected(candidate.run_key, "This request requires explicit Run."))
                        continue
                if reusable is not None and not isinstance(reusable, DeferredReuse):
                    reused[candidate.id] = reusable
                    retained = reusable.receipt.attempt
                    if candidate.request.startswith("train:") and retained in attempts:
                        # The Host authenticates checkpoint selections through the original Train attempt, and only
                        # of a chain it ran itself; a chain that continues a collected attempt is read through the
                        # reused Store receipt.
                        root = attempts[retained]
                        while root["continues"] in attempts:
                            root = attempts[root["continues"]]
                        if root["continues"] is None:
                            checkpoint_roots[candidate.id] = root["id"]
                    decided.append(AdmissionItem(
                        run_key=candidate.run_key, disposition="reused", checked_through=snapshot["cursor"],
                        terminal_reuse=TerminalReuse(pin.receipt, producer_request) if pin is not None else None,
                    ))
                    runs[candidate.run_key]["reused_job_id"] = retained
                    runs[candidate.run_key]["reused_receipt"] = reusable.ref.model_dump(mode="json")
                elif (unread := _unresolved_input(candidate, view, scratch)) is not None:
                    decided.append(_rejected(candidate.run_key, unread.model_dump(mode="json")))
                else:
                    if unstated and reusable is None and not any(
                        row["state"] in _LIVE_STATES for row in history.get(candidate.request, ())
                    ) and self._long(candidate.request, view):
                        needs_confirmation[unconfirmed[candidate.run_key]] = stale
                    decided.append(candidate)
                    decisions[candidate.id] = (snapshot["cursor"] if eligible else None, reusable)
            demand_now = _demanded(candidates, decided, reused, view)
            unreadable_now = _unreadable_producers(candidates, decided, reused, view)
            if demand_now <= demand and unreadable_now <= unreadable:
                break
            demand |= demand_now
            unreadable |= unreadable_now
        if needs_confirmation:
            raise runs_unconfirmed(tuple(needs_confirmation))
        decided = _within_volumes(
            decided, current.store_path, self.host.root,
            held=lambda: self.host.jobs_snapshot(
                project=record["project"], start_host=False, requests=(), held_store=store_id,
            ).get("held", _NOTHING_HELD),
            sizes=predicted_sizes(snapshot, history, view),
        )
        phases.mark(f"admission {attempt + 1} reuse", items=len(decided))
        chosen = [
            replace(item, checked_through=decisions[built.id][0], deferred_reuse=decisions[built.id][1])
            if (built := item.job) is not None else item
            for item in _built(decided, decision)
        ]
        phases.mark(f"admission {attempt + 1} build", items=sum(item.job is not None for item in chosen))
        admission_record = record | {"runs": runs}
        if any(item.deferred_reuse is not None for item in chosen):
            admission_record["deferred_roots"] = {name: str(path) for name, path in observer.roots.items()}
        return chosen, admission_record

    def _reservation(self, attempt: str, ref: ContentObjectRef, policy: ReusePolicy) -> DeferredReuse:
        threshold = self._long_duration if policy == "unconfirmed" else self._quick_duration
        return DeferredReuse(attempt, ref, policy, threshold.total_seconds())

    def _on_demand(
        self, result: PublishedSuccess, attempts: Mapping[str, dict[str, Any]], policy: ReusePolicy,
    ) -> DeferredReuse | str:
        """A reservation of ``result``, whose output is not kept, that the Host settles once it knows whether a reader
        will execute; a result this Host did not make cannot be reserved, and runs."""
        if result.receipt.attempt not in attempts:
            return "its result is not kept"
        return self._reservation(result.receipt.attempt, result.ref, policy)

    def _long(self, request: RequestId, view: ResultView) -> bool:
        """Whether ``request`` is long by its kind or by its last success, which is read only for a run not a Train."""
        from feedbax.validity.project_admission import is_long, request_kind

        kind = request_kind(request)
        latest = None if kind == "train" else view.authored_ref(request)
        try:
            receipt = view.read_receipt(latest) if latest is not None else None
        except (KeyError, OSError, ValueError):
            receipt = None
        return is_long(kind, receipt, self._long_duration, view)

    def _admit(self, token: str, items: list[AdmissionItem], record: dict[str, Any]) -> Admission:
        with self._launch_lock:
            phases.mark("launch lock")
            if not self._accepting:
                raise JobConflict("Studio is stopping and cannot start a run.")
            placement = attempt_target(record.get("target")).model_dump(mode="json")
            stamp = {"target": placement, "actor": record["actor"]}
            placed = [
                replace(item, job=replace(item.job, data=item.job.data | stamp))
                if item.job is not None else item for item in items
            ]
            try:
                return self.host.admit(token, placed, record=record | {"target": placement})
            finally:
                if (store := (record.get("command") or {}).get("store")) is not None:
                    launched: dict[str, set[str]] = {}
                    for item in placed:
                        if item.job is not None and item.run_key is not None:
                            launched.setdefault(item.run_key, set()).add(item.job.id)
                    self._host_evidence.admitted(record["project"], store, launched, {
                        address: run["reused_job_id"] for address, run in record.get("runs", {}).items()
                        if run.get("reused_job_id") is not None
                    })
                phases.mark("admission host", items=len(placed))

    def warm(self) -> None:
        """Ask the host to keep a training worker ready; a host that cannot leaves the next run to start cold."""
        with self._launch_lock:
            if not self._accepting:
                return
            try:
                self.host.warm(
                    self._training_worker,
                    runtime_owner=os.path.realpath(self._training_worker.argv[0]),
                )
            except Refused as error:
                _log.warning("The host could not warm a training worker: %s", error)

    def retire_runtime(self, release: str, disposition: str) -> dict:
        """Quiesce installed-runtime admissions and release its owned Host."""
        with self._launch_lock:
            result = self.host.retire_runtime(
                os.path.realpath(sys.executable), release, disposition,
            )
            if result["status"] != "deferred":
                self._accepting = False
                self.host.prohibit_start()
            return result

    @staticmethod
    def recover_saved_submission(
        host: HostClient, *, token: str, project: str, revision: str, semantic_root: str,
        store: str, run_keys: Sequence[RunKey], request_ids: Sequence[str], placement: AttemptTarget,
        continues: str | None = None, until: int | None = None,
    ) -> StudioJobSubmission | None:
        """Read the receipt for this exact saved Train/Evaluate admission token, or for the Resume of ``continues``,
        each Train attempt stopping at ``until``."""
        rows = host.submissions(token=token)
        if not rows:
            return None
        (record,) = rows
        if continues is not None:
            return JobService._submission_for_action(
                dict(record), project=project, continues=continues, command=_resume_command(until), placement=placement,
            )
        command = _saved_plan_command(
            "canonical_train" if any(item.startswith("train:") for item in request_ids) else "canonical_evaluate",
            revision, semantic_root, store,
            {plan_attempt_key(key): request for key, request in zip(run_keys, request_ids, strict=True)}, until,
        )
        return JobService._submission_for_action(
            dict(record), project=project, continues=None, command=command, placement=placement,
        )

    def activity_snapshot(self, *, project: str | None = None) -> ActivitySnapshot:
        """Read every Studio row, keeping each invalid record as its own failure."""
        snapshot = self.host.jobs_snapshot(project=project)
        return ActivitySnapshot(
            cursor=host_cursor(snapshot["cursor"]),
            rows=tuple(self._activity_results(snapshot["jobs"]).values()),
        )

    def project_venue_activity(
        self, rows: Sequence[dict[str, Any]], *, pending: set[str], collected: set[str],
    ) -> tuple[StudioActivityJob, ...]:
        """Use observed venue state until verified local custody is available."""
        by_id = {row["id"]: row for row in rows if _is_studio_job(row)}
        seen = self.host.record_get_many([_seen_key(job) for job in by_id])
        result = []
        for job, row in by_id.items():
            activity = _project_activity(
                row, result=job in pending or job in collected,
                seen=_seen_key(job) in seen, earlier_definition=False, actor=None,
            )
            if row["state"] == "succeeded" and job in pending:
                activity.status = JobStatus.COLLECTING
                activity.ended_at_ms = None
                activity.seen = False
                activity.allowed_actions = []
            if activity.status == JobStatus.BLOCKED:
                parents = [
                    by_id[edge["job_id"]]["data"]["label"] for edge in row["edges"]
                    if not edge["satisfied"] and edge["job_id"] in by_id
                ]
                if parents:
                    activity.reason = f"Blocked by {', '.join(dict.fromkeys(parents))}."
            if activity.status == JobStatus.STARTING and activity.phase is None and activity.reason is None:
                activity.reason = "Waiting for a worker to start."
            if activity.status == JobStatus.STOPPING and activity.reason is None:
                activity.reason = (
                    "Finishing the checkpoint." if row["stop_mode"] == "checkpoint" else "Stopping the worker."
                )
            if activity.status == JobStatus.FAILED and activity.outcome and activity.outcome.error:
                error = activity.outcome.error
                if error.phase:
                    activity.reason = f"{error.phase}: {error.message}"
            result.append(activity)
        return tuple(result)

    def mark_observed_job_seen(self, job: StudioActivityJob) -> StudioActivityJob:
        if job.status in _ACTIVE_PLAN_STATUSES:
            raise JobConflict("Only a finished run can be acknowledged.")
        self.host.record_put(_seen_key(job.job_id), {"seen": True})
        return job.model_copy(update={"seen": True})

    def background_activity(
        self, after: Cursor | None,
    ) -> tuple[Cursor | None, list[str], tuple[str, str, str, JobStatus] | None]:
        """Read active attempts and new terminal Activity rows without starting the Host or counting as its use.

        Reads the live jobs, the events after `after`, and the rows of the terminal events among them, so its work
        follows those and not the Host's finished jobs or history. A cursor the Host cannot answer from is answered
        with the current one and no row."""
        try:
            snapshot = self.host.jobs_snapshot(states=sorted(_LIVE_STATES), start_host=False, background=True)
        except Refused as error:
            if host_absent(error):
                return after, [], None
            raise
        active = [row["id"] for row in snapshot["jobs"] if _is_studio_job(row)]
        cursor = host_cursor(snapshot["cursor"])
        if after is None or after == cursor:
            return cursor, active, None
        page = self.host.events(wire_cursor(after), start_host=False, background=True)
        if "read_again" in page:
            return cursor, active, None
        events = [
            event for event in page["events"] if event["cursor"] <= cursor.position and event["kind"] == "terminal"
        ]
        ended = {event["job_id"] for event in events}
        terminal = {
            row["id"]: row
            for row in (
                self.host.jobs_snapshot(job_ids=tuple(ended), start_host=False, background=True)["jobs"]
                if ended else ()
            )
            if _is_studio_job(row) and row["state"] in {"succeeded", "failed"}
        }
        for event in events:
            if (row := terminal.get(event["job_id"])) is None:
                continue
            status, _ = _job_status(
                row, result=(
                    row["state"] != "succeeded" or _recorded_result(_recorded_view(row), row, _result_intact)
                ),
            )
            if status in {JobStatus.SUCCEEDED, JobStatus.FAILED}:
                return (
                    Cursor(cursor.instance, event["cursor"]), active,
                    (row["id"], row["project"], row["data"]["label"], status),
                )
        return Cursor(cursor.instance, min(cursor.position, page["cursor"]["position"])), active, None

    def stop(self, job_ids: Sequence[str], mode: StopMode) -> list[StudioJobStopItem]:
        ids = tuple(dict.fromkeys(job_ids))
        eligible = tuple(
            row["id"] for row in self.host.jobs_snapshot(job_ids=ids)["jobs"] if _is_studio_job(row)
        )
        outcomes = (
            {result["job_id"]: result for result in self.host.stop(eligible, mode)}
            if eligible else {}
        )
        jobs = (
            self._activity_rows(self.host.jobs_snapshot(job_ids=eligible)["jobs"])
            if eligible else {}
        )
        return [
            StudioJobStopItem(
                job_id=job_id,
                job=jobs.get(job_id),
                error=(
                    outcomes[job_id].get("error")
                    if job_id in outcomes
                    else JobError(code="unknown_job", message="Job does not exist.")
                ),
            )
            for job_id in ids
        ]

    def resume(
        self, run: ResumedRun, job_id: str, token: str, *, guards: Sequence[Guard], until: int | None = None,
        actor: StudioSubmissionActor = StudioSubmissionActor(client="studio"),
    ) -> StudioActivityJob:
        item = self.resume_submission(run, job_id, token, guards=guards, until=until, actor=actor).items[0]
        if item.job_id is None:
            raise JobConflict(item.reason or "The run could not resume.")
        return self._activity_rows(self.host.jobs(job_id=item.job_id))[item.job_id]

    def resume_submission(
        self, run: ResumedRun, job_id: str, token: str, *, guards: Sequence[Guard], until: int | None = None,
        placement: AttemptTarget | None = None, actor: StudioSubmissionActor = StudioSubmissionActor(client="studio"),
    ) -> StudioJobSubmission:
        """Admit the continuation of Train attempt ``job_id`` as ``run`` at ``placement``, by default where the attempt
        ran when that is this Host, else here.

        The attempt is this Host's job, or else an entry in the run's Store of an attempt collected from another Host,
        which resumes from that entry. It stops at update ``until``, and checks ``guards``.
        """
        command = _resume_command(until)
        previous = self._retry(token, continues=job_id, command=command, placement=placement)
        if previous is not None:
            return previous
        row, request, checkpoint, start = self.continuable(run.project, run.store, job_id)
        # A machine's job resumes there, in the Store that machine reads.
        root = Path(row["data"]["manifest_root"]) if row is not None else run.store
        store = ImmutableArtifactBlobProvider(root)
        if request != run.request:
            raise JobConflict("The run has changed since this attempt; run it again.")
        try:
            resumed = self._resumed_train(run.project, store, job_id, checkpoint, collected=row is None)
        except (OSError, KeyError, ValueError) as error:
            _refuse_trash(error)
            raise JobConflict("This run's saved inputs are unreadable; run it again.") from error
        attempt = self._train_attempt(
            resumed.spec, guards, until, start=start,
        ) if guards or until is not None else NO_ATTEMPT_POLICY
        if isinstance(attempt, str):
            raise JobConflict(attempt.removeprefix("cannot_run "))
        payload = resumed.model_copy(update={"attempt": attempt}).model_dump(mode="json", exclude_none=True)
        if row is not None:
            # The continuation runs with the worker its attempt ran with, on that attempt's Host.
            launch_data = row["launch"]
            launch = Launch(**(launch_data | {
                "argv": tuple(launch_data["argv"]), "preload": tuple(launch_data.get("preload", ())), "payload": payload,
            }))
        else:
            launch = replace(self._training_worker, payload=payload, project_root=str(run.project_root))
        if placement is None:
            placement = LOCAL_TARGET
            if row is not None:
                placement = attempt_target(row["data"].get("target"))
                if isinstance(placement, SessionTarget) and self.host.session_id != str(placement.session_id):
                    placement = LOCAL_TARGET
        job = Job(
            id=uuid4().hex, project=run.project, request=request, launch=launch,
            continues=job_id if row is not None else None,
            data=run.data | {"manifest_root": str(root), "runtime": launch.argv[0]},
        )
        result = self._admit(
            token,
            [AdmissionItem(run_key=str(run.data["run_key"]), job=job)],
            {
                "project": run.project, "continues": job_id, "runs": {},
                "actor": actor.model_dump(mode="json"),
                "target": placement.model_dump(mode="json"),
            } | ({"command": command} if command is not None else {}),
        )
        return self._submission_for_action(result, project=run.project, continues=job_id, command=command)

    def continuable(self, project: str, store: Path, job_id: str) -> ContinuableAttempt:
        """Train attempt ``job_id`` as a Resume continues it: this Host's job of ``project``, or else the entry
        ``store`` names for an attempt collected from another Host. Refuses an attempt that is no Train, that has
        nothing to resume from, or that a Resume already continues."""
        from feedbax.persistence.effective_success import SuccessView
        from feedbax.persistence.train_job import read_named_train_job

        rows = cast(list[dict[str, Any]], self.host.jobs(job_id=job_id, include_launch=True))
        row = rows[0] if rows and _is_studio_job(rows[0]) and rows[0]["project"] == project else None
        if row is not None:
            if not row["request"].startswith("train:"):
                raise _not_resumable(row["request"])
            if not can_resume_attempt(row["state"], row.get("checkpoint"), row["delivery"]):
                raise JobConflict("This run has no checkpoint to resume.")
            checkpoint = row.get("checkpoint")
            attempt = ContinuableAttempt(row, row["request"], checkpoint, (checkpoint or {}).get("completed_updates", 0))
        else:
            held = ImmutableArtifactBlobProvider(store)
            if (entry := read_named_train_job(held, job_id)) is None:
                raise job_missing(job_id)
            if SuccessView(held).attempt_ref(job_id) is not None:
                raise JobConflict("This run has no checkpoint to resume.")
            attempt = ContinuableAttempt(None, entry.request.id, None, entry.recovery.pointer.completed_updates)
        if self.host.continuation(job_id) is not None:
            raise JobConflict("This run already has a continuation.")
        return attempt

    @staticmethod
    def _resumed_train(
        project: str, store: ImmutableArtifactBlobProvider, job_id: str, checkpoint: Mapping[str, Any] | None, *,
        collected: bool,
    ) -> BoundStudioTrainingJobInput:
        """The launch that resumes Train attempt ``job_id`` from the binding its Store entry names: its request, its
        canonical binding and the updates its readers named. An attempt collected from another Host, or one that
        continues such an attempt, resumes from its entry in the Store; any other from its last published
        ``checkpoint``."""
        from feedbax.persistence.canonical_train import StoredTrainBinding
        from feedbax.persistence.train_job import read_named_train_job

        entry = read_named_train_job(store, job_id)
        assert entry is not None, "a Resume is admitted only from an attempt whose entry the Store holds"
        stored = StoredTrainBinding.model_validate_json(store.get_object(entry.binding))
        portable = collected or stored.collected_resume is not None
        return BoundStudioTrainingJobInput(
            project_id=project, request_id=stored.request_id, manifest_root=store.root,
            canonical_request=stored.canonical_request, demanded=stored.checkpoint_catalog,
            **({"collected_resume": job_id} if portable else {"resume": checkpoint}),
        )

    def acknowledge(self, job_id: str) -> StudioActivityJob:
        rows = self.host.jobs(job_id=job_id)
        if not rows or not _is_studio_job(rows[0]):
            raise job_missing(job_id)
        if rows[0]["state"] in _LIVE_STATES:
            raise JobConflict("Only a finished run can be acknowledged.")
        self.host.record_put(_seen_key(job_id), {"seen": True})
        return self._activity_rows(rows)[job_id]

    def activity_page(
        self, *, after: Cursor | None, projects: tuple[str, ...] = (), wait: float,
    ) -> ActivityPage | ReadAgain:
        """Read one host event page with the Activity row each job's last activity event leaves, or ``ReadAgain``
        when the Host cannot say what changed after ``after``."""
        page = self.host.events(wire_cursor(after), projects=projects, wait=wait)
        if "read_again" in page:
            return ReadAgain(host_cursor(page["cursor"]))
        visible, rows = self._visible_events(page["events"], activity=True)
        activity_events = {
            event["job_id"]: event["cursor"]
            for event in visible
            if event["kind"] in _ACTIVITY_EVENTS
            or (event["kind"] == "dependency_bound" and rows[event["job_id"]]["data"].get("placement_detail"))
        }
        activity = self._activity_results([rows[job_id] for job_id in activity_events])
        return ActivityPage(
            cursor=host_cursor(page["cursor"]), requests=frozenset(event["request"] for event in page["events"]),
            entries=tuple(
                ActivityEntry(
                    event,
                    activity.get(event["job_id"]) if activity_events.get(event["job_id"]) == event["cursor"] else None,
                )
                for event in visible
            ),
        )

    def run_events(self, job_id: str) -> list[StudioJobEvent]:
        """One Studio job's events in order, as its run shows them: without continuation markers."""
        rows = self.host.jobs(job_id=job_id)
        if not rows or not _is_studio_job(rows[0]):
            raise job_missing(job_id)
        events: list[StudioJobEvent] = []
        after = 0
        while True:
            page = self.host.job_events(job_id, after=after)
            events.extend(_project_event(event) for event in page["events"] if event["kind"] != "continued")
            if not page["more"]:
                return events
            after = page["events"][-1]["cursor"]

    @staticmethod
    def venue_events(
        events: Sequence[Mapping[str, Any]], stream: StudioVenueStream,
    ) -> list[StudioJobEvent]:
        return [
            _project_event(event).model_copy(update={"venue": stream})
            for event in events if event["kind"] not in _HOST_ONLY_EVENTS
        ]
    def _visible_events(
        self, events: list[dict[str, Any]], *, activity: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        visible = [event for event in events if activity or event["kind"] != "continued"]
        if not visible:
            return [], {}
        ids = tuple(dict.fromkeys(event["job_id"] for event in visible))
        rows = {row["id"]: row for row in self.host.jobs_snapshot(job_ids=ids)["jobs"] if _is_studio_job(row)}
        projected = []
        for event in visible:
            row = rows.get(event["job_id"])
            if row is None:
                continue
            if event["kind"] != "dependency_bound" or row["data"].get("placement_detail"):
                projected.append(event)
        return projected, rows

    def _retry(
        self,
        token: str,
        *,
        continues: str | None,
        project: str | None = None,
        command: dict[str, Any] | None = None,
        placement: AttemptTarget | None = None,
    ) -> StudioJobSubmission | None:
        rows = self.host.submissions(token=token)
        return (
            self._submission_for_action(
                rows[0], project=project, continues=continues, command=command, placement=placement,
            )
            if rows
            else None
        )

    @staticmethod
    def _submission_for_action(
        response: dict[str, Any],
        *,
        project: str | None,
        continues: str | None,
        command: dict[str, Any] | None = None,
        placement: AttemptTarget | None = None,
    ) -> StudioJobSubmission:
        record = response["record"]
        if not _is_studio_submission(response) or record["continues"] != continues or (
            project is not None and project != record["project"]
        ) or record.get("command") != command or (
            placement is not None and attempt_target(record.get("target")) != placement
        ):
            raise JobConflict("This submission token belongs to another action.")
        return _project_submission(response)

    def _reusable(
        self, candidate: _Candidate, jobs: Sequence[dict[str, Any]], *, view: ResultView, observer: ProjectValidity,
        attempts: Mapping[str, dict[str, Any]], snapshot: JobsEvidence, policy: ReusePolicy,
        reused_parents: Mapping[str, PublishedSuccess], terminal: TerminalTrainSubject | None = None,
        requires_terminal: bool = False,
    ) -> PublishedSuccess | DeferredReuse | str:
        """The retained result to reuse, a reservation to decide once its producers finish, or why it is not reused."""
        from feedbax.persistence.effective_success import PublishedSuccess
        from feedbax.validity.admission import validity_reason
        from feedbax.validity.project_admission import is_long, is_quick, request_kind, reuse_disposition

        parents = tuple(edge for edge in candidate.edges if not edge.authenticated_completion)
        parent_ids = {edge.job_id for edge in parents}
        pending = any(
            (parent := attempts.get(edge.job_id)) is None or parent["state"] in _LIVE_STATES
            for edge in candidate.edges
            if edge.authenticated_completion or edge.job_id not in reused_parents
        )
        origins: dict[RequestId, ContentObjectRef | ExcludedProduct] = {**candidate.excluded, **candidate.retained}
        origins.update({result.receipt.request.id: result.ref for result in reused_parents.values()})
        for edge in parents:
            if edge.job_id in reused_parents:
                continue
            if (parent := attempts.get(edge.job_id)) is not None and parent["state"] == "reused":
                parent = attempts.get(parent["outcome"]["retained_attempt"])
            if parent is not None and parent["state"] == "succeeded" and (ref := view.attempt_ref(parent["id"])) is not None:
                origins[parent["request"]] = ref
            elif parent is not None and parent["state"] == "not_chosen":
                origins[parent["request"]] = ExcludedProduct.model_validate(parent["outcome"]["excluded_product"])
        ref = view.authored_ref(candidate.request)
        if ref is None:
            return "it has no result"
        if any(job["state"] in _LIVE_STATES for job in jobs):
            return "it is running"
        try:
            standing = view.standing(candidate.request, ref)
        except (OSError, KeyError, ValueError):
            standing = "unreadable"
        if isinstance(standing, UNREAD):
            return "its result cannot be read"
        retained = standing.success
        job = attempts.get(retained.attempt)
        if pending:
            if job is None:
                return "its result was made by another Host"
            return self._reservation(retained.attempt, ref, policy)
        if requires_terminal and terminal is None:
            return "its trained subject is not settled"
        if terminal is not None:
            try:
                (subject,) = retained.inputs["subject"]
                if subject.evaluation_subject is None or not EvaluationSubjectValue.model_validate(
                    subject.descriptor,
                ).matches_terminal_model(terminal.model.content):
                    return "its trained subject changed"
            except (OSError, KeyError, ValueError):
                return "its trained subject cannot be read"
        if job is not None:
            old_parents = {edge["job_id"] for edge in job["edges"] if not edge.get("authenticated_completion")}
            if terminal is None and old_parents != parent_ids and len(origins) < len(parents):
                return "its inputs are made by other runs"
        published = PublishedSuccess(ref, retained)
        result = observer.inspect(
            view, published, origins=origins,
            checkpoint_differences=_checkpoint_differences(snapshot, retained.attempt), exact=True,
        )
        match reuse_disposition(
            result, policy, quick=lambda: is_quick(retained, self._quick_duration, view),
            long=lambda: is_long(request_kind(candidate.request), retained, self._long_duration, view),
        ):
            case "reuse":
                return published
            case "explicit_run" | "execute" | "unconfirmed":
                return validity_reason(result) or "its result is out of date"

    def _activity_rows(self, rows: list[dict[str, Any]]) -> dict[str, StudioActivityJob]:
        result = {}
        for job_id, projected in self._activity_results(rows).items():
            if isinstance(projected, InvalidJobRecord):
                raise projected.error
            result[job_id] = projected
        return result

    def _activity_results(self, rows: list[dict[str, Any]]) -> dict[str, StudioActivityJob | InvalidJobRecord]:
        """Project each Studio row on its own, so one invalid record fails only itself."""
        rows = [row for row in rows if _is_studio_job(row)]
        if not rows:
            return {}
        seen = self.host.record_get_many(
            [_seen_key(row["id"]) for row in rows if row["state"] not in _LIVE_STATES]
        )
        current = self.host.address_requests(sorted({
            (row["project"], root, address) for row in rows
            if isinstance(root := row["data"].get("manifest_root"), str)
            and isinstance(address := row["data"].get("run_key"), str)
        }))
        result: dict[str, StudioActivityJob | InvalidJobRecord] = {}
        retained_ids = {row["outcome"]["retained_attempt"] for row in rows if row["state"] == "reused"}
        retained = {row["id"]: row for row in rows if row["id"] in retained_ids}
        if missing := retained_ids - retained.keys():
            retained.update({
                row["id"]: row for row in self.host.jobs_snapshot(job_ids=tuple(missing))["jobs"]
            })
        views: dict[str, ResultView | ResultNotKnown] = {}

        def view(job: dict[str, Any]) -> ResultView | ResultNotKnown:
            root = job["data"]["manifest_root"]
            if root not in views:
                views[root] = _recorded_view(job)
            return views[root]

        for row in rows:
            try:
                key = (row["project"], row["data"].get("manifest_root"), row["data"]["run_key"])
                request_id = row["request"]
                reused = row["state"] == "reused"
                source = retained.get(row["outcome"]["retained_attempt"]) if reused else row
                receipt = source["outcome"]["receipt"] if reused and source is not None else None
                if source is None:
                    found = _recorded_result(view(row), row, _collected_result)
                    intact, receipt = (found, None) if isinstance(found, ResultNotKnown) else found
                elif source["state"] == "succeeded":
                    intact = _recorded_result(view(source), source, _result_intact)
                else:
                    intact = not reused
                result[row["id"]] = _project_activity(
                    row,
                    result=intact,
                    reused_receipt=receipt if reused and intact is True else None,
                    seen=_seen_key(row["id"]) in seen,
                    earlier_definition=current.get(key, request_id) != request_id,
                    actor=_submission_actor(row["data"]),
                )
            except (KeyError, ValueError) as error:
                label = row["data"].get("label")
                result[row["id"]] = InvalidJobRecord(
                    row["project"], row["id"], label if isinstance(label, str) else None, error,
                )
        return result


def plan_attempt_key(key: RunKey | ElementKey) -> str:
    run = key.run if isinstance(key, ElementKey) else key
    address = plan_run_key(run.variant, run.step, run.row)
    if not isinstance(key, ElementKey):
        return address
    return f"{address}/elements/{key.name}" + (f"/members/{key.member}" if key.member is not None else "")


def _saved_plan_command(
    kind: str, revision: str, semantic_root: str, store: str, requests: Mapping[str, str | None],
    until: int | None = None,
) -> dict[str, Any]:
    """The recorded command of a saved-plan admission of ``requests``, each Train attempt stopping at ``until``."""
    return {"kind": kind, "reviewed_revision": revision, "semantic_root": semantic_root,
            "store": store, "requests": dict(requests)} | ({"until": until} if until is not None else {})


def _resume_command(until: int | None) -> dict[str, Any] | None:
    """The recorded command of a Resume that stops at ``until``."""
    return {"until": until} if until is not None else None


def _is_light_request(request: str) -> bool:
    return request.partition(":")[0] in outputs.light_kinds()


def _selected_requests(plan: ProjectPlan, selected: Collection[RunKey | ElementKey]) -> tuple[RequestId, ...]:
    """The requests of the ``selected`` rows, each of an Analyze row's elements, and of the selected elements."""
    return tuple(dict.fromkeys((
        *(
            request
            for row in plan.rows_of({(_run_of(key).variant, _run_of(key).step) for key in selected})
            if row.key in selected
            for request in (
                tuple(element.request_id for element in row.elements.values())
                if isinstance(row, PlannedAnalyzeRun) else (row.request_id,) if isinstance(row, PlannedRun) else ()
            )
        ),
        *(node.request_id for key in selected if isinstance(key, ElementKey) and (node := plan.light_request(key)) is not None),
    )))


def _run_of(key: RunKey | ElementKey) -> RunKey:
    return key.run if isinstance(key, ElementKey) else key


def _planned_light_runs(
    plan: ProjectPlan, selected: Collection[RunKey], *, follow_upstream: bool = True,
) -> dict[RunKey | ElementKey, PlannedRun | PlannedElement]:
    """The light requests of the ``selected`` rows, an Analyze row's being its elements', each after the light requests
    it reads: those of its own row, or with ``follow_upstream`` any."""
    result: dict[RunKey | ElementKey, PlannedRun | PlannedElement] = {}

    def visit(key: RunKey | ElementKey) -> None:
        if key in result or (node := plan.light_request(key)) is None:
            return
        for binding in plan.inputs_of(key):
            source = binding.element or binding.producer
            if source is not None and (follow_upstream or _run_of(source) == _run_of(key)):
                visit(source)
        result[key] = node

    for key in selected:
        if isinstance(row := plan.row(key), PlannedAnalyzeRun):
            for element in row.elements.values():
                visit(element.key)
        else:
            visit(key)
    return result


def _read_items(node: PlannedRun | PlannedElement) -> dict[str, dict[str, tuple[str, ...]]]:
    """The items each member of ``node``'s inputs reads of an output whose items its reader names, by role and
    member key."""
    return {
        role: named for role, bindings in planned_input_groups(node).items()
        if (named := {binding.member.key: binding.items for binding in bindings if binding.items})
    }


def run_label(plan: ProjectPlan, run: PlannedRow, node: PlannedElement | None = None) -> str:
    """The run's name as Studio shows it, with the node's when given: the label a job of it records."""
    step = plan.steps[run.key.variant, run.key.step].name
    label = step if run.step_name else f"{step} · {run.name}"
    return label if node is None else f"{label} · {node.label or node.key.name}"


def _not_resumable(kind: str) -> JobConflict:
    """The refusal of a Resume of a row, or an attempt, of a kind other than Train: ``kind`` or a request of it."""
    kind = kind.partition(":")[0]
    label = "Analyze" if kind in {"analyze", "render"} else kind.title()
    return JobConflict(f"/runs: resubmit the saved {label} row to run it again.")


class ContinuableAttempt(NamedTuple):
    """An attempt a Resume can continue: its job here, or None for an entry collected from another Host; its request;
    the checkpoint its job last published; and the update it resumes at."""

    row: dict[str, Any] | None
    request: RequestId
    checkpoint: dict[str, Any] | None
    start: int


class ResumedRun(StrictModel):
    """The saved row a Resume continues an attempt as: its project and Store, and what its job records of the row."""

    project: str
    request: RequestId
    store: Path
    project_root: Path
    data: dict[str, JsonValue]


def resumed_run(
    reviewed: SettledProjectPlan, key: RunKey, *, address: str | None = None, side_run: str | None = None,
    revision: str | None = None,
) -> ResumedRun:
    """Train row ``key`` of ``reviewed``, which a Resume of one of its attempts continues as; ``reviewed`` need hold
    only ``key``'s step and the steps it reads. For a side run, ``reviewed`` is its edited plan, ``key`` its row there,
    ``address`` its run key, ``side_run`` its record and ``revision`` the saved revision it was compiled from."""
    run = reviewed.plan.row(key)
    if not isinstance(run, PlannedRow):
        raise JobConflict("The saved Plan has no run to resume here; run the row again.")
    if not isinstance(run, PlannedRun) or run.kind != "train":
        raise _not_resumable(run.kind)
    data = _plan_run_data(address or plan_attempt_key(run.key), reviewed.plan, run)
    return ResumedRun(
        project=reviewed.project_id, request=run.request_id, store=reviewed.store_path,
        project_root=reviewed.project_root,
        data=data | {"revision": revision or reviewed.revision} | ({"side_run": side_run} if side_run else {}),
    )


def _plan_run_data(name: str, plan: ProjectPlan, run: PlannedRow) -> dict[str, Any]:
    """What a job records of its run at submission; ``label`` is the run's name as Studio showed it then."""
    return {
        "run_key": name,
        "stage_id": run.key.step,
        "scenario_id": run.key.variant,
        "label": run_label(plan, run),
        "coordinates": {
            axis: coordinate.value for axis, coordinate in run.coordinates.items()
            if coordinate.value is not None or coordinate.explicit_null
        },
    }


def _changed_request_path(before: ProjectPlan, old: str, after: ProjectPlan, new: str) -> str:
    earlier = decode_request(before.requests[old], before.documents.__getitem__)
    current = decode_request(after.requests[new], after.documents.__getitem__)
    return first_request_change(earlier, current).path


def free_space(path: Path) -> int:
    """The bytes free on the volume that holds ``path``, or would hold it once it is made."""
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def _reader_demand(nodes: Iterable[PlannedRun | PlannedElement]) -> dict[RunKey, set[str]]:
    """The items the light runs among ``nodes`` read of each Evaluate run, by its key."""
    demand: dict[RunKey, set[str]] = {}
    for node in nodes:
        for bindings in planned_input_groups(node).values():
            for binding in bindings:
                if binding.items and binding.producer is not None and binding.element is None:
                    demand.setdefault(binding.producer, set()).update(binding.items)
    return demand


def _demanded_outputs(produces: Produces, read: Iterable[str]) -> dict[str, bool | None]:
    """``produces`` with each output ``read`` names that it does not keep made for its readers and not kept."""
    return dict(produces) | {
        name: Custody.NOT_KEPT.stored for name in sorted(read) if custody(produces, name) is not Custody.KEPT
    }


def _unmade(produces: Produces, made: Collection[str]) -> dict[str, bool | None]:
    """``produces`` less the outputs ``made`` holds, for a later attempt of a result: a name it holds, and a prefix
    under which it holds an output; an output not made stays only below a prefix still to be made. ``summary`` is made
    by every attempt."""
    def unmade(name: str) -> bool:
        return custody(produces, name) is Custody.NOT_MADE

    left = {
        name: value for name, value in produces.items()
        if unmade(name) or not (any(item.startswith(name) for item in made) if name.endswith("/") else name in made)
    }
    left = {
        name: value for name, value in left.items()
        if not unmade(name) or any(
            prefix.endswith("/") and name.startswith(prefix) and not unmade(prefix) for prefix in left
        )
    }
    if all(unmade(name) for name in left):
        return {}
    return {SUMMARY: Custody.KEPT.stored, **left}


def _later_attempt(
    produces: Produces, result: PublishedSuccess, view: ResultView, viewed: Collection[str] = (),
    host: HostFacts | None = None,
) -> dict[str, bool | None] | None:
    """What a later attempt of an Evaluate's ``result`` makes when its reading lacks an output ``produces`` names
    (`_unmade`); None when it has each, an output the Host may hold included. An output a window shows, one of
    ``viewed``, counts as made not kept only while ``host`` holds it: no reader waits on a reservation for it."""
    if not produces:
        return None
    kept: set[str] = set()
    held: set[str] = set()

    def unmade() -> dict[str, bool | None] | None:
        left = _unmade(produces, kept)
        made = all(name == SUMMARY or name in held or custody(left, name) is Custody.NOT_MADE for name in left)
        return None if made else left

    for item in read_result(view, result.ref, host).items("states"):
        if item.state == "kept":
            kept.add(item.product.name)
        elif item.product.name not in viewed or item.state == "held":
            held.add(item.product.name)
        if unmade() is None:
            return None
    return unmade()


def _unresolved_input(
    candidate: _Candidate, view: ResultView, host: Callable[[RequestId], HostFacts],
) -> Refusal | None:
    """Why a run cannot read the items it names of a result outside its submission, as its worker would read them: an
    item no attempt of the result kept and the Host does not hold, or that none made, is not kept. ``host`` is asked
    only of a result with an item not kept."""
    for read in candidate.reads:
        pin = {read.producer: candidate.retained[read.producer]}
        try:
            found = resolve(read, view, at=pin)
            if any(isinstance(item, OutputNotKept) for item in found):
                found = resolve(read, view, host(read.producer), at=pin)
        except OSError as error:
            _refuse_trash(error)
            raise
        missing = tuple(
            name for item in found if isinstance(item, (OutputNotKept, NoSuchOutput))
            for name in (item.outputs if isinstance(item, OutputNotKept) else (item.output,))
        )
        if missing:
            return OutputNotKept(producer=read.producer, outputs=missing)
        if (refusal := next((item for item in found if isinstance(item, Refusal)), None)) is not None:
            return refusal
    return None


def _demanded(
    candidates: Sequence[AdmissionItem | _Candidate], decided: Sequence[AdmissionItem | _Candidate],
    reused: Mapping[str, PublishedSuccess], view: ResultView,
) -> set[str]:
    """The reused producers, by candidate id, whose result has an output the Store does not keep and which a run
    admitted to execute or to settle later reads."""
    not_kept = {job_id for job_id, result in reused.items() if read_result(view, result.ref).not_kept()}
    admitted = {candidate.id for candidate in decided if isinstance(candidate, _Candidate)}
    return {
        edge.job_id
        for candidate in candidates if isinstance(candidate, _Candidate) and candidate.id in admitted
        for edge in candidate.edges if not edge.authenticated_completion and edge.job_id in not_kept
    }


def _unreadable_producers(
    candidates: Sequence[AdmissionItem | _Candidate], decided: Sequence[AdmissionItem | _Candidate],
    reused: Mapping[str, PublishedSuccess], view: ResultView,
) -> set[str]:
    """The reused Evaluates, by candidate id, whose detail cannot be read and which a run admitted to execute or to
    settle later reads."""
    admitted = {candidate.id for candidate in decided if isinstance(candidate, _Candidate)}
    read = {
        edge.job_id
        for candidate in candidates if isinstance(candidate, _Candidate) and candidate.id in admitted
        for edge in candidate.edges if not edge.authenticated_completion and edge.job_id in reused
    }
    return {
        job_id for job_id in read
        if reused[job_id].receipt.evaluation_manifest is not None and isinstance(view.detail(reused[job_id].ref), UNREAD)
    }


_NOTHING_HELD: HeldState = {"requests": {}, "bytes": 0, "failed_bytes": 0}


def predicted_sizes(
    snapshot: JobsEvidence, history: Mapping[str, Sequence[dict[str, Any]]], view: ResultView,
) -> Callable[[_Candidate], Mapping[str, int]]:
    """Each output's predicted bytes for a run: the size its kind declares (an Evaluate's, from its plan), else that
    recorded in its request's last receipt, else in its run's previous result, both from the admission's own Host
    read; a run never made predicts nothing."""
    ours = {row["id"] for rows in history.values() for row in rows}
    made = {
        address: row for row in cast(list[dict[str, Any]], snapshot["jobs"])
        if row["id"] in ours and row["state"] == "succeeded" and (address := row["data"].get("run_key")) is not None
    }

    def sizes(candidate: _Candidate) -> Mapping[str, int]:
        if candidate.sizes:
            return candidate.sizes
        latest = next((row for row in reversed(history.get(candidate.request, ())) if row["state"] == "succeeded"), None)
        try:
            standing = (
                view.job_standing(latest) if latest is not None
                else view.standing(candidate.request, ref) if (ref := view.authored_ref(candidate.request)) is not None
                else view.job_standing(previous) if (previous := made.get(candidate.run_key)) is not None
                else None
            )
        except (KeyError, OSError, ValueError):
            return {}
        if standing is None or isinstance(standing, (*UNREAD, ResultRemoved)):
            return {}
        return {
            role: sum(product.recorded.size for product in members)
            for role, members in standing.success.products.items()
        }

    return sizes


def _declared_sizes(candidate: _Candidate) -> Mapping[str, int]:
    return candidate.sizes


def _within_volumes(
    decided: list[AdmissionItem | _Candidate], store: Path, host_root: Path, *,
    held: Callable[[], HeldState] = lambda: _NOTHING_HELD,
    sizes: Callable[[_Candidate], Mapping[str, int]] = _declared_sizes,
) -> list[AdmissionItem | _Candidate]:
    """``decided`` with the runs of every step the volumes cannot take refused; `_built` refuses the runs that read one.

    Each volume has one running figure of free bytes for the submission. Each step in turn, in plan order, charges the
    ``sizes`` of what its runs that start make: each output kept to the Store's volume, and each not kept to the Host
    root's, as do the bytes the Host holds now, which ``held`` reads when a run may make an output not kept. Each may
    execute, so their sum bounds the peak of what the Host holds. The worker checks each output's exact size before
    writing it."""
    runs = [candidate for candidate in decided if isinstance(candidate, _Candidate) and _charged(candidate)]
    predicted = {candidate.id: sizes(candidate) for candidate in runs}
    steps: dict[tuple[str, str], list[int]] = {}
    for candidate in runs:
        charge = steps.setdefault(_step(candidate), [0, 0])
        for name, size in predicted[candidate.id].items():
            match _custody(candidate, name):
                case Custody.KEPT:
                    charge[0] += size
                case Custody.NOT_KEPT:
                    charge[1] += size
    held_now = held() if any(not_kept for _, not_kept in steps.values()) or any(
        _is_light_request(candidate.request) for candidate in runs
    ) else _NOTHING_HELD
    space = _VolumeSpace()
    space.draw(host_root, held_now["bytes"])
    scratch = held_now["bytes"]
    refused: dict[tuple[str, str], NoSpace] = {}
    for (variant, step), (kept, not_kept) in steps.items():
        if space.take((store, kept), (host_root, not_kept)):
            scratch += not_kept
            continue
        refused[variant, step] = NoSpace(
            kept=kept, store=max(space.free(store), 0), held=scratch + not_kept,
            host=max(space.free(host_root) + scratch, 0), failed=held_now["failed_bytes"],
            outputs=_read_elsewhere(runs, predicted) if space.free(store) < kept else (),
            at=Place(variant=variant, step=step),
        )
    gone: dict[str, JsonObject | str] = {
        candidate.id: refusal.model_dump(mode="json") for candidate in runs
        if (refusal := refused.get(_step(candidate))) is not None
    }
    return [
        _rejected(candidate.run_key, gone[candidate.id])
        if isinstance(candidate, _Candidate) and candidate.id in gone else candidate
        for candidate in decided
    ]


def _charged(candidate: _Candidate) -> bool:
    """Whether the volume check charges a run: an Evaluate or a light run."""
    return _is_evaluate(candidate) or _is_light_request(candidate.request)


def _is_evaluate(candidate: _Candidate) -> bool:
    return outputs.kind_of(candidate.request) == "evaluate"


def _step(candidate: _Candidate) -> tuple[str, str]:
    return candidate.data["scenario_id"], candidate.data["stage_id"]


def _custody(candidate: _Candidate, name: str) -> Custody:
    """What a run that starts does with its output ``name``: an Evaluate as its ``produces`` says; a light run keeps
    every output, or none when its node is not kept."""
    if _is_evaluate(candidate):
        return custody(candidate.produces, name)
    return Custody.KEPT if candidate.keep else Custody.NOT_KEPT


def _read_elsewhere(runs: Sequence[_Candidate], predicted: Mapping[str, Mapping[str, int]]) -> tuple[KeptOutput, ...]:
    """What ``runs`` would keep that runs of other steps among them read, and so could be made for those runs and not
    kept: each output an Evaluate keeps that a light run reads, but its ``summary``, which is always kept; and each
    output of an Analyze node kept that a light run of another step reads."""
    by_id = {candidate.id: candidate for candidate in runs}
    read_by_other = {
        edge.job_id for reader in runs if _is_light_request(reader.request) for edge in reader.edges
        if (producer := by_id.get(edge.job_id)) is not None and _step(producer) != _step(reader)
    }
    return tuple(
        KeptOutput(run=candidate.run_key, output=name, size=size)
        for candidate in runs
        if _is_evaluate(candidate) or candidate.id in read_by_other and outputs.kind_of(candidate.request) == "analyze"
        for name, size in predicted[candidate.id].items()
        if _custody(candidate, name) is Custody.KEPT
        and (name in candidate.read and name != SUMMARY if _is_evaluate(candidate) else True)
    )


def _rejected(run_key: str, reason: JsonObject | str) -> AdmissionItem:
    return AdmissionItem(run_key=run_key, disposition="rejected", reason=reason)


class _CannotStart(ValueError):
    """Why a row that would start cannot: the reason its admission item gives."""


@dataclass(frozen=True)
class _Candidate:
    """A selected row before its launch exists: what deciding whether it is reused reads, and how to build the job it
    starts. Building binds its request and writes its documents to the Store, so only a row that starts is built."""

    run_key: str
    id: str
    request: RequestId
    data: dict[str, Any]
    build: Callable[[_Candidate], Job]
    """The job this row starts, with these inputs; raises `_CannotStart`."""
    edges: tuple[Edge, ...] = ()
    excluded: Mapping[RequestId, ExcludedProduct] = field(default_factory=dict)
    retained: Mapping[RequestId, ContentObjectRef] = field(default_factory=dict)
    """The Store receipt of each result outside its submission that a light run or an Evaluate of a synthesized Model
    reads and that is not a live or reserved job on the Host; such a result has no edge."""
    reads: tuple[Read, ...] = ()
    """The items a light run reads of each result outside its submission, ``retained``, whose items it names."""
    synthesized: RunKey | None = None
    """The Synthesize row whose Model an Evaluate reads, the key its pinned receipt names."""
    held: HeldTrainSubject | None = None
    checkpoints: tuple[BoundMember, ...] = ()
    """A light run's exact checkpoint input, bound at admission."""
    closure: EvaluationClosure | None = None
    """The closure of the gaps of a light run's checkpoint series, bound at admission."""
    awaited: _CheckpointRead | None = None
    """A light run's exact checkpoint input on a Train in the submission, resolved once that Train is reused."""
    terminal: TerminalTrainSubject | None = None
    last_checkpoint: RequestId | None = None
    """The Train whose last checkpoint an Evaluate reads."""
    checkpoint: ProductRef | None = None
    """The Train whose last checkpoint a Train continues from."""
    start: StoreTrainStart | None = None
    """The Store start of a Train whose predecessor's last checkpoint resolved at admission."""
    dataset_receipts: Mapping[RequestId, ContentObjectRef] = field(default_factory=dict)
    again: bool = False
    project_root: Path | None = None
    keep: bool = True
    """Whether the Store keeps a light run's outputs."""
    sizes: Mapping[str, int] = field(default_factory=dict)
    """The bytes of each output an Evaluate that starts can make, from its plan."""
    produces: Produces = field(default_factory=dict)
    """What an Evaluate that starts makes: what its step marks kept and what its readers in the submission name."""
    read: frozenset[str] = frozenset()
    """The outputs of an Evaluate that light runs in the submission read."""
    viewed: frozenset[str] = frozenset()
    """The outputs of an Evaluate that a window shows: made again when the Host no longer holds them."""

    def job(self) -> Job:
        job = self.build(self)
        assert job.id == self.id
        launch = replace(job.launch, project_root=str(self.project_root)) if self.project_root is not None else job.launch
        return replace(job, launch=launch, edges=self.edges, data=job.data | self.data)


@dataclass(frozen=True)
class _Decision:
    """What an admission decided from one compile of the saved plan, before its reuse is decided."""

    current: SettledProjectPlan
    candidates: list[AdmissionItem | _Candidate]
    record: dict[str, Any]
    build: SharedBuild
    deferred: Mapping[str, _DeferredPin]
    """By consumer job, the read of a Train in the submission, bound once that Train is reused."""
    reuse: bool
    """Whether any current result may be reused; when not, every candidate is built."""
    unconfirmed: Mapping[str, RunKey] | None
    """The runs whose length the user has not stated, when an expansion was confirmed."""


def _built(candidates: Sequence[AdmissionItem | _Candidate], decision: _Decision) -> list[AdmissionItem]:
    """Each of ``candidates``, what was decided of ``decision``'s runs, in order, with its job; a run that cannot start
    rejected. Every run whose edge names a run of ``decision`` that does not start here is rejected with it: the one
    place a rejection reaches the runs that read the rejected one. What the jobs import is in the Store when this
    returns."""
    items = []
    unstarted = {
        candidate.id for candidate in decision.candidates if isinstance(candidate, _Candidate)
    } - {candidate.id for candidate in candidates if isinstance(candidate, _Candidate)}
    for candidate in candidates:
        if isinstance(candidate, AdmissionItem):
            items.append(candidate)
            continue
        if any(edge.job_id in unstarted for edge in candidate.edges):
            unstarted.add(candidate.id)
            items.append(_rejected(candidate.run_key, "cannot_run /inputs: a run it reads cannot start."))
            continue
        try:
            job = candidate.job()
        except _CannotStart as error:
            unstarted.add(candidate.id)
            items.append(_rejected(candidate.run_key, str(error)))
            continue
        items.append(AdmissionItem(run_key=candidate.run_key, job=job, force_execution=candidate.again))
    decision.build.commit()
    return items


class _VolumeSpace:
    """The bytes a submission may still write on each volume it writes to: one running figure per volume, read when a
    run first counts against it, and drawn on by every run that counts against that volume."""

    def __init__(self) -> None:
        self._free: dict[int, int] = {}

    def _volume(self, path: Path) -> int:
        while not path.exists():
            path = path.parent
        device = os.stat(path).st_dev
        if device not in self._free:
            self._free[device] = free_space(path)
        return device

    def free(self, path: Path) -> int:
        return self._free[self._volume(path)]

    def draw(self, path: Path, size: int) -> None:
        """Count ``size`` bytes against ``path``'s volume, whether or not it has them."""
        self._free[self._volume(path)] -= size

    def take(self, *sizes: tuple[Path, int]) -> bool:
        """Count each size against its path's volume if every volume has them all; else count none."""
        for path, size in sizes:
            self.draw(path, size)
        if all(self.free(path) >= 0 for path, _ in sizes):
            return True
        for path, size in sizes:
            self.draw(path, -size)
        return False



@dataclass(frozen=True)
class _CheckpointRead:
    """An exact-checkpoint input ``key`` on ``role`` that reads ``updates`` of the Train request ``request``: one
    update, or a series, which records the updates its Train did not save as gaps."""

    role: str
    key: str
    request: RequestId
    updates: tuple[int, ...]
    series: bool


@dataclass(frozen=True)
class _DeferredPin:
    """A consumer's read of the checkpoints of a Train in its submission, bound once that Train is reused."""

    role: str
    read: Read
    gaps: bool


def can_resume_job(job: dict[str, Any]) -> bool:
    return (
        not job["continued"]
        and job["request"].startswith("train:")
        and can_resume_attempt(job["state"], job.get("checkpoint"), job["delivery"])
    )


def _is_studio_job(row: dict[str, Any]) -> bool:
    return "run_key" in row["data"]


def _is_studio_submission(submission: dict[str, Any]) -> bool:
    record = submission["record"]
    return (
        isinstance(record.get("project"), str)
        and "continues" in record
        and (record["continues"] is None or isinstance(record["continues"], str))
        and isinstance(record.get("runs"), dict)
    )


def _submission_actor(record: dict[str, Any]) -> StudioSubmissionActor | None:
    if (actor := record.get("actor")) is not None:
        return StudioSubmissionActor.model_validate(actor)
    return None


def _project_submission(response: dict[str, Any]) -> StudioJobSubmission:
    record = response["record"]
    items = response["items"]
    if (command := record.get("command")) and command.get("kind") in {
        "canonical_train", "canonical_evaluate",
    }:
        by_key = {item["run_key"]: item for item in items}
        items = [by_key[key] for key in command["requests"]]
    return StudioJobSubmission(
        id=response["id"],
        token=response["token"],
        project_id=record["project"],
        actor=_submission_actor(record),
        target=attempt_target(record.get("target")),
        items=[
            StudioSubmissionItem(
                run_key=item["run_key"],
                job_id=item.get("job_id")
                or record["runs"].get(item["run_key"], {}).get("reused_job_id"),
                disposition=item["disposition"],
                reason=item.get("reason"),
            )
            for item in items
        ],
    )


def _project_event(
    event: Mapping[str, Any],
    *,
    activity: StudioActivityJob | None = None,
    detail: bool = True,
) -> StudioJobEvent:
    kind = event["kind"]
    if kind in _HOST_ONLY_EVENTS | _CHECKPOINT_ACTIVITY_EVENTS:
        detail = False
    data = event["data"] if detail else {}
    if kind == "result":
        data = {
            key: value for key, value in data.items()
            if key not in {"completion", "model_product", "store_success", "store_publication_error"}
        }
    return StudioJobEvent(
        cursor=event["cursor"],
        job_id=event["job_id"],
        project_id=event["project"],
        request_id=event["request"],
        kind=kind if detail else "activity",
        data=data,
        activity=activity,
    )


def _seen_key(job_id: str) -> str:
    return f"activity/seen/{job_id}"


def counted(count: int, noun: str) -> str:
    """``count`` of ``noun``, as a status says it."""
    return f"{count} {noun}{'s' * (count != 1)}"


def listed(names: Sequence[str]) -> str:
    """``names`` in a sentence: ``a``, ``a and b``, ``a, b and c``."""
    return " and ".join((", ".join(names[:-1]), names[-1])) if len(names) > 1 else "".join(names)


def admission_steps(
    plan: ProjectPlan, asked: Collection[StepAt], trains: Collection[StepAt] = (),
) -> frozenset[StepAt]:
    """The steps an admission of ``asked`` waits for: they and the steps they read, and for each Train step of
    ``trains``, the steps of every variant that read it directly and the steps those read."""
    readers = [
        (variant, name) for variant, project in plan.variant_projects.items() for name in project.steps
        if trains and not set(trains).isdisjoint(authored_sources(plan.variant_projects, variant, name))
    ]
    return frozenset(at for step in (*asked, *readers) for at in plan.closure(step))


def _planned_demand(plan: ProjectPlan, request: RequestId) -> set[int] | None:
    """The updates of Train ``request`` that the rows and elements reading it select by number; None for none."""
    catalog: set[int] = set()
    found = False
    trains = (
        run.key for at in plan.holding_steps((request,)) for run in plan.runs_of((at,)) if run.request_id == request
    )
    for reader in {reader: None for train in trains for reader in plan.readers_of(train)}:
        if isinstance(reader, ElementKey):
            references = (
                reference for binding in plan.inputs_of(reader) if isinstance(reference := binding.member.reference, ProductRef)
                and reference.role == "checkpoint" and isinstance(reference.select, BatchMember)
            )
        elif isinstance(run := plan.row(reader), PlannedRun) and (planned := run.inputs.get("subject")) is not None:
            references = (planned.member.reference,)
        else:
            continue
        for reference in references:
            if not isinstance(reference, ProductRef) or reference.request_id != request:
                continue
            if isinstance(reference.select, BatchSetMember):
                catalog.update(reference.select.batches)
                found = True
            elif isinstance(reference.select, BatchMember):
                catalog.add(reference.select.batch)
                found = True
    return catalog if found else None


def _row_problem(plan: ProjectPlan, key: RunKey) -> RunProblem | ProjectDiagnostic | None:
    """The first Problem that keeps row ``key`` from running: its own, else the first of the plan's on it."""
    row = plan.row(key)
    if row is not None and row.problems:
        return row.problems[0]
    return next((problem for problem in plan.row_problems(key) if problem.element is None), None)


def attempt_evidence(attempt: Mapping[str, Any], *, project: str) -> tuple[str, str, ContentObjectRef]:
    """The kind, state and collectable Store evidence of an observed attempt.

    A succeeded Train or Evaluate is collected by its receipt; any other Train by the entry it last published.
    """
    kind = attempt["request"].partition(":")[0]
    state = attempt["state"]
    outcome = attempt["outcome"]
    if attempt["project"] != project or (outcome is not None and (
        not isinstance(outcome, dict) or outcome.get("outcome") != state
    )):
        raise JobConflict("Collection requires an exact Jobs observation.")
    if state == "succeeded" and kind in {"train", "evaluate"}:
        return kind, state, ContentObjectRef.model_validate(outcome.get("store_success"))
    if kind == "train" and state != "succeeded" and attempt.get("train_entry") is not None:
        return kind, state, ContentObjectRef.model_validate(attempt["train_entry"])
    raise JobConflict("Only a successful Train or Evaluate, or a Train with a published checkpoint, can be collected.")


def _verify_evaluate_receipt(attempt: Mapping[str, Any], success: Success) -> None:
    from feedbax.persistence.canonical_evaluate import evaluation_manifest_id

    observed = JobReceipt.model_validate(attempt["outcome"]["receipt"])
    manifest = success.evaluation_manifest
    if (
        success.attempt != attempt["id"] or success.request.id != attempt["request"] or manifest is None
        or (observed.manifest_id, observed.manifest_sha256)
        != (evaluation_manifest_id(attempt["id"]), manifest.sha256)
    ):
        raise JobConflict("Evaluate observation differs from its exact Store receipt.")


def take_custody(
    source: StoreEndpoint, attempt: Mapping[str, Any], *, project: str, store: Path,
    progress: Callable[[StoreTransferProgress], None] | None = None,
) -> ContentObjectRef:
    """Copy and verify one attempt's content into ``store``, returning what was taken; it reads no project and no registry.

    A live Train is taken at the source's current entry, which can be newer than the observed one. A succeeded Train
    also brings its final entry, so ``store`` holds every checkpoint it published. The destination Store answers what
    custody is already held, so a repeat transfers nothing.
    """
    from feedbax.persistence.effective_success import SuccessView
    from feedbax.persistence.store_sync import collect_success
    from feedbax.persistence.train_job import collect_train_job, held_train_job_ref

    kind, state, ref = attempt_evidence(attempt, project=project)
    if attempt["data"].get("manifest_root") != str(source.root):
        raise JobConflict("Collection requires an exact Jobs observation from its source Store.")
    attempt_id, request_id = attempt["id"], attempt["request"]
    destination = ImmutableArtifactBlobProvider(store)
    if state != "succeeded":
        if state not in _LIVE_STATES and held_train_job_ref(destination, attempt_id) == ref:
            return ref
        return collect_train_job(
            source, destination, attempt=attempt_id, request_id=request_id,
            expected=None if state in _LIVE_STATES else ref, progress=progress,
        ).object_ref
    view = SuccessView(destination)
    held = view.attempt_ref(attempt_id)
    if held is None:
        collect_success(
            source, destination, ref, attempt=attempt_id, request_id=request_id,
            expected_target=attempt_target(attempt["data"].get("target")),
            verify=_require_train_continuation if kind == "train" else partial(_verify_evaluate_receipt, attempt),
            progress=progress,
        )
    elif held != ref:
        raise JobConflict("The destination Store holds different evidence for this attempt.")
    else:
        view.read_owned_success(ref)
    if kind == "train" and (entry := attempt.get("train_entry")) is not None:
        final = ContentObjectRef.model_validate(entry)
        if held_train_job_ref(destination, attempt_id) != final:
            collect_train_job(source, destination, attempt=attempt_id, request_id=request_id, expected=final, progress=progress)
    return ref


def _require_train_continuation(success: Success) -> None:
    if success.continuation is None:
        raise JobConflict("Collected Train success lacks its typed continuation.")


def _pinned_dependencies(job: dict[str, Any]):
    return (
        edge["binding"] for edge in job["edges"]
        if edge.get("authenticated_completion") and edge["satisfied"] and edge.get("binding") is not None
    )


def _evaluation_checkpoint_attempt(job: dict[str, Any]) -> StudioEvaluationCheckpointAttempt | None:
    detail = job["data"].get("placement_detail")
    if detail is None:
        return None
    placement = ValidationPlacement.model_validate({
        field: detail[field] for field in ValidationPlacement.model_fields if field in detail
    })
    return StudioEvaluationCheckpointAttempt.model_validate({
        "job_id": job["id"], "placement": placement, **job.get("checkpoint_progress", {}),
    })


def _best_subject(job: dict[str, Any], view: ResultView) -> StudioBoundBestSubject | None:
    from feedbax.persistence.canonical_evaluate import best_bound_rank, best_rank_metadata

    try:
        raw = job["launch"]["payload"]["canonical_request"]["checkpoint"]
        if raw.get("kind") != "best_rank":
            return None
        binding, = _pinned_dependencies(job)
        rank = BestRank.model_validate(raw)
        chosen = rank.candidates[best_bound_rank(rank, binding)]
        winner = view.read_receipt(TerminalTrainSubject.model_validate(binding["terminal"]).receipt).continuation
        assert winner is not None
        checkpoint = StudioTrainCheckpointSource(
            job_id=winner.provenance.run_id, request_id=chosen.reference.request_id,
            completed_updates=winner.clock.completed_updates,
        )
        return project_best_subject(
            rank, chosen, job["id"], checkpoint, best_rank_metadata(rank, binding)["candidates"],
        )
    except (KeyError, OSError, ValueError, TypeError):
        return None


def _committed_receipt(view: ResultView, request: RequestId) -> ContentObjectRef | None:
    """The authored receipt of ``request`` in the Store, when it is intact."""
    if (ref := view.authored_ref(request)) is None or isinstance(view.standing(request, ref), UNREAD):
        return None
    return ref


def _retained_standing(view: ResultView, request: RequestId, attempt: str) -> ResultStanding | None:
    """The standing of the success the Store holds for ``attempt`` of ``request``, if it holds an intact one."""
    if (ref := view.attempt_ref(attempt)) is None:
        return None
    standing = view.standing(request, ref)
    return None if isinstance(standing, UNREAD) or standing.success.attempt != attempt else standing


def _recorded_view(job: dict[str, Any]) -> ResultView | ResultNotKnown:
    """A view of the Store a job's record names, opened as a recorded path: never converted, and recording no
    damage."""
    try:
        return ResultView(Path(job["data"]["manifest_root"]), recorded=True)
    except StoreFormatError:
        return ResultNotKnown(_OTHER_FORMAT)
    except (OSError, ArtifactBlobCustodyError):
        return ResultNotKnown(_UNREADABLE_STORE)


_OTHER_FORMAT = "The Store is in a format only its own project converts."
_UNREADABLE_STORE = "The Store cannot be read."


def _recorded_result[T](
    view: ResultView | ResultNotKnown, job: dict[str, Any], read: Callable[[ResultView, dict], T],
) -> T | ResultNotKnown:
    """``read`` of ``job`` in a recorded Store's view, or why that Store's result is not known; another Store's rows
    are not affected."""
    if isinstance(view, ResultNotKnown):
        return view
    try:
        return read(view, job)
    except StoreFormatError:
        return ResultNotKnown(_OTHER_FORMAT)
    except OSError:
        return ResultNotKnown(_UNREADABLE_STORE)


def _collected_result(
    view: ResultView, job: dict[str, Any],
) -> tuple[bool | ResultRemoved | ObjectInTrash, dict | None]:
    """Whether the result a reused job retained is intact, with its receipt, when the attempt that made it has no row
    on this Host (it was collected from another): the Store's success for that attempt is the result."""
    attempt = job["outcome"]["retained_attempt"]
    standing = _retained_standing(view, job["request"], attempt)
    if standing is None:
        return view.removal(attempt) or False, None
    return True, standing.receipt.model_dump(mode="json")


def _result_intact(view: ResultView, job: dict[str, Any]) -> bool | ResultRemoved | ObjectInTrash:
    """Whether a succeeded job's result is intact, or how a removal took it or an object of it."""
    found = view.job_standing(job)
    if isinstance(found, (ResultRemoved, ObjectInTrash)):
        return found
    if isinstance(found, str):
        return False
    return (
        not job["request"].startswith("train:") or _verified_training_receipt(job, view) is not None
    )


def _evaluation_result(
    view: ResultView, standing: ResultStanding | str,
    held: Callable[[ImmutableArtifactBlobProvider, RequestId], HeldObjects | None],
) -> EvaluationResult:
    """The Evaluate result a reader opens, once its detail, which checks the objects the reader reads, is readable;
    ``held`` says what the Host holds of the outputs the Store does not keep."""
    from feedbax.persistence.canonical_evaluate import EvaluationResult

    if isinstance(standing, ObjectInTrash):
        raise Refused(standing)
    if isinstance(standing, str):
        raise JobConflict(f"The completed Evaluate receipt cannot be authenticated: {standing}")
    success = standing.success
    if (manifest := success.evaluation_manifest) is None:
        raise JobConflict("The result is not an Evaluate result.")
    if isinstance(detail := view.detail(standing.ref), ObjectInTrash):
        raise Refused(detail)
    if isinstance(detail, str):
        raise JobConflict(f"The completed Evaluate receipt cannot be authenticated: {detail}")
    (subject,) = success.inputs["subject"]
    return EvaluationResult(
        view.store.root, success.attempt, success.request.id, standing.receipt,
        manifest_object=manifest, subject_input=subject,
        reading=lambda facts: read_result(view, standing.ref, facts),
        held=lambda: held(view.store, success.request.id),
    )


def _retained_plan_attempt(
    view: ResultView, request: RequestId, ref: ContentObjectRef, observer: ProjectValidity | None, *, exact: bool,
) -> PlanJobAttempt | None:
    """Project the Store's current result, or None when its receipt is not valid for the request."""
    from feedbax.persistence.effective_success import PublishedSuccess

    def unread_attempt(attempt: str, failure: Unread) -> PlanJobAttempt:
        status, reason = _unread_status(failure)
        return PlanJobAttempt(
            attempt, status, None, None, reason, None, request_id=request, host_job=False,
            trash=failure if isinstance(failure, ObjectInTrash) else None,
        )

    try:
        standing = view.standing(request, ref)
    except (ValueError, KeyError):
        return None
    if isinstance(standing, UNREAD):
        return unread_attempt(view.receipt_attempt(ref) or ref.sha256, standing)
    success = standing.success
    clock = success.continuation.clock if success.continuation is not None else None
    progress = JobProgress(
        fraction=1, completed=clock.completed_updates, total=clock.completed_updates,
    ) if clock is not None else None
    published = PublishedSuccess(ref, success)
    try:
        validity = observer.inspect(view, published, exact=exact) if observer is not None else None
    except (OSError, KeyError, ValueError) as error:
        return unread_attempt(success.attempt, unread(error, f"Cannot assess the committed result: {error}"))
    evaluated = success.evaluation_manifest is not None
    return PlanJobAttempt(
        success.attempt, JobStatus.SUCCEEDED, None, progress, None, standing.receipt,
        checkpoint_source=standing.checkpoint_source,
        output_size_bytes=standing.evaluated_size,
        light_success=success if _is_light_request(request) else None,
        train_request=success.request if clock is not None else None,
        host_job=False,
        validity=validity, notice=ResultNotice(observer, view, published) if observer is not None else None,
        provenance=standing.provenance, request_id=request,
        target=success.target,
        evidence=standing.evidence if _is_light_request(request) else None,
        detail=ResultDetail(view, ref) if evaluated else None,
    )


def _verified_training_receipt(
    job: dict[str, Any], view: ResultView,
) -> tuple[JobReceipt, tuple[str, ...]] | None:
    """Authenticate the successful manifest named by this exact Host attempt, and name its numeric summary metrics."""
    try:
        receipt = JobReceipt.model_validate((job.get("outcome") or {}).get("receipt"))
        job_id = job["id"]
        if receipt.manifest_id != training_run_manifest_id(job_id):
            return None
        path = canonical_manifest_path("TrainingRunManifest", receipt.manifest_id, root=view.store.root)
        return receipt, view.keep(
            ("training manifest", job_id, receipt.manifest_sha256),
            lambda: _read_training_metric_names(path, receipt, job_id),
        )
    except (OSError, ValueError):
        return None


def _read_training_metric_names(path: Path, receipt: JobReceipt, job_id: str) -> tuple[str, ...]:
    with directory_chain(
        path.parent, create=False, error_factory=ValueError, context="training receipt"
    ) as directories:
        descriptor, _ = open_existing_file(
            path.name, dir_fd=directories[-1][1],
            rigor=SecurePathRigor.REGULAR_FILE_IDENTITY,
            error_factory=ValueError, context="training receipt",
        )
        with os.fdopen(descriptor, "rb") as stream:
            raw = stream.read()
        recheck_directory_chain(directories, error_factory=ValueError, context="training receipt")
    if sha256(raw).hexdigest() != receipt.manifest_sha256 or not raw.lstrip().startswith(b"{"):
        raise ValueError("The training manifest has changed.")
    manifest = load_manifest_bytes(raw)
    if (
        not isinstance(manifest, TrainingRunManifest)
        or (manifest.id, manifest.job_id, manifest.status) != (receipt.manifest_id, job_id, "completed")
    ):
        raise ValueError("The training manifest belongs to a different attempt.")
    return tuple(sorted(
        name for name, value in manifest.summary_metrics.items() if type(value) in (int, float)
    ))


def _train_checkpoint_source(job: dict[str, Any]) -> StudioTrainCheckpointSource | None:
    """The predecessor a Train attempt started from, as the Host recorded it where it bound the start."""
    source = job["data"].get("checkpoint_source")
    return StudioTrainCheckpointSource.model_validate(source) if source is not None else None


def _guard_violation(job: dict[str, Any]) -> GuardViolation | None:
    guard = ((job.get("outcome") or {}).get("error") or {}).get("guard")
    return GuardViolation.model_validate(guard) if guard is not None else None


def _job_progress(job: dict[str, Any]) -> JobProgress | None:
    """A job's progress, or None when it reports none of JobProgress's fields, as a record from before JobProgress does."""
    fields = {name: value for name, value in (job.get("progress") or {}).items() if name in JobProgress.model_fields}
    return JobProgress.model_validate(fields) if fields else None


_RAN_PHASES = frozenset({"running", "finalizing"})
"""The phases of an attempt that has started its work; before them a running attempt is starting."""


def _job_phase(job: dict[str, Any]) -> str | None:
    return (job.get("phase") or {}).get("phase")


def _running_since_ms(job: dict[str, Any]) -> int | None:
    phase = job.get("phase") or {}
    return phase.get("at_ms") if job["state"] in _LIVE_STATES and phase.get("phase") == "running" else None


def _unread_status(failure: ResultRemoved | ResultNotKnown | Unread) -> tuple[JobStatus, str | None]:
    """The status and reason of an attempt whose result cannot be read: removed, when a retirement removed it or the
    trash holds an object of it, which a restore puts back; not known, when its Store was not read; else corrupt, for
    ``failure``'s reason."""
    if isinstance(failure, str):
        return JobStatus.CORRUPT, failure
    if isinstance(failure, ResultNotKnown):
        return JobStatus.NOT_KNOWN, failure.reason
    return JobStatus.REMOVED, None


def _refuse_trash(error: Exception) -> str:
    """The text of a Store read that failed for one input of an admission; a read that met the trash refuses the
    admission with its removal."""
    if isinstance(failure := unread(error, str(error)), ObjectInTrash):
        raise Refused(failure) from None
    return failure


def _job_status(
    job: dict[str, Any], *, result: bool | ResultRemoved | ResultNotKnown | Unread,
) -> tuple[JobStatus, str | None]:
    """A job's status and reason; ``result`` says whether a succeeded job's result is intact, or how a retirement
    removed it, which removal holds an object of it, or why it cannot be read."""
    state = job["state"]
    outcome = job.get("outcome") or {}
    reason = outcome.get("reason") or (outcome.get("error") or {}).get("message")
    kind = job["request"].partition(":")[0]
    evaluate = kind == "evaluate"
    if state == "succeeded" and result is not True:
        label = {"train": "training", "evaluate": "evaluation"}.get(kind, kind)
        return _unread_status(f"The {label} receipt is missing or has changed." if result is False else result)
    if state == "assigned" or (state == "running" and _job_phase(job) not in _RAN_PHASES):
        return JobStatus.STARTING, reason
    if state == "queued":
        if _is_light_request(job["request"]):
            waiting = any(not edge["satisfied"] for edge in job["edges"])
            return JobStatus.QUEUED, "Waiting for producer results." if waiting else "Waiting for a light worker slot."
        if evaluate and any(
            edge.get("authenticated_completion") and not edge["satisfied"] for edge in job["edges"]
        ):
            launch = job.get("launch") or {}
            selector = ((launch.get("payload") or {}).get("canonical_request") or {}).get("checkpoint")
            if selector and selector.get("kind") == "best_rank":
                return JobStatus.QUEUED, "Waiting for all Best candidate Train results."
            reader = launch_checkpoint(job["request"], launch.get("payload") or {})
            if reader is not None and series_gaps(reader[1]):
                read = checkpoint_read(reader[1])
                assert read is not None and isinstance(read.items, Updates)
                updates = ", ".join(map(str, read.items.updates))
                return JobStatus.QUEUED, f"Waiting for Train checkpoint selection (requested updates {updates})."
            return JobStatus.QUEUED, "Waiting for the Train checkpoint."
        return JobStatus.QUEUED, "Waiting for an evaluation slot." if evaluate else "Waiting for a training slot."
    return JobStatus(state), reason


def active_plan_attempt(attempts: Sequence[PlanJobAttempt]) -> PlanJobAttempt | None:
    return next((attempt for attempt in reversed(attempts) if attempt.status in _ACTIVE_PLAN_STATUSES), None)


def saved_request_status(
    attempts: Sequence[PlanJobAttempt],
    *,
    success: PlanJobAttempt | None,
    refused: bool = False,
    changed: bool = False,
) -> tuple[JobStatus, str | None]:
    """Project a request's attempts to its status and the reason that names nothing typed elsewhere.

    A refused request's problems and a changed definition's place travel as typed references, so
    their reason is ``None``. A request whose latest result a retirement removed, with no other result, reads as one
    never run; one whose result has an object in the trash reads as removed, and its Problem names the removal.
    """
    if refused:
        return JobStatus.CANNOT_RUN, None
    live = active_plan_attempt(attempts)
    if live is not None:
        return live.status, live.reason
    if attempts and attempts[-1].status is JobStatus.REMOVED and attempts[-1].trash is None and success is None:
        attempts = ()
    if attempts:
        latest = attempts[-1]
        if latest.status is JobStatus.NOT_CHOSEN:
            return latest.status, latest.reason
        if success is not None and latest.status is not JobStatus.CORRUPT:
            notice = None
            if latest != success and latest.status is not JobStatus.REMOVED:
                notice = latest.reason or f"A later attempt was {latest.status.value.replace('_', ' ')}."
            if success.validity is not None:
                validity = validity_reason(success.validity)
                notice = " ".join(filter(None, (validity, notice))) or None
                if success.validity.state == "stale":
                    return JobStatus.STALE, notice
            return JobStatus.SUCCEEDED, notice
        return latest.status, latest.reason
    if changed:
        return JobStatus.STALE, None
    return JobStatus.NOT_RUN, None


def held_activity(attempt: Mapping[str, Any], store: Path) -> StudioActivityJob:
    """An attempt collected from a machine into ``store``: how it ended and why, as its custody record says, and how
    far it got, as its entry in ``store`` says, which is where a Resume starts. An attempt whose entry ``store`` does
    not hold, lost or interrupted before its first checkpoint was collected, got nowhere a Resume can start from; one
    whose entry is unreadable is corrupt."""
    from feedbax.persistence.train_job import read_named_train_job

    job = dict(attempt)
    if job["request"].startswith("train:") and job["state"] != "succeeded":
        try:
            entry = read_named_train_job(ImmutableArtifactBlobProvider(store), job["id"])
        except (OSError, ValueError) as error:
            failure = unread(error, "The run's collected checkpoint is unreadable.")
            status, reason = _unread_status(failure)
            activity = _project_activity(job, result=True, seen=True, earlier_definition=False, actor=None)
            return activity.model_copy(update={
                "status": status, "reason": reason, "can_resume": False, "allowed_actions": [],
                "trash": failure if isinstance(failure, ObjectInTrash) else None,
            })
        completed = entry.recovery.pointer.completed_updates if entry is not None else 0
        total = max(int((job.get("progress") or {}).get("total") or 0), completed)
        job["checkpoint"] = {"completed_updates": completed} if entry is not None else None
        job["progress"] = {"fraction": completed / total if total else 0, "completed": completed, "total": total}
    return _project_activity(job, result=True, seen=True, earlier_definition=False, actor=None)


def _project_activity(
    job: dict[str, Any],
    *,
    result: bool | ResultRemoved | ResultNotKnown | Unread,
    seen: bool,
    earlier_definition: bool,
    actor: StudioSubmissionActor | None,
    reused_receipt: dict | None = None,
) -> StudioActivityJob:
    """``result`` says whether a succeeded or reused job's result is intact, how a retirement removed it, which removal
    holds an object of it, or why its Store was not read."""
    state = job["state"]
    outcome = job.get("outcome")
    if state == "reused" and result is True:
        status, reason = JobStatus.SUCCEEDED, "Reused the retained result."
        outcome = {"outcome": "succeeded", "receipt": reused_receipt}
    elif state == "reused":
        status, reason = _unread_status("The retained result is unavailable." if result is False else result)
        outcome = None
    else:
        status, reason = _job_status(job, result=result)
    resumable = can_resume_job(job)
    if state == "stopping":
        actions = ["force"]
    elif state in _LIVE_STATES:
        actions = ["checkpoint", "force"] if job["request"].startswith("train:") else ["force"]
    else:
        actions = ["resume"] if resumable else []
    return StudioActivityJob(
        job_id=job["id"],
        project_id=job["project"],
        request_id=job["request"],
        kind=job["request"].partition(":")[0],
        continues=job.get("continues"),
        status=status,
        phase=_job_phase(job),
        reason=reason,
        can_resume=resumable,
        allowed_actions=actions,
        seen=seen,
        earlier_definition=earlier_definition,
        actor=actor,
        progress=_job_progress(job),
        running_since_ms=_running_since_ms(job),
        submitted_at_ms=job["submitted_at_ms"],
        ended_at_ms=job["ended_at_ms"],
        outcome=JobOutcome.model_validate(
            {key: value for key, value in outcome.items() if key in JobOutcome.model_fields}
        )
        if outcome is not None
        else None,
        result_removed_at_ms=int(result.at.timestamp() * 1000) if isinstance(result, ResultRemoved) else None,
        trash=result if isinstance(result, ObjectInTrash) else None,
        **{
            key: value
            for key, value in job["data"].items()
            if key in StudioActivityJob.model_fields and key not in {"actor", "kind", "submitted_at_ms", "ended_at_ms"}
        },
    )
