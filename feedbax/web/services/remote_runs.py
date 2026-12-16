"""Remote runs: one owner of machines and custody per app, and the reads and commands every backend shares.

The owner (``StudioRemoteRuns``) lives in the app's own backend and reads no project. It publishes one
versioned ``RemoteRunsState``; every read below is a pure function of that document. ``ProjectRemoteRuns``
is the part that reads projects, and runs in whichever backend serves the project: in process beside the owner,
or in an environment backend through the owner's control socket.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
import logging
from pathlib import Path
from threading import Condition, Event, Lock, Thread
from time import monotonic, time_ns
from typing import Any, Literal, Protocol
from uuid import UUID, uuid4


from feedbax.contracts.model_origin import ModelProductKey
from feedbax.contracts.refusal import NoFailedOpening, Refused
from feedbax.contracts.artifact_custody import ContentObjectRef, StoreTransferProgress
from feedbax.contracts.effective_success import attempt_predecessor
from feedbax.contracts.execution_target import (
    LOCAL_PROFILE, LOCAL_RUN_KINDS, LOCAL_TARGET_ID, SESSION_RUN_KINDS, CloseWhenIdle, ExecutionTargets, ReadyTarget,
    SessionTargetProfile, TargetOption,
)
from feedbax.contracts.request_refs import RequestId, RequestKind
from feedbax.contracts.jobs import (
    JobStatus, RemoteMachine, RemoteOpening, RemoteOpeningRow, RemoteQuoteRequest, RemoteRunsState,
    StopMode, StudioActivityJob, StudioJobEvent, StudioJobEventHistory, StudioEarlierJobs, StudioJobSnapshot, StudioJobStopItem,
    StudioMachineQuote, StudioMachineQuoteRow, StudioRemoteSession, StudioSavedMachineQuoteRequest, StudioVenueCursor,
    StudioSavedTrainKey, StudioSpending, StudioSpendingChange, StudioSubmissionActor, StudioVenueStream,
    RunPodAccountCandidate, RunPodAccountOutcome, RunPodAccountProblem, RunPodConnectMethod, RunPodEmailCode,
    RunPodEmailCodeSent, RunPodMachine, RunPodMachineAdded, RunPodMachineOffer, RunPodMachineOffers,
    RunPodNoAccount,
)
from feedbax.feeds import Journal
from feedbax.orchestration.project_lock import ProjectLock
from feedbax.orchestration.repo_snapshot import RepoSnapshotError
from feedbax.planner.project_plan import PlannedRun, RunKey
from feedbax.host.logs import LogPart
from feedbax.host.protocol import LIVE_STATES, JsonObject
from feedbax.contracts.train_guard import Guard
from feedbax.job_requests import JobConflict, ResumedRun
from feedbax.jobs import (
    JobService, held_activity, job_missing,
)
from feedbax.orchestration.session import (
    HeldAttempt, LiveSession, ProviderMachineObservation, SessionAuthorization, SessionDriver, SessionError,
    RecordsBehind, SessionRecord, SessionRequest, now_ms, recorded_held, recorded_live_sessions,
)
from feedbax.orchestration.delegation import Delegation
from feedbax.orchestration.session_jobs import (
    ApprovedRowStatus, ApprovedRunClosed, ApprovedRunVisibility, ApprovedSessionRuns,
    SessionJobs, continued_attempts, freeze_saved_delegation, queue_session_stops, recorded_failed_openings,
)
from feedbax.orchestration.targets import TargetRegistry
from feedbax.orchestration.venue_history import VenueHistory
from feedbax.project_environment import running_environment
from feedbax.project_folder import ProjectFolder, SettledProjectPlan
from feedbax.web.services.project_plan import MACHINES, VENUES, MachineFactsChanged, VenuesMoved, ProjectPlanRead, run_refusals, run_selection
from feedbax.web.services.runpod_connection import RunPodConnection


log = logging.getLogger("uvicorn.error")


@dataclass(frozen=True)
class StudioVenueQuote:
    hourly_microusd: int
    display_resources: JsonObject = field(default_factory=dict)


@dataclass(frozen=True)
class StudioVenue:
    driver: SessionDriver
    environment: str
    jobs: Callable[[SessionDriver, UUID], SessionJobs]
    authorization_seconds: int
    review_quote: Callable[[SessionRequest], StudioVenueQuote]
    seal_project: Callable[[Path], ProjectLock] | None = None
    offers: Callable[[], Sequence[RunPodMachineOffer]] | None = None
    """The machines a person may add on this venue, read from the provider when asked."""


class MachineStore(Protocol):
    """The machines a person added: their profiles, and adding one."""

    def profiles(self) -> tuple[SessionTargetProfile, ...]: ...

    def add(self, machine: RunPodMachine) -> str:
        """Keep ``machine`` and return its target."""
        ...


def _project_lock(venue: StudioVenue, root: Path | None) -> ProjectLock | None:
    """The uv project at ``root`` sealed for the venue; None for Studio's own runtime."""
    if root is None:
        return None
    if venue.seal_project is None:
        raise JobConflict(f"This machine cannot run the environment of {root / 'pyproject.toml'}.")
    try:
        return venue.seal_project(root)
    except (OSError, RepoSnapshotError, ValueError) as error:
        raise JobConflict(str(error)) from error


@dataclass(frozen=True)
class SpendSettled:
    """What a finished machine cost, from the provider's billing or from its billed time at the quoted rate."""

    microusd: int
    source: Literal["billed", "estimated"]


SessionSpend = Literal["held", "unused"] | SpendSettled
"""A machine's spending: its ceiling is still held, it never opened, or it finished."""


class SpendingApproval(Protocol):
    """How machine spending is approved, as the owner shows and changes it."""

    def spending(self) -> StudioSpending: ...

    def change_spending(self, change: StudioSpendingChange) -> None: ...


_BILL_TOLERANCE_MS = 60_000
"""How much of a machine's run its bill may leave out and still be taken as the machine's cost."""
_SETTLE_RETRY_MAX_SECONDS = 600


def estimated_cost_microusd(start_ms: int, end_ms: int, cutoff_ms: int, hourly_microusd: int) -> int:
    return max(0, min(end_ms, cutoff_ms) - start_ms) * hourly_microusd // 3_600_000


class RemoteRunsOwner(Protocol):
    """The commands of the one owner of remote runs; none of them reads a project."""

    @property
    def controllers(self) -> tuple[Path, ...]:
        """The session drivers' roots, whose records any backend reads (`recorded_held`, `recorded_live_sessions`)."""
        ...

    def state(self, after: int | None = None, wait: float = 0) -> RemoteRunsState | None:
        """The current document, or None when its version is still ``after`` after waiting up to ``wait`` seconds for
        it to move."""
        ...

    def follow(self, receive: Callable[[RemoteRunsState | None], None]) -> Callable[[], None]:
        """Send ``receive`` the current document and then each new one, until the returned function is called; None
        when the documents stop arriving, before they arrive again. ``receive`` runs on a thread of the follower's
        own, never within this call."""
        ...

    def quote_machine(self, body: RemoteQuoteRequest) -> StudioMachineQuote: ...

    def staged(self, quote_id: UUID, project: str) -> bool: ...

    def attest(self, quote_id: UUID, project: str) -> bool:
        """Ask for approval; False when this quote is already staged."""
        ...

    def stage(self, quote_id: UUID, delegation: Delegation) -> None: ...

    def acknowledge_opening(self, quote_id: UUID) -> None: ...

    def stop(self, job_ids: Sequence[str], mode: StopMode) -> list[StudioJobStopItem]:
        """Stop the jobs it owns on open machines; the others are not in the reply."""
        ...

    def resume(
        self, local: JobService, run: ResumedRun, job_id: str, token: str, *, until: int | None,
        guards: tuple[Guard, ...], actor: StudioSubmissionActor,
    ) -> StudioActivityJob | None:
        """Resume as ``run`` on the machine to update ``until`` under ``guards``, or None when the job is not on a reachable
        machine.

        Refuses an attempt that an approved Resume continues on another machine.
        """
        ...

    def acknowledge(self, local: JobService, job_id: str) -> StudioActivityJob | None:
        """Mark an observed job seen, or None when no machine holds it."""
        ...

    def dismiss_opening(self, project: str, store: Path, key: RunKey) -> tuple[RequestId, ...]:
        """End the row ``key`` of the failed openings of ``project`` for ``store``; the requests of the rows ended."""
        ...

    def close(self, session_id: UUID) -> None: ...

    def change_spending(self, change: StudioSpendingChange) -> None:
        """Change how machine spending is approved, with the owner's Touch ID."""
        ...

    def send_runpod_email_code(self, body: RunPodEmailCode) -> RunPodEmailCodeSent | RunPodAccountProblem:
        """Ask RunPod to email a sign-in code."""
        ...

    def check_runpod_account(self, method: RunPodConnectMethod) -> RunPodAccountCandidate | RunPodAccountProblem:
        """Read the RunPod account a connect method reaches, and hold its key unkept as a candidate."""
        ...

    def connect_runpod_account(self, candidate: UUID) -> RunPodAccountOutcome:
        """Keep a checked candidate's key and compose its venue."""
        ...

    def disconnect_runpod_account(self) -> RunPodAccountOutcome:
        """Forget the RunPod key and drop its venue."""
        ...

    def runpod_machine_offers(self) -> RunPodMachineOffers | RunPodNoAccount:
        """The GPU types a person may add as RunPod machines, read from RunPod now."""
        ...

    def add_runpod_machine(self, machine: RunPodMachine) -> RunPodMachineAdded: ...

    def venue_history(
        self, stream: StudioVenueStream, *, after: int, through: int, projects: Sequence[str],
    ) -> StudioJobEventHistory: ...

    def venue_frame(self, job_id: str) -> JsonObject | None:
        """A machine's job's latest frame as last observed; None for a job no machine ran or one with no frame."""
        ...

    def venue_log(self, job_id: str, *, start: int | None, limit: int, wait: float) -> LogPart | None:
        """`limit` bytes of a machine's job's log as kept here, waiting up to `wait` seconds for a poll to keep bytes
        past `start`; None for a job no machine ran."""
        ...

    def venue_run_events(self, job_id: str) -> list[StudioJobEvent] | None:
        """A machine's job's events in order, as kept here whether or not its machine is open; None for a job no
        machine ran."""
        ...

    def live_sessions(self) -> tuple[UUID, ...]:
        """The sessions that keep Studio from being replaced: being approved, opening, open or closing."""
        ...


def remote_catalog(state: RemoteRunsState, kinds: Sequence[RequestKind]) -> ExecutionTargets:
    if set(kinds) - SESSION_RUN_KINDS:
        return ExecutionTargets(default=LOCAL_TARGET_ID, targets=(TargetOption(
            profile=LOCAL_PROFILE, run_kinds=LOCAL_RUN_KINDS, availability=ReadyTarget(state="ready"),
        ),))
    return state.catalog


def remote_snapshot(
    state: RemoteRunsState, held: Iterable[HeldAttempt], local: StudioJobSnapshot, *, project: str | None, now_ms: int,
) -> StudioJobSnapshot:
    """``local`` with the jobs machines report, each of them ``held`` as its custody record shows how it ended, and
    the machines."""
    jobs = {job.job_id: job for job in local.jobs}
    machines: list = list(local.sessions)
    machines.extend(state.queued)
    for machine in state.machines:
        for job in machine.jobs:
            if project is not None and job.project_id != project:
                continue
            current = jobs.get(job.job_id)
            if current is None or job.status == JobStatus.STOPPED and machine.reachable:
                jobs[job.job_id] = job
        if not machine.listed:
            continue
        end = machine.billing_end_ms if machine.billing_end_ms is not None else now_ms
        machines.append(machine.session.model_copy(update={
            "estimated_cost_microusd": estimated_cost_microusd(
                machine.billing_start_ms, end, machine.cutoff_ms, machine.session.hourly_microusd,
            ),
        }))
    for item in held:
        if project is None or item.project == project:
            jobs[str(item.attempt["id"])] = held_activity(item.attempt, item.store)
    return local.model_copy(update={
        "jobs": without_continued_resume(state, jobs.values()), "sessions": machines, "remote_version": state.version,
        "machine_catalog_version": state.catalog_version, "venue_cursors": list(state.cursors),
        "spending": state.spending, "runpod": state.runpod,
    })


def without_continued_resume(state: RemoteRunsState, jobs: Iterable[StudioActivityJob]) -> list[StudioActivityJob]:
    """``jobs``, with no Resume on one that a machine continues."""
    continued = remote_continued(state)
    return [
        job.model_copy(update={
            "can_resume": False, "allowed_actions": [action for action in job.allowed_actions if action != "resume"],
        }) if job.can_resume and job.job_id in continued else job for job in jobs
    ]


def _admitted_over(attempt: Mapping[str, Any] | None) -> ContentObjectRef | None:
    """The result an observed machine attempt was admitted over, as its job data states it (`predecessor_data`)."""
    return attempt_predecessor(attempt.get("data") or {}) if attempt is not None else None


def remote_continued(state: RemoteRunsState) -> set[str]:
    """The attempts a Resume on a machine continues, once approved and while its continuation can still be admitted:
    the machine's job, unless it ended unpublished, or an approved row no machine reports yet."""
    observed = {job.job_id for machine in state.machines for job in machine.jobs}
    continued = {
        job.continues for machine in state.machines for job in machine.jobs
        if job.continues is not None and not job.unpublished
    }
    continued.update(
        opening.continues for opening in state.openings
        if opening.continues is not None
        and any(row.status != JobStatus.FAILED and row.job_id not in observed for row in opening.rows)
    )
    return continued


@dataclass(frozen=True)
class RemoteRequestFacts:
    """What a status reads of one request from the machines: its attempts, and its approved rows, each with whether a
    machine reports the row's job."""

    attempts: tuple[StudioActivityJob, ...] = ()
    openings: tuple[tuple[RemoteOpeningRow, str, str | None, bool], ...] = ()
    """Each row, in the order approved, with its opening's profile, the attempt its opening resumes, and whether a
    machine reports its job."""

    def lifecycle(self) -> tuple[object, ...]:
        """The part of the facts whose change has the scope of a lifecycle event; a change of the rest is progress."""
        return (
            tuple((job.job_id, job.status, job.reason, job.continues, job.target, job.outcome) for job in self.attempts),
            tuple(
                (row.key, row.status, row.reason, row.job_id, profile, continues, observed)
                for row, profile, continues, observed in self.openings
            ),
        )


type RemoteFacts = Mapping[tuple[str, str], Mapping[RequestId, RemoteRequestFacts]]
"""By project and Store, each request's facts."""


def remote_opening(opening: ApprovedRunVisibility, *, stalled: bool = False) -> RemoteOpening:
    """An approved opening's rows as a window reads them; a ``stalled`` one says the machine has not taken them."""
    request = opening.request
    return RemoteOpening(
        session_id=request.id, profile=request.placement.profile, project=opening.project,
        store=str(opening.store), continues=opening.continues, rows=[
            RemoteOpeningRow(
                key=StudioSavedTrainKey.model_validate(row.key, from_attributes=True),
                request_id=row.request_id, status=row.status,
                reason=_OPENING_STALLED if stalled and row.status != JobStatus.FAILED else row.reason,
                opening_step=row.opening_step, job_id=row.job_id,
            )
            for row in opening.rows
        ],
    )


def remote_facts(
    state: RemoteRunsState | None, held: Iterable[HeldAttempt] = (), failed: Iterable[RemoteOpening] = (),
) -> RemoteFacts:
    """Each request's facts, by project and Store: the attempts the machines of live sessions in ``state`` report
    for it, and how each ``held`` one ended, which no Host here has a row for (a collected success is the Store's);
    and its approved rows, those of the ``failed`` openings first. A closed session's attempts are its held ones
    (`recorded_held`) and its approved rows those of its failed opening (`recorded_failed_openings`)."""
    machines = [machine for machine in state.machines if machine.phase != "closed"] if state is not None else []
    attempts: dict[tuple[str, str], dict[str, StudioActivityJob]] = {}
    for machine in machines:
        for job in machine.jobs:
            if (store := machine.stores.get(job.project_id)) is not None:
                attempts.setdefault((job.project_id, store), {})[job.job_id] = job
    for item in held:
        # How it ended, which a lost machine's last observation does not show.
        attempts.setdefault((item.project, str(item.store)), {})[str(item.attempt["id"])] = held_activity(
            item.attempt, item.store,
        )
    grouped: dict[tuple[str, str], dict[RequestId, tuple[list[StudioActivityJob], list[tuple[RemoteOpeningRow, str, str | None, bool]]]]] = {}
    for at, jobs in attempts.items():
        for job in jobs.values():
            grouped.setdefault(at, {}).setdefault(job.request_id, ([], []))[0].append(job)
    observed_ids = {job.job_id for machine in machines for job in machine.jobs}
    failed = tuple(failed)
    recorded = {entry.session_id for entry in failed}
    shown = [entry for entry in state.openings if entry.session_id not in recorded] if state is not None else []
    for entry in (*failed, *shown):
        for row in entry.rows:
            grouped.setdefault((entry.project, entry.store), {}).setdefault(row.request_id, ([], []))[1].append(
                (row, entry.profile, entry.continues, row.job_id in observed_ids),
            )
    return {
        at: {request: RemoteRequestFacts(tuple(jobs), tuple(rows)) for request, (jobs, rows) in requests.items()}
        for at, requests in grouped.items()
    }


def _positions(state: RemoteRunsState) -> dict[tuple[UUID, str], int]:
    return {(cursor.session_id, cursor.stream_id): cursor.cursor for cursor in state.cursors}


def remote_live(state: RemoteRunsState) -> bool:
    """Whether ``state`` has a session whose rows can still change: approved, opening, open or closing. A failed
    opening's rows change no more."""
    return (
        any(row.status != JobStatus.FAILED for opening in state.openings for row in opening.rows)
        or any(machine.phase != "closed" for machine in state.machines)
    )


def changed_requests(
    before: RemoteFacts, after: RemoteFacts,
) -> dict[tuple[str, str], tuple[frozenset[RequestId], frozenset[RequestId]]]:
    """By project and Store, the requests whose facts differ between ``before`` and ``after``: those whose lifecycle
    part differs, and those whose progress alone differs."""
    changed = {}
    for at in before.keys() | after.keys():
        old, new = before.get(at, {}), after.get(at, {})
        lifecycle, progress = set(), set()
        for request in old.keys() | new.keys():
            was, now = old.get(request, _NO_FACTS), new.get(request, _NO_FACTS)
            if was == now:
                continue
            (lifecycle if was.lifecycle() != now.lifecycle() else progress).add(request)
        if lifecycle or progress:
            changed[at] = frozenset(lifecycle), frozenset(progress)
    return changed


_NO_FACTS = RemoteRequestFacts()


def remote_project_attempts(facts: RemoteFacts, reviewed: SettledProjectPlan) -> tuple[StudioActivityJob, ...]:
    """The attempts of ``reviewed``'s project in its Store that ``facts`` hold."""
    held = facts.get((reviewed.project_id, str(reviewed.store_path)), {})
    return tuple(job for request in held.values() for job in request.attempts)


def remote_opening_rows(facts: RemoteFacts, reviewed: SettledProjectPlan) -> dict[RunKey, ApprovedRowStatus]:
    """The approved rows of ``reviewed`` that no machine reports yet, by the key of the row that makes the same
    request."""
    current = {run.key: run.request_id for run in reviewed.plan.runs}
    rows: dict[RunKey, ApprovedRowStatus] = {}
    for request, held in facts.get((reviewed.project_id, str(reviewed.store_path)), {}).items():
        for row, profile, continues, observed in held.openings:
            key = RunKey(row.key.variant, row.key.step, row.key.row)
            if current.get(key) != request:
                continue
            if observed:
                rows.pop(key, None)
            else:
                rows[key] = ApprovedRowStatus(
                    key, request, row.status, row.reason, row.opening_step, row.job_id, profile, continues,
                )
    return rows



_OPENING_STALLED = "The machine has not taken the runs yet. Retrying."


def _advanced_entries(rows: Sequence[JsonObject], custody: dict[str, str]) -> dict[str, str]:
    """The Train entry digest of each attempt whose published entry differs from what is held."""
    advanced = {}
    for row in rows:
        if row["state"] == "succeeded" or (entry := row.get("train_entry")) is None:
            continue
        digest = ContentObjectRef.model_validate(entry).sha256
        if custody.get(str(row["id"])) != digest:
            advanced[str(row["id"])] = digest
    return advanced


def _live_entries(rows: Sequence[JsonObject]) -> dict[str, str]:
    """The Train entry digest each live attempt last published."""
    return {
        str(row["id"]): ContentObjectRef.model_validate(entry).sha256
        for row in rows if row["state"] in LIVE_STATES and (entry := row.get("train_entry")) is not None
    }


def remote_job(state: RemoteRunsState, job_id: str) -> tuple[RemoteMachine, StudioActivityJob] | None:
    for machine in state.machines:
        for job in machine.jobs:
            if job.job_id == job_id:
                return machine, job
    return None


@dataclass
class _PendingRun:
    quote: StudioMachineQuote
    project: str
    keys: tuple[RunKey, ...]
    request: SessionRequest
    continues: str | None = None
    authorization: SessionAuthorization | None = None
    lock: Lock = field(default_factory=Lock)


@dataclass(frozen=True)
class _VenueObservation:
    record: SessionRecord
    jobs: tuple[StudioActivityJob, ...] = ()
    stores: dict[str, Path] = field(default_factory=dict)
    reachable: bool = False
    can_close: bool = False
    idle_since_ms: int | None = None
    provider: ProviderMachineObservation | None = None
    verified_cutoff_ms: int | None = None


@dataclass(frozen=True)
class _Composition:
    """The venues the owner runs on now, and what it derives from them; replaced whole when an account changes."""

    registry: TargetRegistry
    labels: dict[str, str]
    venues: dict[str, StudioVenue]
    openings: dict[str, ApprovedSessionRuns]
    history: dict[str, VenueHistory]

    @classmethod
    def of(cls, profiles: tuple[SessionTargetProfile, ...], venues: Iterable[StudioVenue]) -> _Composition:
        venues = tuple(venues)
        if any(venue.authorization_seconds <= 0 for venue in venues):
            raise ValueError("Machine approval requires a positive lifetime.")
        indexed = {venue.driver.provider.target: venue for venue in venues}
        return cls(
            TargetRegistry(profiles, (venue.driver.provider for venue in venues)),
            {profile.id: profile.label for profile in profiles}, indexed,
            {target: ApprovedSessionRuns(venue.driver, venue.jobs) for target, venue in indexed.items()},
            {target: VenueHistory(venue.driver) for target, venue in indexed.items()},
        )


@dataclass(frozen=True)
class _ProviderOutage:
    request: SessionRequest
    reason: str
    retry_at: float


class StudioRemoteRuns:
    """The one owner of remote runs in an app: machines, money, custody and the state document."""

    def __init__(
        self, profiles: Iterable[SessionTargetProfile], venues: Iterable[StudioVenue],
        *, attest: Callable[[StudioMachineQuote, SessionRequest], SessionAuthorization],
        spending: SpendingApproval | None = None, runpod: RunPodConnection | None = None,
        machines: MachineStore | None = None, controllers: Iterable[Path] = (),
        refresh_seconds: float = 0.75, provider_retry_seconds: float = 5,
    ) -> None:
        """``spending`` shows and changes how ``attest`` approves spending; without it, the window cannot change it.

        ``runpod`` connects the RunPod account and adds its venue to ``venues`` while it is connected.
        ``machines`` adds its profiles to ``profiles`` and keeps the RunPod machines a person adds.
        ``controllers`` are session drivers' roots whose live sessions count even while no venue of theirs is composed.
        ``refresh_seconds`` paces opening and observation; ``provider_retry_seconds`` paces outage probes.
        """
        self._fixed_profiles = tuple(profiles)
        self._controllers = tuple(root.resolve() for root in controllers)
        self._machines = machines
        self._fixed_venues = tuple(venues)
        self._account_venues: tuple[StudioVenue, ...] = ()
        self._compose_lock = Lock()
        self._composed = _Composition.of(self._profiles(), self._fixed_venues)
        self._runpod = runpod
        self._attest = attest
        self._spending = spending
        self.refresh_seconds = refresh_seconds
        self._provider_retry_seconds = provider_retry_seconds
        self._quotes: dict[UUID, _PendingRun] = {}
        self._lock = Lock()
        self._changed = Condition(self._lock)
        """Notified, under ``_lock``, each time ``_version`` moves."""
        self._observations: dict[UUID, _VenueObservation] = {}
        self._opening_errors: dict[UUID, str] = {}
        self._advancing: set[UUID] = set()
        self._reconciled_openings: set[str] = set()
        self._awaiting_ack: set[UUID] = set()
        self._visible_openings: tuple[ApprovedRunVisibility, ...] = ()
        self._unreachable: dict[str, _ProviderOutage] = {}
        self._settle_retries: dict[UUID, tuple[float, float]] = {}
        """For a session `_settle` could not close yet: when to try again, and the wait that preceded it."""
        self._catalog_version = 0
        self._version = 0
        self._transfer_progress: dict[tuple[UUID, str], StoreTransferProgress] = {}
        self._collecting: set[tuple[UUID, str]] = set()
        self._sessions: dict[UUID, tuple[SessionRecord, SessionJobs]] = {}
        self._document: RemoteRunsState | None = None
        self._collector: ThreadPoolExecutor | None = ThreadPoolExecutor(max_workers=8, thread_name_prefix="venue-collection")
        if runpod is not None:
            runpod.bind(self._compose_account, self._account_changed)
            runpod.start()

    @property
    def registry(self) -> TargetRegistry:
        return self._composed.registry

    @property
    def controllers(self) -> tuple[Path, ...]:
        """The session drivers' roots: those given, and those of the composed venues."""
        return tuple(dict.fromkeys((*self._controllers, *(venue.driver.root for venue in self._composed.venues.values()))))

    def _moved(self) -> None:
        """The document changed. Called under ``_lock``."""
        self._version += 1
        self._changed.notify_all()

    @property
    def _labels(self) -> dict[str, str]:
        return self._composed.labels

    def _profiles(self) -> tuple[SessionTargetProfile, ...]:
        return self._fixed_profiles + (self._machines.profiles() if self._machines is not None else ())

    @property
    def _venues(self) -> dict[str, StudioVenue]:
        return self._composed.venues

    @property
    def _openings(self) -> dict[str, ApprovedSessionRuns]:
        return self._composed.openings

    @property
    def _history(self) -> dict[str, VenueHistory]:
        return self._composed.history

    def _compose_account(self, venues: tuple[StudioVenue, ...]) -> None:
        assert self._runpod is not None and all(venue.driver.provider.target == self._runpod.target for venue in venues)
        target = self._runpod.target
        with self._compose_lock:
            self._account_venues = venues
            composed = _Composition.of(self._profiles(), (*self._fixed_venues, *venues))
            with self._lock:
                self._composed = composed
                self._reconciled_openings.discard(target)
                self._unreachable.pop(target, None)
                self._sessions = {
                    session: held for session, held in self._sessions.items() if held[0].launch.request.target != target
                }
                if target not in composed.venues:
                    self._observations = {
                        session: observation for session, observation in self._observations.items()
                        if observation.record.launch.request.target != target
                    }
                self._catalog_version += 1
                self._moved()

    def runpod_machine_offers(self) -> RunPodMachineOffers | RunPodNoAccount:
        """The GPU types a person may add as RunPod machines, read from RunPod now."""
        if self._runpod is None or self._machines is None:
            raise JobConflict("Studio cannot add machines here.")
        venue = self._venues.get(self._runpod.target)
        if venue is None or venue.offers is None:
            return RunPodNoAccount(state="no_account")
        return RunPodMachineOffers(offers=list(venue.offers()))

    def add_runpod_machine(self, machine: RunPodMachine) -> RunPodMachineAdded:
        if self._machines is None:
            raise JobConflict("Studio cannot add machines here.")
        with self._compose_lock:
            target = self._machines.add(machine)
            profiles = self._profiles()
            with self._lock:
                # The venues are unchanged, so their openings and history carry over.
                self._composed = replace(
                    self._composed, registry=TargetRegistry(profiles, (venue.driver.provider for venue in self._composed.venues.values())),
                    labels={profile.id: profile.label for profile in profiles},
                )
                self._catalog_version += 1
                self._moved()
        return RunPodMachineAdded(machine=target)

    def _account_changed(self) -> None:
        with self._lock:
            self._catalog_version += 1
            self._moved()

    def _account_in_use(self) -> bool:
        assert self._runpod is not None
        return bool(self.live_sessions(self._runpod.target))

    def live_sessions(self, target: str | None = None) -> tuple[UUID, ...]:
        """The sessions on ``target``, or on any venue, that are being approved, approved and not yet opened, opening,
        open or closing, as recorded: `observe` closes a session whose machine the provider reports off."""
        roots = self.controllers
        with self._lock:
            pending = tuple(self._quotes.values())
        live = [
            LiveSession(item.request, "approved") for item in pending
            if item.authorization is not None or item.lock.locked()
        ]
        for root in roots:
            live.extend(recorded_live_sessions(root, now_ms()))
        return tuple(dict.fromkeys(
            session.request.id for session in live if target is None or session.request.target == target
        ))

    def send_runpod_email_code(self, body: RunPodEmailCode) -> RunPodEmailCodeSent | RunPodAccountProblem:
        if self._runpod is None:
            raise JobConflict("Studio cannot connect a RunPod account here.")
        return self._runpod.send_email_code(body.email)

    def check_runpod_account(self, method: RunPodConnectMethod) -> RunPodAccountCandidate | RunPodAccountProblem:
        if self._runpod is None:
            raise JobConflict("Studio cannot connect a RunPod account here.")
        return self._runpod.check(method)

    def connect_runpod_account(self, candidate: UUID) -> RunPodAccountOutcome:
        if self._runpod is None:
            raise JobConflict("Studio cannot connect a RunPod account here.")
        return self._runpod.connect(candidate)

    def disconnect_runpod_account(self) -> RunPodAccountOutcome:
        if self._runpod is None:
            raise JobConflict("Studio cannot connect a RunPod account here.")
        return self._runpod.disconnect(self._account_in_use)

    def _provider_response(self, request: SessionRequest, error: Refused | None = None) -> None:
        with self._lock:
            previous = self._unreachable.get(request.target)
            reason = str(error) if error is not None else None
            if reason is not None:
                self._unreachable[request.target] = _ProviderOutage(request, reason, monotonic() + self._provider_retry_seconds)
            elif previous is not None:
                del self._unreachable[request.target]
            if (previous.reason if previous is not None else None) != reason:
                self._catalog_version += 1
                self._moved()

    def _retry_provider(self, target: str, venue: StudioVenue) -> None:
        with self._lock:
            outage = self._unreachable.get(target)
        if outage is None or outage.retry_at > monotonic():
            return
        try:
            venue.review_quote(outage.request)
        except Refused as error:
            self._provider_response(outage.request, error)
        except SessionError:
            # The provider answered, but could not confirm this quote.
            self._provider_response(outage.request)
        else:
            self._provider_response(outage.request)

    def quote_machine(self, body: RemoteQuoteRequest) -> StudioMachineQuote:
        if body.target == LOCAL_TARGET_ID:
            raise JobConflict("This Mac does not need approval.")
        profile = self.registry.require_session(body.target)
        venue = self._venues[profile.driver]
        request = self.registry.session_request(
            profile.id, session_id=uuid4(), environment=venue.environment,
            project=_project_lock(venue, Path(body.environment) if body.environment is not None else None),
        )
        try:
            offer = venue.review_quote(request)
        except Refused as error:
            self._provider_response(request, error)
            raise
        self._provider_response(request)
        if offer.hourly_microusd > 0 and request.maximum_microusd == 0:
            raise JobConflict("This machine has no budget.")
        now = time_ns() // 1_000_000
        quote = StudioMachineQuote(
            id=request.id, machine=profile.label, resources=request.resources | offer.display_resources,
            hourly_microusd=offer.hourly_microusd, ceiling_microusd=request.maximum_microusd,
            expires_at_ms=now + venue.authorization_seconds * 1_000,
            idle_timeout_seconds=request.lifecycle.seconds if isinstance(request.lifecycle, CloseWhenIdle) else None,
            idle_with_results="on", status="awaiting_authorization", rows=body.rows,
        )
        keys = tuple(RunKey(row.key.variant, row.key.step, row.key.row) for row in body.rows)
        if body.continues is not None and self._continuing(body.continues):
            raise JobConflict("This run is already resuming on a machine.")
        pending = _PendingRun(quote, body.project, keys, request, body.continues)
        with self._lock:
            self._quotes = {key: item for key, item in self._quotes.items() if item.quote.expires_at_ms > now}
            self._quotes[quote.id] = pending
        return quote

    def _continuing(self, attempt: str) -> bool:
        with self._lock:
            unpublished = {
                job.job_id for observation in self._observations.values() for job in observation.jobs if job.unpublished
            }
        return any(journal.continuing(attempt, unpublished) for journal in self._openings.values())

    def staged(self, quote_id: UUID, project: str) -> bool:
        return any(journal.staged(quote_id, project=project) for journal in self._openings.values())

    def attest(self, quote_id: UUID, project: str) -> bool:
        """Ask for approval once, and hold fresh decisions until their response is sent."""
        with self._lock:
            pending = self._quotes.get(quote_id)
        if pending is None:
            if self.staged(quote_id, project):
                return False
            raise JobConflict("Review the machine quote again.")
        if pending.project != project:
            raise JobConflict("Review the machine quote again.")
        with pending.lock:
            if self._openings[pending.request.target].staged(quote_id, project=project):
                return False
            if pending.authorization is not None:
                raise JobConflict("This machine is already being approved.")
            quote = pending.quote
            if quote.expires_at_ms <= time_ns() // 1_000_000:
                raise JobConflict("The machine quote has expired.")
            request = pending.request
            authorization = self._attest(quote.model_copy(deep=True), request.model_copy(deep=True))
            if (authorization.request_digest, authorization.expires_at_ms, authorization.ceiling_microusd) != (
                request.digest, quote.expires_at_ms, quote.ceiling_microusd,
            ):
                raise SessionError("Approval differs from the reviewed machine quote.")
            pending.authorization = authorization
            with self._lock:
                self._awaiting_ack.add(quote_id)
        return True

    def stage(self, quote_id: UUID, delegation: Delegation) -> None:
        """Record the approved selection, frozen by the backend that reads its project."""
        with self._lock:
            pending = self._quotes.get(quote_id)
        if pending is None or pending.authorization is None:
            raise JobConflict("Review the machine quote again.")
        with pending.lock:
            try:
                if (delegation.project, delegation.run_keys, delegation.resumed) != (
                    pending.project, pending.keys, pending.continues,
                ):
                    raise JobConflict("The approved selection differs from the reviewed machine quote.")
                if pending.continues is not None and self._continuing(pending.continues):
                    raise JobConflict("This run is already resuming on a machine.")
                self._openings[pending.request.target].stage(
                    delegation, request=pending.request, authorization=pending.authorization,
                    hourly_microusd=pending.quote.hourly_microusd,
                )
                assert delegation.local_store is not None
                self._history[pending.request.target].end_resulted(delegation.project, Path(delegation.local_store))
            except BaseException:
                pending.authorization = None
                self.acknowledge_opening(quote_id)
                raise
            with self._lock:
                self._quotes.pop(quote_id, None)

    def acknowledge_opening(self, quote_id: UUID) -> None:
        with self._lock:
            pending = self._quotes.get(quote_id)
            self._awaiting_ack.discard(quote_id)
            self._moved()
        if pending is not None and pending.authorization is not None and not self.staged(quote_id, pending.project):
            pending.authorization = None

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def _publish(self, observation: _VenueObservation) -> None:
        session_id = observation.record.launch.request.id
        with self._lock:
            if self._observations.get(session_id) != observation:
                self._observations[session_id] = observation
                for job in observation.jobs:
                    if job.status != JobStatus.COLLECTING:
                        self._transfer_progress.pop((session_id, job.job_id), None)
                self._moved()

    def advance_openings(self) -> None:
        """Start advancing each pending opening on a thread of its own, so one machine's opening waits on no other."""
        for openings in self._openings.values():
            for session_id in openings.pending():
                with self._lock:
                    if session_id in self._awaiting_ack or session_id in self._advancing:
                        continue
                    self._advancing.add(session_id)
                Thread(
                    target=self._advance_opening, args=(openings, session_id),
                    name=f"opening-{session_id}", daemon=True,
                ).start()

    def _advance_opening(self, openings: ApprovedSessionRuns, session_id: UUID) -> None:
        try:
            openings.resume(session_id)
        except ApprovedRunClosed as error:
            self._opening_error(session_id, None)
            log.warning("Approved runs %s were not confirmed: %s", session_id, error)
            self.acknowledge_opening(session_id)
        except (OSError, SessionError, Refused) as error:
            if self._opening_error(session_id, str(error)):
                log.warning("Approved runs %s await recovery: %s", session_id, error)
        except Exception:
            log.exception("Could not advance approved runs %s.", session_id)
        else:
            self._opening_error(session_id, None)
            self.acknowledge_opening(session_id)
        finally:
            with self._lock:
                self._advancing.discard(session_id)

    def _opening_error(self, session_id: UUID, message: str | None) -> bool:
        """Record why an approved opening has not delivered its runs; returns whether the reason changed."""
        with self._lock:
            if self._opening_errors.get(session_id) == message:
                return False
            if message is None:
                self._opening_errors.pop(session_id)
            else:
                self._opening_errors[session_id] = message
            self._moved()
            return True

    def stop_collection(self) -> None:
        with self._lock:
            collector, self._collector = self._collector, None
        if collector is not None:
            collector.shutdown(cancel_futures=True)

    def _queue_collection(
        self, session: SessionJobs, project: str, store: Path, pending: dict[str, str], session_id: UUID,
    ) -> None:
        key = (session_id, project)

        def report(job: str, progress: StoreTransferProgress) -> None:
            with self._lock:
                transfer = (session_id, job)
                if self._transfer_progress.get(transfer) != progress:
                    self._transfer_progress[transfer] = progress
                    self._moved()

        def collect() -> None:
            """Collect ``pending``, then again each live Train that advanced meanwhile, until none did."""
            wanted = dict(pending)
            try:
                while wanted:
                    before = session.history.custody(session_id)
                    collected = {
                        attempt.attempt_id for attempt in
                        session.collect_delegated(project=project, store=store, progress=report, pending=wanted)
                    }
                    after = session.history.custody(session_id)
                    _, snapshot = session.observation()
                    with self._lock:
                        if self._collector is None or snapshot is None:
                            return
                    live = _live_entries(snapshot["jobs"])
                    advanced = {job for job in collected if after.get(job) != before.get(job)}
                    # A newer pass recorded a different entry than the one queued: take that one instead.
                    stale = {job for job in wanted if job not in collected and live.get(job, wanted[job]) != wanted[job]}
                    wanted = {job: live[job] for job in advanced | stale if job in live}
            except (OSError, JobConflict, SessionError, Refused, ValueError):
                log.exception("Result collection is unresolved for %s on %s", project, session_id)
            finally:
                with self._lock:
                    self._collecting.remove(key)
                    self._moved()

        with self._lock:
            if self._collector is not None and key not in self._collecting:
                self._collecting.add(key)
                self._collector.submit(collect)

    def _provider_state(
        self, driver: SessionDriver, record: SessionRecord, previous: _VenueObservation | None,
    ) -> ProviderMachineObservation | None:
        if record.venue is None:
            return None
        last = previous.provider if previous else None
        if last is not None and time_ns() // 1_000_000 - last.observed_at_ms < 5_000:
            return last
        try:
            result = driver.provider.machine_observation(record.venue)
        except Refused as error:
            self._provider_response(record.launch.request, error)
            return None
        except (OSError, SessionError) as error:
            if last is not None:
                log.info("Machine status is unavailable for %s: %s", record.launch.request.id, error)
            return None
        else:
            self._provider_response(record.launch.request)
            return result

    def _settle(
        self, driver: SessionDriver, record: SessionRecord, previous: _VenueObservation | None,
    ) -> tuple[SessionRecord, ProviderMachineObservation | None]:
        """Close an open or closing session whose machine the provider reports off; return its record as it now is
        and what was read of its machine.

        An open session's machine is read on every pass; a closing one's, and a close that failed, only when its
        retry is due, each failure doubling the wait up to `_SETTLE_RETRY_MAX_SECONDS`."""
        session_id = record.launch.request.id
        if record.phase not in ("open", "closing"):
            self._settle_retries.pop(session_id, None)
            return record, None
        retry = self._settle_retries.get(session_id)
        due = retry is None or retry[0] <= monotonic()
        if record.phase == "closing" and not due:
            return record, None
        provider = self._provider_state(driver, record, previous)
        if provider is None or provider.state != "off":
            if record.phase == "closing":
                self._defer_settle(session_id)
            return record, provider
        if not due:
            return record, provider
        try:
            driver.close(session_id)
        except (OSError, SessionError, Refused) as error:
            self._defer_settle(session_id)
            log.warning("Could not close session %s, whose machine is off: %s", session_id, error)
            return driver.record(session_id), provider
        self._settle_retries.pop(session_id, None)
        return driver.record(session_id), provider

    def _defer_settle(self, session_id: UUID) -> None:
        retry = self._settle_retries.get(session_id)
        wait = min(2 * retry[1], _SETTLE_RETRY_MAX_SECONDS) if retry is not None else self._provider_retry_seconds
        self._settle_retries[session_id] = monotonic() + wait, wait

    def _archived(
        self, local: JobService, record: SessionRecord, provider: ProviderMachineObservation | None,
    ) -> _VenueObservation:
        history = self._history[record.launch.request.target]
        session_id = record.launch.request.id
        off = record.phase == "closed" or provider is not None and provider.state == "off"
        observed = history.observation(session_id)
        snapshot = observed[2] if observed is not None else None
        custody = history.custody(session_id)
        succeeded = {
            str(row["id"]): ContentObjectRef.model_validate(outcome["store_success"]).sha256
            for row in (snapshot["jobs"] if snapshot is not None else ())
            if row["state"] == "succeeded" and isinstance(outcome := row["outcome"], dict) and "store_success" in outcome
        }
        collected = {job for job, sha256 in succeeded.items() if custody.get(job) == sha256}
        if off:
            # Where the machine went, its uncollected results went too: recorded once, with the session's custody.
            stores = history.destination_stores(session_id)
            uncollected: dict[Path, list[JsonObject]] = {}
            for row in snapshot["jobs"] if snapshot is not None else ():
                if str(row["id"]) in succeeded.keys() - collected and (store := stores.get(str(row["project"]))) is not None:
                    uncollected.setdefault(store, []).append(row)
            at_ms = provider.observed_at_ms if provider is not None else time_ns() // 1_000_000
            if history.lose(session_id, at_ms=at_ms, uncollected=uncollected):
                with self._lock:
                    self._moved()
        if snapshot is None:
            return _VenueObservation(record, provider=provider)
        activity = local.project_venue_activity(
            [row | {"resumable": False} for row in snapshot["jobs"]], pending=succeeded.keys() - collected,
            collected=collected,
        )
        if off:
            for job in activity:
                job.allowed_actions = []
        return _VenueObservation(
            record, activity,
            history.destination_stores(session_id), provider=provider,
        )

    def _session_jobs(self, venue: StudioVenue, record: SessionRecord) -> SessionJobs:
        """The open session's jobs, attached once while its record is unchanged."""
        session_id = record.launch.request.id
        with self._lock:
            held = self._sessions.get(session_id)
        if held is not None and held[0] == record:
            return held[1]
        session = venue.jobs(venue.driver, session_id)
        with self._lock:
            self._sessions[session_id] = record, session
        return session

    def _forget_session(self, session_id: UUID) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def observe(self, local_jobs: JobService) -> None:
        """Advance the durable Jobs observations even with no Studio window open."""
        visible_openings = []
        composed = self._composed
        for target, venue in composed.venues.items():
            if target not in self._reconciled_openings:
                try:
                    venue.driver.reconcile_unconfirmed_creates()
                except (OSError, SessionError, Refused) as error:
                    log.debug("Could not reconcile earlier %s acquisitions: %s", target, error)
                else:
                    self._reconciled_openings.add(target)
            openings = composed.openings[target]
            records = {entry.launch.request.id: entry for entry in venue.driver.records()}
            visible_openings.extend(openings.visibility())
            for record in records.values():
                if record.launch.request.target != venue.driver.provider.target:
                    continue
                session_id = record.launch.request.id
                with self._lock:
                    previous = self._observations.get(session_id)
                record, provider = self._settle(venue.driver, record, previous)
                if record.launch.request.profile not in self._labels:
                    continue
                if record.phase != "open":
                    self._forget_session(session_id)
                    if previous is None or record != previous.record:
                        if record.phase == "opening":
                            provider = self._provider_state(venue.driver, record, previous)
                        self._publish(self._archived(local_jobs, record, provider))
                    continue
                if provider is not None and provider.state == "off":
                    self._forget_session(session_id)
                    self._publish(self._archived(local_jobs, record, provider))
                    continue
                try:
                    session = self._session_jobs(venue, record)
                    session.send_stops()
                    page = session.poll()
                    _, snapshot = session.observation()
                    assert snapshot is not None
                    state = session.host.session_status()
                    stores = session.destination_stores()
                    cutoff = round(state["expires_at"] * 1000)
                    if state["session_id"] != str(session_id) or cutoff != record.launch.ends_at_ms:
                        raise SessionError("The machine did not confirm the authorized cutoff.")
                except (OSError, SessionError, Refused) as error:
                    self._forget_session(session_id)
                    if previous is None or previous.reachable:
                        log.info("Venue %s is unreachable: %s", session_id, error)
                    self._publish(self._archived(local_jobs, record, provider))
                    continue
                pending = set(state["pending"])
                # The snapshot can be newer than the replayed terminal event page.
                pending.update(
                    str(row["id"]) for row in snapshot["jobs"]
                    if row["state"] == "succeeded" and row["id"] not in state["collections"]
                    and isinstance(outcome := row["outcome"], dict) and "store_success" in outcome
                )
                activity = local_jobs.project_venue_activity(
                    snapshot["jobs"], pending=pending, collected=set(state["collections"]),
                )
                self._publish(_VenueObservation(
                    record, activity, stores, True, not (state["live_jobs"] or pending or state["expired"] or state["closing"]),
                    state.get("idle_since_ms"), provider, cutoff,
                ))
                # Finished jobs are collected once their terminal events are replayed; live Trains from any pass.
                collectable = (state["pending"] if page["cursor"]["position"] >= page["head"]["position"] else {}) | _advanced_entries(
                    snapshot["jobs"], session.history.custody(session_id),
                )
                for project, store in stores.items():
                    session.history.end_resulted(project, store)
                    collect = {job.job_id: collectable[job.job_id] for job in activity
                               if job.project_id == project and job.job_id in collectable}
                    if collect:
                        self._queue_collection(session, project, store, collect, session_id)
            self._retry_provider(target, venue)
        with self._lock:
            staged = tuple(visible_openings)
            if self._visible_openings != staged:
                self._visible_openings = staged
                self._moved()

    def state(self, after: int | None = None, wait: float = 0) -> RemoteRunsState | None:
        with self._lock:
            self._changed.wait_for(lambda: self._version != after, wait)
            version = self._version
            if after == version:
                return None
            if self._document is not None and self._document.version == version:
                return self._document
            observations = tuple(replace(value, jobs=self._project_jobs(value)) for value in self._observations.values())
            openings = self._visible_openings
            stalled = set(self._opening_errors)
            refused = {target: outage.reason for target, outage in self._unreachable.items()}
            catalog_version = self._catalog_version
            composed = self._composed
        runpod = self._runpod.state() if self._runpod is not None else None
        accountless = (self._runpod.target,) if self._runpod is not None and runpod and runpod.state == "none" else ()
        document = RemoteRunsState(
            version=version, catalog_version=catalog_version,
            catalog=composed.registry.catalog(
                session_submission=True, unreachable=refused,
                accountless=accountless,
            ),
            machines=[], queued=[], openings=[], cursors=list(self._venue_cursors()),
            spending=self._spending.spending() if self._spending is not None else None, runpod=runpod,
        )
        observed_ids = {entry.record.launch.request.id for entry in observations}
        opening_failures = {
            entry.request.id: next((row.reason for row in entry.rows if row.reason is not None), None)
            for entry in openings if entry.rows and all(row.status == JobStatus.FAILED for row in entry.rows)
        }
        for opening in openings:
            request = opening.request
            document.openings.append(remote_opening(opening, stalled=request.id in stalled))
            if request.id in observed_ids or request.profile not in self._labels:
                continue
            failure = opening_failures.get(request.id)
            document.queued.append(StudioRemoteSession(
                id=request.id, name=self._labels[request.profile], profile=request.profile,
                state="off" if failure else "queued",
                hourly_microusd=opening.hourly_microusd, estimated_cost_microusd=0,
                closes_at_ms=opening.expires_at_ms, ceiling_microusd=request.maximum_microusd,
                idle_since_ms=None, job_ids=[], can_close=False, opening_failure=failure,
            ))
        for observation in observations:
            record = observation.record
            launch = record.launch
            opening_failure = record.opening_failure or opening_failures.get(launch.request.id)
            provider = observation.provider
            if record.phase == "closed" or provider is not None and provider.state == "off":
                active = "off"
            else:
                active = record.phase if observation.reachable or record.phase != "open" else "unreachable"
            placement = record.realization.probe.get("placement") if record.realization else None
            region = placement.get("region") if isinstance(placement, dict) else None
            document.machines.append(RemoteMachine(
                session=StudioRemoteSession(
                    id=launch.request.id, name=self._labels[launch.request.placement.profile],
                    profile=launch.request.placement.profile,
                    state=active, hourly_microusd=launch.hourly_microusd, estimated_cost_microusd=0,
                    closes_at_ms=observation.verified_cutoff_ms or launch.ends_at_ms,
                    ceiling_microusd=launch.request.maximum_microusd,
                    idle_since_ms=observation.idle_since_ms, job_ids=[job.job_id for job in observation.jobs],
                    can_close=observation.can_close,
                    region=region if isinstance(region, str) else None,
                    opening_observations=record.opening_observations, opening_failure=opening_failure,
                    billed_cost_microusd=provider.bill.microusd if provider is not None and provider.bill is not None else None,
                    provider_observed_at_ms=provider.observed_at_ms if provider is not None else None,
                    power_state=provider.state if provider is not None else None,
                ),
                phase=record.phase, reachable=observation.reachable,
                listed=not (record.phase == "closed" and opening_failure is None),
                billing_start_ms=(provider.billing_started_at_ms if provider is not None else None) or launch.acquired_at_ms,
                billing_end_ms=provider.observed_at_ms if provider is not None and provider.state == "off" else None,
                cutoff_ms=launch.ends_at_ms, jobs=list(observation.jobs),
                stores={project: str(store) for project, store in observation.stores.items()},
            ))
        with self._lock:
            if self._version == version:
                self._document = document
        return document

    def follow(self, receive: Callable[[RemoteRunsState | None], None]) -> Callable[[], None]:
        stopped = Event()

        def send() -> None:
            after = None
            while not stopped.is_set():
                with self._lock:
                    self._changed.wait_for(lambda after=after: stopped.is_set() or self._version != after)
                if stopped.is_set():
                    return
                latest = self.state(after)
                if latest is not None:
                    after = latest.version
                    receive(latest)

        def stop() -> None:
            stopped.set()
            with self._lock:
                self._changed.notify_all()

        Thread(target=send, name="remote-runs-follow", daemon=True).start()
        return stop

    def _venue_cursors(self) -> tuple[StudioVenueCursor, ...]:
        result = []
        composed = self._composed
        for target, venue in composed.venues.items():
            cursors = composed.history[target].cursors()
            for record in venue.driver.records():
                session_id = record.launch.request.id
                if record.launch.request.target == target and record.launch.request.profile in self._labels and session_id in cursors:
                    stream, cursor = cursors[session_id]
                    result.append(StudioVenueCursor(session_id=session_id, stream_id=stream, cursor=cursor))
        return tuple(result)

    def venue_history(
        self, stream: StudioVenueStream, *, after: int, through: int, projects: Sequence[str],
    ) -> StudioJobEventHistory:
        composed = self._composed
        for target, history in composed.history.items():
            observed = history.observation(stream.session_id)
            if observed is None:
                continue
            record = composed.venues[target].driver.record(stream.session_id)
            if record.launch.request.target != target or record.launch.request.profile not in self._labels:
                continue
            cursor, events = history.events(
                stream.session_id, stream.stream_id, after=after, through=through, projects=projects,
            )
            owned_jobs = {
                str(job["id"]) for job in observed[2]["jobs"] if isinstance(data := job["data"], dict) and "run_key" in data
            }
            return StudioJobEventHistory(
                cursor=cursor,
                events=JobService.venue_events(tuple(event for event in events if event["job_id"] in owned_jobs), stream),
            )
        raise job_missing(str(stream.session_id))

    def venue_frame(self, job_id: str) -> JsonObject | None:
        for history in self._history.values():
            if (frame := history.frame(job_id)) is not None:
                return frame
        return None

    def venue_log(self, job_id: str, *, start: int | None, limit: int, wait: float) -> LogPart | None:
        for history in self._history.values():
            if (part := history.log(job_id, start, limit, wait)) is not None:
                return part
        return None

    def venue_run_events(self, job_id: str) -> list[StudioJobEvent] | None:
        for history in self._history.values():
            if (kept := history.job_events(job_id)) is not None:
                stream, events = kept
                return JobService.venue_events(events, stream)
        return None

    def _project_jobs(self, observation: _VenueObservation) -> tuple[StudioActivityJob, ...]:
        session = observation.record.launch.request.id
        return tuple(
            job.model_copy(update={"collection_progress": progress})
            if job.status == JobStatus.COLLECTING and (progress := self._transfer_progress.get((session, job.job_id))) is not None
            else job
            for job in observation.jobs
        )

    def _find_job(self, job_id: str) -> tuple[_VenueObservation, StudioActivityJob] | None:
        with self._lock:
            for observation in self._observations.values():
                for job in observation.jobs:
                    if job.job_id == job_id:
                        return observation, job
        return None

    def _session(self, observation: _VenueObservation) -> SessionJobs:
        request = observation.record.launch.request
        venue = self._venues[request.target]
        return venue.jobs(venue.driver, request.id)

    def stop(self, job_ids: Sequence[str], mode: StopMode) -> list[StudioJobStopItem]:
        results = []
        pending: dict[tuple[str, UUID], list[str]] = {}
        for job_id in dict.fromkeys(job_ids):
            found = self._find_job(job_id)
            if found is None or found[0].record.phase != "open":
                continue
            observation, job = found
            request = observation.record.launch.request
            if "force" in job.allowed_actions:
                pending.setdefault((request.target, request.id), []).append(job_id)
            results.append(StudioJobStopItem(job_id=job_id, job=job))
        for (target, session_id), jobs in pending.items():
            queue_session_stops(self._venues[target].driver, session_id, jobs, mode)
        return results

    def resume(
        self, local: JobService, run: ResumedRun, job_id: str, token: str, *, until: int | None,
        guards: tuple[Guard, ...], actor: StudioSubmissionActor,
    ) -> StudioActivityJob | None:
        if self._continuing(job_id):
            raise JobConflict("This run is already resuming on a machine.")
        found = self._find_job(job_id)
        if found is None or not found[0].reachable:
            return None
        return JobService(self._session(found[0]).host, local.registries).resume(
            run, job_id, token, until=until, guards=guards, actor=actor,
        )

    def acknowledge(self, local: JobService, job_id: str) -> StudioActivityJob | None:
        if (found := self._find_job(job_id)) is None:
            return None
        seen = local.mark_observed_job_seen(found[1])
        session_id = found[0].record.launch.request.id
        self._history[found[0].record.launch.request.target].dismiss(job_id)
        with self._lock:
            current = self._observations[session_id]
            jobs = tuple(job.model_copy(update={"seen": True}) if job.job_id == job_id else job for job in current.jobs)
            self._observations[session_id] = replace(current, jobs=jobs)
            self._moved()
        return seen

    def dismiss_opening(self, project: str, store: Path, key: RunKey) -> tuple[RequestId, ...]:
        ended = tuple(
            request for openings in self._composed.openings.values() for request in openings.dismiss(project, store, key)
        )
        if ended:
            with self._lock:
                self._moved()
        return ended

    def close(self, session_id: UUID) -> None:
        with self._lock:
            observation = self._observations.get(session_id)
        if observation is None:
            raise job_missing(str(session_id))
        self._venues[observation.record.launch.request.target].driver.close(session_id)

    def change_spending(self, change: StudioSpendingChange) -> None:
        if self._spending is None:
            raise JobConflict("Studio cannot change how machine spending is approved here.")
        self._spending.change_spending(change)
        with self._lock:
            self._moved()

    def session_spend(self, session_id: UUID) -> SessionSpend:
        """What the machine of ``session_id`` spent once it is off; until then its ceiling is held."""
        with self._lock:
            pending = self._quotes.get(session_id)
            observed = self._observations.get(session_id)
        if pending is not None and (
            pending.authorization is not None or pending.quote.expires_at_ms > time_ns() // 1_000_000
        ):
            return "held"
        composed = self._composed
        for target, venue in composed.venues.items():
            record = venue.driver.find_record(session_id)
            if record is None:
                match composed.openings[target].opening(session_id):
                    case "staged":
                        return "held"
                    case "failed":
                        return "unused"
                continue
            launch = record.launch
            if record.phase == "closed" and record.venue is None and not record.unconfirmed_create:
                return "unused"
            provider = observed.provider if observed is not None else None
            started = provider.billing_started_at_ms if provider is not None else None
            if not (record.phase == "closed" or provider is not None and provider.state == "off"):
                return "held"
            if (provider is None or provider.state != "off") and record.venue is not None:
                try:
                    provider = venue.driver.provider.machine_observation(record.venue)
                except (OSError, Refused, SessionError) as error:
                    log.info("The cost of machine %s is not yet known: %s", session_id, error)
                    return "held"
            start = (provider.billing_started_at_ms if provider is not None else None) or started or launch.acquired_at_ms
            ends = [launch.ends_at_ms]
            if provider is not None and provider.state == "off":
                ends.append(provider.observed_at_ms)
            if record.phase == "closed" and record.close_evidence is not None:
                ends.append(record.close_evidence.checked_at_ms)
            end = min(ends)
            bill = provider.bill if provider is not None else None
            if bill is not None and bill.billed_ms + _BILL_TOLERANCE_MS >= end - start:
                return SpendSettled(bill.microusd, "billed")
            return SpendSettled(estimated_cost_microusd(start, end, launch.ends_at_ms, launch.hourly_microusd), "estimated")
        if self._runpod is not None and self._runpod.target not in composed.venues:
            # The machine may be on the account's venue, which cannot be read until the account is connected.
            return "held"
        return "unused"


@dataclass(frozen=True)
class _QuotedRun:
    reviewed: SettledProjectPlan
    keys: tuple[RunKey, ...]
    expires_at_ms: int
    continues: tuple[JsonObject, ...] = ()
    until: int | None = None
    lock: Lock = field(default_factory=Lock)


class ProjectRemoteRuns:
    """Remote runs as the backend serving a project sees them: plan-dependent work here, the rest by the owner.

    Nothing here asks the owner on a schedule. The owner's state is followed while a window shows something that
    reads it (`shown`) or while a session is live whose rows a plan read; otherwise each read asks the owner once, and
    a plan with no live session reads only the controller's records.

    ``journal`` names what changed each time a followed state moves: ``MACHINES`` for every move, by project and
    Store the requests whose facts a status reads changed (``MachineFactsChanged``), and ``VENUES`` when a venue's
    event cursor moved or the following started (`VenuesMoved`)."""

    def __init__(self, owner: RemoteRunsOwner) -> None:
        self.owner = owner
        environment = running_environment()
        self._environment = str(environment) if environment is not None else None
        self._lock = Lock()
        self._state: tuple[RemoteRunsState, RemoteFacts] | None = None
        """The followed state and its facts; None while nothing follows it."""
        self._shown = 0
        self._live = False
        """Whether a plan read a live session, which is followed until the state has none."""
        self._stop: Callable[[], None] | None = None
        self._quotes: dict[UUID, _QuotedRun] = {}
        self.journal = Journal(uuid4().hex, 256)

    @contextmanager
    def shown(self) -> Iterator[None]:
        """Follow the owner's state while the block runs, in which a window shows something that reads it."""
        with self._lock:
            self._shown += 1
            self._reconcile()
        try:
            yield
        finally:
            with self._lock:
                self._shown -= 1
                self._reconcile()

    def stop_following(self) -> None:
        """Stop following the owner's state, whatever wanted it: the backend is ending."""
        with self._lock:
            self._shown, self._live = 0, False
            self._reconcile()

    def _reconcile(self) -> None:
        """Follow the owner's state while it is wanted, and no longer. Called under ``_lock``."""
        wanted = self._shown > 0 or self._live
        if wanted and self._stop is None:
            self._stop = self.owner.follow(self._receive)
        elif not wanted and self._stop is not None:
            stop, self._stop, self._state = self._stop, None, None
            stop()

    def _receive(self, latest: RemoteRunsState | None) -> None:
        if latest is None:
            with self._lock:
                self._state = None
            return
        facts = remote_facts(latest)
        with self._lock:
            if self._stop is None:
                return
            before = self._state
            self._live = self._live and remote_live(latest)
            if before is None or before[0].version != latest.version:
                self._state = latest, facts
                self._journal(before, (latest, facts))
            self._reconcile()

    def _journal(
        self, before: tuple[RemoteRunsState, RemoteFacts] | None, after: tuple[RemoteRunsState, RemoteFacts],
    ) -> None:
        changed = changed_requests(before[1], after[1]) if before is not None else {}
        values: dict[str, object] = {
            f"machines:{project}:{store}": MachineFactsChanged(project, Path(store), lifecycle, progress)
            for (project, store), (lifecycle, progress) in changed.items()
        }
        names = {MACHINES}
        if before is None or before[0].cursors != after[0].cursors:
            names.add(VENUES)
            values[VENUES] = VenuesMoved(_positions(before[0]) if before is not None else None, _positions(after[0]))
        self.journal.append(names, values)

    def _read(self) -> RemoteRunsState:
        """The followed state, or else the owner's, asked once."""
        with self._lock:
            current = self._state
        if current is not None:
            return current[0]
        latest = self.owner.state()
        assert latest is not None
        return latest

    @property
    def followed_version(self) -> int | None:
        """The version of the followed state; None while nothing follows it."""
        with self._lock:
            return self._state[0].version if self._state is not None else None

    def _records[T](self, read: Callable[[Path], Iterable[T]]) -> tuple[T, ...]:
        """What ``read`` reads of each controller's records. Records of an earlier release are brought up to date by
        the owner, the home backend, when it starts: it is asked once, and they are read again."""
        try:
            return tuple(item for root in self.owner.controllers for item in read(root))
        except RecordsBehind:
            self.owner.state()
            return tuple(item for root in self.owner.controllers for item in read(root))

    def _held(self, project: str, store: Path) -> tuple[HeldAttempt, ...]:
        return self._records(lambda root: recorded_held(root, project, store))

    def _held_over(self, project: str, store: Path, job_id: str) -> ContentObjectRef | None:
        """What the custody record of machine attempt ``job_id``, held for ``store``, states it was admitted over."""
        return _admitted_over(next((held.attempt for held in self._held(project, store) if held.attempt["id"] == job_id), None))

    def catalog(self, kinds: Sequence[RequestKind]) -> ExecutionTargets:
        return remote_catalog(self._read(), kinds)

    def snapshot(self, local: StudioJobSnapshot, *, project: str | None = None) -> StudioJobSnapshot:
        state = self._read()
        held = tuple(
            item for at in dict.fromkeys(
                (owner, Path(store)) for machine in state.machines for owner, store in machine.stores.items()
                if project is None or owner == project
            ) for item in self._held(*at)
        )
        return remote_snapshot(state, held, local, project=project, now_ms=time_ns() // 1_000_000)

    def earlier(self, rows: StudioEarlierJobs) -> StudioEarlierJobs:
        """``rows`` as ``snapshot`` gives them to a window that shows the machines."""
        return rows.model_copy(update={"jobs": without_continued_resume(self._read(), rows.jobs)})

    def plan_facts(
        self, reviewed: SettledProjectPlan,
    ) -> tuple[tuple[StudioActivityJob, ...], dict[RunKey, ApprovedRowStatus]]:
        """What ``reviewed``'s statuses read of the machines: the attempts of its requests and their approved rows not
        yet on a machine. From the controller's records, and the owner's state, asked once, only while a session is
        live; that session is then followed until none is."""
        held = self._held(reviewed.project_id, reviewed.store_path)
        failed = tuple(
            remote_opening(opening) for opening in self._records(
                lambda root: recorded_failed_openings(root, reviewed.project_id, reviewed.store_path),
            )
        )
        with self._lock:
            current = self._state
        if current is None and self._records(lambda root: recorded_live_sessions(root, now_ms())):
            latest = self.owner.state()
            assert latest is not None
            current = latest, remote_facts(latest)
            if remote_live(latest):
                with self._lock:
                    self._live = True
                    self._reconcile()
        facts = remote_facts(current[0] if current is not None else None, held, failed)
        return remote_project_attempts(facts, reviewed), remote_opening_rows(facts, reviewed)

    def venue_cursors(self) -> tuple[StudioVenueCursor, ...]:
        """The venues' cursors in the followed state; none while nothing follows it."""
        with self._lock:
            return tuple(self._state[0].cursors) if self._state is not None else ()

    def venue_history(
        self, stream: StudioVenueStream, *, after: int, through: int, projects: Sequence[str],
    ) -> StudioJobEventHistory:
        return self.owner.venue_history(stream, after=after, through=through, projects=projects)

    def venue_frame(self, job_id: str) -> JsonObject | None:
        return self.owner.venue_frame(job_id)

    def venue_log(self, job_id: str, *, start: int | None, limit: int, wait: float) -> LogPart | None:
        return self.owner.venue_log(job_id, start=start, limit=limit, wait=wait)

    def venue_run_events(self, job_id: str) -> list[StudioJobEvent] | None:
        return self.owner.venue_run_events(job_id)

    def quote(self, view: ProjectPlanRead, body: StudioSavedMachineQuoteRequest, local: JobService) -> StudioMachineQuote:
        """Quote the selected rows on a machine, or with ``body.continues`` the Resume of one Train row's attempt."""
        if body.target == LOCAL_TARGET_ID:
            raise JobConflict("This Mac does not need approval.")
        reviewed = view.settled
        targets = tuple(RunKey(key.variant, key.step, key.row) for key in body.run_keys)
        continues: tuple[JsonObject, ...] = ()
        if body.continues is not None:
            keys = targets
            continues = self._resumable(local, reviewed, keys, body.continues)
        else:
            expansion = run_selection(view, targets)
            refused = run_refusals(expansion, body.target, {
                option.profile.id: option.profile.label for option in self._read().catalog.targets
            })
            keys = tuple(row.key for row in expansion if row.action == "submit" and row.key not in refused)
            if not keys:
                raise JobConflict(next(iter(refused.values()), "There are no saved rows to start."))
        selected = [run for key in keys if isinstance(run := reviewed.plan.row(key), PlannedRun)]
        if len(selected) != len(keys):
            raise JobConflict("This machine cannot run the selection.")
        if any(run.kind not in SESSION_RUN_KINDS for run in selected):
            raise JobConflict("This machine cannot run the selection.")
        values = [{axis: item.value for axis, item in run.coordinates.items()} for run in selected]
        varied = {
            axis for data in values for axis in data
            if any(axis not in other or data[axis] != other[axis] for other in values)
        }
        quote = self.owner.quote_machine(RemoteQuoteRequest(
            project=reviewed.project_id, target=body.target, environment=self._environment, continues=body.continues,
            rows=[
                StudioMachineQuoteRow(
                    key=StudioSavedTrainKey.model_validate(run.key, from_attributes=True), label=run.label or run.key.step,
                    axes={axis: value for axis, value in data.items() if axis in varied},
                )
                for run, data in zip(selected, values, strict=True)
            ],
        ))
        now = time_ns() // 1_000_000
        with self._lock:
            self._quotes = {key: item for key, item in self._quotes.items() if item.expires_at_ms > now}
            self._quotes[quote.id] = _QuotedRun(reviewed, keys, quote.expires_at_ms, continues, body.until)
        return quote

    def _resumable(
        self, local: JobService, reviewed: SettledProjectPlan, keys: tuple[RunKey, ...], job_id: str,
    ) -> tuple[JsonObject, ...]:
        """The attempts a Resume of ``job_id`` on a machine continues, earliest first; it must be an attempt of the
        saved Train row a Resume can continue (`JobService.continuable`)."""
        from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider

        (key,) = keys if len(keys) == 1 else (None,)
        if key is None:
            raise JobConflict("The run has changed since this attempt; run it again.")
        attempt = local.continuable(
            reviewed.project_id, reviewed.store_path, job_id, ModelProductKey(variant=key.variant, step=key.step, row=key.row),
            self._held_over(reviewed.project_id, reviewed.store_path, job_id),
        )
        if job_id in remote_continued(self._read()):
            raise JobConflict("This run is already resuming on a machine.")
        run = reviewed.plan.row(key)
        if not isinstance(run, PlannedRun) or run.kind != "train" or run.request_id != attempt.request:
            raise JobConflict("The run has changed since this attempt; run it again.")
        store = ImmutableArtifactBlobProvider(reviewed.store_path)
        try:
            return continued_attempts(store, run.request_id, job_id)
        except ValueError as error:
            raise JobConflict("The saved Plan differs from the run to resume.") from error

    def approve(self, folders: ProjectFolder, project: str, quote_id: UUID) -> bool:
        """Check the revision, ask the owner for approval, then freeze the files the approval covers."""
        project = folders.project_id(project)
        with self._lock:
            quoted = self._quotes.get(quote_id)
        if quoted is None:
            if self.owner.staged(quote_id, project):
                return False
            raise JobConflict("Review the machine quote again.")
        if quoted.reviewed.project_id != project:
            raise JobConflict("Review the machine quote again.")
        with quoted.lock:
            folders.read_authored_snapshot(project, revision=quoted.reviewed.revision)
            if not self.owner.attest(quote_id, project):
                return False
            try:
                delegated = freeze_saved_delegation(
                    folders, quoted.reviewed, quoted.keys,
                    environment=Path(self._environment) if self._environment is not None else None,
                    continues=quoted.continues, until=quoted.until,
                )
                self.owner.stage(quote_id, delegated)
            except BaseException:
                self.owner.acknowledge_opening(quote_id)
                raise
            with self._lock:
                self._quotes.pop(quote_id, None)
            return True

    def acknowledge_opening(self, quote_id: UUID) -> None:
        self.owner.acknowledge_opening(quote_id)

    def stop(self, local: JobService, job_ids: Sequence[str], mode: StopMode) -> list[StudioJobStopItem]:
        ids = tuple(dict.fromkeys(job_ids))
        results = {item.job_id: item for item in self.owner.stop(ids, mode)}
        local_ids = [job_id for job_id in ids if job_id not in results]
        if local_ids:
            results.update((item.job_id, item) for item in local.stop(local_ids, mode))
        return [results[job] for job in ids]

    def resume(
        self, local: JobService, run: ResumedRun, job_id: str, token: str, *, guards: Sequence[Guard],
        until: int | None = None, actor: StudioSubmissionActor = StudioSubmissionActor(client="studio"),
    ) -> StudioActivityJob:
        """Resume attempt ``job_id`` as ``run``, admitted for ``actor``: on the machine that holds it, or else here."""
        state = self._read()
        if job_id in remote_continued(state):
            raise JobConflict("This run is already resuming on a machine.")
        held = {str(item.attempt["id"]): item.attempt for item in self._held(run.project, run.store)}
        if any(job.job_id == job_id for machine in state.machines for job in machine.jobs):
            resumed = self.owner.resume(local, run, job_id, token, until=until, guards=tuple(guards), actor=actor)
            if resumed is not None:
                return resumed
            if job_id not in held:
                # Its machine does not answer and has not reported how it ended: it may still be running there.
                raise job_missing(job_id)
        return local.resume(
            run, job_id, token, until=until, guards=guards, actor=actor, over=_admitted_over(held.get(job_id)),
        )

    def acknowledge(self, local: JobService, job_id: str) -> StudioActivityJob:
        seen = self.owner.acknowledge(local, job_id)
        return seen if seen is not None else local.acknowledge(job_id)

    def dismiss_opening(self, project: str, store: Path, key: RunKey) -> None:
        """Dismiss: end the row ``key`` of the failed openings of ``project`` for ``store``, and check again the
        statuses that read it."""
        ended = self.owner.dismiss_opening(project, store, key)
        if not ended:
            raise Refused(NoFailedOpening(run=ModelProductKey.model_validate(key, from_attributes=True)))
        self.journal.append({MACHINES}, {
            f"machines:{project}:{store}": MachineFactsChanged(project, store, frozenset(ended), frozenset()),
        })

    def close(self, session_id: UUID) -> None:
        self.owner.close(session_id)

    def change_spending(self, change: StudioSpendingChange) -> None:
        self.owner.change_spending(change)

    def send_runpod_email_code(self, body: RunPodEmailCode) -> RunPodEmailCodeSent | RunPodAccountProblem:
        return self.owner.send_runpod_email_code(body)

    def check_runpod_account(self, method: RunPodConnectMethod) -> RunPodAccountCandidate | RunPodAccountProblem:
        return self.owner.check_runpod_account(method)

    def connect_runpod_account(self, candidate: UUID) -> RunPodAccountOutcome:
        return self.owner.connect_runpod_account(candidate)

    def disconnect_runpod_account(self) -> RunPodAccountOutcome:
        return self.owner.disconnect_runpod_account()

    def runpod_machine_offers(self) -> RunPodMachineOffers | RunPodNoAccount:
        return self.owner.runpod_machine_offers()

    def add_runpod_machine(self, machine: RunPodMachine) -> RunPodMachineAdded:
        return self.owner.add_runpod_machine(machine)
