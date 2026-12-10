"""Saved-plan delegation, reconnect and result custody for an attached session."""

from __future__ import annotations

from base64 import b64encode
import json
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from secrets import token_urlsafe
from typing import TYPE_CHECKING, Literal, NamedTuple, Never
from uuid import UUID

from pydantic import Field, JsonValue

from feedbax.contracts.artifact_custody import ContentObjectRef, StoreTransferProgress
from feedbax.contracts.execution_target import SESSION_RUN_KINDS, OpeningStep, SessionTarget, TargetId
from feedbax.contracts.jobs import JobStatus, StudioJobSubmission
from feedbax.contracts.project_inputs import ProjectName
from feedbax.planner.project_plan import RunKey
from feedbax.contracts.request_refs import RequestId
from feedbax.contracts.strict_json import strict_model_validate_json
from feedbax.host.client import HostClient
from feedbax.host.plan_history import plan_run_key
from feedbax.host.protocol import LIVE_STATES, Event, EventPage, HostError, JsonObject, StopMode
from feedbax.host.records import JobsSnapshot
from feedbax.jobs import JobConflict, JobService, attempt_evidence, take_custody
from feedbax.orchestration.session import (
    Digest, Nonnegative, SessionAuthorization, SessionDriver, SessionError, SessionModel,
    SessionOpeningFailed, SessionOpeningRejected, SessionRecord, SessionRequest,
)
from feedbax.orchestration.venue_history import VenueHistory
from feedbax.project_folder import ProjectFolder, SavedProjectPlans, SettledProjectPlan
from feedbax.contracts.request_refs import ProductRef
from feedbax.contracts.store_closure import StoreClosureRef
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.canonical_train import train_attempt_path
from feedbax.persistence.checkpoint_errors import CheckpointCustodyError
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.method_checkpoint import bind_method_checkpoint_content, checkpoint_content_ref, occurrence_pointer
from feedbax.persistence.ssh_store import RemoteStore
from feedbax.persistence.store_sync import deliver_success, deliver_train_job, sync_store
from feedbax.planner.project_plan import planned_input_groups

if TYPE_CHECKING:
    from feedbax.orchestration.venue_jobs import VenueJobs


class Delegation(SessionModel):
    project: ProjectName
    revision: Digest
    semantic_root: Digest
    run_keys: tuple[RunKey, ...]
    request_ids: tuple[RequestId, ...] | None = None
    files: dict[str, str] | None = None
    local_store: str | None = None
    project_root: str | None = None
    environment: str | None = None
    upstream: tuple[RequestId, ...] = Field(default=(), exclude_if=lambda value: not value)
    """The requests whose results the delegated runs read and do not themselves make."""
    again: tuple[RunKey, ...] = Field(default=(), exclude_if=lambda value: not value)
    """The delegated runs to execute even if the venue holds a current result for them; the others are reused."""
    until: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)
    """The update each delegated Train attempt stops at; none runs it to the end."""
    continues: tuple[dict[str, JsonValue], ...] = Field(default=(), exclude_if=lambda value: not value)
    """For a Resume: the attempt the one delegated Train continues, last, after the attempts it continues in turn.

    Each is the attempt as this Mac's Host holds it; its entry is shipped and it is mirrored on the venue as here.
    """

    @property
    def resumed(self) -> str | None:
        """The attempt this delegation resumes, or None when it starts its runs."""
        return str(self.continues[-1]["id"]) if self.continues else None


_PORTABLE_DATA = ("run_key", "stage_id", "scenario_id", "label", "coordinates", "revision", "target")


def continued_attempts(host: HostClient, job_id: str) -> tuple[dict[str, JsonValue], ...]:
    """The Train attempt ``job_id`` and those it continues, earliest first, as a venue mirrors them."""
    chain = []
    attempt: str | None = job_id
    while attempt is not None:
        rows = host.jobs(job_id=attempt, include_launch=True)
        if not rows or not str(rows[0]["request"]).startswith("train:") or rows[0].get("train_entry") is None:
            raise JobConflict("This run has no checkpoint to resume.")
        row = rows[0]
        chain.append({
            key: row[key] for key in (
                "id", "project", "request", "state", "continues", "delivery", "progress", "outcome",
                "submitted_at_ms", "ended_at_ms", "train_entry",
            )
        } | {
            "data": {key: row["data"][key] for key in _PORTABLE_DATA if key in row["data"]},
            "launch": {"payload": {"checkpoint_catalog": row["launch"]["payload"].get("checkpoint_catalog", [])}},
        })
        attempt = row["continues"]
    return tuple(reversed(chain))


def _saved_delegation(
    reviewed: SettledProjectPlan, run_keys: Sequence[RunKey], *, destination: bool,
    continues: Sequence[dict[str, JsonValue]] = (), again: Sequence[RunKey] = (),
) -> Delegation:
    if not run_keys:
        raise SessionError("Delegation requires saved runs and a submission token.")
    if not set(again) <= set(run_keys):
        raise SessionError("Only delegated runs can run again.")
    selected = {run.key: run for run in reviewed.plan.runs if run.kind in SESSION_RUN_KINDS}
    if any(key not in selected for key in run_keys):
        raise SessionError("This session accepts saved Train and Evaluate runs.")
    requests = tuple(selected[key].request_id for key in run_keys)
    if continues and (
        len(run_keys) != 1 or not requests[0].startswith("train:")
        or any(attempt["request"] != requests[0] for attempt in continues)
    ):
        raise SessionError("The resumed run differs from the saved Plan.")
    read = {
        binding.member.reference.request_id
        for key in run_keys for bindings in planned_input_groups(selected[key]).values() for binding in bindings
        if isinstance(binding.member.reference, ProductRef)
    }
    return Delegation(
        project=reviewed.project_id, revision=reviewed.revision, semantic_root=reviewed.semantic_root,
        run_keys=tuple(run_keys), request_ids=requests,
        local_store=str(reviewed.store_path) if destination else None,
        project_root=str(reviewed.project_root) if destination else None,
        upstream=tuple(sorted(read - set(requests))), continues=tuple(continues), again=tuple(again),
    )


def _ship_upstream(source: ImmutableArtifactBlobProvider, destination: RemoteStore, requests: Sequence[RequestId]) -> None:
    """Admit at ``destination`` the committed result of each request in ``source``, and each Train's terminal checkpoint.

    A request with no committed result here is left for the venue's admission to refuse.
    """
    view = SuccessView(source)
    for request in requests:
        if (receipt := view.authored_ref(request)) is None:
            continue
        success = view.read_receipt(receipt)
        deliver_success(source, destination, receipt, attempt=success.attempt, request_id=request)
        if (occurrence := success.continuation) is None:
            continue
        provenance = occurrence.provenance
        attempt = train_attempt_path(source.root, provenance.run_id)
        try:
            pointer = occurrence_pointer(attempt, provenance)
        except CheckpointCustodyError:
            continue  # A Train collected here keeps no checkpoint to start from; its Evaluate reads the receipt.
        content = bind_method_checkpoint_content(attempt, pointer, source, model_store=source)
        sync_store(
            source, destination, StoreClosureRef(roots=(content.tree,)),
            destination_ref=checkpoint_content_ref(provenance.transaction_id),
        )


def _ship_continued(
    source: ImmutableArtifactBlobProvider, destination: RemoteStore, attempts: Sequence[Mapping[str, JsonValue]],
) -> None:
    """Admit at ``destination`` each resumed attempt's entry, as ``source`` holds it."""
    for attempt in attempts:
        deliver_train_job(
            source, destination, ContentObjectRef.model_validate(attempt["train_entry"]),
            attempt=str(attempt["id"]), request_id=str(attempt["request"]),
        )


def _freeze_delegation(folders: ProjectFolder, request: Delegation) -> Delegation:
    text = folders.read_authored_snapshot(request.project, revision=request.revision)
    return request.model_copy(update={
        "files": {name: b64encode(data).decode("ascii") for name, data in text.files.items()},
    })


def freeze_saved_delegation(
    folders: ProjectFolder, reviewed: SettledProjectPlan, run_keys: Sequence[RunKey], *, environment: Path | None,
    continues: Sequence[dict[str, JsonValue]] = (), until: int | None = None,
) -> Delegation:
    """The approved runs of a reviewed Plan with the authored files they were reviewed at.

    ``environment`` is the uv environment the project runs in, or None for Studio's own runtime. ``continues``
    names the attempts a Resume continues (``continued_attempts``); a resumed row needs no admission of its own.
    """
    runnable = {
        run.key for run in reviewed.plan.runs
        if run.kind in SESSION_RUN_KINDS and (continues or run.admission_problem is None)
    }
    if len(set(run_keys)) != len(run_keys) or any(key not in runnable for key in run_keys):
        raise SessionError("Machine approval requires distinct runnable saved Train and Evaluate rows.")
    delegated = _saved_delegation(reviewed, run_keys, destination=True, continues=continues)
    return _freeze_delegation(folders, delegated.model_copy(update={
        "environment": str(environment) if environment is not None else None, "until": until,
    }))


def _create_journal(driver: SessionDriver) -> None:
    with driver.connection() as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS session_delegations(
                session TEXT NOT NULL, token TEXT NOT NULL, request TEXT NOT NULL, submission TEXT,
                PRIMARY KEY(session, token)
            );
            CREATE TABLE IF NOT EXISTS session_openings(
                session TEXT PRIMARY KEY, approval TEXT NOT NULL, adoption_token TEXT NOT NULL,
                close_reason TEXT, failure TEXT
            );
            CREATE TABLE IF NOT EXISTS session_stops(
                session TEXT NOT NULL, job TEXT NOT NULL, mode TEXT NOT NULL, reply TEXT,
                PRIMARY KEY(session, job, mode)
            );
            """
        )


_UNSETTLED_OPENINGS = """FROM session_openings a
    JOIN session_delegations d ON d.session=a.session AND d.token=a.session
    WHERE a.failure IS NULL AND (d.submission IS NULL OR a.close_reason IS NOT NULL) ORDER BY a.rowid"""
"""Approved openings that have not yet delivered their runs, or are closing after they could not."""


class LiveSession(NamedTuple):
    request: SessionRequest
    phase: Literal["approved", "opening", "open", "closing"]
    """``approved``: an approved opening with no session record yet."""


def recorded_live_sessions(root: Path) -> tuple[LiveSession, ...]:
    """The sessions recorded at the controller ``root`` that are approved and not yet opened, opening, open or
    closing, read without writing or taking ownership of them, whichever process recorded them."""
    database = root / "sessions.sqlite3"
    if not database.exists():
        return ()
    live: dict[UUID, LiveSession] = {}
    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as db:
        tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "sessions" in tables:
            for (state,) in db.execute("SELECT state FROM sessions ORDER BY rowid"):
                record = strict_model_validate_json(SessionRecord, state)
                if record.phase != "closed":
                    live[record.launch.request.id] = LiveSession(record.launch.request, record.phase)
        if {"session_openings", "session_delegations"} <= tables:
            for (request,) in db.execute(f"SELECT json_extract(a.approval,'$.request') {_UNSETTLED_OPENINGS}"):
                approved = strict_model_validate_json(SessionRequest, request)
                live.setdefault(approved.id, LiveSession(approved, "approved"))
    return tuple(live.values())


def queue_session_stops(driver: SessionDriver, session_id: UUID, job_ids: Sequence[str], mode: StopMode) -> None:
    """Acknowledge the exact stop intents once they are durable in the controller's journal."""
    with driver.connection() as db:
        db.executemany(
            """INSERT INTO session_stops(session, job, mode) VALUES (?, ?, ?)
               ON CONFLICT(session, job, mode) DO NOTHING""",
            ((str(session_id), job_id, mode) for job_id in job_ids),
        )


class _OpeningApproval(SessionModel):
    request: SessionRequest
    authorization: SessionAuthorization
    hourly_microusd: Nonnegative


class ApprovedRunClosed(SessionError):
    """The approved selection could not be delivered and its opening is settled."""


@dataclass(frozen=True)
class ApprovedRowStatus:
    key: RunKey
    request_id: RequestId
    status: JobStatus
    reason: str | None
    opening_step: OpeningStep | None
    job_id: str | None = None
    target: TargetId | None = None


@dataclass(frozen=True)
class ApprovedRunVisibility:
    request: SessionRequest
    project: str
    store: Path
    expires_at_ms: int
    hourly_microusd: int
    rows: tuple[ApprovedRowStatus, ...]
    continues: str | None = None


class ApprovedSessionRuns:
    """Stage a saved delegation before acquiring its machine, then advance it by session ID."""

    def __init__(self, driver: SessionDriver, attach: Callable[[SessionDriver, UUID], SessionJobs]) -> None:
        self.driver = driver
        self._attach = attach
        _create_journal(driver)

    def stage(
        self, delegated: Delegation, *,
        request: SessionRequest, authorization: SessionAuthorization, hourly_microusd: int,
    ) -> None:
        """Record an approved, frozen delegation; it reads no project."""
        self.driver._validate(request, authorization)
        if delegated.files is None or delegated.local_store is None or delegated.project_root is None:
            raise SessionError("Machine approval requires a frozen delegation with its destination.")
        approval = _OpeningApproval(request=request, authorization=authorization, hourly_microusd=hourly_microusd)
        identity = str(request.id)
        with self.driver.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute(
                """SELECT a.approval, d.request FROM session_openings a
                   JOIN session_delegations d ON d.session=a.session AND d.token=a.session WHERE a.session=?""",
                (identity,),
            ).fetchone()
            if prior is None:
                if authorization.expires_at_ms <= self.driver._clock_ms():
                    raise SessionError("The machine quote has expired.")
                db.execute(
                    "INSERT INTO session_delegations(session, token, request) VALUES (?, ?, ?)",
                    (identity, identity, delegated.model_dump_json()),
                )
                db.execute(
                    "INSERT INTO session_openings(session, approval, adoption_token) VALUES (?, ?, ?)",
                    (identity, approval.model_dump_json(), token_urlsafe()),
                )
            elif (
                strict_model_validate_json(_OpeningApproval, prior[0]) != approval
                or strict_model_validate_json(Delegation, prior[1]) != delegated
            ):
                raise SessionError("This approval belongs to a different saved delegation.")

    def staged(self, session_id: UUID, *, project: str) -> bool:
        with self.driver.connection() as db:
            return db.execute(
                """SELECT 1 FROM session_openings a
                   JOIN session_delegations d ON d.session=a.session AND d.token=a.session
                   WHERE a.session=? AND json_extract(d.request, '$.project')=?""",
                (str(session_id), project),
            ).fetchone() is not None

    def opening(self, session_id: UUID) -> Literal["staged", "failed"] | None:
        """Whether ``session_id`` is an approved opening, and whether it failed; None when it is not one."""
        with self.driver.connection() as db:
            row = db.execute("SELECT failure FROM session_openings WHERE session=?", (str(session_id),)).fetchone()
        return None if row is None else "staged" if row[0] is None else "failed"

    def continuing(self, attempt: str) -> bool:
        """Whether an approved Resume of ``attempt`` may still admit its continuation."""
        with self.driver.connection() as db:
            staged = db.execute(
                """SELECT d.submission FROM session_openings a
                   JOIN session_delegations d ON d.session=a.session AND d.token=a.session
                   WHERE a.failure IS NULL AND json_extract(d.request, '$.continues[#-1].id')=?""",
                (attempt,),
            ).fetchall()
        return any(
            submission is None or any(
                item.disposition != "rejected"
                for item in strict_model_validate_json(StudioJobSubmission, submission).items
            )
            for (submission,) in staged
        )

    def pending(self) -> tuple[UUID, ...]:
        with self.driver.connection() as db:
            return tuple(UUID(session) for (session,) in db.execute(f"SELECT a.session {_UNSETTLED_OPENINGS}"))

    def visibility(self, records: Mapping[UUID, SessionRecord]) -> tuple[ApprovedRunVisibility, ...]:
        """Read approved row state from the staged delegation, before a Host attempt is visible."""
        with self.driver.connection() as db:
            staged = db.execute(
                """SELECT json_extract(a.approval,'$.request'),
                          json_extract(a.approval,'$.authorization.expires_at_ms'),
                          json_extract(a.approval,'$.hourly_microusd'), a.failure, a.close_reason,
                          json_remove(d.request,'$.files'), d.submission
                   FROM session_openings a JOIN session_delegations d ON d.session=a.session AND d.token=a.session
                   ORDER BY a.rowid""",
            ).fetchall()
        visible = []
        for request_json, expiry, rate, failure, close_reason, delegation_json, submission_json in staged:
            request = strict_model_validate_json(SessionRequest, request_json)
            delegated = strict_model_validate_json(Delegation, delegation_json)
            assert delegated.local_store is not None and delegated.request_ids is not None
            record = records.get(request.id)
            failure = failure or close_reason or (record.opening_failure if record is not None else None)
            events = record.opening_observations if record is not None else ()
            step = events[-1].step if events else None
            if failure is not None:
                status, reason = JobStatus.FAILED, failure
            elif record is None:
                status, reason = JobStatus.QUEUED, "Waiting for the machine to open."
            elif record.phase == "open":
                status, reason, step = JobStatus.STARTING, "Sending runs to the machine.", None
            else:
                status, reason = JobStatus.STARTING, None if step else "Opening the machine."
            items = {}
            if submission_json is not None:
                submission = strict_model_validate_json(StudioJobSubmission, submission_json)
                items = {item.run_key: item for item in submission.items}
            rows = []
            for key, request_id in zip(delegated.run_keys, delegated.request_ids, strict=True):
                item = items.get(plan_run_key(key.variant, key.step, key.row))
                if item is not None and item.disposition == "rejected":
                    rows.append(ApprovedRowStatus(key, request_id, JobStatus.FAILED, item.reason or failure, step))
                else:
                    rows.append(ApprovedRowStatus(key, request_id, status, reason, step, item.job_id if item else None))
            visible.append(ApprovedRunVisibility(
                request, delegated.project, Path(delegated.local_store), expiry, rate, tuple(rows), delegated.resumed,
            ))
        return tuple(visible)

    def _reject(self, session_id: UUID, message: str) -> Never:
        with self.driver.connection() as db:
            db.execute("UPDATE session_openings SET failure=? WHERE session=?", (message, str(session_id)))
        raise ApprovedRunClosed(message)

    def _close(self, session_id: UUID, reason: str) -> Never:
        with self.driver.connection() as db:
            db.execute("UPDATE session_openings SET close_reason=? WHERE session=?", (reason, str(session_id)))
        self.driver.close(session_id)
        self._reject(session_id, reason)

    def _complete(
        self, session: SessionJobs, session_id: UUID, submission: StudioJobSubmission,
    ) -> StudioJobSubmission:
        if all(item.disposition == "rejected" for item in submission.items):
            reason = next((item.reason for item in submission.items if item.reason), "No approved run was admitted.")
            identity = str(session_id)
            with self.driver.connection() as db:
                session._write_submission(db, submission)
                db.execute("UPDATE session_openings SET close_reason=? WHERE session=?", (reason, identity))
            return self._finish_refused_submission(session_id, submission)
        return session._record_submission(submission)

    def _finish_refused_submission(self, session_id: UUID, submission: StudioJobSubmission) -> StudioJobSubmission:
        self.driver.close(session_id)
        with self.driver.connection() as db:
            db.execute("UPDATE session_openings SET close_reason=NULL WHERE session=?", (str(session_id),))
        return submission

    def resume(
        self, folders: ProjectFolder, session_id: UUID, *, project: str | None = None,
    ) -> StudioJobSubmission | None:
        identity = str(session_id)
        with self.driver.connection() as db:
            owned = db.execute(
                """SELECT 1 FROM session_openings a
                   JOIN session_delegations d ON d.session=a.session AND d.token=a.session
                   WHERE a.session=? AND (? IS NULL OR json_extract(d.request, '$.project')=?)""",
                (identity, project, project),
            ).fetchone()
        if owned is None:
            return None
        with self.driver._exclusive(session_id, approval=True):
            with self.driver.connection() as db:
                staged = db.execute(
                    """SELECT a.approval, a.adoption_token, a.failure, a.close_reason, d.request, d.submission
                       FROM session_openings a
                       JOIN session_delegations d ON d.session=a.session AND d.token=a.session
                       WHERE a.session=?""",
                    (identity,),
                ).fetchone()
            assert staged is not None
            approval_json, adoption_token, failure, close_reason, delegation_json, submission_json = staged
            submission = strict_model_validate_json(StudioJobSubmission, submission_json) if submission_json is not None else None
            if submission is not None and close_reason is None:
                return submission
            if failure is not None:
                raise ApprovedRunClosed(failure)
            approval = strict_model_validate_json(_OpeningApproval, approval_json)
            delegated = strict_model_validate_json(Delegation, delegation_json)
            record = self.driver.find_record(session_id)
            if record is not None:
                launch = record.launch
                if (launch.request, launch.authorization, launch.hourly_microusd) != (
                    approval.request, approval.authorization, approval.hourly_microusd,
                ):
                    raise SessionError("The approved delegation does not own this machine.")
                self.driver._check_owner(launch, adoption_token)
                if submission is not None:
                    return self._finish_refused_submission(session_id, submission)
                if close_reason or record.phase in ("closing", "closed"):
                    self._close(
                        session_id, close_reason or record.opening_failure
                        or "The machine closed before the approved runs could be confirmed.",
                    )
                if record.phase == "open" and launch.ends_at_ms <= self.driver._clock_ms():
                    try:
                        session = self._attach(self.driver, session_id)
                        recovered = session._recover_submission(identity, delegated)
                    except (HostError, OSError, SessionError):
                        if any(resource.kind == "venue" and (
                            resource == record.venue or resource.intent == launch.intent
                        ) for resource in self.driver.inventory()):
                            raise
                    else:
                        if recovered is not None:
                            return self._complete(session, session_id, recovered)
                    self._close(
                        session_id, record.opening_failure
                        or "The machine reached its deadline before the approved runs could be confirmed.",
                    )
            try:
                opened = self.driver.open(
                    approval.request, approval.authorization, adoption_token=adoption_token,
                    expected_hourly_microusd=approval.hourly_microusd,
                )
            except SessionOpeningRejected as error:
                self._reject(session_id, str(error))
            except SessionOpeningFailed as error:
                closed = self.driver.find_record(session_id)
                if closed is not None and closed.phase == "closed":
                    self._reject(session_id, str(error))
                raise
            if opened.phase != "open":
                raise SessionError("The approved machine is closing.")
            session = self._attach(self.driver, session_id)
            recovered = session._recover_submission(identity, delegated) if record is not None else None
            submission = recovered if recovered is not None else session._deliver(folders, identity, delegated)
            return self._complete(session, session_id, submission)


def admit_saved_delegation(
    jobs: JobService, folders: SavedProjectPlans, request: Delegation, *, token: str, placement: SessionTarget,
) -> StudioJobSubmission:
    reviewed = folders.read_plan(request.project, revision=request.revision)
    actual = {run.key: run.request_id for run in reviewed.plan.runs if run.kind in SESSION_RUN_KINDS}
    if (
        reviewed.semantic_root != request.semantic_root
        or any(key not in actual for key in request.run_keys)
        or (request.request_ids is not None and tuple(actual[key] for key in request.run_keys) != request.request_ids)
    ):
        raise SessionError("The venue's saved Plan differs from the delegated Plan.")
    if (resumed := request.resumed) is None:
        return jobs.admit_plan(
            folders, reviewed, run_keys=request.run_keys, token=token, placement=placement, until=request.until,
            again=request.again,
        )
    for attempt in request.continues:
        jobs.mirror_session_attempt(
            attempt, project=reviewed.project_id, store=reviewed.store_path, project_root=reviewed.project_root,
        )
    guards = {step: planned.guards for (_, step), planned in reviewed.plan.steps.items()}
    return jobs.resume_submission(
        resumed, token, placement=placement, until=request.until,
        guards=lambda _project, step: guards.get(step, ()),
    )


class CollectedAttempt(NamedTuple):
    attempt_id: str
    sha256: str


class SessionJobs:
    """A controller journal for the existing saved-plan Host admission path."""

    def __init__(
        self, driver: SessionDriver, session_id: UUID, make_jobs: Callable[[HostClient], JobService] | None = None,
        *, venue_jobs: VenueJobs | None = None,
    ) -> None:
        if (make_jobs is None) == (venue_jobs is None):
            raise ValueError("Provide one saved-plan admission service.")
        self.driver = driver
        self.session_id = str(session_id)
        self.placement = driver.record(session_id).placement
        self._access = driver.session_access(session_id) if venue_jobs is not None else None
        self.host = driver.attach(session_id, access=self._access)
        self._jobs = make_jobs(self.host) if make_jobs is not None else None
        self._venue_jobs = venue_jobs
        _create_journal(driver)
        self.history = VenueHistory(driver)

    def destination_stores(self) -> dict[str, Path]:
        """Return the exact destination Store captured by each saved delegation."""
        return self.history.destination_stores(self.session_id)

    def delegate(
        self, folders: ProjectFolder, reviewed: SettledProjectPlan, *,
        run_keys: Sequence[RunKey], token: str, continues: Sequence[dict[str, JsonValue]] = (),
        again: Sequence[RunKey] = (),
    ) -> StudioJobSubmission:
        """Admit ``run_keys`` on the venue, reusing its current results except those of the runs ``again``."""
        if not token:
            raise SessionError("Delegation requires saved runs and a submission token.")
        request = _saved_delegation(
            reviewed, run_keys, destination=self._venue_jobs is not None, continues=continues, again=again,
        )
        with self.driver.connection() as db:
            select = "SELECT request, submission FROM session_delegations WHERE session=? AND token=?"
            key = (self.session_id, token)
            previous = db.execute(select, key).fetchone()
            if previous is None:
                pending = _freeze_delegation(folders, request) if self._venue_jobs is not None else request
                db.execute(
                    """INSERT INTO session_delegations(session, token, request) VALUES (?, ?, ?)
                       ON CONFLICT(session, token) DO NOTHING""",
                    (*key, pending.model_dump_json()),
                )
                previous = db.execute(select, key).fetchone()
        assert previous is not None
        stored, submission = previous
        pending = strict_model_validate_json(Delegation, stored)
        prior = pending.model_copy(update={"files": None})
        if prior.request_ids is None and self._venue_jobs is None:
            prior = prior.model_copy(update={"request_ids": request.request_ids})
        if prior != request:
            raise SessionError("This submission token belongs to a different saved delegation.")
        if submission is not None:
            return strict_model_validate_json(StudioJobSubmission, submission)
        return self._record_submission(self._deliver(folders, token, pending))

    def _deliver(self, folders: ProjectFolder, token: str, request: Delegation) -> StudioJobSubmission:
        if self._venue_jobs is not None:
            assert self._access is not None and request.local_store is not None
            local, venue = ImmutableArtifactBlobProvider(Path(request.local_store)), self._venue_jobs.store(request.project)
            _ship_upstream(local, venue, request.upstream)
            _ship_continued(local, venue, request.continues)
            submission = self._venue_jobs.admit(
                request.model_copy(update={"local_store": None, "project_root": None, "environment": None}), token=token, access=self._access,
                placement=self.placement,
            )
        else:
            assert self._jobs is not None
            submission = admit_saved_delegation(
                self._jobs, folders, request, token=token, placement=self.placement,
            )
        if submission.target != self.placement or submission.token != token:
            raise SessionError("The venue admission returned a different realized target.")
        return submission

    def _recover_submission(self, token: str, delegated: Delegation) -> StudioJobSubmission | None:
        assert delegated.request_ids is not None and delegated.local_store is not None
        store = str(self._venue_jobs.store(delegated.project).root) if self._venue_jobs is not None else delegated.local_store
        try:
            return JobService.recover_saved_submission(
                self.host, token=token, project=delegated.project, revision=delegated.revision,
                semantic_root=delegated.semantic_root, store=store, run_keys=delegated.run_keys,
                request_ids=delegated.request_ids, placement=self.placement, continues=delegated.resumed,
            )
        except JobConflict as error:
            raise SessionError(str(error)) from error

    def _record_submission(self, submission: StudioJobSubmission) -> StudioJobSubmission:
        with self.driver.connection() as db:
            self._write_submission(db, submission)
        return submission

    def _write_submission(self, db, submission: StudioJobSubmission) -> None:
        db.execute(
            "UPDATE session_delegations SET submission=? WHERE session=? AND token=?",
            (submission.model_dump_json(), self.session_id, submission.token),
        )

    def replay(self, folders: ProjectFolder) -> None:
        """Send unfinished deliveries with the original tokens and job IDs."""
        with self.driver.connection() as db:
            submissions = db.execute(
                """SELECT token, request FROM session_delegations d
                   WHERE session=? AND submission IS NULL AND NOT EXISTS (
                       SELECT 1 FROM session_openings a WHERE a.session=d.session AND a.session=d.token
                   ) ORDER BY rowid""",
                (self.session_id,),
            ).fetchall()
            stops = db.execute(
                """SELECT job, mode FROM session_stops
                   WHERE session=? AND reply IS NULL ORDER BY rowid""",
                (self.session_id,),
            ).fetchall()
        for token, request in submissions:
            self._record_submission(self._deliver(folders, token, strict_model_validate_json(Delegation, request)))
        by_mode: dict[StopMode, list[str]] = {}
        for job_id, mode in stops:
            by_mode.setdefault(mode, []).append(job_id)
        for mode, job_ids in by_mode.items():
            reply = self.host.stop(job_ids, mode)
            with self.driver.connection() as db:
                db.executemany(
                    "UPDATE session_stops SET reply=? WHERE session=? AND job=? AND mode=?",
                    ((json.dumps([item]), self.session_id, item["job_id"], mode) for item in reply),
                )

    def _observation(self) -> tuple[str, int, JobsSnapshot] | None:
        return self.history.observation(self.session_id)

    def observation(self) -> tuple[int, JobsSnapshot | None]:
        if observed := self._observation():
            return observed[1], observed[2]
        return 0, None

    def poll(self, *, limit: int = 256, wait: float = 0) -> EventPage:
        """Mirror a bounded batch and its high-water mark in one commit."""
        observed = self._observation()
        stream = self._check_stream(observed)
        before = observed[1] if observed is not None else 0
        page = self.host.events(before, limit=limit, wait=wait)
        if before < page["oldest_cursor"] or not before <= page["cursor"] <= page["head"]:
            raise SessionError("The venue Host event stream no longer matches the saved cursor.")
        snapshot = self.host.jobs_snapshot(include_launch=True)
        self._record_observation(observed, stream, page["cursor"], snapshot, page["events"])
        return page

    def _check_stream(self, observed: tuple[str, int, JobsSnapshot] | None) -> str:
        stream = self.host.ping().get("stream_id")
        if not isinstance(stream, str) or (observed is not None and observed[0] != stream):
            raise SessionError("The venue Host no longer matches the saved event stream.")
        return stream

    def _record_observation(
        self, observed: tuple[str, int, JobsSnapshot] | None, stream: str, cursor: int,
        snapshot: JobsSnapshot, events: Sequence[Event] = (),
    ) -> None:
        self.history.record(self.session_id, observed, stream, cursor, snapshot, events)

    def collect_project(self, reviewed: SettledProjectPlan, *, observed_only: bool = False) -> tuple[CollectedAttempt, ...]:
        """Take custody of this project's exact results in its reviewed local Store."""
        project, store = reviewed.project_id, reviewed.store_path
        if not store.is_absolute() or store.resolve() != store:
            raise SessionError("The reviewed local Store path must be canonical.")
        with self.driver.connection() as db:
            rows = db.execute(
                """SELECT json_extract(request, '$.local_store') FROM session_delegations
                   WHERE session=? AND json_extract(request, '$.project')=?
                   AND json_extract(request, '$.revision')=?""",
                (self.session_id, project, reviewed.revision),
            ).fetchall()
        if any(bound is not None and Path(bound) != store for (bound,) in rows):
            raise SessionError("The local Store differs from the saved delegation.")
        return self._collect_to_store(project, store, observed_only=observed_only)

    def collect_delegated(
        self, *, project: str, store: Path,
        progress: Callable[[str, StoreTransferProgress], None] | None = None,
        pending: Mapping[str, str] | None = None,
    ) -> tuple[CollectedAttempt, ...]:
        if self.destination_stores().get(project) != store:
            raise SessionError("The local Store differs from the saved delegation.")
        return self._collect_to_store(project, store, progress=progress, pending=pending)

    def _collect_to_store(
        self, project: str, store: Path, *, observed_only: bool = False,
        progress: Callable[[str, StoreTransferProgress], None] | None = None,
        pending: Mapping[str, str] | None = None,
    ) -> tuple[CollectedAttempt, ...]:
        if self._venue_jobs is None:
            raise SessionError("Project collection requires a venue Store transport.")
        source = self._venue_jobs.store(project)

        def collect(attempt: JsonObject) -> CollectedAttempt:
            def transferred(update: StoreTransferProgress) -> None:
                assert progress is not None
                progress(str(attempt["id"]), update)

            ref = take_custody(
                source, attempt, project=project, store=store,
                progress=transferred if progress is not None else None,
            )
            taken = attempt if attempt["state"] == "succeeded" else attempt | {"train_entry": ref.model_dump(mode="json")}
            self.history.record_custody(self.session_id, taken, store=store, sha256=ref.sha256)
            return CollectedAttempt(str(attempt["id"]), ref.sha256)

        if pending is not None:
            _, snapshot = self.observation()
            if snapshot is None:
                raise SessionError("This controller has no recorded venue Jobs observation.")
            return self._collect(snapshot, collect, acknowledge=True, project=project, pending=pending)
        read = self.collect_observed if observed_only else self.collect
        return read(collect, project=project)

    def collect(
        self, collector: Callable[[JsonObject], CollectedAttempt], *, project: str | None = None,
    ) -> tuple[CollectedAttempt, ...]:
        """Acknowledge an exact attempt only after the destination committed custody."""
        observed = self._observation()
        stream = self._check_stream(observed)
        snapshot = self.host.jobs_snapshot(include_launch=True)
        self._record_observation(observed, stream, observed[1] if observed is not None else 0, snapshot)
        return self._collect(snapshot, collector, acknowledge=True, project=project)

    def collect_observed(
        self, collector: Callable[[JsonObject], CollectedAttempt], *, project: str | None = None,
    ) -> tuple[CollectedAttempt, ...]:
        """Copy results from the last authenticated snapshot before reconnecting to acknowledge them."""
        _, snapshot = self.observation()
        if snapshot is None:
            raise SessionError("This controller has no recorded venue Jobs observation.")
        return self._collect(snapshot, collector, acknowledge=False, project=project)

    def _collect(
        self, snapshot: JobsSnapshot, collector: Callable[[JsonObject], CollectedAttempt], *,
        acknowledge: bool, project: str | None, pending: Mapping[str, str] | None = None,
    ) -> tuple[CollectedAttempt, ...]:
        collected = []
        for attempt in snapshot["jobs"]:
            if project is not None and attempt["project"] != project:
                continue
            try:
                _, state, observed_ref = attempt_evidence(attempt, project=attempt["project"])
            except JobConflict:
                continue
            if pending is not None and pending.get(str(attempt["id"])) != observed_ref.sha256:
                continue
            result = collector(attempt)
            live = state in LIVE_STATES
            if result.attempt_id != attempt["id"] or not live and result.sha256 != observed_ref.sha256:
                raise SessionError("Local custody differs from the observed attempt.")
            if acknowledge and not live:
                self.host.acknowledge_collection(result.attempt_id, result.sha256)
            collected.append(result)
        return tuple(collected)
