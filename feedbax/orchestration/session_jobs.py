"""Saved-plan delegation, reconnect and result custody for an attached session."""

from __future__ import annotations

from base64 import b64encode
import json
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import sqlite3
from secrets import token_urlsafe
import time
from typing import TYPE_CHECKING, Literal, NamedTuple, Never
from uuid import UUID

from pydantic import Field, JsonValue, TypeAdapter

from feedbax.contracts.refusal import AdmissionLost, OutputUnreadable, ProducerHasNoResult, Refusal, Refused
from feedbax.host.protocol import HostDefect
from feedbax.contracts.artifact_custody import ContentBinding, ContentObjectRef, StoreTransferProgress
from feedbax.contracts.method_checkpoint import CheckpointLatestPointer
from feedbax.contracts.execution_target import SESSION_RUN_KINDS, OpeningStep, SessionTarget, TargetId
from feedbax.contracts.jobs import JobStatus, StudioJobSubmission
from feedbax.contracts.project_inputs import ProjectName
from feedbax.planner.project_plan import RunKey
from feedbax.contracts.request_refs import RequestId
from feedbax.contracts.strict_json import strict_model_validate_json
from feedbax.host.plan_history import plan_run_key
from feedbax.host import logs as host_logs
from feedbax.host.protocol import LIVE_STATES, EventPage, HostCursor, StopMode
from feedbax.host.records import JobsSnapshot
from feedbax.jobs import JobConflict, JobService, attempt_evidence, resumed_run, take_custody
from feedbax.orchestration.session import (
    Digest, Nonnegative, SessionAuthorization, SessionDriver, SessionError, SessionModel,
    SessionOpeningFailed, SessionOpeningRejected, SessionRecord, SessionRequest, DELEGATION_SHOWN, JOURNAL_INDEXES,
    UNSETTLED_OPENINGS, recorded_db, recorded_tables,
)
from feedbax.orchestration.venue_history import RESULT_CHANGED_HERE, VenueHistory
from feedbax.project_folder import ProjectFolder, SavedProjectPlans, SettledProjectPlan
from feedbax.contracts.request_refs import ProductRef
from feedbax.contracts.store_closure import StoreClosureRef
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.contracts.effective_success import last_checkpoint
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.method_checkpoint import checkpoint_content_ref
from feedbax.persistence.ssh_store import RemoteStore
from feedbax.persistence.store_sync import deliver_success, deliver_train_job, sync_store
from feedbax.persistence.outputs import Last, Names, Read, checkpoint_read, resolve
from feedbax.persistence.train_start import last_checkpoint_content
from feedbax.planner.project_plan import PlannedRun, planned_input_groups

if TYPE_CHECKING:
    from feedbax.orchestration.venue_jobs import VenueJobs


_ROWS = TypeAdapter(tuple[RunKey, ...])
"""Rows as a delegation records them: its `run_keys` and its `ended_rows`."""

_REPLY_INTERVAL = 1.0
"""Seconds between reads of a venue admission that is still running."""


class Delegation(SessionModel):
    project: ProjectName
    revision: Digest
    semantic_root: Digest
    run_keys: tuple[RunKey, ...]
    request_ids: tuple[RequestId, ...] | None = None
    files: dict[str, str] | None = None
    """The saved project as frozen for the machine; removed once the delegation's runs are collected or its session
    is closed (`_SNAPSHOT_ENDS`)."""
    local_store: str | None = None
    project_root: str | None = None
    environment: str | None = None
    upstream: tuple[RequestId, ...] = Field(default=(), exclude_if=lambda value: not value)
    """The requests whose results the delegated runs read and do not themselves make."""
    until: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)
    """The update each delegated Train attempt stops at; none runs it to the end."""
    continues: tuple[dict[str, JsonValue], ...] = Field(default=(), exclude_if=lambda value: not value)
    """For a Resume: the attempt the one delegated Train continues, last, naming its newest publication in this Mac's
    Store, which is shipped to the venue's Store with what the venue lacks of the attempts it continues
    (``continued_attempts``). A delegation saved before publications were chained also names those attempts first."""
    predecessors: dict[RequestId, ContentObjectRef] = Field(default_factory=dict, exclude_if=lambda value: not value)
    """The receipt here of each delegated row's current result when it was approved. The machine's Store has none of
    it, so the row runs there, and its attempt names that receipt as the result it supersedes."""

    @property
    def resumed(self) -> str | None:
        """The attempt this delegation resumes, or None when it starts its runs."""
        return str(self.continues[-1]["id"]) if self.continues else None


def continued_attempts(store: ImmutableArtifactBlobProvider, request: RequestId, job_id: str) -> tuple[dict[str, JsonValue], ...]:
    """Train attempt ``job_id`` with its newest publication in ``store``: what a machine needs to resume it, since its
    publications' chain reaches those of the attempts it continues."""
    from feedbax.persistence.train_job import read_named_train_job

    job = read_named_train_job(store, job_id)
    if job is None:
        raise JobConflict("This run has no checkpoint to resume.")
    if job.request.id != request:
        raise ValueError("A Train attempt's publication names a different request")
    return ({"id": job_id, "request": request, "train_entry": job.ref.model_dump(mode="json")},)


class _Shipped(NamedTuple):
    request: RequestId
    receipt: ContentObjectRef
    attempt: str
    checkpoint: tuple[CheckpointLatestPointer, ContentBinding] | None
    """A Train's last checkpoint, as the Store names it for its transaction; None for any other result."""


def _shipment(view: SuccessView, delegated: Delegation) -> tuple[_Shipped, ...]:
    """What ``delegated`` ships to a machine: each upstream request's result, with a Train's last checkpoint.

    Raises Refused when an upstream result or its last checkpoint is absent.
    """
    shipped = []
    for request in delegated.upstream:
        if (receipt := view.authored_ref(request)) is None:
            raise Refused(ProducerHasNoResult(producer=request))
        success = view.read_receipt(receipt)
        checkpoint = None
        if last_checkpoint(success) is not None:
            try:
                checkpoint = last_checkpoint_content(view, success, request)
            except ValueError:
                raise Refused(OutputUnreadable(producer=request, output="checkpoint")) from None
        shipped.append(_Shipped(request, receipt, success.attempt, checkpoint))
    return tuple(shipped)


def _ship(source: ImmutableArtifactBlobProvider, destination: RemoteStore, shipment: Sequence[_Shipped]) -> None:
    """Admit at ``destination`` each shipped result, and each shipped checkpoint named for its transaction."""
    for item in shipment:
        deliver_success(source, destination, item.receipt, attempt=item.attempt, request_id=item.request)
        if item.checkpoint is not None:
            pointer, content = item.checkpoint
            sync_store(
                source, destination, StoreClosureRef(roots=(content.tree,)),
                destination_ref=checkpoint_content_ref(pointer.transaction_id),
            )


def _refuse_unshippable(store: ImmutableArtifactBlobProvider, runs: Sequence[PlannedRun], delegated: Delegation) -> None:
    """Raise Refused when anything ``delegated`` must ship is absent from ``store``: an upstream result, the outputs
    of it ``runs`` read, as a machine reads them (from the Store, never this Mac's scratch), or a Train's last
    checkpoint."""
    view = SuccessView(store)
    upstream = set(delegated.upstream)
    refusals: list[Refusal] = []
    for run in runs:
        for bindings in planned_input_groups(run).values():
            for binding in bindings:
                reference = binding.member.reference
                if not isinstance(reference, ProductRef) or reference.request_id not in upstream:
                    continue
                for result in resolve(_read(reference, binding.items), view):
                    if isinstance(result, Refusal) and result not in refusals:
                        refusals.append(result)
    if refusals:
        raise Refused(*refusals)
    _shipment(view, delegated)


def _read(reference: ProductRef, items: Sequence[str]) -> Read:
    """The read a delegated row makes of ``reference``."""
    if (read := checkpoint_read(reference)) is not None:
        return read
    return Read(reference.request_id, reference.role, Names(tuple(items)) if items else Last())


def _ship_continued(
    source: ImmutableArtifactBlobProvider, destination: RemoteStore, attempts: Sequence[Mapping[str, JsonValue]],
) -> None:
    """Admit at ``destination`` each resumed attempt's newest publication, as ``source`` holds it, sending what
    ``destination`` lacks."""
    for attempt in attempts:
        deliver_train_job(
            source, destination, ContentObjectRef.model_validate(attempt["train_entry"]),
            attempt=str(attempt["id"]), request_id=str(attempt["request"]),
        )


def freeze_saved_delegation(
    folders: ProjectFolder, reviewed: SettledProjectPlan, run_keys: Sequence[RunKey], *, environment: Path | None,
    continues: Sequence[dict[str, JsonValue]] = (), until: int | None = None,
) -> Delegation:
    """The approved runs of a reviewed Plan with the authored files they were reviewed at.

    ``environment`` is the uv environment the project runs in, or None for Studio's own runtime. ``continues``
    names the attempts a Resume continues (``continued_attempts``); a resumed row needs no admission of its own.
    """
    selected = {run.key: run for run in reviewed.plan.runs if run.kind in SESSION_RUN_KINDS}
    if (
        not run_keys or len(set(run_keys)) != len(run_keys) or any(key not in selected for key in run_keys)
        or not continues and any(selected[key].admission_problem is not None for key in run_keys)
    ):
        raise SessionError("Machine approval requires distinct runnable saved Train and Evaluate rows.")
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
    text = folders.read_authored_snapshot(reviewed.project_id, revision=reviewed.revision, exact=True)
    store = ImmutableArtifactBlobProvider(reviewed.store_path)
    view = SuccessView(store)
    delegated = Delegation(
        project=reviewed.project_id, revision=reviewed.revision, semantic_root=reviewed.semantic_root,
        run_keys=tuple(run_keys), request_ids=requests,
        files={name: b64encode(data).decode("ascii") for name, data in text.files.items()},
        local_store=str(reviewed.store_path), project_root=str(reviewed.project_root),
        environment=str(environment) if environment is not None else None,
        upstream=tuple(sorted(read - set(requests))), until=until, continues=tuple(continues),
        predecessors={request: ref for request in requests if (ref := view.authored_ref(request)) is not None},
    )
    _refuse_unshippable(store, [selected[key] for key in run_keys], delegated)
    return delegated


def _create_journal(driver: SessionDriver) -> None:
    # The controller database is brought to `RECORDS_VERSION` before its journal is read.
    VenueHistory(driver)
    with driver.connection() as db:
        db.executescript(
            f"""
            CREATE TABLE IF NOT EXISTS session_delegations(
                session TEXT NOT NULL, token TEXT NOT NULL, request TEXT NOT NULL, submission TEXT, failure TEXT,
                ended_rows TEXT NOT NULL DEFAULT '[]', PRIMARY KEY(session, token)
            );
            CREATE TABLE IF NOT EXISTS session_openings(
                session TEXT PRIMARY KEY, approval TEXT NOT NULL, adoption_token TEXT NOT NULL, close_reason TEXT
            );
            {JOURNAL_INDEXES}
            CREATE TABLE IF NOT EXISTS session_stops(
                session TEXT NOT NULL, job TEXT NOT NULL, mode TEXT NOT NULL, reply TEXT,
                PRIMARY KEY(session, job, mode)
            );
            CREATE TRIGGER IF NOT EXISTS session_closed_snapshots AFTER UPDATE OF state ON sessions
            WHEN json_extract(NEW.state, '$.phase') = 'closed' BEGIN
                UPDATE session_delegations SET request=json_remove(request, '$.files')
                WHERE session=NEW.id AND json_extract(request, '$.files') IS NOT NULL;
            END;
            """
        )


_SNAPSHOT_ENDS = f"""UPDATE session_delegations SET request=json_remove(request, '$.files')
    WHERE session=? AND submission IS NOT NULL AND json_extract(request, '$.files') IS NOT NULL
    AND NOT EXISTS (
        SELECT 1 FROM json_each(submission, '$.items') item WHERE json_extract(item.value, '$.job_id') IS NOT NULL
        AND NOT EXISTS (
            SELECT 1 FROM session_custody c WHERE c.session=session_delegations.session
            AND c.attempt=json_extract(item.value, '$.job_id')
            AND json_extract(c.observed, '$.state') NOT IN ({", ".join(f"'{state}'" for state in LIVE_STATES)})
        )
    )"""
"""Remove the project snapshot of each delegation of a session whose every admitted run has ended and been collected.
The session's close removes the rest (the `session_closed_snapshots` trigger)."""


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


_STAGED_COLUMNS = """a.session, json_extract(a.approval,'$.request'),
    json_extract(a.approval,'$.authorization.expires_at_ms'), json_extract(a.approval,'$.hourly_microusd'),
    d.failure, a.close_reason, json_remove(d.request,'$.files'), d.submission, d.ended_rows"""
_STAGED_FROM = "FROM session_openings a JOIN session_delegations d ON d.session=a.session AND d.token=a.session"


def _visible(
    _session: str, request_json: str, expiry: int, rate: int, failure: str | None, close_reason: str | None,
    delegation_json: str, submission_json: str | None, ended_json: str, record: SessionRecord | None,
) -> ApprovedRunVisibility:
    """An approved opening's rows that have not ended, as its staged delegation, its submission and its session's
    record say."""
    request = strict_model_validate_json(SessionRequest, request_json)
    delegated = strict_model_validate_json(Delegation, delegation_json)
    assert delegated.local_store is not None and delegated.request_ids is not None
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
    ended = set(_ROWS.validate_json(ended_json))
    rows = []
    for key, request_id in zip(delegated.run_keys, delegated.request_ids, strict=True):
        if key in ended:
            continue
        item = items.get(plan_run_key(key.variant, key.step, key.row))
        if item is not None and item.disposition == "rejected":
            rows.append(ApprovedRowStatus(key, request_id, JobStatus.FAILED, item.reason or failure, step))
        else:
            rows.append(ApprovedRowStatus(key, request_id, status, reason, step, item.job_id if item else None))
    return ApprovedRunVisibility(
        request, delegated.project, Path(delegated.local_store), expiry, rate, tuple(rows), delegated.resumed,
    )


_FAILED = """(d.failure IS NOT NULL OR a.close_reason IS NOT NULL
    OR json_extract(s.state, '$.opening_failure') IS NOT NULL)"""
"""Whether an approved opening failed or closed before its runs reached a machine, or its session failed to open."""

_FAILED_OF_PROJECT = f"""SELECT s.state, {_STAGED_COLUMNS} {_STAGED_FROM} LEFT JOIN sessions s ON s.id=a.session
    WHERE json_extract(d.request, '$.project')=? AND json_extract(d.request, '$.local_store')=? AND {DELEGATION_SHOWN}
    AND d.token=d.session AND {_FAILED}"""
"""The failed openings of a project for a Store with a row not ended, read through `session_delegations_project`."""


def recorded_failed_openings(root: Path, project: str, store: Path) -> tuple[ApprovedRunVisibility, ...]:
    """The approved openings of ``project`` for ``store`` that the controller ``root`` recorded as failed (`_FAILED`),
    each with its rows not ended, in the order they were approved. Read without writing, and only this project's
    openings for this Store that have a row not ended."""
    with recorded_db(root) as db:
        if db is None or not {"session_openings", "session_delegations", "sessions"} <= recorded_tables(db):
            return ()
        rows = db.execute(f"{_FAILED_OF_PROJECT} ORDER BY a.rowid", (project, str(store))).fetchall()
    return tuple(
        _visible(*row, strict_model_validate_json(SessionRecord, state) if state is not None else None)
        for state, *row in rows
    )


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
                self._end_rows(db, delegated.project, delegated.local_store, delegated.run_keys, replaced=identity)
            elif (
                strict_model_validate_json(_OpeningApproval, prior[0]) != approval
                or strict_model_validate_json(Delegation, prior[1]) != delegated
            ):
                raise SessionError("This approval belongs to a different saved delegation.")

    @staticmethod
    def _end_rows(
        db: sqlite3.Connection, project: str, store: str, keys: Collection[RunKey], *, replaced: str | None = None,
        session: str | None = None,
    ) -> None:
        """End ``keys`` among the rows of the failed openings of ``project`` for ``store``: those of ``session``, or
        with ``replaced`` those of every other, which the opening ``replaced`` approves again."""
        rows = db.execute(
            f"""SELECT a.session, json_extract(d.request, '$.run_keys'), d.ended_rows
                FROM ({_FAILED_OF_PROJECT}) AS failed
                JOIN session_openings a ON a.session=failed.session
                JOIN session_delegations d ON d.session=a.session AND d.token=a.session
                WHERE a.session {'!=' if replaced is not None else '='} ?""",
            (project, store, replaced if replaced is not None else session),
        ).fetchall()
        for failed, run_keys, ended_json in rows:
            ended = _ROWS.validate_json(ended_json)
            more = tuple(key for key in _ROWS.validate_json(run_keys) if key in keys and key not in ended)
            if more:
                db.execute(
                    "UPDATE session_delegations SET ended_rows=? WHERE session=? AND token=session",
                    (_ROWS.dump_json((*ended, *more)).decode(), failed),
                )

    def dismiss(self, session_id: UUID, key: RunKey) -> bool:
        """End the row ``key`` of the failed opening ``session_id``, which the person dismissed; whether it was one."""
        with self.driver.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            found = db.execute(
                """SELECT json_extract(request, '$.project'), json_extract(request, '$.local_store') FROM session_delegations
                   WHERE session=? AND token=session""",
                (str(session_id),),
            ).fetchone()
            if found is None:
                return False
            before = db.total_changes
            self._end_rows(db, *found, (key,), session=str(session_id))
            return db.total_changes > before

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
            row = db.execute(
                "SELECT failure FROM session_delegations WHERE session=? AND token=session", (str(session_id),),
            ).fetchone()
        return None if row is None else "staged" if row[0] is None else "failed"

    def continuing(self, attempt: str, unpublished: Collection[str] = ()) -> bool:
        """Whether an approved Resume of ``attempt`` may still admit its continuation; a job in ``unpublished`` ended
        without success and has nothing to resume, so it is no continuation."""
        with self.driver.connection() as db:
            staged = db.execute(
                """SELECT d.submission FROM session_openings a
                   JOIN session_delegations d ON d.session=a.session AND d.token=a.session
                   WHERE d.failure IS NULL AND json_extract(d.request, '$.continues[#-1].id')=?""",
                (attempt,),
            ).fetchall()
        return any(
            submission is None or any(
                item.disposition != "rejected" and item.job_id not in unpublished
                for item in strict_model_validate_json(StudioJobSubmission, submission).items
            )
            for (submission,) in staged
        )

    def pending(self) -> tuple[UUID, ...]:
        with self.driver.connection() as db:
            return tuple(UUID(session) for (session, _) in db.execute(UNSETTLED_OPENINGS))

    def visibility(self, records: Mapping[UUID, SessionRecord]) -> tuple[ApprovedRunVisibility, ...]:
        """Read approved row state from the staged delegation, before a Host attempt is visible."""
        with self.driver.connection() as db:
            staged = db.execute(
                f"SELECT {_STAGED_COLUMNS} {_STAGED_FROM} WHERE {DELEGATION_SHOWN} ORDER BY a.rowid",
            ).fetchall()
        return tuple(_visible(*row, records.get(UUID(row[0]))) for row in staged)

    def _reject(self, session_id: UUID, message: str) -> Never:
        with self.driver.connection() as db:
            db.execute(
                "UPDATE session_delegations SET failure=? WHERE session=? AND token=session", (message, str(session_id)),
            )
            # Closing has ended: the opening failed.
            db.execute("UPDATE session_openings SET close_reason=NULL WHERE session=?", (str(session_id),))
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

    def resume(self, session_id: UUID) -> StudioJobSubmission | None:
        """Open the machine of the approved opening ``session_id`` and deliver its runs; None when it is not one."""
        identity = str(session_id)
        with self.driver.connection() as db:
            owned = db.execute("SELECT 1 FROM session_openings WHERE session=?", (identity,)).fetchone()
        if owned is None:
            return None
        with self.driver._exclusive(session_id, approval=True):
            with self.driver.connection() as db:
                staged = db.execute(
                    """SELECT a.approval, a.adoption_token, d.failure, a.close_reason, d.request, d.submission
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
                        recovered = session._recover_submission(identity)
                    except (OSError, SessionError, Refused):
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
            try:
                recovered = session._recover_submission(identity) if record is not None else None
                submission = recovered if recovered is not None else session._deliver(identity, delegated)
            except Refused as refused:
                if isinstance(refused.refusals[0], AdmissionLost):
                    self._close(session_id, refused.refusals[0].text())
                raise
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
            predecessors=request.predecessors,
        )
    (key,) = request.run_keys
    return jobs.resume_submission(
        resumed_run(reviewed, key), resumed, token, placement=placement, until=request.until,
        guards=reviewed.plan.steps[key.variant, key.step].guards,
        predecessor=request.predecessors.get(actual[key]),
    )


class CollectedAttempt(NamedTuple):
    attempt_id: str
    sha256: str


class SessionJobs:
    """A controller journal for the saved-plan admission path of a venue."""

    def __init__(self, driver: SessionDriver, session_id: UUID, venue_jobs: VenueJobs) -> None:
        self.driver = driver
        self.session_id = str(session_id)
        self.placement = driver.record(session_id).placement
        self._access = driver.session_access(session_id)
        self.host = driver.attach(session_id, access=self._access)
        self._venue_jobs = venue_jobs
        _create_journal(driver)
        self.history = VenueHistory(driver)

    def destination_stores(self) -> dict[str, Path]:
        """Return the exact destination Store captured by each saved delegation."""
        return self.history.destination_stores(self.session_id)

    def _deliver(self, token: str, request: Delegation) -> StudioJobSubmission:
        assert request.local_store is not None
        local, venue = ImmutableArtifactBlobProvider(Path(request.local_store)), self._venue_jobs.store(request.project)
        _ship(local, venue, _shipment(SuccessView(local), request))
        _ship_continued(local, venue, request.continues)
        admitted = request.model_copy(update={"local_store": None, "project_root": None, "environment": None})
        self._venue_jobs.start(admitted, token=token, access=self._access, placement=self.placement)
        reply = self._await_reply(token)
        if reply == "lost":
            self._venue_jobs.start(admitted, token=token, access=self._access, placement=self.placement)
            reply = self._await_reply(token)
        return self._submitted(token, reply)

    def _recover_submission(self, token: str) -> StudioJobSubmission | None:
        """The submission an earlier delivery of ``token`` recorded, once its admission ends; None when it was refused
        or ended without a reply, so the runs are delivered again."""
        try:
            reply = self._await_reply(token)
        except (Refused, HostDefect):
            return None
        return None if reply == "lost" else self._submitted(token, reply)

    def _await_reply(self, token: str) -> StudioJobSubmission | Literal["lost", "failed"]:
        """The reply of the venue's admission of ``token``, read while it runs."""
        while (reply := self._venue_jobs.reply(token)) == "running":
            time.sleep(_REPLY_INTERVAL)
        return reply

    def _submitted(self, token: str, reply: StudioJobSubmission | Literal["lost", "failed"]) -> StudioJobSubmission:
        """The submission ``reply`` gives; an admission started again that ended without a reply is refused."""
        if isinstance(reply, str):
            raise Refused(AdmissionLost())
        if reply.target != self.placement or reply.token != token:
            raise SessionError("The venue admission returned a different realized target.")
        return reply

    def _record_submission(self, submission: StudioJobSubmission) -> StudioJobSubmission:
        with self.driver.connection() as db:
            self._write_submission(db, submission)
        return submission

    def _write_submission(self, db, submission: StudioJobSubmission) -> None:
        db.execute(
            "UPDATE session_delegations SET submission=? WHERE session=? AND token=?",
            (submission.model_dump_json(), self.session_id, submission.token),
        )

    def send_stops(self) -> None:
        """Send the stops queued for this session and not yet answered."""
        with self.driver.connection() as db:
            stops = db.execute(
                """SELECT job, mode FROM session_stops
                   WHERE session=? AND reply IS NULL ORDER BY rowid""",
                (self.session_id,),
            ).fetchall()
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
        """Mirror a bounded batch and its high-water mark in one commit, with the latest frame of each job that has a
        `frame` notice in the batch and the new part of the log of each job live or with a notice in it."""
        observed = self._observation()
        stream = self._check_stream(observed)
        before: HostCursor = {"instance": stream, "position": observed[1] if observed is not None else 0}
        page = self.host.events(before, limit=limit, wait=wait)
        if "read_again" in page:
            raise SessionError("The venue Host event stream no longer matches the saved cursor.")
        snapshot = self.host.jobs_snapshot(include_launch=True)
        noticed = {event["job_id"] for event in page["events"]}
        framed = {event["job_id"] for event in page["events"] if event["kind"] == "frame"}
        live = {str(row["id"]) for row in snapshot["jobs"] if row["state"] in LIVE_STATES}
        frames = {job: frame for job in sorted(framed) if (frame := self.host.job_frame(job)) is not None}
        ends = self.history.log_ends(self.session_id)
        logs = {job: self._log_after(job, ends.get(job)) for job in sorted(noticed | live)}
        self.history.record(
            self.session_id, observed, stream, page["cursor"]["position"], snapshot, page["events"],
            frames=frames, logs=logs,
        )
        return page

    def _log_after(self, job: str, end: int | None) -> host_logs.LogPart:
        """The part of ``job``'s log after ``end``; its last lines when none is kept, or when more was printed
        since ``end`` than one read returns."""
        if end is not None:
            part = self.host.job_log(job, start=end)
            if part["end"] - part["start"] < host_logs.LIMIT - 3:
                return part
        return self.host.job_log(job)

    def _check_stream(self, observed: tuple[str, int, JobsSnapshot] | None) -> str:
        stream = self.host.ping().get("stream_id")
        if not isinstance(stream, str) or (observed is not None and observed[0] != stream):
            raise SessionError("The venue Host no longer matches the saved event stream.")
        return stream

    def collect_delegated(
        self, *, project: str, store: Path, pending: Mapping[str, str],
        progress: Callable[[str, StoreTransferProgress], None] | None = None,
    ) -> tuple[CollectedAttempt, ...]:
        """Take custody in ``store`` of each attempt ``pending`` names at the entry it names, as last observed,
        and acknowledge each that ended only after the destination committed custody."""
        if self.destination_stores().get(project) != store:
            raise SessionError("The local Store differs from the saved delegation.")
        _, snapshot = self.observation()
        if snapshot is None:
            raise SessionError("This controller has no recorded venue Jobs observation.")
        source = self._venue_jobs.store(project)
        collected = []
        for attempt in snapshot["jobs"]:
            if attempt["project"] != project:
                continue
            try:
                _, state, observed_ref = attempt_evidence(attempt, project=project)
            except JobConflict:
                continue
            if pending.get(str(attempt["id"])) != observed_ref.sha256:
                continue

            def transferred(update: StoreTransferProgress, job: str = str(attempt["id"])) -> None:
                assert progress is not None
                progress(job, update)

            custody = take_custody(
                source, attempt, project=project, store=store,
                progress=transferred if progress is not None else None,
            )
            ref = custody.ref
            if attempt["state"] != "succeeded":
                taken = attempt | {"train_entry": ref.model_dump(mode="json")}
            elif custody.held_beside:
                taken = attempt | {"outcome": (attempt.get("outcome") or {}) | {"error": RESULT_CHANGED_HERE}}
            else:
                taken = attempt
            self.history.record_custody(self.session_id, taken, store=store, sha256=ref.sha256)
            live = state in LIVE_STATES
            if not live and ref.sha256 != observed_ref.sha256:
                raise SessionError("Local custody differs from the observed attempt.")
            if not live:
                self.host.acknowledge_collection(str(attempt["id"]), ref.sha256)
            collected.append(CollectedAttempt(str(attempt["id"]), ref.sha256))
        with self.driver.connection() as db:
            db.execute(_SNAPSHOT_ENDS, (self.session_id,))
        self.history.end_resulted(project, store)
        return tuple(collected)
