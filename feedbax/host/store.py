"""Transactions for the host's jobs, submissions and durable event cursor."""

import json
import re
import sqlite3
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, assert_never
from uuid import uuid4

from pydantic import TypeAdapter

from feedbax.checkpoint_coordinates import finite_coordinates
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.effective_success import (
    CheckpointPublicationSource, EmptyInputExclusion, ExcludedProduct, HeldTrainSubject, MetricExclusion,
    RequestObject, TerminalTrainSubject, excluded_inputs, last_checkpoint,
)
from feedbax.contracts.jobs import (
    CheckpointsNotSaved, DependencyEnded, InputDamaged, JobFailure, MetricMissing, NoResumableCheckpoint,
    ProducerUnassigned, PublicationFailed, RequestOutcome, ServiceStopped, Unanswered, host_defect, job_failed,
)
from feedbax.contracts.refusal import (
    AdmissionChanged, AdmittedElsewhere, AttemptAlreadyRunning, CheckpointUnavailable, CheckpointUnreadable, CollectedAttemptUnreadable,
    JobMissing, Place, ProducerEndedWithout, ProducerHasNoResult, Refusal, Refused, RunAlreadyResumed, UpdateNotSaved,
)
from feedbax.persistence.trash import unreadable
from feedbax.contracts.execution_target import SessionTarget, attempt_target
from feedbax.contracts.live_evaluate import LIVE_EVALUATE_POINT
from feedbax.contracts.outputs import light_kinds
from feedbax.contracts.request_refs import (
    BestRank, ConditionalProduct, ContentRef, LastMember, ProductRef, is_synthesized_model_product,
)
from feedbax.contracts.validation_placement import ValidationPlacement
from feedbax.host import ladder, live_evaluate
from feedbax.host.job_requests import ANSWERED, JOB, requests_column, sole_request
from feedbax.persistence.best_selection import Ranked, Waiting, rank_best
from feedbax.persistence.checkpoint_selection import CheckpointSelection, selector_sha256, verify_selected_publication
from feedbax.persistence.outputs import launch_checkpoint
from feedbax.persistence.completion import (
    CompletionFileError, completion_checkpoint,
    verify_completion_files,
)
from feedbax.contracts.job_inputs import (
    Content, Edge, EdgeRow, Excluded, Held, Input, JobInputs, Members, Origin, Pinned, Ranked as RankedInput, Start, Synthesized, SynthesizedSubjectBinding,
    Terminal, Whole, model_fields, model_selection, pinned_origin,
)
from feedbax.host.deferred_reuse import DeferredAdmissions
from feedbax.host.bindings import (
    bindings, forget_reads, forget_superseded, inputs as job_inputs, job_inputs as inputs_of, readers, record_reads,
)
from feedbax.host.held_outputs import HELD_DIRECTORY, HeldOutputs, held_requests, held_totals
from feedbax.persistence.artifact_custody import content_object_relative_path
from feedbax.host import memory
from feedbax.contracts.outputs import makes_not_kept
from feedbax.host.protocol import (
    EVALUATE_ENTRYPOINT, LIGHT_ENTRYPOINT, LIVE_STATES, MANAGED_ENTRYPOINTS, TRAINING_ENTRYPOINT, TERMINAL_STATES,
    AdmissionItems, HostCursor, MalformedCall, StoreAt, StoreRoot,
)
from feedbax.host.records import HeldTotals, TerminalReuse
from feedbax.persistence.store_damage import Unreadable, inspect_without_recording, opening

if TYPE_CHECKING:
    from feedbax.host.light_jobs import LightOperation
    from feedbax.persistence.canonical_train import BoundStudioTrainingJobInput
    from feedbax.contracts.effective_success import Success


_TERMINAL_REUSE = TypeAdapter(TerminalReuse)


LIVE = "('queued','assigned','running','stopping')"
ACTIVE = "('assigned','running','stopping')"
TERMINAL = "('succeeded','reused','stopped','failed','interrupted','blocked','not_chosen')"


def _unpublished(job: str) -> str:
    """Whether ``job`` ended without success and has nothing a Resume can start from, by `jobs.resumable`."""
    return f"({job}.state IN {TERMINAL} AND {job}.state NOT IN ('succeeded','reused') AND NOT {job}.resumable)"


def _continuation(child: str) -> str:
    """Whether Studio job ``child`` continues its predecessor. A Resume that ended without success and published
    nothing is no continuation: its predecessor may be resumed again."""
    return f"(json_type({child}.data, '$.run_key') IS NOT NULL AND NOT {_unpublished(child)})"


_STUDIO_CONTINUATION = f"""EXISTS (
    SELECT 1 FROM jobs child WHERE child.continues=jobs.id AND {_continuation("child")}
)"""
_RESUMABLE = f"(jobs.resumable AND jobs.checkpoint IS NOT NULL AND NOT {_STUDIO_CONTINUATION})"
"""SQL: whether the ended job ``jobs`` holds the checkpoint a Resume would continue."""
_READ_BY_LIVE = f"""EXISTS (
    SELECT 1 FROM edges INDEXED BY edges_by_parent JOIN jobs reader ON reader.id = edges.job
    WHERE edges.parent = jobs.id AND reader.state IN {LIVE}
)"""
"""SQL: whether a live job waits on the job ``jobs``."""


SCHEMA = f"""
CREATE TABLE jobs (
    seq INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    project TEXT NOT NULL,
    launch TEXT NOT NULL,
    slot TEXT NOT NULL,
    continues TEXT REFERENCES jobs(id),
    data TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'queued',
    stop_mode TEXT,
    phase TEXT,
    progress TEXT,
    checkpoint TEXT,
    outcome TEXT,
    event_error TEXT,
    delivery INTEGER NOT NULL DEFAULT 0,
    worker_pid INTEGER,
    worker_token TEXT,
    event_offset INTEGER NOT NULL DEFAULT 0,
    unsatisfied_edges INTEGER NOT NULL DEFAULT 0,
    store_id TEXT,
    preexisting_collision INTEGER NOT NULL DEFAULT 0,
    train_entry TEXT,
    submitted_at_ms INTEGER,
    ended_at_ms INTEGER,
    seen_at_ms INTEGER,
    binding_sha256 TEXT,
    bound_inputs_sha256 TEXT,
    submission TEXT,
    resumable INTEGER GENERATED ALWAYS AS (
        state IN ('stopped', 'failed', 'interrupted') AND (checkpoint IS NOT NULL OR (state = 'stopped' AND delivery = 0))
    ) VIRTUAL
);
CREATE INDEX jobs_by_end ON jobs(ended_at_ms);
{ladder.SHOWN_JOBS.strip()}
CREATE INDEX jobs_by_state ON jobs(state, slot, seq);
CREATE INDEX jobs_by_continues ON jobs(continues, seq);
CREATE INDEX jobs_by_collected_resume ON jobs(json_extract(launch, '$.payload.collected_resume'))
WHERE json_extract(launch, '$.payload.collected_resume') IS NOT NULL;
CREATE INDEX jobs_by_run_key ON jobs(json_extract(data, '$.run_key'));
CREATE INDEX jobs_by_store_state ON jobs(store_id, state);
{ladder.STORE_PROJECTS}
{ladder.UNSTORED_SEEN}
CREATE INDEX jobs_ready ON jobs(slot, seq) WHERE state='queued' AND unsatisfied_edges=0;
{ladder.EDGES.strip()}
CREATE TABLE publications (
    job TEXT NOT NULL REFERENCES jobs(id),
    key TEXT NOT NULL,
    cursor INTEGER NOT NULL,
    data TEXT NOT NULL,
    PRIMARY KEY (job, key)
);
CREATE TABLE events (
    cursor INTEGER PRIMARY KEY AUTOINCREMENT,
    job TEXT NOT NULL REFERENCES jobs(id),
    project TEXT NOT NULL,
    kind TEXT NOT NULL,
    data TEXT NOT NULL,
    time REAL NOT NULL
);
CREATE INDEX project_event_cursor ON events(project, cursor);
CREATE INDEX job_event_cursor ON events(job, cursor);
{ladder.SUBMISSIONS.strip()}
CREATE TABLE attempt_addresses (
    project TEXT NOT NULL,
    root TEXT NOT NULL,
    address TEXT NOT NULL,
    job TEXT NOT NULL REFERENCES jobs(id),
    PRIMARY KEY (project, root, address, job)
) WITHOUT ROWID;
CREATE INDEX attempt_addresses_by_job ON attempt_addresses(job);
CREATE TABLE address_requests (
    project TEXT NOT NULL,
    root TEXT NOT NULL,
    address TEXT NOT NULL,
    request TEXT NOT NULL,
    PRIMARY KEY (project, root, address)
) WITHOUT ROWID;
CREATE TABLE records (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE policy (
    slot TEXT PRIMARY KEY,
    capacity INTEGER NOT NULL CHECK (capacity > 0)
);
INSERT INTO policy VALUES ('compute', 4), ('light', 1);
CREATE TABLE memory_limit (
    singleton INTEGER PRIMARY KEY CHECK (singleton=1),
    bytes INTEGER NOT NULL CHECK (bytes > 0)
);
CREATE TABLE memory_claims (
    asked INTEGER PRIMARY KEY AUTOINCREMENT,
    job TEXT NOT NULL UNIQUE REFERENCES jobs(id),
    delivery INTEGER NOT NULL,
    claim INTEGER NOT NULL,
    need INTEGER NOT NULL,
    least INTEGER NOT NULL,
    device_limit INTEGER,
    granted INTEGER
);
CREATE TABLE live_evaluations (
    evaluation TEXT NOT NULL REFERENCES jobs(id),
    producer TEXT NOT NULL REFERENCES jobs(id),
    delivery INTEGER NOT NULL,
    PRIMARY KEY (evaluation, producer, delivery),
    UNIQUE (producer, delivery)
);
CREATE TABLE evaluation_points (
    evaluation TEXT NOT NULL REFERENCES jobs(id),
    publication_cursor INTEGER NOT NULL,
    data TEXT NOT NULL,
    PRIMARY KEY (evaluation, publication_cursor)
);
CREATE TABLE deferred_reuses (
    job TEXT PRIMARY KEY REFERENCES jobs(id),
    attempt TEXT NOT NULL,
    receipt TEXT NOT NULL,
    policy TEXT NOT NULL CHECK (policy IN ('selected','automatic','prerequisite','unconfirmed')),
    threshold_seconds REAL NOT NULL CHECK (threshold_seconds >= 0),
    roots TEXT NOT NULL,
    confirmed INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE held_outputs (
    store_id TEXT NOT NULL,
    request TEXT NOT NULL,
    role TEXT NOT NULL,
    name TEXT NOT NULL,
    job TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size INTEGER NOT NULL,
    PRIMARY KEY (store_id, request, role, name)
);
CREATE INDEX held_outputs_by_digest ON held_outputs(sha256);
CREATE TABLE job_reads (
    job TEXT NOT NULL REFERENCES jobs(id),
    request TEXT NOT NULL,
    store_id TEXT,
    items TEXT,
    PRIMARY KEY (job, request)
) WITHOUT ROWID;
CREATE INDEX job_reads_by_request ON job_reads(request, job);
CREATE INDEX job_reads_by_store ON job_reads(store_id, job);
{ladder.JOB_REQUESTS.strip()}
CREATE TABLE viewer_holds (
    store_id TEXT NOT NULL,
    request TEXT NOT NULL,
    renewed REAL NOT NULL,
    PRIMARY KEY (store_id, request)
);
CREATE TABLE session_stream (
    singleton INTEGER PRIMARY KEY CHECK (singleton=1), session_id TEXT, id TEXT NOT NULL, root TEXT
);
INSERT INTO session_stream VALUES (1, NULL, lower(hex(randomblob(16))), NULL);
"""
"""The Host database at `ladder.VERSION`, which a new database is created from."""

def dependency_ended(prerequisite: str) -> dict:
    """The outcome of a job blocked because its job ended without answering the request `prerequisite`."""
    return job_failed(DependencyEnded(prerequisite=prerequisite), outcome="blocked")


_FAILURE: TypeAdapter[JobFailure] = TypeAdapter(JobFailure)
_REQUEST_OUTCOME: TypeAdapter[RequestOutcome] = TypeAdapter(RequestOutcome)
_ENDED_WITHOUT_CHECKPOINTS = frozenset({"no_resumable_checkpoint", "checkpoints_not_saved"})
"""The failures of a live Evaluate whose Train ended without what it reads, which interrupt it rather than block it."""


def _worker_failure(error: object, during: str) -> dict:
    """A failure a worker reported, as its record; one that is not a declared failure is the worker's defect."""
    try:
        return _FAILURE.dump_python(_FAILURE.validate_python(error), mode="json", by_alias=True)
    except ValueError as invalid:
        return host_defect(invalid, during)


def _publication_failure(error: Exception, during: str) -> dict:
    """The failure of a publication that raised ``error``: the Store could not be written, or a defect."""
    if isinstance(error, OSError):
        return PublicationFailed().model_dump(mode="json")
    return host_defect(error, during)


JOB_ID = re.compile(r"[a-zA-Z0-9_-]{1,128}")
TRAIN_REQUEST_ID = re.compile(r"train:[0-9a-f]{64}")
JSON_COLUMNS = ("data", "phase", "progress", "checkpoint", "outcome", "train_entry")


class _CompletionRejection(NamedTuple):
    candidate_job_id: str
    stage: Literal["continuation", "completion", "checkpoint_selection"]
    message: str


class _CompletionCandidate(NamedTuple):
    binding: dict | None
    error: dict | None
    rejections: list[_CompletionRejection]
    pending: dict | None = None
    observation: dict | None = None


class StoreJob(NamedTuple):
    id: str
    request: str
    state: str
    submitted_at_ms: int


def jobs_written_to_store(database: Path, store_id: str, *, since: float | None, until: float | None) -> list[StoreJob]:
    """The jobs of the Host database at ``database`` against the Store ``store_id`` that were queued in
    [``since``, ``until``], in any state, oldest first. Opens the database read-only, and refuses it unless it is at the
    current version."""
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        ladder.require_current(connection)
        rows = connection.execute(
            """SELECT jobs.id, r.request, jobs.state, jobs.submitted_at_ms FROM jobs JOIN job_requests r ON r.job = jobs.id
               WHERE jobs.store_id=? ORDER BY jobs.seq, r.request""",
            (store_id,),
        ).fetchall()
    finally:
        connection.close()
    return [
        StoreJob(*row) for row in rows
        if row[3] is not None and (since is None or row[3] >= since * 1000) and (until is None or row[3] <= until * 1000)
    ]


def dump(value, *, sort_keys: bool = False) -> str:
    return json.dumps(value, sort_keys=sort_keys, separators=(",", ":"), allow_nan=False)


def _canonical_binding_conflicts(
    launch: dict, stored_launch: str, *, evaluate: bool, live: bool = False, shared_store: bool = False,
) -> bool:
    recorded = json.loads(stored_launch)
    payload, stored = launch["payload"], recorded["payload"]
    if shared_store and payload.get("project_id") != stored.get("project_id"):
        location = {"project_id", "manifest_root", *_ATTEMPT_POLICY}
        if launch["warm_entrypoint"] == TRAINING_ENTRYPOINT:
            location.add("resume")
        return (
            launch["warm_entrypoint"] != recorded["warm_entrypoint"]
            or dump({key: value for key, value in payload.items() if key not in location}, sort_keys=True)
            != dump({key: value for key, value in stored.items() if key not in location}, sort_keys=True)
        )
    if evaluate or LIGHT_ENTRYPOINT in (launch.get("warm_entrypoint"), recorded.get("warm_entrypoint")):
        return dump(launch, sort_keys=True) != dump(recorded, sort_keys=True)
    if payload.get("canonical_request") is None and stored.get("canonical_request") is None:
        return False
    ignored = {*_ATTEMPT_POLICY, "resume"} if live else _ATTEMPT_POLICY
    return dump(bound_input(payload, ignored), sort_keys=True) != dump(bound_input(stored, ignored), sort_keys=True)


_ATTEMPT_POLICY = frozenset({"attempt"})
"""The payload members that say how an attempt runs, which no comparison of bound inputs reads."""


def bound_input(payload: dict, ignored: frozenset[str] | set[str] = _ATTEMPT_POLICY) -> dict:
    """``payload`` without its members that are not inputs the attempt is bound to."""
    return {key: value for key, value in payload.items() if key not in ignored}


def _admission_failure(item: dict | None) -> str:
    """The note an admission's failure carries to the Host's log: the item it was admitting."""
    job = item.get("job") if isinstance(item, dict) else None
    label = job.get("data", {}).get("label") if isinstance(job, dict) else None
    name = f"{label!r}" if isinstance(label, str) else "a run"
    return f"While admitting {name}."


def require_text(value, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise MalformedCall(f"{field} must be a nonempty string.")
    return value


def _uses_managed_store(launch: dict) -> bool:
    return (
        launch["warm_entrypoint"] in MANAGED_ENTRYPOINTS
        or launch["payload"].get("canonical_request") is not None
    )


def _managed_store_id(launch: dict, *, admitting: bool = False) -> str | None:
    """The key of the Store a managed launch writes to. A job being admitted opens its Store for itself, which may
    give it an id; any other read reaches it through the job's record, which changes nothing in it."""
    if not _uses_managed_store(launch):
        return None
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider

    root = launch["payload"].get("manifest_root")
    if not isinstance(root, str) or not Path(root).is_absolute():
        raise ValueError("Managed jobs require an explicit Store.")
    store = ImmutableArtifactBlobProvider(root, recorded=not admitting)
    store_id = store.read_store_id()
    if store_id is None and admitting and store.root.is_dir():
        return store.store_id
    return store_id


def _checkpoint_source(attempt: str, request: str, completed_updates: int) -> dict:
    """What Studio shows of the predecessor a Train attempt started from: its attempt, request and last update."""
    return {"job_id": attempt, "request_id": request, "completed_updates": completed_updates}


def _makes_not_kept(payload: str) -> bool:
    """SQL: whether the launch payload ``payload`` makes an output it does not keep, in any of its operations."""
    decoded = json.loads(payload)
    return any(
        makes_not_kept(produces) for produces in (
            [operation["produces"] for operation in decoded["operations"]] if "operations" in decoded
            else [decoded.get("produces") or {}]
        )
    )


def _light_operation(payload: dict, request: str) -> "LightOperation":
    """The operation of the light launch ``payload`` that answers ``request``."""
    from feedbax.host.light_jobs import LightDelivery

    return LightDelivery.model_validate(payload).operation(request)


def _train_launch(row: sqlite3.Row) -> "BoundStudioTrainingJobInput":
    from feedbax.persistence.canonical_train import BoundStudioTrainingJobInput

    return BoundStudioTrainingJobInput.model_validate(json.loads(row["launch"])["payload"])


def _held_observation(job: dict, pin: HeldTrainSubject, points: Sequence[dict]) -> dict:
    """What a bound live Evaluate's objective read shows of its held checkpoints: their lineage and gaps, and the
    scored points with the publications they were scored at."""
    from feedbax.persistence.canonical_evaluate import EvaluationRequestBinding
    from feedbax.contracts.rollout_request import evaluation_checkpoint_coordinates

    requested = evaluation_checkpoint_coordinates(
        EvaluationRequestBinding.model_validate(job["launch"]["payload"]["canonical_request"]).checkpoint,
    ) or ()
    held = {source.pointer.completed_updates for source in pin.checkpoints}
    sources = {(source.pointer.run_id, source.pointer.transaction_id): source for source in pin.checkpoints}
    closing = (pin.closure.checkpoint.pointer.run_id,) if pin.closure is not None else ()
    members = []
    for point in points:
        source = sources.get((point["checkpoint"]["run_id"], point["checkpoint"]["transaction_id"]))
        if source is not None:
            members.append({
                "publication_cursor": point["publication_cursor"], "checkpoint": source.pointer.model_dump(mode="json"),
                "producer_job_id": source.pointer.run_id, "request_id": pin.producer.id,
                "binding_sha256": source.train_binding.sha256,
            })
    return {
        "lineage": list(dict.fromkeys((*(source.pointer.run_id for source in pin.checkpoints), *closing))),
        "gaps": [{"update": update, "reason": "checkpoint_unavailable"} for update in requested if update not in held],
        "members": members,
    }


def _pending_checkpoint(attempt: sqlite3.Row, boundary: dict | None, absent: Sequence[int]) -> dict:
    """What a reader of ``absent`` updates waits on from ``attempt``. It states nothing of the attempt's progress, as
    a progress event reaches no reader (`OWN_JOB_EVENTS`); a Train publishes each update it saves before it passes
    it, so the next one to publish is the next one it reaches."""
    state = attempt["state"]
    recovering = state not in LIVE_STATES
    recovery_update = boundary["completed_updates"] if boundary is not None else None
    published = -1 if recovery_update is None else recovery_update
    if not recovering:
        latest = json.loads(attempt["checkpoint"] or "{}")
        published = max(published, latest.get("completed_updates", -1))
    saved = set(_train_launch(attempt).saved_updates)
    next_update = min((update for update in absent if update > published and update in saved), default=None)
    return {
        "producer_job_id": attempt["id"],
        "producer_request_id": sole_request(attempt),
        "state": "resumable" if recovering else state,
        "next_update": next_update,
        "recovery_update": recovery_update if recovering else None,
    }


OWN_JOB_EVENTS = frozenset({"progress", "phase", "frame", memory.CLAIM_EVENT, "memory_use", "host_resumed", "redefined"})
"""The kinds of event that change nothing but their own job's row, so that no evidence of a job that reads it changes
with one. Any other kind can change an edge, a checkpoint, a state a reader waits on or a held output."""


def _receipt_request(store, receipt) -> str:
    from feedbax.persistence.effective_success import SuccessView

    return SuccessView(store).read_receipt(receipt).request.id


class _PinReads:
    """What one admission has read of the pins and exclusions its items state. An item that states a pin another item
    stated reuses the read, or its refusal, when the two pins are equal."""

    def __init__(self) -> None:
        self._views: dict[str, Any] = {}
        self._read: dict[tuple, tuple[object, object, Exception | None]] = {}

    def view(self, root: str):
        if root not in self._views:
            self._views[root] = Store._success_view(root)
        return self._views[root]

    def once(self, key: tuple, subject: object, read: Callable[..., Any], *arguments: Any):
        """What ``read(*arguments)`` returns for ``subject``, read once for each ``subject`` that ``key`` stands for."""
        held = self._read.get(key)
        if held is None or held[0] != subject:
            try:
                held = (subject, read(*arguments), None)
            except (OSError, TypeError, ValueError, KeyError) as error:
                held = (subject, None, error)
            self._read[key] = held
        if held[2] is not None:
            raise held[2]
        return held[1]


class Store:
    def __init__(self, path: Path, *, scratch: Callable[[sqlite3.Row], Path] | None = None):
        """The Host's records in the database at `path`; `scratch` gives the scratch directory of a job's current
        delivery, where its worker writes the outputs it does not keep."""
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.create_function("makes_not_kept", 1, _makes_not_kept, deterministic=True)
        ladder.prepare(self.db, SCHEMA)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.deferred = DeferredAdmissions(self)
        self.held = HeldOutputs(self.db, path.parent / HELD_DIRECTORY)
        self.scratch = scratch
        self.instance = self.stream_id()
        self.event_head = self.head()
        self._completions_seen: int | None = None
        """The event cursor ``resolve_completions`` has read through; None before its first pass, which reads every
        waiting edge."""

    @classmethod
    def reader(cls, path: Path) -> "Store":
        """A Store over a read-only connection to the database at `path`, which a writer has already opened.

        Its reads run inside `reading`; a write through it fails.
        """
        store = cls.__new__(cls)
        store.db = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True, isolation_level=None)
        store.db.row_factory = sqlite3.Row
        store.deferred = DeferredAdmissions(store)
        store.instance = store.stream_id()
        store.event_head = 0
        return store

    def stream_id(self) -> str:
        """The id of this database's event stream: the instance of every cursor this Host gives."""
        return self.db.execute("SELECT id FROM session_stream").fetchone()[0]

    def settle_place(self, root: Path) -> int:
        """State that the Host at `root` owns this database. A database made at another place is that Host's history:
        each job that might still run there ends with `AdmittedElsewhere`, no worker it names is signalled, and the
        event stream takes a new id, so no cursor of that Host reads here. The number of jobs ended."""
        place = str(root.resolve())
        ended: list[sqlite3.Row] = []
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            (recorded,) = self.db.execute("SELECT root FROM session_stream").fetchone()
            if recorded == place:
                return 0
            if recorded is not None:
                ended = self.db.execute(f"SELECT id, project FROM jobs WHERE state IN {LIVE}").fetchall()
                ladder.end_jobs(self.db, [(row["id"], row["project"]) for row in ended], AdmittedElsewhere())
                self.db.execute("UPDATE session_stream SET id=lower(hex(randomblob(16)))")
            self.db.execute("UPDATE session_stream SET root=?", (place,))
        self.instance = self.stream_id()
        self.event_head = self.head()
        return len(ended)

    def head(self) -> int:
        return self.db.execute("SELECT coalesce(max(cursor), 0) FROM events").fetchone()[0]

    def jobs_with_events(self, after: int | None) -> tuple[int, list[str] | None]:
        """The head of the event stream, and the jobs with an event after ``after``: every job when ``after`` is
        None. With no new event this reads one row."""
        head = self.head()
        if after is None:
            return head, None
        if head == after:
            return head, []
        return head, [row[0] for row in self.db.execute("SELECT DISTINCT job FROM events NOT INDEXED WHERE cursor>?", (after,))]

    def cursor(self) -> HostCursor:
        return {"instance": self.instance, "position": self.event_head}

    def position(self, cursor: object) -> int | None:
        """The position of ``cursor`` in this stream, or None when there is none, or it is of another database or
        ahead of the head, so that the Host cannot say what changed after it."""
        if cursor is None:
            return None
        if (
            not isinstance(cursor, dict) or cursor.keys() != {"instance", "position"}
            or not isinstance(cursor["instance"], str) or type(cursor["position"]) is not int or cursor["position"] < 0
        ):
            raise MalformedCall("A Host cursor is an instance and a nonnegative position.")
        if cursor["instance"] != self.instance or cursor["position"] > self.head():
            return None
        return cursor["position"]

    def read_again(self) -> dict:
        return {"read_again": True, "cursor": self.cursor()}

    @contextmanager
    def reading(self) -> Iterator[None]:
        """Run the block in one read transaction of a `reader`, so its rows and `event_head` are one state."""
        self.db.execute("BEGIN")
        try:
            self.event_head = self.head()
            yield
            if not self.db.in_transaction:
                raise RuntimeError("A Host read ended its own read transaction.")
        finally:
            if self.db.in_transaction:
                self.db.execute("ROLLBACK")

    def _redefine_addresses(self, record: dict) -> None:
        """Append a ``redefined`` event to each job Activity lists (`ladder.SHOWN_JOBS`) whose request stops or starts
        being the current one of its address with the request a submission gives that address; an address with none
        recorded counts each of its jobs' requests as current. It is called before the submission's own jobs are
        inserted: their ``queued`` events carry their rows, and follow these, so that Activity lists the new jobs as
        the latest."""
        project, root = record.get("project"), (record.get("command") or {}).get("store")
        runs = record.get("runs") or {}
        if project is None or root is None or not runs:
            return
        changed = self.db.execute(
            """SELECT c.key, a.request, json_extract(c.value, '$.request_id') AS new
               FROM json_each(?) c LEFT JOIN address_requests a ON a.project=? AND a.root=? AND a.address=c.key
               WHERE new IS NOT NULL AND a.request IS NOT new""",
            (dump(runs), project, root),
        ).fetchall()
        if not changed:
            return
        redefined = self.db.execute(
            """SELECT j.id, j.project
               FROM json_each(?) c CROSS JOIN jobs j INDEXED BY jobs_shown_at_address
                 ON json_extract(j.data, '$.run_key') = json_extract(c.value, '$[0]') AND j.seen_at_ms IS NULL
               WHERE j.project=? AND json_extract(j.data, '$.manifest_root')=?
                 AND (json_extract(c.value, '$[1]') IS NULL OR EXISTS (SELECT 1 FROM job_requests r WHERE r.job = j.id AND r.request = json_extract(c.value, '$[1]')))
                     != EXISTS (SELECT 1 FROM job_requests r WHERE r.job = j.id AND r.request = json_extract(c.value, '$[2]'))
               ORDER BY j.seq""",
            (dump([list(row) for row in changed]), project, root),
        ).fetchall()
        for row in redefined:
            self.append(row, "redefined", {})

    def _record_attempt_addresses(self, response: dict) -> None:
        """Record which jobs a submission gave each authored address: its items' jobs and the attempt each reused
        run names, when the job belongs to the submission's project and Store and was made for the run's request; and
        the request it gives each address that has an attempt as that address's current request. An address with
        none is given no row, which nothing would read."""
        record = response["record"]
        project, root = record.get("project"), (record.get("command") or {}).get("store")
        if project is None or root is None:
            return
        self._attempts_at_addresses(response, project, root)
        self.db.execute(
            """INSERT INTO address_requests(project, root, address, request)
               SELECT ?1, ?2, key, json_extract(value, '$.request_id') FROM json_each(?3) c
               WHERE json_extract(value, '$.request_id') IS NOT NULL AND EXISTS (
                   SELECT 1 FROM attempt_addresses a WHERE a.project = ?1 AND a.root = ?2 AND a.address = c.key
               )
               ON CONFLICT(project, root, address) DO UPDATE SET request=excluded.request""",
            (project, root, dump(record.get("runs") or {})),
        )

    def _attempts_at_addresses(self, response: dict, project: str, root: str) -> None:
        """Record the jobs a submission gave each address (`_record_attempt_addresses`)."""
        record = response["record"]
        by_address: dict[str, set[str]] = {}
        for item in response.get("items", ()):
            if item.get("job_id") is not None and item.get("run_key") is not None:
                by_address.setdefault(item["run_key"], set()).add(item["job_id"])
        candidates = []
        for address, run in (record.get("runs") or {}).items():
            jobs = set(by_address.get(address, ()))
            if run.get("reused_job_id") is not None:
                jobs.add(run["reused_job_id"])
            candidates.extend((address, job, run.get("request_id")) for job in jobs)
        if not candidates:
            return
        self.db.execute(
            """INSERT OR IGNORE INTO attempt_addresses(project, root, address, job)
               SELECT ?, ?, json_extract(c.value, '$[0]'), j.id
               FROM json_each(?) c JOIN jobs j ON j.id = json_extract(c.value, '$[1]')
               WHERE j.project=? AND EXISTS (SELECT 1 FROM job_requests r WHERE r.job = j.id AND r.request = json_extract(c.value, '$[2]'))
                 AND json_extract(j.data, '$.manifest_root')=?""",
            (project, root, dump(candidates), project, root),
        )

    @staticmethod
    def _shares_scope(source: sqlite3.Row, project: str, store_id: str | None) -> bool:
        if store_id is None:
            return source["store_id"] is None and source["project"] == project
        if source["store_id"] is not None:
            return source["store_id"] == store_id
        try:
            return _managed_store_id(json.loads(source["launch"])) == store_id
        except (OSError, ValueError):
            return False

    def _require_completion_store(self, row: sqlite3.Row, root: str | Path) -> None:
        expected = row["store_id"]
        if expected is None:
            if _uses_managed_store(json.loads(row["launch"])):
                raise CompletionFileError("The Host job has no authenticated Store identity.")
            return
        try:
            observed = self._success_view(root).store.read_store_id()
        except (OSError, ValueError) as error:
            raise CompletionFileError(f"Cannot authenticate the Store for this Host job: {error}") from error
        if observed != expected:
            raise CompletionFileError("This Host job belongs to a different Store.")

    def _live_job(self, project: str, request: str, store_id: str | None) -> sqlite3.Row | None:
        scope, identity = (
            ("store_id=?", store_id) if store_id is not None
            else ("store_id IS NULL AND project=?", project)
        )
        return self.db.execute(
            f"""SELECT {JOB} FROM job_requests r INDEXED BY job_requests_open CROSS JOIN jobs ON jobs.id = r.job
                WHERE r.request=? AND r.open AND {scope} AND state IN {LIVE} ORDER BY seq LIMIT 1""",
            (request, identity),
        ).fetchone()

    def get(self, job_id: str) -> sqlite3.Row | None:
        """The row of the job ``job_id``, with the requests it answers."""
        return self.db.execute(f"SELECT {JOB} FROM jobs WHERE id=?", (job_id,)).fetchone()

    def requests(self, job_id: str) -> dict[str, sqlite3.Row]:
        """What the job ``job_id`` answers: each request's row of `job_requests`."""
        return {row["request"]: row for row in self.db.execute("SELECT * FROM job_requests WHERE job=?", (job_id,))}

    def append(self, row: sqlite3.Row, kind: str, data: dict, now: float | None = None) -> int:
        """Append an event of `kind` about the job of `row`, and return its cursor."""
        return self.db.execute(
            "INSERT INTO events(job, project, kind, data, time) VALUES (?,?,?,?,?)",
            (row["id"], row["project"], kind, dump(data), time.time() if now is None else now),
        ).lastrowid

    def finished(
        self, row: sqlite3.Row, outcome: dict, *, settled: bool = False, answers: Mapping[str, dict] = {},
    ) -> None:
        """End the job of `row` with `outcome`, and each request in ``answers`` with its own, unless the job has ended,
        and block the queued jobs it can no longer satisfy. `settled` when its worker reported the outcome, having
        written what it leaves in the Store."""
        if self._finish(row, outcome, settled=settled, answers=answers):
            self._block_dependents(row["id"], completions=False)

    def _block_dependents(self, ended: str, *, completions: bool) -> None:
        """Block each queued job waiting on an unsatisfied edge from the ended job `ended`, naming the request it
        waited for, then the jobs waiting on those. A completion edge from `ended` is left to `resolve_completions`
        unless `completions`; every edge from a job blocked here is followed."""
        pending = [(ended, completions)]
        while pending:
            parent, through_completions = pending.pop()
            waiting = self.db.execute(
                f"""SELECT {JOB}, min(edges.request) AS waited FROM edges JOIN jobs ON jobs.id=edges.job
                    WHERE edges.parent=? AND NOT edges.satisfied AND jobs.state='queued'
                    {"" if through_completions else "AND NOT edges.authenticated_completion"}
                    GROUP BY jobs.id""",
                (parent,),
            ).fetchall()
            pending.extend(
                (row["id"], True) for row in waiting if self._finish(row, dependency_ended(row["waited"]))
            )

    def _finish(
        self, row: sqlite3.Row, outcome: dict, *, settled: bool = False, answers: Mapping[str, dict] = {},
    ) -> bool:
        if "error" in outcome:
            _FAILURE.validate_python(outcome["error"])
        checkpoint = outcome.get("checkpoint")
        if self._is_managed_launch(row, TRAINING_ENTRYPOINT) and (completion := outcome.get("completion")) is not None:
            root = Path(json.loads(row["launch"])["payload"]["manifest_root"])
            checkpoint = completion_checkpoint(root, completion["checkpoint"]).model_dump(mode="json")
        now = time.time()
        updated = self.db.execute(
            """UPDATE jobs SET state=?, outcome=?, checkpoint=coalesce(checkpoint, ?), ended_at_ms=?
               WHERE id=? AND outcome IS NULL""",
            (
                outcome["outcome"],
                dump(outcome),
                dump(checkpoint) if checkpoint is not None else None,
                int(now * 1000),
                row["id"],
            ),
        )
        if not updated.rowcount:
            return False
        self.db.executemany(
            "UPDATE job_requests SET outcome=? WHERE job=? AND request=?",
            [(dump(answer), row["id"], request) for request, answer in answers.items()],
        )
        self.held.ended(row["id"], row["store_id"])
        if isinstance(error := outcome.get("error"), dict) and error.get("code") == "output_not_kept":
            self.held.drop_gone(row["store_id"], error["producer"], error["outputs"])
        reused = outcome["outcome"] == "reused"
        if not reused:
            self.deferred.discard(row["id"])
        train = self._is_managed_launch(row, TRAINING_ENTRYPOINT)
        if not settled and row["delivery"] and train:
            self._settle_train(row, succeeded=outcome["outcome"] == "succeeded")
        # A live Evaluate's assignments and points are read only while it is queued.
        placed = self.db.execute("DELETE FROM live_evaluations WHERE evaluation=?", (row["id"],)).rowcount
        self.db.execute("DELETE FROM evaluation_points WHERE evaluation=?", (row["id"],))
        if outcome["outcome"] != "succeeded" and placed:
            self._release_live_points(row)
        # An ended job's row holds its latest progress. A Train's progress events are its metric history: kept for one
        # that did not succeed until it is resumed or removed, and on a venue's Host, whose Store the page reads only
        # after collection, until its database ends with its machine.
        self.db.execute(
            """DELETE FROM events WHERE job=? AND kind='progress'
               AND (NOT ? OR (? AND (SELECT session_id FROM session_stream) IS NULL))""",
            (row["id"], train, outcome["outcome"] == "succeeded"),
        )
        self.append(row, "reused" if reused else "terminal", {"outcome": outcome["outcome"]}, now)
        if outcome["outcome"] in {"succeeded", "reused", "blocked", "not_chosen"}:
            forget_reads(self.db, row["id"])
        self.db.execute(
            f"""UPDATE edges SET satisfied=1 WHERE parent=?1 AND publication='' AND NOT authenticated_completion
                AND request IN (SELECT r.request FROM job_requests r JOIN jobs j ON j.id = r.job
                                WHERE r.job=?1 AND {ANSWERED})""",
            (row["id"],),
        )
        if outcome["outcome"] == "not_chosen":
            self.db.execute(
                """UPDATE edges SET satisfied=1 WHERE parent=? AND publication='' AND NOT authenticated_completion
                   AND job IN (SELECT id FROM jobs WHERE json_extract(launch,'$.warm_entrypoint')=?)""",
                (row["id"], LIGHT_ENTRYPOINT),
            )
        return True

    def ingest(self, row: sqlite3.Row, kind: str, data: dict) -> None:
        job_id = row["id"]
        if kind == "accepted":
            self.db.execute(
                "UPDATE jobs SET state='running' WHERE id=? AND state='assigned'", (job_id,)
            )
            data = {}
        elif kind in ("progress", "phase"):
            self.db.execute(f"UPDATE jobs SET {kind}=? WHERE id=?", (dump(data), job_id))
        elif kind == memory.CLAIM_EVENT:
            self.db.execute("DELETE FROM memory_claims WHERE job=?", (job_id,))
            self.db.execute(
                """INSERT INTO memory_claims(job, delivery, claim, need, least, device_limit)
                   SELECT id, delivery, ?, ?, ?, ? FROM jobs WHERE id=?""",
                (data["claim"], data["need"], data["least"], data.get("device_limit"), job_id),
            )
        elif kind == "binding":
            digest = require_text(data.get("binding_sha256"), "binding digest")
            if not self.db.execute(
                "UPDATE jobs SET binding_sha256=? WHERE id=? AND binding_sha256 IS NULL", (digest, job_id),
            ).rowcount and self.db.execute("SELECT binding_sha256 FROM jobs WHERE id=?", (job_id,)).fetchone()[0] != digest:
                raise ValueError("The job reported a second, different binding.")
            data = {}
        elif kind == "publication":
            if self.get(job_id)["state"] in TERMINAL_STATES:
                return
            key = require_text(data.get("key"), "publication key")
            published = self.db.execute("SELECT data FROM publications WHERE job=? AND key=?", (job_id, key)).fetchone()
            if published is not None:
                if json.loads(published[0]) != data:
                    raise ValueError(f"The job published {key} a second time with different data.")
                return
            custody = data.get("checkpoint_custody")
            product = data.get("checkpoint_product")
            if custody is not None and (product is None or custody.get("pointer") != product["checkpoint"]):
                raise ValueError("Checkpoint custody differs from its published checkpoint")
            self.db.execute(
                "INSERT INTO publications VALUES (?,?,?,?)", (job_id, key, self.append(row, kind, {"key": key}), dump(data)),
            )
            self.db.execute(
                "UPDATE edges SET satisfied=1 WHERE parent=? AND publication=?", (job_id, key)
            )
            checkpoint = data.get("checkpoint")
            if product:
                root = Path(json.loads(row["launch"])["payload"]["manifest_root"])
                checkpoint = completion_checkpoint(root, product["checkpoint"]).model_dump(mode="json")
            if checkpoint is not None:
                self.db.execute(
                    "UPDATE jobs SET checkpoint=? WHERE id=?", (dump(checkpoint), job_id)
                )
            if (entry := data.get("train_entry")) is not None:
                self.db.execute("UPDATE jobs SET train_entry=? WHERE id=?", (dump(entry), job_id))
            return
        elif kind == LIVE_EVALUATE_POINT:
            self._ingest_evaluation_point(row, data)
            return
        elif kind == "live_evaluate_error":
            self.evaluation_failed(row, _worker_failure(data, f"the live Evaluate of job {row['id']}"))
            return
        elif kind == "result" and json.loads(row["launch"])["warm_entrypoint"] == LIGHT_ENTRYPOINT:
            # The launcher records the independent terminal status. Draft products
            # remain in the worker log until Store publication accepts them.
            return
        elif kind == "terminal":
            if row["outcome"] is not None:
                return
            outcome = dict(data)
            settled = "signal" not in outcome and "exit" not in outcome
            published = self._publishes(row)
            reported = outcome.pop("requests", None)
            bound = outcome.pop("bound_inputs_sha256", None)
            answers: dict[str, dict] = {}
            if "error" in outcome:
                outcome["error"] = _worker_failure(outcome["error"], f"the end of job {row['id']}")
            if row["event_error"] and outcome["outcome"] == "succeeded":
                outcome = {"outcome": "failed", "error": json.loads(row["event_error"])}
            if row["stop_mode"] == "force" and "signal" in outcome:
                outcome["outcome"] = "stopped"
                outcome.pop("error", None)
            elif row["stop_mode"] == "interrupt" and outcome["outcome"] == "interrupted":
                outcome["error"] = ServiceStopped().model_dump(mode="json")
            if published and reported is not None and outcome["outcome"] in ("succeeded", "failed"):
                try:
                    answers = self._accept_published(row, outcome, reported, bound)
                except (ValueError, KeyError, TypeError, OSError) as error:
                    outcome = {
                        "outcome": "failed", "error": _publication_failure(error, f"accepting the result of job {job_id}"),
                    } if outcome["outcome"] == "succeeded" else outcome
                else:
                    if outcome["outcome"] == "succeeded" and (
                        failed := next((answer["error"] for answer in answers.values() if "error" in answer), None)
                    ) is not None:
                        outcome |= {"outcome": "failed", "error": failed}
            self.finished(row, outcome, settled=settled, answers=answers)
            return
        self.append(row, kind, data)

    def _publishes(self, row: sqlite3.Row) -> bool:
        """Whether the worker of `row` writes its result to the Store: a managed Train, Evaluate or light job."""
        return (
            self._is_managed_launch(row, TRAINING_ENTRYPOINT) or self._is_managed_launch(row, EVALUATE_ENTRYPOINT)
            or json.loads(row["launch"])["warm_entrypoint"] == LIGHT_ENTRYPOINT
        )

    def _accept_published(self, row: sqlite3.Row, outcome: dict, reported: object, bound: object) -> dict[str, dict]:
        """The outcome of each request of a job whose worker wrote its result to the Store, as `job_requests` records
        it, once the result names an outcome for exactly the requests the job answers and the inputs the Host bound for
        it, with the outputs the Store does not keep held from the job's scratch. It reads nothing of the Store."""
        if bound != row["bound_inputs_sha256"]:
            raise ValueError("The job's result names inputs other than those the Host bound for it.")
        if not isinstance(reported, dict) or set(reported) != set(self.requests(row["id"])):
            raise ValueError("The job's result does not state an outcome for each request it answers.")
        outcomes = {request: _REQUEST_OUTCOME.validate_python(value) for request, value in reported.items()}
        if outcome["outcome"] == "succeeded" and self._is_managed_launch(row, TRAINING_ENTRYPOINT):
            self._completion_matches(row, outcome)
        answers = {}
        for request, answer in outcomes.items():
            if isinstance(answer, Unanswered):
                answers[request] = {"error": _FAILURE.dump_python(answer.error, mode="json", by_alias=True)}
                continue
            for held in answer.held:
                assert self.scratch is not None
                self.held.install(
                    row["store_id"], request, held.role, held.name, row["id"],
                    self.scratch(row) / content_object_relative_path(held.sha256), held.sha256, held.size,
                )
            answers[request] = {
                **({"receipt": answer.receipt.model_dump(mode="json")} if answer.receipt is not None else {}),
                **({"held": [f"{held.role}/{held.name}" for held in answer.held]} if answer.held else {}),
                **({"differs": list(answer.differs)} if answer.differs else {}),
            }
        return answers

    def _settle_train(self, row: sqlite3.Row, *, succeeded: bool) -> None:
        """What a Train's worker leaves in the Store when it reports its end, for one that did not: its staged evidence
        released, and its newest publication held as its request's progress unless it succeeded."""
        from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
        from feedbax.persistence.evidence import release_job_staging
        from feedbax.persistence.train_job import hold_train_job, read_named_train_job

        store = ImmutableArtifactBlobProvider(json.loads(row["launch"])["payload"]["manifest_root"])
        release_job_staging(store, row["id"])
        if not succeeded and (job := read_named_train_job(store, row["id"])) is not None:
            hold_train_job(store, job)

    def _release_live_points(self, row: sqlite3.Row) -> None:
        """Release what the live points of the Evaluate of `row`, which ended without success, staged in its Store: no
        receipt names them, and only a succeeded Evaluate's worker releases them in the hold that writes its receipt."""
        from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
        from feedbax.persistence.evidence import release_job_staging

        release_job_staging(ImmutableArtifactBlobProvider(json.loads(row["launch"])["payload"]["manifest_root"]), row["id"])

    def _is_managed_launch(self, row: sqlite3.Row, entrypoint: str) -> bool:
        launch = json.loads(row["launch"])
        return (
            launch["warm_entrypoint"] == entrypoint
            and launch["payload"].get("canonical_request") is not None
        )

    @staticmethod
    def _light_request(launch: dict, project: str, request_id: str):
        from feedbax.host.light_jobs import LightDelivery

        delivery = LightDelivery.model_validate(launch["payload"])
        root, request = delivery.manifest_root, delivery.operation(request_id).request
        if delivery.project_id != project or not root.is_absolute() or root.resolve() != root:
            raise ValueError("Light launch differs from its admitted project, Store or request.")
        view = Store._success_view(root)
        decoded = view.read_request(request)
        if decoded.kind not in light_kinds():
            raise ValueError("Managed light jobs require an Analyze, Render, Report or Synthesize request.")
        return decoded

    def _admitted_inputs(self, job: dict, aliases: Mapping[str, str]) -> JobInputs:
        """The inputs a job being admitted states: its launch's, and an edge to each job it names. An edge whose job is
        not on this Host stands for that job."""
        rows = []
        for edge in job["edges"]:
            parent = aliases.get(edge["job_id"], edge["job_id"])
            source = self.get(parent)
            rows.append(EdgeRow(
                parent, edge.get("request") or (sole_request(source) if source is not None else parent),
                edge.get("authenticated_completion", False),
            ))
        return inputs_of(sole_request(job), job["launch"], rows)

    def _authenticate_pins(self, inputs: JobInputs, payload: dict, reads: "_PinReads") -> "Success | None":
        """Authenticate each pin by what it selects, and each exclusion, against the job's Store; returns the
        predecessor whose terminal checkpoint a pinned Train start is. A pin is read once in an admission, by
        ``reads``."""
        from feedbax.persistence.checkpoint_publication import read_retained_checkpoint
        from feedbax.persistence.evaluation_subject import read_terminal_train_subject
        from feedbax.persistence.metric_exclusion import exclusion_objects
        from feedbax.persistence.train_start import verify_train_start

        started = None
        if not any(isinstance(item, Pinned | Excluded) for item in inputs.all()):
            return started
        root = payload["manifest_root"]
        store = reads.view(root).store
        for item in inputs.all():
            match item:
                case Pinned(producer, Whole(receipt) | Synthesized(receipt)):
                    requested = reads.once((root, "receipt", receipt.sha256), receipt, _receipt_request, store, receipt)
                    if requested != producer:
                        raise ValueError("A pinned receipt names a different request.")
                case Pinned(producer, Terminal(pin)):
                    reads.once(
                        (root, "terminal", producer, pin.receipt.sha256), pin, read_terminal_train_subject, store, pin, producer,
                    )
                case Pinned(_, Held(pin)):
                    for publication in pin.checkpoints:
                        reads.once(
                            (root, "checkpoint", pin.producer.id, publication.transaction.sha256),
                            (publication, pin.producer), read_retained_checkpoint, store, publication, pin.producer,
                        )
                case Pinned(_, Members(members)):
                    for member in members:
                        assert member.checkpoint_model is not None
                        model = member.checkpoint_model
                        reads.once(
                            (root, "checkpoint", model.producer.id, model.publication.transaction.sha256),
                            (model.publication, model.producer),
                            read_retained_checkpoint, store, model.publication, model.producer,
                        )
                case Pinned(producer, Start(start)):
                    started, _ = reads.once(
                        (root, "start", producer, start.receipt.sha256), start, verify_train_start, store, start, producer,
                    )
                case Excluded(producer, product):
                    reads.once(
                        (root, "excluded", producer, product.request.id), product, exclusion_objects, store, product, producer,
                    )
        return started

    def _admitted_model(
        self, job: dict, inputs: JobInputs, *, checkpoint: dict | None, selected: CheckpointSelection | None,
        evaluate: bool, started: "Success | None",
    ) -> tuple[ConditionalProduct, TerminalTrainSubject] | None:
        """Check the form of what a job being admitted reads as its model, once its pins are authenticated; returns a
        conditional checkpoint with its terminal pin, which the Host checks once the job is queued."""
        from feedbax.persistence.canonical_evaluate import (
            BoundEvaluationJobInput, EvaluationRequestBinding, decode_rollout_request, verified_imported_subject,
        )

        payload = job["launch"]["payload"]
        standalone = job["continues"] is None and job["launch"]["warm_entrypoint"] == EVALUATE_ENTRYPOINT
        completion = any(edge.completion for edge in inputs.edges)
        match inputs.model:
            case Content() if evaluate:
                from feedbax.contracts.model_input import read_document_input
                from feedbax.contracts.rollout_request import initial_evaluation_references

                launch = BoundEvaluationJobInput.model_validate(payload)
                if not standalone or job["edges"]:
                    raise ValueError("Initial Evaluate requires a standalone rollout launch.")
                view = self._success_view(str(launch.manifest_root))
                request = RequestObject(id=launch.request_id, object=launch.canonical_request.request, documents=())
                _, _, subject = decode_rollout_request(launch.request_id, view.store.get_object(request.object))
                if subject != launch.canonical_request.subject:
                    raise ValueError("Initial Evaluate differs from its canonical request.")
                for content in initial_evaluation_references(view.read_request(request).inputs).values():
                    read_document_input(content, view.store)
                assert launch.canonical_request.initial_model is not None
                verified_imported_subject(view.store, launch.canonical_request.initial_model, verify_bytes=True)
            case Pinned(_, Synthesized(_, key)) if key is not None:
                self._synthesized_subject(job, inputs.model, standalone=standalone)
            case Edge(_, _, False) if evaluate:
                self._synthesized_subject(job, inputs.model, standalone=standalone)
            case Pinned(_, Terminal(pin)):
                subject = EvaluationRequestBinding.model_validate(payload["canonical_request"]).checkpoint
                if (
                    not evaluate or not standalone or job["edges"] or not isinstance(subject, ProductRef)
                    or subject.role != "checkpoint" or not isinstance(subject.select, LastMember)
                ):
                    raise ValueError("Store terminal subject requires one pinned last checkpoint.")
                return (subject, pin) if isinstance(subject, ConditionalProduct) else None
            case Pinned(_, Held(pin)):
                self._held_form(job, inputs, pin.producer, pin.checkpoints, pin.closure is not None, checkpoint, selected)
            case Pinned(_, Members(members, closure)):
                sources = [member.checkpoint_model for member in members if member.checkpoint_model is not None]
                self._held_form(
                    job, inputs, sources[0].producer, tuple(source.publication for source in sources),
                    closure is not None, checkpoint, selected,
                )
            case Pinned(producer, Start(start)):
                assert started is not None
                job["data"]["checkpoint_source"] = _checkpoint_source(
                    started.attempt, producer, start.pointer.completed_updates,
                )
            case RankedInput():
                if not evaluate or job["continues"] is not None:
                    raise ValueError("Best requires an Evaluate subject.")
            case Edge(_, _, True):
                if evaluate and job["continues"] is not None:
                    raise ValueError("Evaluate requires a Train subject.")
            case None if checkpoint is not None and job["continues"] is None:
                raise ValueError("requires one authenticated checkpoint edge.")
            case _:
                if completion:
                    raise ValueError("A job waits for checkpoints only as its model.")
        return None

    def _synthesized_subject(self, job: dict, model: Input, *, standalone: bool) -> None:
        """Check an Evaluate of a synthesized Model: the Synthesize's product its request names, read from its pinned
        receipt or from the one job its edge names."""
        from feedbax.persistence.canonical_evaluate import BoundEvaluationJobInput, decode_rollout_request

        launch = BoundEvaluationJobInput.model_validate(job["launch"]["payload"])
        subject = launch.canonical_request.model
        if (
            not standalone or subject is None or not is_synthesized_model_product(subject)
            or any(edge["publication"] is not None for edge in job["edges"])
        ):
            raise ValueError("Evaluate requires one exact Synthesize model edge or its pinned receipt.")
        root = str(launch.manifest_root)
        view = self._success_view(root)
        _, _, decoded = decode_rollout_request(launch.request_id, view.store.get_object(launch.canonical_request.request))
        if decoded != subject:
            raise ValueError("Synthesize subject differs from the canonical Evaluate request.")
        if isinstance(model, Edge):
            self._light_parents(job["project"], root, frozenset({subject.request_id}), (model.job,))

    @staticmethod
    def _held_form(
        job: dict, inputs: JobInputs, producer: RequestObject, publications: Sequence, closed: bool,
        checkpoint: dict | None, selected: CheckpointSelection | None,
    ) -> None:
        """Check pinned checkpoints against the selection they stand for: of its Train, in its order, and covering it
        but for the updates a closure shows will not be published."""
        updates = tuple(publication.pointer.completed_updates for publication in publications)
        if (
            job["continues"] is not None or inputs.edges or selected is None or checkpoint is None
            or producer.id != checkpoint.get("request_id")
            or updates != tuple(update for update in selected.coordinates if update in updates)
            or (updates != selected.coordinates and not closed)
        ):
            raise ValueError("Held Train checkpoints are pinned without a checkpoint edge.")

    @staticmethod
    def _light_requests(decoded) -> frozenset[str]:
        from feedbax.contracts.effective_success import exact_model_checkpoint_input

        inputs = [member.reference for members in decoded.inputs.values() for member in members]
        if any(not isinstance(ref, (ProductRef, ContentRef)) for ref in inputs):
            raise ValueError("Light jobs require exact Store inputs or terminal products.")
        exact = exact_model_checkpoint_input(decoded)
        return frozenset(
            ref.request_id for ref in inputs
            if isinstance(ref, ProductRef) and (exact is None or ref != exact[2])
        )

    def _light_parents(self, project: str, root: str, expected: frozenset[str], parents: Sequence[str]) -> list[sqlite3.Row]:
        rows = []
        seen = set()
        store_id = self._success_view(root).store.read_store_id()
        for parent_id in parents:
            source = self.get(parent_id)
            if source is None or sole_request(source) in seen:
                raise ValueError("Light dependency is missing or repeated.")
            if not self._shares_scope(source, project, store_id) or sole_request(source) not in expected:
                raise ValueError("Light dependency differs from its canonical producer or Store.")
            seen.add(sole_request(source))
            rows.append(source)
        if seen != expected:
            raise ValueError("Light dependencies do not cover exactly the canonical producer requests.")
        return rows

    @staticmethod
    def _success_view(root: str | Path):
        from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
        from feedbax.persistence.effective_success import SuccessView

        return SuccessView(ImmutableArtifactBlobProvider(root))

    def _light_receipt(self, view, source: sqlite3.Row, request: str) -> list[str | int]:
        if source["state"] != "succeeded":
            raise ValueError("The exact light producer did not succeed.")
        self._require_completion_store(source, view.store.root)
        answer = self.requests(source["id"]).get(request)
        if answer is None or answer["outcome"] is None:
            raise ValueError("The exact light producer did not answer the request its reader names.")
        ref = ContentObjectRef.model_validate(json.loads(answer["outcome"]).get("receipt"))
        receipt = view.read_receipt(ref)
        if receipt.attempt != answer["attempt"] or receipt.request.id != request:
            raise ValueError("Accepted origin differs from its exact Store receipt.")
        return ref.model_dump(mode="json")

    def _light_result(self, view, source: sqlite3.Row, request: str) -> list[str | int]:
        """The receipt of the result of ``request`` that the job `source` stands for: a reservation's when it was
        reused, else its own."""
        if (ref := self.deferred.retained_receipt(source)) is None:
            return self._light_receipt(view, source, request)
        if view.read_receipt(ref).request.id != request:
            raise ValueError("The retained receipt names a different request.")
        return ref.model_dump(mode="json")

    def inputs(self, row: sqlite3.Row) -> JobInputs:
        """The job's inputs, from its launch and its edges."""
        try:
            return job_inputs(self.db, row["id"], sole_request(row), json.loads(row["launch"]))
        except (ValueError, TypeError, KeyError) as error:
            raise CompletionFileError(str(error)) from error

    def origins(self, row: sqlite3.Row, inputs: JobInputs, *, model: bool = False) -> dict[str, Origin]:
        """The result each input other than the model reads, by producer request, and with ``model`` the model's too: a
        pin's receipt, an exclusion, the result an edge's producer stands for, or the terminal receipt the Host bound
        on a completion edge."""
        root = json.loads(row["launch"])["payload"]["manifest_root"]
        try:
            view = self._success_view(root)
            items = [*inputs.inputs.values(), *([inputs.model] if model else [])]
            return {
                item.producer: origin for item in items
                if isinstance(item, Edge | Pinned | Excluded) and (origin := self._origin(row, item, view)) is not None
            }
        except Unreadable:
            raise
        except (ValueError, TypeError, KeyError, OSError) as error:
            raise CompletionFileError(str(error)) from error

    def _origin(self, row: sqlite3.Row, item: Edge | Pinned | Excluded, view) -> Origin | None:
        match item:
            case Pinned(producer, Whole(receipt)):
                if view.read_receipt(receipt).request.id != producer:
                    raise ValueError("A pinned receipt names a different request.")
                return receipt
            case Edge(_, _, True, bound):
                return TerminalTrainSubject.model_validate(bound["terminal"]).receipt if bound and "terminal" in bound else None
            case Edge(producer, job):
                source = self.get(job)
                if source is None or not self._shares_scope(source, row["project"], view.store.read_store_id()):
                    raise ValueError("An input's producer is missing or in another Store.")
                if source["state"] == "not_chosen":
                    return ExcludedProduct.model_validate(json.loads(source["outcome"])["excluded_product"])
                return ContentObjectRef.model_validate(self._light_result(view, source, producer))
            case _:
                return pinned_origin(item)

    def delivered(self, row: sqlite3.Row, inputs: JobInputs | None = None) -> JobInputs:
        """The job's inputs as its worker opens them and its publication records them: each edge read as the pin it
        became. A completion edge reads as what the Host bound on it, a Train's as the start that binding names; an
        edge to a Synthesize as its Model; any other edge as its producer's result or stated absence."""
        inputs = self.inputs(row) if inputs is None else inputs
        return JobInputs(inputs.kind, self._delivered_model(row, inputs), {
            producer: Pinned(producer, Whole(origin)) if isinstance(origin, ContentObjectRef) else Excluded(producer, origin)
            for producer, origin in self.origins(row, inputs).items()
        })

    def _delivered_model(self, row: sqlite3.Row, inputs: JobInputs) -> Content | Pinned | None:
        payload = json.loads(row["launch"])["payload"]
        try:
            match inputs.model:
                case None | Content() | Pinned():
                    return inputs.model
                case Edge(producer, job, completion, bound) if completion:
                    if bound is None:
                        raise ValueError("The job's checkpoint input is not bound.")
                    selection = model_selection(bound)
                    if inputs.kind == "train":
                        from feedbax.persistence.train_start import store_train_start

                        if not isinstance(selection, Terminal):
                            raise ValueError("A Train starts from its predecessor's last checkpoint.")
                        reference = ProductRef.model_validate(payload["canonical_request"]["checkpoint"])
                        view = self._success_view(payload["manifest_root"])
                        with opening(producer, reference.role):
                            return Pinned(producer, Start(store_train_start(view, selection.subject, reference)))
                    return Pinned(producer, selection)
                case Edge(producer, job) if inputs.kind == "evaluate":
                    synthesized = self._synthesized(row, job, producer)
                    return Pinned(producer, Synthesized(synthesized.receipt, synthesized.key))
                case Edge(producer, job):
                    source = self.get(job)
                    view = self._success_view(payload["manifest_root"])
                    if source is None or not self._shares_scope(source, row["project"], view.store.read_store_id()):
                        raise ValueError("The job's Model input's producer is missing or in another Store.")
                    return Pinned(producer, Synthesized(ContentObjectRef.model_validate(self._light_result(view, source, producer))))
                case RankedInput(edges):
                    bound = [edge.bound for edge in edges if edge.bound is not None]
                    if len(bound) != 1:
                        raise ValueError("An Evaluate has no single bound subject.")
                    (binding,) = bound
                    rank = BestRank.model_validate(payload["canonical_request"]["checkpoint"])
                    from feedbax.persistence.canonical_evaluate import best_bound_rank

                    winner = rank.candidates[best_bound_rank(rank, dict(binding))].request_id
                    return Pinned(winner, model_selection(binding))
                case Excluded():
                    raise ValueError("A job's model is not an exclusion.")
                case _:
                    assert_never(inputs.model)
        except Unreadable:
            raise
        except (ValueError, TypeError, KeyError, OSError) as error:
            raise CompletionFileError(str(error)) from error

    def _synthesized(self, row: sqlite3.Row, job: str, producer: str) -> SynthesizedSubjectBinding:
        """The Model an Evaluate reads from the Synthesize job ``job``: its result's receipt and the Model's key."""
        from feedbax.contracts.model_origin import ModelProductKey

        root = json.loads(row["launch"])["payload"]["manifest_root"]
        try:
            view = self._success_view(root)
            source = self.get(job)
            if source is None or not self._shares_scope(source, row["project"], view.store.read_store_id()):
                raise ValueError("The Synthesize is missing or in another Store.")
            variant, step, run = json.loads(json.loads(source["data"])["run_key"])
            return SynthesizedSubjectBinding(
                receipt=ContentObjectRef.model_validate(self._light_result(view, source, producer)), key=ModelProductKey(variant=variant, step=step, row=run),
            )
        except (ValueError, TypeError, KeyError, OSError) as error:
            raise CompletionFileError(str(error)) from error

    def ended_without(self, row: sqlite3.Row, origins: Mapping[str, Origin]) -> ProducerEndedWithout | None:
        """Whether a reader's producer ended without an item the reader names: each item a light job's or a Train's
        dataset input names is looked up through the resolver in the attempts of the result its origin names."""
        from feedbax.persistence.outputs import read_result

        launch = json.loads(row["launch"])
        payload = launch["payload"]
        reads: dict[str, tuple[str, set[str]]] = {}
        if launch["warm_entrypoint"] == LIGHT_ENTRYPOINT:
            items = _light_operation(payload, sole_request(row)).items
            for role, members in self._light_request(launch, row["project"], sole_request(row)).inputs.items():
                for member in members:
                    if (named := items.get(role, {}).get(member.key)) and isinstance(member.reference, ProductRef):
                        reads.setdefault(member.reference.request_id, (member.reference.role, set()))[1].update(named)
        else:
            request = payload.get("canonical_request") or {}
            for role, named in request.get("dataset_items", {}).items():
                reference = ProductRef.model_validate(request["datasets"][role])
                reads.setdefault(reference.request_id, (reference.role, set()))[1].update(named)
        try:
            view = self._success_view(payload["manifest_root"])
            for producer, (role, names) in reads.items():
                if isinstance(ref := origins.get(producer), ContentObjectRef):
                    reading = read_result(view, ref)
                    if missing := sorted(name for name in names if reading.item(role, name) is None):
                        return ProducerEndedWithout(
                            producer=producer, job=reading.receipt.attempt,
                            outputs=tuple(f"{role}/{name}" for name in missing),
                        )
        except (ValueError, TypeError, KeyError, OSError) as error:
            raise CompletionFileError(str(error)) from error
        return None

    def exclude_empty_light(self, row: sqlite3.Row, origins: Mapping[str, Origin]) -> bool:
        """Propagate an authenticated absence when a required light input has no chosen member."""
        if not any(isinstance(origin, ExcludedProduct) for origin in origins.values()):
            return False
        from feedbax.persistence.metric_exclusion import exclusion_objects

        launch = json.loads(row["launch"])
        payload = launch["payload"]
        try:
            decoded = self._light_request(launch, row["project"], sole_request(row))
            excluded = excluded_inputs(decoded, origins)
            for role, proofs in excluded.items():
                members = decoded.inputs[role]
                if len(members) != len(proofs):
                    continue
                request = _light_operation(payload, sole_request(row)).request
                proof = ExcludedProduct(request=request, cause=EmptyInputExclusion(role=role, members=proofs))
                store = self._success_view(payload["manifest_root"]).store
                exclusion_objects(store, proof, request.id)
                with self.db:
                    self.finished(row, {
                        "outcome": "not_chosen", "reason": f"No chosen producer supplies input {role!r}.",
                        "excluded_product": proof.model_dump(mode="json"),
                    })
                return True
        except (ValueError, KeyError, OSError, TypeError) as error:
            raise CompletionFileError(str(error)) from error
        return False

    def _validate_job(self, job: dict) -> None:
        if not JOB_ID.fullmatch(require_text(job.get("id"), "job id")):
            raise MalformedCall("Job id is not safe for a host path.")
        require_text(job.get("project"), "project")
        requests = job.get("requests")
        if not isinstance(requests, dict) or not requests or any(
            not isinstance(request, str) or not request or custody not in ("kept", "held", "drawn")
            for request, custody in requests.items()
        ):
            raise MalformedCall("A job answers one or more requests, each with its custody.")
        if job.get("slot") not in ("light", "compute"):
            raise MalformedCall("Invalid slot.")
        launch = job["launch"]
        argv = launch["argv"]
        if not argv or not all(isinstance(arg, str) and "\0" not in arg for arg in argv):
            raise MalformedCall("Launch argv must have a command and valid arguments."
            )
        if not Path(argv[0]).is_absolute():
            raise MalformedCall("Launch command must be an absolute path.")
        for key, value in launch["env"].items():
            if not key or "=" in key or "\0" in key or not isinstance(value, str) or "\0" in value:
                raise MalformedCall("Invalid launch environment variable.")
        if launch["warm_entrypoint"] and ":" not in launch["warm_entrypoint"]:
            raise MalformedCall("Warm entrypoint must be module:function.")
        if (source_root := launch.get("project_root")) is not None and (
            not isinstance(source_root, str) or not Path(source_root).is_absolute() or "\0" in source_root
        ):
            raise MalformedCall("Managed project root must be an absolute path.")
        if launch["warm_entrypoint"] == LIGHT_ENTRYPOINT and (
            job["continues"] is not None
            or any(edge["publication"] is not None for edge in job["edges"])
        ):
            raise MalformedCall("Managed light jobs require singleton launches and terminal edges.")

    def admit(
        self, token: str, items: AdmissionItems, record: dict, *, session_id: str | None = None,
    ) -> dict:
        require_text(token, "submission token")
        record = dict(record)
        deferred_roots = record.pop("deferred_roots", None)
        submitted_target = record.get("target")
        try:
            target = attempt_target(submitted_target)
            if submitted_target is not None:
                venue = str(target.session_id) if isinstance(target, SessionTarget) else None
                if venue != session_id:
                    raise ValueError("Execution target differs from the authenticated Host session.")
                if isinstance(target, SessionTarget) and target.realization is None:
                    raise ValueError("Venue admission requires realized execution target evidence.")
        except (TypeError, ValueError) as error:
            raise MalformedCall(str(error)) from error
        with self.db:
            previous = self.db.execute(
                "SELECT response FROM submissions WHERE token=?", (token,)
            ).fetchone()
            if previous:
                saved = json.loads(previous[0])
                if attempt_target(saved["record"].get("target")) != target:
                    raise MalformedCall("Submission token belongs to a different execution target.")
                return saved
            submission = uuid4().hex
            results, aliases, inserted = [], {}, []
            ranked: dict[str, dict] = {}
            considered = set()
            pending_parents: dict[str, tuple[tuple[str, bool], ...]] = {}
            live_drivers: set[str] = set()
            item = None
            pin_reads = _PinReads()
            try:
                self._recheck_reuses(items, record)
                self._redefine_addresses(record)
                for item in items:
                    job = item["job"]
                    run_key = require_text(item["run_key"], "run key")
                    if job is None:
                        disposition = item["disposition"]
                        if disposition not in ("reused", "rejected"):
                            raise MalformedCall("Admission item needs a job or disposition."
                            )
                        results.append(
                            {
                                "run_key": run_key,
                                "job_id": None,
                                "disposition": disposition,
                                "reason": item["reason"],
                            }
                        )
                        continue
                    self._validate_job(job)
                    try:
                        store_id = _managed_store_id(job["launch"], admitting=True)
                        if store_id is None and _uses_managed_store(job["launch"]):
                            raise ValueError("The bound Store has no identity.")
                    except (OSError, ValueError) as error:
                        raise Refused(unreadable(error)) from error
                    job["store_id"] = store_id
                    deferred_reuse = item.get("deferred_reuse")
                    force_execution = item.get("force_execution", False)
                    if type(force_execution) is not bool or (force_execution and deferred_reuse is not None):
                        raise MalformedCall("Invalid deferred admission policy.")
                    if job["data"].get("target") != submitted_target:
                        raise MalformedCall("Job execution target differs from its submission.")
                    job["data"].pop("placement", None)
                    job["data"].pop("placement_detail", None)
                    payload = job["launch"]["payload"]
                    canonical_request = payload.get("canonical_request")
                    light = job["launch"]["warm_entrypoint"] == LIGHT_ENTRYPOINT
                    refused_parents = [
                        edge["job_id"] for edge in job["edges"]
                        if edge["job_id"] in considered and edge["job_id"] not in aliases
                    ]
                    considered.add(job["id"])
                    if light and refused_parents:
                        results.append({
                            "run_key": run_key, "job_id": None, "disposition": "rejected",
                            "reason": f"The exact upstream attempt {refused_parents[0]} was rejected.",
                        })
                        continue
                    evaluate = sole_request(job).startswith("evaluate:") and canonical_request is not None
                    input_path = "/inputs/subject" if evaluate else "/inputs/checkpoint"
                    if canonical_request is not None and not isinstance(canonical_request, dict):
                        raise MalformedCall("Invalid canonical request binding.")
                    if canonical_request is not None and (
                        payload.get("project_id"), payload.get("request_id")
                    ) != (job["project"], sole_request(job)):
                        raise MalformedCall("Canonical launch identity differs from its job.")
                    for edge in job["edges"]:
                        completion = edge.get("authenticated_completion", False)
                        if type(completion) is not bool or (completion and edge["publication"] is not None):
                            raise MalformedCall("Invalid authenticated completion edge.")
                    try:
                        reader = launch_checkpoint(sole_request(job), payload)
                        selected = CheckpointSelection.of(reader[1], reader[0]) if reader is not None else None
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        raise Refused(unreadable(exc)) from exc
                    checkpoint = canonical_request.get("checkpoint") if canonical_request is not None else None
                    if light:
                        if selected is not None and selected.producer_request is not None:
                            checkpoint = {"request_id": selected.producer_request}
                            input_path = f"/inputs/{selected.role}"
                        elif any(edge.get("authenticated_completion") for edge in job["edges"]):
                            raise MalformedCall("Managed operations require an authored exact checkpoint edge.")
                    checkpoint_parents = None
                    condition = None
                    job["data"].pop("checkpoint_source", None)
                    if job["continues"] is not None and (continued := self.get(job["continues"])) is not None and (
                        source := json.loads(continued["data"]).get("checkpoint_source")
                    ) is not None:
                        job["data"]["checkpoint_source"] = source
                    try:
                        inputs = self._admitted_inputs(job, aliases)
                        started = self._authenticate_pins(inputs, payload, pin_reads)
                        condition = self._admitted_model(
                            job, inputs, checkpoint=checkpoint, selected=selected, evaluate=evaluate, started=started,
                        )
                    except (OSError, TypeError, ValueError, KeyError) as error:
                        results.append({
                            "run_key": run_key, "job_id": None, "disposition": "rejected",
                            "reason": f"{input_path}: {error}",
                        })
                        continue
                    best = isinstance(inputs.model, RankedInput)
                    source = None
                    if isinstance(inputs.model, Edge) and inputs.model.completion and job["continues"] is None:
                        checkpoint_parent = inputs.model.job
                        checkpoint_parents = frozenset({checkpoint_parent})
                        source = self.get(checkpoint_parent)
                        if source is None:
                            results.append({
                                "run_key": run_key, "job_id": None, "disposition": "rejected",
                                "reason": f"{input_path}: the selected predecessor was not admitted",
                            })
                            continue
                        source_payload = json.loads(source["launch"])["payload"]
                        if (
                            not self._shares_scope(source, job["project"], store_id)
                            or sole_request(source) != checkpoint.get("request_id")
                            or (store_id is None and source_payload.get("manifest_root") != payload.get("manifest_root"))
                            or source_payload.get("canonical_request") is None
                        ):
                            raise MalformedCall(f"{input_path}: checkpoint edge differs from its canonical input.")
                        if selected is not None and selected.requires_catalog:
                            try:
                                saved = set(_train_launch(source).saved_updates)
                            except (OSError, ValueError):
                                reason = "the selected predecessor's launch is unreadable"
                            else:
                                reason = None if set(selected.coordinates) <= saved else (
                                    "admitted Train catalogue omits requested batches"
                                )
                            if reason is not None:
                                results.append({
                                    "run_key": run_key, "job_id": None, "disposition": "rejected",
                                    "reason": f"{input_path}/checkpoint: {reason}",
                                })
                                continue
                    elif best and not self._best_edges_admitted(job, checkpoint, aliases):
                        results.append({
                            "run_key": run_key, "job_id": None, "disposition": "rejected",
                            "reason": f"{input_path}: a Best candidate was not admitted",
                        })
                        continue
                    ranking = None
                    if best:
                        try:
                            ranking = self._best_ranking(job["project"], payload)
                            if isinstance(ranking, Refusal):
                                raise ValueError(ranking.text())
                        except (OSError, KeyError, TypeError, ValueError) as error:
                            results.append({
                                "run_key": run_key, "job_id": None, "disposition": "rejected",
                                "reason": f"{input_path}: {error}",
                            })
                            continue
                    by_id = self.get(job["id"])
                    continues = job["continues"] or job["launch"]["payload"].get("collected_resume")
                    if (
                        continues is not None
                        and "run_key" in job["data"]
                        and continues == record.get("continues")
                    ):
                        if self.continuation(attempt=continues) is not None:
                            raise Refused(RunAlreadyResumed())
                    live = self._live_job(job["project"], sole_request(job), store_id)
                    matching = by_id if by_id is not None else live
                    different_target = matching is not None and (
                        attempt_target(json.loads(matching["data"]).get("target")) != target
                    )
                    light_parents = tuple(sorted(
                        aliases.get(edge["job_id"], edge["job_id"]) for edge in job["edges"]
                    )) if light else ()
                    different_light_parents = (
                        light and matching is not None
                        and self._parents(matching["id"], pending_parents) != light_parents
                    )
                    if by_id is not None:
                        if (
                            (by_id["project"], sole_request(by_id)) != (job["project"], sole_request(job))
                            or not self._shares_scope(by_id, job["project"], store_id)
                        ):
                            raise MalformedCall("Job id already names a different request.")
                        if different_target or different_light_parents or _canonical_binding_conflicts(job["launch"], by_id["launch"], evaluate=evaluate) or (
                            checkpoint_parents is not None
                            and frozenset(self._parents(by_id["id"], pending_parents, completion=True)) != checkpoint_parents
                        ):
                            raise MalformedCall("Job id already names a different canonical binding.")
                        job_id, disposition = by_id["id"], "admitted"
                    elif live is not None:
                        if different_target or different_light_parents or _canonical_binding_conflicts(
                            job["launch"], live["launch"], evaluate=evaluate, live=True, shared_store=store_id is not None,
                        ) or (
                            checkpoint_parents is not None
                            and frozenset(self._parents(live["id"], pending_parents, completion=True)) != checkpoint_parents
                        ):
                            results.append({
                                "run_key": run_key,
                                "job_id": None,
                                "disposition": "rejected",
                                "reason": (
                                    "The live light request has different exact inputs."
                                    if light else
                                    f"{input_path}: the live Evaluate has a different execution binding."
                                    if evaluate else
                                    "The live Train request has a different store or execution binding."
                                ),
                            })
                            continue
                        if job["continues"] is not None and live["continues"] != job["continues"]:
                            raise Refused(AttemptAlreadyRunning())
                        job_id, disposition = live["id"], "attached"
                        if force_execution:
                            self.deferred.execute(self.get(job_id), occupied=live_drivers)
                    else:
                        self._require_admission_current(
                            job["project"], store_id, job["requests"], item["checked_through"],
                        )
                        placement = None
                        followed = self._followed(inputs) if evaluate else None
                        if deferred_reuse is None and followed is not None and evaluate and selected is not None and selected.allows_gaps:
                            placement = self._place_evaluation(job, followed, selected, live_drivers)
                            job["data"].update(placement=placement["location"], placement_detail=placement)
                        job_id, disposition = job["id"], "admitted"
                        row = self.insert_queued(job, submission)
                        if condition is not None:
                            self._passes_condition(row, payload, *condition)
                        if isinstance(ranking, Ranked):
                            ranked[job_id] = ranking.binding()
                        if deferred_reuse is not None:
                            self.deferred.reserve(row, job, deferred_reuse, deferred_roots)
                        inserted.append(job)
                        pending_parents[job_id] = tuple(
                            (aliases.get(edge["job_id"], edge["job_id"]), edge.get("authenticated_completion", False))
                            for edge in job["edges"]
                        )
                        if placement is not None:
                            self.append(row, live_evaluate.PLACEMENT_EVENT, {})
                    aliases[job["id"]] = job_id
                    results.append(
                        {
                            "run_key": run_key,
                            "job_id": job_id,
                            "disposition": disposition,
                            "reason": None,
                        }
                    )
            except Exception as error:
                error.add_note(_admission_failure(item))
                raise
            for job in inserted:
                self._bind_edges(job, aliases)
            for job_id, binding in ranked.items():
                self._bind_best(job_id, binding)
                self.append(self.get(job_id), "dependency_bound", binding)
            for job in inserted:
                record_reads(self.db, job["id"], sole_request(job), job["launch"], job["edges"])
                forget_superseded(self.db, job["id"])
            for job in inserted:
                self._block_if_dependency_ended(job["id"])
            response = {"id": submission, "token": token, "record": record, "items": results}
            self.db.execute(
                "INSERT INTO submissions VALUES (?,?,?,?)", (submission, token, dump(response), bool(inserted))
            )
            self._record_attempt_addresses(response)
        return response

    def insert_queued(self, job: dict, submission: str | None) -> sqlite3.Row:
        now = time.time()
        self.db.execute(
            "INSERT INTO jobs(id, project, store_id, launch, slot, data, submitted_at_ms, submission) VALUES (?,?,?,?,?,?,?,?)",
            (
                job["id"], job["project"], job["store_id"], dump(job["launch"]), job["slot"],
                dump(job["data"]), int(now * 1000), submission,
            ),
        )
        several = len(job["requests"]) > 1
        self.db.executemany(
            "INSERT INTO job_requests(job, request, custody, attempt) VALUES (?,?,?,?)",
            [
                (job["id"], request, custody, uuid4().hex if several else job["id"])
                for request, custody in sorted(job["requests"].items())
            ],
        )
        row = self.get(job["id"])
        assert row is not None
        self.append(row, "queued", {}, now)
        return row

    def _recheck_reuses(self, items: list[dict], record: dict) -> None:
        """Refuse an admission whose reused results changed after the backend's snapshot.

        Each reused item is checked against one read of the Store's success index. Its Host state (its request
        succeeding again, its terminal Train, its checkpoint selection) is checked again only when an event after
        the snapshot's cursor names its request, its terminal anchor's request or a request its reused attempt read.
        The soundness of a result's objects is not checked here: the backend checked it on this Store, and every
        reader of the result checks it again.
        """
        reused = [item for item in items if item["job"] is None and item["disposition"] == "reused"]
        checked = [item for item in reused if item.get("checked_through") is not None]
        if not checked:
            return
        cursors = {self._admission_position(item["checked_through"]) for item in checked}
        root = require_text((record.get("command") or {}).get("store"), "store")
        project = require_text(record.get("project"), "project")
        try:
            view = self._success_view(root)
            store_id = view.store.read_store_id()
        except (OSError, ValueError) as error:
            raise Refused(AdmissionChanged(detail=str(error))) from error
        changed = {cursor: self._requests_changed_after(cursor, project, store_id) for cursor in cursors}
        for item in checked:
            run = record.get("runs", {}).get(item["run_key"], {})
            request = require_text(run.get("request_id"), "request id")
            attempt = run.get("reused_job_id")
            try:
                ref = ContentObjectRef.model_validate(run["reused_receipt"])
                terminal = (
                    _TERMINAL_REUSE.validate_python(value) if (value := item.get("terminal_reuse")) is not None
                    else None
                )
            except (KeyError, TypeError, ValueError) as error:
                raise Refused(AdmissionChanged(detail=str(error))) from error
            if view.authored_ref(request) != ref:
                raise Refused(AdmissionChanged(detail="The current Store receipt changed."))
            if view.attempt_ref(attempt) != ref:
                raise Refused(AdmissionChanged(detail="The Store receipt differs from its admitted run."))
            requests = changed[self._admission_position(item["checked_through"])]
            if requests and self._reads_any(requests, request, attempt, terminal):
                self._recheck_reuse(view, root, store_id, project, request, ref, terminal, item["checked_through"])

    def _requests_changed_after(self, cursor: int, project: str, store_id: str | None) -> frozenset[str]:
        """The requests of this project's or Store's jobs that have an event after `cursor`: read from the events of
        this project and of each other project with a job in the Store, so that other projects' events cost nothing."""
        return frozenset(row[0] for row in self.db.execute(
            """WITH RECURSIVE sharing(project) AS (
                   SELECT min(project) FROM jobs INDEXED BY jobs_by_store_project WHERE store_id = ?3
                   UNION ALL
                   SELECT (
                       SELECT min(project) FROM jobs INDEXED BY jobs_by_store_project
                       WHERE store_id = ?3 AND project > sharing.project
                   ) FROM sharing WHERE sharing.project IS NOT NULL
               ), scope(project) AS (
                   SELECT ?2 UNION SELECT project FROM sharing WHERE project IS NOT NULL
               )
               SELECT DISTINCT r.request FROM scope
               CROSS JOIN events e INDEXED BY project_event_cursor ON e.project = scope.project AND e.cursor > ?1
               CROSS JOIN jobs j ON j.id = e.job CROSS JOIN job_requests r ON r.job = j.id
               WHERE e.project = ?2 OR j.store_id = ?3""",
            (cursor, project, store_id),
        ))

    def _reads_any(
        self, requests: frozenset[str], request: str, attempt: str | None, terminal: TerminalReuse | None,
    ) -> bool:
        """Whether a reused result's Host state can have changed with an event on one of `requests`: its own request,
        or one its attempt read (`JobInputs.reads`). An attempt with no job here, a collected one, states what it read
        only through ``terminal``."""
        if request in requests:
            return True
        if terminal is not None and terminal.producer in requests:
            return True
        row = self.get(attempt) if attempt is not None else None
        return row is not None and not requests.isdisjoint(self.inputs(row).reads)

    def _recheck_reuse(
        self, view, root: str, store_id: str | None, project: str, request: str, ref: ContentObjectRef,
        terminal: TerminalReuse | None, cursor: HostCursor,
    ) -> None:
        try:
            receipt = view.read_receipt(ref)
            if receipt.request.id != request:
                raise ValueError("The Store receipt differs from its admitted run.")
        except (OSError, TypeError, ValueError, KeyError) as error:
            raise Refused(AdmissionChanged(detail=str(error))) from error
        if terminal is not None:
            self._recheck_terminal_reuse(receipt, project, view, root, terminal)
        row = self.get(receipt.attempt)
        if (
            row is not None and row["project"] == project and row["store_id"] == store_id
            and json.loads(row["data"]).get("manifest_root") == root
            and request.startswith(("analyze:", "evaluate:"))
        ):
            from feedbax.host.current_checkpoints import CurrentCheckpoints

            difference = CurrentCheckpoints(self, view, project).compare(receipt, json.loads(row["launch"]))
            if difference is not None:
                raise Refused(AdmissionChanged(detail=difference.detail))
        self._require_admission_current(project, store_id, (request,), cursor)

    def _recheck_terminal_reuse(self, receipt, project: str, view, root: str, expected: TerminalReuse) -> None:
        from feedbax.contracts.effective_success import EvaluationSubjectValue
        from feedbax.persistence.effective_success import terminal_train_subject

        try:
            (bound,) = receipt.inputs["subject"]
            source = bound.evaluation_subject
            if source is None or source.terminal_receipt is None:
                raise ValueError("The reused Evaluate does not bind a terminal Train product.")
            if source.producer.id != expected.producer:
                raise ValueError("The reused Evaluate names a different Train.")
            pin = terminal_train_subject(view.store, source.producer.id)
            if pin is None or pin.receipt != expected.receipt:
                raise ValueError("The terminal Train receipt changed during admission.")
            if not EvaluationSubjectValue.model_validate(bound.descriptor).matches_terminal_model(pin.model.content):
                raise ValueError("The reused Evaluate binds a different Train model.")
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise Refused(AdmissionChanged(detail=str(error))) from error

    def _admission_position(self, checked_through: HostCursor) -> int:
        """The position an admission was decided at; a cursor the Host cannot answer from changed the decision."""
        position = self.position(checked_through)
        if position is None:
            raise Refused(AdmissionChanged(detail="The Host's event stream is not the one the admission read."))
        return position

    def _require_admission_current(
        self, project: str, store_id: str | None, requests: Iterable[str], checked_through: HostCursor | None,
    ) -> None:
        """Refuse an admission when a job answering one of ``requests`` succeeded after the cursor it was decided at."""
        if checked_through is None:
            return
        checked_through = self._admission_position(checked_through)
        settled = self.db.execute(
            """SELECT r.request FROM json_each(?) asked
               JOIN job_requests r INDEXED BY job_requests_by_request ON r.request = asked.value
               JOIN jobs j ON j.id = r.job
               JOIN events e ON e.job = j.id AND e.kind='terminal' AND e.cursor>?
               WHERE (j.store_id=? OR (j.store_id IS NULL AND e.project=?)) AND j.state='succeeded' LIMIT 1""",
            (dump(sorted(requests)), checked_through, store_id, project),
        ).fetchone()
        if settled:
            raise Refused(AdmissionChanged(detail=f"Request {settled[0]} succeeded during admission."))

    def _parents(
        self, job_id: str, pending: Mapping[str, tuple[tuple[str, bool], ...]], *, completion: bool = False,
    ) -> tuple[str, ...]:
        """The sorted parents of a job, or only its authenticated completion parents.

        A job admitted earlier in the same submission has its edges in `pending`: they are bound after every item.
        """
        if (edges := pending.get(job_id)) is not None:
            return tuple(sorted(parent for parent, authenticated in edges if authenticated or not completion))
        return tuple(row[0] for row in self.db.execute(
            "SELECT parent FROM edges WHERE job=?" + (" AND authenticated_completion" if completion else "")
            + " ORDER BY parent",
            (job_id,),
        ))

    def _best_edges_admitted(self, job: dict, checkpoint: dict, aliases: dict[str, str]) -> bool:
        """Whether every job a ranked Evaluate's edges name is admitted: each a job of a distinct candidate's Train
        request, one for each candidate still to come."""
        path = "/inputs/subject"
        try:
            rule = BestRank.model_validate(checkpoint)
        except ValueError as error:
            raise MalformedCall(f"{path}: invalid Best subject: {error}") from error
        expected = {candidate.request_id for candidate in rule.candidates}
        root = job["launch"]["payload"].get("manifest_root")
        if not isinstance(root, str) or not Path(root).is_absolute():
            raise MalformedCall(f"{path}: Best requires an explicit project store.")
        if any(not edge.get("authenticated_completion") for edge in job["edges"]):
            raise MalformedCall(f"{path}: a Best candidate's edge must be authenticated.")
        admitted = True
        for edge in job["edges"]:
            parent = self.get(aliases.get(edge["job_id"], edge["job_id"]))
            if parent is None:
                admitted = False
                continue
            if not self._shares_scope(parent, job["project"], job["store_id"]) or sole_request(parent) not in expected:
                raise MalformedCall(f"{path}: Best candidate edge differs from its canonical input.")
            expected.remove(sole_request(parent))
        return admitted

    def _best_ranking(self, project: str, payload: dict) -> Ranked | Waiting | Refusal:
        """Rank a ranked Evaluate's candidates as the resolver reads them for this Host."""
        from feedbax.host.current_checkpoints import CurrentCheckpoints

        view = self._success_view(payload["manifest_root"])
        rule = BestRank.model_validate(payload["canonical_request"]["checkpoint"])
        return rank_best(rule, view, CurrentCheckpoints(self, view, project).host_facts)

    def _bind_best(self, job_id: str, binding: dict) -> None:
        """Satisfy a ranked Evaluate's edges with its binding, held by one of them; with no edge, by an edge to itself."""
        updated = self.db.execute(
            """UPDATE edges SET satisfied=1, binding=CASE WHEN parent=(
                   SELECT min(parent) FROM edges WHERE job=? AND authenticated_completion
               ) THEN ? END
               WHERE job=? AND authenticated_completion""",
            (job_id, dump(binding), job_id),
        ).rowcount
        if not updated:
            self.db.execute(
                """INSERT INTO edges(job, parent, request, publication, satisfied, authenticated_completion, binding)
                   SELECT job, job, request, '', 1, 1, ? FROM job_requests WHERE job=?""",
                (dump(binding), job_id),
            )

    def _block_if_dependency_ended(self, job_id: str) -> None:
        ended = self.db.execute(
            f"""SELECT e.request FROM edges e JOIN jobs parent ON parent.id=e.parent
                WHERE e.job=? AND NOT e.satisfied AND NOT e.authenticated_completion AND parent.state IN {TERMINAL}
                ORDER BY e.request""",
            (job_id,),
        ).fetchone()
        if ended is not None and self._finish(row := self.get(job_id), dependency_ended(ended["request"])):
            self._block_dependents(row["id"], completions=True)

    def _bind_edges(self, job: dict, aliases: dict[str, str]) -> None:
        job_id, continues = job["id"], job["continues"]
        payload = job["launch"]["payload"]
        collected = payload.get("collected_resume")
        if collected is not None:
            from feedbax.persistence.train_job import read_train_job

            if continues not in (None, collected) or job["launch"]["warm_entrypoint"] != TRAINING_ENTRYPOINT:
                raise MalformedCall("Collected recovery must name the continued Train attempt.")
            try:
                recovery = read_train_job(self._success_view(payload["manifest_root"]).store, collected)
                if recovery.request.id != sole_request(job):
                    raise ValueError("Collected recovery differs from the original Train request")
            except (OSError, ValueError, KeyError, TypeError) as error:
                raise Refused(CollectedAttemptUnreadable(detail=str(error))) from error
        if continues is not None:
            source = self.get(continues)
            if (
                source is None
                or source["state"] not in TERMINAL_STATES
                or (source["project"], sole_request(source)) != (job["project"], sole_request(job))
            ):
                raise MalformedCall("The earlier job must be settled at the same request.")
            self.db.execute("UPDATE jobs SET continues=? WHERE id=?", (continues, job_id))
            if "run_key" in job["data"]:
                self.append(source, "continued", {})
            if collected is None:
                # A Train's continuation takes its predecessor from the binding it resumes; only its dataset edges
                # carry over.
                self.db.execute(
                    """INSERT INTO edges(job, parent, request, publication, satisfied, authenticated_completion, binding)
                       SELECT ?, parent, request, publication, satisfied, authenticated_completion, binding
                       FROM edges WHERE job=? AND authenticated_completion <> ?""",
                    (job_id, continues, sole_request(job).startswith("train:")),
                )
        if job["launch"]["warm_entrypoint"] == LIGHT_ENTRYPOINT:
            from feedbax.host.light_jobs import LightDelivery, validate_light_requirements

            payload = job["launch"]["payload"]
            try:
                decoded = self._light_request(job["launch"], job["project"], sole_request(job))
                declaration = LightDelivery.model_validate(payload).operation(sole_request(job)).declaration
                definition = declaration.definition if declaration is not None else None
                validate_light_requirements(decoded, definition)
                numerical = definition.numerical if definition is not None else None
                if job["slot"] != ("compute" if numerical else "light") or (
                    numerical and any(
                        job["launch"]["env"].get(key) != value for key, value in numerical.environment().items()
                    )
                ):
                    raise ValueError("Managed delivery worker does not match the declared numerical requirements")
                inputs = self._admitted_inputs(job, aliases)
                stated = {producer for producer, item in inputs.inputs.items() if not isinstance(item, Edge)}
                if not stated <= self._light_requests(decoded):
                    raise ValueError("Retained and excluded deliveries must name authored light inputs.")
                self._light_parents(
                    job["project"], payload["manifest_root"], self._light_requests(decoded) - stated,
                    tuple(item.job for item in inputs.inputs.values() if isinstance(item, Edge)),
                )
            except (ValueError, KeyError, TypeError, OSError) as error:
                raise Refused(unreadable(error)) from error
        for edge in job["edges"]:
            parent = aliases.get(edge["job_id"], edge["job_id"])
            publication = edge["publication"] or ""
            completion = edge.get("authenticated_completion", False)
            source = self.get(parent)
            request = self._edge_request(edge, source)
            if completion:
                if source is None or not self._shares_scope(source, job["project"], job["store_id"]):
                    raise MalformedCall("Completion requires an admitted producer in the same Store.",
                    )
                satisfied = False
            elif publication:
                satisfied = (
                    self.db.execute(
                        "SELECT 1 FROM publications WHERE job=? AND key=?", (parent, publication)
                    ).fetchone()
                    is not None
                )
            else:
                satisfied = source is not None and (
                    self.db.execute(
                        f"""SELECT 1 FROM job_requests r JOIN jobs j ON j.id = r.job
                            WHERE r.job=? AND r.request=? AND {ANSWERED}""",
                        (parent, request),
                    ).fetchone() is not None or (
                        source["state"] == "not_chosen" and job["launch"]["warm_entrypoint"] == LIGHT_ENTRYPOINT
                    )
                )
            cycle = self.db.execute(
                """WITH RECURSIVE ancestors(id) AS (
                       VALUES (?) UNION SELECT edges.parent FROM edges JOIN ancestors ON edges.job=ancestors.id
                   ) SELECT 1 FROM ancestors WHERE id=?""",
                (parent, job_id),
            ).fetchone()
            if cycle:
                raise MalformedCall(f"Job {job_id} has a cyclic dependency.")
            existing = self.db.execute(
                "SELECT authenticated_completion FROM edges WHERE job=? AND parent=? AND request=? AND publication=?",
                (job_id, parent, request, publication),
            ).fetchone()
            if continues is not None and completion and existing is None:
                raise MalformedCall("A continuation cannot add new completion inputs.")
            if existing is not None and bool(existing[0]) != completion:
                raise MalformedCall("Conflicting dependencies on the same producer.")
            self.db.execute(
                """INSERT OR IGNORE INTO edges(job, parent, request, publication, satisfied, authenticated_completion)
                   VALUES (?,?,?,?,?,?)""",
                (job_id, parent, request, publication, int(satisfied), int(completion)),
            )

    @staticmethod
    def _edge_request(edge: Mapping, source: sqlite3.Row | None) -> str:
        """The request of its parent that ``edge`` waits for: the one it names, or the one its parent answers."""
        if (request := edge.get("request")) is not None:
            return request
        if source is None:
            raise MalformedCall(f"An edge to {edge['job_id']}, which this Host does not hold, must name its request.")
        return sole_request(source)

    def forget_jobless_submissions(self) -> int:
        """At start: delete each submission that made no job, whose response answered only a second send of its token
        while the Host that admitted it ran (`ladder.SUBMISSIONS`). The number deleted."""
        with self.db:
            return self.db.execute(
                "DELETE FROM submissions WHERE id IN (SELECT id FROM submissions INDEXED BY submissions_without_job WHERE NOT made_job)"
            ).rowcount

    def submissions(self, *, id: str | None, token: str | None) -> list[dict]:
        rows = self.db.execute(
            "SELECT response FROM submissions WHERE (? IS NULL OR id=?) AND (? IS NULL OR token=?) ORDER BY rowid",
            (id, id, token, token),
        )
        return [json.loads(row[0]) for row in rows]

    def jobs(
        self,
        *,
        project: str | None,
        request: str | None,
        job_id: str | None,
        include_launch: bool,
        job_ids: list[str] | None = None,
        live_store_id: str | None = None,
        requests: list[str] | None = None,
        states: list[str] | None = None,
        edges_of: list[str] | None = None,
    ) -> list[dict]:
        """Read what jobs answer, with their lifecycle times: one row for each job and request it answers, which
        states the job and, as ``request``, ``custody`` and ``answer``, that request, its custody and its own outcome
        (`job_requests`), none until the job ends or when it reads as the job's. A job's `continues` is the attempt it
        continues: its row's, or for a continuation of an attempt collected from another Host, which has no row here,
        the one its launch names.

        With ``requests``, reads only the jobs that answer those requests, through ``job_requests_by_request``, as
        SQLite may otherwise walk every live job; with ``states``, only the jobs in those states. With ``edges_of``, a
        job's edges are read only when it is in one of those states."""
        conditions: list[str] = []
        params: list = []
        if project is not None:
            if live_store_id is None:
                conditions.append("jobs.project=?")
                params.append(project)
            else:
                conditions.append(f"(jobs.project=? OR (jobs.store_id=? AND jobs.state IN {LIVE}))")
                params += [project, live_store_id]
        if request is not None:
            requests = [request] if requests is None else sorted(set(requests) & {request})
        ids = set(job_ids) if job_ids else None
        if job_id is not None:
            ids = {job_id} if ids is None else ids & {job_id}
        if ids is not None:
            conditions.append("jobs.id IN (" + ",".join("?" * len(ids)) + ")")
            params += sorted(ids)
        if requests is not None:
            conditions.append("r.request IN (SELECT value FROM json_each(?))")
            params.append(dump(requests))
        if states is not None:
            conditions.append("jobs.state IN (" + ",".join("?" * len(states)) + ")")
            params += states
        where = "WHERE " + " AND ".join(conditions) if conditions else ""
        rows = self.db.execute(
            f"""SELECT jobs.*, r.request, r.custody, r.attempt, r.outcome AS answer,
                       {_STUDIO_CONTINUATION} AS continued, {_unpublished("jobs")} AS unpublished,
                       COALESCE(jobs.continues, json_extract(jobs.launch, '$.payload.collected_resume')) AS resumes
                FROM {
                    "job_requests r INDEXED BY job_requests_by_request CROSS JOIN jobs ON jobs.id = r.job"
                    if requests is not None and ids is None else "jobs JOIN job_requests r ON r.job = jobs.id"
                } {where}
                ORDER BY jobs.seq, r.request""",
            params,
        )
        result = []
        for row in rows:
            view = {
                key: row[key]
                for key in (
                    "id",
                    "project",
                    "store_id",
                    "request",
                    "custody",
                    "attempt",
                    "slot",
                    "state",
                    "stop_mode",
                    "delivery",
                    "worker_pid",
                    "submitted_at_ms",
                    "ended_at_ms",
                    "seen_at_ms",
                )
            }
            view.update(
                {
                    key: json.loads(row[key]) if row[key] is not None else None
                    for key in JSON_COLUMNS
                }
            )
            view["answer"] = json.loads(row["answer"]) if row["answer"] is not None else None
            view["continues"] = row["resumes"]
            view["continued"] = bool(row["continued"])
            view["resumable"] = bool(row["resumable"])
            view["unpublished"] = bool(row["unpublished"])
            if include_launch:
                view["launch"] = json.loads(row["launch"])
            view["edges"] = [
                {
                    "job_id": edge["parent"],
                    "request": edge["request"],
                    "publication": edge["publication"] or None,
                    "satisfied": bool(edge["satisfied"]),
                    **(
                        {
                            "authenticated_completion": True,
                            "binding": json.loads(edge["binding"])
                            if edge["binding"] is not None
                            else None,
                        }
                        if edge["authenticated_completion"]
                        else {}
                    ),
                }
                for edge in (
                    self.db.execute("SELECT * FROM edges WHERE job=?", (row["id"],))
                    if edges_of is None or row["state"] in edges_of else ()
                )
            ]
            result.append(view)
        return result

    def activity(self, *, project: str | None, after: list[int] | None, limit: int) -> dict:
        """What Activity lists of ``project``, or of every project with none: the jobs that have not ended, unless
        ``after`` is given, and the newest ``limit`` ended ones not seen, those ended before ``after`` (an `[ended_at_ms,
        seq]`) when it is given. Each comes without its launch, and without its edges unless it is queued. With the
        Host's cursor, and ``after`` to read on from while more remain. Reads only through `jobs_shown`, so it costs
        what it returns."""
        index, scope, params = (
            ("jobs_shown_everywhere", "", []) if project is None else ("jobs_shown", "project=? AND", [project])
        )
        before = "AND (ended_at_ms, seq) < (?, ?)" if after is not None else ""
        ended = self.db.execute(
            f"""SELECT id, ended_at_ms, seq FROM jobs INDEXED BY {index}
                WHERE {scope} seen_at_ms IS NULL AND ended_at_ms IS NOT NULL {before}
                ORDER BY ended_at_ms DESC, seq DESC LIMIT ?""",
            [*params, *(after or ()), limit + 1],
        ).fetchall()
        live = [] if after is not None else [job for (job,) in self.db.execute(
            f"SELECT id FROM jobs INDEXED BY {index} WHERE {scope} seen_at_ms IS NULL AND ended_at_ms IS NULL", params,
        )]
        shown = ended[:limit]
        ids = live + [row["id"] for row in shown]
        jobs = self.jobs(
            project=None, request=None, job_id=None, include_launch=False, job_ids=ids, edges_of=["queued"],
        ) if ids else []
        return {
            "cursor": self.cursor(), "jobs": jobs,
            "after": [shown[-1]["ended_at_ms"], shown[-1]["seq"]] if len(ended) > limit else None,
        }

    def see(self, job_ids: list[str]) -> list[str]:
        """Mark seen each of the ended jobs ``job_ids`` not seen yet, each with a `seen` event; the jobs marked."""
        now = time.time()
        with self.db:
            marked = self._mark_seen("jobs", "id IN (SELECT value FROM json_each(?))", [dump(job_ids)], now)
            for row in marked:
                self.append(row, "seen", {}, now)
        return [row["id"] for row in marked]

    def see_all(self, project: str | None) -> list[str]:
        """Mark seen every ended job of ``project``, or of every project with none, that is not seen yet, with one
        `seen_all` event: every job of its scope that ended before it is seen. It is the event of the job last ended
        of those marked, and states ``project`` when there is one. The jobs marked."""
        now = time.time()
        table, scope, params = (
            ("jobs INDEXED BY jobs_shown_everywhere", "1", []) if project is None
            else ("jobs INDEXED BY jobs_shown", "project=?", [project])
        )
        with self.db:
            marked = self._mark_seen(table, scope, params, now)
            if marked:
                last = max(marked, key=lambda row: (row["ended_at_ms"], row["seq"]))
                self.append(last, "seen_all", {} if project is None else {"project": project}, now)
        return [row["id"] for row in marked]

    def _mark_seen(self, table: str, where: str, params: list, now: float) -> list[sqlite3.Row]:
        """Mark seen the ended jobs of ``table`` not seen yet that ``where`` selects, and forget what each read; and
        remove each job that names no Store and was seen before (`_remove_unstored`)."""
        self._remove_unstored(int(now * 1000))
        marked = self.db.execute(
            f"""UPDATE {table} SET seen_at_ms=? WHERE {where} AND ended_at_ms IS NOT NULL AND seen_at_ms IS NULL
                RETURNING id, project, ended_at_ms, seq""",
            [int(now * 1000), *params],
        ).fetchall()
        for row in marked:
            forget_reads(self.db, row["id"])
        return marked

    def _remove_unstored(self, before_ms: int) -> None:
        """Remove each ended job that names no Store, so made no result anywhere, and was seen before ``before_ms``,
        unless it holds the checkpoint a Resume would continue or a live job waits on it. It leaves at the Dismiss after
        the one that saw it, so that the windows that listed it have read the event that took it off."""
        self._remove_jobs([job for (job,) in self.db.execute(
            f"""SELECT id FROM jobs INDEXED BY jobs_unstored_seen
                WHERE store_id IS NULL AND seen_at_ms IS NOT NULL AND seen_at_ms < ?
                AND NOT {_RESUMABLE} AND NOT {_READ_BY_LIVE}""",
            (before_ms,),
        )])

    def ended_attempts(self, store_id: str) -> list[list]:
        """Each ended, seen job of the Store ``store_id``, as ``[job, ended_at_ms, [[attempt, made_result], ...]]``:
        what a collection of that Store reads to find the jobs whose result is gone or that made none."""
        return [
            [job, ended, json.loads(attempts)] for job, ended, attempts in self.db.execute(
                f"""SELECT jobs.id, jobs.ended_at_ms, json_group_array(json_array(
                        r.attempt, json(CASE WHEN json_type(r.outcome, '$.receipt') IS NULL THEN 'false' ELSE 'true' END)
                    )) FROM jobs INDEXED BY jobs_by_store_state JOIN job_requests r ON r.job = jobs.id
                    WHERE jobs.store_id=? AND jobs.state IN {TERMINAL} AND jobs.seen_at_ms IS NOT NULL
                    GROUP BY jobs.id""",
                (store_id,),
            )
        ]

    def forget(self, store_id: str, attempts: list[str], aged: Sequence[str] = ()) -> dict:
        """Forget the answers of ``attempts``, whose results left the Store ``store_id``, and of ``aged``, which made
        none and ended longer ago than the project keeps past results: each one's `job_requests` row, and a job when
        none of its rows is left, with every row that names it (`_remove_jobs`), and the seen record of an attempt
        that ran on a machine. A job that has not ended, is not seen or is waited on by a live job is kept, and an aged
        one that holds the checkpoint a Resume would continue: a named one's checkpoint left the Store with it.
        ``{"forgotten": jobs, "kept": {attempt: why}}``."""
        with self.db:
            found = self.db.execute(
                f"""SELECT r.attempt, r.job,
                        CASE WHEN jobs.state NOT IN {TERMINAL} THEN 'live'
                             WHEN jobs.seen_at_ms IS NULL THEN 'unseen'
                             WHEN named.aged AND {_RESUMABLE} THEN 'resumable'
                             WHEN {_READ_BY_LIVE} THEN 'read'
                        END AS why
                    FROM (
                        SELECT value AS attempt, 0 AS aged FROM json_each(?1)
                        UNION ALL SELECT value, 1 FROM json_each(?2) WHERE value NOT IN (SELECT value FROM json_each(?1))
                    ) named JOIN job_requests r ON r.attempt = named.attempt
                    JOIN jobs ON jobs.id = r.job WHERE jobs.store_id = ?3""",
                (dump(attempts), dump(list(aged)), store_id),
            ).fetchall()
            kept = {row["attempt"]: row["why"] for row in found if row["why"] is not None}
            gone = [row["attempt"] for row in found if row["why"] is None]
            machine = sorted(set(attempts) - {row["attempt"] for row in found})
            self.db.execute(
                "DELETE FROM records WHERE key IN (SELECT 'activity/seen/' || value FROM json_each(?))", (dump(machine),),
            )
            jobs = {row["job"] for row in found if row["why"] is None}
            self.db.execute("DELETE FROM job_requests WHERE attempt IN (SELECT value FROM json_each(?))", (dump(gone),))
            forgotten = [job for (job,) in self.db.execute(
                """SELECT value FROM json_each(?) WHERE NOT EXISTS (SELECT 1 FROM job_requests r WHERE r.job = value)""",
                (dump(sorted(jobs)),),
            )]
            self._remove_jobs(forgotten)
        return {"forgotten": forgotten, "kept": kept}

    def _remove_jobs(self, jobs: list[str]) -> None:
        """Delete the jobs ``jobs`` with every row that names them (`ladder.FORGET`), in the caller's transaction; the
        next release removes their held objects."""
        if not jobs:
            return
        self.held.replaced |= {digest for (digest,) in self.db.execute(
            "SELECT sha256 FROM held_outputs WHERE job IN (SELECT value FROM json_each(?))", (dump(jobs),),
        )}
        self.db.execute("CREATE TEMP TABLE forgotten (id TEXT PRIMARY KEY)")
        self.db.executemany("INSERT INTO temp.forgotten VALUES (?)", [(job,) for job in jobs])
        ladder.run_script(self.db, ladder.FORGET)

    def events(self, after: HostCursor, projects: list[str], limit: int) -> dict:
        """The events after ``after`` of ``projects`` (all with none), at most ``limit`` and about 8 MiB of them, with
        the cursor the page reaches; or ``read_again`` for a cursor this stream cannot answer from."""
        position = self.position(after)
        if position is None:
            return self.read_again()
        project_filter = (
            "AND e.project IN (" + ",".join("?" * len(projects)) + ")" if projects else ""
        )
        rows = self.db.execute(
            f"""SELECT e.cursor, e.job AS job_id, e.project, {requests_column("e.job")}, e.kind, e.data, e.time
                FROM events e
                WHERE cursor>? {project_filter} ORDER BY cursor LIMIT ?""",
            (position, *projects, limit + 1),
        )
        events, remaining = [], 8 * 1024 * 1024
        for row in rows:
            remaining -= len(row["data"].encode())
            if len(events) == limit or (remaining < 0 and events):
                reached = events[-1]["cursor"]
                break
            events.append({**row, "requests": json.loads(row["requests"]), "data": json.loads(row["data"])})
        else:
            reached = self.event_head
        return {
            "events": events, "cursor": {"instance": self.instance, "position": reached}, "head": self.cursor(),
        }

    def job_events(self, job: str, after: int, limit: int) -> dict:
        """One job's events after position ``after``, at most ``limit`` and about 8 MiB of them; ``more`` says whether
        later ones remain. A position is an event's identity, not a cursor of the stream."""
        rows = self.db.execute(
            f"""SELECT e.cursor, e.job AS job_id, e.project, {requests_column("e.job")}, e.kind, e.data, e.time
               FROM events e WHERE e.job=? AND e.cursor>? ORDER BY e.cursor LIMIT ?""",
            (job, after, limit + 1),
        )
        events, remaining, more = [], 8 * 1024 * 1024, False
        for row in rows:
            remaining -= len(row["data"].encode())
            if len(events) == limit or (remaining < 0 and events):
                more = True
                break
            events.append({**row, "requests": json.loads(row["requests"]), "data": json.loads(row["data"])})
        return {"events": events, "more": more}

    @inspect_without_recording()
    def output_facts(self, *, project: str, manifest_root: StoreRoot, requests: list[str]) -> dict:
        """What this Host says of each of ``requests`` in the Store at ``manifest_root``, in `HostFacts`' JSON form."""
        from feedbax.host.current_checkpoints import CurrentCheckpoints
        from feedbax.persistence.outputs import HostFacts

        selection = CurrentCheckpoints(self, self._success_view(manifest_root), project)
        return HostFacts.merged(selection.host_facts(request) for request in requests).json()

    @inspect_without_recording()
    def _project_checkpoints(
        self, rows: list[dict], project: str, root: str, requests: list[str], *, include_producers: bool,
    ) -> tuple[dict, dict, dict, dict]:
        from feedbax.host.current_checkpoints import CurrentCheckpoints
        from feedbax.persistence.canonical_train import StoredTrainBinding

        view = self._success_view(root)
        selection = CurrentCheckpoints(self, view, project)
        wanted = set(requests)
        producers = {}
        held = {}
        retained = {}
        if include_producers:
            trains = {request for request in requests if request.startswith("train:")}
            trains.update(job["request"] for job in rows if job["request"].startswith("train:"))
            for request in trains:
                published = selection.publications(request)
                job = selection.host_facts(request).jobs.get(request)
                last = published.last
                if job is not None:
                    producers[request] = list(job.produces or ())
                elif last is not None:
                    producers[request] = list(StoredTrainBinding.model_validate_json(
                        view.store.get_object(last.binding),
                    ).saved_updates(view.store))
                else:
                    continue
                authored = view.authored_ref(request)
                finished = job is None and authored is not None and last is not None and (
                    view.read_receipt(authored).attempt == last.attempt
                )
                (held if finished else retained)[request] = sorted(published.updates)
        differences = {}
        for job in rows:
            if (
                job["request"] not in wanted or job["state"] != "succeeded"
                or job["data"].get("manifest_root") != root
                or not job["request"].startswith(("analyze:", "evaluate:"))
                or (ref := view.attempt_ref(job["id"])) is None
            ):
                continue
            try:
                receipt = view.read_receipt(ref)
            except (OSError, ValueError):
                continue
            launch = job.get("launch")
            if launch is None:
                launch = json.loads(self.get(job["id"])["launch"])
            if (difference := selection.compare(receipt, launch)) is not None:
                differences[job["id"]] = difference.model_dump(mode="json")
        return differences, producers, held, retained

    def jobs_snapshot(
        self, *, checkpoint_progress_root: StoreRoot | None = None,
        checkpoint_objective_root: StoreRoot | None = None,
        checkpoint_admission: StoreAt | None = None,
        attempt_addresses: StoreAt | None = None,
        held_store: str | None = None,
        requests: list[str] | None = None,
        standing_root: StoreRoot | None = None,
        launch_states: list[str] | None = None,
        reading: list[str] | None = None,
        **filters,
    ) -> dict:
        """Read jobs and what is derived from them.

        With ``requests``, reads the jobs of those requests, of the requests whose jobs were given an asked
        address, and the producers their edges name, and nothing else of the project. ``requests`` in the answer
        names the requests whose jobs it holds in full. With ``standing_root`` as well, the jobs of a request are only
        its live jobs, its last job, its last attempt that ended and the job of its current receipt in that Store, with the attempts each of
        those continues; its other attempts are detail, read by job id. With ``launch_states``, a returned job carries its launch
        only in one of those states; what is derived from the launches is the same. With ``reading`` instead of
        ``requests``, reads the jobs of those requests and the jobs that may still run and read them
        (`feedbax.host.bindings`). With ``held_store`` as well as ``requests``, gives the size of each output held for that
        Store id of the requests read in full.
        """
        addressed = None
        if attempt_addresses is not None:
            if (project := filters.get("project")) is None:
                raise MalformedCall("Attempt addresses require one project.")
            addressed = self._attempt_addresses(project, *attempt_addresses)
        read = None
        if reading is not None:
            ids = self._jobs_reading(reading)
            jobs = self.jobs(**{**filters, "job_ids": ids}) if ids else []
        elif requests is None:
            jobs = self.jobs(**filters)
        else:
            jobs, read = self._jobs_of_requests(requests, attempt_addresses, addressed, standing_root, filters)
        snapshot = {"cursor": self.cursor(), "jobs": jobs}
        if read is not None:
            snapshot["requests"] = sorted(read)
        if held_store is not None:
            if read is None:
                raise MalformedCall("A read of held outputs names the requests it asks for.")
            snapshot["held"] = held_requests(self.db, held_store, read)
        if checkpoint_objective_root is not None and not filters.get("job_id"):
            raise MalformedCall("A checkpoint objective read needs one Evaluate attempt.")
        root = checkpoint_objective_root or checkpoint_progress_root
        if root is not None and filters.get("include_launch"):
            for job in snapshot["jobs"]:
                if (
                    job["state"] in LIVE_STATES and job["request"].startswith("evaluate:")
                    and job["data"].get("manifest_root") == root
                    and job["data"].get("placement_detail") is not None
                ):
                    self._checkpoint_progress(job, include_objective=checkpoint_objective_root is not None)
        if checkpoint_admission is not None:
            project = filters.get("project")
            if project is None:
                raise MalformedCall("Checkpoint admission requires one project.")
            differences, producers, held, retained = self._project_checkpoints(
                snapshot["jobs"], project, *checkpoint_admission,
                include_producers=bool(filters.get("include_launch")),
            )
            snapshot.update(
                checkpoint_differences=differences, checkpoint_catalogs=producers, finished_checkpoints=held,
                retained_checkpoints=retained,
            )
        if addressed is not None:
            snapshot["attempt_addresses"] = addressed
        if launch_states is not None:
            for job in snapshot["jobs"]:
                if job["state"] not in launch_states:
                    job.pop("launch", None)
        return snapshot

    def held_totals(self) -> HeldTotals:
        """What the Host holds over every Store (`feedbax.host.held_outputs.held_totals`)."""
        return held_totals(self.db)

    def _jobs_of_requests(
        self, requests: list[str], attempt_addresses: tuple[str, list[str]] | None,
        addressed: dict[str, list[str]] | None, standing_root: str | None, filters: dict,
    ) -> tuple[list[dict], set[str]]:
        wanted = set(requests)
        if attempt_addresses is not None and filters.get("project") is not None:
            _, addresses = attempt_addresses
            wanted.update(request for (request,) in self.db.execute(
                f"""SELECT request FROM job_requests WHERE job IN (SELECT value FROM json_each(?))
                   UNION SELECT r.request FROM jobs JOIN job_requests r ON r.job = jobs.id
                   WHERE json_extract(jobs.data, '$.run_key') IN (SELECT value FROM json_each(?))
                     AND (jobs.project=? OR (jobs.store_id=? AND jobs.state IN {LIVE}))""",
                (dump(sorted(addressed or ())), dump(addresses), filters["project"], filters.get("live_store_id")),
            ))
        if standing_root is None:
            rows = self.jobs(**filters, requests=sorted(wanted))
        else:
            live = {row["id"] for row in self.jobs(**filters, requests=sorted(wanted), states=list(LIVE_STATES))}
            standing = live | self._current_attempts(standing_root, wanted) | self._latest_attempts(wanted) | self._ended_attempts(standing_root, wanted)
            ids = sorted(standing | self._lineages(standing))
            rows = self.jobs(**{**filters, "job_ids": ids}) if ids else []
        read = {row["id"] for row in rows}
        if producers := sorted({edge["job_id"] for row in rows for edge in row["edges"]} - read):
            rows += self.jobs(**{**filters, "job_ids": producers})
        return rows, wanted

    def _jobs_reading(self, requests: list[str]) -> list[str]:
        """The jobs of ``requests``, and the jobs that may still run and read one of them."""
        return sorted(job for (job,) in self.db.execute(
            f"""SELECT job FROM job_requests WHERE request IN (SELECT value FROM json_each(?1))
               UNION SELECT reader.id FROM json_each(?1) asked JOIN {readers('asked.value')}""",
            (dump(sorted(requests)),),
        ))

    def bindings(self, store_id: str, root: StoreRoot) -> list[dict]:
        """What each job of the Store ``store_id`` at ``root`` that may still run names in it (`feedbax.host.bindings`).
"""
        return [binding.model_dump(mode="json") for binding in bindings(self.db, store_id)]

    def _latest_attempts(self, requests: set[str]) -> set[str]:
        """The last job admitted for each of ``requests``, whose outcome is the request's status when it did not
        succeed."""
        return {job for (job,) in self.db.execute(
            """SELECT (
                   SELECT jobs.id FROM job_requests r INDEXED BY job_requests_by_request CROSS JOIN jobs ON jobs.id = r.job
                   WHERE r.request=asked.value ORDER BY jobs.seq DESC LIMIT 1
               ) FROM json_each(?) AS asked""",
            (dump(sorted(requests)),),
        ) if job is not None}

    def _ended_attempts(self, root: str, requests: set[str]) -> set[str]:
        """The last job of each of ``requests`` in the Store at ``root`` that ended by itself or was stopped, which says
        how long its last attempt took; a later job may have been blocked or reused. Each is found from its newest job
        in each such state, whatever the request's history."""
        if (store_id := self._success_view(root).store.read_store_id()) is None:
            return set()
        return {job for (job,) in self.db.execute(
            """SELECT jobs.id FROM json_each(?1) AS asked JOIN jobs ON jobs.seq=(
                   SELECT max(seq) FROM (
                       SELECT (
                           SELECT max(jobs.seq) FROM job_requests r INDEXED BY job_requests_by_request CROSS JOIN jobs ON jobs.id = r.job
                           WHERE r.request=asked.value AND jobs.store_id=?2 AND jobs.state=ended.value
                       ) AS seq
                       FROM json_each('["succeeded","failed","interrupted","stopped"]') AS ended
                   )
               )""",
            (dump(sorted(requests)), store_id),
        )}

    def _lineages(self, jobs: set[str]) -> set[str]:
        """The attempts each continued job continues, back to its first, which a Train's terminal receipt and its
        Resume are read from."""
        return {anchor for (anchor,) in self.db.execute(
            """WITH RECURSIVE lineage(id, continues) AS (
                   SELECT id, continues FROM jobs WHERE id IN (SELECT value FROM json_each(?))
                   UNION SELECT jobs.id, jobs.continues FROM jobs JOIN lineage ON jobs.id = lineage.continues
               ) SELECT id FROM lineage""",
            (dump(sorted(jobs)),),
        )}

    def _current_attempts(self, root: str, requests: set[str]) -> set[str]:
        """The jobs of ``requests`` whose receipt is their request's current receipt in the Store at ``root``, found
        from the Store's index without reading a receipt."""
        view = self._success_view(root)
        current = {
            request: ref for request in requests if (ref := view.authored_ref(request)) is not None
        }
        return {
            job for job, request in self.db.execute(
                "SELECT job, request FROM job_requests WHERE request IN (SELECT value FROM json_each(?))",
                (dump(sorted(current)),),
            )
            if view.attempt_ref(job) == current[request]
        }

    def live_projects(self) -> list[str]:
        """The projects with a job that may still run."""
        return [project for (project,) in self.db.execute(f"SELECT DISTINCT project FROM jobs WHERE state IN {LIVE}")]

    def touched_requests(
        self, *, project: str, after: HostCursor, live_store_id: str | None = None,
    ) -> dict:
        """The requests an event after ``after`` can have changed the evidence of, and the cursor this read is at;
        or ``read_again`` for a cursor this stream cannot answer from.

        These are the requests of this project's or Store's jobs with such an event and, when the event is not one of
        `OWN_JOB_EVENTS`, the requests whose jobs have an edge to one of those requests' jobs, whose edges and
        checkpoints the event can change."""
        position = self.position(after)
        if position is None:
            return self.read_again()
        changed = {request: bool(reaches) for request, reaches in self.db.execute(
            f"""SELECT r.request, max(e.kind NOT IN ({",".join("?" * len(OWN_JOB_EVENTS))}))
                FROM events e CROSS JOIN jobs j ON j.id=e.job CROSS JOIN job_requests r ON r.job=j.id
                WHERE e.cursor>? AND (e.project=? OR j.store_id=?) GROUP BY r.request""",
            (*sorted(OWN_JOB_EVENTS), position, project, live_store_id),
        )}
        reaching = sorted(request for request, reaches in changed.items() if reaches)
        readers = {row[0] for row in self.db.execute(
            """SELECT DISTINCT child.request FROM job_requests parent INDEXED BY job_requests_by_request
               CROSS JOIN edges e ON e.parent=parent.job AND e.request=parent.request
               CROSS JOIN job_requests child ON child.job=e.job
               WHERE parent.request IN (SELECT value FROM json_each(?))""",
            (dump(reaching),),
        )} if reaching else set()
        return {"cursor": self.cursor(), "requests": sorted(changed.keys() | readers)}

    def _attempt_addresses(self, project: str, root: str, addresses: list[str]) -> dict[str, list[str]]:
        """Read which authored rows were given each exact attempt, including attached aliases and reused results."""
        result: dict[str, list[str]] = {}
        for job, address in self.db.execute(
            """SELECT job, address FROM attempt_addresses JOIN jobs ON jobs.id=attempt_addresses.job
               WHERE attempt_addresses.project=? AND root=? AND address IN (SELECT value FROM json_each(?))
""",
            (project, root, dump(addresses)),
        ):
            result.setdefault(job, []).append(address)
        return result

    @inspect_without_recording()
    def _checkpoint_progress(self, job: dict, *, include_objective: bool) -> None:
        """Read the adjudicated Train path and its live point progress at the snapshot cursor."""
        edge = next((edge for edge in job["edges"] if edge.get("authenticated_completion")), None)
        if edge is None:
            # Bound at admission: it waits on nothing and was not placed live.
            return
        binding = edge["binding"]
        pending = None
        points: Sequence[dict] = ()
        is_live = job["data"]["placement"] == "live"
        observed = None
        if binding is not None:
            points = binding.get("live_evaluation_points", ())
            if points and "held" in binding:
                observed = _held_observation(job, HeldTrainSubject.model_validate(binding["held"]), points)
        elif not is_live:
            pending = self._request_pending_checkpoint(job)
        else:
            launch = job["launch"]
            anchor = edge["job_id"]
            selection = CheckpointSelection.of(launch_checkpoint(job["request"], launch["payload"])[1])
            tip = live_evaluate.pinned_tip(self.db, job["id"])
            if tip is None:
                # Before delegation only the admitted root can receive the live owner.
                tip = self.get(anchor)
                if tip["state"] in TERMINAL_STATES:
                    return
            candidate = self._completion_candidate(anchor, selection, tip=tip["id"], observe=True)
            if include_objective and candidate.rejections:
                job["checkpoint_objective_error"] = True
            pending = candidate.pending
            if (observed := candidate.observation) is not None:
                members = observed["members"]
                points = live_evaluate.selected_points(self.db, job["id"], members)
                if pending is not None and tip["state"] in LIVE_STATES:
                    reported = {point["publication_cursor"] for point in points}
                    scoring = min((
                        member["checkpoint"]["completed_updates"] for member in members
                        if member["producer_job_id"] == tip["id"] and member["publication_cursor"] not in reported
                    ), default=None)
                    if scoring is not None:
                        pending = pending | {"next_update": scoring}
        subject = job["launch"]["payload"]["canonical_request"]["checkpoint"]
        job["checkpoint_progress"] = {
            "pending": pending,
            "points": [
                {
                    "job_id": point["checkpoint"]["run_id"],
                    "request_id": subject["request_id"],
                    "completed_updates": point["checkpoint"]["completed_updates"],
                    "publication_cursor": point["publication_cursor"],
                    "transaction_root_sha256": point["checkpoint"]["transaction_root_sha256"],
                    "status": point["result"]["status"],
                }
                for point in points
            ],
        }
        if include_objective and is_live and observed is not None:
            publications = {member["publication_cursor"]: member for member in observed["members"]}
            selected = []
            for point in points:
                member = publications.get(point["publication_cursor"])
                if member is None or point["checkpoint"] != member["checkpoint"]:
                    job["checkpoint_objective_error"] = True
                    return
                selected.append({
                    "point": point,
                    "producer_job_id": member["producer_job_id"],
                    "producer_request_id": member["request_id"],
                    "binding_sha256": member["binding_sha256"],
                })
            job["checkpoint_objective"] = {
                "lineage": observed["lineage"],
                "gaps": observed.get("gaps", ()),
                "points": selected,
            }

    def _request_pending_checkpoint(self, job: dict) -> dict | None:
        """What an ordinary Evaluate still waits on from its Train request, as the resolver's facts state it: while the
        request has no receipt and a job of it is live or its newest attempt can resume, the items it has not bound,
        from that attempt; else nothing."""
        from feedbax.host.current_checkpoints import CurrentCheckpoints
        from feedbax.persistence.canonical_evaluate import EvaluationRequestBinding
        from feedbax.persistence.outputs import Bound, Updates, checkpoint_read, resolve

        payload = job["launch"]["payload"]
        read = checkpoint_read(EvaluationRequestBinding.model_validate(payload["canonical_request"]).checkpoint)
        if read is None:
            return None
        view = self._success_view(payload["manifest_root"])
        if view.authored_ref(read.producer) is not None:
            return None
        facts = CurrentCheckpoints(self, view, job["project"]).host_facts(read.producer)
        if read.producer not in facts.jobs and read.producer not in facts.resumable:
            return None
        results = resolve(read, view, facts)
        if all(isinstance(result, Bound) for result in results):
            return None
        attempt = self.get(facts.attempts[read.producer])
        assert attempt is not None
        boundary = (
            bound_input(json.loads(attempt["launch"])["payload"]).get("resume") if attempt["state"] in LIVE_STATES
            else json.loads(attempt["checkpoint"]) if attempt["checkpoint"] is not None else None
        )
        updates = read.items.updates if isinstance(read.items, Updates) else ()
        return _pending_checkpoint(attempt, boundary, tuple(
            update for update, result in zip(updates, results, strict=True) if not isinstance(result, Bound)
        ))

    def stopped_checkpoint(self, *, job_id: str, project: str, manifest_root: StoreRoot) -> int | None:
        """The update a stopped Train attempt saved last, when the resolver binds its request's checkpoint at that update
        to this attempt's publication."""
        from feedbax.contracts.effective_success import CheckpointModelSourceEvidence
        from feedbax.contracts.method_checkpoint import CheckpointLatestPointer
        from feedbax.host.current_checkpoints import CurrentCheckpoints
        from feedbax.persistence.outputs import Bound, Read, Updates, resolve

        job = self.db.execute(
            f"SELECT data, outcome, {requests_column()} FROM jobs WHERE id=? AND project=? AND state='stopped'",
            (job_id, project),
        ).fetchone()
        if (
            job is None or not job["outcome"] or not sole_request(job).startswith("train:")
            or json.loads(job["data"]).get("manifest_root") != manifest_root
        ):
            return None
        checkpoint = json.loads(job["outcome"]).get("checkpoint")
        update = checkpoint.get("completed_updates") if isinstance(checkpoint, dict) else None
        if type(update) is not int or update <= 0:
            return None
        view = self._success_view(manifest_root)
        try:
            (result,) = resolve(
                Read(sole_request(job), "checkpoint", Updates((update,))), view,
                CurrentCheckpoints(self, view, project).host_facts(sole_request(job)),
            )
        except (OSError, KeyError, ValueError):
            return None
        if (
            isinstance(result, Bound) and isinstance(result.evidence, CheckpointModelSourceEvidence)
            and result.evidence.publication.pointer == CheckpointLatestPointer.model_validate(checkpoint["pointer"])
        ):
            return update
        return None

    def address_requests(self, addresses: list[list[str]]) -> list[list[str]]:
        """The current request of each `[project, root, address]` that has one, as `[project, root, address, request]`."""
        return [
            list(row) for row in self.db.execute(
                """SELECT a.project, a.root, a.address, a.request FROM json_each(?) c JOIN address_requests a
                   ON a.project = json_extract(c.value, '$[0]') AND a.root = json_extract(c.value, '$[1]') AND a.address = json_extract(c.value, '$[2]')""",
                (dump(addresses),),
            )
        ]

    def record_get_many(self, keys: list[str]) -> dict:
        return {
            key: json.loads(value)
            for key, value in self.db.execute(
                "SELECT key, value FROM records WHERE key IN (SELECT value FROM json_each(?))", (dump(keys),),
            )
        }

    def record_get(self, key: str) -> dict | None:
        return self.record_get_many([key]).get(key)

    def hold_output(self, store_id: str, root: StoreRoot, request: str) -> dict[str, dict[str, str]]:
        """Place or renew a viewer's hold on the outputs of `request` in the Store `store_id` at `root`; the held objects' paths (`HeldOutputs.hold`)."""
        return self.held.hold(store_id, request)

    def keep_success(self, job: str, receipt: dict) -> None:
        """Name `receipt`, a kept receipt of the attempt `job` that supersedes the one the job names (`SuccessView.keep`),
        as that job's success, and end the viewer hold Keep Result placed to copy its output, which then falls to the
        release rule. Naming it again changes nothing."""
        from feedbax.persistence.outputs import read_result

        row = self.get(job)
        if row is None or row["state"] != "succeeded":
            raise MalformedCall(f"Job {job} has no success to keep.")
        ref = ContentObjectRef.model_validate(receipt)
        root = json.loads(row["launch"])["payload"]["manifest_root"]
        self._require_completion_store(row, root)
        answers = {
            request: json.loads(answer["outcome"]) for request, answer in self.requests(job).items()
            if answer["outcome"] is not None
        }
        if any(answer.get("receipt") == ref.model_dump(mode="json") for answer in answers.values()):
            return
        reading = read_result(self._success_view(root), ref)
        request = reading.receipt.request.id
        published = answers.get(request, {}).get("receipt")
        if (
            reading.ref != ref or published is None or reading.receipt.attempt != self.requests(job)[request]["attempt"]
            or ContentObjectRef.model_validate(published) not in reading.custody
        ):
            raise MalformedCall(f"Receipt {ref.sha256} does not keep the success of job {job}.")
        with self.db:
            self.db.execute(
                "UPDATE job_requests SET outcome=? WHERE job=? AND request=?",
                (dump(answers[request] | {"receipt": ref.model_dump(mode="json")}), job, request),
            )
            self.append(row, "kept", {})
            self.held.end_hold(row["store_id"], request)

    def record_put(self, key: str, value: dict) -> None:
        with self.db:
            self._write_record(key, value)

    def _write_record(self, key: str, value: dict) -> None:
        self.db.execute(
            "INSERT INTO records VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, dump(value)),
        )

    def mark_satisfied(self, job_id: str, edge: dict) -> None:
        with self.db:
            row = self.get(job_id)
            if row is not None and json.loads(row["launch"])["warm_entrypoint"] == LIGHT_ENTRYPOINT:
                raise MalformedCall("Managed light edges require the exact producer to succeed.")
            updated = self.db.execute(
                """UPDATE edges SET satisfied=1 WHERE job=? AND parent=? AND publication=?
                   AND (?4 IS NULL OR request=?4) AND NOT authenticated_completion""",
                (job_id, edge["job_id"], edge["publication"] or "", edge.get("request")),
            )
            if not updated.rowcount:
                raise MalformedCall(f"Job {job_id} has no such dependency.")

    def policy(self, *, compute: int | None = None, light: int | None = None) -> dict[str, int]:
        with self.db:
            for slot, value in (("compute", compute), ("light", light)):
                if value is None:
                    continue
                if type(value) is not int or not 1 <= value <= 64:
                    raise MalformedCall("Slot capacity must be from 1 to 64.")
                self.db.execute("UPDATE policy SET capacity=? WHERE slot=?", (value, slot))
        return dict(self.db.execute("SELECT slot, capacity FROM policy"))

    def memory(self, *, limit: int | None = None, default: bool = False) -> dict[str, int]:
        """The bytes runs on this Host may use, after setting them to `limit` or, with `default`, back to the
        default; with the default and the machine's memory."""
        if limit is not None and (type(limit) is not int or limit <= 0 or default):
            raise MalformedCall("Memory for runs must be a positive number of bytes.")
        with self.db:
            if default:
                self.db.execute("DELETE FROM memory_limit")
            elif limit is not None:
                self.db.execute("INSERT OR REPLACE INTO memory_limit VALUES (1, ?)", (limit,))
        chosen = self.memory_limit()
        fallback = memory.default_limit()
        return {
            "limit": fallback if chosen is None else chosen, "default": fallback, "total": memory.machine_bytes(),
        }

    def memory_limit(self) -> int | None:
        row = self.db.execute("SELECT bytes FROM memory_limit").fetchone()
        return None if row is None else row[0]

    def memory_claims(self) -> list[sqlite3.Row]:
        """The claims of live attempts, in the order they were asked; a claim of an ended attempt is released."""
        rows = self.db.execute(
            f"""SELECT memory_claims.*, jobs.state IN {ACTIVE} AND jobs.delivery=memory_claims.delivery AS live
                FROM memory_claims LEFT JOIN jobs ON jobs.id=memory_claims.job ORDER BY asked"""
        ).fetchall()
        if released := [(row["job"],) for row in rows if not row["live"]]:
            with self.db:
                self.db.executemany("DELETE FROM memory_claims WHERE job=?", released)
        return [row for row in rows if row["live"]]

    def answer_claim(self, job_id: str, granted: int | None) -> None:
        """Record a grant, or with None drop a refused claim."""
        with self.db:
            if granted is None:
                self.db.execute("DELETE FROM memory_claims WHERE job=?", (job_id,))
            else:
                self.db.execute("UPDATE memory_claims SET granted=? WHERE job=?", (granted, job_id))

    def stop(self, job_ids: list[str], mode: str, *, service: bool = False) -> list[dict]:
        if mode not in ("checkpoint", "force") and not (service and mode == "interrupt"):
            raise MalformedCall("Unknown stop mode.")
        strength = {None: 0, "checkpoint": 1, "interrupt": 2, "force": 3}
        results = []
        with self.db:
            for job_id in job_ids:
                row = self.get(job_id)
                if row is None:
                    results.append({"job_id": job_id, "error": JobMissing().model_dump(mode="json")})
                    continue
                state = row["state"]
                if state in LIVE_STATES and strength[mode] > strength[row["stop_mode"]]:
                    mode_for_job = "checkpoint" if state == "queued" and mode == "interrupt" else mode
                    self.db.execute("UPDATE jobs SET stop_mode=? WHERE id=?", (mode_for_job, job_id))
                    if state == "queued":
                        self.finished(row, {"outcome": "stopped"})
                        state = "stopped"
                    else:
                        self.db.execute("UPDATE jobs SET state='stopping' WHERE id=?", (job_id,))
                        self.append(row, "stopping", {"mode": "force" if mode == "interrupt" else mode})
                        state = "stopping"
                results.append({"job_id": job_id, "state": state})
        return results

    def _completed_product(self, attempt: sqlite3.Row) -> tuple[dict | None, str | None]:
        """Authenticate a successful attempt's product or report its absence."""
        outcome = json.loads(attempt["outcome"])
        completion = outcome.get("completion")
        if completion is None:
            return None, "Producer has no authenticated completion."
        root = self._check_completion_identity(attempt, outcome)
        verify_completion_files(root, completion)
        return completion, None

    def _check_completion_identity(self, attempt: sqlite3.Row, outcome: dict) -> Path:
        root = Path(json.loads(attempt["launch"])["payload"]["manifest_root"])
        self._require_completion_store(attempt, root)
        self._completion_matches(attempt, outcome)
        return root

    def _completion_matches(self, attempt: sqlite3.Row, outcome: dict) -> None:
        """Require the completion of a Train's `outcome` to name the attempt, its binding, receipt and last checkpoint
        as the Host recorded them."""
        completion = outcome.get("completion")
        (binding_sha256,) = self.db.execute("SELECT binding_sha256 FROM jobs WHERE id=?", (attempt["id"],)).fetchone()
        launch = json.loads(attempt["launch"])["payload"]
        checkpoint = outcome.get("checkpoint")
        if self._is_managed_launch(attempt, TRAINING_ENTRYPOINT):
            published = json.loads(attempt["checkpoint"]) if attempt["checkpoint"] else launch.get("resume")
            if published is not None:
                checkpoint = published["pointer"]
        if (
            not isinstance(completion, dict)
            or binding_sha256 is None
            or completion.get("binding_sha256") != binding_sha256
            or completion.get("producer_job_id") != attempt["id"]
            or completion.get("request_id") != sole_request(attempt)
            or completion.get("checkpoint") != checkpoint
            or not completion.get("receipt")
            or not completion.get("checkpoint")
        ):
            raise CompletionFileError(
                "Completion does not match its admitted producer and terminal outcome."
            )

    def _checkpoint_members(
        self, path: tuple[sqlite3.Row, ...], selection: CheckpointSelection,
    ) -> tuple[list[int], list[dict]]:
        """Collect one path through exact ancestor recovery pointers."""
        coordinates = selection.coordinates
        found = {}
        keys = [f"checkpoint:{coordinate}" for coordinate in coordinates]
        placeholders = ",".join("?" for _ in keys)
        for index, attempt in enumerate(path):
            boundary = (
                json.loads(path[index + 1]["launch"])["payload"]["resume"]
                if index + 1 < len(path) else None
            )
            if index + 1 < len(path) and boundary is None:
                continue
            upper = boundary["completed_updates"] if boundary is not None else None
            resume = json.loads(attempt["launch"])["payload"].get("resume")
            lower = resume["completed_updates"] if resume is not None else -1
            rows = self.db.execute(
                f"SELECT cursor, data FROM publications WHERE job=? AND key IN ({placeholders}) ORDER BY cursor",
                (attempt["id"], *keys),
            )
            for row in rows:
                publication = json.loads(row["data"])
                coordinate = int(publication["key"].split(":")[1])
                pointer = publication.get("checkpoint_product", {}).get("checkpoint")
                if coordinate <= lower or (upper is not None and (
                    coordinate > upper or (coordinate == upper and pointer != boundary["pointer"])
                )):
                    continue
                if coordinate in found:
                    raise CompletionFileError(f"Ambiguous checkpoint publication at batch {coordinate}.")
                found[coordinate] = (attempt, publication, row["cursor"])
        missing = [coordinate for coordinate in coordinates if coordinate not in found]
        if missing and not selection.allows_gaps:
            return missing, []
        members = []
        verified_attempts = set()
        for coordinate in coordinates:
            if coordinate not in found:
                continue
            attempt, publication, cursor = found[coordinate]
            (digest,) = self.db.execute("SELECT binding_sha256 FROM jobs WHERE id=?", (attempt["id"],)).fetchone()
            if digest is None:
                raise CompletionFileError("Checkpoint publication has no admitted binding.")
            launch = json.loads(attempt["launch"])["payload"]
            if "checkpoint_product_error" in publication:
                raise CompletionFileError(publication["checkpoint_product_error"])
            if attempt["id"] not in verified_attempts:
                self._require_completion_store(attempt, launch["manifest_root"])
                verified_attempts.add(attempt["id"])
            member = verify_selected_publication(
                publication,
                attempt=attempt["id"], request=sole_request(attempt),
                root=Path(launch["manifest_root"]), binding_sha256=digest,
            )
            members.append(member | {"publication_cursor": cursor})
        return missing, members

    def continuation(self, *, attempt: str) -> str | None:
        """The Studio job that continues ``attempt``: a Resume of this Host's job, or of an attempt collected from
        another Host. An attempt has at most one; a Resume that ended unpublished does not count."""
        row = self.db.execute(
            f"""SELECT id FROM jobs WHERE continues=? AND {_continuation("jobs")}
               UNION ALL SELECT id FROM jobs WHERE json_extract(launch, '$.payload.collected_resume')=?
                 AND {_continuation("jobs")}
               LIMIT 1""",
            (attempt, attempt),
        ).fetchone()
        return row[0] if row is not None else None

    def checkpoint_for_export(
        self, *, job_id: str, project: str, manifest_root: StoreRoot, update: int,
    ) -> dict | None:
        """Authenticate a checkpoint on the named attempt's exact recovery lineage."""
        coordinates = finite_coordinates((update,))
        attempt = self.get(job_id)
        if (
            attempt is None or attempt["project"] != project or not sole_request(attempt).startswith("train:")
            or json.loads(attempt["data"]).get("manifest_root") != manifest_root
        ):
            return None
        try:
            self._require_completion_store(attempt, manifest_root)
        except CompletionFileError as error:
            raise Refused(CheckpointUnreadable(detail=str(error))) from error
        path = [attempt]
        while path[-1]["continues"] is not None:
            ancestor = self.get(path[-1]["continues"])
            if ancestor is None or (ancestor["project"], sole_request(ancestor)) != (project, sole_request(attempt)):
                raise Refused(CheckpointUnavailable())
            path.append(ancestor)
        read = self._completion_candidate(
            path[-1]["id"], CheckpointSelection(coordinates, requires_catalog=False), tip=job_id, observe=True,
        )
        if read.binding is not None:
            checkpoint = read.binding["checkpoint_selection"]["members"][0]["checkpoint"]
            return completion_checkpoint(Path(manifest_root), checkpoint).model_dump(mode="json")
        if read.rejections:
            raise Refused(CheckpointUnreadable(detail=read.rejections[-1].message))
        return None

    def _series_closure(self, attempt: sqlite3.Row, path: tuple[sqlite3.Row, ...]) -> dict | None:
        if attempt["state"] == "succeeded":
            completion, _ = self._completed_product(attempt)
            return {"kind": "completion", "product": completion} if completion is not None else None
        if attempt["state"] in {"stopped", "failed", "interrupted"} and attempt["checkpoint"] is not None:
            boundary = json.loads(attempt["checkpoint"])
            selection = CheckpointSelection((boundary["completed_updates"],), False)
            _, members = self._checkpoint_members(path, selection)
            if members and members[0]["checkpoint"] == boundary["pointer"]:
                return {"kind": "recovery", "product": members[0]}
        return None

    def _completion_candidate(
        self, anchor: str, selection: CheckpointSelection, *, tip: str, observe: bool = False,
    ) -> _CompletionCandidate:
        """Select the exact checkpoint publications of one Train attempt's lineage: ``tip`` and the attempts it
        continues back to ``anchor``. Its readers are tied to that attempt: live placement and export."""
        try:
            if (source := self.get(anchor)) is not None and source["state"] == "reused":
                retained = self.deferred.exact_source(source)
                tip = retained["id"]
                while retained["continues"] is not None:
                    retained = self.get(retained["continues"])
                    assert retained is not None
                anchor = retained["id"]
            lineage = []
            current: str | None = tip
            while current is not None:
                row = self.get(current)
                if row is None:
                    raise KeyError(f"Train attempt {current} is unknown")
                lineage.append(row)
                current = None if current == anchor else row["continues"]
            if lineage[-1]["id"] != anchor:
                raise ValueError("The Train attempt does not continue the selected anchor")
        except Refused as refused:
            (refusal,) = refused.refusals
            return _CompletionCandidate(None, refusal.model_dump(mode="json"), [])
        except (KeyError, OSError, ValueError) as error:
            return _CompletionCandidate(None, host_defect(error, f"reading the lineage of job {tip}"), [])
        lineage.reverse()
        rejections: list[_CompletionRejection] = []
        path: tuple[sqlite3.Row, ...] = ()
        previous_boundary = None
        for attempt in lineage:
            attempt_id = attempt["id"]
            resume = json.loads(attempt["launch"])["payload"].get("resume")
            if path and previous_boundary is None:
                return _CompletionCandidate(None, NoResumableCheckpoint(
                    at=Place(path=f"/inputs/{selection.role}/checkpoint"),
                ).model_dump(mode="json"), rejections)
            if path and (
                (attempt["project"], sole_request(attempt)) != (lineage[0]["project"], sole_request(lineage[0]))
                or dump(resume, sort_keys=True) != previous_boundary
            ):
                rejections.append(_CompletionRejection(
                    attempt_id, "continuation", "The continuation does not resume its Train attempt's checkpoint.",
                ))
                return _CompletionCandidate(None, InputDamaged().model_dump(mode="json"), rejections)
            path = (*path, attempt)
            is_tip = attempt_id == tip
            try:
                absent, members = self._checkpoint_members(path, selection)
            except CompletionFileError as error:
                rejections.append(_CompletionRejection(attempt_id, "checkpoint_selection", str(error)))
                # An exact publication is immutable within this path, including on resume.
                can_publish = selection.requires_catalog and not selection.allows_gaps
                absent, binding, observation = (), None, None
            else:
                can_publish = True
                binding = observation = None
                if members or selection.allows_gaps:
                    coordinates = selection.coordinates
                    binding = {
                        "dependency_job_id": anchor,
                        "checkpoint_selection": {
                            "requested": list(coordinates),
                            "selector_sha256": selector_sha256(anchor, coordinates),
                            "lineage_tip": attempt_id,
                            "lineage": [member["id"] for member in path],
                            "members": members,
                        },
                    }
                    if observe:
                        observation = binding["checkpoint_selection"].copy()
                    if not absent and (not observe or is_tip):
                        waiting = _pending_checkpoint(attempt, resume, ()) if (
                            observe and attempt["state"] in LIVE_STATES
                        ) else None
                        return _CompletionCandidate(binding, None, rejections, waiting, observation)
            state = attempt["state"]
            resumable = bool(attempt["resumable"])
            boundary = json.loads(attempt["checkpoint"]) if resumable and attempt["checkpoint"] is not None else (
                None if resumable else resume
            )
            previous_boundary = dump(boundary, sort_keys=True) if resumable else None
            if not is_tip:
                continue
            if binding is not None:
                binding["checkpoint_selection"]["gaps"] = [
                    {"update": update, "reason": "checkpoint_unavailable"} for update in absent
                ]
                try:
                    closure = self._series_closure(attempt, path)
                except CompletionFileError as error:
                    rejections.append(_CompletionRejection(attempt_id, "checkpoint_selection", str(error)))
                    closure = None
                if closure is not None:
                    binding["checkpoint_selection"]["closure"] = closure
                    if state == "succeeded":
                        return _CompletionCandidate(
                            binding, None, rejections,
                            observation=binding["checkpoint_selection"] if observe else None,
                        )
            if resumable or state in LIVE_STATES:
                # A continuation starts after its recovery coordinate.
                pending = (selection.allows_gaps and state in LIVE_STATES) or (
                    can_publish and (
                        selection.requires_catalog or boundary is None
                        or any(update > boundary["completed_updates"] for update in (
                            absent if selection.allows_gaps else selection.coordinates[:1]
                        ))
                    )
                )
                if pending:
                    waiting = (
                        _pending_checkpoint(attempt, boundary, absent)
                        if observe and selection.allows_gaps else None
                    )
                    return _CompletionCandidate(None, None, rejections, waiting, observation if waiting else None)
            if rejections:
                return _CompletionCandidate(None, InputDamaged().model_dump(mode="json"), rejections)
            if binding is not None and "closure" in binding["checkpoint_selection"]:
                return _CompletionCandidate(
                    binding, None, rejections,
                    observation=binding["checkpoint_selection"] if observe else None,
                )
            at = Place(path=f"/inputs/{selection.role}/checkpoint")
            return _CompletionCandidate(None, (
                CheckpointsNotSaved(updates=tuple(absent), at=at) if binding is not None or absent
                else NoResumableCheckpoint(at=at)
            ).model_dump(mode="json"), rejections)
        raise AssertionError("The lineage ends at its tip")

    def _ingest_evaluation_point(self, producer: sqlite3.Row, data: dict) -> None:
        owner = live_evaluate.assigned_evaluation(self.db, producer, producer["delivery"])
        if owner is None or owner["state"] != "queued":
            return
        if owner["id"] != data.get("evaluation_job_id"):
            self.evaluation_failed(producer, host_defect(
                ValueError("Live Evaluate point names a different owning attempt."), f"the live Evaluate of job {producer['id']}",
            ))
            return
        try:
            point, cursor = live_evaluate.authenticate_point(self.db, producer, owner, data)
            data = point.model_dump(mode="json")
            existing = self.db.execute(
                "SELECT data FROM evaluation_points WHERE evaluation=? AND publication_cursor=?", (owner["id"], cursor),
            ).fetchone()
            if existing is not None:
                if json.loads(existing[0]) != data:
                    raise CompletionFileError("Conflicting live Evaluate points for one checkpoint.")
                return
        except (OSError, KeyError, TypeError, ValueError) as error:
            self.evaluation_failed(producer, host_defect(error, f"the live Evaluate of job {producer['id']}"))
            return
        self.db.execute("INSERT INTO evaluation_points VALUES (?,?,?)", (owner["id"], cursor, dump(data)))
        self.append(owner, LIVE_EVALUATE_POINT, {})

    def evaluation_failed(self, producer: sqlite3.Row, failure: dict) -> None:
        owner = live_evaluate.assigned_evaluation(self.db, producer, producer["delivery"])
        if owner is not None and owner["state"] == "queued":
            self.finished(owner, {"outcome": "failed", "error": failure})

    def _followed(self, inputs: JobInputs) -> sqlite3.Row | None:
        """The Host job of the Train attempt an Evaluate's placement follows: the job its subject waits for, or the
        attempt whose publications its pinned held checkpoints are; None for any other subject, or an attempt that ran
        elsewhere."""
        match inputs.model:
            case Edge(_, job, True):
                return self.get(job)
            case Pinned(_, Held(pin)):
                last = pin.checkpoints[-1] if pin.checkpoints else pin.closure.checkpoint
                return self.get(last.pointer.run_id)
        return None

    def _place_evaluation(self, job: dict, producer: sqlite3.Row, selection: CheckpointSelection, occupied: set[str]) -> dict:
        from feedbax.training.validation_placement import (
            ValidationQualification, place_validation, validation_runtime,
        )

        source = json.loads(producer["launch"])
        spec = _train_launch(producer).spec
        # Live dispatch never changes the Train publication schedule.
        supported = (
            source.get("warm_entrypoint") == TRAINING_ENTRYPOINT
            and producer["continues"] is None
            and spec.checkpoint_initialization is None
            and set(selection.coordinates) <= set(spec.saved_updates())
        )
        qualification = None
        if raw := job["data"].pop("validation_qualification", None):
            qualification = ValidationQualification.model_validate(raw)
            if (
                qualification.train_request != sole_request(producer)
                or qualification.evaluate_request != sole_request(job)
            ):
                raise MalformedCall("Validation qualification differs from the admitted requests.")
            if qualification.runtime != validation_runtime(source):
                qualification = None
        placement = place_validation(
            selection.coordinates,
            producer_started=producer["state"] != "queued" or producer["delivery"] != 0,
            live_products_supported=supported,
            budget=qualification.budget if qualification is not None else None,
        )
        if placement.location == "live":
            if producer["id"] in occupied or live_evaluate.choose_evaluation(self.db, producer) is not None:
                placement = ValidationPlacement(location="ordinary", reason="driver_occupied")
            else:
                occupied.add(producer["id"])
        return placement.model_dump(mode="json", exclude_none=True) | (
            {"evidence": qualification.evidence} if qualification is not None else {}
        )

    def _resolve_best(self, job: sqlite3.Row, payload: dict) -> None:
        """Rank a waiting ranked Evaluate once no candidate is still to come, and bind the winner as a ``Last`` read
        binds it; or end it with the reason it cannot rank."""
        from feedbax.persistence.train_metrics import MetricUnavailable

        try:
            ranking = self._best_ranking(job["project"], payload)
        except MetricUnavailable:
            self.finished(job, job_failed(MetricMissing(at=Place(path="/inputs/subject")), outcome="blocked"))
            return
        except (OSError, KeyError, TypeError, ValueError) as error:
            self.finished(job, {"outcome": "blocked", "error": host_defect(error, f"ranking job {job['id']}")})
            return
        match ranking:
            case Waiting():
                return
            case Refusal():
                self.finished(job, job_failed(ranking.within(Place(path="/inputs/subject")), outcome="blocked"))
            case Ranked():
                binding = ranking.binding()
                self._bind_best(job["id"], binding)
                self.append(job, "dependency_bound", binding)

    def _resolve_checkpoint_edge(self, job: sqlite3.Row, parent: str, payload: dict) -> None:
        """Bind a reader's waiting edge on a Train through the resolver: an Evaluate's to the publications of the
        updates it reads or its Train's terminal Model, an Analyze's to its input members. Keep waiting while the
        Train's lineage can still publish what it reads; else end the reader with the refusal, as
        `producer_ended_without` when the job it waited on has ended."""
        from feedbax.contracts.effective_success import exact_model_checkpoint_input
        from feedbax.host.current_checkpoints import CurrentCheckpoints
        from feedbax.persistence.canonical_evaluate import EvaluationRequestBinding
        from feedbax.persistence.outputs import (
            Bound, Last, Pending, Read, Updates, can_still_publish, checkpoint_members, checkpoint_pin, checkpoint_read,
            resolve, series_gaps,
        )

        evaluate = sole_request(job).startswith("evaluate:")
        train = sole_request(job).startswith("train:")
        path = "/inputs/subject"
        try:
            view = self._success_view(payload["manifest_root"])
            if evaluate:
                reference = EvaluationRequestBinding.model_validate(payload["canonical_request"]).checkpoint
                read = checkpoint_read(reference)
                if read is None:
                    raise ValueError("The Evaluate's waiting input names no Train checkpoint")
            elif train:
                path = "/inputs/checkpoint"
                reference = ProductRef.model_validate(payload["canonical_request"]["checkpoint"])
                read = Read(reference.request_id, "checkpoint", Last())
            else:
                exact = exact_model_checkpoint_input(view.read_request(_light_operation(payload, sole_request(job)).request))
                if exact is None:
                    raise ValueError("The Analyze's waiting input names no Train checkpoint")
                role, member, reference = exact
                path = f"/inputs/{role}"
                read = checkpoint_read(reference)
            facts = CurrentCheckpoints(self, view, job["project"]).host_facts(read.producer)
            results = resolve(read, view, facts)
            pin = (
                checkpoint_pin(read, results, view, gaps=series_gaps(reference), host=facts) if evaluate or train
                else checkpoint_members(
                    read, results, member.key, view, facts, series=series_gaps(reference),
                )
            )
        except (OSError, KeyError, TypeError, ValueError) as error:
            self.finished(job, {"outcome": "blocked", "error": host_defect(error, f"binding the input of job {job['id']}")})
            return
        if isinstance(pin, Pending):
            return
        if isinstance(pin, UpdateNotSaved | ProducerHasNoResult) and can_still_publish(
            read, results, view, facts, gaps=series_gaps(reference),
        ):
            return
        if isinstance(pin, Refusal):
            producer = self.get(parent)
            if producer is not None and producer["state"] in TERMINAL_STATES:
                pin = ProducerEndedWithout(producer=read.producer, job=parent, outputs=tuple(
                    f"{read.role}/{update}" if update is not None else read.role
                    for update, result in zip(
                        read.items.updates if isinstance(read.items, Updates) else (None,), results, strict=True,
                    )
                    if not isinstance(result, Bound)
                ))
            self.finished(job, job_failed(pin.within(Place(path=path)), outcome="blocked"))
            return
        if isinstance(reference, ConditionalProduct):
            assert isinstance(pin, TerminalTrainSubject)
            if not self._passes_condition(job, payload, reference, pin):
                return
        match pin:
            case HeldTrainSubject():
                binding = {"held": pin.model_dump(mode="json")}
            case TerminalTrainSubject():
                binding = {"terminal": pin.model_dump(mode="json")}
            case (members, closure):
                binding = {
                    "checkpoints": [item.model_dump(mode="json") for item in members],
                    "closure": closure.model_dump(mode="json") if closure is not None else None,
                }
        self.db.execute(
            """UPDATE edges SET satisfied=1, binding=?
               WHERE job=? AND parent=? AND authenticated_completion AND NOT satisfied""",
            (dump(binding), job["id"], parent),
        )
        if train:
            assert isinstance(pin, TerminalTrainSubject)
            predecessor = view.read_receipt(pin.receipt)
            last = last_checkpoint(predecessor)
            assert last is not None
            self.db.execute(
                "UPDATE jobs SET data=json_set(data, '$.checkpoint_source', json(?)) WHERE id=?",
                (dump(_checkpoint_source(
                    predecessor.attempt, read.producer, last.update,
                )), job["id"]),
            )
        self.append(job, "dependency_bound", binding)

    def _passes_condition(
        self, job: sqlite3.Row, payload: dict, reference: ConditionalProduct, pin: TerminalTrainSubject,
    ) -> bool:
        """Whether the Train's final metrics meet an Evaluate's rule; one that does not ends as not chosen."""
        from feedbax.contracts.run_rule import METRIC_CONDITION_FALSE
        from feedbax.persistence.evaluation_subject import read_terminal_train_subject
        from feedbax.persistence.train_metrics import passes_final_metric_condition

        try:
            store = self._success_view(payload["manifest_root"]).store
            receipt, _ = read_terminal_train_subject(store, pin, reference.request_id)
            if passes_final_metric_condition(store, receipt, reference):
                return True
        except (OSError, TypeError, KeyError, ValueError) as error:
            self.finished(job, {"outcome": "blocked", "error": host_defect(error, f"reading the rule of job {job['id']}")})
            return False
        canonical = payload["canonical_request"]
        proof = ExcludedProduct(
            request=RequestObject.model_validate({
                "id": sole_request(job), "object": canonical["request"], "documents": canonical.get("documents", ()),
            }),
            cause=MetricExclusion(train=pin.receipt),
        )
        self.finished(job, {
            "outcome": "not_chosen", "reason": METRIC_CONDITION_FALSE,
            "excluded_product": proof.model_dump(mode="json"),
        })
        return False

    def resolve_completions(self) -> None:
        """Bind or end each queued job's waiting completion edges whose producer has changed: an edge is read again
        only when an event names its job or a job of its producer's request."""
        with self.db:
            head, woken = self.jobs_with_events(self._completions_seen)
            self._completions_seen = head
            if woken == []:
                return
            rows = self.db.execute(
                """SELECT e.job, e.parent FROM edges e JOIN jobs j ON j.id=e.job
                   WHERE e.authenticated_completion AND NOT e.satisfied AND j.state='queued'
                   ORDER BY j.seq, e.parent"""
            ).fetchall() if woken is None else self.db.execute(
                """WITH woken(id) AS (SELECT value FROM json_each(?)),
                        producers(request) AS (
                            SELECT DISTINCT r.request FROM woken JOIN job_requests r ON r.job = woken.id
                        ),
                        touched(job, parent) AS (
                            SELECT e.job, e.parent FROM woken CROSS JOIN edges e ON e.job=woken.id
                            UNION
                            SELECT e.job, e.parent FROM producers
                            CROSS JOIN edges e INDEXED BY edges_waiting_completion
                                ON e.request=producers.request AND e.authenticated_completion AND NOT e.satisfied
                        )
                   SELECT DISTINCT e.job, e.parent FROM touched t
                   CROSS JOIN edges e ON e.job=t.job AND e.parent=t.parent
                   JOIN jobs j ON j.id=e.job
                   WHERE e.authenticated_completion AND NOT e.satisfied AND j.state='queued'
                   ORDER BY j.seq, e.parent""",
                (json.dumps(woken),),
            ).fetchall()
            candidates: dict[tuple, _CompletionCandidate] = {}
            best_processed = set()
            for edge in rows:
                job = self.get(edge["job"])
                if job["state"] != "queued":
                    continue
                anchor = edge["parent"]
                launch = json.loads(job["launch"])
                evaluate = sole_request(job).startswith("evaluate:")
                reader = launch_checkpoint(sole_request(job), launch["payload"]) if evaluate else None
                if reader is not None and isinstance(reader[1], BestRank):
                    if job["id"] not in best_processed:
                        self._resolve_best(job, launch["payload"])
                        best_processed.add(job["id"])
                    continue
                if not evaluate or json.loads(job["data"]).get("placement") != "live":
                    self._resolve_checkpoint_edge(job, anchor, launch["payload"])
                    continue
                try:
                    selection = CheckpointSelection.of(reader[1])
                except (CompletionFileError, OSError, KeyError, TypeError, ValueError) as error:
                    self.finished(job, {"outcome": "blocked", "error": host_defect(error, f"reading job {job['id']}")})
                    continue
                tip = live_evaluate.pinned_tip(self.db, job["id"])
                if tip is None:
                    producer = self.get(anchor)
                    if producer["state"] in TERMINAL_STATES:
                        self.finished(job, job_failed(ProducerUnassigned(), outcome="interrupted"))
                    continue
                if tip["state"] in LIVE_STATES:
                    continue
                key = anchor, selection, tip["id"]
                if key in candidates:
                    candidate = candidates[key]
                else:
                    candidate = candidates[key] = self._completion_candidate(anchor, selection, tip=tip["id"])
                binding, error = candidate.binding, candidate.error
                if error is not None:
                    outcome = "interrupted" if error.get("code") in _ENDED_WITHOUT_CHECKPOINTS else "blocked"
                    self.finished(job, {"outcome": outcome, "error": error})
                elif binding is not None:
                    try:
                        binding = self._live_held(job, launch["payload"], binding["checkpoint_selection"])
                    except CompletionFileError:
                        self.finished(job, job_failed(InputDamaged(), outcome="blocked"))
                        continue
                    except (OSError, KeyError, TypeError, ValueError) as error:
                        self.finished(job, {"outcome": "blocked", "error": host_defect(error, f"binding job {job['id']}")})
                        continue
                    self.db.execute(
                        """UPDATE edges SET satisfied=1, binding=?
                           WHERE job=? AND parent=? AND authenticated_completion AND NOT satisfied""",
                        (dump(binding), edge["job"], anchor),
                    )
                    self.append(job, "dependency_bound", binding)

    def _live_held(self, job: sqlite3.Row, payload: dict, walked: dict) -> dict:
        """A live Evaluate's binding once the attempt it followed has ended: its Train's publications as ``{held}``,
        with their closure, read through the resolver and required to be the publications the walk of that attempt's
        lineage selected, and the points the Evaluate scored beside them."""
        from feedbax.host.current_checkpoints import CurrentCheckpoints
        from feedbax.persistence.outputs import checkpoint_pin, checkpoint_read, resolve, series_gaps

        reference = launch_checkpoint(sole_request(job), payload)[1]
        read = checkpoint_read(reference)
        view = self._success_view(payload["manifest_root"])
        facts = CurrentCheckpoints(self, view, job["project"]).host_facts(read.producer)
        pin = checkpoint_pin(read, resolve(read, view, facts), view, gaps=series_gaps(reference), host=facts)
        if not isinstance(pin, HeldTrainSubject) or [
            source.pointer.model_dump(mode="json") for source in pin.checkpoints
        ] != [member["checkpoint"] for member in walked["members"]]:
            raise CompletionFileError("The Store's publications differ from those of the attempt the Evaluate followed.")
        return {
            "held": pin.model_dump(mode="json"),
            "live_evaluation_points": live_evaluate.selected_points(self.db, job["id"], walked["members"]),
        }

    def verify_delivered(self, row: sqlite3.Row, inputs: JobInputs) -> None:
        """Authenticate the model of ``inputs``, the job's `delivered` inputs, against the Store: a Train's terminal
        Model as its reader's rule asks, and each checkpoint's content, refused as `output_unreadable` when its bytes
        are gone. A start was verified when the Host read it."""
        from feedbax.persistence.checkpoint_publication import model_product, read_retained_checkpoint
        from feedbax.persistence.evaluation_subject import read_terminal_train_subject
        from feedbax.persistence.receipt_content import verify_success_content
        from feedbax.persistence.train_metrics import passes_final_metric_condition

        if not isinstance(model := inputs.model, Pinned):
            return
        payload = json.loads(row["launch"])["payload"]
        self._require_completion_store(row, payload["manifest_root"])
        view = self._success_view(payload["manifest_root"])
        store = view.store

        def checkpoint(publication: CheckpointPublicationSource, producer: RequestObject) -> None:
            with opening(model.producer, f"checkpoint/{publication.pointer.completed_updates}"):
                manifest, _ = read_retained_checkpoint(store, publication, producer)
                verify_success_content(store, model_product(manifest))

        try:
            match model.selection:
                case Terminal(pin, ranking):
                    rule = (payload.get("canonical_request") or {}).get("checkpoint")
                    if ranking is not None:
                        from feedbax.persistence.canonical_evaluate import best_bound_rank

                        best_bound_rank(BestRank.model_validate(rule), model_fields(model.selection), store=store)
                    if isinstance(rule, dict) and rule.get("kind") == "conditional":
                        producer = view.read_receipt(pin.receipt)
                        if not passes_final_metric_condition(store, producer, ConditionalProduct.model_validate(rule)):
                            raise ValueError("The producer's final metrics do not meet the rule.")
                    with opening(model.producer, "checkpoint"):
                        read_terminal_train_subject(store, pin, model.producer)
                case Held(pin):
                    for publication in pin.checkpoints:
                        checkpoint(publication, pin.producer)
                case Members(members):
                    for member in members:
                        if member.checkpoint_model is None:
                            raise ValueError("A checkpoint member has no publication")
                        checkpoint(member.checkpoint_model.publication, member.checkpoint_model.producer)
                case Start() | Synthesized() | Whole():
                    pass
                case _:
                    assert_never(model.selection)
        except Unreadable:
            raise
        except (OSError, TypeError, ValueError, KeyError) as error:
            raise CompletionFileError(str(error)) from error

    def ready(self) -> list[sqlite3.Row]:
        """The queued jobs to start now, in each slot up to its capacity: first the jobs that read a held output, last
        those that would add one, so that the held outputs fall before they rise; otherwise in admission order."""
        return self.db.execute(
            f"""WITH free AS (
                   SELECT slot, capacity - (
                       SELECT count(*) FROM jobs active WHERE active.slot=policy.slot AND active.state IN {ACTIVE}
                   ) AS free FROM policy
               ), waiting AS (
                   SELECT jobs.seq, jobs.slot, CASE
                       WHEN EXISTS (
                           SELECT 1 FROM job_reads CROSS JOIN held_outputs held
                               ON held.store_id=jobs.store_id AND held.request=job_reads.request
                           WHERE job_reads.job=jobs.id
                       ) THEN 0
                       WHEN makes_not_kept(json_extract(jobs.launch, '$.payload')) THEN 2
                       ELSE 1
                   END AS preference
                   FROM free JOIN jobs INDEXED BY jobs_ready ON jobs.slot=free.slot
                   WHERE free.free > 0 AND jobs.state='queued' AND jobs.unsatisfied_edges=0
                   AND NOT EXISTS (SELECT 1 FROM deferred_reuses WHERE job=jobs.id)
               ), ranked AS (
                   SELECT seq, slot, preference, row_number() OVER (PARTITION BY slot ORDER BY preference, seq) AS position
                   FROM waiting
               )
               SELECT {JOB} FROM ranked JOIN free USING (slot) JOIN jobs USING (seq)
               WHERE position <= free.free
               ORDER BY preference, seq"""
        ).fetchall()

    def stopping_live_evaluations(self) -> list[sqlite3.Row]:
        """The live Evaluates asked to stop whose producer is still running, which the scheduler tells to stop."""
        return self.db.execute(
            f"""SELECT DISTINCT j.*, {requests_column("j.id")} FROM jobs j JOIN live_evaluations d ON j.id=d.evaluation
               JOIN jobs p ON p.id=d.producer WHERE j.stop_mode IS NOT NULL
               AND p.state IN ('assigned','running','stopping')"""
        ).fetchall()

    def active(self) -> list[sqlite3.Row]:
        return self.db.execute(
            f"SELECT {JOB} FROM jobs WHERE state IN {ACTIVE} ORDER BY seq"
        ).fetchall()
