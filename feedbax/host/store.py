"""Transactions for the host's jobs, submissions and durable event cursor."""

import errno
import json
import re
import sqlite3
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple
from uuid import uuid4

from pydantic import TypeAdapter

from feedbax.checkpoint_coordinates import finite_coordinates
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.effective_success import (
    EmptyInputExclusion, ExcludedProduct, HeldTrainSubject, LightOrigins, MetricExclusion, RequestObject,
    TerminalTrainSubject, excluded_inputs,
)
from feedbax.contracts.refusal import ProducerEndedWithout, ProducerHasNoResult, Refusal, UpdateNotSaved
from feedbax.contracts.execution_target import SessionTarget, attempt_target
from feedbax.contracts.live_evaluate import LIVE_EVALUATE_POINT
from feedbax.contracts.request_refs import (
    BestRank, ConditionalProduct, ContentRef, LastMember, ProductRef, UpdateSeriesMember, is_synthesized_model_product,
)
from feedbax.contracts.validation_placement import ValidationPlacement
from feedbax.host import ladder, live_evaluate
from feedbax.persistence.best_selection import BestMetricUnavailable, completion_score, ranked_requests
from feedbax.persistence.checkpoint_selection import (
    CheckpointSelection, is_checkpoint_producer, requested_checkpoint_selection, selector_sha256, verify_selected_publication,
    verify_dependency_files,
)
from feedbax.persistence.completion import (
    CompletionFileError, completion_checkpoint,
    verify_completion_files,
)
from feedbax.host.deferred_reuse import DeferredAdmissions
from feedbax.host.held_outputs import DISMISSED_PREFIX, HELD_DIRECTORY, HeldOutputs, held_state
from feedbax.persistence.artifact_custody import content_object_relative_path
from feedbax.host import memory
from feedbax.host.protocol import EVALUATE_ENTRYPOINT, LIGHT_ENTRYPOINT, LIVE_STATES, MANAGED_ENTRYPOINTS, TRAINING_ENTRYPOINT, TERMINAL_STATES, HostCursor, HostError, can_resume_attempt
from feedbax.host.records import TerminalReuse
from feedbax.persistence.store_damage import inspect_without_recording

if TYPE_CHECKING:
    from feedbax.persistence.canonical_train import BoundStudioTrainingJobInput
    from feedbax.persistence.effective_success import SuccessView
    from feedbax.persistence.train_job import TrainJobCheckpoint, TrainJobEntry


class StorePublicationPending(Exception):
    """The accepted worker terminal event can be retried without recomputing."""


_TERMINAL_REUSE = TypeAdapter(TerminalReuse)


_STUDIO_CONTINUATION = """EXISTS (
    SELECT 1 FROM jobs child
    WHERE child.continues=jobs.id AND json_type(child.data, '$.run_key') IS NOT NULL
)"""


LIVE = "('queued','assigned','running','stopping')"
ACTIVE = "('assigned','running','stopping')"
TERMINAL = "('succeeded','reused','stopped','failed','interrupted','blocked','not_chosen')"


SCHEMA = f"""
CREATE TABLE jobs (
    seq INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    project TEXT NOT NULL,
    request TEXT NOT NULL,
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
    train_entry_error TEXT,
    submitted_at_ms INTEGER,
    ended_at_ms INTEGER,
    binding_sha256 TEXT
);
CREATE INDEX jobs_by_end ON jobs(ended_at_ms);
CREATE INDEX jobs_by_state ON jobs(state, slot, seq);
CREATE INDEX jobs_by_continues ON jobs(continues, seq);
CREATE INDEX jobs_by_request ON jobs(request, seq);
CREATE INDEX jobs_by_run_key ON jobs(json_extract(data, '$.run_key'));
CREATE INDEX jobs_by_store ON jobs(store_id, request, state, seq);
CREATE INDEX jobs_ready ON jobs(slot, seq) WHERE state='queued' AND unsatisfied_edges=0;
CREATE UNIQUE INDEX one_live_job_by_store ON jobs(store_id, request)
WHERE state IN {LIVE} AND store_id IS NOT NULL AND NOT preexisting_collision;
CREATE UNIQUE INDEX one_live_job_by_project ON jobs(project, request)
WHERE state IN {LIVE} AND store_id IS NULL;
CREATE TABLE edges (
    job TEXT NOT NULL REFERENCES jobs(id),
    parent TEXT NOT NULL,
    publication TEXT NOT NULL,
    satisfied INTEGER NOT NULL DEFAULT 0,
    authenticated_completion INTEGER NOT NULL DEFAULT 0,
    binding TEXT,
    PRIMARY KEY (job, parent, publication)
);
CREATE INDEX edges_by_parent ON edges(parent, publication);
CREATE TRIGGER edge_added AFTER INSERT ON edges WHEN NOT NEW.satisfied BEGIN
    UPDATE jobs SET unsatisfied_edges=unsatisfied_edges+1 WHERE id=NEW.job;
END;
CREATE TRIGGER edge_satisfied AFTER UPDATE OF satisfied ON edges WHEN NEW.satisfied<>OLD.satisfied BEGIN
    UPDATE jobs SET unsatisfied_edges=unsatisfied_edges + CASE WHEN NEW.satisfied THEN -1 ELSE 1 END WHERE id=NEW.job;
END;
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
CREATE TABLE submissions (
    id TEXT PRIMARY KEY, token TEXT NOT NULL UNIQUE, response TEXT NOT NULL
);
CREATE TABLE attempt_addresses (
    project TEXT NOT NULL,
    root TEXT NOT NULL,
    address TEXT NOT NULL,
    job TEXT NOT NULL REFERENCES jobs(id),
    PRIMARY KEY (project, root, address, job)
) WITHOUT ROWID;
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
CREATE TABLE completion_rejections (
    job TEXT NOT NULL REFERENCES jobs(id),
    anchor TEXT NOT NULL,
    candidate TEXT NOT NULL,
    stage TEXT NOT NULL,
    error TEXT NOT NULL,
    PRIMARY KEY (job, anchor, candidate, stage)
);
CREATE TABLE deferred_reuses (
    job TEXT PRIMARY KEY REFERENCES jobs(id),
    attempt TEXT NOT NULL REFERENCES jobs(id),
    receipt TEXT NOT NULL,
    policy TEXT NOT NULL CHECK (policy IN ('selected','automatic','prerequisite','unconfirmed')),
    threshold_seconds REAL NOT NULL CHECK (threshold_seconds >= 0),
    roots TEXT NOT NULL,
    confirmed INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE held_outputs (
    store_id TEXT NOT NULL,
    request TEXT NOT NULL,
    job TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size INTEGER NOT NULL,
    PRIMARY KEY (store_id, request)
);
CREATE INDEX held_outputs_by_digest ON held_outputs(sha256);
CREATE TABLE viewer_holds (
    store_id TEXT NOT NULL,
    request TEXT NOT NULL,
    renewed REAL NOT NULL,
    PRIMARY KEY (store_id, request)
);
CREATE TABLE session_stream (
    singleton INTEGER PRIMARY KEY CHECK (singleton=1), session_id TEXT, id TEXT NOT NULL
);
INSERT INTO session_stream VALUES (1, NULL, lower(hex(randomblob(16))));
"""
"""The Host database at `ladder.VERSION`, which a new database is created from."""

DEPENDENCY_ENDED = {
    "outcome": "blocked",
    "error": {"code": "dependency_ended", "message": "A prerequisite ended before satisfying this job."},
}


JOB_ID = re.compile(r"[a-zA-Z0-9_-]{1,128}")
TRAIN_REQUEST_ID = re.compile(r"train:[0-9a-f]{64}")
JSON_COLUMNS = ("data", "phase", "progress", "checkpoint", "outcome", "train_entry", "train_entry_error")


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
            "SELECT id, request, state, submitted_at_ms FROM jobs WHERE store_id=? ORDER BY seq",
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
    """What a client is told when admitting ``item`` met a defect in the Host; its traceback is in the Host's log."""
    job = item.get("job") if isinstance(item, dict) else None
    label = job.get("data", {}).get("label") if isinstance(job, dict) else None
    name = f"{label!r}" if isinstance(label, str) else "a run"
    return f"The Host failed to admit {name}; host.log has the cause."


def require_text(value, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise HostError("invalid_request", f"{field} must be a nonempty string.")
    return value


def _uses_managed_store(launch: dict) -> bool:
    return (
        launch["warm_entrypoint"] in MANAGED_ENTRYPOINTS
        or launch["payload"].get("canonical_request") is not None
    )


def _managed_store_id(launch: dict, *, initialize: bool = False) -> str | None:
    if not _uses_managed_store(launch):
        return None
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider

    root = launch["payload"].get("manifest_root")
    if not isinstance(root, str) or not Path(root).is_absolute():
        raise ValueError("Managed jobs require an explicit Store.")
    store = ImmutableArtifactBlobProvider(root)
    store_id = store.read_store_id()
    if store_id is None and initialize and store.root.is_dir():
        return store.store_id
    return store_id


def _train_launch(row: sqlite3.Row) -> "BoundStudioTrainingJobInput":
    from feedbax.persistence.canonical_train import BoundStudioTrainingJobInput

    return BoundStudioTrainingJobInput.model_validate(json.loads(row["launch"])["payload"])


def _pending_checkpoint(attempt: sqlite3.Row, boundary: dict | None, absent: Sequence[int]) -> dict:
    state = attempt["state"]
    recovering = state not in LIVE_STATES
    recovery_update = boundary["completed_updates"] if boundary is not None else None
    published = -1 if recovery_update is None else recovery_update
    completed = published
    if not recovering:
        progress = json.loads(attempt["progress"] or "{}")
        latest = json.loads(attempt["checkpoint"] or "{}")
        published = max(published, latest.get("completed_updates", -1))
        completed = max(published, progress.get("completed", 0))
    saved = set(_train_launch(attempt).saved_updates)
    next_update = min((
        update for update in absent if update > published and update >= completed and update in saved
    ), default=None)
    return {
        "producer_job_id": attempt["id"],
        "producer_request_id": attempt["request"],
        "state": "resumable" if recovering else state,
        "next_update": next_update,
        "recovery_update": recovery_update if recovering else None,
    }


class Store:
    def __init__(self, path: Path, *, scratch: Callable[[sqlite3.Row], Path] | None = None):
        """The Host's records in the database at `path`; `scratch` gives the scratch directory of a job's current
        delivery, where its worker writes the outputs it does not keep."""
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA foreign_keys=ON")
        ladder.prepare(self.db, SCHEMA)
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
        return head, [row[0] for row in self.db.execute("SELECT DISTINCT job FROM events WHERE cursor>?", (after,))]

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
            raise HostError("invalid_request", "A Host cursor is an instance and a nonnegative position.")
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

    def _record_address_requests(self, response: dict) -> None:
        """Record the request a submission gave each address it names, reused or started, as that address's current
        request."""
        record = response["record"]
        project, root = record.get("project"), (record.get("command") or {}).get("store")
        runs = record.get("runs") or {}
        if project is None or root is None or not runs:
            return
        self.db.execute(
            """INSERT INTO address_requests(project, root, address, request)
               SELECT ?, ?, key, json_extract(value, '$.request_id') FROM json_each(?) WHERE json_extract(value, '$.request_id') IS NOT NULL
               ON CONFLICT(project, root, address) DO UPDATE SET request=excluded.request""",
            (project, root, dump(runs)),
        )

    def _record_attempt_addresses(self, response: dict) -> None:
        """Record which jobs a submission gave each authored address: its items' jobs and the attempt each reused
        run names, when the job belongs to the submission's project and Store and was made for the run's request."""
        record = response["record"]
        project, root = record.get("project"), (record.get("command") or {}).get("store")
        if project is None or root is None:
            return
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
               WHERE j.project=? AND j.request = json_extract(c.value, '$[2]') AND json_extract(j.data, '$.manifest_root')=?""",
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
            f"SELECT * FROM jobs WHERE {scope} AND request=? AND state IN {LIVE} ORDER BY seq LIMIT 1",
            (identity, request),
        ).fetchone()

    def get(self, job_id: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()

    def append(self, row: sqlite3.Row, kind: str, data: dict, now: float | None = None) -> int:
        """Append an event of `kind` about the job of `row`, and return its cursor."""
        return self.db.execute(
            "INSERT INTO events(job, project, kind, data, time) VALUES (?,?,?,?,?)",
            (row["id"], row["project"], kind, dump(data), time.time() if now is None else now),
        ).lastrowid

    def finished(self, row: sqlite3.Row, outcome: dict) -> None:
        """End the job of `row` with `outcome`, unless it has ended, and block the queued jobs it can no longer
        satisfy."""
        if self._finish(row, outcome):
            self._block_dependents(row["id"], completions=False)

    def _block_dependents(self, ended: str, *, completions: bool) -> None:
        """Block each queued job waiting on an unsatisfied edge from the ended job `ended`, then the jobs waiting on
        those. A completion edge from `ended` is left to `resolve_completions` unless `completions`; every edge from a
        job blocked here is followed."""
        pending = [(ended, completions)]
        while pending:
            parent, through_completions = pending.pop()
            waiting = self.db.execute(
                f"""SELECT DISTINCT jobs.* FROM edges JOIN jobs ON jobs.id=edges.job
                    WHERE edges.parent=? AND NOT edges.satisfied AND jobs.state='queued'
                    {"" if through_completions else "AND NOT edges.authenticated_completion"}""",
                (parent,),
            ).fetchall()
            pending.extend((row["id"], True) for row in waiting if self._finish(row, DEPENDENCY_ENDED))

    def _finish(self, row: sqlite3.Row, outcome: dict) -> bool:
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
        self.held.changed = True
        reused = outcome["outcome"] == "reused"
        if not reused:
            self.deferred.discard(row["id"])
        self.append(row, "reused" if reused else "terminal", {"outcome": outcome["outcome"]}, now)
        if outcome["outcome"] in {"succeeded", "reused"}:
            self.db.execute(
                "UPDATE edges SET satisfied=1 WHERE parent=? AND publication='' AND NOT authenticated_completion",
                (row["id"],),
            )

        elif outcome["outcome"] == "not_chosen":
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
            if custody is not None:
                self._advance_train_entry(row)
            return
        elif kind == LIVE_EVALUATE_POINT:
            self._ingest_evaluation_point(row, data)
            return
        elif kind == "live_evaluate_error":
            self.evaluation_error(row, require_text(data.get("message"), "evaluation error"))
            return
        elif kind == "result" and json.loads(row["launch"])["warm_entrypoint"] == LIGHT_ENTRYPOINT:
            # The launcher records the independent terminal status. Draft products
            # remain in the worker log until Store publication accepts them.
            return
        elif kind == "terminal":
            if row["outcome"] is not None:
                return
            outcome = dict(data)
            outcome.pop("store_success", None)
            if row["event_error"] and outcome["outcome"] == "succeeded":
                outcome = {
                    "outcome": "failed",
                    "error": {
                        "code": "worker_event_protocol",
                        "message": row["event_error"],
                    },
                }
            if row["stop_mode"] == "force" and "signal" in outcome:
                outcome["outcome"] = "stopped"
                outcome.pop("error", None)
            elif row["stop_mode"] == "interrupt" and outcome["outcome"] == "interrupted":
                outcome["error"] = {"code": "service_stopped", "message": "The background service stopped."}
            if outcome["outcome"] == "succeeded":
                try:
                    if self._is_managed_launch(row, TRAINING_ENTRYPOINT):
                        outcome = self._publish_train_result(row, outcome)
                    elif self._is_managed_launch(row, EVALUATE_ENTRYPOINT):
                        outcome = self._publish_evaluate_result(row, outcome)
                    elif json.loads(row["launch"])["warm_entrypoint"] == LIGHT_ENTRYPOINT:
                        outcome = self._publish_light_result(row, outcome)
                except (ValueError, KeyError, TypeError, OSError) as error:
                    if isinstance(error, OSError) and error.errno in {
                        errno.ENOSPC, errno.EDQUOT, errno.EIO, errno.EBUSY, errno.EINTR,
                    }:
                        raise StorePublicationPending(str(error)) from error
                    outcome = {
                        "outcome": "failed", "receipt": outcome.get("receipt"),
                        "error": {"code": "publication_failed", "message": str(error)},
                    }
            if json.loads(row["launch"])["warm_entrypoint"] == LIGHT_ENTRYPOINT:
                outcome.pop("products", None)
            outcome.pop("execution_evidence", None)
            if self.get(job_id)["train_entry_error"] is not None:
                self._advance_train_entry(row)
            self.finished(row, outcome)
            return
        self.append(row, kind, data)

    def _publish_train_result(self, row: sqlite3.Row, outcome: dict) -> dict:
        from feedbax.host.train_success import publish_train_success
        from feedbax.persistence.train_job import read_train_job

        payload = json.loads(row["launch"])["payload"]
        root = Path(payload["manifest_root"])
        self._check_completion_identity(row, outcome)
        collected = read_train_job(self._success_view(root).store, payload["collected_resume"]) if payload.get("collected_resume") else None
        ref = publish_train_success(
            root, row["id"], row["request"], payload, outcome,
            self._train_start(row, payload) if collected is None else None, collected=collected,
            target=attempt_target(json.loads(row["data"]).get("target")),
            execution_evidence=self._execution_evidence(outcome),
            origins=self._train_origins(row, payload) if collected is None else None,
        )
        return outcome | {"store_success": ref}

    def _train_origins(self, row: sqlite3.Row, payload: dict) -> dict[str, ContentObjectRef] | None:
        origins = self.train_dataset_origins(row, payload)
        return {request: ContentObjectRef.model_validate(ref) for request, ref in origins.items()} if origins else None

    def _train_start(self, row: sqlite3.Row, payload: dict) -> ContentObjectRef | None:
        """The receipt of the predecessor whose last checkpoint a Train attempt started from, as the binding it
        recorded names it; None for one that started from no Train."""
        from feedbax.host.job_completion import read_stored_training_binding

        (digest,) = self.db.execute("SELECT binding_sha256 FROM jobs WHERE id=?", (row["id"],)).fetchone()
        if digest is None:
            raise ValueError("The Train attempt recorded no binding")
        root = Path(payload["manifest_root"])
        stored = read_stored_training_binding(root, row["id"], digest)
        start = stored.launch(self._success_view(root).store).canonical_request.start
        return start.receipt if start is not None else None

    def _advance_train_entry(self, row: sqlite3.Row) -> None:
        """Advance the attempt's Store entry to name every checkpoint it has published.

        A failed write is recorded on the row and retried at the next publication or at the end.
        """
        from feedbax.persistence.train_job import TrainJobCheckpoint, TrainJobEntry, advance_train_job

        payload = json.loads(row["launch"])["payload"]
        view = self._success_view(payload["manifest_root"])
        held = self.get(row["id"])["train_entry"]
        try:
            base = (
                TrainJobEntry.model_validate_json(view.store.get_object(ContentObjectRef.model_validate(json.loads(held))))
                if held is not None else None
            )
            added = tuple(
                TrainJobCheckpoint.model_validate_json(raw) for (raw,) in self.db.execute(
                    """SELECT json_extract(data, '$.checkpoint_custody') FROM publications
                       WHERE job=? AND json_type(data, '$.checkpoint_custody') IS NOT NULL
                       ORDER BY cursor LIMIT -1 OFFSET ?""",
                    (row["id"], len(base.checkpoints) if base is not None else 0),
                )
            )
            if not added:
                return
            entry = (
                TrainJobEntry(
                    attempt=base.attempt, request=base.request, inputs=base.inputs, binding=base.binding,
                    checkpoints=(*base.checkpoints, *added),
                ) if base is not None
                else self._first_train_entry(row, payload, view, added)
            )
            ref = advance_train_job(view.store, entry)
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.db.execute(
                "UPDATE jobs SET train_entry_error=? WHERE id=?",
                (dump({"code": "publication_failed", "message": str(error)}), row["id"]),
            )
            return
        self.db.execute(
            "UPDATE jobs SET train_entry=?, train_entry_error=NULL WHERE id=?",
            (dump(ref.model_dump(mode="json")), row["id"]),
        )

    def _first_train_entry(
        self, row: sqlite3.Row, payload: dict, view: "SuccessView", checkpoints: "tuple[TrainJobCheckpoint, ...]",
    ) -> "TrainJobEntry":
        from feedbax.host.job_completion import training_binding_path
        from feedbax.host.train_success import bind_train_inputs
        from feedbax.persistence.train_job import TrainJobEntry, read_train_job_entry

        binding = payload["canonical_request"]
        request = RequestObject.model_validate({
            "id": row["request"], "object": binding["request"], "documents": binding["documents"],
        })
        if source := payload.get("collected_resume"):
            original = read_train_job_entry(view.store, source)
            if original.request != request:
                raise ValueError("Collected Resume differs from its original Train request")
            inputs = original.inputs
        else:
            inputs = bind_train_inputs(
                view, request, self._train_start(row, payload), binding,
                origins=self._train_origins(row, payload),
            )
        (raw,) = self.db.execute(
            """SELECT json_extract(data, '$.checkpoint_product') FROM publications
               WHERE job=? AND json_type(data, '$.checkpoint_custody') IS NOT NULL
               ORDER BY cursor LIMIT 1""",
            (row["id"],),
        ).fetchone()
        product = json.loads(raw)
        path = training_binding_path(Path(payload["manifest_root"]), row["id"])
        (size,) = (
            file["size_bytes"] for file in product["files"]
            if file["path"] == path.relative_to(payload["manifest_root"]).as_posix()
        )
        stored = view.store._store_file(path, sha256=product["binding_sha256"], size_bytes=size)
        return TrainJobEntry(attempt=row["id"], request=request, inputs=inputs, binding=stored, checkpoints=checkpoints)

    def mirror_collected_train(
        self, job: dict, state: str, receipt: list[str | int], error: dict | None, progress: dict | None,
        delivery: int, submitted_at_ms: int, ended_at_ms: int,
    ) -> None:
        """Record an ended Train attempt only after its receipt or entry is committed to this Host's Store."""
        from feedbax.persistence.train_job import read_train_job

        self._validate_job(job)
        payload = job["launch"]["payload"]
        data = job["data"]
        root = payload["manifest_root"]
        if (
            state not in {"succeeded", "stopped", "failed", "interrupted"}
            or (error is not None) != (state in {"failed", "interrupted"})
            or not TRAIN_REQUEST_ID.fullmatch(job["request"])
            or type(delivery) is not int or delivery < 1 or job["edges"] or job["slot"] != "compute"
            or job["launch"]["warm_entrypoint"] != TRAINING_ENTRYPOINT
            or job["launch"].get("project_root") is None
            or (payload["project_id"], payload["request_id"], root)
            != (job["project"], job["request"], data.get("manifest_root"))
            or data.get("collected_train") is not True
        ):
            raise HostError("invalid_request", "Collected Train differs from its terminal attempt.")
        request = RequestObject.model_validate({
            "id": job["request"], "object": payload["canonical_request"]["request"],
            "documents": payload["canonical_request"]["documents"],
        })
        view = self._success_view(root)
        checkpoint = None
        train_entry = None
        outcome: dict = {"outcome": state}
        if state == "succeeded":
            ref = ContentObjectRef.model_validate(receipt)
            if view.attempt_ref(job["id"]) != ref:
                raise HostError("invalid_request", "Collected Train success differs from its admitted Store receipt.")
            success = view.read_owned_success(ref).receipt
            if success.request != request or success.target != attempt_target(data.get("target")):
                raise HostError("invalid_request", "Collected Train success differs from its admitted Store receipt.")
            outcome.update(store_success=receipt, receipt={"manifest_id": job["id"], "manifest_sha256": ref.sha256})
        else:
            ref = ContentObjectRef.model_validate(receipt)
            entry = read_train_job(view.store, job["id"], expected=ref)
            if entry.request != request:
                raise HostError("invalid_request", "Collected Train entry differs from its stored binding.")
            train_entry = ref.model_dump(mode="json")
            if error is not None:
                outcome["error"] = {"code": require_text(error.get("code"), "error code"),
                                    "message": require_text(error.get("message"), "error message")}
                if isinstance(guard := error.get("guard"), dict):
                    outcome["error"]["guard"] = guard
            checkpoint = {"completed_updates": entry.recovery.pointer.completed_updates}
        self._mirror_collected_terminal(
            job, state, outcome, progress, checkpoint, delivery, submitted_at_ms, ended_at_ms,
            train_entry=train_entry,
        )

    def mirror_collected_evaluate(
        self, job: dict, receipt: list[str | int], progress: dict | None, delivery: int,
        submitted_at_ms: int, ended_at_ms: int,
    ) -> None:
        """Record the terminal attempt only after its exact Store receipt is admitted locally."""
        from feedbax.persistence.canonical_evaluate import (
            BoundEvaluationJobInput, evaluation_manifest_id,
        )

        self._validate_job(job)
        payload = BoundEvaluationJobInput.model_validate(job["launch"]["payload"])
        root = str(payload.manifest_root)
        if (
            not job["request"].startswith("evaluate:") or type(delivery) is not int or delivery < 1
            or job["continues"] is not None or job["edges"] or job["slot"] != "compute"
            or job["launch"]["warm_entrypoint"] != EVALUATE_ENTRYPOINT
            or (payload.project_id, payload.request_id, root)
            != (job["project"], job["request"], job["data"].get("manifest_root"))
            or job["data"].get("collected_evaluate") is not True
        ):
            raise HostError("invalid_request", "Collected Evaluate differs from its terminal attempt.")
        ref = ContentObjectRef.model_validate(receipt)
        view = self._success_view(root)
        if view.attempt_ref(job["id"]) != ref:
            raise HostError("invalid_request", "Collected Evaluate differs from its admitted Store receipt.")
        success = view.read_owned_success(ref).receipt
        manifest = success.evaluation_manifest
        if (
            success.attempt != job["id"] or success.request.id != job["request"]
            or success.request.object != payload.canonical_request.request or manifest is None
            or success.target != attempt_target(job["data"].get("target"))
        ):
            raise HostError("invalid_request", "Collected Evaluate differs from its admitted Store receipt.")
        outcome = {
            "outcome": "succeeded",
            "store_success": receipt,
            "receipt": {"manifest_id": evaluation_manifest_id(job["id"]), "manifest_sha256": manifest.sha256},
        }
        self._mirror_collected_terminal(
            job, "succeeded", outcome, progress, None, delivery, submitted_at_ms, ended_at_ms,
        )

    def _mirror_collected_terminal(
        self, job: dict, state: str, outcome: dict, progress: dict | None, checkpoint: dict | None, delivery: int,
        submitted_at_ms: int, ended_at_ms: int, *, train_entry: list | None = None,
    ) -> None:
        if any(type(value) is not int or value < 0 for value in (submitted_at_ms, ended_at_ms)):
            raise HostError("invalid_request", "Collected attempt times must be Unix epoch milliseconds.")
        data = job["data"]
        store_id = _managed_store_id(job["launch"], initialize=True)
        with self.db:
            if (previous := self.get(job["id"])) is not None:
                if previous["store_id"] not in (None, store_id) or (
                    previous["project"], previous["request"], previous["continues"], previous["state"],
                    json.loads(previous["outcome"] or "null"),
                    json.loads(previous["data"]), json.loads(previous["launch"]),
                    json.loads(previous["progress"] or "null"), json.loads(previous["checkpoint"] or "null"),
                    previous["delivery"], json.loads(previous["train_entry"] or "null"),
                ) != (
                    job["project"], job["request"], job["continues"], state, outcome,
                    data, job["launch"], progress, checkpoint, delivery, train_entry,
                ):
                    raise HostError("job_id_conflict", "Collected attempt conflicts with the existing job.")
                return
            if job["continues"] is not None:
                previous = self.get(job["continues"])
                if previous is None or (previous["project"], previous["request"]) != (job["project"], job["request"]):
                    raise HostError("invalid_resume", "Collect the exact continued Train attempt first.")
            self.db.execute(
                """INSERT INTO jobs(id, project, store_id, request, launch, slot, continues, data,
                   state, progress, checkpoint, outcome, delivery, train_entry, submitted_at_ms, ended_at_ms)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (job["id"], job["project"], store_id, job["request"], dump(job["launch"]), "compute", job["continues"], dump(data),
                 state, dump(progress) if progress is not None else None,
                 dump(checkpoint) if checkpoint is not None else None, dump(outcome), delivery,
                 dump(train_entry) if train_entry is not None else None, submitted_at_ms, ended_at_ms),
            )
            recorded = self.get(job["id"])
            assert recorded is not None
            self.append(recorded, "terminal", {"outcome": outcome["outcome"]})

    def _is_managed_launch(self, row: sqlite3.Row, entrypoint: str) -> bool:
        launch = json.loads(row["launch"])
        return (
            launch["warm_entrypoint"] == entrypoint
            and launch["payload"].get("canonical_request") is not None
        )

    def _publish_evaluate_result(self, row: sqlite3.Row, outcome: dict) -> dict:
        from feedbax.host.evaluate_success import publish_evaluate_success

        payload = json.loads(row["launch"])["payload"]
        terminal = payload["canonical_request"].get("terminal")
        if payload["canonical_request"].get("initial_model") is not None:
            binding = {}
        elif payload["canonical_request"].get("model") is not None:
            binding = {"model_subject": self.synthesized_subject(row, payload).model_dump(mode="json")}
        elif (held := payload["canonical_request"].get("held")) is not None:
            binding = {"held": held}
        elif terminal is not None:
            binding = {"terminal": terminal}
        else:
            (binding,) = self.completion_bindings(row["id"])
        ref = publish_evaluate_success(
            attempt=row["id"], request_id=row["request"], project=row["project"],
            payload=payload, receipt=outcome["receipt"], binding=binding,
            target=attempt_target(json.loads(row["data"]).get("target")),
            execution_evidence=self._execution_evidence(outcome),
        )
        return outcome | {"store_success": ref.model_dump(mode="json")}

    def _publish_light_result(self, row: sqlite3.Row, outcome: dict) -> dict:
        from feedbax.host.light_jobs import not_kept_contents, publish_light_success

        if not {"outcome", "products"} <= outcome.keys() <= {"outcome", "products", "provider", "execution_evidence"}:
            raise ValueError("Managed success must supply draft products and optional provider provenance.")
        payload = json.loads(row["launch"])["payload"]
        scratch = self.scratch(row) if self.scratch is not None else None
        ref = publish_light_success(
            payload, row["id"], row["request"], self.light_origins(row), outcome["products"],
            checkpoint_bindings=tuple(self.completion_bindings(row["id"])),
            provider=outcome.get("provider"),
            target=attempt_target(json.loads(row["data"]).get("target")),
            execution_evidence=self._execution_evidence(outcome),
            scratch=scratch, held=self.held.provider(),
        )
        for content in not_kept_contents(outcome["products"]):
            assert scratch is not None
            self.held.install(
                row["store_id"], row["request"], row["id"],
                scratch / content_object_relative_path(content.sha256), content.sha256, content.size,
            )
        return {
            "outcome": "succeeded",
            "receipt": {
                "manifest_id": row["id"],
                "manifest_sha256": ContentObjectRef.model_validate(ref).sha256,
            },
            "store_success": ref,
        }

    @staticmethod
    def _execution_evidence(outcome: dict) -> ContentObjectRef:
        if "execution_evidence" not in outcome:
            raise ValueError("The managed worker did not publish its execution evidence")
        return ContentObjectRef.model_validate(outcome["execution_evidence"])

    @staticmethod
    def _light_request(launch: dict, project: str, request_id: str):
        from feedbax.host.light_jobs import LightDelivery
        from feedbax.persistence.metric_exclusion import exclusion_objects

        delivery = LightDelivery.model_validate(launch["payload"])
        root, request = delivery.manifest_root, delivery.request
        if (
            delivery.project_id != project or request.id != request_id
            or not root.is_absolute() or root.resolve() != root
        ):
            raise ValueError("Light launch differs from its admitted project, Store or request.")
        view = Store._success_view(root)
        decoded = view.read_request(request)
        if decoded.kind not in ("analyze", "render", "report", "synthesize"):
            raise ValueError("Managed light jobs require an Analyze, Render, Report or Synthesize request.")
        if (
            delivery.retained.keys() & delivery.excluded.keys()
            or not (delivery.retained.keys() | delivery.excluded.keys()) <= Store._light_requests(decoded)
        ):
            raise ValueError("Retained and excluded deliveries must name distinct authored light inputs.")
        for source, ref in delivery.retained.items():
            if view.read_receipt(ref).request.id != source:
                raise ValueError("Retained light input differs from its canonical producer.")
        if delivery.excluded:
            for source, proof in delivery.excluded.items():
                exclusion_objects(view.store, proof, source)
        return decoded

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
            if source is None or source["request"] in seen:
                raise ValueError("Light dependency is missing or repeated.")
            if not self._shares_scope(source, project, store_id) or source["request"] not in expected:
                raise ValueError("Light dependency differs from its canonical producer or Store.")
            seen.add(source["request"])
            rows.append(source)
        if seen != expected:
            raise ValueError("Light dependencies do not cover exactly the canonical producer requests.")
        return rows

    @staticmethod
    def _success_view(root: str | Path):
        from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
        from feedbax.persistence.effective_success import SuccessView

        return SuccessView(ImmutableArtifactBlobProvider(root))

    def _light_receipt(self, view, source: sqlite3.Row) -> list[str | int]:
        if source["state"] != "succeeded":
            raise ValueError("The exact light producer did not succeed.")
        self._require_completion_store(source, view.store.root)
        outcome = json.loads(source["outcome"])
        ref = ContentObjectRef.model_validate(outcome.get("store_success"))
        receipt = view.read_receipt(ref)
        if receipt.attempt != source["id"] or receipt.request.id != source["request"]:
            raise ValueError("Accepted origin differs from its exact Store receipt.")
        return ref.model_dump(mode="json")

    def light_origins(self, row: sqlite3.Row) -> dict:
        launch = json.loads(row["launch"])
        payload = launch["payload"]
        root = payload["manifest_root"]
        try:
            excluded = payload.get("excluded", {})
            retained = payload.get("retained", {})
            expected = (
                self._light_requests(self._light_request(launch, row["project"], row["request"]))
                - excluded.keys() - retained.keys()
            )
            parents = tuple(edge["parent"] for edge in self.db.execute(
                "SELECT parent FROM edges WHERE job=? AND NOT authenticated_completion ORDER BY parent", (row["id"],)
            ))
            sources = self._light_parents(row["project"], root, expected, parents)
            view = self._success_view(root)
            origins = excluded | retained
            for source in sources:
                if source["state"] == "not_chosen":
                    origins[source["request"]] = json.loads(source["outcome"])["excluded_product"]
                else:
                    origins[source["request"]] = self._light_receipt(view, self.deferred.exact_source(source))
            return origins
        except (ValueError, TypeError, KeyError, OSError) as error:
            raise CompletionFileError(str(error)) from error

    def train_dataset_origins(self, row: sqlite3.Row, payload: dict) -> dict[str, list[str | int]] | None:
        """The receipt of each upstream product a Train's method reads, by producer request; None when it reads none."""
        datasets = (payload.get("canonical_request") or {}).get("datasets")
        if not datasets:
            return None
        try:
            root = payload["manifest_root"]
            pinned = payload["canonical_request"].get("dataset_receipts", {})
            expected = frozenset(
                ProductRef.model_validate(reference).request_id for reference in datasets.values()
            ) - pinned.keys()
            parents = tuple(edge["parent"] for edge in self.db.execute(
                "SELECT parent FROM edges WHERE job=? AND NOT authenticated_completion ORDER BY parent", (row["id"],),
            ))
            view = self._success_view(root)
            origins = {
                source["request"]: self._light_receipt(view, self.deferred.exact_source(source))
                for source in self._light_parents(row["project"], root, expected, parents)
            }
            for request, raw in pinned.items():
                ref = ContentObjectRef.model_validate(raw)
                if view.read_receipt(ref).request.id != request:
                    raise ValueError("A pinned dataset receipt names a different request.")
                origins[request] = ref.model_dump(mode="json")
            return origins
        except (ValueError, TypeError, KeyError, OSError) as error:
            raise CompletionFileError(str(error)) from error

    def synthesized_subject(self, row: sqlite3.Row, payload: dict):
        from feedbax.contracts.model_origin import ModelProductKey
        from feedbax.persistence.canonical_evaluate import SynthesizedSubjectBinding

        try:
            subject = ProductRef.model_validate(payload["canonical_request"]["model"])
            if not is_synthesized_model_product(subject):
                raise ValueError("Evaluate requires an exact Synthesize model product.")
            root = payload["manifest_root"]
            parents = tuple(edge["parent"] for edge in self.db.execute(
                "SELECT parent FROM edges WHERE job=? AND NOT authenticated_completion", (row["id"],),
            ))
            source, = self._light_parents(row["project"], root, frozenset({subject.request_id}), parents)
            source = self.deferred.exact_source(source)
            variant, step, run = json.loads(json.loads(source["data"])["run_key"])
            receipt = self._light_receipt(self._success_view(root), source)
            return SynthesizedSubjectBinding(
                receipt=receipt, key=ModelProductKey(variant=variant, step=step, row=run),
            )
        except (ValueError, TypeError, KeyError, OSError) as error:
            raise CompletionFileError(str(error)) from error

    def exclude_empty_light(self, row: sqlite3.Row, origins: dict) -> bool:
        """Propagate an authenticated absence when a required light input has no chosen member."""
        if not any("cause" in origin for origin in origins.values()):
            return False
        from pydantic import TypeAdapter

        from feedbax.persistence.metric_exclusion import exclusion_objects

        launch = json.loads(row["launch"])
        payload = launch["payload"]
        try:
            decoded = self._light_request(launch, row["project"], row["request"])
            excluded = excluded_inputs(decoded, TypeAdapter(LightOrigins).validate_python(origins))
            for role, proofs in excluded.items():
                members = decoded.inputs[role]
                if len(members) != len(proofs):
                    continue
                request = RequestObject.model_validate(payload["request"])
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
            raise HostError("invalid_request", "Job id is not safe for a host path.")
        require_text(job.get("project"), "project")
        require_text(job.get("request"), "request")
        if job.get("slot") not in ("light", "compute"):
            raise HostError("invalid_request", "Invalid slot.")
        launch = job["launch"]
        argv = launch["argv"]
        if not argv or not all(isinstance(arg, str) and "\0" not in arg for arg in argv):
            raise HostError(
                "invalid_request", "Launch argv must have a command and valid arguments."
            )
        if not Path(argv[0]).is_absolute():
            raise HostError("invalid_request", "Launch command must be an absolute path.")
        for key, value in launch["env"].items():
            if not key or "=" in key or "\0" in key or not isinstance(value, str) or "\0" in value:
                raise HostError("invalid_request", "Invalid launch environment variable.")
        if launch["warm_entrypoint"] and ":" not in launch["warm_entrypoint"]:
            raise HostError("invalid_request", "Warm entrypoint must be module:function.")
        if (source_root := launch.get("project_root")) is not None and (
            not isinstance(source_root, str) or not Path(source_root).is_absolute() or "\0" in source_root
        ):
            raise HostError("invalid_request", "Managed project root must be an absolute path.")
        if launch["warm_entrypoint"] == LIGHT_ENTRYPOINT and (
            job["continues"] is not None
            or any(edge["publication"] is not None for edge in job["edges"])
        ):
            raise HostError("invalid_request", "Managed light jobs require singleton launches and terminal edges.")

    def admit(
        self, token: str, items: list[dict], record: dict, *, allow_completion: bool = False,
        session_id: str | None = None,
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
            raise HostError("invalid_request", str(error)) from error
        with self.db:
            previous = self.db.execute(
                "SELECT response FROM submissions WHERE token=?", (token,)
            ).fetchone()
            if previous:
                saved = json.loads(previous[0])
                if attempt_target(saved["record"].get("target")) != target:
                    raise HostError("invalid_request", "Submission token belongs to a different execution target.")
                return saved
            results, aliases, inserted = [], {}, []
            considered = set()
            pending_parents: dict[str, tuple[tuple[str, bool], ...]] = {}
            live_drivers: set[str] = set()
            item = None
            try:
                self._recheck_reuses(items, record, allow_completion=allow_completion)
                for item in items:
                    job = item["job"]
                    run_key = require_text(item["run_key"], "run key")
                    if job is None:
                        disposition = item["disposition"]
                        if disposition not in ("reused", "rejected"):
                            raise HostError(
                                "invalid_request", "Admission item needs a job or disposition."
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
                        store_id = _managed_store_id(job["launch"], initialize=True)
                        if store_id is None and _uses_managed_store(job["launch"]):
                            raise ValueError("The bound Store has no identity.")
                    except (OSError, ValueError) as error:
                        raise HostError("invalid_request", str(error)) from error
                    job["store_id"] = store_id
                    deferred_reuse = item.get("deferred_reuse")
                    force_execution = item.get("force_execution", False)
                    if type(force_execution) is not bool or (force_execution and deferred_reuse is not None):
                        raise HostError("invalid_request", "Invalid deferred admission policy.")
                    if job["data"].get("target") != submitted_target:
                        raise HostError("invalid_request", "Job execution target differs from its submission.")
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
                    evaluate = job["request"].startswith("evaluate:") and canonical_request is not None
                    input_path = "/inputs/subject" if evaluate else "/inputs/checkpoint"
                    if canonical_request is not None and not isinstance(canonical_request, dict):
                        raise HostError("invalid_request", "Invalid canonical request binding.")
                    if canonical_request is not None and (
                        payload.get("project_id"), payload.get("request_id")
                    ) != (job["project"], job["request"]):
                        raise HostError("invalid_request", "Canonical launch identity differs from its job.")
                    for edge in job["edges"]:
                        completion = edge.get("authenticated_completion", False)
                        if type(completion) is not bool or (
                            completion and (edge["publication"] is not None or not allow_completion)
                        ):
                            raise HostError("invalid_request", "Invalid authenticated completion edge.")
                    try:
                        selected = requested_checkpoint_selection(job["request"], job["launch"])
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        raise HostError("invalid_request", str(exc)) from exc
                    checkpoint = canonical_request.get("checkpoint") if canonical_request is not None else None
                    if light:
                        if selected is not None and selected.producer_request is not None:
                            checkpoint = {"request_id": selected.producer_request}
                            input_path = f"/inputs/{selected.role}"
                        elif any(edge.get("authenticated_completion") for edge in job["edges"]):
                            raise HostError("invalid_request", "Managed operations require an authored exact checkpoint edge.")
                    checkpoint_parents = None
                    best = isinstance(checkpoint, dict) and checkpoint.get("kind") == "best_rank"
                    start = canonical_request.get("start") if canonical_request is not None and not evaluate else None
                    terminal = canonical_request.get("terminal") if evaluate else None
                    held = canonical_request.get("held") if evaluate else None
                    admitted = payload.get("checkpoints") if light else None
                    initial = canonical_request.get("initial_model") if evaluate else None
                    synthesized = canonical_request.get("model") if evaluate else None
                    if synthesized is not None:
                        from feedbax.persistence.canonical_evaluate import BoundEvaluationJobInput, decode_rollout_request

                        try:
                            launch = BoundEvaluationJobInput.model_validate(payload)
                            subject = ProductRef.model_validate(synthesized)
                            if (
                                job["continues"] is not None or len(job["edges"]) != 1
                                or job["edges"][0].get("authenticated_completion") or job["edges"][0]["publication"] is not None
                                or job["launch"]["warm_entrypoint"] != EVALUATE_ENTRYPOINT
                                or not is_synthesized_model_product(subject)
                            ):
                                raise ValueError("Evaluate requires one exact Synthesize model edge.")
                            root = str(launch.manifest_root)
                            view = self._success_view(root)
                            _, _, decoded = decode_rollout_request(
                                launch.request_id, view.store.get_object(launch.canonical_request.request),
                            )
                            if decoded != subject:
                                raise ValueError("Synthesize subject differs from the canonical Evaluate request.")
                            parent = job["edges"][0]["job_id"]
                            self._light_parents(job["project"], root, frozenset({subject.request_id}), (aliases.get(parent, parent),))
                        except (OSError, TypeError, ValueError, KeyError) as error:
                            results.append({
                                "run_key": run_key, "job_id": None, "disposition": "rejected",
                                "reason": f"{input_path}: {error}",
                            })
                            continue
                    elif initial is not None:
                        from feedbax.contracts.model_input import read_document_input
                        from feedbax.persistence.canonical_evaluate import (
                            BoundEvaluationJobInput, decode_rollout_request, verified_imported_subject,
                        )
                        from feedbax.contracts.rollout_request import initial_evaluation_references

                        try:
                            launch = BoundEvaluationJobInput.model_validate(payload)
                            if (
                                job["continues"] is not None or job["edges"]
                                or job["launch"]["warm_entrypoint"] != EVALUATE_ENTRYPOINT
                            ):
                                raise ValueError("Initial Evaluate requires a standalone rollout launch.")
                            view = self._success_view(str(launch.manifest_root))
                            request = RequestObject(id=launch.request_id, object=launch.canonical_request.request, documents=())
                            _, _, subject = decode_rollout_request(launch.request_id, view.store.get_object(request.object))
                            if subject != launch.canonical_request.subject:
                                raise ValueError("Initial Evaluate differs from its canonical request.")
                            for content in initial_evaluation_references(view.read_request(request).inputs).values():
                                read_document_input(content, view.store)
                            verified_imported_subject(view.store, launch.canonical_request.initial_model, verify_bytes=True)
                        except (OSError, TypeError, ValueError, KeyError) as error:
                            results.append({
                                "run_key": run_key, "job_id": None, "disposition": "rejected",
                                "reason": f"{input_path}: {error}",
                            })
                            continue
                    elif terminal is not None:
                        from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
                        from feedbax.persistence.evaluation_subject import read_terminal_train_subject

                        try:
                            subject = ProductRef.model_validate(checkpoint)
                            if (
                                not allow_completion or job["continues"] is not None or job["edges"]
                                or subject.role != "checkpoint" or not isinstance(subject.select, LastMember)
                                or job["launch"]["warm_entrypoint"] != EVALUATE_ENTRYPOINT
                            ):
                                raise ValueError("Store terminal subject requires one pinned last checkpoint.")
                            pin = TerminalTrainSubject.model_validate(terminal)
                            read_terminal_train_subject(
                                ImmutableArtifactBlobProvider(Path(payload["manifest_root"])), pin, subject.request_id,
                            )
                        except (OSError, TypeError, ValueError, KeyError) as error:
                            results.append({
                                "run_key": run_key, "job_id": None, "disposition": "rejected",
                                "reason": f"{input_path}: {error}",
                            })
                            continue
                    elif held is not None or admitted:
                        from feedbax.contracts.effective_success import BoundMember, HeldTrainSubject
                        from feedbax.persistence.checkpoint_publication import read_retained_checkpoint

                        try:
                            if held is not None:
                                pin = HeldTrainSubject.model_validate(held)
                                producer, publications = pin.producer, pin.checkpoints
                            else:
                                sources = [BoundMember.model_validate(item).checkpoint_model for item in admitted]
                                if any(source is None or source.producer != sources[0].producer for source in sources):
                                    raise ValueError("Admitted Train checkpoints name no single Train.")
                                producer = sources[0].producer
                                publications = tuple(source.publication for source in sources)
                            updates = tuple(publication.pointer.completed_updates for publication in publications)
                            if (
                                not allow_completion or job["continues"] is not None
                                or any(edge.get("authenticated_completion") for edge in job["edges"])
                                or (evaluate and job["edges"])
                                or selected is None or producer.id != checkpoint.get("request_id")
                                or updates != tuple(update for update in selected.coordinates if update in updates)
                                or (updates != selected.coordinates and (held is not None or not payload.get("closure")))
                            ):
                                raise ValueError("Held Train checkpoints are pinned without a checkpoint edge.")
                            store = self._success_view(payload["manifest_root"]).store
                            for publication in publications:
                                read_retained_checkpoint(store, publication, producer)
                        except (OSError, TypeError, ValueError, KeyError) as error:
                            results.append({
                                "run_key": run_key, "job_id": None, "disposition": "rejected",
                                "reason": f"{input_path}: {error}",
                            })
                            continue
                    elif start is not None:
                        from feedbax.persistence.canonical_train import StoreTrainStart
                        from feedbax.persistence.train_start import verify_train_start

                        try:
                            if light or any(edge.get("authenticated_completion") for edge in job["edges"]):
                                raise ValueError("A Store start has no checkpoint edge.")
                            verify_train_start(
                                self._success_view(payload["manifest_root"]).store,
                                StoreTrainStart.model_validate(start), ProductRef.model_validate(checkpoint),
                            )
                        except (OSError, TypeError, ValueError, KeyError) as error:
                            results.append({
                                "run_key": run_key, "job_id": None, "disposition": "rejected",
                                "reason": f"{input_path}: {error}",
                            })
                            continue
                    elif best:
                        if not evaluate or job["continues"] is not None:
                            raise HostError("invalid_request", f"{input_path}: Best requires an Evaluate subject.")
                        checkpoint_parents = self._best_parents(job, checkpoint, aliases)
                        if checkpoint_parents is None:
                            results.append({
                                "run_key": run_key, "job_id": None, "disposition": "rejected",
                                "reason": f"{input_path}: a Best candidate was not admitted",
                            })
                            continue
                    elif evaluate and (
                        checkpoint is None or job["continues"] is not None or len(job["edges"]) != 1
                    ):
                        raise HostError("invalid_request", f"{input_path}: Evaluate requires a Train subject.")
                    source = None
                    if (
                        terminal is None and held is None and not admitted and start is None and not best
                        and checkpoint is not None
                        and job["continues"] is None
                    ):
                        edges = [edge for edge in job["edges"] if edge.get("authenticated_completion")]
                        if len(edges) != 1 or not isinstance(checkpoint, dict):
                            raise HostError("invalid_request", f"{input_path}: requires one authenticated checkpoint edge.")
                        parent_id = edges[0]["job_id"]
                        checkpoint_parent = aliases.get(parent_id, parent_id)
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
                            or source["request"] != checkpoint.get("request_id")
                            or (store_id is None and source_payload.get("manifest_root") != payload.get("manifest_root"))
                            or source_payload.get("canonical_request") is None
                        ):
                            raise HostError("invalid_request", f"{input_path}: checkpoint edge differs from its canonical input.")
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
                    if evaluate and best and checkpoint_parents:
                        try:
                            for parent in sorted(checkpoint_parents):
                                self._require_evaluate_binding(parent, payload["manifest_root"])
                        except CompletionFileError as error:
                            results.append({
                                "run_key": run_key, "job_id": None, "disposition": "rejected",
                                "reason": f"{input_path}: {error}",
                            })
                            continue
                    by_id = self.get(job["id"])
                    continues = job["continues"]
                    if (
                        continues is not None
                        and "run_key" in job["data"]
                        and continues == record.get("continues")
                    ):
                        continued = self.db.execute(
                            f"SELECT 1 FROM jobs WHERE id=? AND {_STUDIO_CONTINUATION}",
                            (continues,),
                        ).fetchone()
                        if continued:
                            raise HostError("invalid_resume", "This run already has a continuation.")
                    live = self._live_job(job["project"], job["request"], store_id)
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
                            (by_id["project"], by_id["request"]) != (job["project"], job["request"])
                            or not self._shares_scope(by_id, job["project"], store_id)
                        ):
                            raise HostError(
                                "job_id_conflict", "Job id already names a different request."
                            )
                        if different_target or different_light_parents or _canonical_binding_conflicts(job["launch"], by_id["launch"], evaluate=evaluate) or (
                            checkpoint_parents is not None
                            and frozenset(self._parents(by_id["id"], pending_parents, completion=True)) != checkpoint_parents
                        ):
                            raise HostError(
                                "job_id_conflict", "Job id already names a different canonical binding."
                            )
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
                            raise HostError(
                                "invalid_resume", "Another attempt of this request is already running."
                            )
                        job_id, disposition = live["id"], "attached"
                        if force_execution:
                            self.deferred.execute(self.get(job_id), occupied=live_drivers)
                    else:
                        self._require_admission_current(job, item["checked_through"])
                        placement = None
                        if deferred_reuse is None and source is not None and evaluate and selected is not None and selected.allows_gaps:
                            placement = self._place_evaluation(job, source, selected, live_drivers)
                            job["data"].update(placement=placement["location"], placement_detail=placement)
                        job_id, disposition = job["id"], "admitted"
                        row = self.insert_queued(job)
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
            except HostError:
                raise
            except Exception as error:
                traceback.print_exc()
                raise HostError("admission_failed", _admission_failure(item)) from error
            for job in inserted:
                self._bind_edges(job, aliases)
            for job in inserted:
                self._block_if_dependency_ended(job["id"])
            response = {"id": uuid4().hex, "token": token, "record": record, "items": results}
            self.db.execute(
                "INSERT INTO submissions VALUES (?,?,?)", (response["id"], token, dump(response))
            )
            self._record_attempt_addresses(response)
            self._record_address_requests(response)
        return response

    def insert_queued(self, job: dict) -> sqlite3.Row:
        now = time.time()
        self.db.execute(
            "INSERT INTO jobs(id, project, store_id, request, launch, slot, data, submitted_at_ms) VALUES (?,?,?,?,?,?,?,?)",
            (
                job["id"], job["project"], job["store_id"], job["request"], dump(job["launch"]), job["slot"],
                dump(job["data"]), int(now * 1000),
            ),
        )
        row = self.get(job["id"])
        assert row is not None
        self.append(row, "queued", {}, now)
        return row

    def _recheck_reuses(self, items: list[dict], record: dict, *, allow_completion: bool) -> None:
        """Refuse an admission whose reused results changed after the backend's snapshot.

        Each reused item is checked against one read of the Store's success index. Its Host state (its request
        succeeding again, its terminal Train, its checkpoint selection) is checked again only when an event after
        the snapshot's cursor names its request, its terminal anchor's request or a request its reused attempt read.
        The soundness of a result's objects is not checked here: the backend checked it on this Store, and every
        reader of the result checks it again.
        """
        reused = [item for item in items if item["job"] is None and item["disposition"] == "reused"]
        if any(item.get("terminal_reuse") is not None for item in reused) and not allow_completion:
            raise HostError("invalid_request", "Terminal Evaluate reuse requires authenticated admission.")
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
            raise HostError("admission_changed", str(error)) from error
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
                raise HostError("admission_changed", str(error)) from error
            if view.authored_ref(request) != ref:
                raise HostError("admission_changed", "The current Store receipt changed.")
            if view.attempt_ref(attempt) != ref:
                raise HostError("admission_changed", "The Store receipt differs from its admitted run.")
            requests = changed[self._admission_position(item["checked_through"])]
            if requests and self._reads_any(requests, request, attempt, terminal):
                self._recheck_reuse(view, root, store_id, project, request, ref, terminal, item["checked_through"])

    def _requests_changed_after(self, cursor: int, project: str, store_id: str | None) -> frozenset[str]:
        """The requests of this project's or Store's jobs that have an event after `cursor`."""
        return frozenset(row[0] for row in self.db.execute(
            """SELECT DISTINCT j.request FROM events e JOIN jobs j ON j.id=e.job
               WHERE e.cursor>? AND (e.project=? OR j.store_id=?)""",
            (cursor, project, store_id),
        ))

    def _reads_any(
        self, requests: frozenset[str], request: str, attempt: str | None, terminal: TerminalReuse | None,
    ) -> bool:
        """Whether a reused result's Host state can have changed with an event on one of `requests`."""
        if request in requests:
            return True
        if terminal is not None and terminal.producer in requests:
            return True
        return any(row[0] in requests for row in self.db.execute(
            "SELECT j.request FROM edges e JOIN jobs j ON j.id=e.parent WHERE e.job=?", (attempt,),
        ))

    def _recheck_reuse(
        self, view, root: str, store_id: str | None, project: str, request: str, ref: ContentObjectRef,
        terminal: TerminalReuse | None, cursor: HostCursor,
    ) -> None:
        try:
            receipt = view.read_receipt(ref)
            if receipt.request.id != request:
                raise ValueError("The Store receipt differs from its admitted run.")
        except (OSError, TypeError, ValueError, KeyError) as error:
            raise HostError("admission_changed", str(error)) from error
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
                raise HostError("admission_changed", difference.detail)
        self._require_admission_current({"project": project, "request": request, "store_id": store_id}, cursor)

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
            raise HostError("admission_changed", str(error)) from error

    def _admission_position(self, checked_through: HostCursor) -> int:
        """The position an admission was decided at; a cursor the Host cannot answer from changed the decision."""
        position = self.position(checked_through)
        if position is None:
            raise HostError("admission_changed", "The Host's event stream is not the one the admission read.")
        return position

    def _require_admission_current(self, job: dict | sqlite3.Row, checked_through: HostCursor | None) -> None:
        if checked_through is None:
            return
        checked_through = self._admission_position(checked_through)
        settled = self.db.execute(
            """SELECT 1 FROM events e JOIN jobs j ON j.id=e.job
               WHERE (j.store_id=? OR (j.store_id IS NULL AND e.project=?))
               AND e.cursor>? AND e.kind='terminal'
               AND j.request=? AND j.state='succeeded' LIMIT 1""",
            (job["store_id"], job["project"], checked_through, job["request"]),
        ).fetchone()
        if settled:
            raise HostError(
                "admission_changed", f"Request {job['request']} succeeded during admission."
            )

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

    def _best_parents(self, job: dict, checkpoint: dict, aliases: dict[str, str]) -> frozenset[str] | None:
        path = "/inputs/subject"
        try:
            rule = BestRank.model_validate(checkpoint)
        except ValueError as error:
            raise HostError("invalid_request", f"{path}: invalid Best subject: {error}") from error
        expected = {candidate.reference.request_id for candidate in rule.candidates}
        root = job["launch"]["payload"].get("manifest_root")
        if not isinstance(root, str) or not Path(root).is_absolute():
            raise HostError("invalid_request", f"{path}: Best requires an explicit project store.")
        edges = job["edges"]
        if len(edges) != len(expected) or any(not edge.get("authenticated_completion") for edge in edges):
            raise HostError("invalid_request", f"{path}: requires one authenticated edge per Best candidate request.")
        roots = set()
        missing = False
        for edge in edges:
            parent_id = aliases.get(edge["job_id"], edge["job_id"])
            parent = self.get(parent_id)
            if parent is None:
                missing = True
                continue
            parent_launch = json.loads(parent["launch"])
            if (
                not self._shares_scope(parent, job["project"], job["store_id"]) or parent["request"] not in expected
                or not TRAIN_REQUEST_ID.fullmatch(parent["request"])
                or not is_checkpoint_producer(
                    parent_launch, continues=parent["continues"],
                    manifest_root=parent_launch["payload"].get("manifest_root") if job["store_id"] else root,
                    collected=json.loads(parent["data"]).get("collected_train", False),
                )
            ):
                raise HostError("invalid_request", f"{path}: Best candidate edge differs from its canonical input.")
            expected.remove(parent["request"])
            roots.add(parent_id)
        return None if missing else frozenset(roots)

    def _require_evaluate_binding(self, parent: str, root: str) -> None:
        """A best-ranked Evaluate is admitted only if each candidate Train that has a result binds its terminal Model."""
        from feedbax.host.current_checkpoints import CurrentCheckpoints
        from feedbax.persistence.outputs import Bound, Last, Read, checkpoint_pin, resolve

        producer = self.get(parent)
        assert producer is not None
        read = Read(producer["request"], "checkpoint", Last())
        view = self._success_view(root)
        try:
            results = resolve(read, view, CurrentCheckpoints(self, view, producer["project"]).host_facts(read.producer))
            if isinstance(results[0], Bound):
                checkpoint_pin(read, results, view)
        except (KeyError, OSError, TypeError, ValueError) as error:
            label = json.loads(producer["data"]).get("label") or producer["request"]
            raise CompletionFileError(f"The Train {label!r} has no verified checkpoint binding.") from error

    def _block_if_dependency_ended(self, job_id: str) -> None:
        if self.db.execute(
            f"""SELECT 1 FROM edges e JOIN jobs parent ON parent.id=e.parent
                WHERE e.job=? AND NOT e.satisfied AND NOT e.authenticated_completion AND parent.state IN {TERMINAL}""",
            (job_id,),
        ).fetchone() is not None and self._finish(row := self.get(job_id), DEPENDENCY_ENDED):
            self._block_dependents(row["id"], completions=True)

    def _bind_edges(self, job: dict, aliases: dict[str, str]) -> None:
        job_id, continues = job["id"], job["continues"]
        payload = job["launch"]["payload"]
        collected = payload.get("collected_resume")
        if collected is not None and (collected != continues or job["launch"]["warm_entrypoint"] != TRAINING_ENTRYPOINT):
            raise HostError("invalid_resume", "Collected recovery must name the continued Train attempt.")
        if continues is not None:
            source = self.get(continues)
            if (
                source is None
                or source["state"] not in TERMINAL_STATES
                or (source["project"], source["request"]) != (job["project"], job["request"])
            ):
                raise HostError(
                    "invalid_resume", "The earlier job must be settled at the same request."
                )
            self.db.execute("UPDATE jobs SET continues=? WHERE id=?", (continues, job_id))
            if "run_key" in job["data"]:
                self.append(source, "continued", {})
            if collected is not None:
                from feedbax.persistence.train_job import read_train_job

                try:
                    recovery = read_train_job(self._success_view(payload["manifest_root"]).store, collected)
                    if recovery.request.id != job["request"]:
                        raise ValueError("Collected recovery differs from the original Train request")
                except (OSError, ValueError, KeyError, TypeError) as error:
                    raise HostError("invalid_resume", str(error)) from error
            else:
                # A Train's continuation takes its predecessor from the binding it resumes; only its dataset edges
                # carry over.
                self.db.execute(
                    """INSERT INTO edges(job, parent, publication, satisfied, authenticated_completion, binding)
                       SELECT ?, parent, publication, satisfied, authenticated_completion, binding
                       FROM edges WHERE job=? AND authenticated_completion <> ?""",
                    (job_id, continues, job["request"].startswith("train:")),
                )
        if job["launch"]["warm_entrypoint"] == LIGHT_ENTRYPOINT:
            from feedbax.host.light_jobs import LightDelivery, validate_light_requirements

            payload = job["launch"]["payload"]
            try:
                decoded = self._light_request(job["launch"], job["project"], job["request"])
                declaration = LightDelivery.model_validate(payload).declaration
                definition = declaration.definition if declaration is not None else None
                validate_light_requirements(decoded, definition)
                numerical = definition.numerical if definition is not None else None
                if job["slot"] != ("compute" if numerical else "light") or (
                    numerical and any(
                        job["launch"]["env"].get(key) != value for key, value in numerical.environment().items()
                    )
                ):
                    raise ValueError("Managed delivery worker does not match the declared numerical requirements")
                self._light_parents(
                    job["project"], payload["manifest_root"],
                    self._light_requests(decoded) - payload.get("excluded", {}).keys() - payload.get("retained", {}).keys(),
                    tuple(
                        aliases.get(edge["job_id"], edge["job_id"])
                        for edge in job["edges"] if not edge.get("authenticated_completion")
                    ),
                )
            except (ValueError, KeyError, TypeError, OSError) as error:
                raise HostError("invalid_request", str(error)) from error
        for edge in job["edges"]:
            parent = aliases.get(edge["job_id"], edge["job_id"])
            publication = edge["publication"] or ""
            completion = edge.get("authenticated_completion", False)
            source = self.get(parent)
            if completion:
                if source is None or not self._shares_scope(source, job["project"], job["store_id"]):
                    raise HostError(
                        "invalid_request",
                        "Completion requires an admitted producer in the same Store.",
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
                    source["state"] in ("succeeded", "reused") or (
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
                raise HostError("dependency_cycle", f"Job {job_id} has a cyclic dependency.")
            existing = self.db.execute(
                "SELECT authenticated_completion FROM edges WHERE job=? AND parent=? AND publication=?",
                (job_id, parent, publication),
            ).fetchone()
            if continues is not None and completion and existing is None:
                raise HostError(
                    "invalid_resume", "A continuation cannot add new completion inputs."
                )
            if existing is not None and bool(existing[0]) != completion:
                raise HostError("invalid_request", "Conflicting dependencies on the same producer.")
            self.db.execute(
                """INSERT OR IGNORE INTO edges(job, parent, publication, satisfied, authenticated_completion)
                   VALUES (?,?,?,?,?)""",
                (job_id, parent, publication, int(satisfied), int(completion)),
            )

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
    ) -> list[dict]:
        """Read job rows and their lifecycle times. Older venue mirrors recorded only local custody time.

        With ``requests``, reads only the jobs made for those requests; with ``states``, only the jobs in those states,
        through ``jobs_by_state``."""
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
            conditions.append("jobs.request=?")
            params.append(request)
        ids = set(job_ids) if job_ids else None
        if job_id is not None:
            ids = {job_id} if ids is None else ids & {job_id}
        if ids is not None:
            conditions.append("jobs.id IN (" + ",".join("?" * len(ids)) + ")")
            params += sorted(ids)
        if requests is not None:
            conditions.append("jobs.request IN (SELECT value FROM json_each(?))")
            params.append(dump(requests))
        if states is not None:
            conditions.append("jobs.state IN (" + ",".join("?" * len(states)) + ")")
            params += states
        where = "WHERE " + " AND ".join(conditions) if conditions else ""
        rows = self.db.execute(
            f"SELECT jobs.*, {_STUDIO_CONTINUATION} AS continued FROM jobs {where} ORDER BY jobs.seq",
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
                    "slot",
                    "continues",
                    "state",
                    "stop_mode",
                    "delivery",
                    "worker_pid",
                    "submitted_at_ms",
                    "ended_at_ms",
                )
            }
            view.update(
                {
                    key: json.loads(row[key]) if row[key] is not None else None
                    for key in JSON_COLUMNS
                }
            )
            view["continued"] = bool(row["continued"])
            if include_launch:
                view["launch"] = json.loads(row["launch"])
            view["edges"] = [
                {
                    "job_id": edge["parent"],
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
                for edge in self.db.execute("SELECT * FROM edges WHERE job=?", (row["id"],))
            ]
            result.append(view)
        return result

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
            f"""SELECT e.cursor, e.job AS job_id, e.project, j.request, e.kind, e.data, e.time
                FROM events e JOIN jobs j ON j.id=e.job
                WHERE cursor>? {project_filter} ORDER BY cursor LIMIT ?""",
            (position, *projects, limit + 1),
        )
        events, remaining = [], 8 * 1024 * 1024
        for row in rows:
            remaining -= len(row["data"].encode())
            if len(events) == limit or (remaining < 0 and events):
                reached = events[-1]["cursor"]
                break
            events.append({**row, "data": json.loads(row["data"])})
        else:
            reached = self.event_head
        return {
            "events": events, "cursor": {"instance": self.instance, "position": reached}, "head": self.cursor(),
        }

    def job_events(self, job: str, after: int, limit: int) -> dict:
        """One job's events after position ``after``, at most ``limit`` and about 8 MiB of them; ``more`` says whether
        later ones remain. A position is an event's identity, not a cursor of the stream."""
        rows = self.db.execute(
            """SELECT e.cursor, e.job AS job_id, e.project, j.request, e.kind, e.data, e.time
               FROM events e JOIN jobs j ON j.id=e.job WHERE e.job=? AND e.cursor>? ORDER BY e.cursor LIMIT ?""",
            (job, after, limit + 1),
        )
        events, remaining, more = [], 8 * 1024 * 1024, False
        for row in rows:
            remaining -= len(row["data"].encode())
            if len(events) == limit or (remaining < 0 and events):
                more = True
                break
            events.append({**row, "data": json.loads(row["data"])})
        return {"events": events, "more": more}

    @inspect_without_recording()
    def checkpoint_producer(self, *, project: str, manifest_root: str, request: str) -> str | None:
        from feedbax.host.current_checkpoints import CurrentCheckpoints

        return CurrentCheckpoints(self, self._success_view(manifest_root), project).native_anchor(request)

    @inspect_without_recording()
    def output_facts(self, *, project: str, manifest_root: str, requests: list[str]) -> dict:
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
                if job is None and not published.attempts:
                    continue
                producers[request] = list(
                    job.produces if job is not None else StoredTrainBinding.model_validate_json(
                        view.store.get_object(published.attempts[0].binding),
                    ).saved_updates(view.store)
                )
                authored = view.authored_ref(request)
                finished = job is None and authored is not None and view.read_receipt(authored).attempt == (
                    published.attempts[0].attempt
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
        self, *, checkpoint_progress_root: str | None = None,
        checkpoint_objective_root: str | None = None,
        checkpoint_admission: tuple[str, list[str]] | None = None,
        attempt_addresses: tuple[str, list[str]] | None = None,
        held_store: str | None = None,
        requests: list[str] | None = None,
        standing_root: str | None = None,
        launch_states: list[str] | None = None,
        reading: list[str] | None = None,
        **filters,
    ) -> dict:
        """Read jobs and what is derived from them.

        With ``requests``, reads the jobs of those requests, of the requests whose jobs were given an asked
        address, and the producers their edges name, and nothing else of the project. ``requests`` in the answer
        names the requests whose jobs it holds in full. With ``standing_root`` as well, the jobs of a request are only
        its live jobs, its last job and the job of its current receipt in that Store, with the attempts each of
        those continues; its other attempts are detail, read by job id. With ``launch_states``, a returned job carries its launch
        only in one of those states; what is derived from the launches is the same. With ``reading`` instead of
        ``requests``, reads the jobs of those requests and the jobs that read them: by an edge to one of their jobs,
        or, while live, by naming one of them in their launch's ``retained``.
        """
        addressed = None
        if attempt_addresses is not None:
            if (project := filters.get("project")) is None:
                raise HostError("invalid_request", "Attempt addresses require one project.")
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
            snapshot["held"] = held_state(self.db, held_store)
        if checkpoint_objective_root is not None and not filters.get("job_id"):
            raise HostError("invalid_request", "A checkpoint objective read needs one Evaluate attempt.")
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
                raise HostError("invalid_request", "Checkpoint admission requires one project.")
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

    def _jobs_of_requests(
        self, requests: list[str], attempt_addresses: tuple[str, list[str]] | None,
        addressed: dict[str, list[str]] | None, standing_root: str | None, filters: dict,
    ) -> tuple[list[dict], set[str]]:
        wanted = set(requests)
        if attempt_addresses is not None and filters.get("project") is not None:
            _, addresses = attempt_addresses
            wanted.update(request for (request,) in self.db.execute(
                f"""SELECT request FROM jobs WHERE id IN (SELECT value FROM json_each(?))
                   UNION SELECT request FROM jobs
                   WHERE json_extract(data, '$.run_key') IN (SELECT value FROM json_each(?))
                     AND (project=? OR (store_id=? AND state IN {LIVE}))""",
                (dump(sorted(addressed or ())), dump(addresses), filters["project"], filters.get("live_store_id")),
            ))
        if standing_root is None:
            rows = self.jobs(**filters, requests=sorted(wanted))
        else:
            live = {row["id"] for row in self.jobs(**filters, requests=sorted(wanted), states=list(LIVE_STATES))}
            standing = live | self._current_attempts(standing_root, wanted) | self._latest_attempts(wanted)
            ids = sorted(standing | self._lineages(standing))
            rows = self.jobs(**{**filters, "job_ids": ids}) if ids else []
        read = {row["id"] for row in rows}
        if producers := sorted({edge["job_id"] for row in rows for edge in row["edges"]} - read):
            rows += self.jobs(**{**filters, "job_ids": producers})
        return rows, wanted

    def _jobs_reading(self, requests: list[str]) -> list[str]:
        asked = dump(sorted(requests))
        return sorted(job for (job,) in self.db.execute(
            f"""SELECT id FROM jobs WHERE request IN (SELECT value FROM json_each(?1))
               UNION SELECT edges.job FROM edges JOIN jobs ON jobs.id = edges.parent
                   WHERE jobs.request IN (SELECT value FROM json_each(?1))
               UNION SELECT id FROM jobs WHERE state IN {LIVE} AND EXISTS (
                   SELECT 1 FROM json_each(jobs.launch, '$.payload.retained') AS kept
                   WHERE kept.key IN (SELECT value FROM json_each(?1)))""",
            (asked,),
        ))

    def _latest_attempts(self, requests: set[str]) -> set[str]:
        """The last job admitted for each of ``requests``, whose outcome is the request's status when it did not
        succeed."""
        return {job for (job,) in self.db.execute(
            """SELECT (SELECT id FROM jobs WHERE request=asked.value ORDER BY seq DESC LIMIT 1)
               FROM json_each(?) AS asked""",
            (dump(sorted(requests)),),
        ) if job is not None}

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
                "SELECT id, request FROM jobs WHERE request IN (SELECT value FROM json_each(?))",
                (dump(sorted(current)),),
            )
            if view.attempt_ref(job) == current[request]
        }

    def touched_requests(
        self, *, project: str, after: HostCursor, live_store_id: str | None = None, held_store: str | None = None,
    ) -> dict:
        """The requests an event after ``after`` can have changed the evidence of, and the cursor this read is at;
        or ``read_again`` for a cursor this stream cannot answer from.

        These are the requests of this project's or Store's jobs with such an event, and the requests whose jobs
        have an edge to one of those requests' jobs, whose producer rows and checkpoints the event can change.
        ``held_store`` adds what the Host holds for that Store id, which changes without an event."""
        position = self.position(after)
        if position is None:
            return self.read_again()
        changed = self._requests_changed_after(position, project, live_store_id)
        readers = {row[0] for row in self.db.execute(
            """SELECT DISTINCT child.request FROM jobs parent
               JOIN edges e ON e.parent=parent.id JOIN jobs child ON child.id=e.job
               WHERE parent.request IN (SELECT value FROM json_each(?))""",
            (dump(sorted(changed)),),
        )} if changed else set()
        touched = {"cursor": self.cursor(), "requests": sorted(changed | readers)}
        if held_store is not None:
            touched["held"] = held_state(self.db, held_store)
        return touched

    def _attempt_addresses(self, project: str, root: str, addresses: list[str]) -> dict[str, list[str]]:
        """Read which authored rows were given each exact attempt, including attached aliases and reused results."""
        result: dict[str, list[str]] = {}
        for job, address in self.db.execute(
            """SELECT job, address FROM attempt_addresses
               WHERE project=? AND root=? AND address IN (SELECT value FROM json_each(?))""",
            (project, root, dump(addresses)),
        ):
            result.setdefault(job, []).append(address)
        return result

    @inspect_without_recording()
    @inspect_without_recording()
    def _checkpoint_progress(self, job: dict, *, include_objective: bool) -> None:
        """Read the adjudicated Train path and its live point progress at the snapshot cursor."""
        edge = next(edge for edge in job["edges"] if edge.get("authenticated_completion"))
        binding = edge["binding"]
        pending = None
        points: Sequence[dict] = ()
        is_live = job["data"]["placement"] == "live"
        observed = None
        if binding is not None:
            points = binding.get("live_evaluation_points", ())
            observed = binding.get("checkpoint_selection")
        elif not is_live:
            pending = self._request_pending_checkpoint(job)
        else:
            launch = job["launch"]
            anchor = edge["job_id"]
            selection = requested_checkpoint_selection(job["request"], launch)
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
        """What an ordinary Evaluate still waits on from its Train request, as the resolver reads it: the attempt that
        will publish the next update it reads, or the resumable one; None when it waits on nothing."""
        from feedbax.host.current_checkpoints import CurrentCheckpoints
        from feedbax.persistence.canonical_evaluate import EvaluationRequestBinding
        from feedbax.persistence.outputs import Bound, Pending, Updates, can_still_publish, checkpoint_read, resolve

        payload = job["launch"]["payload"]
        read = checkpoint_read(EvaluationRequestBinding.model_validate(payload["canonical_request"]).checkpoint)
        if read is None:
            return None
        view = self._success_view(payload["manifest_root"])
        facts = CurrentCheckpoints(self, view, job["project"]).host_facts(read.producer)
        results = resolve(read, view, facts)
        if not any(isinstance(result, Pending) for result in results) and not (
            not all(isinstance(result, Bound) for result in results) and can_still_publish(read, results, view, facts)
        ):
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

    def stopped_checkpoint(self, *, job_id: str, project: str, manifest_root: str) -> int | None:
        """The update a stopped Train attempt saved last, when the resolver binds its request's checkpoint at that update
        to this attempt's publication."""
        from feedbax.contracts.effective_success import CheckpointModelSourceEvidence
        from feedbax.contracts.method_checkpoint import CheckpointLatestPointer
        from feedbax.host.current_checkpoints import CurrentCheckpoints
        from feedbax.persistence.outputs import Bound, Read, Updates, resolve

        job = self.db.execute(
            "SELECT request, data, outcome FROM jobs WHERE id=? AND project=? AND state='stopped'",
            (job_id, project),
        ).fetchone()
        if (
            job is None or not job["outcome"] or not job["request"].startswith("train:")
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
                Read(job["request"], "checkpoint", Updates((update,))), view,
                CurrentCheckpoints(self, view, project).host_facts(job["request"]),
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

    def hold_output(self, store_id: str, request: str) -> str | None:
        """Place or renew a viewer's hold on the output of `request`; the held object's path (`HeldOutputs.hold`)."""
        return self.held.hold(store_id, request)

    def keep_success(self, job: str, receipt: dict) -> None:
        """Name `receipt`, a kept receipt of the attempt `job` that supersedes the one the job names (`SuccessView.keep`),
        as that job's success, and end the viewer hold Keep Result placed to copy its output, which then falls to the
        release rule. Naming it again changes nothing."""
        row = self.get(job)
        if row is None or row["state"] != "succeeded":
            raise HostError("invalid_request", f"Job {job} has no success to keep.")
        outcome = json.loads(row["outcome"])
        ref = ContentObjectRef.model_validate(receipt)
        root = json.loads(row["launch"])["payload"]["manifest_root"]
        self._require_completion_store(row, root)
        view = self._success_view(root)
        kept = view.read_receipt(ref)
        published = ContentObjectRef.model_validate(outcome["store_success"])
        if ref == published:
            return
        try:
            earlier = view.read_receipt(published)  # Committed only as an earlier custody receipt of the attempt.
        except ValueError:
            earlier = None
        if kept.attempt != job or view.attempt_ref(job) != ref or earlier is None or earlier.attempt != job:
            raise HostError("invalid_request", f"Receipt {ref.sha256} does not keep the success of job {job}.")
        success = {"store_success": ref.model_dump(mode="json")}
        with self.db:
            self.db.execute(
                "UPDATE jobs SET outcome=? WHERE id=?",
                (dump(outcome | success | {"receipt": outcome["receipt"] | {"manifest_sha256": ref.sha256}}), job),
            )
            self.append(row, "kept", {})
            self.held.end_hold(row["store_id"], row["request"])

    def record_put(self, key: str, value: dict) -> None:
        with self.db:
            self._write_record(key, value)
        if key.startswith(DISMISSED_PREFIX):
            self.held.changed = True

    def _write_record(self, key: str, value: dict) -> None:
        self.db.execute(
            "INSERT INTO records VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, dump(value)),
        )

    def mark_satisfied(self, job_id: str, edge: dict) -> None:
        with self.db:
            row = self.get(job_id)
            if row is not None and json.loads(row["launch"])["warm_entrypoint"] == LIGHT_ENTRYPOINT:
                raise HostError("invalid_request", "Managed light edges require the exact producer to succeed.")
            updated = self.db.execute(
                """UPDATE edges SET satisfied=1 WHERE job=? AND parent=? AND publication=?
                   AND NOT authenticated_completion""",
                (job_id, edge["job_id"], edge["publication"] or ""),
            )
            if not updated.rowcount:
                raise HostError("unknown_edge", f"Job {job_id} has no such dependency.")

    def policy(self, *, compute: int | None = None, light: int | None = None) -> dict[str, int]:
        with self.db:
            for slot, value in (("compute", compute), ("light", light)):
                if value is None:
                    continue
                if type(value) is not int or not 1 <= value <= 64:
                    raise HostError("invalid_request", "Slot capacity must be from 1 to 64.")
                self.db.execute("UPDATE policy SET capacity=? WHERE slot=?", (value, slot))
        return dict(self.db.execute("SELECT slot, capacity FROM policy"))

    def memory(self, *, limit: int | None = None, default: bool = False) -> dict[str, int]:
        """The bytes runs on this Host may use, after setting them to `limit` or, with `default`, back to the
        default; with the default and the machine's memory."""
        if limit is not None and (type(limit) is not int or limit <= 0 or default):
            raise HostError("invalid_request", "Memory for runs must be a positive number of bytes.")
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
            raise HostError("invalid_request", "Unknown stop mode.")
        strength = {None: 0, "checkpoint": 1, "interrupt": 2, "force": 3}
        results = []
        with self.db:
            for job_id in job_ids:
                row = self.get(job_id)
                if row is None:
                    results.append(
                        {
                            "job_id": job_id,
                            "error": {"code": "unknown_job", "message": "Job does not exist."},
                        }
                    )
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

    def _terminal_pin(self, attempt: sqlite3.Row) -> TerminalTrainSubject:
        """Pin a succeeded Train's terminal model from its Store receipt.

        A collected attempt has no native completion: its proof is the Store's admitted receipt for the attempt.
        """
        from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
        from feedbax.persistence.evaluation_subject import terminal_train_subject_at

        outcome = json.loads(attempt["outcome"] or "{}")
        root = json.loads(attempt["launch"])["payload"]["manifest_root"]
        ref = ContentObjectRef.model_validate(outcome.get("store_success"))
        if json.loads(attempt["data"]).get("collected_train"):
            self._require_completion_store(attempt, root)
            if self._success_view(root).attempt_ref(attempt["id"]) != ref:
                raise CompletionFileError("Collected Train success differs from its admitted Store receipt.")
        else:
            self._check_completion_identity(attempt, outcome)
        return terminal_train_subject_at(
            ImmutableArtifactBlobProvider(Path(root)), ref, attempt["request"], attempt=attempt["id"],
        )

    def _check_completion_identity(self, attempt: sqlite3.Row, outcome: dict) -> Path:
        completion = outcome.get("completion")
        (binding_sha256,) = self.db.execute("SELECT binding_sha256 FROM jobs WHERE id=?", (attempt["id"],)).fetchone()
        launch = json.loads(attempt["launch"])["payload"]
        root = Path(launch["manifest_root"])
        self._require_completion_store(attempt, root)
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
            or completion.get("request_id") != attempt["request"]
            or completion.get("receipt") != outcome.get("receipt")
            or completion.get("checkpoint") != checkpoint
            or not completion.get("receipt")
            or not completion.get("checkpoint")
        ):
            raise CompletionFileError(
                "Completion does not match its admitted producer and terminal outcome."
            )
        return root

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
                attempt=attempt["id"], request=attempt["request"],
                root=Path(launch["manifest_root"]), binding_sha256=digest,
            )
            members.append(member | {"publication_cursor": cursor})
        return missing, members

    def checkpoint_for_export(self, *, job_id: str, project: str, manifest_root: str, update: int) -> dict | None:
        """Authenticate a checkpoint on the named attempt's exact recovery lineage."""
        coordinates = finite_coordinates((update,))
        attempt = self.get(job_id)
        if (
            attempt is None or attempt["project"] != project or not attempt["request"].startswith("train:")
            or json.loads(attempt["data"]).get("manifest_root") != manifest_root
        ):
            return None
        try:
            self._require_completion_store(attempt, manifest_root)
        except CompletionFileError as error:
            raise HostError("checkpoint_unavailable", str(error)) from error
        path = [attempt]
        while path[-1]["continues"] is not None:
            ancestor = self.get(path[-1]["continues"])
            if ancestor is None or (ancestor["project"], ancestor["request"]) != (project, attempt["request"]):
                raise HostError("checkpoint_unavailable", "The selected Train lineage is incomplete.")
            path.append(ancestor)
        read = self._completion_candidate(
            path[-1]["id"], CheckpointSelection(coordinates, requires_catalog=False), tip=job_id, observe=True,
        )
        if read.binding is not None:
            checkpoint = read.binding["checkpoint_selection"]["members"][0]["checkpoint"]
            return completion_checkpoint(Path(manifest_root), checkpoint).model_dump(mode="json")
        if read.rejections:
            raise HostError("checkpoint_unavailable", read.rejections[-1].message)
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

    @inspect_without_recording()
    def _current_completion_tip(self, anchor: str) -> str | None:
        from feedbax.host.current_checkpoints import CurrentCheckpoints

        producer = self.get(anchor)
        if producer is None or not producer["request"].startswith("train:"):
            return None
        root = json.loads(producer["data"]).get("manifest_root")
        if root is None:
            return None
        return CurrentCheckpoints(self, self._success_view(root), producer["project"]).tip_for_anchor(producer)

    def _completion_candidate(
        self, anchor: str, selection: CheckpointSelection | None = None, *,
        tip: str | None = None, observe: bool = False, current: bool = False,
    ) -> _CompletionCandidate:
        """Select an authenticated final product or exact checkpoint publications.

        An earlier attempt can still produce another child whenever M1 permits its resume.
        """
        try:
            if (source := self.get(anchor)) is not None and source["state"] == "reused":
                retained = self.deferred.exact_source(source)
                tip = retained["id"]
                while retained["continues"] is not None:
                    retained = self.get(retained["continues"])
                    assert retained is not None
                anchor = retained["id"]
            elif current and tip is None:
                tip = self._current_completion_tip(anchor)
        except (KeyError, OSError, ValueError) as error:
            return _CompletionCandidate(None, {"code": "dependency_corrupt", "message": str(error)}, [])
        attempts = self.db.execute(
            """WITH RECURSIVE lineage(id) AS (
                   VALUES (?) UNION ALL
                   SELECT child.id FROM jobs child JOIN lineage ON child.continues=lineage.id
               )
               SELECT jobs.* FROM lineage CROSS JOIN jobs USING (id) ORDER BY jobs.seq""",
            (anchor,),
        )
        pinned_tip = tip
        if tip is not None:
            by_id = {attempt["id"]: attempt for attempt in attempts}
            pinned = []
            while tip is not None:
                attempt = by_id[tip]
                pinned.append(attempt)
                if tip == anchor:
                    break
                tip = attempt["continues"]
            attempts = reversed(pinned)
        resume_checkpoints: dict[str, str] = {}
        paths: dict[str, tuple[sqlite3.Row, ...]] = {}
        pending_paths: dict[str, tuple[dict, dict | None]] = {}
        pending = False
        rejections: list[_CompletionRejection] = []
        missing = None
        settled_series = None
        completed_series = None
        for attempt in attempts:
            attempt_id = attempt["id"]
            payload = bound_input(json.loads(attempt["launch"])["payload"])
            resume = payload.pop("resume", None)
            if attempt_id == anchor:
                expected_request = (attempt["project"], attempt["request"])
                expected_payload = dump(payload, sort_keys=True)
            else:
                source_checkpoint = resume_checkpoints.get(attempt["continues"])
                if source_checkpoint is None:
                    continue
                if (
                    (attempt["project"], attempt["request"]) != expected_request
                    or dump(resume, sort_keys=True) != source_checkpoint
                    or dump(payload, sort_keys=True) != expected_payload
                ):
                    rejections.append(_CompletionRejection(
                        attempt_id, "continuation",
                        "Explicit continuation changed the producer's bound input.",
                    ))
                    continue

            can_publish = True
            absent = ()
            observation = None
            if selection is not None:
                prior = paths.get(attempt["continues"], ()) if attempt_id != anchor else ()
                path = (*prior, attempt)
                paths[attempt_id] = path
                try:
                    absent, members = self._checkpoint_members(path, selection)
                except CompletionFileError as error:
                    rejections.append(_CompletionRejection(attempt_id, "checkpoint_selection", str(error)))
                    # An exact publication is immutable within this path, including on resume.
                    can_publish = selection.requires_catalog and not selection.allows_gaps
                else:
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
                        if not absent and (not observe or pinned_tip is None or attempt_id == pinned_tip):
                            waiting = _pending_checkpoint(attempt, resume, ()) if (
                                observe and pinned_tip is not None and attempt["state"] in LIVE_STATES
                            ) else None
                            return _CompletionCandidate(
                                binding, None, rejections, waiting, observation if observe else None,
                            )
                        binding["checkpoint_selection"]["gaps"] = [
                            {"update": update, "reason": "checkpoint_unavailable"} for update in absent
                        ]
                        if pinned_tip is None or attempt_id == pinned_tip:
                            try:
                                closure = self._series_closure(attempt, path)
                            except CompletionFileError as error:
                                rejections.append(_CompletionRejection(attempt_id, "checkpoint_selection", str(error)))
                            else:
                                if closure is not None:
                                    binding["checkpoint_selection"]["closure"] = closure
                                    if attempt["state"] == "succeeded" and completed_series is None:
                                        completed_series = binding
                                    elif settled_series is None:
                                        settled_series = binding
                    missing = f"Producer closed without checkpoint coordinates {absent}."

            state = attempt["state"]
            if state == "succeeded" and selection is None:
                try:
                    completion, message = self._completed_product(attempt)
                except (CompletionFileError, OSError, KeyError, ValueError) as error:
                    rejections.append(_CompletionRejection(attempt_id, "completion", str(error)))
                else:
                    if completion is not None:
                        return _CompletionCandidate(
                            {"dependency_job_id": anchor, "completion": completion}, None, rejections,
                        )
                    missing = missing or message
            resumable = can_resume_attempt(state, attempt["checkpoint"], attempt["delivery"])
            boundary = resume
            if resumable:
                raw = attempt["checkpoint"]
                boundary = json.loads(raw) if raw is not None else None
                resume_checkpoints[attempt_id] = dump(boundary, sort_keys=True)
            if (pinned_tip is None or attempt_id == pinned_tip) and (resumable or state in LIVE_STATES):
                # A continuation starts after its recovery coordinate.
                path_pending = (selection is not None and selection.allows_gaps and state in LIVE_STATES) or (
                    can_publish and (
                        selection is None or selection.requires_catalog
                        or boundary is None
                        or any(update > boundary["completed_updates"] for update in (
                            absent if selection.allows_gaps else selection.coordinates[:1]
                        ))
                    )
                )
                pending |= path_pending
                if observe and path_pending and selection is not None and selection.allows_gaps:
                    for ancestor in path[:-1]:
                        pending_paths.pop(ancestor["id"], None)
                    pending_paths[attempt_id] = (
                        _pending_checkpoint(attempt, boundary, absent), observation,
                    )

        if completed_series is not None:
            return _CompletionCandidate(
                completed_series, None, rejections,
                observation=completed_series["checkpoint_selection"] if observe else None,
            )
        if pending:
            if len(pending_paths) == 1:
                waiting, observation = next(iter(pending_paths.values()))
                return _CompletionCandidate(None, None, rejections, waiting, observation)
            return _CompletionCandidate(None, None, rejections)
        if rejections:
            return _CompletionCandidate(None, {
                "code": "dependency_corrupt",
                "message": rejections[0].message,
            }, rejections)
        if settled_series is not None:
            return _CompletionCandidate(
                settled_series, None, rejections,
                observation=settled_series["checkpoint_selection"] if observe else None,
            )
        return _CompletionCandidate(None, {
            "code": "input_unavailable",
            "message": missing or "Producer ended without a resumable completion.",
            **({"path": f"/inputs/{selection.role}/checkpoint"} if selection is not None else {}),
        }, rejections)

    def _record_completion_rejections(
        self, job: sqlite3.Row, anchor: str, rejections: list[_CompletionRejection]
    ) -> None:
        self.db.executemany(
            "INSERT OR IGNORE INTO completion_rejections VALUES (?,?,?,?,?)",
            ((job["id"], anchor, rejection.candidate_job_id, rejection.stage, rejection.message) for rejection in rejections),
        )

    def _ingest_evaluation_point(self, producer: sqlite3.Row, data: dict) -> None:
        owner = live_evaluate.assigned_evaluation(self.db, producer, producer["delivery"])
        if owner is None or owner["state"] != "queued":
            return
        if owner["id"] != data.get("evaluation_job_id"):
            self.evaluation_error(producer, "Live Evaluate point names a different owning attempt.")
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
            self.evaluation_error(producer, str(error))
            return
        self.db.execute("INSERT INTO evaluation_points VALUES (?,?,?)", (owner["id"], cursor, dump(data)))
        self.append(owner, LIVE_EVALUATE_POINT, {})

    def evaluation_error(self, producer: sqlite3.Row, message: str) -> None:
        owner = live_evaluate.assigned_evaluation(self.db, producer, producer["delivery"])
        if owner is not None and owner["state"] == "queued":
            self.finished(owner, {"outcome": "failed", "error": {
                "code": "live_evaluation_protocol", "message": message,
            }})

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
                qualification.train_request != producer["request"]
                or qualification.evaluate_request != job["request"]
            ):
                raise HostError("invalid_request", "Validation qualification differs from the admitted requests.")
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

    def _resolve_best_completion(self, job: sqlite3.Row, manifest_root: Path, rule: BestRank, candidates: dict) -> None:
        roots = {
            row["request"]: row["parent"] for row in self.db.execute(
                """SELECT e.parent, parent.request FROM edges e JOIN jobs parent ON parent.id=e.parent
                   WHERE e.job=? AND e.authenticated_completion""",
                (job["id"],),
            )
        }
        completed = {}
        pending = False
        for request, anchor in roots.items():
            key = anchor, None, None, None
            if key not in candidates:
                candidates[key] = self._completion_candidate(anchor, current=True)
            candidate = candidates[key]
            binding, error, rejections = candidate.binding, candidate.error, candidate.rejections
            self._record_completion_rejections(job, anchor, rejections)
            if error is not None:
                self.finished(job, {"outcome": "blocked", "error": error | {"path": "/inputs/subject"}})
                return
            if binding is None:
                pending = True
            else:
                completed[request] = binding
        if pending:
            return
        try:
            scored = {
                request: completion_score(manifest_root, binding["completion"], rule.metric)
                for request, binding in completed.items()
            }
        except (BestMetricUnavailable, CompletionFileError) as error:
            code = "input_unavailable" if isinstance(error, BestMetricUnavailable) else "dependency_corrupt"
            self.finished(job, {"outcome": "blocked", "error": {
                "code": code, "message": str(error), "path": "/inputs/subject",
            }})
            return
        ordered, selected = ranked_requests(rule, scored)
        winner = completed[selected]
        binding = winner | {"best_rank": {
            "key": rule.key, "rank": rule.rank, "candidates": [
                {"completion": completed[request]["completion"], "score": scored[request]}
                for request in ordered
            ],
        }}
        self.db.execute(
            """UPDATE edges SET satisfied=1, binding=CASE WHEN parent=? THEN ? END
               WHERE job=? AND authenticated_completion""",
            (roots[selected], dump(binding), job["id"]),
        )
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

        evaluate = job["request"].startswith("evaluate:")
        train = job["request"].startswith("train:")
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
                exact = exact_model_checkpoint_input(view.read_request(RequestObject.model_validate(payload["request"])))
                if exact is None:
                    raise ValueError("The Analyze's waiting input names no Train checkpoint")
                role, member, reference = exact
                path = f"/inputs/{role}"
                read = Read(reference.request_id, "checkpoint", Updates(
                    reference.select.updates if isinstance(reference.select, UpdateSeriesMember)
                    else (reference.select.batch,)
                ))
            facts = CurrentCheckpoints(self, view, job["project"]).host_facts(read.producer)
            results = resolve(read, view, facts)
            pin = (
                checkpoint_pin(read, results, view, gaps=series_gaps(reference)) if evaluate or train
                else checkpoint_members(
                    read, results, member.key, view, facts, series=isinstance(reference.select, UpdateSeriesMember),
                )
            )
        except (OSError, KeyError, TypeError, ValueError) as error:
            self.finished(job, {"outcome": "blocked", "error": {
                "code": "dependency_corrupt", "message": str(error), "path": path,
            }})
            return
        if isinstance(pin, Pending):
            return
        if isinstance(pin, UpdateNotSaved | ProducerHasNoResult) and can_still_publish(read, results, view, facts):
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
            self.finished(job, {"outcome": "blocked", "error": {"code": pin.code, "message": pin.text(), "path": path}})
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
            self.finished(job, {"outcome": "blocked", "error": {
                "code": "input_unavailable", "message": str(error),
            }})
            return False
        canonical = payload["canonical_request"]
        proof = ExcludedProduct(
            request=RequestObject.model_validate({
                "id": job["request"], "object": canonical["request"], "documents": canonical.get("documents", ()),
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
                        producers(request) AS (SELECT DISTINCT jobs.request FROM woken JOIN jobs USING (id)),
                        touched(job, parent) AS (
                            SELECT e.job, e.parent FROM woken CROSS JOIN edges e ON e.job=woken.id
                            UNION
                            SELECT e.job, e.parent FROM producers
                            CROSS JOIN jobs parent INDEXED BY jobs_by_request ON parent.request=producers.request
                            CROSS JOIN edges e INDEXED BY edges_by_parent ON e.parent=parent.id
                        )
                   SELECT DISTINCT e.job, e.parent FROM touched t
                   CROSS JOIN edges e ON e.job=t.job AND e.parent=t.parent
                   JOIN jobs j ON j.id=e.job
                   WHERE e.authenticated_completion AND NOT e.satisfied AND j.state='queued'
                   ORDER BY j.seq, e.parent""",
                (json.dumps(woken),),
            ).fetchall()
            candidates = {}
            best_processed = set()
            for edge in rows:
                job = self.get(edge["job"])
                if job["state"] != "queued":
                    continue
                anchor = edge["parent"]
                launch = json.loads(job["launch"])
                checkpoint = (launch["payload"].get("canonical_request") or {}).get("checkpoint")
                if isinstance(checkpoint, dict) and checkpoint.get("kind") == "best_rank":
                    if job["id"] not in best_processed:
                        self._resolve_best_completion(
                            job, Path(launch["payload"]["manifest_root"]), BestRank.model_validate(checkpoint), candidates,
                        )
                        best_processed.add(job["id"])
                    continue
                if job["request"].startswith(("analyze:", "train:")) or (
                    job["request"].startswith("evaluate:") and json.loads(job["data"]).get("placement") != "live"
                ):
                    self._resolve_checkpoint_edge(job, anchor, launch["payload"])
                    continue
                try:
                    selection = requested_checkpoint_selection(job["request"], launch)
                except (CompletionFileError, OSError, KeyError, TypeError, ValueError) as error:
                    self.finished(job, {
                        "outcome": "blocked",
                        "error": {"code": "invalid_request", "message": str(error)},
                    })
                    continue
                is_live = json.loads(job["data"]).get("placement") == "live"
                tip = live_evaluate.pinned_tip(self.db, job["id"]) if is_live else None
                if is_live and tip is None:
                    producer = self.get(anchor)
                    if producer["state"] in TERMINAL_STATES:
                        self.finished(job, {"outcome": "interrupted", "error": {
                            "code": "producer_unassigned", "message": "Train ended before live Evaluate was assigned.",
                        }})
                    continue
                if tip is not None and tip["state"] in LIVE_STATES:
                    continue
                tip_id = tip["id"] if tip is not None else None
                key = anchor, selection, tip_id
                if key in candidates:
                    candidate = candidates[key]
                else:
                    candidate = candidates[key] = self._completion_candidate(
                        anchor, selection, tip=tip_id, current=not is_live,
                    )
                binding, error, rejections = candidate.binding, candidate.error, candidate.rejections
                self._record_completion_rejections(job, anchor, rejections)
                if error is not None:
                    outcome = "interrupted" if is_live and error["code"] == "input_unavailable" else "blocked"
                    self.finished(job, {"outcome": outcome, "error": error})
                elif binding is not None:
                    if is_live:
                        binding = binding | {"live_evaluation_points": live_evaluate.selected_points(
                            self.db, job["id"], binding["checkpoint_selection"]["members"],
                        )}
                    self.db.execute(
                        """UPDATE edges SET satisfied=1, binding=?
                           WHERE job=? AND parent=? AND authenticated_completion AND NOT satisfied""",
                        (dump(binding), edge["job"], anchor),
                    )
                    self.append(job, "dependency_bound", binding)

    def completion_bindings(self, job_id: str) -> list[dict]:
        return [
            json.loads(row[0])
            for row in self.db.execute(
                """SELECT binding FROM edges WHERE job=? AND authenticated_completion AND satisfied AND binding IS NOT NULL
                   ORDER BY parent""",
                (job_id,),
            )
        ]

    def verify_completion_bindings(self, row: sqlite3.Row, launch: dict, bindings: list[dict]) -> None:
        from feedbax.persistence.train_metrics import passes_final_metric_condition

        payload = launch["payload"]
        request = payload.get("canonical_request") or {}
        pinned = (
            {"terminal": request["terminal"]} if request.get("terminal") is not None
            else {"held": request["held"]} if request.get("held") is not None and row["request"].startswith("evaluate:")
            else None
        )
        if (bindings or pinned is not None) and (root := payload.get("manifest_root")) is not None:
            self._require_completion_store(row, root)
        for binding in bindings if pinned is None else (pinned,):
            checkpoint = request.get("checkpoint")
            if isinstance(checkpoint, dict) and checkpoint.get("kind") == "conditional":
                view = self._success_view(payload["manifest_root"])
                try:
                    evidence = (
                        TerminalTrainSubject.model_validate(binding["terminal"]).receipt
                        if "terminal" in binding else ContentObjectRef.model_validate(binding["metric_producer"])
                    )
                    producer = view.read_receipt(evidence)
                    if not passes_final_metric_condition(view.store, producer, ConditionalProduct.model_validate(checkpoint)):
                        raise ValueError("The producer's final metrics do not meet the rule.")
                except (OSError, TypeError, KeyError, ValueError) as error:
                    raise CompletionFileError(str(error)) from error
            if "held" in binding or "checkpoints" in binding:
                from feedbax.contracts.effective_success import BoundMember
                from feedbax.persistence.checkpoint_publication import model_product, read_retained_checkpoint
                from feedbax.persistence.receipt_content import verify_success_content

                try:
                    if "held" in binding:
                        pin = HeldTrainSubject.model_validate(binding["held"])
                        sources = [(publication, pin.producer) for publication in pin.checkpoints]
                    else:
                        evidence = [BoundMember.model_validate(item).checkpoint_model for item in binding["checkpoints"]]
                        if None in evidence:
                            raise ValueError("A checkpoint member has no publication")
                        sources = [(item.publication, item.producer) for item in evidence]
                    store = self._success_view(payload["manifest_root"]).store
                    for publication, producer in sources:
                        manifest, _ = read_retained_checkpoint(store, publication, producer)
                        verify_success_content(store, model_product(manifest))
                except (OSError, TypeError, ValueError, KeyError) as error:
                    raise CompletionFileError(str(error)) from error
            elif "terminal" in binding:
                from feedbax.persistence.evaluation_subject import read_terminal_train_subject

                try:
                    read_terminal_train_subject(
                        self._success_view(payload["manifest_root"]).store,
                        TerminalTrainSubject.model_validate(binding["terminal"]), request["checkpoint"]["request_id"],
                    )
                except (OSError, TypeError, ValueError, KeyError) as error:
                    raise CompletionFileError(str(error)) from error
            else:
                root = payload.get("manifest_root")
                if root is None:
                    producer = self.get(binding["dependency_job_id"])
                    if producer is None:
                        raise CompletionFileError("Completion producer is unavailable.")
                    root = json.loads(producer["launch"])["payload"].get("manifest_root")
                    if root is None:
                        raise CompletionFileError("Completion producer did not supply a Store root.")
                verify_dependency_files(Path(root), binding)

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
                           SELECT 1 FROM held_outputs held WHERE held.store_id=jobs.store_id AND (
                               EXISTS (
                                   SELECT 1 FROM edges JOIN jobs producer ON producer.id=edges.parent
                                   WHERE edges.job=jobs.id AND producer.request=held.request
                               )
                               OR json_type(jobs.launch, '$.payload.retained."' || held.request || '"') IS NOT NULL
                           )
                       ) THEN 0
                       WHEN json_extract(jobs.launch, '$.payload.keep') = 0 THEN 2
                       ELSE 1
                   END AS preference
                   FROM free JOIN jobs INDEXED BY jobs_ready ON jobs.slot=free.slot
                   WHERE free.free > 0 AND jobs.state='queued' AND jobs.unsatisfied_edges=0
                   AND NOT EXISTS (SELECT 1 FROM deferred_reuses WHERE job=jobs.id)
               ), ranked AS (
                   SELECT seq, slot, preference, row_number() OVER (PARTITION BY slot ORDER BY preference, seq) AS position
                   FROM waiting
               )
               SELECT jobs.* FROM ranked JOIN free USING (slot) JOIN jobs USING (seq)
               WHERE position <= free.free
               ORDER BY preference, seq"""
        ).fetchall()

    def active(self) -> list[sqlite3.Row]:
        return self.db.execute(
            f"SELECT * FROM jobs WHERE state IN {ACTIVE} ORDER BY seq"
        ).fetchall()
