"""The conversion of a Host database to the form the current code reads, keyed by `PRAGMA user_version`.

A new database is created from the current creation text at the current version. A database at an earlier version
is carried through each later step, each in one transaction with its version; one at a version this code does not
know is refused. Version 0 is what a release before the ladder wrote.

A step carries its own SQL and reads nothing of `Store`, whose methods later steps change.
"""

from collections.abc import Callable, Iterator
from itertools import groupby
import json
import logging
import os
from pathlib import Path
import sqlite3
import time

from feedbax.contracts.refusal import (
    AdmittedByEarlierRelease, Refusal, Refused, RunRecordNewer, RunRecordUnconvertible, RunRecordUnconverted,
)
from feedbax.host import frames, logs
from feedbax.host.protocol import EVALUATE_ENTRYPOINT, LIGHT_ENTRYPOINT, MANAGED_ENTRYPOINTS, TRAINING_ENTRYPOINT
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider, store_key


_log = logging.getLogger("feedbax.host")


def _statements(script: str) -> Iterator[str]:
    """The statements of `script`, each ending at the end of a line, so they run in the caller's transaction where
    `executescript` would commit it."""
    statement = ""
    for line in script.splitlines(keepends=True):
        statement += line
        if sqlite3.complete_statement(statement):
            yield statement
            statement = ""
    if statement.strip():
        raise ValueError(f"Incomplete SQL statement: {statement.strip()[:80]}")


def run_script(db: sqlite3.Connection, script: str) -> None:
    for statement in _statements(script):
        db.execute(statement)


_LIVE = "('queued','assigned','running','stopping')"
_TERMINAL = "('succeeded','reused','stopped','failed','interrupted','blocked','not_chosen')"

_BEFORE_LADDER = """
CREATE TABLE IF NOT EXISTS jobs (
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
    stdout_offset INTEGER NOT NULL DEFAULT 0,
    stderr_offset INTEGER NOT NULL DEFAULT 0,
    unsatisfied_edges INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS jobs_by_state ON jobs(state, slot, seq);
CREATE INDEX IF NOT EXISTS jobs_by_continues ON jobs(continues, seq);
CREATE INDEX IF NOT EXISTS jobs_by_request ON jobs(request, seq);
CREATE INDEX IF NOT EXISTS jobs_by_run_key ON jobs(json_extract(data, '$.run_key'));
CREATE TABLE IF NOT EXISTS edges (
    job TEXT NOT NULL REFERENCES jobs(id),
    parent TEXT NOT NULL,
    publication TEXT NOT NULL,
    satisfied INTEGER NOT NULL DEFAULT 0,
    authenticated_completion INTEGER NOT NULL DEFAULT 0,
    binding TEXT,
    PRIMARY KEY (job, parent, publication)
);
CREATE INDEX IF NOT EXISTS edges_by_parent ON edges(parent, publication);
CREATE TABLE IF NOT EXISTS publications (
    job TEXT NOT NULL REFERENCES jobs(id),
    key TEXT NOT NULL,
    PRIMARY KEY (job, key)
);
CREATE TABLE IF NOT EXISTS events (
    cursor INTEGER PRIMARY KEY AUTOINCREMENT,
    job TEXT NOT NULL REFERENCES jobs(id),
    project TEXT NOT NULL,
    kind TEXT NOT NULL,
    data TEXT NOT NULL,
    time REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS project_event_cursor ON events(project, cursor);
CREATE INDEX IF NOT EXISTS job_event_kind ON events(job, kind, cursor);
CREATE TABLE IF NOT EXISTS submissions (
    id TEXT PRIMARY KEY, token TEXT NOT NULL UNIQUE, response TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS records (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS policy (
    slot TEXT PRIMARY KEY,
    capacity INTEGER NOT NULL CHECK (capacity > 0)
);
INSERT OR IGNORE INTO policy VALUES ('compute', 4), ('light', 1);
CREATE TABLE IF NOT EXISTS memory_limit (
    singleton INTEGER PRIMARY KEY CHECK (singleton=1),
    bytes INTEGER NOT NULL CHECK (bytes > 0)
);
CREATE TABLE IF NOT EXISTS memory_claims (
    asked INTEGER PRIMARY KEY AUTOINCREMENT,
    job TEXT NOT NULL UNIQUE REFERENCES jobs(id),
    delivery INTEGER NOT NULL,
    claim INTEGER NOT NULL,
    need INTEGER NOT NULL,
    least INTEGER NOT NULL,
    device_limit INTEGER,
    granted INTEGER
);
CREATE TABLE IF NOT EXISTS live_evaluations (
    evaluation TEXT NOT NULL REFERENCES jobs(id),
    producer TEXT NOT NULL REFERENCES jobs(id),
    delivery INTEGER NOT NULL,
    PRIMARY KEY (evaluation, producer, delivery),
    UNIQUE (producer, delivery)
);
CREATE TABLE IF NOT EXISTS deferred_reuses (
    job TEXT PRIMARY KEY REFERENCES jobs(id),
    attempt TEXT NOT NULL REFERENCES jobs(id),
    receipt TEXT NOT NULL,
    policy TEXT NOT NULL CHECK (policy IN ('selected','automatic','prerequisite','unconfirmed')),
    threshold_seconds REAL NOT NULL CHECK (threshold_seconds >= 0),
    roots TEXT NOT NULL,
    confirmed INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS held_outputs (
    store_id TEXT NOT NULL,
    request TEXT NOT NULL,
    job TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size INTEGER NOT NULL,
    PRIMARY KEY (store_id, request)
);
CREATE INDEX IF NOT EXISTS held_outputs_by_digest ON held_outputs(sha256);
CREATE TABLE IF NOT EXISTS viewer_holds (
    store_id TEXT NOT NULL,
    request TEXT NOT NULL,
    renewed REAL NOT NULL,
    PRIMARY KEY (store_id, request)
);
CREATE TABLE IF NOT EXISTS session_stream (
    singleton INTEGER PRIMARY KEY CHECK (singleton=1), session_id TEXT NOT NULL, id TEXT NOT NULL
);
"""
"""The tables a release before the ladder created at every open, and the venue's stream table, which it created
on a venue Host only."""


def _columns(db: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in db.execute(f"PRAGMA table_info({table})")}


def _has_table(db: sqlite3.Connection, name: str) -> bool:
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def _dump(value) -> str:
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def _store_id(launch: dict) -> str | None:
    """The id the Store a managed launch writes to states, read through the job's record: a Store this reaches is not
    given an id, and one that has none or is at another format gives none."""
    if launch["warm_entrypoint"] not in MANAGED_ENTRYPOINTS and launch["payload"].get("canonical_request") is None:
        return None
    root = launch["payload"].get("manifest_root")
    if not isinstance(root, str) or not Path(root).is_absolute():
        raise ValueError("Managed jobs require an explicit Store.")
    return ImmutableArtifactBlobProvider(root, recorded=True).read_stored_id()


def _job_keys(db: sqlite3.Connection) -> None:
    if "store_id" in _columns(db, "jobs"):
        return
    db.execute("ALTER TABLE jobs ADD COLUMN store_id TEXT")
    db.execute("ALTER TABLE jobs ADD COLUMN preexisting_collision INTEGER NOT NULL DEFAULT 0")
    seen = set()
    for job, request, launch in db.execute(f"SELECT id, request, launch FROM jobs WHERE state IN {_LIVE} ORDER BY seq").fetchall():
        try:
            store_id = _store_id(json.loads(launch))
        except (OSError, ValueError):
            # The bound location can be missing or damaged after an upgrade.
            continue
        if store_id is None:
            continue
        db.execute(
            "UPDATE jobs SET store_id=?, preexisting_collision=? WHERE id=?", (store_id, (store_id, request) in seen, job),
        )
        seen.add((store_id, request))
    db.execute("DROP INDEX IF EXISTS one_live_job")


def _train_entries(db: sqlite3.Connection) -> None:
    if "train_entry" in _columns(db, "jobs"):
        return
    db.execute("ALTER TABLE jobs ADD COLUMN train_entry TEXT")
    db.execute("ALTER TABLE jobs ADD COLUMN train_entry_error TEXT")
    db.execute(
        """UPDATE jobs SET train_entry=json_extract(outcome, '$.store_job_entry')
           WHERE json_type(outcome, '$.store_job_entry') IS NOT NULL"""
    )


def _progress(db: sqlite3.Connection) -> None:
    """Rewrite a Train's progress recorded as updates done out of a total as the one progress record."""
    def old(column: str) -> str:
        return f"json_type({column}, '$.completed_updates') IS NOT NULL AND json_type({column}, '$.fraction') IS NULL"

    def rewritten(column: str) -> str:
        done, total = f"json_extract({column}, '$.completed_updates')", f"json_extract({column}, '$.total_updates')"
        return f"""json_set(json_remove({column}, '$.completed_updates', '$.total_updates'),
            '$.fraction', CASE WHEN {total} > 0 THEN min(1.0, 1.0 * {done} / {total}) ELSE 0.0 END,
            '$.completed', {done}, '$.total', {total})"""

    if db.execute(f"SELECT 1 FROM jobs WHERE {old('progress')} LIMIT 1").fetchone() is None:
        return
    db.execute(f"UPDATE jobs SET progress={rewritten('progress')} WHERE {old('progress')}")
    db.execute(f"UPDATE events SET data={rewritten('data')} WHERE kind='progress' AND {old('data')}")


def _deferred_reuses(db: sqlite3.Connection) -> None:
    """Rebuild a reservation table of an earlier form, keeping its reservations with the source roots of their
    projections, and drop the projections."""
    columns = _columns(db, "deferred_reuses")
    if "roots" in columns:
        return
    threshold = "threshold_seconds" if "threshold_seconds" in columns else "quick_seconds"
    confirmed = "d.confirmed" if "confirmed" in columns else "0"
    run_script(db, f"""
ALTER TABLE deferred_reuses RENAME TO deferred_reuses_before;
DROP INDEX IF EXISTS reuse_projection;
CREATE TABLE deferred_reuses (
    job TEXT PRIMARY KEY REFERENCES jobs(id),
    attempt TEXT NOT NULL REFERENCES jobs(id),
    receipt TEXT NOT NULL,
    policy TEXT NOT NULL CHECK (policy IN ('selected','automatic','prerequisite','unconfirmed')),
    threshold_seconds REAL NOT NULL CHECK (threshold_seconds >= 0),
    roots TEXT NOT NULL,
    confirmed INTEGER NOT NULL DEFAULT 0
);
INSERT INTO deferred_reuses(job, attempt, receipt, policy, threshold_seconds, roots, confirmed)
SELECT d.job, d.attempt, d.receipt, CASE d.policy WHEN 'unconfirmed_train' THEN 'unconfirmed' ELSE d.policy END,
d.{threshold}, COALESCE(json_extract(p.observation, '$.roots'), '{{}}'), {confirmed}
FROM deferred_reuses_before d LEFT JOIN deferred_projections p ON p.id=d.projection;
DROP TABLE deferred_reuses_before;
DROP TABLE deferred_projections;
""")


def _submissions(db: sqlite3.Connection) -> Iterator[dict]:
    for (response,) in db.execute("SELECT response FROM submissions ORDER BY rowid").fetchall():
        yield json.loads(response)


def _attempt_addresses(db: sqlite3.Connection) -> None:
    """Fill the address record from the submissions recorded before it: the jobs a submission gave each authored
    address, when the job belongs to its project and Store and was made for the run's request."""
    if _has_table(db, "attempt_addresses"):
        return
    db.execute("""CREATE TABLE attempt_addresses (
        project TEXT NOT NULL, root TEXT NOT NULL, address TEXT NOT NULL, job TEXT NOT NULL REFERENCES jobs(id),
        PRIMARY KEY (project, root, address, job)
    ) WITHOUT ROWID""")
    for response in _submissions(db):
        record = response["record"]
        project, root = record.get("project"), (record.get("command") or {}).get("store")
        if project is None or root is None:
            continue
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
        if candidates:
            db.execute(
                """INSERT OR IGNORE INTO attempt_addresses(project, root, address, job)
                   SELECT ?, ?, json_extract(c.value, '$[0]'), j.id
                   FROM json_each(?) c JOIN jobs j ON j.id = json_extract(c.value, '$[1]')
                   WHERE j.project=? AND j.request = json_extract(c.value, '$[2]') AND json_extract(j.data, '$.manifest_root')=?""",
                (project, root, _dump(candidates), project, root),
            )


def _address_requests(db: sqlite3.Connection) -> None:
    """Fill the record of each address's current request, and the actor of each job admitted before jobs carried one,
    from the submissions recorded before it, in the order they were accepted."""
    if _has_table(db, "address_requests"):
        return
    db.execute("""CREATE TABLE address_requests (
        project TEXT NOT NULL, root TEXT NOT NULL, address TEXT NOT NULL, request TEXT NOT NULL,
        PRIMARY KEY (project, root, address)
    ) WITHOUT ROWID""")
    for response in _submissions(db):
        record = response["record"]
        project, root = record.get("project"), (record.get("command") or {}).get("store")
        if project is not None and root is not None and (runs := record.get("runs")):
            db.execute(
                """INSERT INTO address_requests(project, root, address, request)
                   SELECT ?, ?, key, json_extract(value, '$.request_id') FROM json_each(?)
                   WHERE json_extract(value, '$.request_id') IS NOT NULL
                   ON CONFLICT(project, root, address) DO UPDATE SET request=excluded.request""",
                (project, root, _dump(runs)),
            )
        if (actor := record.get("actor")) is not None:
            db.executemany(
                "UPDATE jobs SET data=json_set(data, '$.actor', json(?)) WHERE id=?",
                (
                    (_dump(actor), item["job_id"]) for item in response.get("items", ())
                    if item.get("disposition") == "admitted" and item.get("job_id") is not None
                ),
            )


def _completion_edges(db: sqlite3.Connection) -> None:
    if "authenticated_completion" not in _columns(db, "edges"):
        db.execute("ALTER TABLE edges ADD COLUMN authenticated_completion INTEGER NOT NULL DEFAULT 0")
        db.execute("ALTER TABLE edges ADD COLUMN binding TEXT")


_DEPENDENCY_ENDED = {
    "outcome": "blocked",
    "error": {"code": "dependency_ended"},
}


def _unsatisfied_edges(db: sqlite3.Connection, now: float) -> None:
    """Count each job's unsatisfied edges, and block the queued jobs whose prerequisite ended before the count was
    kept, then the jobs waiting on those."""
    if "unsatisfied_edges" in _columns(db, "jobs"):
        return
    db.execute("ALTER TABLE jobs ADD COLUMN unsatisfied_edges INTEGER NOT NULL DEFAULT 0")
    db.execute(
        """UPDATE jobs SET unsatisfied_edges=(SELECT count(*) FROM edges WHERE job=jobs.id AND NOT satisfied)
           WHERE id IN (SELECT job FROM edges WHERE NOT satisfied)"""
    )
    pending = [
        (parent, False) for (parent,) in db.execute(
            f"""SELECT DISTINCT e.parent FROM edges e JOIN jobs p ON p.id=e.parent JOIN jobs c ON c.id=e.job
                WHERE NOT e.satisfied AND NOT e.authenticated_completion AND p.state IN {_TERMINAL} AND c.state='queued'"""
        ).fetchall()
    ]
    while pending:
        parent, through_completions = pending.pop()
        waiting = db.execute(
            f"""SELECT DISTINCT jobs.id, jobs.project FROM edges JOIN jobs ON jobs.id=edges.job
                WHERE edges.parent=? AND NOT edges.satisfied AND jobs.state='queued'
                {"" if through_completions else "AND NOT edges.authenticated_completion"}""",
            (parent,),
        ).fetchall()
        for job, project in waiting:
            if db.execute(
                "UPDATE jobs SET state='blocked', outcome=? WHERE id=? AND outcome IS NULL", (_dump(_DEPENDENCY_ENDED), job),
            ).rowcount:
                db.execute("DELETE FROM deferred_reuses WHERE job=?", (job,))
                db.execute(
                    "INSERT INTO events(job, project, kind, data, time) VALUES (?,?,'terminal',?,?)",
                    (job, project, _dump(_DEPENDENCY_ENDED), now),
                )
                pending.append((job, True))


_STEP_1_INDEXES = f"""
CREATE UNIQUE INDEX IF NOT EXISTS one_live_job_by_store ON jobs(store_id, request)
WHERE state IN {_LIVE} AND store_id IS NOT NULL AND NOT preexisting_collision;
CREATE UNIQUE INDEX IF NOT EXISTS one_live_job_by_project ON jobs(project, request)
WHERE state IN {_LIVE} AND store_id IS NULL;
CREATE INDEX IF NOT EXISTS jobs_by_store ON jobs(store_id, request, state, seq);
CREATE INDEX IF NOT EXISTS jobs_ready ON jobs(slot, seq) WHERE state='queued' AND unsatisfied_edges=0;
CREATE TRIGGER IF NOT EXISTS edge_added AFTER INSERT ON edges WHEN NOT NEW.satisfied BEGIN
    UPDATE jobs SET unsatisfied_edges=unsatisfied_edges+1 WHERE id=NEW.job;
END;
CREATE TRIGGER IF NOT EXISTS edge_satisfied AFTER UPDATE OF satisfied ON edges WHEN NEW.satisfied<>OLD.satisfied BEGIN
    UPDATE jobs SET unsatisfied_edges=unsatisfied_edges + CASE WHEN NEW.satisfied THEN -1 ELSE 1 END WHERE id=NEW.job;
END;
"""


def _step_1(db: sqlite3.Connection) -> None:
    """Carry a database of any release before the ladder: the tables it may lack, then each of its upgrades, which
    that release checked for at every open."""
    run_script(db, _BEFORE_LADDER)
    _job_keys(db)
    _train_entries(db)
    _progress(db)
    _deferred_reuses(db)
    _attempt_addresses(db)
    _address_requests(db)
    _completion_edges(db)
    _unsatisfied_edges(db, time.time())
    run_script(db, _STEP_1_INDEXES)


def _step_2(db: sqlite3.Connection) -> None:
    """Keep when each job was submitted and ended as columns, filled with what `Store.jobs` computed from the job's
    events: its first `queued` event, else the venue's time on a collected attempt's terminal event, else that
    event's time; and, for an ended job, its terminal event's time or the venue's, for an attempt with no `queued`
    event."""
    run_script(db, """
ALTER TABLE jobs ADD COLUMN submitted_at_ms INTEGER;
ALTER TABLE jobs ADD COLUMN ended_at_ms INTEGER;
CREATE INDEX IF NOT EXISTS jobs_by_end ON jobs(ended_at_ms);
""")
    db.execute(f"""
        UPDATE jobs SET submitted_at_ms=x.submitted, ended_at_ms=x.ended FROM (
            SELECT jobs.id AS id,
                   coalesce(
                       CAST(queued.time * 1000 AS INTEGER),
                       json_extract(terminal.data, '$.venue_times.submitted_at_ms'),
                       CAST(terminal.time * 1000 AS INTEGER)
                   ) AS submitted,
                   coalesce(
                       CASE WHEN queued.cursor IS NULL
                           THEN json_extract(terminal.data, '$.venue_times.ended_at_ms') END,
                       CAST(terminal.time * 1000 AS INTEGER)
                   ) AS ended
            FROM jobs
            LEFT JOIN events queued ON queued.cursor = (
                SELECT cursor FROM events WHERE job=jobs.id AND kind='queued' ORDER BY cursor LIMIT 1
            )
            LEFT JOIN events terminal ON jobs.state IN {_TERMINAL} AND terminal.cursor = (
                SELECT cursor FROM events WHERE job=jobs.id
                AND kind=CASE WHEN jobs.state='reused' THEN 'reused' ELSE 'terminal' END
                ORDER BY cursor LIMIT 1
            )
        ) AS x WHERE jobs.id=x.id
    """)


_FACTS = """
ALTER TABLE jobs ADD COLUMN binding_sha256 TEXT;
UPDATE jobs SET binding_sha256=(
    SELECT json_extract(data, '$.binding_sha256') FROM events WHERE job=jobs.id AND kind='binding' ORDER BY cursor LIMIT 1
);
ALTER TABLE publications RENAME TO publications_before;
CREATE TABLE publications (
    job TEXT NOT NULL REFERENCES jobs(id),
    key TEXT NOT NULL,
    cursor INTEGER NOT NULL,
    data TEXT NOT NULL,
    PRIMARY KEY (job, key)
);
INSERT INTO publications(job, key, cursor, data)
SELECT p.job, p.key, e.cursor, e.data FROM publications_before p LEFT JOIN events e ON e.cursor=(
    SELECT min(cursor) FROM events WHERE job=p.job AND kind='publication' AND json_extract(data, '$.key')=p.key
);
DROP TABLE publications_before;
CREATE TABLE evaluation_points (
    evaluation TEXT NOT NULL REFERENCES jobs(id),
    publication_cursor INTEGER NOT NULL,
    data TEXT NOT NULL,
    PRIMARY KEY (evaluation, publication_cursor)
);
INSERT INTO evaluation_points(evaluation, publication_cursor, data)
SELECT job, json_extract(data, '$.publication_cursor'), json_remove(data, '$.publication_cursor')
FROM events WHERE kind='evaluation_point';
CREATE TABLE completion_rejections (
    job TEXT NOT NULL REFERENCES jobs(id),
    anchor TEXT NOT NULL,
    candidate TEXT NOT NULL,
    stage TEXT NOT NULL,
    error TEXT NOT NULL,
    PRIMARY KEY (job, anchor, candidate, stage)
);
INSERT OR IGNORE INTO completion_rejections(job, anchor, candidate, stage, error)
SELECT job, json_extract(data, '$.dependency_job_id'), json_extract(data, '$.candidate_job_id'),
json_extract(data, '$.stage'), json_extract(data, '$.error.message')
FROM events WHERE kind='dependency_rejected';
DELETE FROM events WHERE kind='dependency_rejected';
"""


def _step_3(db: sqlite3.Connection) -> None:
    """Hold each publication's data, each Train's binding digest, each live Evaluate point and each rejected completion
    candidate where its readers take it, in place of the events they were found among. A publication's data is its first
    event's, which the Host recorded only before the job ended."""
    run_script(db, _FACTS)


_STEP_4 = """
CREATE TABLE session_stream_before AS SELECT * FROM session_stream;
DROP TABLE session_stream;
CREATE TABLE session_stream (
    singleton INTEGER PRIMARY KEY CHECK (singleton=1), session_id TEXT, id TEXT NOT NULL
);
INSERT INTO session_stream SELECT singleton, session_id, id FROM session_stream_before;
DROP TABLE session_stream_before;
INSERT OR IGNORE INTO session_stream VALUES (1, NULL, lower(hex(randomblob(16))));
"""


def _step_4(db: sqlite3.Connection) -> None:
    """Give every database a stream id, the instance of its event cursors; a venue's database already has one,
    bound to its session."""
    run_script(db, _STEP_4)


def _folder(db: sqlite3.Connection) -> Path:
    """The Host's folder: the one that holds the database open on `db`."""
    (database,) = [row[2] for row in db.execute("PRAGMA database_list") if row[1] == "main"]
    return Path(database).parent


def _step_5(db: sqlite3.Connection) -> None:
    """Keep each job's last frame as its file in the Host's frames folder, and reduce every `frame` event to its
    notice. The earlier frames, which nothing showed, are dropped."""
    directory = _folder(db) / frames.DIRECTORY
    directory.mkdir(mode=0o700, exist_ok=True)
    kept = 0
    for job, data in db.execute(
        "SELECT job, data FROM events WHERE cursor IN (SELECT max(cursor) FROM events WHERE kind='frame' GROUP BY job)"
    ):
        frame = json.loads(data)
        frames.write(frames.path(directory, job), frame["completed_updates"], frame["trajectory"])
        kept += 1
    reduced = db.execute(
        """UPDATE events SET data=json_object('completed_updates', json_extract(data, '$.completed_updates'))
           WHERE kind='frame'"""
    ).rowcount
    _log.info("Host database: kept %d frames as files and dropped %d earlier ones.", kept, reduced - kept)


def _publish(file: Path, data: bytes) -> None:
    temp = file.parent / f".{file.name}.ladder"
    with temp.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, file)


def _step_6(db: sqlite3.Connection) -> None:
    """Keep each job's log as the log file of its latest delivery: the lines of its `log` events in order, the Host's
    included, which is the text the run inspector showed. Delete the `log` events, the per-stream output files of
    ended jobs, and the offsets the Host tailed them by."""
    deliveries = _folder(db) / logs.DELIVERIES
    kept = 0
    rows = db.execute(
        """SELECT e.job, j.delivery, json_extract(e.data, '$.line') FROM events e JOIN jobs j ON j.id=e.job
           WHERE e.kind='log' ORDER BY e.job, e.cursor"""
    )
    for (job, delivery), lines in groupby(rows, key=lambda row: (row[0], row[1])):
        directory = deliveries / job / str(delivery)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        _publish(directory / logs.FILE, "".join(f"{line}\n" for _, _, line in lines).encode())
        kept += 1
    deleted = db.execute("DELETE FROM events WHERE kind='log'").rowcount
    for (job,) in db.execute(f"SELECT id FROM jobs WHERE state IN {_TERMINAL}"):
        for output in (*(deliveries / job).glob("*/stdout"), *(deliveries / job).glob("*/stderr")):
            output.unlink()
    db.execute("ALTER TABLE jobs DROP COLUMN stdout_offset")
    db.execute("ALTER TABLE jobs DROP COLUMN stderr_offset")
    _log.info("Host database: kept the logs of %d jobs as files and deleted %d log events.", kept, deleted)


_STEP_7 = """
UPDATE events SET data=json_object('key', json_extract(data, '$.key')) WHERE kind='publication';
UPDATE events SET data=json_object('outcome', json_extract(data, '$.outcome')) WHERE kind IN ('terminal', 'reused');
UPDATE events SET data='{}' WHERE kind IN ('kept', 'binding', 'evaluation_placement', 'evaluation_point');
DROP INDEX IF EXISTS job_event_kind;
CREATE INDEX IF NOT EXISTS job_event_cursor ON events(job, cursor);
"""


def _step_7(db: sqlite3.Connection) -> None:
    """Reduce the events whose data a table, a column or the job's outcome holds to their notices, swap the index of
    an event's kind for one of its cursor, and delete the event files of ended jobs, which the Host read when they
    ran."""
    reduced = db.execute(
        """SELECT count(*) FROM events WHERE kind IN
           ('publication', 'terminal', 'reused', 'kept', 'binding', 'evaluation_placement', 'evaluation_point')"""
    ).fetchone()[0]
    run_script(db, _STEP_7)
    deliveries = _folder(db) / logs.DELIVERIES
    deleted = 0
    for (job,) in db.execute(f"SELECT id FROM jobs WHERE state IN {_TERMINAL}"):
        for events in (deliveries / job).glob("*/events.jsonl"):
            events.unlink()
            deleted += 1
    _log.info("Host database: reduced %d events to notices and deleted %d event files.", reduced, deleted)


def end_jobs(db: sqlite3.Connection, ended: list[tuple[str, str]], refusal: Refusal) -> int:
    """End each live job of `ended`, failed with `refusal`, without signalling its worker; then block the queued jobs
    that waited on it, as the Host does when a job ends; the number blocked."""
    outcome = _dump({"outcome": "failed", "error": refusal.model_dump(mode="json")})
    now = time.time()
    pending = []
    for job, project in ended:
        db.execute(
            "UPDATE jobs SET state='failed', outcome=?, ended_at_ms=? WHERE id=?", (outcome, int(now * 1000), job),
        )
        db.execute("DELETE FROM deferred_reuses WHERE job=?", (job,))
        db.execute(
            "INSERT INTO events(job, project, kind, data, time) VALUES (?,?,'terminal',?,?)",
            (job, project, _dump({"outcome": "failed"}), now),
        )
        pending.append((job, False))
    blocked = 0
    while pending:
        parent, through_completions = pending.pop()
        waiting = db.execute(
            f"""SELECT DISTINCT jobs.id, jobs.project FROM edges JOIN jobs ON jobs.id=edges.job
                WHERE edges.parent=? AND NOT edges.satisfied AND jobs.state='queued'
                {"" if through_completions else "AND NOT edges.authenticated_completion"}""",
            (parent,),
        ).fetchall()
        for job, project in waiting:
            if db.execute(
                "UPDATE jobs SET state='blocked', outcome=?, ended_at_ms=? WHERE id=? AND outcome IS NULL",
                (_dump(_DEPENDENCY_ENDED), int(now * 1000), job),
            ).rowcount:
                db.execute("DELETE FROM deferred_reuses WHERE job=?", (job,))
                db.execute(
                    "INSERT INTO events(job, project, kind, data, time) VALUES (?,?,'terminal',?,?)",
                    (job, project, _dump({"outcome": "blocked"}), now),
                )
                blocked += 1
                pending.append((job, True))
    return blocked


def _step_8(db: sqlite3.Connection) -> None:
    """End each Train still queued under the launch an earlier release wrote, which carried a copy of the request's
    spec and named its readers' updates `checkpoint_catalog`, with an outcome that says to run it again; then block
    the queued jobs that waited on it, as the Host does when a job ends."""
    ended = db.execute(
        """SELECT id, project FROM jobs WHERE state='queued' AND json_extract(launch, '$.warm_entrypoint')=?
           AND json_type(launch, '$.payload.spec') IS NOT NULL""",
        (TRAINING_ENTRYPOINT,),
    ).fetchall()
    blocked = end_jobs(db, ended, AdmittedByEarlierRelease())
    _log.info(
        "Host database: ended %d Trains queued by an earlier release and %d jobs that waited on them.", len(ended), blocked,
    )


_STEP_9 = """
CREATE TEMP TABLE mirrors AS SELECT id FROM jobs
WHERE json_extract(data, '$.collected_train') IS 1 OR json_extract(data, '$.collected_evaluate') IS 1;
ALTER TABLE deferred_reuses RENAME TO deferred_reuses_before;
CREATE TABLE deferred_reuses (
    job TEXT PRIMARY KEY REFERENCES jobs(id),
    attempt TEXT NOT NULL,
    receipt TEXT NOT NULL,
    policy TEXT NOT NULL CHECK (policy IN ('selected','automatic','prerequisite','unconfirmed')),
    threshold_seconds REAL NOT NULL CHECK (threshold_seconds >= 0),
    roots TEXT NOT NULL,
    confirmed INTEGER NOT NULL DEFAULT 0
);
INSERT INTO deferred_reuses SELECT * FROM deferred_reuses_before;
DROP TABLE deferred_reuses_before;
CREATE INDEX jobs_by_collected_resume ON jobs(json_extract(launch, '$.payload.collected_resume'))
WHERE json_extract(launch, '$.payload.collected_resume') IS NOT NULL;
"""


def _step_9(db: sqlite3.Connection) -> None:
    """Delete the rows an earlier release made for attempts collected from another Host, which the Store's entries
    and receipts and the venue history stand for now. A live job that reads one, by an edge or a reservation not
    confirmed, ends with an outcome that says to run it again. The rows' events and addresses, the edges and
    reservations of ended jobs that name them, and the `continues` of their continuations, whose launch names the
    collected attempt, go with them; a reused row keeps its reservation, whose attempt is a name and no longer a row's
    key."""
    run_script(db, _STEP_9)
    (count,) = db.execute("SELECT count(*) FROM mirrors").fetchone()
    ended = db.execute(
        f"""SELECT id, project FROM jobs WHERE state IN {_LIVE} AND (
               EXISTS (SELECT 1 FROM edges WHERE edges.job=jobs.id AND edges.parent IN (SELECT id FROM mirrors))
               OR EXISTS (SELECT 1 FROM deferred_reuses r WHERE r.job=jobs.id AND NOT r.confirmed
                          AND r.attempt IN (SELECT id FROM mirrors)))"""
    ).fetchall()
    blocked = end_jobs(db, ended, AdmittedByEarlierRelease())
    db.execute("DELETE FROM edges WHERE parent IN (SELECT id FROM mirrors) OR job IN (SELECT id FROM mirrors)")
    db.execute(
        f"""DELETE FROM deferred_reuses WHERE attempt IN (SELECT id FROM mirrors)
            AND job IN (SELECT id FROM jobs WHERE state IN {_TERMINAL} AND state<>'reused')"""
    )
    db.execute("UPDATE jobs SET continues=NULL WHERE continues IN (SELECT id FROM mirrors)")
    for table in ("events", "attempt_addresses", "publications", "completion_rejections"):
        db.execute(f"DELETE FROM {table} WHERE job IN (SELECT id FROM mirrors)")
    db.execute("DELETE FROM jobs WHERE id IN (SELECT id FROM mirrors)")
    db.execute("DROP TABLE temp.mirrors")
    _log.info(
        "Host database: deleted %d rows of collected attempts, and ended %d jobs that read them and %d that waited.",
        count, len(ended), blocked,
    )


def _step_10(db: sqlite3.Connection) -> None:
    """Record on each Train attempt that started from a predecessor's completion, as earlier releases bound it on
    the attempt's edge, the predecessor's attempt, request and last update, where the Host now records them."""
    updated = db.execute(
        """UPDATE jobs SET data=json_set(data, '$.checkpoint_source', json_object(
               'job_id', json_extract(edges.binding, '$.completion.producer_job_id'),
               'request_id', json_extract(edges.binding, '$.completion.request_id'),
               'completed_updates', json_extract(edges.binding, '$.completion.checkpoint.completed_updates')))
           FROM edges
           WHERE edges.job=jobs.id AND jobs.request LIKE 'train:%' AND edges.authenticated_completion
             AND edges.satisfied AND json_type(edges.binding, '$.completion') IS NOT NULL"""
    ).rowcount
    _log.info("Host database: recorded the predecessor of %d Train attempts.", updated)


def _step_11(db: sqlite3.Connection) -> None:
    """Index jobs by Store and state, from which the jobs of a Store that may still run are read
    (`feedbax.host.bindings`)."""
    db.execute("CREATE INDEX jobs_by_store_state ON jobs(store_id, state)")


_STEP_12 = """
DROP TABLE held_outputs;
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
"""


def _step_12(db: sqlite3.Connection) -> None:
    """Key a held output by its role and name as well as its request, with no rows: the Host's start then removes
    the held objects, and a reader makes an output again when it next reads it. Each Evaluate and light job queued or
    assigned under the launch an earlier release wrote, which said whether its output was kept in place of what it
    produces, ends with an outcome that says to run it again, and the queued jobs that waited on it are blocked."""
    run_script(db, _STEP_12)
    ended = db.execute(
        "SELECT id, project FROM jobs WHERE state IN ('queued', 'assigned') AND json_extract(launch, '$.warm_entrypoint') IN (?, ?)",
        (EVALUATE_ENTRYPOINT, LIGHT_ENTRYPOINT),
    ).fetchall()
    blocked = end_jobs(db, ended, AdmittedByEarlierRelease())
    _log.info(
        "Host database: emptied the held outputs, and ended %d Evaluate and light jobs queued by an earlier release "
        "and %d jobs that waited on them.", len(ended), blocked,
    )


def _step_13(db: sqlite3.Connection) -> None:
    """Key each job by the Store id joined to the path of its launch's Store (`store_key`), so that a copy of a Store
    folder is another Store. A held output or a viewer hold takes the key of the jobs of its Store that made or read
    its request, and is deleted when those name no one path. Opens no Store."""
    derived: dict[tuple[str, str], str] = {}
    keys: dict[str, tuple[str, str]] = {}
    claims: dict[tuple[str, str], set[str]] = {}
    for job, stored, request, root in db.execute(
        "SELECT id, store_id, request, json_extract(launch, '$.payload.manifest_root') FROM jobs WHERE store_id IS NOT NULL"
    ):
        if not isinstance(root, str) or not Path(root).is_absolute():
            raise ValueError(f"Job {job} names a Store but no Store path.")
        if (stored, root) not in derived:
            derived[stored, root] = store_key(stored, root)
        keys[job] = stored, derived[stored, root]
        claims.setdefault((stored, request), set()).add(derived[stored, root])
    for job, request in db.execute(
        """SELECT edges.job, producer.request FROM edges JOIN jobs producer ON producer.id = edges.parent
           UNION SELECT jobs.id, retained.key FROM jobs, json_each(jobs.launch, '$.payload.retained') retained"""
    ):
        if job in keys:
            stored, key = keys[job]
            claims.setdefault((stored, request), set()).add(key)
    counts = {"rekeyed": 0, "deleted": 0}
    for table, maker in (("held_outputs", "job"), ("viewer_holds", "NULL")):
        rekeyed: list[tuple[str, int]] = []
        deleted: list[tuple[int]] = []
        for rowid, stored, request, job in db.execute(f"SELECT rowid, store_id, request, {maker} FROM {table}").fetchall():
            found = set(claims.get((stored, request), ()))
            if job in keys and keys[job][0] == stored:
                found.add(keys[job][1])
            if len(found) == 1:
                rekeyed.append((found.pop(), rowid))
            else:
                deleted.append((rowid,))
        db.executemany(f"UPDATE {table} SET store_id=? WHERE rowid=?", rekeyed)
        db.executemany(f"DELETE FROM {table} WHERE rowid=?", deleted)
        counts["rekeyed"] += len(rekeyed)
        counts["deleted"] += len(deleted)
    db.executemany("UPDATE jobs SET store_id=? WHERE id=?", [(key, job) for job, (_, key) in keys.items()])
    _log.info(
        "Host database: keyed %d jobs by Store and path; re-keyed %d held outputs and viewer holds and deleted %d that "
        "no one Store path claims.", len(keys), counts["rekeyed"], counts["deleted"],
    )


def _step_14(db: sqlite3.Connection) -> None:
    """Give the event stream the place of the Host that made it, empty: the next Host to open the database states its
    own (`Store.settle_place`)."""
    db.execute("ALTER TABLE session_stream ADD COLUMN root TEXT")


_STEP_15 = """
CREATE TABLE job_reads (
    job TEXT NOT NULL REFERENCES jobs(id),
    request TEXT NOT NULL,
    PRIMARY KEY (job, request)
) WITHOUT ROWID;
CREATE INDEX job_reads_by_request ON job_reads(request, job);
"""


def _step_15(db: sqlite3.Connection) -> None:
    """Write the requests each job that may still run reads (`feedbax.host.bindings.record_reads`) into `job_reads`,
    which the held-output release, the order of ready jobs and the readers of a request read in place of the job's
    edges and launch. A job may still run when it is live, or ended without success with no later success of its
    request and was not dismissed. One that cannot run again, is blocked, or has a later attempt reads nothing."""
    from feedbax.contracts.job_inputs import EdgeRow
    from feedbax.host.bindings import job_inputs

    def inputs(job: str, request: str, launch: dict):
        return job_inputs(request, launch, [
            EdgeRow(parent, producer, bool(completion), json.loads(binding) if binding is not None else None)
            for parent, producer, completion, binding in db.execute(
                """SELECT edges.parent, producer.request, edges.authenticated_completion,
                          CASE WHEN edges.satisfied THEN edges.binding END
                   FROM edges JOIN jobs producer ON producer.id = edges.parent WHERE edges.job=? ORDER BY edges.parent""",
                (job,),
            )
        ])

    run_script(db, _STEP_15)
    jobs = db.execute(
        f"""SELECT id, request, launch FROM jobs job WHERE job.state IN {_LIVE} OR (
            job.state IN ('failed', 'stopped', 'interrupted')
            AND NOT EXISTS (
                SELECT 1 FROM jobs later
                WHERE later.store_id = job.store_id AND later.request = job.request AND later.seq > job.seq
            )
            AND NOT EXISTS (SELECT 1 FROM records WHERE key = 'activity/seen/' || job.id)
        )"""
    ).fetchall()
    for job, request, launch in jobs:
        db.executemany(
            "INSERT INTO job_reads(job, request) VALUES (?, ?)",
            [(job, read) for read in sorted(inputs(job, request, json.loads(launch)).named)],
        )
    _log.info("Host database: recorded what %d jobs that may still run read.", len(jobs))


_STEP_16 = """
ALTER TABLE job_reads ADD COLUMN store_id TEXT;
UPDATE job_reads SET store_id = (SELECT store_id FROM jobs WHERE jobs.id = job_reads.job);
CREATE INDEX job_reads_by_store ON job_reads(store_id, job);
ALTER TABLE jobs ADD COLUMN resumable INTEGER GENERATED ALWAYS AS (
    state IN ('stopped', 'failed', 'interrupted') AND (checkpoint IS NOT NULL OR (state = 'stopped' AND delivery = 0))
) VIRTUAL;
"""


def _step_16(db: sqlite3.Connection) -> None:
    """Key `job_reads` by Store, so that the jobs that hold a Store's inputs are read without its history, and state
    once, as the column `resumable`, that an ended Train attempt may be resumed."""
    run_script(db, _STEP_16)


_STEP_17 = """
ALTER TABLE jobs ADD COLUMN before_conversion INTEGER NOT NULL DEFAULT 0;
CREATE TABLE conversions (store_id TEXT PRIMARY KEY, record TEXT NOT NULL);
"""


def _step_17(db: sqlite3.Connection) -> None:
    """Mark a row from before its Store's conversion of request ids, and keep the record the Host settled for each
    Store (`feedbax.host.conversions`): empty, so the Host settles each converted Store again."""
    run_script(db, _STEP_17)


def _step_18(db: sqlite3.Connection) -> None:
    """Empty the records the Host settled (`feedbax.host.conversions`), so that each converted Store settles again by
    when its rows were submitted, which also marks its stopped and failed rows whose requests the record does not
    list."""
    db.execute("DELETE FROM conversions")


_STEP_19_BEFORE_CONVERSION = """
CREATE TEMP TABLE converted AS SELECT id FROM jobs WHERE before_conversion;
DELETE FROM events WHERE job IN (SELECT id FROM temp.converted);
DELETE FROM edges WHERE job IN (SELECT id FROM temp.converted);
DELETE FROM publications WHERE job IN (SELECT id FROM temp.converted);
DELETE FROM job_reads WHERE job IN (SELECT id FROM temp.converted);
DELETE FROM attempt_addresses WHERE job IN (SELECT id FROM temp.converted);
DELETE FROM memory_claims WHERE job IN (SELECT id FROM temp.converted);
DELETE FROM deferred_reuses WHERE job IN (SELECT id FROM temp.converted);
DELETE FROM live_evaluations WHERE evaluation IN (SELECT id FROM temp.converted) OR producer IN (SELECT id FROM temp.converted);
DELETE FROM evaluation_points WHERE evaluation IN (SELECT id FROM temp.converted);
DELETE FROM held_outputs WHERE job IN (SELECT id FROM temp.converted);
DELETE FROM records WHERE key IN (SELECT 'activity/seen/' || id FROM temp.converted);
UPDATE jobs SET continues=NULL WHERE continues IN (SELECT id FROM temp.converted);
DELETE FROM jobs WHERE id IN (SELECT id FROM temp.converted);
DROP TABLE temp.converted;
DROP TABLE completion_rejections;
"""

JOB_REQUESTS = f"""
CREATE TABLE job_requests (
    job TEXT NOT NULL REFERENCES jobs(id),
    request TEXT NOT NULL,
    custody TEXT NOT NULL CHECK (custody IN ('kept','held','drawn')),
    attempt TEXT NOT NULL UNIQUE,
    outcome TEXT,
    open INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (job, request)
) WITHOUT ROWID;
CREATE INDEX job_requests_by_request ON job_requests(request, job);
CREATE INDEX job_requests_open ON job_requests(request, job) WHERE open;
CREATE TRIGGER job_request_opened AFTER INSERT ON job_requests BEGIN
    UPDATE job_requests SET open = (SELECT state IN {_LIVE} FROM jobs WHERE id = NEW.job)
        OR EXISTS (SELECT 1 FROM job_reads WHERE job = NEW.job)
    WHERE job = NEW.job AND request = NEW.request;
END;
CREATE TRIGGER job_requests_ended AFTER UPDATE OF state ON jobs
WHEN (OLD.state IN {_LIVE}) <> (NEW.state IN {_LIVE}) BEGIN
    UPDATE job_requests SET open = NEW.state IN {_LIVE} OR EXISTS (SELECT 1 FROM job_reads WHERE job = NEW.id)
    WHERE job = NEW.id;
END;
CREATE TRIGGER job_requests_reading AFTER INSERT ON job_reads BEGIN
    UPDATE job_requests SET open = 1 WHERE job = NEW.job AND NOT open;
END;
CREATE TRIGGER job_requests_read AFTER DELETE ON job_reads
WHEN NOT EXISTS (SELECT 1 FROM job_reads WHERE job = OLD.job)
    AND (SELECT state NOT IN {_LIVE} FROM jobs WHERE id = OLD.job) BEGIN
    UPDATE job_requests SET open = 0 WHERE job = OLD.job AND open;
END;
CREATE TRIGGER one_live_job_by_request BEFORE INSERT ON job_requests WHEN EXISTS (
    SELECT 1 FROM jobs new, job_requests other INDEXED BY job_requests_open CROSS JOIN jobs live ON live.id = other.job
    WHERE other.request = NEW.request AND other.open AND new.id = NEW.job AND live.id <> new.id AND live.state IN {_LIVE} AND CASE
        WHEN new.store_id IS NOT NULL THEN live.store_id = new.store_id
            AND NOT live.preexisting_collision AND NOT new.preexisting_collision
        ELSE live.store_id IS NULL AND live.project = new.project
    END
) BEGIN
    SELECT RAISE(ABORT, 'A live job already answers this request.');
END;
"""
"""What a job answers: one row per request, with how the job keeps its outputs (`custody`: in the Store, held by the
Host, or drawn), the `attempt` the Store knows its answer by (the job's id when it answers one request, else minted at
admission) and, once the job has ended, that request's own outcome; a request with none reads as its job's. A request
has at most one live job in its Store, or in its project when it has no Store. A row is `open` while its job may still
run or still reads what it read (`job_reads`), which the triggers keep: the jobs of a request found through
`job_requests_open` are its live ones and the newest that ended without success, however many attempts it had."""

EDGES = """
CREATE TABLE edges (
    job TEXT NOT NULL REFERENCES jobs(id),
    parent TEXT NOT NULL,
    request TEXT NOT NULL,
    publication TEXT NOT NULL,
    satisfied INTEGER NOT NULL DEFAULT 0,
    authenticated_completion INTEGER NOT NULL DEFAULT 0,
    binding TEXT,
    PRIMARY KEY (job, parent, request, publication)
);
CREATE INDEX edges_by_parent ON edges(parent, publication);
CREATE INDEX edges_waiting_completion ON edges(request) WHERE authenticated_completion AND NOT satisfied;
CREATE TRIGGER edge_added AFTER INSERT ON edges WHEN NOT NEW.satisfied BEGIN
    UPDATE jobs SET unsatisfied_edges=unsatisfied_edges+1 WHERE id=NEW.job;
END;
CREATE TRIGGER edge_satisfied AFTER UPDATE OF satisfied ON edges WHEN NEW.satisfied<>OLD.satisfied BEGIN
    UPDATE jobs SET unsatisfied_edges=unsatisfied_edges + CASE WHEN NEW.satisfied THEN -1 ELSE 1 END WHERE id=NEW.job;
END;
"""
"""What a job waits for: the request `request` of the job `parent`, ended with its answer when `publication` is empty
and published as `publication` otherwise. `jobs.unsatisfied_edges` counts a job's unsatisfied edges."""

_STEP_19_JOB_REQUESTS = f"""
{JOB_REQUESTS}
INSERT INTO job_requests(job, request, custody, attempt, outcome)
SELECT id, request, 'kept', id, CASE WHEN json_type(outcome, '$.store_success') IS NOT NULL THEN json_object(
    'receipt', json_extract(outcome, '$.store_success'),
    'differs', json_extract(outcome, '$.differs')
) END FROM jobs;
UPDATE job_requests SET outcome = json_remove(outcome, '$.differs') WHERE json_type(outcome, '$.differs') = 'null';
UPDATE jobs SET outcome = json_remove(outcome, '$.store_success', '$.differs', '$.receipt')
WHERE json_type(outcome, '$.store_success') IS NOT NULL OR json_type(outcome, '$.differs') IS NOT NULL
    OR json_type(outcome, '$.receipt') IS NOT NULL;
UPDATE jobs SET outcome = CASE WHEN EXISTS (
    SELECT 1 FROM jobs parent WHERE parent.id = json_extract(jobs.outcome, '$.error.prerequisite')
) THEN json_set(outcome, '$.error.prerequisite', (
    SELECT parent.request FROM jobs parent WHERE parent.id = json_extract(jobs.outcome, '$.error.prerequisite')
)) ELSE json_remove(outcome, '$.error.prerequisite') END
WHERE json_extract(outcome, '$.error.code') = 'dependency_ended' AND json_type(outcome, '$.error.prerequisite') = 'text';
CREATE TEMP TABLE edges_18 AS SELECT edges.*, parent.request FROM edges JOIN jobs parent ON parent.id = edges.parent;
DROP TABLE edges;
{EDGES}
UPDATE jobs SET unsatisfied_edges = 0;
INSERT INTO edges(job, parent, request, publication, satisfied, authenticated_completion, binding)
SELECT job, parent, request, publication, satisfied, authenticated_completion, binding FROM temp.edges_18;
DROP TABLE temp.edges_18;
DROP INDEX jobs_by_request;
DROP INDEX jobs_by_store;
DROP INDEX one_live_job_by_store;
DROP INDEX one_live_job_by_project;
ALTER TABLE jobs DROP COLUMN request;
"""


_LIGHT_OPERATION = ("request", "declaration", "input_names", "items", "produces")
"""The members of a light launch's payload that state its one operation (`feedbax.host.light_jobs.LightOperation`)."""

_UNDECLARED = frozenset({"worker_exception", "executor_failed"})
"""The codes of failures that were defects; each is read as a failure recorded before the conversion."""


def _failure(error: object) -> dict:
    """A failure as an earlier release stored it, `{code, message, phase?, path?, ...parameters}`, as its record: a
    declared code keeps its record, its message as its `detail` when it has one; any other is a failure recorded
    before the conversion, its message as detail."""
    from pydantic import TypeAdapter, ValidationError

    from feedbax.contracts.jobs import FailedBeforeConversion, JobFailure
    from feedbax.contracts.refusal import declared_refusals

    if not isinstance(error, dict):
        return FailedBeforeConversion(detail=str(error)).model_dump(mode="json")
    if "defect" in error:
        return error
    declared = declared_refusals().get(code := error.get("code"))  # type: ignore[arg-type]
    placed = declared is None or "path" not in declared.model_fields
    record = {name: value for name, value in error.items() if name not in ("message", "phase") and (name != "path" or not placed)}
    message = error.get("message")
    if placed and isinstance(path := error.get("path"), str):
        record["at"] = {"path": path} | record.get("at", {})
    if declared is not None and code not in _UNDECLARED:
        if "detail" in declared.model_fields and "detail" not in record and isinstance(message, str):
            record["detail"] = message
        try:
            adapter: TypeAdapter[JobFailure] = TypeAdapter(JobFailure)
            return adapter.dump_python(adapter.validate_python(record), mode="json", by_alias=True)
        except ValidationError:
            pass
    return FailedBeforeConversion(detail=message if isinstance(message, str) and message else str(code)).model_dump(mode="json")


SHOWN_JOBS = """
CREATE INDEX jobs_shown ON jobs(project, ended_at_ms, seq) WHERE seen_at_ms IS NULL;
CREATE INDEX jobs_shown_everywhere ON jobs(ended_at_ms, seq) WHERE seen_at_ms IS NULL;
CREATE INDEX jobs_shown_at_address ON jobs(json_extract(data, '$.run_key')) WHERE seen_at_ms IS NULL;
"""
"""The jobs Activity lists, of a project and of every project: those that have not ended (`ended_at_ms` is null) and
the ended ones not seen, newest last; and of those, the ones at an address, which its redefinition changes."""

_STEP_19_SEEN = f"""
ALTER TABLE jobs ADD COLUMN seen_at_ms INTEGER;
UPDATE jobs SET ended_at_ms = coalesce(submitted_at_ms, 0) WHERE ended_at_ms IS NULL AND state NOT IN {_LIVE};
UPDATE jobs SET seen_at_ms = ended_at_ms
WHERE ended_at_ms IS NOT NULL AND EXISTS (SELECT 1 FROM records WHERE key = 'activity/seen/' || jobs.id);
DELETE FROM records WHERE key LIKE 'activity/seen/%' AND substr(key, 15) IN (SELECT id FROM jobs);
{SHOWN_JOBS}
"""


FORGET = """
DELETE FROM job_requests WHERE job IN (SELECT id FROM temp.forgotten);
DELETE FROM events WHERE job IN (SELECT id FROM temp.forgotten);
DELETE FROM edges WHERE job IN (SELECT id FROM temp.forgotten) OR parent IN (SELECT id FROM temp.forgotten);
DELETE FROM publications WHERE job IN (SELECT id FROM temp.forgotten);
DELETE FROM job_reads WHERE job IN (SELECT id FROM temp.forgotten);
DELETE FROM memory_claims WHERE job IN (SELECT id FROM temp.forgotten);
DELETE FROM deferred_reuses WHERE job IN (SELECT id FROM temp.forgotten);
DELETE FROM live_evaluations WHERE evaluation IN (SELECT id FROM temp.forgotten) OR producer IN (SELECT id FROM temp.forgotten);
DELETE FROM evaluation_points WHERE evaluation IN (SELECT id FROM temp.forgotten);
DELETE FROM held_outputs WHERE job IN (SELECT id FROM temp.forgotten);
DELETE FROM records WHERE key IN (SELECT 'activity/seen/' || id FROM temp.forgotten);
CREATE TEMP TABLE forgotten_addresses AS SELECT DISTINCT project, root, address FROM attempt_addresses
WHERE job IN (SELECT id FROM temp.forgotten);
DELETE FROM attempt_addresses WHERE job IN (SELECT id FROM temp.forgotten);
DELETE FROM address_requests WHERE (project, root, address) IN (
    SELECT project, root, address FROM temp.forgotten_addresses gone WHERE NOT EXISTS (
        SELECT 1 FROM attempt_addresses a WHERE (a.project, a.root, a.address) = (gone.project, gone.root, gone.address)
    )
);
DROP TABLE temp.forgotten_addresses;
UPDATE jobs SET continues=NULL WHERE continues IN (SELECT id FROM temp.forgotten);
DELETE FROM jobs WHERE id IN (SELECT id FROM temp.forgotten);
DROP TABLE temp.forgotten;
"""
"""Delete the jobs `temp.forgotten` lists with every row that names them, and the current request of each of their
addresses that no other attempt is at; drops the list."""

_ATTEMPT_ADDRESSES_BY_JOB = "CREATE INDEX attempt_addresses_by_job ON attempt_addresses(job);"

STORE_PROJECTS = "CREATE INDEX jobs_by_store_project ON jobs(store_id, project);"
"""The projects with a job in a Store, each found in one step of the index however many jobs it has there."""

UNSTORED_SEEN = (
    "CREATE INDEX jobs_unstored_seen ON jobs(seen_at_ms) WHERE store_id IS NULL AND seen_at_ms IS NOT NULL;"
)
"""The seen jobs that name no Store, which leave at the next Dismiss: only those a Resume would continue stay."""



def _name_stores(db: sqlite3.Connection) -> tuple[int, int]:
    """Give each ended job that names no Store the id of the Store its launch writes to, read through the job's
    record, so that the collection of that Store can name it; and list in `temp.forgotten` each one whose launch writes
    to no Store, or to a folder that holds none, so that nothing holds its result. One whose Store cannot be read is
    left. The jobs named and the jobs left."""
    db.execute("CREATE TEMP TABLE forgotten (id TEXT PRIMARY KEY)")
    named = left = 0
    for job, launch in db.execute(f"SELECT id, launch FROM jobs WHERE store_id IS NULL AND state IN {_TERMINAL}").fetchall():
        decoded = json.loads(launch)
        try:
            store_id = _store_id(decoded) and ImmutableArtifactBlobProvider(
                decoded["payload"]["manifest_root"], recorded=True,
            ).read_store_id()
        except (OSError, ValueError):
            left += 1
            continue
        if store_id is None:
            db.execute("INSERT INTO temp.forgotten VALUES (?)", (job,))
        else:
            db.execute("UPDATE jobs SET store_id=? WHERE id=?", (store_id, job))
            named += 1
    return named, left


_STEP_19_PROGRESS = f"""
DELETE FROM events WHERE kind = 'progress' AND job IN (
    SELECT id FROM jobs WHERE state IN {_TERMINAL} AND NOT (
        json_extract(launch, '$.warm_entrypoint') = ?
        AND (state <> 'succeeded' OR (SELECT session_id FROM session_stream) IS NOT NULL)
    )
)
"""


def _step_19(db: sqlite3.Connection) -> None:
    """Delete the rows from before a Store's conversion, which every read hides, with every row that names them; then
    state each stored failure as a declared refusal or a defect (`_failure`), drop the record of rejected
    completions, which nothing read, and the failure of the Host's write of a Train's checkpoints, which the worker
    now writes; record the digest of each delivery's bound inputs; and state what each job answers in `job_requests`,
    each the attempt its job's id names, with the receipt its job's outcome named as that request's outcome and only
    there; name in each edge the one request of its parent, and in each blocked job's failure the request it waited
    for; state each light launch's request and what computes it as the one operation of its launch; and give
    `job_reads` the items a job reads of each request, which a job admitted before states as all of them; and state in
    each ended job's row when it ended, and when it was seen for one marked seen, whose record goes; a record of a job
    this Host does not hold, a machine's, stays; then give each ended job that names no Store the one its launch
    writes to, or delete it with every row that names it when there is none (`FORGET`), and delete the current request
    of each address no attempt is at and the progress events of each ended job but a Train that did not succeed. The
    indexes it makes let the scheduler and admission read what changed: a request's open jobs (`JOB_REQUESTS`), its
    waiting completion edges (`EDGES`), the listed jobs at an address (`SHOWN_JOBS`), the projects with a job in a
    Store (`STORE_PROJECTS`) and the seen jobs that name no Store (`UNSTORED_SEEN`)."""
    (deleted,) = db.execute("SELECT count(*) FROM jobs WHERE before_conversion").fetchone()
    run_script(db, _STEP_19_BEFORE_CONVERSION)
    failures = db.execute(
        """SELECT id, outcome, event_error FROM jobs
           WHERE json_type(outcome, '$.error') IS NOT NULL OR event_error IS NOT NULL"""
    ).fetchall()
    for job, outcome, event_error in failures:
        if outcome is not None and (decoded := json.loads(outcome)).get("error") is not None:
            db.execute("UPDATE jobs SET outcome=? WHERE id=?", (_dump(decoded | {"error": _failure(decoded["error"])}), job))
        if event_error is not None:
            db.execute("UPDATE jobs SET event_error=? WHERE id=?", (_dump(_failure(event_error)), job))
    # A worker writes its own Train's checkpoints to the Store, so the Host keeps no failure of that write; it records
    # the digest of the inputs it bound for each delivery, which the worker's result names.
    db.execute("ALTER TABLE jobs DROP COLUMN train_entry_error")
    db.execute("ALTER TABLE jobs ADD COLUMN bound_inputs_sha256 TEXT")
    (orphaned,) = db.execute(
        "SELECT count(*) FROM edges WHERE NOT EXISTS (SELECT 1 FROM jobs parent WHERE parent.id = edges.parent)"
    ).fetchone()
    if orphaned:
        raise ValueError(f"{orphaned} edges name a job the Host does not hold, whose request no edge can name.")
    run_script(db, _STEP_19_JOB_REQUESTS)
    # A job's end and whether it was seen are its row's, so Activity reads only what it lists.
    run_script(db, _STEP_19_SEEN)
    # What a job reads of each request is stated from its admission on; an earlier job reads all of it.
    db.execute("ALTER TABLE job_reads ADD COLUMN items TEXT")
    light = db.execute(
        "SELECT id, launch FROM jobs WHERE json_extract(launch, '$.warm_entrypoint') = ?", (LIGHT_ENTRYPOINT,),
    ).fetchall()
    for job, launch in light:
        decoded = json.loads(launch)
        payload = decoded["payload"]
        payload["operations"] = [{key: payload.pop(key) for key in _LIGHT_OPERATION if key in payload}]
        db.execute("UPDATE jobs SET launch=? WHERE id=?", (_dump(decoded), job))
    # A job leaves the Host with its result. One that names no Store can be named by no collection, so an ended one
    # names the Store its launch writes to, or leaves now when there is none; an address's request leaves with its last
    # attempt; and an ended job's progress is its row's, its events kept only for a Train that did not succeed, whose
    # metric history they are.
    db.execute(_ATTEMPT_ADDRESSES_BY_JOB)
    db.execute(STORE_PROJECTS)
    db.execute(UNSTORED_SEEN)
    named, left = _name_stores(db)
    (unstored,) = db.execute("SELECT count(*) FROM temp.forgotten").fetchone()
    run_script(db, FORGET)
    addresses = db.execute(
        """DELETE FROM address_requests WHERE NOT EXISTS (
               SELECT 1 FROM attempt_addresses a
               WHERE (a.project, a.root, a.address) = (address_requests.project, address_requests.root, address_requests.address)
           )"""
    ).rowcount
    progress = db.execute(_STEP_19_PROGRESS, (TRAINING_ENTRYPOINT,)).rowcount
    _log.info(
        "Host database: deleted %d rows from before a conversion and restated %d failures; of the ended jobs that "
        "named no Store, named the Store of %d, deleted %d that write to none and left %d whose Store cannot be read; "
        "deleted %d addresses with no attempt and %d progress events of ended jobs.",
        deleted, len(failures), named, unstored, left, addresses, progress,
    )


STEPS: tuple[Callable[[sqlite3.Connection], None], ...] = (
    _step_1, _step_2, _step_3, _step_4, _step_5, _step_6, _step_7, _step_8, _step_9, _step_10, _step_11, _step_12,
    _step_13, _step_14, _step_15, _step_16, _step_17, _step_18, _step_19,
)
"""Step `n` carries a database from version `n - 1` to version `n`."""

VERSION = len(STEPS)


def _version(db: sqlite3.Connection) -> int:
    return db.execute("PRAGMA user_version").fetchone()[0]


def _unknown(version: int) -> Refused:
    return Refused(RunRecordNewer(version=version, expected=VERSION))


def prepare(db: sqlite3.Connection, schema: str) -> None:
    """Bring the Host database on `db` to `VERSION`: create it from `schema` when it holds no jobs table, or carry
    it through the steps after its version. Refuses a version this code does not know and any failure of a step."""
    version = _version(db)
    if version == VERSION:
        return
    if version > VERSION:
        raise _unknown(version)
    if version == 0 and not _has_table(db, "jobs"):
        with db:
            db.execute("BEGIN IMMEDIATE")
            run_script(db, schema)
            db.execute(f"PRAGMA user_version={VERSION}")
        return
    for number in range(version + 1, VERSION + 1):
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                STEPS[number - 1](db)
                db.execute(f"PRAGMA user_version={number}")
        except Exception as error:  # noqa: BLE001 -- a step reads what an earlier release stored
            raise Refused(RunRecordUnconvertible(version=number, detail=str(error))) from error


def require_current(db: sqlite3.Connection) -> None:
    """Refuse a Host database that is not at `VERSION`; a reader does not convert it."""
    version = _version(db)
    if version > VERSION:
        raise _unknown(version)
    if version < VERSION:
        raise Refused(RunRecordUnconverted(version=version, expected=VERSION))
