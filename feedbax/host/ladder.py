"""The conversion of a Host database to the form the current code reads, keyed by `PRAGMA user_version`.

A new database is created from the current creation text at the current version. A database at `OLDEST` or a later
version is carried through each later step, each in one transaction with its version; one at an earlier version, which
no release converts any more, or at a version this code does not know, is refused and left as it is.

A step carries its own SQL and reads nothing of `Store`, whose methods later steps change.
"""

from collections.abc import Callable, Iterator
import json
import logging
from pathlib import Path
import shutil
import sqlite3
import time

from feedbax.contracts.refusal import (
    AdmittedByEarlierRelease, Refusal, Refused, RunRecordNewer, RunRecordUnconvertible, RunRecordUnconverted,
)
from feedbax.host import logs
from feedbax.host.protocol import LIGHT_ENTRYPOINT, MANAGED_ENTRYPOINTS, TRAINING_ENTRYPOINT
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider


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




_DEPENDENCY_ENDED = {
    "outcome": "blocked",
    "error": {"code": "dependency_ended"},
}



def _folder(db: sqlite3.Connection) -> Path:
    """The Host's folder: the one that holds the database open on `db`."""
    (database,) = [row[2] for row in db.execute("PRAGMA database_list") if row[1] == "main"]
    return Path(database).parent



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



_STEP_19_BEFORE_CONVERSION = """
DROP TABLE completion_rejections;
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
DROP TABLE conversions;
ALTER TABLE jobs DROP COLUMN before_conversion;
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
DROP INDEX IF EXISTS one_live_job;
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


SUBMISSIONS = """
CREATE TABLE submissions (
    id TEXT PRIMARY KEY, token TEXT NOT NULL UNIQUE, response TEXT NOT NULL, made_job INTEGER NOT NULL
);
CREATE INDEX submissions_without_job ON submissions(id) WHERE NOT made_job;
CREATE INDEX jobs_by_submission ON jobs(submission) WHERE submission IS NOT NULL;
"""
"""Each admission's response, kept to answer a second send of its token, and each job's `submission`, the admission
that made it. A submission leaves with the last job it made (`FORGET`), and one that made none at the Host's next
start, found through `submissions_without_job`."""

FORGET = """
CREATE TEMP TABLE forgotten_submissions AS SELECT DISTINCT submission AS id FROM jobs
WHERE id IN (SELECT id FROM temp.forgotten) AND submission IS NOT NULL;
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
DELETE FROM submissions WHERE id IN (
    SELECT id FROM temp.forgotten_submissions gone WHERE NOT EXISTS (SELECT 1 FROM jobs WHERE submission = gone.id)
);
DROP TABLE temp.forgotten_submissions;
DROP TABLE temp.forgotten;
"""
"""Delete the jobs `temp.forgotten` lists with every row that names them, the current request of each of their
addresses that no other attempt is at, and each submission that made them and no job left; drops the list."""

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


_STEP_19_SUBMISSIONS = f"""
DROP TABLE submissions;
ALTER TABLE jobs ADD COLUMN submission TEXT;
{SUBMISSIONS}
"""


def _step_19(db: sqlite3.Connection) -> None:
    """Delete the rows from before a Store's conversion, which every read hides, with every row that names them, and
    the record of the conversions the Host settled and the column that marked them, which nothing settles any more;
    delete every stored submission, whose token an install has spent, and give each job the submission that made it
    (`SUBMISSIONS`); end
    every job that has not ended, as admitted by an earlier release; then state each stored failure as a declared refusal or a defect (`_failure`), drop the record of rejected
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
    # An install waits until no run is active, so every token a stored response answers is spent.
    (submissions,) = db.execute("SELECT count(*) FROM submissions").fetchone()
    run_script(db, _STEP_19_SUBMISSIONS)
    unfinished = db.execute(f"SELECT id, project FROM jobs WHERE state IN {_LIVE}").fetchall()
    blocked = end_jobs(db, unfinished, AdmittedByEarlierRelease())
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
        "Host database: deleted %d rows from before a conversion and %d spent submissions, and restated %d failures; "
        "of the ended jobs that "
        "named no Store, named the Store of %d, deleted %d that write to none and left %d whose Store cannot be read; "
        "deleted %d addresses with no attempt and %d progress events of ended jobs; ended %d jobs that had not ended and "
        "blocked %d that waited on them.",
        deleted, submissions, len(failures), named, unstored, left, addresses, progress, len(unfinished), blocked,
    )


def _compact(db: sqlite3.Connection) -> None:
    """After step 19 has committed: delete the deliveries folder of each job the Host no longer holds, which the step
    and the removals before it left, and give the freed pages of the database back to the disk. A job that leaves later
    takes its own folder with it."""
    deliveries = _folder(db) / logs.DELIVERIES
    swept = 0
    if deliveries.is_dir():
        held = {job for (job,) in db.execute("SELECT id FROM jobs")}
        for folder in deliveries.iterdir():
            if folder.name not in held and folder.is_dir() and not folder.is_symlink():
                shutil.rmtree(folder, onexc=_ignore_missing)
                swept += 1
    db.execute("VACUUM")
    _log.info("Host database: deleted the deliveries of %d jobs it no longer holds and compacted the file.", swept)


def _ignore_missing(function, path, error: BaseException) -> None:
    if not isinstance(error, FileNotFoundError):
        raise error


OLDEST = 18
"""The oldest version of a Host database that this code converts. An earlier one was written by a release that
settled its rows after a conversion of a Store, which no release does any more."""

STEPS: tuple[Callable[[sqlite3.Connection], None], ...] = (_step_19,)
"""Step `n`, at index `n - OLDEST`, carries a database from version `n - 1` to version `n`."""

AFTER: dict[int, Callable[[sqlite3.Connection], None]] = {19: _compact}
"""What runs on the database after the step of a version has committed, which cannot run in its transaction."""

VERSION = OLDEST + len(STEPS)


def _version(db: sqlite3.Connection) -> int:
    return db.execute("PRAGMA user_version").fetchone()[0]


def _unknown(version: int) -> Refused:
    return Refused(RunRecordNewer(version=version, expected=VERSION))


def _too_old(version: int) -> Refused:
    return Refused(RunRecordUnconvertible(
        version=version + 1, detail=f"the record is at version {version}, and this release converts only from version {OLDEST}",
    ))


def prepare(db: sqlite3.Connection, schema: str) -> None:
    """Bring the Host database on `db` to `VERSION`: create it from `schema` when it holds no jobs table, or carry
    it through the steps after its version. Refuses, changing nothing, a database older than `OLDEST` or at a version
    this code does not know; refuses any failure of a step."""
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
    if version < OLDEST:
        raise _too_old(version)
    for number in range(version + 1, VERSION + 1):
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                STEPS[number - OLDEST - 1](db)
                db.execute(f"PRAGMA user_version={number}")
            if (after := AFTER.get(number)) is not None:
                after(db)
        except Exception as error:  # noqa: BLE001 -- a step reads what an earlier release stored
            raise Refused(RunRecordUnconvertible(version=number, detail=str(error))) from error


def require_current(db: sqlite3.Connection) -> None:
    """Refuse a Host database that is not at `VERSION`; a reader does not convert it."""
    version = _version(db)
    if version > VERSION:
        raise _unknown(version)
    if version < OLDEST:
        raise _too_old(version)
    if version < VERSION:
        raise Refused(RunRecordUnconverted(version=version, expected=VERSION))
