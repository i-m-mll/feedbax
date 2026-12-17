"""The conversion of a Host database at version 18, the oldest this code converts, and the refusal of one it cannot
read.

`tests/fixtures/host_v18` holds the database as the code at version 18 wrote it (`tests/support/host_v18.restored`).
A step of the ladder adds an assertion only for something a job shows after conversion that would differ if the
step were wrong and that no assertion here catches. Its expected value is a literal read from the dump or a
property; never a recorded reply, and never the step's own statement run on the unconverted database.
"""

from contextlib import closing
from pathlib import Path
import hashlib
import json
import sqlite3

import pytest

from pydantic import TypeAdapter

from feedbax.contracts.jobs import JobFailure
from feedbax.contracts.refusal import Refused
from feedbax.host import ladder, logs
from feedbax.host.store import Store, jobs_written_to_store
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from scripts import host_census
from tests.support.host_v18 import restored as restored_v18
from tests.support.store_results import publish_result

LIVE = ("queued", "assigned", "running", "stopping")


def _schema(db: sqlite3.Connection) -> dict:
    """What a statement of the Host can observe of a database's schema, whatever order its columns were added in."""
    def normal(sql: str) -> str:
        return " ".join(sql.replace("IF NOT EXISTS ", "").replace('"', "").split())

    tables = [name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    return {
        "columns": {table: sorted(tuple(row)[1:] for row in db.execute(f"PRAGMA table_xinfo({table})")) for table in tables},
        "indexes and triggers": sorted(
            (kind, name, normal(sql)) for kind, name, sql in db.execute(
                "SELECT type, name, sql FROM sqlite_master WHERE type IN ('index', 'trigger') AND sql IS NOT NULL"
            )
        ),
    }


def test_a_version_18_database_converts_to_the_schema_of_a_new_one(tmp_path):
    """Caught: a column or table of the settling of conversions left in a converted record, or an index or trigger a
    new database has and a converted one lacks."""
    host = Store(restored_v18(tmp_path))
    with closing(host.db):
        converted = _schema(host.db)
        assert host.db.execute("PRAGMA user_version").fetchone()[0] == ladder.VERSION
    new = Store(tmp_path / "new.sqlite")
    with closing(new.db):
        assert converted == _schema(new.db)


def _unchanged(directory: Path) -> dict[str, str]:
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(directory.iterdir())}


@pytest.mark.parametrize("version", [0, 17])
def test_a_database_older_than_18_is_refused_and_left_as_it_is(tmp_path, version):
    """Caught: a record from a release whose steps are deleted converted by the later ones, or refused after the Host
    changed its file (its journal mode, a step's partial work)."""
    database = restored_v18(tmp_path)
    with closing(sqlite3.connect(database)) as db:
        db.execute(f"PRAGMA user_version={version}")
    before = _unchanged(tmp_path)
    with pytest.raises(Refused) as refused:
        Store(database)
    assert refused.value.refusals[0].code == "host_database_unconvertible"
    with pytest.raises(Refused) as refused:
        jobs_written_to_store(database, "store", since=None, until=None)
    assert refused.value.refusals[0].code == "host_database_unconvertible"
    assert _unchanged(tmp_path) == before


def test_a_database_at_a_version_this_code_does_not_know_is_refused(tmp_path):
    database = tmp_path / "host.sqlite"
    Store(database).db.close()
    with closing(sqlite3.connect(database)) as db:
        db.execute(f"PRAGMA user_version={ladder.VERSION + 1}")
    with pytest.raises(Refused) as refused:
        Store(database)
    assert refused.value.refusals[0].code == "host_database_unknown"
    with pytest.raises(Refused) as refused:
        jobs_written_to_store(database, "store", since=None, until=None)
    assert refused.value.refusals[0].code == "host_database_unknown"


def test_the_store_command_refuses_a_database_the_host_has_not_converted(tmp_path):
    database = restored_v18(tmp_path)
    with pytest.raises(Refused) as refused:
        jobs_written_to_store(database, "store", since=None, until=None)
    assert refused.value.refusals[0].code == "host_database_unconverted"


def test_step_19_ends_every_job_that_had_not_ended_as_admitted_by_an_earlier_release(tmp_path):
    """Caught: a queued, assigned or running job left live in a record whose workers an install has ended, which the
    scheduler would start or wait on; or a job that waited on one left queued."""
    database = restored_v18(tmp_path)
    with closing(sqlite3.connect(database)) as db:
        live = {job for (job,) in db.execute(
            f"SELECT id FROM jobs WHERE state IN {LIVE} AND NOT before_conversion"
        )}
    assert live
    host = Store(database)
    with closing(host.db):
        assert not host.db.execute(f"SELECT 1 FROM jobs WHERE state IN {LIVE}").fetchall()
        codes = {
            job: (state, json.loads(outcome)["error"]["code"]) for job, state, outcome in host.db.execute(
                "SELECT id, state, outcome FROM jobs WHERE id IN (SELECT value FROM json_each(?))", (json.dumps(sorted(live)),),
            )
        }
        assert set(codes) == live
        assert {state for state, _ in codes.values()} <= {"failed", "blocked"}
        assert {code for _, code in codes.values()} <= {"admitted_by_earlier_release", "dependency_ended"}
        assert "admitted_by_earlier_release" in {code for _, code in codes.values()}
        assert not host.db.execute("SELECT 1 FROM jobs WHERE ended_at_ms IS NULL").fetchall()


def test_step_19_deletes_the_deliveries_of_jobs_it_deleted_and_compacts_the_file(tmp_path):
    """Caught: the 5,765 deleted jobs' folders left under `deliveries/` for ever, or the file left as large as before
    the deletion."""
    database = restored_v18(tmp_path)
    with closing(sqlite3.connect(database)) as db:
        before = {job for (job,) in db.execute("SELECT id FROM jobs")}
        marked = {job for (job,) in db.execute("SELECT id FROM jobs WHERE before_conversion")}
    assert marked
    deliveries = tmp_path / logs.DELIVERIES
    for job in before | {"never-held"}:
        (deliveries / job / "1").mkdir(parents=True)
        (deliveries / job / "1" / "log").write_text("line")
    host = Store(database)
    with closing(host.db):
        held = {job for (job,) in host.db.execute("SELECT id FROM jobs")}
        assert held and not held & marked
        assert host.db.execute("PRAGMA freelist_count").fetchone()[0] == 0
    assert {folder.name for folder in deliveries.iterdir()} == held


def test_the_census_reads_a_converted_record(tmp_path, capsys):
    """Caught: the census asking a record after step 19 for a table or column the step dropped."""
    database = restored_v18(tmp_path)
    Store(database).db.close()
    assert host_census.read(database) == 0
    assert f"user_version {ladder.VERSION}" in capsys.readouterr().out


def test_step_19_deletes_the_rows_from_before_a_conversion_and_states_each_failure_as_a_record(tmp_path):
    database = restored_v18(tmp_path)
    host = Store(database)
    with closing(host.db):
        assert not host.db.execute("SELECT 1 FROM jobs WHERE id IN ('c1', 'c2')").fetchall()
        assert not host.db.execute("SELECT 1 FROM events WHERE job IN ('c1', 'c2')").fetchall()
        assert not host.db.execute("SELECT 1 FROM sqlite_master WHERE name='completion_rejections'").fetchall()
        rows = {
            row["id"]: row for row in host.db.execute(
                "SELECT id, outcome, event_error FROM jobs WHERE json_type(outcome, '$.error') IS NOT NULL"
            )
        }
        failures = {job: json.loads(row["outcome"])["error"] for job, row in rows.items()}
        assert failures["e1c"] == {"code": "failed_before_conversion", "detail": "'NoneType' object has no attribute 'shape'"}
        assert failures["w_cannot"] == {"code": "cannot_run", "at": {"path": "/steps/analyze/source"}, "detail": "No such source."}
        assert failures["w_params"] == {"code": "operation_parameters_invalid", "detail": "window must be positive"}
        assert failures["d_checkout"] == {"code": "checkout_removed", "path": "/fixture/checkout"}
        assert failures["d_blocked"] == {"code": "output_unreadable", "producer": "t1", "output": "checkpoint"}
        for job, code in (("t2", "worker_exit"), ("g_blocked", "dependency_ended"), ("d_stopped", "service_stopped"),
                          ("l_launch", "worker_interrupted"), ("s_publication", "publication_failed")):
            assert failures[job] == {"code": code}, job
        failure = TypeAdapter(JobFailure)
        for job, error in failures.items():
            failure.validate_python(error)
            assert "message" not in error, job
        failure.validate_json(rows["s_events"]["event_error"])


def test_step_19_states_what_each_job_answers_with_the_receipt_its_outcome_named_and_each_edge_its_request(tmp_path):
    """Caught: a request's receipt left on its job's outcome as well, an answer known by an attempt other than its
    job's, or an edge that names no request of its parent or whose job's count of unsatisfied edges changes."""
    database = restored_v18(tmp_path)
    with closing(sqlite3.connect(database)) as db:
        before = {
            job: (request, json.loads(outcome) if outcome is not None else None, waits)
            for job, request, outcome, waits in db.execute(
                "SELECT id, request, outcome, unsatisfied_edges FROM jobs WHERE NOT before_conversion AND store_id IS NOT NULL"
            )
        }
        edges = sorted(db.execute("SELECT job, parent, publication, satisfied FROM edges").fetchall())
    host = Store(database)
    with closing(host.db):
        answers = {
            row["job"]: (row["request"], row["custody"], row["attempt"], json.loads(row["outcome"]) if row["outcome"] else None)
            for row in host.db.execute("SELECT * FROM job_requests")
        }
        outcomes = {
            job: (json.loads(outcome) if outcome else None, waits)
            for job, outcome, waits in host.db.execute("SELECT id, outcome, unsatisfied_edges FROM jobs")
        }
        converted = sorted(map(tuple, host.db.execute("SELECT job, parent, publication, satisfied, request FROM edges")))
    assert answers.keys() == before.keys()
    receipts = 0
    for job, (request, outcome, waits) in before.items():
        answered, custody, attempt, answer = answers[job]
        assert (answered, custody, attempt) == (request, "kept", job)
        receipt = (outcome or {}).get("store_success")
        assert (answer or {}).get("receipt") == receipt, job
        assert not {"store_success", "receipt"} & (outcomes[job][0] or {}).keys(), job
        assert outcomes[job][1] == waits, job
        receipts += receipt is not None
    assert receipts
    assert edges and converted == [(*edge, before[edge[1]][0]) for edge in edges]


def test_step_19_states_in_each_ended_job_whether_it_was_seen_and_lists_the_rest(tmp_path):
    """Caught: a run dismissed before the conversion listed again in Activity, one never dismissed left off it, or an
    ended job with no end that Activity's read of ended runs never reaches."""
    database = restored_v18(tmp_path)
    with closing(sqlite3.connect(database)) as db:
        seen = {key.removeprefix("activity/seen/") for (key,) in db.execute("SELECT key FROM records WHERE key LIKE 'activity/seen/%'")}
        kept = {job for (job,) in db.execute("SELECT id FROM jobs WHERE NOT before_conversion AND store_id IS NOT NULL")}
    host = Store(database)
    with closing(host.db):
        marked = {job for (job,) in host.db.execute("SELECT id FROM jobs WHERE seen_at_ms IS NOT NULL")}
        unended = {job for (job,) in host.db.execute("SELECT id FROM jobs WHERE ended_at_ms IS NULL")}
        records = host.db.execute("SELECT count(*) FROM records WHERE key LIKE 'activity/seen/%'").fetchone()[0]
        listed = host.activity(project=None, after=None, limit=len(kept))
    assert seen & kept and marked == seen & kept
    assert unended == set()
    assert records == len(seen - kept)
    assert {job["id"] for job in listed["jobs"]} == kept - marked


def test_step_19_forgets_what_names_no_store_or_attempt_and_the_progress_of_ended_jobs(tmp_path):
    """Caught: an ended job that names no Store kept though no collection can name it, or deleted though its launch
    writes to a Store that holds its result; an address's request kept with no attempt at it, or deleted with one; or
    progress events kept for an ended job, or deleted for a Train that did not succeed; or a stored submission kept,
    whose token an install has spent."""
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    publish_result(store, "stored", "stored", 1.0)
    database = restored_v18(tmp_path)
    with closing(sqlite3.connect(database)) as db, db:
        db.execute(
            """INSERT INTO jobs(id, project, request, launch, slot, data, state, outcome)
               SELECT 'stored', project, request, json_set(launch, '$.payload.manifest_root', ?), slot, data, state, outcome
               FROM jobs WHERE id='bare'""",
            (str(store.root),),
        )
        addressed = {row for row in db.execute(
            "SELECT DISTINCT project, root, address FROM attempt_addresses WHERE job IN (SELECT id FROM jobs WHERE NOT before_conversion)"
        )}
        assert {row for row in db.execute("SELECT project, root, address FROM address_requests")} - addressed
        assert db.execute("SELECT count(*) FROM submissions").fetchone()[0]
    host = Store(database)
    with closing(host.db):
        db = host.db
        assert not db.execute("SELECT 1 FROM jobs WHERE id='bare'").fetchall()
        assert not db.execute("SELECT 1 FROM job_requests WHERE job='bare' UNION ALL SELECT 1 FROM events WHERE job='bare'").fetchall()
        assert db.execute("SELECT store_id FROM jobs WHERE id='stored'").fetchone()[0] == store.read_store_id()
        assert {tuple(row) for row in db.execute("SELECT project, root, address FROM address_requests")} == addressed
        progress = {job for (job,) in db.execute("SELECT DISTINCT job FROM events WHERE kind='progress'")}
        assert {"t1", "t2", "t3", "t4", "t5"} <= progress
        assert not db.execute("SELECT 1 FROM submissions").fetchall()
        assert not progress & {"e1", "e1b", "e1c", "e2", "l1", "t1b"}

