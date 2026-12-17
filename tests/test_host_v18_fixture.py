"""The version-18 Host database holds each kind of row that ladder step 19 converts or reads, and the census reads it
without changing it.

`tests/fixtures/host_v18/host.sql` was made once by `generate.py` beside it, on the code at version 18, before step 19
existed. These tests read the dump through SQLite and not through the Host, so they stay true as the ladder moves on.
"""

from contextlib import closing
from pathlib import Path
import hashlib
import json
import sqlite3

import pytest

from feedbax.contracts.refusal import declared_refusals
from feedbax.host.store import Store
from scripts import host_census
from tests.support.host_v18 import restored

STATES = {"queued", "assigned", "running", "stopping", "succeeded", "reused", "stopped", "failed", "interrupted", "blocked", "not_chosen"}
WRITERS_OF_AN_ERROR = {
    "worker": {"worker_exception", "worker_import_failed", "cannot_run", "operation_parameters_invalid", "project_missing"},
    "launcher": {"worker_exit", "worker_interrupted"},
    "daemon": {"checkout_removed", "output_unreadable"},
    "store": {"publication_failed", "worker_event_protocol", "invalid_request", "service_stopped", "live_evaluation_protocol", "dependency_ended"},
    "deferred reuse": {"explicit_run_required", "runs_unconfirmed"},
    "ladder": {"admitted_by_earlier_release"},
}
EVENT_KINDS = {"queued", "terminal", "reused", "progress", "phase", "frame", "log", "publication", "redefined", "continued", "accepted", "binding"}


@pytest.fixture
def database(tmp_path: Path) -> sqlite3.Connection:
    with closing(sqlite3.connect(restored(tmp_path))) as db:
        yield db


def column(db: sqlite3.Connection, sql: str) -> list:
    return [value for (value,) in db.execute(sql)]


def test_the_dump_is_at_version_18_and_holds_a_job_in_each_state(database):
    assert database.execute("PRAGMA user_version").fetchone()[0] == 18
    assert set(column(database, "SELECT DISTINCT state FROM jobs")) == STATES


def test_the_jobs_hold_an_error_from_each_writer_declared_and_undeclared(database):
    codes = set(column(database, "SELECT DISTINCT json_extract(outcome, '$.error.code') FROM jobs WHERE json_type(outcome, '$.error') IS NOT NULL"))
    for writer, written in WRITERS_OF_AN_ERROR.items():
        assert written <= codes, writer
    declared = declared_refusals()
    assert {code for code in codes if code in declared} >= {"checkout_removed", "output_unreadable", "project_missing"}
    assert {code for code in codes if code not in declared} >= {"worker_exception"}
    assert database.execute("SELECT count(*) FROM jobs WHERE event_error IS NOT NULL").fetchone()[0] >= 1
    assert database.execute("SELECT count(*) FROM completion_rejections").fetchone()[0] >= 1


def test_the_tables_hold_rows_of_each_kind_the_step_reads(database):
    def count(sql: str) -> int:
        return database.execute(f"SELECT count(*) FROM {sql}").fetchone()[0]

    assert EVENT_KINDS <= set(column(database, "SELECT DISTINCT kind FROM events"))
    assert count("edges WHERE satisfied") and count("edges WHERE NOT satisfied")
    assert count("edges WHERE authenticated_completion") and count("edges WHERE NOT authenticated_completion")
    assert max(column(database, "SELECT count(*) FROM attempt_addresses GROUP BY project, root, address")) >= 3
    assert count("address_requests") >= 2
    assert count("held_outputs") >= 2 and count("job_reads") >= 4 and count("live_evaluations") and count("memory_claims")
    assert set(column(database, "SELECT policy FROM deferred_reuses")) >= {"selected", "automatic"}
    assert count("jobs WHERE state IN ('queued', 'assigned', 'running', 'stopping')") >= 4
    assert count("jobs WHERE resumable AND checkpoint IS NOT NULL") >= 1 and count("jobs WHERE resumable AND checkpoint IS NULL") >= 1
    assert count("jobs WHERE before_conversion") >= 2
    # What a real record holds that a record the code at 18 made does not: a rejected completion of a job from before a
    # conversion, and the index a release before the ladder made, which no step dropped.
    assert count("completion_rejections WHERE job IN (SELECT id FROM jobs WHERE before_conversion)")
    assert count("sqlite_master WHERE type = 'index' AND name = 'one_live_job'")
    assert count("jobs WHERE continues IS NOT NULL") >= 1
    assert count("jobs WHERE json_extract(launch, '$.payload.collected_resume') IS NOT NULL") >= 1
    assert count("records WHERE key LIKE 'activity/seen/%'") >= 3
    assert count("jobs WHERE state NOT IN ('queued', 'assigned', 'running', 'stopping') AND NOT EXISTS (SELECT 1 FROM records WHERE key = 'activity/seen/' || jobs.id)") >= 10
    assert max(column(database, "SELECT length(launch) FROM jobs")) > 30_000
    assert count("jobs WHERE store_id IS NULL") >= 1 and count("conversions") == 0
    assert count("address_requests r WHERE NOT EXISTS (SELECT 1 FROM attempt_addresses a WHERE (a.project, a.root, a.address) = (r.project, r.root, r.address))") >= 1
    ended_progress = "events JOIN jobs ON jobs.id = events.job WHERE events.kind = 'progress' AND jobs.request LIKE '{}:%' AND jobs.state = '{}'"
    assert count(ended_progress.format("evaluate", "succeeded")) and count(ended_progress.format("train", "stopped"))


def test_the_dump_loads_and_keeps_every_job_not_from_before_a_conversion_that_names_a_store(tmp_path):
    host = Store(restored(tmp_path))
    with closing(host.db):
        jobs = host.jobs(project=None, request=None, job_id=None, include_launch=False)
    assert {job["state"] for job in jobs} == STATES - {"queued", "assigned", "running", "stopping"}
    assert len(jobs) == 35


def snapshot(directory: Path) -> dict[str, str]:
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(directory.iterdir()) if not path.name.endswith("-shm")}


def test_the_census_reads_a_closed_record_without_creating_a_file_or_changing_one(tmp_path, capsys):
    path = restored(tmp_path)
    before = snapshot(tmp_path)
    assert host_census.read(path) == 0
    assert snapshot(tmp_path) == before
    assert "unseen" in capsys.readouterr().out


def test_the_census_reads_a_record_a_running_host_holds_open_without_changing_it(tmp_path, capsys):
    path = restored(tmp_path)
    with closing(sqlite3.connect(path)) as held:
        held.execute("PRAGMA journal_mode=WAL")
        held.execute("UPDATE jobs SET progress = ? WHERE id = 't4'", (json.dumps({"completed": 5}),))
        held.commit()
        before = snapshot(tmp_path)
        assert any(name.endswith("-wal") for name in before)
        assert host_census.read(path) == 0
        assert snapshot(tmp_path) == before
    assert "user_version 18" in capsys.readouterr().out
