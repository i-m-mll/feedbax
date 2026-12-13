"""A Host record belongs to the place it was made; a copy elsewhere ends what might still run."""

from contextlib import closing
import json
import shutil
import sqlite3

from feedbax.host import AdmissionItem, ladder
from feedbax.host.store import Store
from tests.support.host import run_job


def _states(store: Store) -> dict[str, tuple[str, str | None]]:
    """Each job's state and the code of the error it ended with."""
    return {
        row["id"]: (row["state"], row["outcome"] and json.loads(row["outcome"])["error"]["code"])
        for row in store.db.execute("SELECT id, state, outcome FROM jobs")
    }


def test_a_record_from_before_places_is_adopted_and_a_copy_elsewhere_ends_its_live_jobs(tmp_path):
    """Caught: the first Host after the upgrade ends the owner's queued jobs; a Host reopened at its own place ends
    them; or a copy at another place leaves a job that might run, keeps the original's stream id, or changes the
    original's record."""
    home = tmp_path / "home"
    home.mkdir()
    database = home / "host.sqlite"
    host = Store(database)
    job = run_job("queued", "pass")
    with closing(host.db):
        host.admit("token", [AdmissionItem(job.id, job).to_payload()], {})
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("DROP TABLE conversions")
        db.execute("ALTER TABLE jobs DROP COLUMN before_conversion")
        db.execute("DROP TABLE job_reads")
        db.execute("ALTER TABLE jobs DROP COLUMN resumable")
        db.execute("ALTER TABLE session_stream DROP COLUMN root")
        db.execute(f"PRAGMA user_version={ladder.STEPS.index(ladder._step_14)}")

    host = Store(database)
    with closing(host.db):
        stream = host.instance
        assert host.settle_place(home) == 0
        assert host.settle_place(home) == 0
        assert host.instance == stream and _states(host) == {job.id: ("queued", None)}

    copy = tmp_path / "copy"
    shutil.copytree(home, copy)
    copied = Store(copy / "host.sqlite")
    with closing(copied.db):
        assert copied.settle_place(copy) == 1
        assert copied.instance != stream
        assert _states(copied) == {job.id: ("failed", "admitted_elsewhere")}
        assert copied.settle_place(copy) == 0

    host = Store(database)
    with closing(host.db):
        assert host.settle_place(home) == 0
        assert host.instance == stream and _states(host) == {job.id: ("queued", None)}
