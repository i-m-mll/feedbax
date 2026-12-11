"""The conversion of a Host database written before the ladder, and the refusal of one this code cannot read.

`tests/fixtures/host_ladder` was made once, on the code before the ladder, by running on a local Host a Train with
checkpoints whose first delivery was lost before it was accepted and requeued, which was then interrupted and
resumed; a live Evaluate of its checkpoints and an ordinary one; and a job that printed and failed. It holds the
database as an SQL dump, the Host's `deliveries/`, the project with the files of its Store that these reads open,
and the answers the code before the ladder gave to the reads below. `@ROOT@` stands for the directory they were made
in, and `@CHECKOUT@` for the checkout the workers ran from. Each step of the ladder adds its reads here.
"""

from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from feedbax.host import HostError, frames, ladder, live_evaluate, logs
from feedbax.host.store import Store, jobs_written_to_store
from feedbax.persistence.checkpoint_selection import CheckpointSelection

FIXTURE = Path(__file__).parent / "fixtures" / "host_ladder"
HOST = Path("local-home", "state", "host")


def _restored(root: Path) -> tuple[Path, dict]:
    """The fixture's database at `root`, at the version the code before the ladder left it, and its answers."""
    def text(path: Path) -> str:
        return path.read_text().replace("@ROOT@", str(root))

    host = root / HOST
    shutil.copytree(FIXTURE / "projects", root / "projects")
    shutil.copytree(FIXTURE / "deliveries", host / "deliveries")
    for path in (host / "deliveries").rglob("*"):
        if path.is_file():
            path.write_text(text(path))
    database = host / "host.sqlite"
    with closing(sqlite3.connect(database)) as db:
        db.executescript(text(FIXTURE / "host.sql"))
        assert db.execute("PRAGMA user_version").fetchone()[0] == 0
    return database, json.loads(text(FIXTURE / "answers.json"))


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


def _last_frames(database: Path) -> dict[str, dict]:
    """Each job's last frame as the code before the ladder stored it: the data of its last `frame` event."""
    with closing(sqlite3.connect(database)) as db:
        return {job: json.loads(data) for job, data in db.execute(
            "SELECT job, data FROM events WHERE cursor IN (SELECT max(cursor) FROM events WHERE kind='frame' GROUP BY job)"
        )}


def test_a_database_written_before_the_ladder_reads_as_it_did_and_has_the_schema_of_a_new_one(tmp_path):
    database, answers = _restored(tmp_path)
    last_frames = _last_frames(database)
    host = Store(database)
    with closing(host.db):
        assert host.db.execute("PRAGMA user_version").fetchone()[0] == ladder.VERSION
        assert host.jobs(project=None, request=None, job_id=None, include_launch=True) == answers["jobs"]
        for update, expected in answers["checkpoint_for_export"].items():
            assert host.checkpoint_for_export(
                job_id=answers["resumed"], project=answers["project"], manifest_root=answers["manifest_root"],
                update=int(update),
            ) == expected
        members = host._completion_candidate(
            answers["producer"], CheckpointSelection((2, 4, 6, 8), requires_catalog=False), tip=answers["resumed"],
            observe=True,
        ).binding["checkpoint_selection"]["members"]
        assert members == answers["checkpoint_members"]
        assert {job: host.completion_bindings(job) for job in answers["completion_bindings"]} == answers["completion_bindings"]
        (live,) = answers["completion_bindings"][answers["evaluation"]]
        assert live_evaluate.selected_points(
            host.db, answers["evaluation"], live["checkpoint_selection"]["members"],
        ) == live["live_evaluation_points"]
        directory = database.parent / frames.DIRECTORY
        producer, resumed = answers["producer"], answers["resumed"]
        assert set(last_frames) == {producer, resumed}
        for job in (producer, resumed):
            assert frames.latest(host.db, directory, job) == {"job_id": job, **last_frames[job]}
        assert frames.latest(host.db, directory, answers["ordinary"]) is None
        assert not host.db.execute("SELECT 1 FROM events WHERE kind='frame' AND data LIKE '%trajectory%'").fetchall()
        frames.path(directory, resumed).unlink()
        assert frames.latest(host.db, directory, resumed) == {"job_id": producer, **last_frames[producer]}
        assert logs.read(database.parent / logs.DELIVERIES / "failing")["text"].splitlines() == ["out line", "err line"]
        converted = _schema(host.db)
    new = Store(tmp_path / "new.sqlite")
    with closing(new.db):
        assert converted == _schema(new.db)


def test_a_database_at_a_version_this_code_does_not_know_is_refused(tmp_path):
    database = tmp_path / "host.sqlite"
    Store(database).db.close()
    with closing(sqlite3.connect(database)) as db:
        db.execute(f"PRAGMA user_version={ladder.VERSION + 1}")
    with pytest.raises(HostError) as refused:
        Store(database)
    assert refused.value.code == "host_database_unknown"
    with pytest.raises(HostError) as refused:
        jobs_written_to_store(database, "store", since=None, until=None)
    assert refused.value.code == "host_database_unknown"


def test_the_store_command_refuses_a_database_the_host_has_not_converted(tmp_path):
    database, _ = _restored(tmp_path)
    with pytest.raises(HostError) as refused:
        jobs_written_to_store(database, "store", since=None, until=None)
    assert refused.value.code == "host_database_unconverted"
