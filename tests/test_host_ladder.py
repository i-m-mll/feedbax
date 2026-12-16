"""The conversion of a Host database written before the ladder, and the refusal of one this code cannot read.

`tests/fixtures/host_ladder` was made once, on the code before the ladder, by running on a local Host a Train with
checkpoints whose first delivery was lost before it was accepted and requeued, which was then interrupted and
resumed; a live Evaluate of its checkpoints and an ordinary one; and a job that printed and failed. It holds the
database as an SQL dump, the Host's `deliveries/`, and the project with the files of its Store that these reads
open. `@ROOT@` stands for the directory they were made in, and `@CHECKOUT@` for the checkout the workers ran from.
Nothing regenerates or edits them.

A step of the ladder adds an assertion only for something a job shows after conversion that would differ if the
step were wrong and that no assertion here catches. Its expected value is a literal read from the dump or a
property; never a recorded reply, and never the step's own statement run on the unconverted database.
"""

from contextlib import closing
from pathlib import Path
import json
import shutil
import sqlite3

import pytest

from pydantic import TypeAdapter

from feedbax.contracts.canonical_json import canonical_json_v1_bytes
from feedbax.contracts.jobs import JobFailure
from feedbax.contracts.refusal import Refused
from feedbax.host import frames, ladder, logs
from feedbax.host.store import Store, jobs_written_to_store
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.store_format import STORE_FORMAT
from tests.support.host_v18 import restored as restored_v18
from tests.support.store_results import publish_result

FIXTURE = Path(__file__).parent / "fixtures" / "host_ladder"
HOST = Path("local-home", "state", "host")
PROJECT = "external-2dc5de466b347c9205dcd326a8da934bd30aaa80df2ff8afbe0c14cbc76aea44"
PRODUCER = "5a72f4fe31584b099a0e6d7edb0b9ee3"
LIVE_EVALUATE = "518dfb06dc824929a593ba470317c165"
ORDINARY_EVALUATE = "30289faa9cbe4ba4915abc4ba6829b08"
RESUMED = "9c8c565595f94fcfbc11306212a657bf"
FAILING = "failing"


def _restored(root: Path) -> Path:
    """The fixture's database at `root`, at the version the code before the ladder left it."""
    def text(path: Path) -> str:
        return path.read_text().replace("@ROOT@", str(root))

    host = root / HOST
    shutil.copytree(FIXTURE / "projects", root / "projects")
    # These tests read only its checkpoints, whose records are the same at every Store format.
    store = root / "projects" / "ladder" / "results" / "store.json"
    store.write_bytes(canonical_json_v1_bytes(json.loads(store.read_text()) | {"format": STORE_FORMAT}))
    shutil.copytree(FIXTURE / "deliveries", host / "deliveries")
    for path in (host / "deliveries").rglob("*"):
        if path.is_file():
            path.write_text(text(path))
    database = host / "host.sqlite"
    with closing(sqlite3.connect(database)) as db:
        db.executescript(text(FIXTURE / "host.sql"))
        assert db.execute("PRAGMA user_version").fetchone()[0] == 0
    return database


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


def test_a_database_written_before_the_ladder_converts_to_the_schema_of_a_new_one_and_keeps_its_jobs(tmp_path):
    """Caught: a job that writes to a Store lost, or one that writes to none kept, which no collection could name."""
    database = _restored(tmp_path)
    host = Store(database)
    with closing(host.db):
        assert {
            job["id"]: (job["state"], job["submitted_at_ms"], job["ended_at_ms"])
            for job in host.jobs(project=None, request=None, job_id=None, include_launch=False)
        } == {
            PRODUCER: ("interrupted", 1796962660347, 1796962666788),
            LIVE_EVALUATE: ("succeeded", 1796962660350, 1796962675848),
            ORDINARY_EVALUATE: ("succeeded", 1796962660351, 1796962676694),
            RESUMED: ("succeeded", 1796962666887, 1796962671694),
        }
        for update, root in ((6, PRODUCER), (8, RESUMED)):
            exported = host.checkpoint_for_export(
                job_id=RESUMED, project=PROJECT, manifest_root=str(tmp_path / "projects/ladder/results"), update=update,
            )
            assert exported["completed_updates"] == update
            assert exported["checkpoint_root"] == str(tmp_path / "projects/ladder/results/checkpoints" / root)
        directory = database.parent / frames.DIRECTORY
        for job, updates in ((PRODUCER, 4), (RESUMED, 8)):
            frame = frames.latest(host.db, directory, job)
            assert (frame["job_id"], frame["completed_updates"], "trajectory" in frame) == (job, updates, True)
        assert frames.latest(host.db, directory, ORDINARY_EVALUATE) is None
        frames.path(directory, RESUMED).unlink()
        assert frames.latest(host.db, directory, RESUMED)["job_id"] == PRODUCER
        assert not host.db.execute("SELECT 1 FROM events WHERE kind='frame' AND data LIKE '%trajectory%'").fetchall()
        assert logs.read(database.parent / logs.DELIVERIES / FAILING)["text"].splitlines() == ["out line", "err line"]
        converted = _schema(host.db)
    new = Store(tmp_path / "new.sqlite")
    with closing(new.db):
        assert converted == _schema(new.db)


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
    database = _restored(tmp_path)
    with pytest.raises(Refused) as refused:
        jobs_written_to_store(database, "store", since=None, until=None)
    assert refused.value.refusals[0].code == "host_database_unconverted"


def test_a_train_queued_under_the_earlier_launch_ends_with_an_outcome_that_says_to_run_it_again(tmp_path):
    database = _restored(tmp_path)
    with closing(sqlite3.connect(database)) as db, db:
        db.execute(
            """INSERT INTO jobs(id, project, request, launch, slot, data, state)
               SELECT 'queued-train', project, request, launch, slot, data, 'queued' FROM jobs WHERE id=?""",
            (PRODUCER,),
        )
    host = Store(database)
    with closing(host.db):
        (job,) = host.jobs(project=None, request=None, job_id="queued-train", include_launch=False)
        assert (job["state"], job["outcome"]["error"]["code"]) == ("failed", "admitted_by_earlier_release")
        assert job["ended_at_ms"] is not None


def test_a_collected_attempts_row_is_deleted_and_its_continuation_kept(tmp_path):
    database = _restored(tmp_path)
    with closing(sqlite3.connect(database)) as db, db:
        db.execute(
            """INSERT INTO jobs(id, project, request, launch, slot, data, state)
               SELECT 'collected', project, request, launch, slot, json_set(data, '$.collected_train', json('true')),
                      'stopped' FROM jobs WHERE id=?""",
            (PRODUCER,),
        )
        db.execute("INSERT INTO events(job, project, kind, data, time) SELECT 'collected', project, 'terminal', '{}', 0 FROM jobs WHERE id=?", (PRODUCER,))
        db.execute(
            """INSERT INTO jobs(id, project, request, launch, slot, continues, data, state)
               SELECT 'continuation', project, request, launch, slot, 'collected', data, 'succeeded' FROM jobs WHERE id=?""",
            (PRODUCER,),
        )
        db.execute("INSERT INTO edges(job, parent, publication, satisfied) VALUES (?, 'collected', '', 1)", (ORDINARY_EVALUATE,))
    host = Store(database)
    with closing(host.db):
        assert host.jobs(project=None, request=None, job_id="collected", include_launch=False) == []
        (continuation,) = host.jobs(project=None, request=None, job_id="continuation", include_launch=False)
        assert continuation["continues"] is None
        (evaluate,) = host.jobs(project=None, request=None, job_id=ORDINARY_EVALUATE, include_launch=False)
        assert "collected" not in {edge["job_id"] for edge in evaluate["edges"]}
        assert host.db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_a_reuse_of_a_collected_attempt_keeps_its_reservation(tmp_path):
    database = _restored(tmp_path)
    with closing(sqlite3.connect(database)) as db, db:
        # The ordinary Evaluate stands for a collected attempt's row, which a later admission reused.
        db.execute(
            "UPDATE jobs SET data=json_set(data, '$.collected_evaluate', json('true')) WHERE id=?", (ORDINARY_EVALUATE,),
        )
        db.execute(
            """INSERT INTO jobs(id, project, request, launch, slot, data, state, outcome)
               SELECT 'reused', project, request, launch, slot, json_remove(data, '$.collected_evaluate'), 'reused',
                      json_object('outcome', 'reused', 'retained_attempt', id) FROM jobs WHERE id=?""",
            (ORDINARY_EVALUATE,),
        )
        db.execute(
            """INSERT INTO deferred_reuses(job, attempt, receipt, policy, threshold_seconds, roots, confirmed)
               SELECT 'reused', id, json_extract(outcome, '$.store_success'), 'selected', 0, '{}', 1
               FROM jobs WHERE id=?""",
            (ORDINARY_EVALUATE,),
        )
    host = Store(database)
    with closing(host.db):
        assert host.jobs(project=None, request=None, job_id=ORDINARY_EVALUATE, include_launch=False) == []
        (reused,) = host.jobs(project=None, request=None, job_id="reused", include_launch=False)
        assert (reused["state"], reused["outcome"]["retained_attempt"]) == ("reused", ORDINARY_EVALUATE)
        assert [tuple(row) for row in host.db.execute("SELECT attempt FROM deferred_reuses WHERE job='reused'")] == [(ORDINARY_EVALUATE,)]
        assert host.db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_a_continuation_in_the_new_launch_form_of_an_old_form_attempt_is_read_at_each_update(tmp_path):
    """Caught: export and live placement refusing a Train lineage whose continuation was launched in the form without
    `spec` while the attempt it resumes was launched with it, as a continuation that changed its bound input."""
    import json

    from feedbax.persistence.checkpoint_selection import CheckpointSelection

    database = _restored(tmp_path)
    host = Store(database)
    with closing(host.db):
        launch = json.loads(host.get(RESUMED)["launch"])
        del launch["payload"]["spec"]
        with host.db:
            host.db.execute("UPDATE jobs SET launch=? WHERE id=?", (json.dumps(launch), RESUMED))
        root = tmp_path / "projects/ladder/results"
        for update, attempt in ((6, PRODUCER), (8, RESUMED)):
            exported = host.checkpoint_for_export(job_id=RESUMED, project=PROJECT, manifest_root=str(root), update=update)
            assert exported["checkpoint_root"] == str(root / "checkpoints" / attempt)
        bound = host._completion_candidate(PRODUCER, CheckpointSelection((6, 8), False), tip=RESUMED).binding
        assert [member["producer_job_id"] for member in bound["checkpoint_selection"]["members"]] == [PRODUCER, RESUMED]


def test_a_train_continued_from_a_completion_keeps_its_predecessor(tmp_path):
    database = _restored(tmp_path)
    completion = {
        "producer_job_id": PRODUCER, "request_id": "train:predecessor",
        "checkpoint": {"completed_updates": 8}, "receipt": {}, "binding_sha256": "0" * 64, "files": [],
    }
    with closing(sqlite3.connect(database)) as db, db:
        db.execute(
            """INSERT INTO jobs(id, project, request, launch, slot, data, state)
               SELECT 'continuation', project, request, launch, slot, data, 'succeeded' FROM jobs WHERE id=?""",
            (RESUMED,),
        )
        db.execute(
            "INSERT INTO edges VALUES ('continuation', ?, '', 1, 1, ?)",
            (PRODUCER, json.dumps({"dependency_job_id": PRODUCER, "completion": completion})),
        )
    host = Store(database)
    with closing(host.db):
        (job,) = host.jobs(project=None, request=None, job_id="continuation", include_launch=False)
        assert job["data"]["checkpoint_source"] == {
            "job_id": PRODUCER, "request_id": "train:predecessor", "completed_updates": 8,
        }


def test_held_outputs_are_emptied_and_an_evaluate_queued_under_the_earlier_launch_ends_to_be_run_again(tmp_path):
    database = _restored(tmp_path)
    with closing(sqlite3.connect(database)) as db, db:
        db.execute(
            """INSERT INTO jobs(id, project, request, launch, slot, data, state)
               SELECT 'queued-evaluate', project, request, launch, slot, data, 'queued' FROM jobs WHERE id=?""",
            (ORDINARY_EVALUATE,),
        )
        db.execute(
            """INSERT INTO edges(job, parent, publication, satisfied, authenticated_completion, binding)
               SELECT 'queued-evaluate', parent, publication, satisfied, authenticated_completion, binding
               FROM edges WHERE job=?""",
            (ORDINARY_EVALUATE,),
        )
        db.execute("INSERT INTO held_outputs VALUES ('store', 'analyze:held', ?, ?, 4)", (FAILING, "ab" * 32))
    host = Store(database)
    with closing(host.db):
        (job,) = host.jobs(project=None, request=None, job_id="queued-evaluate", include_launch=False)
        assert (job["state"], job["outcome"]["error"]["code"]) == ("failed", "admitted_by_earlier_release")
        assert host.db.execute("SELECT count(*) FROM held_outputs").fetchone()[0] == 0
        # The ended Evaluate may run again, so the ladder records the Train it reads; a succeeded job reads nothing.
        assert host.db.execute("SELECT request FROM job_reads WHERE job='queued-evaluate'").fetchall() == host.db.execute(
            "SELECT producer.request FROM edges JOIN job_requests producer ON producer.job=edges.parent WHERE edges.job=?",
            (ORDINARY_EVALUATE,),
        ).fetchall()
        assert host.db.execute("SELECT count(*) FROM job_reads WHERE job=?", (ORDINARY_EVALUATE,)).fetchone()[0] == 0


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
        live = {job for (job,) in db.execute(
            "SELECT id FROM jobs WHERE state IN ('queued', 'assigned', 'running', 'stopping') AND NOT before_conversion"
        )}
        kept = {job for (job,) in db.execute("SELECT id FROM jobs WHERE NOT before_conversion AND store_id IS NOT NULL")}
    host = Store(database)
    with closing(host.db):
        marked = {job for (job,) in host.db.execute("SELECT id FROM jobs WHERE seen_at_ms IS NOT NULL")}
        unended = {job for (job,) in host.db.execute("SELECT id FROM jobs WHERE ended_at_ms IS NULL")}
        records = host.db.execute("SELECT count(*) FROM records WHERE key LIKE 'activity/seen/%'").fetchone()[0]
        listed = host.activity(project=None, after=None, limit=len(kept))
    assert seen & kept and marked == seen & kept
    assert unended == live
    assert records == len(seen - kept)
    assert {job["id"] for job in listed["jobs"]} == kept - marked


def test_step_19_forgets_what_names_no_store_or_attempt_and_the_progress_of_ended_jobs(tmp_path):
    """Caught: an ended job that names no Store kept though no collection can name it, or deleted though its launch
    writes to a Store that holds its result; an address's request kept with no attempt at it, or deleted with one; or
    progress events kept for an ended job, or deleted for a Train that did not succeed."""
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
    host = Store(database)
    with closing(host.db):
        db = host.db
        assert not db.execute("SELECT 1 FROM jobs WHERE id='bare'").fetchall()
        assert not db.execute("SELECT 1 FROM job_requests WHERE job='bare' UNION ALL SELECT 1 FROM events WHERE job='bare'").fetchall()
        assert db.execute("SELECT store_id FROM jobs WHERE id='stored'").fetchone()[0] == store.read_store_id()
        assert {tuple(row) for row in db.execute("SELECT project, root, address FROM address_requests")} == addressed
        progress = {job for (job,) in db.execute("SELECT DISTINCT job FROM events WHERE kind='progress'")}
        assert {"t1", "t2", "t3", "t4", "t5"} <= progress
        assert not progress & {"e1", "e1b", "e1c", "e2", "l1", "t1b"}

