"""The Host forgets a job when its result leaves the Store, and an ended job's progress events when it ends."""

from contextlib import closing
from datetime import UTC, datetime
import sqlite3
import time

from feedbax.host.protocol import EVALUATE_ENTRYPOINT, TRAINING_ENTRYPOINT
from feedbax.host.store import Store, dump
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.collection import apply_collection, keep_plan
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.liveness import Days, forget_on_host, plan_collection
from tests.support.host_rows import insert_jobs
from tests.support.store_results import publish_result

DAY_MS = 86_400_000
COLUMNS = "id, project, request, launch, slot, data, state, store_id, ended_at_ms, seen_at_ms, checkpoint"


def _ids(db: sqlite3.Connection, sql: str) -> set[str]:
    return {value for (value,) in db.execute(sql)}


def test_a_collection_makes_the_host_forget_the_jobs_whose_results_left_and_keeps_those_it_must(tmp_path):
    """Caught: a collected attempt's job, events, edges, address or a machine run's seen record left on the Host for
    good, a resumable one included, whose checkpoint left the Store with it; a job forgotten that has not ended, is not
    seen, made no result and ended within the keep period, made none and holds the checkpoint a Resume would continue,
    or still answers a request whose result the Store holds; or an unseen job never forgotten once it is seen."""
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    for index, title in enumerate(("kept", "dropped", "unseen", "resumable", "live", "machine", "pair")):
        publish_result(store, title, f"{title}-1", float(index))
    publish_result(store, "pair kept", "pair-2", 9.0)
    store_id = store.read_store_id()
    host = Store(tmp_path / "host.sqlite")
    now = int(time.time() * 1000)
    rows = {
        "kept-1": ("succeeded", now, now, None), "dropped-1": ("succeeded", now, now, None),
        "unseen-1": ("succeeded", now, None, None), "resumable-1": ("failed", now, now, dump({"completed_updates": 2})),
        "live-1": ("queued", None, None, None), "failed-old": ("failed", now - 30 * DAY_MS, now - 30 * DAY_MS, None),
        "failed-new": ("failed", now, now, None),
        "resumable-old": ("failed", now - 30 * DAY_MS, now - 30 * DAY_MS, dump({"completed_updates": 2})),
    }
    with host.db:
        insert_jobs(host.db, COLUMNS, [
            (job, "p", f"evaluate:{job}", "{}", "compute", "{}", state, store_id, ended, seen, checkpoint)
            for job, (state, ended, seen, checkpoint) in rows.items()
        ])
        host.db.execute(
            "INSERT INTO jobs(id, project, launch, slot, data, state, store_id, ended_at_ms, seen_at_ms) "
            "VALUES ('pair', 'p', '{}', 'compute', '{}', 'succeeded', ?, ?, ?)",
            (store_id, now, now),
        )
        host.db.executemany(
            "INSERT INTO job_requests(job, request, custody, attempt, outcome) VALUES ('pair', ?, 'kept', ?, '{\"receipt\":{}}')",
            [("evaluate:a", "pair-1"), ("evaluate:b", "pair-2")],
        )
        host.db.execute(
            """UPDATE job_requests SET outcome='{"receipt":{}}' WHERE job IN
               ('kept-1','dropped-1','unseen-1','resumable-1','live-1')"""
        )
        host.db.executemany(
            "INSERT INTO events(job, project, kind, data, time) VALUES (?, 'p', 'phase', '{}', 0)",
            [("dropped-1",), ("kept-1",)],
        )
        host.db.execute(
            "INSERT INTO edges(job, parent, request, publication, satisfied) VALUES ('failed-new', 'dropped-1', 'evaluate:dropped-1', '', 1)"
        )
        host.db.executemany(
            "INSERT INTO attempt_addresses VALUES ('p', 'root', ?, ?)",
            [("only-dropped", "dropped-1"), ("shared", "dropped-1"), ("shared", "kept-1")],
        )
        host.db.executemany(
            "INSERT INTO address_requests VALUES ('p', 'root', ?, 'evaluate:x')", [("only-dropped",), ("shared",)],
        )
        host.db.executemany(
            "INSERT INTO records VALUES (?, '{\"seen\":true}')",
            [("activity/seen/machine-1",), ("activity/seen/machine-2",)],
        )

    kept = {SuccessView(store).read_attempt(attempt).receipt.request.id for attempt in ("kept-1", "pair-2")}
    plan = plan_collection(store, stated=kept, keep=Days(0))
    applied = apply_collection(
        store, keep_plan(store, plan), source="test", stated=kept, keep=Days(0), keep_removed=Days(14),
    )
    collected = {item.attempt for item in applied.record.plan.attempts}
    assert collected == {"dropped-1", "unseen-1", "resumable-1", "live-1", "machine-1", "pair-1"}
    forget_on_host(host, store, collected, keep=Days(14))

    db = host.db
    assert _ids(db, "SELECT id FROM jobs") == {"kept-1", "unseen-1", "live-1", "failed-new", "resumable-old", "pair"}
    assert _ids(db, "SELECT attempt FROM job_requests WHERE job='pair'") == {"pair-2"}
    for table in ("events", "job_requests", "attempt_addresses"):
        assert _ids(db, f"SELECT job FROM {table}") <= _ids(db, "SELECT id FROM jobs"), table
    assert not db.execute("SELECT 1 FROM edges WHERE parent='dropped-1' OR job='dropped-1'").fetchall()
    assert _ids(db, "SELECT address FROM address_requests") == {"shared"}
    assert _ids(db, "SELECT key FROM records") == {"activity/seen/machine-2"}

    host.see(["unseen-1"])
    forget_on_host(host, store, (), keep=Days(14), now=datetime.now(UTC))
    assert "unseen-1" not in _ids(db, "SELECT id FROM jobs")


def test_a_job_that_ends_keeps_no_progress_events_unless_it_is_a_train_that_did_not_succeed(tmp_path):
    """Caught: an ended Evaluate's or a succeeded Train's progress events kept for good, though its row holds its latest
    progress; or a stopped Train's deleted, though they are its metric history until it is resumed."""
    host = Store(tmp_path / "host.sqlite")
    managed = {"canonical_request": {}, "manifest_root": str(tmp_path / "store")}
    launches = {
        "evaluate": dump({"warm_entrypoint": EVALUATE_ENTRYPOINT, "payload": managed}),
        "train": dump({"warm_entrypoint": TRAINING_ENTRYPOINT, "payload": managed}),
    }
    with host.db:
        insert_jobs(host.db, "id, project, request, launch, slot, data, state", [
            (job, "p", f"{job}:request", launches[job], "compute", "{}", "running") for job in launches
        ])
        host.db.executemany(
            "INSERT INTO events(job, project, kind, data, time) VALUES (?, 'p', 'progress', '{}', 0)",
            [(job,) for job in launches for _ in range(3)],
        )
        for job in launches:
            host.finished(host.get(job), {"outcome": "stopped"})
    assert _ids(host.db, "SELECT job FROM events WHERE kind='progress'") == {"train"}


def test_the_host_deletes_the_deliveries_of_a_job_it_forgets(private_inline_host):
    """Caught: a forgotten job's log and worker files left on disk, where no row names them."""
    client = private_inline_host
    now = int(time.time() * 1000)
    with closing(sqlite3.connect(client.root / "host.sqlite")) as db, db:
        insert_jobs(db, COLUMNS, [("gone", "p", "evaluate:gone", "{}", "compute", "{}", "failed", "store", now, now, None)])
    log = client.root / "deliveries" / "gone" / "1" / "log"
    log.parent.mkdir(parents=True)
    log.write_text("ran\n")
    assert client.forget("store", ["gone"])["forgotten"] == ["gone"]
    assert not (client.root / "deliveries" / "gone").exists()


def test_a_job_that_names_no_store_leaves_at_the_dismiss_after_the_one_that_saw_it(tmp_path):
    """Caught: an ended job that names no Store, which no collection can name, kept for good once seen; removed while
    it holds the checkpoint a Resume would continue; or removed by the Dismiss that saw it, with the event that tells
    the windows listing it."""
    host = Store(tmp_path / "host.sqlite")
    now = int(time.time() * 1000)
    with host.db:
        insert_jobs(host.db, COLUMNS, [
            (job, "p", f"evaluate:{job}", "{}", "compute", "{}", "failed", None, now, None, checkpoint)
            for job, checkpoint in (("gone", None), ("resumable", dump({"completed_updates": 2})), ("later", None))
        ])
    assert host.see(["gone", "resumable"]) == ["gone", "resumable"]
    assert _ids(host.db, "SELECT job FROM events WHERE kind='seen'") == {"gone", "resumable"}
    host.db.execute("UPDATE jobs SET seen_at_ms = seen_at_ms - 1")
    host.see(["later"])
    assert _ids(host.db, "SELECT id FROM jobs") == {"resumable", "later"}


def test_a_submission_that_gets_no_job_at_an_address_writes_no_address(tmp_path):
    """Caught: an address row written for a run that got no job, which nothing reads; or an address with an attempt
    whose request a later submission changes left with its earlier request, or its job not told."""
    from feedbax.host.protocol import Job, Launch
    from feedbax.host.records import AdmissionItem

    host = Store(tmp_path / "host.sqlite")
    data = {"manifest_root": "root"}

    def submit(token: str, runs: dict[str, str], *items: AdmissionItem) -> None:
        record = {"project": "p", "command": {"store": "root"}, "runs": {key: {"request_id": request} for key, request in runs.items()}}
        host.admit(token, [item.to_payload() for item in items], record)

    made = Job("made", "p", {"evaluate:made": "kept"}, Launch(("/bin/true",)), data=data | {"run_key": "made"})
    submit("first", {"made": "evaluate:made", "refused": "evaluate:refused"},
           AdmissionItem("made", made), AdmissionItem("refused", disposition="rejected", reason="refused"))
    addresses = "SELECT address || '=' || request FROM address_requests"
    assert _ids(host.db, addresses) == {"made=evaluate:made"}
    submit("second", {"made": "evaluate:changed"}, AdmissionItem("made", disposition="rejected", reason="refused"))
    assert _ids(host.db, addresses) == {"made=evaluate:changed"}
    assert _ids(host.db, "SELECT job FROM events WHERE kind='redefined'") == {"made"}


def test_a_submission_leaves_with_the_last_job_it_made_and_one_that_made_none_at_the_next_start(tmp_path):
    """Caught: a submission's stored response kept after the last job it made left the Host, or deleted while one of
    its jobs is left, so that a second send of its token admits that job again; or a submission that made no job kept
    past the Host's next start, or deleted by it while it made a job the Host holds."""
    from feedbax.host.protocol import Job, Launch
    from feedbax.host.records import AdmissionItem

    host = Store(tmp_path / "host.sqlite")

    def job(name: str) -> AdmissionItem:
        return AdmissionItem(name, Job(name, "p", {f"evaluate:{name}": "kept"}, Launch(("/bin/true",))))

    made = host.admit("made", [job("a").to_payload(), job("b").to_payload()], {})
    host.admit("none", [AdmissionItem("refused", disposition="rejected", reason="refused").to_payload()], {})
    now = int(time.time() * 1000)
    with host.db:
        host.db.execute("UPDATE jobs SET store_id='store', state='failed', ended_at_ms=?, seen_at_ms=?", (now, now))
    tokens = "SELECT token FROM submissions"
    assert host.forget("store", ["a"])["forgotten"] == ["a"]
    assert host.admit("made", [job("a").to_payload(), job("b").to_payload()], {}) == made
    assert host.forget_jobless_submissions() == 1
    assert _ids(host.db, tokens) == {"made"}
    assert host.forget("store", ["b"])["forgotten"] == ["b"]
    assert _ids(host.db, tokens) == set()
