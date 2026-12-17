from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
import json
import sqlite3

from feedbax.contracts.project import Project
from feedbax.host import AdmissionItem, memory
from feedbax.host.client import HostClient
from feedbax.host.held_outputs import HeldOutputs
from feedbax.jobs import JobService, plan_attempt_key
from feedbax.host.store import Store
from feedbax.host_evidence import KeptHostEvidence
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.store_damage import clear_damage, record_damage
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.application_registry import application_registries, new_application_registry_bundle
from tests.support.host import admit, held_until_released, inline_job, job_row, token, wait_until
from tests.support.open_requests import PRODUCER, PROJECT, CountedHost, launch, open_requests
from tests.support.saved_project import save_project
from tests.support.saved_update_series import definition
from tests.support.host_rows import job_rows

TRAIN = "train:on-a-machine"


class _Host:
    """A Host that runs no job of the Train asked, which runs on a machine and holds checkpoints in this Store."""

    def jobs_snapshot(self, **_):
        return {
            "cursor": {"instance": "one", "position": 1}, "jobs": [], "requests": [TRAIN],
            "checkpoint_catalogs": {TRAIN: [2, 4]}, "finished_checkpoints": {}, "retained_checkpoints": {TRAIN: [0, 2]},
        }

    def touched_requests(self, **_):
        return {"cursor": {"instance": "one", "position": 1}, "requests": []}


def test_kept_evidence_gives_the_checkpoints_of_an_asked_train_with_no_job_here(tmp_path):
    """Caught: an Evaluate of a checkpoint held from a Train running on a machine waits for the Train, as the kept
    evidence dropped the checkpoints of an asked Train that has no job on this Host."""
    kept = KeptHostEvidence()
    for _ in range(2):
        snapshot = kept.read(_Host(), project="p", root=str(tmp_path), store_id=None, requests=[TRAIN])
        assert snapshot["checkpoint_catalogs"] == {TRAIN: [2, 4]}
        assert snapshot["retained_checkpoints"] == {TRAIN: [0, 2]}


EVALUATE = "evaluate:of-a-checkpoint"


class _DamagedHost:
    """A Host whose one finished Evaluate's checkpoint input compares as ``differences``, which change with no event."""

    def __init__(self):
        self.differences = {}

    def jobs_snapshot(self, **_):
        return {
            "cursor": {"instance": "one", "position": 1}, "requests": [EVALUATE],
            "jobs": [{"id": "evaluated", "request": EVALUATE, "state": "succeeded", "edges": [], "data": {}}],
            "checkpoint_differences": dict(self.differences),
        }

    def touched_requests(self, **_):
        return {"cursor": {"instance": "one", "position": 1}, "requests": []}


def test_kept_evidence_compares_checkpoints_again_after_the_store_records_damage(tmp_path):
    """Caught: a result whose checkpoint was damaged after its evidence was kept was reused, as the kept evidence kept
    its comparison with the Store's checkpoints, which changes with no Host event."""
    host, kept = _DamagedHost(), KeptHostEvidence()
    read = lambda: kept.read(host, project="p", root=str(tmp_path), store_id=None, requests=[EVALUATE])
    assert read()["checkpoint_differences"] == {}
    host.differences = {"evaluated": {"detail": "damaged"}}
    assert read()["checkpoint_differences"] == {}, "no damage is recorded, so the kept comparison stands"
    store = ImmutableArtifactBlobProvider(tmp_path)
    damaged = store.store_object(b"checkpoint")
    record_damage(store, damaged, ValueError("The bytes changed."), verifier="test")
    assert read()["checkpoint_differences"] == {"evaluated": {"detail": "damaged"}}
    host.differences = {}
    clear_damage(store, damaged.sha256)
    assert read()["checkpoint_differences"] == {}


TRAINED = "train:replaced"


def _database(path, *jobs: str) -> Store:
    """A new Host database at ``path``, holding one stopped job of ``TRAINED`` and its event for each of ``jobs``."""
    path.unlink(missing_ok=True)
    store = Store(path)
    with store.db:
        for job in jobs:
            job_rows(store.db).execute("INSERT INTO job_rows(id, project, request, launch, slot, data, state) VALUES (?, 'p', ?, '{}', 'compute', '{}', 'stopped')",
                (job, TRAINED),
            )
            store.db.execute(
                "INSERT INTO events(job, project, kind, data, time) VALUES (?, 'p', 'queued', '{}', 0)", (job,),
            )
    return store


class _ReplacedHost:
    """A Host over the database at a path, which can be replaced by a new one."""

    def __init__(self, store: Store):
        self.store = store

    def jobs_snapshot(self, **_):
        return {
            "cursor": {"instance": self.store.instance, "position": self.store.head()},
            "jobs": [dict(row) | {"edges": [], "data": {}} for row in job_rows(self.store.db).execute("SELECT id, request, state FROM job_rows")],
            "requests": [TRAINED],
        }

    def touched_requests(self, *, project, after, **_):
        self.store.event_head = self.store.head()
        return self.store.touched_requests(project=project, after=after)


def test_a_host_database_answers_a_cursor_of_the_database_it_replaced_with_read_again(tmp_path):
    """Caught: a reader of a replaced Host database is told only the events past its old position, and never learns
    of the jobs the new database holds before it."""
    path = tmp_path / "host.sqlite"
    old = _database(path, "a")
    cursor = old.cursor()
    old.db.close()
    new = _database(path, "b", "c")
    assert new.events(cursor, [], 10) == {"read_again": True, "cursor": new.cursor()}
    assert new.touched_requests(project="p", after=cursor) == {"read_again": True, "cursor": new.cursor()}
    assert new.events({"instance": new.instance, "position": 3}, [], 10)["read_again"], "a cursor past the head"
    assert [event["job_id"] for event in new.events(new.cursor() | {"position": 1}, [], 10)["events"]] == ["c"]


def test_kept_evidence_reads_again_when_the_host_database_is_replaced(tmp_path):
    """Caught: after the Host's database is replaced, the evidence kept from the old one stands for good."""
    path = tmp_path / "host.sqlite"
    host, kept = _ReplacedHost(_database(path, "a")), KeptHostEvidence()
    read = lambda: [job["id"] for job in kept.read(
        host, project="p", root=str(tmp_path), store_id=None, requests=[TRAINED],
    )["jobs"]]
    assert read() == ["a"]
    host.store.db.close()
    host.store = _database(path, "b")
    assert read() == ["b"]


def _evidence(snapshot) -> dict:
    """A snapshot's evidence, whatever the order of its jobs."""
    return {**snapshot, "jobs": sorted(snapshot["jobs"], key=lambda job: job["id"])}


type Write = Callable[[Store], object]


def _check_each_write(database, *, project: str, root: str, store_id: str, asked: dict[str, list[str]], script: dict[str, Write]) -> None:
    """Make each write of ``script``, and after it compare the evidence kept since before the first with evidence read
    from nothing, for each of the ``asked`` lists of requests, each of which a backend of its own keeps."""
    host = CountedHost(database)

    def read(kept: KeptHostEvidence, requests: list[str]) -> dict:
        return _evidence(kept.read(host, project=project, root=root, store_id=store_id, requests=requests))

    kept = {name: KeptHostEvidence() for name in asked}
    before = {name: read(kept[name], requests) for name, requests in asked.items()}
    for written, write in script.items():
        store = Store(database)
        with closing(store.db):
            write(store)
            store.db.commit()
        for name, requests in asked.items():
            assert read(kept[name], requests) == read(KeptHostEvidence(), requests), (name, written)
    assert all(read(kept[name], requests) != before[name] for name, requests in asked.items())


def _ingest(job: str, kind: str, **data) -> Write:
    return lambda store: store.ingest(store.get(job), kind, data)


_OWN = {
    "progress": {"fraction": 0.75, "completed": 3, "total": 4}, "phase": {"phase": "running", "elapsed_seconds": 1.0},
    "frame": {"completed_updates": 3}, "memory_use": {"predicted": 1, "measured": 1},
    memory.CLAIM_EVENT: {"claim": 1, "need": 1, "least": 1},
}
"""Each kind a worker reports that changes only its own job's row, with data of its form."""


def test_kept_evidence_equals_evidence_read_from_nothing_after_every_kind_of_write(tmp_path):
    """Caught: a kind of event listed as changing only its own job's row changes what a request that reads the job
    shows, such as its edge, its producer's row or a held output, and a window shows the old one for good."""
    opened = open_requests(tmp_path / "host", readers=4, ended=1, held=2)

    def job(store: Store, name: str, request: str, parent: str) -> None:
        store.insert_queued({
            "id": name, "project": PROJECT, "store_id": opened.store_id, "requests": {request: "kept"}, "slot": "compute",
            "launch": json.loads(launch(opened.store, 10)), "data": {"manifest_root": opened.store},
        }, None)
        store.db.execute(
            "INSERT INTO edges(job, parent, request, publication) SELECT ?1, ?2, request, 'key' FROM job_requests WHERE job=?2",
            (name, parent),
        )

    def bind(store: Store) -> None:
        store.db.execute(
            "UPDATE edges SET satisfied=1, authenticated_completion=1, binding='{\"bound\": 1}' WHERE job='reader-1'",
        )
        store.append(store.get("reader-1"), "dependency_bound", {"bound": 1})

    def submit(name: str, *items: tuple[AdmissionItem, str]) -> Write:
        return lambda store: store.admit(name, [item.to_payload() for item, _ in items], {
            "project": PROJECT, "continues": None, "command": {"store": opened.store}, "runs": {
                item.run_key: {"request_id": request} | (
                    {"reused_job_id": request.removeprefix("evaluate:")} if item.disposition == "reused" else {}
                ) for item, request in items
            },
        })

    def new(address: str, request: str) -> tuple[AdmissionItem, str]:
        made = replace(
            inline_job(f"{request.partition(":")[2]}-{address}", "pass", project=PROJECT, request=request),
            data={"run_key": address, "manifest_root": opened.store},
        )
        return AdmissionItem(address, made), request

    def reused(address: str, request: str) -> tuple[AdmissionItem, str]:
        return AdmissionItem(address, disposition="reused"), request

    def release(store: Store) -> None:
        held = HeldOutputs(store.db, tmp_path / "held")
        store.db.execute("DELETE FROM job_reads WHERE request='evaluate:held-0'")
        assert [released[1] for released in held.release()] == ["evaluate:held-0"]

    def hold(store: Store) -> None:
        source = tmp_path / "output"
        source.write_bytes(b"output")
        store.held.install(opened.store_id, PRODUCER, "out", "out", "producer", source, "ab" * 32, 6)
        store.finished(store.get("producer"), {"outcome": "succeeded"})

    script: dict[str, Write] = {
        "admit": lambda store: job(store, "late", "evaluate:late", "producer"),
        "start": lambda store: (
            store.db.execute("UPDATE jobs SET state='assigned' WHERE id='late'"), store.ingest(store.get("late"), "accepted", {}),
        ),
        **{kind: _ingest("producer", kind, **data) for kind, data in _OWN.items()},
        "host_resumed": lambda store: store.append(store.get("producer"), "host_resumed", {"seconds": 3}),
        "publication": _ingest("producer", "publication", key="key", checkpoint={"completed_updates": 2}),
        "bind": bind,
        "stop running": lambda store: store.stop(["late"], "checkpoint"),
        "stop queued": lambda store: store.stop(["reader-2"], "force"),
        "succeed with a held output": hold,
        "reuse": lambda store: store.finished(store.get("reader-0"), {"outcome": "reused", "retained_attempt": "ended-0"}),
        "fail": lambda store: store.finished(store.get("reader-3"), {"outcome": "failed"}),
        "dismiss": lambda store: store.see(["reader-3"]),
        "dismiss all": lambda store: store.see_all(PROJECT),
        "release": release,
        "admit again": lambda store: job(store, "again", "evaluate:reader-3", "producer"),
        "submit a new job": submit("new", new("row-held-1", "evaluate:late-2")),
        "submit a new job and a reuse": submit(
            "new and reused", new("row-new", "evaluate:late-3"), reused("row-held-1", "evaluate:held-1"),
        ),
        "submit a new job and attach a live one": submit(
            "new and attached", new("row-newer", "evaluate:late-4"), new("row-held-1", "evaluate:late-3"),
        ),
        "submit a reuse": submit("reused", reused("row-held-1", "evaluate:held-1")),
        "submit what is current": submit("unchanged", reused("row-held-1", "evaluate:held-1")),
    }
    readers = [f"evaluate:reader-{n}" for n in range(4)]
    _check_each_write(
        opened.database, project=PROJECT, root=opened.store, store_id=opened.store_id, script=script, asked={
            "readers": [*readers, "evaluate:late"], "summaries": [f"analyze:summary-{n}" for n in range(4)],
            "every request": [PRODUCER, *readers, "evaluate:late", "evaluate:held-0", "evaluate:held-1"],
        },
    )


def test_a_progress_event_of_a_train_changes_nothing_an_evaluate_waiting_on_its_checkpoints_shows(
    inline_host: HostClient, tmp_path,
):
    """Caught: what a waiting Evaluate shows of the update it waits for is derived from its Train's progress, whose
    events do not make a backend read the Evaluate again, so the window shows an old one."""
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    save_project(folders.root / "series", Project.model_validate(definition([{"at": 1}, {"at": 2}, {"at": 4}])))
    plan = folders.read_plan("series", revision=None)
    inline_host.policy(compute=1)
    release = tmp_path / "release"
    blocker = inline_job("occupy", held_until_released(release))
    admit(inline_host, blocker.id, blocker)
    wait_until(lambda: job_row(inline_host, blocker.id, "running"))
    database = tmp_path / "host.sqlite"
    try:
        items = JobService(inline_host, new_application_registry_bundle()).admit_plan(
            folders, plan, run_keys=tuple(run.key for run in plan.plan.runs), token=token("series"),
        ).items
        assert {item.disposition for item in items} == {"admitted"}
        with closing(sqlite3.connect(inline_host.root / "host.sqlite")) as live, closing(sqlite3.connect(database)) as copy:
            live.backup(copy)
        inline_host.stop([item.job_id for item in items], "force")
    finally:
        release.touch()
    requests = {run.kind: run.request_id for run in plan.plan.runs}
    # The shared Host can hold another test's job of the same Train request.
    admitted = {item.run_key: item.job_id for item in items}
    (train,) = [admitted[plan_attempt_key(run.key)] for run in plan.plan.runs if run.kind == "train"]
    root = str(plan.store_path)

    def start(store: Store) -> None:
        store.db.execute("UPDATE jobs SET state='assigned' WHERE id=?", (train,))
        store.ingest(store.get(train), "accepted", {})

    def waits(update: int) -> Write:
        def check(store: Store) -> None:
            snapshot = CountedHost(database).jobs_snapshot(
                project=plan.project_id, requests=[requests["evaluate"]], include_launch=True, checkpoint_progress_root=root,
            )
            (evaluate,) = [job for job in snapshot["jobs"] if job["request"] == requests["evaluate"]]
            assert evaluate["checkpoint_progress"]["pending"]["next_update"] == update
        return check

    _check_each_write(
        database, project=plan.project_id, root=root, store_id=ImmutableArtifactBlobProvider(root).read_store_id(),
        asked={"evaluate": [requests["evaluate"]], "both": sorted(requests.values())}, script={
            "start": start, "waits for the first": waits(2),
            **{kind: _ingest(train, kind, **data) for kind, data in _OWN.items()},
            "a saved update": _ingest(train, "publication", key="checkpoint:2", checkpoint={"completed_updates": 2}),
            "waits for the next": waits(4),
        },
    )
