from feedbax.host.store import Store
from feedbax.host_evidence import KeptHostEvidence
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.store_damage import clear_damage, record_damage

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
            store.db.execute(
                "INSERT INTO jobs(id, project, request, launch, slot, data, state) VALUES (?, 'p', ?, '{}', 'compute', '{}', 'stopped')",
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
            "jobs": [dict(row) | {"edges": [], "data": {}} for row in self.store.db.execute("SELECT id, request, state FROM jobs")],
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
