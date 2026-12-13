"""A machine that is off reads its succeeded jobs from what this controller collected: a collected result is a
success, and only a result that never arrived failed, which the controller's records say once the machine is off."""

from collections.abc import Iterator
from contextlib import closing, contextmanager
import json
import sqlite3
from pathlib import Path
from threading import Condition, Lock
from types import SimpleNamespace
from uuid import UUID

from feedbax.contracts.jobs import JobStatus
from feedbax.jobs import JobService
from feedbax.jobs import held_activity
from feedbax.orchestration.session import recorded_held
from feedbax.orchestration.venue_history import VenueHistory
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.web.services.remote_runs import StudioRemoteRuns

SESSION = UUID("6d1c2b8e-0000-4000-8000-000000000001")
TARGET = "runpod"
LOST = "The machine went off before the result reached this project."


class _Driver:
    def __init__(self, root: Path) -> None:
        self.root = root

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.root / "sessions.sqlite3")) as db, db:
            yield db


class _LocalHost:
    def record_get_many(self, keys):
        return {}


def _succeeded(store: ImmutableArtifactBlobProvider, job: str) -> dict:
    """A machine's succeeded Train, whose receipt is an object of ``store`` that no ref names."""
    receipt = store.store_object(f"receipt of {job}".encode())
    return {
        "id": job, "project": "p", "request": f"train:{job}", "state": "succeeded", "continues": None,
        "continued": False, "checkpoint": None, "delivery": None,
        "submitted_at_ms": 1, "ended_at_ms": 2, "edges": [], "stop_mode": None,
        "phase": {"phase": "finalizing", "at_ms": 2}, "data": {"run_key": f"row-{job}", "label": job, "stage_id": "train", "scenario_id": "s", "coordinates": {}},
        "outcome": {
            "outcome": "succeeded", "receipt": {"manifest_id": job, "manifest_sha256": receipt.sha256},
            "store_success": receipt.model_dump(mode="json"),
        },
    }


def test_an_off_machine_reads_a_collected_success_as_succeeded_and_an_uncollected_one_as_failed(tmp_path):
    """Caught: a Train whose result reached the project read as lost once its machine is off, or a result that
    never arrived read as a success."""
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    collected, lost = _succeeded(store, "collected"), _succeeded(store, "lost")
    driver = _Driver(tmp_path)
    history = VenueHistory(driver)
    with driver.connection() as db:
        db.execute("CREATE TABLE session_delegations(session TEXT, token TEXT, request TEXT, submission TEXT)")
        db.execute(
            "INSERT INTO session_delegations VALUES (?, ?, ?, NULL)",
            (str(SESSION), str(SESSION), json.dumps({"project": "p", "local_store": str(store.root)})),
        )
        snapshot = {"cursor": {"instance": "stream", "position": 2}, "jobs": [collected, lost]}
        db.execute("INSERT INTO session_observations VALUES (?, 'stream', 2, ?)", (str(SESSION), json.dumps(snapshot)))
    history.record_custody(SESSION, collected, store=store.root, sha256=collected["outcome"]["store_success"][0])

    remote = object.__new__(StudioRemoteRuns)
    remote._composed, remote._lock, remote._version = SimpleNamespace(history={TARGET: history}), Lock(), 0
    remote._changed = Condition(remote._lock)
    local = object.__new__(JobService)
    local.host = _LocalHost()
    record = SimpleNamespace(phase="closed", launch=SimpleNamespace(request=SimpleNamespace(target=TARGET, id=SESSION)))

    statuses = {job.job_id: job.status for job in remote._archived(local, record, None).jobs}
    assert statuses["collected"] == JobStatus.SUCCEEDED
    remote._archived(local, record, None)
    (held,) = recorded_held(tmp_path, "p", store.root)
    shown = held_activity(held.attempt, held.store)
    assert (shown.job_id, shown.status, shown.reason) == ("lost", JobStatus.FAILED, LOST)
