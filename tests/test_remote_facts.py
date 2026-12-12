"""Remote facts read every attempt a Store on this Mac holds, whatever its Store kept of it."""

from uuid import uuid4

import pytest

from feedbax.contracts.store_closure import StoreClosureRef
from feedbax.contracts.execution_target import ExecutionTargets
from feedbax.contracts.jobs import JobStatus, RemoteHeldAttempt, RemoteRunsState
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.web.services.remote_runs import remote_facts

REQUEST = "train:" + "a" * 64


def _interrupted(attempt: str) -> dict:
    """An attempt as a machine last reported it: interrupted after it published checkpoints up to update 1150."""
    return {
        "id": attempt, "project": "project", "store_id": None, "request": REQUEST, "slot": "gpu", "state": "interrupted",
        "stop_mode": None, "delivery": 1, "worker_pid": None, "submitted_at_ms": 1, "ended_at_ms": 2,
        "data": {"run_key": "train", "stage_id": "train", "scenario_id": "default", "label": "Train", "coordinates": {}}, "progress": {"fraction": 0.5, "completed": 1150, "total": 2300},
        "outcome": None, "checkpoint": {"completed_updates": 1150}, "phase": None, "train_entry": None,
        "train_entry_error": None, "continues": None, "continued": False, "edges": [],
    }


@pytest.mark.parametrize("store_kept", ["no entry", "no Store", "an unreadable entry"])
def test_an_attempt_whose_store_holds_no_checkpoint_reads_with_none(tmp_path, store_kept):
    """Caught: the Service failed to start because a collected attempt's Store had no checkpoint of it."""
    store = tmp_path / "store"
    if store_kept != "no Store":
        provider = ImmutableArtifactBlobProvider(store)
        provider.store_id
    if store_kept == "an unreadable entry":
        closure = StoreClosureRef(roots=(provider.store_object(b"not an entry"),)).model_dump(mode="json")
        assert provider.compare_and_swap_ref("jobs/lost", expected=None, replacement=closure)
    state = RemoteRunsState(
        version=1, catalog_version=0, catalog=ExecutionTargets(default="local", targets=()),
        machines=[], queued=[], openings=[], cursors=[],
        held=[RemoteHeldAttempt(session_id=uuid4(), store=str(store), attempt=_interrupted("lost"))],
    )

    (facts,) = remote_facts(state)[("project", str(store))].values()

    (attempt,) = facts.attempts
    if store_kept == "an unreadable entry":
        assert (attempt.status, attempt.can_resume, attempt.allowed_actions) == (JobStatus.CORRUPT, False, [])
        return
    assert (attempt.status, attempt.can_resume) == (JobStatus.INTERRUPTED, False)
    assert attempt.progress is not None and attempt.progress.completed == 0
    assert store.exists() == (store_kept == "no entry"), "a read creates no Store"
