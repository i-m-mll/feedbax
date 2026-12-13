"""A not-kept Evaluate of a trained Model is settled for its reader when its Train is reused from the Store."""

import pytest

from tests.support.held_outputs import _definition, _session
from tests.support.managed_train_fixture import managed_train_project

pytest_plugins = ["tests.support.held_outputs"]


def _trained(checkpoint: str | dict) -> dict:
    """The held-outputs project with its not-kept Evaluate reading ``checkpoint`` of a Train that saves every update."""
    definition = _definition(True)
    trained = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    definition["documents"] |= trained["documents"]
    definition["steps"]["train"] = trained["steps"]["train"]
    definition["steps"]["train"]["base"]["inline"]["training_config"]["checkpoints"] = [{"every": 1}]
    baseline = definition["steps"]["baseline"]
    baseline["inputs"] = {"subject": {"step": "train", "checkpoint": checkpoint}}
    baseline["base"]["inline"]["params"].pop("input_bindings", None)
    baseline["keep"] = False
    return definition


@pytest.mark.parametrize("checkpoint", ["last", {"at": 1}], ids=["last", "update"])
def test_a_reader_has_its_not_kept_evaluate_of_a_reused_train_settled(inline_host, tmp_path, monkeypatch, checkpoint):
    """Caught: a reserved Evaluate of a reused Train's checkpoint is blocked, "Missing admitted producer", or reused,
    by the route its subject arrived on: pinned in its launch or bound on a completion edge."""
    name = f"demand-train-{checkpoint if isinstance(checkpoint, str) else checkpoint['at']}"
    with _session(tmp_path, inline_host, monkeypatch, name, definition=_trained(checkpoint)) as session:
        first = session.submit("first", steps=("train", "baseline"))
        assert {job["state"] for job in first.values()} == {"succeeded"}, {r: j["outcome"] for r, j in first.items()}
        for name in ("readers", "again"):
            jobs = session.again(name)
            assert any(request.startswith("evaluate:") for request in jobs), jobs
            assert {job["state"] for job in jobs.values()} == {"succeeded"}, (name, {
                request: job["outcome"] for request, job in jobs.items() if job["state"] != "succeeded"
            })
