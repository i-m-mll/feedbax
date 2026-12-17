"""An Evaluate of a synthesized controller runs when its Synthesize is reused from the Store."""

import pytest

from feedbax.examples import load_shipped_projects
from feedbax.planner.project_plan import RunKey
from tests.support.held_outputs import _definition, _session
from tests.support.host import token
from tests.support.inline_host import inline_host_at

pytest_plugins = ["tests.support.held_outputs"]


def _synthesized(*, keep: bool) -> dict:
    """The held-outputs project with its Evaluate reading a Synthesize, and keeping only ``summary`` unless ``keep``."""
    definition = _definition(True)
    shipped = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    definition["documents"]["objective"] = shipped["documents"]["simple-reaches-objective"]
    definition["steps"]["synthesize"] = {"label": "Synthesize", "kind": "synthesize", "base": {"inline": {
        "model": {"document": "point-mass"}, "task": {"document": "task"}, "objective": {"document": "objective"},
        "method": "feedbax.constant_parameters",
    }}}
    baseline = definition["steps"]["baseline"]
    baseline["inputs"] = {"subject": {"step": "synthesize"}}
    if not keep:
        baseline["keep"] = False
    return definition


def test_a_reader_has_its_not_kept_evaluate_of_a_reused_synthesize_run_again(inline_host, tmp_path, monkeypatch):
    """Caught: an Evaluate of a synthesized controller that runs again for a reader of an output it does not keep ends
    "Missing admitted producer" unless its Synthesize is admitted with it."""
    with _session(tmp_path, inline_host, monkeypatch, "demand-synth", definition=_synthesized(keep=False)) as session:
        first = session.submit("first", steps=("synthesize", "baseline"))
        assert {job["state"] for job in first.values()} == {"succeeded"}, first
        for name in ("readers", "again"):
            jobs = session.again(name)
            assert any(request.startswith("evaluate:") for request in jobs), jobs
            assert {job["state"] for job in jobs.values()} == {"succeeded"}, {
                request: job["outcome"] for request, job in jobs.items() if job["state"] != "succeeded"
            }


def _admit_alone(session, name: str, step: str) -> dict:
    """Admit only the row of ``step``, with nothing it reads selected, and return the submission."""
    state = session.client.app.state
    revision = session.client.post(f"/api/projects/{session.project}/op/readProject", json={}).json()["revision"]
    admission = state.job_service.admit_plan(
        state.project_folders,
        state.project_plan.read(session.project, revision=revision, steps={("default", step)}).settled,
        run_keys=[RunKey("default", step, "default")], token=token(f"{session.project}-{name}"),
    )
    return admission.model_dump(mode="json")


@pytest.mark.parametrize(("keep", "alone"), [(True, False), (False, False), (True, True)])
def test_an_evaluate_runs_on_a_synthesize_another_host_made(inline_host, tmp_path, monkeypatch, keep, alone):
    """Caught: an Evaluate due to run is rejected, "its input was made by an earlier Host", when the Store holds its
    Synthesize and the Host has no job for it; ``alone`` catches a receipt pinned only when the Synthesize is selected."""
    name = f"foreign-synth-{keep}-{alone}"
    definition = _synthesized(keep=keep)
    with _session(tmp_path, inline_host, monkeypatch, name, definition=definition) as session:
        first = session.submit("first", steps=("synthesize",))
        assert {job["state"] for job in first.values()} == {"succeeded"}, first
    with inline_host_at((tmp_path / "empty").resolve()) as empty, _session(
        tmp_path, empty, monkeypatch, name, definition=definition,
    ) as session:
        if alone:
            submission = _admit_alone(session, "second", "baseline")
            assert [item["disposition"] for item in submission["items"]] == ["admitted"], submission["items"]
        else:
            submission = session.admit("second", steps=("synthesize", "baseline", "analyze"))
            dispositions = {item["run_key"]: item["disposition"] for item in submission["items"]}
            assert dispositions['["default","synthesize","default"]'] == "reused", submission["items"]
            assert dispositions['["default","baseline","default"]'] == "admitted", submission["items"]
        jobs = session.settle({"items": [item for item in submission["items"] if item["disposition"] == "admitted"]})
        assert jobs and {job["state"] for job in jobs.values()} == {"succeeded"}, {
            request: job["outcome"] for request, job in jobs.items()
        }
