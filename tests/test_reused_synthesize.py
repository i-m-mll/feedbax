"""An Evaluate of a synthesized controller runs when its Synthesize is reused from the Store."""

import pytest

from feedbax.examples import load_shipped_projects
from tests.support.held_outputs import _definition, _session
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


@pytest.mark.parametrize("keep", [True, False])
def test_an_evaluate_runs_on_a_synthesize_another_host_made(inline_host, tmp_path, monkeypatch, keep):
    """Caught: an Evaluate due to run is rejected, "its input was made by an earlier Host", when the Store holds its
    Synthesize and the Host has no job for it."""
    name = f"foreign-synth-{keep}"
    definition = _synthesized(keep=keep)
    with _session(tmp_path, inline_host, monkeypatch, name, definition=definition) as session:
        first = session.submit("first", steps=("synthesize",))
        assert {job["state"] for job in first.values()} == {"succeeded"}, first
    with inline_host_at((tmp_path / "empty").resolve()) as empty, _session(
        tmp_path, empty, monkeypatch, name, definition=definition,
    ) as session:
        submission = session.admit("second", steps=("synthesize", "baseline", "analyze"))
        assert [item["disposition"] for item in submission["items"]][:2] == ["reused", "admitted"], submission["items"]
        jobs = session.settle(submission)
        assert {job["state"] for job in jobs.values()} == {"succeeded"}, {
            request: job["outcome"] for request, job in jobs.items()
        }
