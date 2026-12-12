"""An Analyze operation reads a Task variable it names by id, whether its Evaluate holds it as a trial coordinate or
records it as a field of its own."""

import numpy as np
from fastapi.testclient import TestClient

from feedbax.contracts.project import Project
from feedbax.host.light_jobs import dataset_member
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import open_stored_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.planner.project_plan import ElementKey, RunKey, compile_project
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.evaluate_condition_coordinates import DISTANCE, _project
from tests.support.host import job_row, token, wait_until
from tests.support.saved_project import save_project

FAR = "/v1/task/variable/far"
EVALUATE = RunKey("default", "rollout", "default")
ANALYZE = RunKey("default", "analyze", "default")


def _reading(operation: str, variable: str) -> dict:
    """The condition-coordinates project, with a Task variable ``far`` derived from the trial coordinate ``distance``,
    an Evaluate that keeps nothing but its summary, and an Analyze whose one operation reads ``variable``."""
    raw = _project()
    task = raw["documents"]["simple-reaches-task"]["payload"]
    task["variables"]["far"] = {
        "label": "Far", "type": {"base": "real", "dimensions": {"length": 1}}, "value": "distance + 1 m",
    }
    raw["steps"]["rollout"]["keep"] = False
    raw["documents"]["speed-analysis"]["payload"] |= {"views": {}, "operations": {"values": {
        "label": "Values", "operation": f"trial_variable_probe.{operation}",
        "inputs": {"states": {"input": "states"}}, "params": {"variable": variable},
    }}}
    return raw


def _items(plan) -> tuple[str, ...]:
    (binding,) = plan.elements[ElementKey(plan.row(ANALYZE).key, "values")].inputs["states"]
    return binding.items


def test_a_declared_task_variable_is_opened_and_read_whether_coordinate_or_field(
    trial_variable_bundle, inline_host, tmp_path, monkeypatch,
):
    """Caught: a reader of a Task variable its Evaluate records as a field of its own is not given that field, and
    its job fails though its plan passed; or a reader of a trial coordinate opens more than the summary."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    inline_host.policy(compute=1, light=1)

    def plan(variable):
        planned = compile_project(Project.model_validate(_reading("declared", variable)), trial_variable_bundle)
        assert not planned.diagnostics, planned.diagnostics
        return planned

    assert _items(plan("far")) == ("summary", FAR)
    assert _items(plan("distance")) == ("summary",)

    folders = ProjectFolderService(tmp_path, trial_variable_bundle)
    save_project(folders.root / "derived", Project.model_validate(_reading("declared", "far")))
    path = "/api/projects/derived"
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        revision = client.get(path).raise_for_status().json()["revision"]
        response = client.post(f"{path}/train-runs", json={
            "revision": revision, "token": token("derived"),
            "run_keys": [{"variant": "default", "step": step, "row": "default"} for step in ("rollout", "analyze")],
        })
        assert response.status_code == 202, response.text
        jobs = {}
        for item in response.json()["items"]:
            job = wait_until(lambda: (
                row if (row := job_row(inline_host, item["job_id"])) and row["outcome"] is not None else None
            ))
            assert job["state"] == "succeeded", job["outcome"]
            jobs[job["request"].partition(":")[0]] = job

    store = ImmutableArtifactBlobProvider(tmp_path / "derived" / "results")
    success = SuccessView(store)
    (values,) = success.read_attempt(jobs["analyze"]["id"]).receipt.products["values"]
    (summary,) = (item for item in success.read_attempt(jobs["evaluate"]["id"]).receipt.products["states"]
                  if item.name == "summary")
    with open_stored_dataset(store, dataset_member(summary)) as trials, \
            open_stored_dataset(store, dataset_member(values)) as read:
        np.testing.assert_allclose(
            np.asarray(read.data("value")).reshape(-1), (np.asarray(trials.data(DISTANCE)) + 1).reshape(-1),
        )


def test_a_task_variable_named_by_an_undeclared_setting_is_a_problem_at_compile(trial_variable_bundle):
    """Caught: an operation that reads a field its declaration does not name passes compile and fails in its job."""
    plan = compile_project(Project.model_validate(_reading("undeclared", "far")), trial_variable_bundle)
    (problem,) = [problem for problem in plan.diagnostics if problem.step == "analyze"]
    assert (problem.element, problem.path) == ("values", "payload.operations.values.params.variable")
    assert ElementKey(ANALYZE, "values") not in plan.elements
