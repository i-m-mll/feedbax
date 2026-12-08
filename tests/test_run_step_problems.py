"""`feedbax run` with a Problem on one step."""

import json

import pytest

from feedbax.cli import main
from feedbax.contracts.project import Project
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.host import host_home, wait_until
from tests.test_canonical_evaluate_admission import _save_project
from tests.test_saved_light_run import _saved_light_definition


@pytest.fixture
def host(inline_host):
    return inline_host


def test_a_problem_on_one_step_refuses_only_that_step(host, tmp_path, monkeypatch, capsys):
    """Caught: one step's unbound `requires` refused every run of the project, and a step whose runs bind what it
    requires was still refused at admission as having "unresolved capabilities"."""
    monkeypatch.setenv("FEEDBAX_HOME", str(host_home(host)))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    host.policy(compute=2)
    definition = _saved_light_definition()
    definition["steps"] = {
        "train": definition["steps"]["train"],
        "bound": {
            "label": "Bound", "kind": "train", "base": {"step": "train"}, "requires": ["seed"],
            "sweep": {"axes": {"seed": {"values": {"a": {"patches": {"seed": {"value": 3, "op": "add"}}}}}}},
        },
        "unbound": {"label": "Unbound", "kind": "train", "base": {"step": "train"}, "requires": ["seed"]},
    }
    projects = tmp_path / "projects"
    folders = ProjectFolderService(projects)
    _save_project(folders, "partial", Project.model_validate(definition))

    assert main(["run", str(projects / "partial"), "--json"]) == 1
    captured = capsys.readouterr()
    problems = [json.loads(line) for line in captured.err.splitlines()]
    assert {(problem["step"], problem["path"]) for problem in problems} == {("unbound", "seed")}
    items = json.loads(captured.out)["items"]
    assert {json.loads(item["run_key"])[1]: item["disposition"] for item in items} == {
        "train": "admitted", "bound": "admitted",
    }, items
    project_id = folders.read_plan("partial", revision=None).project_id
    jobs = wait_until(lambda: (
        jobs if len(jobs := host.jobs(project=project_id)) == 2 and all(job["outcome"] for job in jobs) else None
    ))
    assert all(job["state"] == "succeeded" for job in jobs), [job["outcome"] for job in jobs]

    assert main(["run", str(projects / "partial"), "unbound", "--json"]) == 2
    assert [json.loads(line)["step"] for line in capsys.readouterr().err.splitlines()] == ["unbound"]
