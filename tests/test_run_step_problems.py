"""`feedbax run` with a Problem on one step."""

import json


from feedbax.contracts.project import Project
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.commands import command_on
from tests.support.host import wait_until
from tests.support.saved_project import save_project
from tests.support.saved_light_run import saved_light_definition
from tests.support.application_registry import application_registries
from tests.support.refusals import placed


def test_a_problem_on_one_step_refuses_only_that_step(inline_host, tmp_path, monkeypatch):
    """Caught: one step's unbound `requires` refused every run of the project, and a step whose runs bind what it
    requires was still refused at admission as having "unresolved capabilities"."""
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    inline_host.policy(compute=2)
    definition = saved_light_definition()
    definition["steps"] = {
        "train": definition["steps"]["train"],
        "bound": {
            "label": "Bound", "kind": "train", "base": {"step": "train"}, "requires": ["seed"],
            "sweep": {"axes": {"seed": {"values": {"a": {"patches": {"seed": {"value": 3, "op": "add"}}}}}}},
        },
        "unbound": {"label": "Unbound", "kind": "train", "base": {"step": "train"}, "requires": ["seed"]},
    }
    projects = tmp_path / "projects"
    folders = ProjectFolderService(projects, application_registries())
    save_project(folders.root / "partial", Project.model_validate(definition))

    code, out, err = command_on(inline_host, projects, "run", projects / "partial", "--start-long", "--json")
    assert code == 1
    problems = [json.loads(line) for line in err.splitlines()]
    assert {(placed(problem, "step"), placed(problem, "path")) for problem in problems} == {("unbound", "seed")}
    items = json.loads(out)["items"]
    assert {json.loads(item["run_key"])[1]: item["disposition"] for item in items} == {
        "train": "admitted", "bound": "admitted",
    }, items
    project_id = folders.read_plan("partial", revision=None).project_id
    jobs = wait_until(lambda: (
        jobs if len(jobs := inline_host.jobs(project=project_id)) == 2 and all(job["outcome"] for job in jobs) else None
    ))
    assert all(job["state"] == "succeeded" for job in jobs), [job["outcome"] for job in jobs]

    code, _, err = command_on(inline_host, projects, "run", projects / "partial", "unbound", "--json")
    assert code == 2
    assert [placed(json.loads(line), "step") for line in err.splitlines()] == ["unbound"]
