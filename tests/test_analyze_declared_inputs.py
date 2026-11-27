"""Choose an Analyze operation's Model or Task from what fits, which declares the input in its Analysis document."""

import pytest
from fastapi.testclient import TestClient

from feedbax.contracts.project import Project
from feedbax.contracts.studio_analyze import StudioAnalyzeDeclare
from feedbax.planner.project_plan import RunKey, compile_project
from feedbax.web.services.analyze_authoring import analyze_edit
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.trial_scope import preview_stored
from tests.test_canonical_evaluate_admission import _save_project
from tests.test_managed_dynamics_operations import _dynamics_project
from tests.test_project_analyze_plan import _operations

_KEY = RunKey("default", "analyze", "default")
_TASK = {"kind": "task", "source": {"document": "simple-reaches-task"}}


def _undeclared(*, twice: bool = False) -> Project:
    """Cards whose Fixed points reads no Model or Task, and whose shared document declares neither."""
    project = _dynamics_project()
    analysis = project["documents"]["dynamics-analysis"]["payload"]
    analysis["inputs"] = {"states": {"kind": "dataset"}}
    analysis["operations"]["roots"]["inputs"] = {}
    if twice:
        analysis["operations"]["again"] = analysis["operations"]["roots"] | {"label": "Again"}
    project["steps"]["analyze"]["inputs"] = {"states": {"step": "rollout"}}
    project["steps"]["other"] = project["steps"]["analyze"] | {"label": "Other"}
    return Project.model_validate(project)


def _declare(project, operations, element, role, binding, chosen=("analyze",)):
    change = StudioAnalyzeDeclare(kind="declare", element=element, role=role, binding=binding)
    stored, _ = analyze_edit(
        project, compile_project(project, operations=operations), _KEY, "dynamics-analysis", change,
        frozenset(chosen), operations, None,
    )
    return preview_stored(project, stored)


def _roots_problems(project, operations, step="analyze"):
    plan = compile_project(project, operations=operations)
    return [problem.detail for problem in plan.diagnostics if problem.step == step and problem.element == "roots"]


def test_choosing_a_model_and_a_task_lets_fixed_points_plan_and_leaves_other_readers_alone():
    operations = _operations()
    project = _undeclared()
    assert _roots_problems(project, operations)
    project = _declare(project, operations, "roots", "model", {"step": "train"})
    project = _declare(project, operations, "roots", "task", _TASK)
    assert _roots_problems(project, operations) == []
    assert _roots_problems(project, operations, "other")
    assert project.steps["analyze"].base.document != project.steps["other"].base.document


def test_a_second_reader_of_the_same_model_reuses_its_input():
    operations = _operations()
    project = _undeclared(twice=True)
    project = _declare(project, operations, "roots", "model", {"step": "train"}, chosen=("analyze", "other"))
    project = _declare(project, operations, "again", "model", {"step": "train"}, chosen=("analyze", "other"))
    assert set(project.steps["analyze"].inputs) == {"states", "model"}
    assert set(project.steps["other"].inputs) == {"states", "model"}


def test_a_task_role_given_a_trained_model_is_refused():
    operations = _operations()
    with pytest.raises(ValueError):
        _declare(_undeclared(), operations, "roots", "task", {"step": "train"})


def test_each_declared_input_is_named_by_what_it_reads(tmp_path):
    project = _dynamics_project()
    project["steps"]["train"]["label"] = "Trained net"
    project["steps"]["rollout"]["label"] = "Swept rollout"
    project["documents"]["simple-reaches-task"]["label"] = "Reaches task"
    project["documents"]["dynamics-analysis"]["payload"]["inputs"]["spare"] = {"kind": "model"}
    folders = ProjectFolderService(tmp_path / "projects")
    _save_project(folders, "dynamics", Project.model_validate(project))
    with TestClient(create_app(projects_dir=folders.root, automatic_run="off")) as client:
        response = client.post("/api/projects/dynamics/authoring/analyze", json={
            "revision": folders.read("dynamics").revision, "key": {"variant": "default", "step": "analyze", "row": "default"},
        })
    assert response.status_code == 200, response.text
    names = response.json()["input_names"]
    assert {key: names[key] for key in ("states", "model", "task")} == {
        "states": "Swept rollout", "model": "Trained net", "task": "Reaches task",
    }
    assert names["spare"] not in {"spare", ""}
