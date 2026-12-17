"""A project's code comes from the environment of the uv project around its folder, and its absence is one Problem."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event

from fastapi.testclient import TestClient
import pytest

from feedbax.contracts.jobs import StudioPlanStepChecked
from feedbax.host.source import host_source
from feedbax.project_environment import EnvironmentFailure, StudioFeedbax, project_environment
from feedbax.project_location import ProjectFolderLocation
from feedbax.web.app import create_app
from tests.support.checked_runs import whole_train_runs
from tests.support.environment_project import (
    OPERATION, PACKAGE_SOURCE, authored_model_project, environment_project, rollout_project, trained_project,
)
from tests.support.hang import HANG_SECONDS
from tests.support.plan_steps import subscribed_steps
from tests.support.saved_project import save_project
from tests.support.refusals import placed



def _window_map(client: TestClient, project_id: str) -> dict:
    path = f"/api/projects/{project_id}"
    revision = client.post(path + "/op/readProject", json={}).json()["revision"]
    return whole_train_runs(client, project_id, revision)


def test_a_package_the_project_cannot_load_is_one_problem_and_its_runs_cannot_run(private_inline_host, tmp_path, monkeypatch):
    """Caught: one "Unknown operation" per step that needs the package, or the steps planning as if it were there."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(private_inline_host.root))
    projects = tmp_path / "projects"
    save_project(projects / "absent", rollout_project(OPERATION, OPERATION, "feedbax.no_such_operation"))
    with TestClient(create_app(projects_dir=projects, automatic_run="off")) as client:
        plan = _window_map(client, "absent")
    problems = plan["window_map"]["problems"]
    unavailable = [problem for problem in problems if problem["code"] == "package_unavailable"]
    assert [problem["package"] for problem in unavailable] == ["environment_fixture"]
    assert placed(unavailable[0], "step") is None
    assert {problem["detail"] for problem in problems if problem["code"] == "missing_package"} == {""}, (
        "a run needing the package repeats why it is unavailable"
    )
    assert {placed(problem, "step") for problem in problems if problem["code"] == "missing_package"} == {"analysis-0", "analysis-1"}
    assert {placed(problem, "step") for problem in problems if problem.get("package") is None} == {"analysis-2"}, (
        "a misspelled key of a loaded package stays a Problem of its own step"
    )
    status = {row["key"]["step"]: row["status"] for row in plan["window_map"]["rows"]}
    assert status["analysis-0"] == status["analysis-1"] == "cannot_run"


def test_a_steps_events_carry_the_problem_of_the_package_it_cannot_load(private_inline_host, tmp_path, monkeypatch):
    """Caught: a window that read the plan before the step compiled drawing a missing package that nothing states."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(private_inline_host.root))
    projects = tmp_path / "projects"
    save_project(projects / "absent", rollout_project(OPERATION))
    with TestClient(create_app(projects_dir=projects, automatic_run="off")) as client:
        snapshot = client.post("/api/projects/absent/op/readProject", json={}).json()
        arrived = Event()
        with subscribed_steps(client.app.state.project_folders.step_events, [snapshot["project_id"]], arrived.set) as events:
            client.get("/api/projects/absent/train-runs", params={"revision": snapshot["revision"]}).raise_for_status()
            shares = {}
            while len(shares) < 2:
                assert arrived.wait(HANG_SECONDS)
                arrived.clear()
                for event in events():
                    if event.step.step_id == "analysis-0":
                        share = event.runs if isinstance(event, StudioPlanStepChecked) else event.structure
                        shares[type(event)] = [(problem.code, problem.package) for problem in share.window_map.problems]
    stated = {("package_unavailable", "environment_fixture"), ("missing_package", "environment_fixture")}
    assert [set(problems) for problems in shares.values()] == [stated, stated]


def test_a_model_component_from_a_package_it_cannot_load_is_the_same_one_problem(private_inline_host, tmp_path, monkeypatch):
    """Caught: an absent component reading "unknown leaf type" on each Train row instead of naming its package."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(private_inline_host.root))
    save_project(tmp_path / "projects" / "component", trained_project())
    with TestClient(create_app(projects_dir=tmp_path / "projects", automatic_run="off")) as client:
        plan = _window_map(client, "component")
    problems = plan["window_map"]["problems"]
    assert [(problem["code"], problem["package"]) for problem in problems if placed(problem, "step") is None] == [
        ("package_unavailable", "environment_fixture"),
    ]
    assert {placed(problem, "step") for problem in problems if problem["code"] == "missing_package"} == {"train"}


def test_an_authored_model_with_a_component_it_cannot_load_is_the_same_one_problem(private_inline_host, tmp_path, monkeypatch):
    """Caught: an Evaluate of an untrained Model reading "unknown leaf type" instead of naming the component's package."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(private_inline_host.root))
    save_project(tmp_path / "projects" / "authored", authored_model_project())
    with TestClient(create_app(projects_dir=tmp_path / "projects", automatic_run="off")) as client:
        plan = _window_map(client, "authored")
    problems = plan["window_map"]["problems"]
    assert [(problem["code"], problem["package"]) for problem in problems if placed(problem, "step") is None] == [
        ("package_unavailable", "environment_fixture"),
    ]
    (component,) = [problem for problem in problems if placed(problem, "step") == "rollout"]
    assert component["code"] == "missing_package"
    assert placed(component, "part")["member"]["element"] == {"kind": "component", "id": "readout"}, (
        "the Problem is not on the component its Model view marks"
    )
    assert {row["status"] for row in plan["window_map"]["rows"]} == {"cannot_run"}


def test_a_project_without_an_environment_is_told_so(private_inline_host, tmp_path, monkeypatch):
    """Caught: a project outside any uv project is told to install a package, which nothing would ever load."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(private_inline_host.root))
    folder = save_project(tmp_path / "loose", rollout_project(OPERATION))
    assert not any((directory / "pyproject.toml").exists() for directory in (folder, *folder.parents))
    with TestClient(create_app(
        projects_dir=tmp_path / "projects", automatic_run="off", recorded_folders=lambda: (ProjectFolderLocation.selected(folder),),
    )) as client:
        problems = _window_map(client, ProjectFolderLocation.selected(folder).project_id)["window_map"]["problems"]
    (unavailable,) = [problem for problem in problems if problem["code"] == "package_unavailable"]
    assert folder.name in unavailable["detail"] and str(folder.parent) not in unavailable["detail"], (
        "the project is named by its folder, not by a path"
    )
    assert not (tmp_path / "projects").exists(), "opening a folder in place copies nothing under the projects root"


def test_a_stale_lock_stops_the_launch_with_uvs_reason(tmp_path):
    """Caught: Studio rewriting a project's lock, or serving the project from an environment its lock does not describe."""
    folder = environment_project(tmp_path / "repository")
    pyproject = tmp_path / "repository" / "pyproject.toml"
    pyproject.write_text(pyproject.read_text().replace('dependencies = ["feedbax[web]"]', 'dependencies = ["feedbax[web]", "idna"]'))
    lock = (tmp_path / "repository" / "uv.lock").read_bytes()
    refusal = project_environment(
        folder, uv=shutil.which("uv"), feedbax=StudioFeedbax(host_source(), Path(__file__).resolve().parents[1]), store=tmp_path / "bytecode",
    )
    assert isinstance(refusal, EnvironmentFailure) and "--check" in str(refusal) and "uv lock" in str(refusal), refusal
    assert (tmp_path / "repository" / "uv.lock").read_bytes() == lock
    assert not (tmp_path / "repository" / ".venv").exists()


@pytest.mark.real_process("A real process must import the project's package, as a backend does, and report the module that fails.")
def test_a_package_module_that_fails_to_import_is_reported_not_fatal(tmp_path):
    """Caught: a typo in one module of a project package takes the Studio backend down."""
    repository = tmp_path / "repository"
    environment_project(repository)
    source = repository / PACKAGE_SOURCE / "__init__.py"
    source.write_text(source.read_text() + "\ndef broken(:\n")
    site = tmp_path / "site"
    (site / "environment_fixture-1.0.0.dist-info").mkdir(parents=True)
    (site / "environment_fixture-1.0.0.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: environment-fixture\nVersion: 1.0.0\n",
    )
    (site / "environment_fixture-1.0.0.dist-info" / "entry_points.txt").write_text(
        "[feedbax.plugins]\nenvironment_fixture = environment_fixture\n",
    )
    shutil.copytree(repository / PACKAGE_SOURCE, site / "environment_fixture")
    # Tolerating a package's failure is a mode of the whole process, so the strict and tolerant loads run in one
    # fresh interpreter, strict first.
    probe = """
import asyncio
from feedbax.application.composition import compose_application, load_application
try:
    load_application()
except Exception as error:
    print("strict", error)
else:
    raise SystemExit("A package that fails to import loaded strictly.")
(failure,) = asyncio.run(compose_application()).failures
print("tolerant", failure.source.distribution, failure.module, failure.error)
"""
    served = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, timeout=HANG_SECONDS,
        env=os.environ | {"PYTHONPATH": str(site)},
    )
    assert served.returncode == 0, served.stderr
    strict, tolerant = served.stdout.splitlines()
    assert strict.startswith("strict ") and "environment_fixture" in strict
    assert tolerant.startswith("tolerant environment-fixture environment_fixture ") and "line" in tolerant
