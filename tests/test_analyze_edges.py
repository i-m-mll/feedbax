"""Split an Analyze card along its wires and merge it back, through Studio's member-command route."""

from fastapi.testclient import TestClient
import pytest

from feedbax.contracts.project_inputs import StepReference
from feedbax.web.app import create_app
from feedbax.web.services.project_plan import ProjectPlanRead
from tests.support.checked_runs import whole_train_runs
from tests.support.documents import editing
from tests.support.saved_project import save_project
from tests.support.project_report_plan import report_project
from tests.support.refusals import placed

PROJECT = "edges"
URL = f"/api/projects/{PROJECT}"


@pytest.fixture
def studio(tmp_path):
    app = create_app(projects_dir=tmp_path / "projects")
    with TestClient(app) as client:
        yield client, app.state.project_folders


def _snapshot(client):
    response = client.post(URL + "/op/readProject", json={})
    assert response.status_code == 200, response.text
    return response.json()


def _command(client, command, status=200):
    snapshot = _snapshot(client)
    response = client.post(f"{URL}/op/commandProjectMember", json={
        "revision": snapshot["revision"], "presentation_revision": snapshot["presentation_revision"],
        "command": command,
    })
    assert response.status_code == status, response.text
    return response.json()


def _requests(folders):
    """Every operation, figure and Report request id, and the card holding the figure the Report reads."""
    plan = folders.read_plan(PROJECT, revision=None).plan
    assert not plan.diagnostics, plan.diagnostics
    ids = sorted(element.request_id for element in plan.elements.values())
    (report,) = (run for run in plan.runs if run.kind == "report")
    (figure,) = report.inputs.values()
    assert plan.elements[figure.element].kind == "render"
    return ids, report.request_id, figure.element.run.step


def test_a_card_split_into_one_card_per_element_and_merged_back_recomputes_nothing(studio):
    client, folders = studio
    save_project(folders.root / PROJECT, report_project())
    original = _snapshot(client)["project"]
    ids, report, holder = _requests(folders)
    assert holder == "analyze" and len(ids) == 3

    middle = _command(client, {"kind": "split", "member": "analyze", "elements": ["summarize", "profile"]})["member"]
    last = _command(client, {"kind": "split", "member": middle, "elements": ["profile"]})["member"]
    project = _snapshot(client)["project"]
    assert project["steps"]["report"]["inputs"]["velocity_summary"]["step"] == last
    assert project["steps"][last]["inputs"] == {
        "summary": {"step": middle, "element": "summarize", "product": "summary"},
    }
    assert _requests(folders) == (ids, report, last)

    assert _command(client, {"kind": "merge", "member": "analyze", "others": [middle, last]})["member"] == "analyze"
    assert _snapshot(client)["project"] == original
    assert _requests(folders) == (ids, report, "analyze")


def test_split_and_merge_are_refused_for_a_shared_document(studio):
    client, folders = studio
    project = report_project()
    project.steps["again"] = project.steps["analyze"].model_copy(deep=True)
    save_project(folders.root / PROJECT, project)
    before = _snapshot(client)["project"]
    assert folders.read_plan(PROJECT, revision=None).regroup_refused == {"analyze", "again"}
    refused = _command(client, {"kind": "split", "member": "analyze", "elements": ["profile"]}, status=422)
    assert "shared" in refused["refusals"][0]["detail"]
    _command(client, {"kind": "merge", "member": "analyze", "others": ["again"]}, status=422)
    assert _snapshot(client)["project"] == before


def test_split_and_merge_keep_a_broken_analyze_input_and_the_readable_operations(studio, monkeypatch):
    client, folders = studio
    monkeypatch.setattr(client.app.state.project_plan, "read", lambda project, *, revision, **_: (
        ProjectPlanRead.without_history(folders.read_plan(project, revision=revision))
    ))
    project = report_project()
    with editing(project, "velocity-analysis") as analysis:
        analysis["views"]["profile"]["inputs"]["summary"] = {"input": "missing_role"}
    references = [StepReference(step="missing_evaluate")]
    project.steps["analyze"].inputs["missing_role"] = references
    save_project(folders.root / PROJECT, project)

    moved = _command(client, {"kind": "split", "member": "analyze", "elements": ["profile"]})
    card = moved["member"]
    assert _snapshot(client)["project"]["steps"][card]["inputs"]["missing_role"] == [
        {"step": "missing_evaluate"},
    ]
    assert any(placed(item, "step") == card and placed(item, "path") == "inputs.missing_role" for item in moved["problems"])
    merged = _command(client, {"kind": "merge", "member": "analyze", "others": [card]})
    assert _snapshot(client)["project"]["steps"]["analyze"]["inputs"]["missing_role"] == [
        {"step": "missing_evaluate"},
    ]
    revision = merged["members"]["revision"]
    response = client.post(f"{URL}/op/readAnalyzeAuthoring", json={
        "revision": revision,
        "key": {"variant": "default", "step": "analyze", "row": "default"},
    })
    assert response.status_code == 200, response.text
    assert response.json()["operations"]
    assert all(placed(item, "path") != "inputs.missing_role" for item in response.json()["problems"])
    window = whole_train_runs(client, PROJECT, revision)["window_map"]
    assert any(placed(item, "path") == "inputs.missing_role" for item in window["problems"])
    plan = folders.read_plan(PROJECT, revision=None).plan
    assert {key.name for key in plan.elements} == {"align", "summarize"}
