"""Result addresses: labels, element keys held by one document family, and `[card/]element[@row]` lookups."""

import json

from fastapi.testclient import TestClient
import pytest

from feedbax.contracts.project import BasedDocument, DocumentReference, RootDocument
from feedbax.planner.project_plan import RunKey, compile_project
from feedbax.contracts.project_resolution import ResolutionCode
from feedbax.host import HostClient
from feedbax.web.app import create_app
from tests.support.commands import command
from tests.support.saved_project import save_project
from tests.support.project_analyze_plan import _operations
from tests.support.project_report_plan import report_project
from tests.support.application_registry import application_registries

PROJECT = "reaching"
URL = f"/api/projects/{PROJECT}"
REPORT = RunKey("default", "report", "default")


@pytest.fixture
def studio(tmp_path):
    app = create_app(projects_dir=tmp_path / "projects")
    with TestClient(app) as client:
        folders = app.state.project_folders
        save_project(folders.root / PROJECT, report_project())
        yield client, folders


def _command(client, command, status=200):
    snapshot = client.post(URL + "/op/readProject", json={}).json()
    response = client.post(f"{URL}/op/commandProjectMember", json={
        "revision": snapshot["revision"], "presentation_revision": snapshot["presentation_revision"],
        "command": command,
    })
    assert response.status_code == status, response.text
    return response.json()


def _plan(folders):
    plan = folders.read_plan(PROJECT, revision=None).plan
    assert not plan.diagnostics, plan.diagnostics
    return plan


def _request_ids(plan):
    return {run.key: run.request_id for run in plan.runs} | {
        key: element.request_id for key, element in plan.elements.items()
    } | {row.key: row.request_id for row in plan.rows if hasattr(row, "request_id")}


def test_labels_change_no_request(studio):
    client, folders = studio
    before = _request_ids(_plan(folders))
    _command(client, {"kind": "rename", "family": "steps", "member": "analyze", "label": "Velocity"})
    _command(client, {
        "kind": "rename", "family": "elements", "document": "velocity-analysis", "member": "align", "label": "Aligned",
    })
    project = folders.read_plan(PROJECT, revision=None).plan.variant_projects["default"]
    assert project.steps["analyze"].label == "Velocity"
    assert project.documents["velocity-analysis"].payload["operations"]["align"]["label"] == "Aligned"
    assert _request_ids(_plan(folders)) == before


def test_a_card_qualifier_that_no_longer_holds_the_element_resolves_by_element():
    operations = _operations()
    project = report_project()
    report = compile_project(project, application_registries(operations=operations)).runs
    expected = next(run.request_id for run in report if run.key == REPORT)
    project.steps["summary"] = project.steps.pop("analyze")
    moved = compile_project(project, application_registries(operations=operations))
    assert not moved.diagnostics
    assert next(run.request_id for run in moved.runs if run.key == REPORT) == expected

    project.steps["copy"] = project.steps["summary"]
    (problem,) = compile_project(project, application_registries(operations=operations)).diagnostics
    assert (problem.code, problem.step, problem.path) == (
        ResolutionCode.BAD_REFERENCE, "report", "inputs.velocity_summary.element",
    )


def test_a_key_held_by_two_unrelated_documents_that_steps_run_is_a_diagnostic(studio):
    """Caught: a document no step runs, such as one only placed as a composite, refused for a key a step's document
    holds; or the Problem missing once a step runs it."""
    project = report_project()
    analysis = project.documents["velocity-analysis"]
    project.documents["velocity-analysis-b"] = BasedDocument.model_validate({
        "label": "Velocity analysis b",
        "schema": analysis.schema_id, "base": {"document": "velocity-analysis"},
    })
    project.documents["zz-analysis"] = RootDocument.model_validate(analysis.model_dump(by_alias=True))
    assert not compile_project(project, application_registries(operations=_operations())).diagnostics
    project.steps["zz"] = project.steps["analyze"].model_copy(update={"base": DocumentReference(document="zz-analysis")})
    problems = compile_project(project, application_registries(operations=_operations())).diagnostics
    assert {(problem.document, problem.element) for problem in problems} == {
        ("zz-analysis", name) for name in ("align", "summarize", "profile")
    }

    client, folders = studio
    copy = _command(client, {"kind": "duplicate", "family": "documents", "member": "velocity-analysis"})["member"]
    payload = folders.read_plan(PROJECT, revision=None).plan.variant_projects["default"].documents[copy].payload
    assert set(payload["operations"]) == {"align-2", "summarize-2"}
    assert payload["operations"]["summarize-2"]["inputs"]["dataset"]["element"] == "align-2"
    assert set(payload["views"]) == {"profile-2"}
    _plan(folders)


def test_status_by_card_element_and_by_element_agree(tmp_path, monkeypatch, backend_at):
    root = tmp_path / PROJECT
    project = report_project()

    save_project(root, project, name=PROJECT)
    (root / "steps/analyze.json").rename(root / "steps/summary.json")
    monkeypatch.setattr(
        HostClient, "jobs_snapshot", lambda self, **_: {"cursor": {"instance": "one", "position": 0}, "jobs": []},
    )
    monkeypatch.setenv("FEEDBAX_HOME", str(tmp_path / "home"))
    state = backend_at(tmp_path)

    def run(name, *args):
        code, out, _ = command(state, name, root, *args)
        return code, out

    outputs = {}
    for name in ("status", "plan"):
        for address in ("analyze/profile", "profile", "summary/profile@default"):
            code, outputs[name, address] = run(name, address)
            assert code == 0
        assert len({outputs[name, address] for address in ("analyze/profile", "profile", "summary/profile@default")}) == 1
    (line,) = outputs["status", "profile"].splitlines()[1:]
    assert line.startswith("summary/profile\t")
    (line,) = outputs["plan", "profile"].splitlines()
    assert line.startswith("summary/profile render:")
    assert run("plan", line.split()[0]) == (0, outputs["plan", "profile"])
    code, out = run("status", "summary")
    assert code == 0 and len(out.splitlines()) == 1 + 4
    assert run("status", "nothing")[0] == 2
    assert json.loads((root / "steps/report.json").read_bytes())["inputs"]["velocity_summary"]["step"] == "analyze"


def test_an_interior_element_address_names_a_planned_element():
    """Caught: an element inside a composite planned under a key no address resolves to."""
    from feedbax.contracts.result_address import ResultAddress, ResultTarget, project_holders
    from tests.support.composite_projects import STATES, composite_project, interior, placed

    project = composite_project(placed(first={"base": {"document": "packaged"}, "inputs": STATES}), packaged=interior())
    plan = compile_project(project, application_registries(operations=_operations()))
    assert not plan.diagnostics, plan.diagnostics
    holders = project_holders(project)
    for text in ("first/summarize", "analyze/first/summarize"):
        assert holders.resolve(ResultAddress.parse(text), project.steps) == ResultTarget("analyze", "first/summarize")
    assert any(key.run.step == "analyze" and key.name == "first/summarize" for key in plan.elements)
