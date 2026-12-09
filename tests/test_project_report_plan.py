"""Bind an authored Report to saved figure elements through the pure Plan."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from feedbax.application.project_writer import dump_text_project
from feedbax.contracts.figure_document import PlotlyFigurePort
from feedbax.contracts.project import BasedDocument, RootDocument, Project, SetDocumentValue, Step
from feedbax.contracts.project_inputs import StepReference
from feedbax.contracts.project_io import ProjectConfiguration, load_text_project
from feedbax.contracts.report_document import REPORT_DOCUMENT_SCHEMA_ID, ReportDocument
from feedbax.contracts.table_document import TablePort
from feedbax.contracts.project_resolution import BaseReaders
from feedbax.planner import project_plan
from feedbax.planner.project_plan import (
    ElementChange,
    ElementKey,
    ProjectPlanMemo,
    RunKey,
    compile_project,
    diff_analyze_elements,
    diff_plan_requests,
)
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.request_refs import ProductRef
from feedbax.project_folder import SavedPlanMemo, compile_saved_project
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanRead
from tests.support.documents import editing
from tests.test_project_analyze_plan import _operations, _project


_FIXTURES = Path(__file__).resolve().parents[1] / "web/e2e/studio/fixtures"
_REPORT = RunKey("default", "report", "default")
_ANALYZE = RunKey("default", "analyze", "default")
_PROFILE = ElementKey(_ANALYZE, "profile")


def _report_project() -> Project:
    project = _project()
    project.documents["velocity-report"] = RootDocument.model_validate(
        {
            "label": "Velocity report",
            "schema": "feedbax.report_document.v1",
            "payload": json.loads((_FIXTURES / "velocity-summary.report.json").read_bytes()),
        }
    )
    project.steps["report"] = Step.model_validate_json(
        (_FIXTURES / "velocity-report-step.json").read_bytes()
    )
    return project


def _report_run(plan):
    return next(run for run in plan.runs if run.key == _REPORT)


def _compile(project, operations, memo=None):
    return compile_project(project, operations=operations, source_runs=(_REPORT,), memo=memo)


def test_snapshot_projects_report_completeness_apart_from_the_authored_presence(tmp_path):
    project = _report_project()
    project.documents["partial-report"] = BasedDocument(
        label="Partial report", schema=REPORT_DOCUMENT_SCHEMA_ID, base={"document": "velocity-report"},
        differences={"/completeness": {"value": "allow_omissions"}},
    )
    root = tmp_path / "reach"
    for name, content in dump_text_project(project, ProjectConfiguration(project="reach", store="results")).items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    report_path = root / "documents/velocity-report.json"
    original = report_path.read_bytes()
    client = TestClient(create_app(projects_dir=tmp_path))
    url = "/api/projects/reach"
    opened = client.get(url).json()
    assert opened["report_values"] == {
        "velocity-report": {"completeness": "complete"},
        "partial-report": {"completeness": "allow_omissions"},
    }
    assert "completeness" not in opened["project"]["documents"]["velocity-report"]["payload"]

    def edit(revision, change):
        response = client.patch(url, json={
            "revision": revision, "address": {"kind": "document", "id": "velocity-report"},
            "patches": [change | {"path": "/payload/completeness"}],
        })
        assert response.status_code == 200, response.text
        return response.json()

    saved = edit(opened["revision"], {"op": "add", "value": "allow_omissions"})
    assert saved["report_values"]["velocity-report"]["completeness"] == "allow_omissions"
    edit(saved["revision"], {"op": "remove"})
    assert client.get(url).json()["report_values"] == opened["report_values"]
    assert report_path.read_bytes() == original


def test_an_empty_report_keeps_its_row_and_reports_the_old_figure_input(tmp_path):
    project = _report_project()
    with editing(project, "velocity-report") as report:
        report["blocks"] = []
    for name, content in dump_text_project(project, ProjectConfiguration(project="reach", store="results")).items():
        path = tmp_path / "reach" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    plan = ProjectFolderService(tmp_path, operations=_operations()).read_plan("reach", revision=None)
    window = ProjectPlanRead.without_history(plan).window_map()
    (row,) = [row for row in window.rows if row.key.step == "report"]
    assert row.status.value == "cannot_run"
    assert {
        problem.path for problem in window.problems
        if (problem.variant, problem.step, problem.row) == (row.key.variant, row.key.step, row.key.row)
    } == {"payload.blocks", "inputs.velocity_summary"}


def test_report_binds_the_typed_figure_and_preserves_other_requests():
    project = _report_project()
    operations = _operations()
    upstream = deepcopy(project)
    upstream.steps.pop("report")
    original = compile_project(upstream, operations=operations)
    plan = _compile(project, operations)
    assert not plan.diagnostics
    assert len(plan.requests) == len(original.requests) + 1
    assert all(plan.requests[key] == raw for key, raw in original.requests.items())
    assert diff_analyze_elements(original, plan) == {
        key: ElementChange("unchanged") for key in original.elements
    }
    figure = plan.elements[_PROFILE]
    assert figure.outputs == {"figure": PlotlyFigurePort()}
    assert figure.datasets == {}
    report = _report_run(plan)
    request = decode_request(plan.requests[report.request_id], plan.documents.__getitem__)
    assert request.kind == "report"
    assert request.spec.document.completeness == "complete"
    assert request.spec.document.product_roles == {"velocity_summary": "figure"}
    assert request.inputs["velocity_summary"][0].reference == ProductRef(
        request_id=figure.request_id, role="figure"
    )
    assert report.inputs["velocity_summary"].element == _PROFILE
    assert (
        plan.sources[_REPORT]["/inputs/velocity_summary"].path
        == "/elements/profile/products/figure"
    )


def test_report_text_and_upstream_figure_edits_have_distinct_attribution():
    project = _report_project()
    operations = _operations()
    memo = ProjectPlanMemo()
    initial = _compile(project, operations, memo)
    with editing(project, "velocity-report") as report:
        report["blocks"][0]["markdown"] += "\n\nThe reset sample is included."
    text_edit = _compile(project, operations, memo)
    assert text_edit == _compile(project, operations)
    assert {
        key: change
        for key, change in diff_plan_requests(initial, text_edit).items()
        if change.state != "unchanged"
    } == {_REPORT: ElementChange("changed", "payload.blocks.0.markdown")}

    with editing(project, "velocity-figure") as figure:
        figure["theme"] = "plotly_dark"
    figure_edit = _compile(project, operations, memo)
    assert figure_edit == _compile(project, operations)
    assert {
        key: change
        for key, change in diff_plan_requests(text_edit, figure_edit).items()
        if change.state != "unchanged"
    } == {
        _PROFILE: ElementChange("changed", "payload.views.profile.figure.theme"),
        _REPORT: ElementChange("changed", "inputs.velocity_summary", _PROFILE),
    }


def test_second_figure_edit_and_analyze_sibling_diagnostic_keep_precise_authority():
    project = _report_project()
    operations = _operations()
    memo = ProjectPlanMemo()
    with editing(project, "velocity-analysis") as analysis:
        alternate = deepcopy(analysis["views"]["profile"])
        alternate["figure"] = {"document": "alternate-figure"}
        analysis["views"]["alternate"] = alternate
        unrelated = deepcopy(analysis["operations"]["align"])
        unrelated["params"]["target"] = 3
        analysis["operations"]["unrelated"] = unrelated
    project.documents["alternate-figure"] = project.documents["velocity-figure"]
    with editing(project, "velocity-report") as report:
        report["blocks"].append({"figure": "other"})
    project.steps["report"].inputs["other"] = StepReference(
        step="analyze", element="alternate", product="figure"
    )
    original = _compile(project, operations, memo)
    assert [item.element for item in original.diagnostics] == ["unrelated"]
    assert _report_run(original).inputs.keys() == {"velocity_summary", "other"}

    with editing(project, "alternate-figure") as figure:
        figure["theme"] = "plotly_dark"
    revised = _compile(project, operations, memo)
    assert revised == _compile(project, operations)
    old, new = _report_run(original), _report_run(revised)
    assert old.inputs["velocity_summary"] == new.inputs["velocity_summary"]
    assert old.inputs["other"] != new.inputs["other"]
    assert diff_plan_requests(original, revised)[_REPORT] == ElementChange(
        "changed", "inputs.other", ElementKey(_ANALYZE, "alternate")
    )
    assert revised.sources[_REPORT]["/inputs/other"].path == "/elements/alternate/products/figure"


def test_completeness_is_per_request_and_repeated_placements_share_one_binding():
    project = _report_project()
    operations = _operations()
    initial = _compile(project, operations)
    with editing(project, "velocity-report") as document:
        document["completeness"] = "allow_omissions"
    policy_edit = _compile(project, operations)
    assert diff_plan_requests(initial, policy_edit)[_REPORT] == ElementChange(
        "changed", "payload.completeness"
    )
    with editing(project, "velocity-report") as document:
        document["blocks"].append({"figure": "velocity_summary", "caption": "Again"})
    allowed = _compile(project, operations)
    run = _report_run(allowed)
    request = decode_request(allowed.requests[run.request_id], allowed.documents.__getitem__)
    assert request.spec.document.completeness == "allow_omissions"
    assert len(request.inputs["velocity_summary"]) == 1
    assert run.request_id != _report_run(initial).request_id

    project.steps["report"].inputs.clear()
    missing = _compile(project, operations)
    (problem,) = missing.diagnostics
    assert (problem.step, problem.path, problem.document) == (
        "report",
        "inputs.velocity_summary",
        "velocity-report",
    )
    assert all(run.kind != "report" for run in missing.runs)


def test_wrong_or_ambiguous_figure_ref_is_refused_and_text_report_needs_no_registry():
    project = _report_project()
    operations = _operations()
    source = project.steps["report"].inputs["velocity_summary"]
    project.steps["report"].inputs["velocity_summary"] = source.model_copy(
        update={"element": "summarize"}
    )
    wrong = _compile(project, operations)
    (problem,) = wrong.diagnostics
    assert problem.path == "inputs.velocity_summary.element"
    assert "summarize" in problem.detail and "figure" in problem.detail

    project.steps["report"].inputs["velocity_summary"] = source
    project.steps["analyze"] = Step.model_validate(
        project.steps["analyze"].model_dump(mode="json", exclude_unset=True)
        | {
            "sweep": {
                "axes": {
                    "scale": {
                        "values": {
                            "one": {
                                "patches": {
                                    "operations.summarize.params.bounds_scale": {"op": "add", "value": 1}
                                }
                            },
                            "two": {
                                "patches": {
                                    "operations.summarize.params.bounds_scale": {"op": "add", "value": 2}
                                }
                            },
                        }
                    }
                }
            }
        }
    )
    ambiguous = _compile(project, operations)
    (problem,) = ambiguous.diagnostics
    assert problem.path == "payload.blocks.1.figure" and problem.document == "velocity-report"
    assert "scale=one" in problem.detail and "scale=two" in problem.detail

    text = compile_project(
        Project.model_validate(
            {
                "steps": {
                    "report": {
                        "label": "Report",
                        "kind": "report",
                        "base": {
                            "inline": {
                                "title": "Notes",
                                "blocks": [{"markdown": "An observation."}],
                            }
                        },
                    }
                }
            }
        )
    )
    assert not text.diagnostics
    request = decode_request(
        text.requests[_report_run(text).request_id], text.documents.__getitem__
    )
    assert request.kind == "report" and request.inputs == {}


def _summary_table(project, table):
    with editing(project, "velocity-analysis") as analysis:
        analysis["views"]["values"] = {
            "label": "Summary table",
            "table": table,
            "inputs": {"summary": {"element": "summarize", "product": "summary"}},
        }


_TABLE = {"rows": ["condition"], "columns": [{"value": "condition"}, {"value": "mean"}]}


def test_table_requires_an_explicit_choice_for_every_dimension_outside_rows():
    project = _report_project()
    table = deepcopy(_TABLE)
    _summary_table(project, table)
    operations = _operations()
    missing = _compile(project, operations)
    (problem,) = missing.diagnostics
    assert problem.path == "payload.views.values.table.columns.1.value"
    assert "Checkpoint" in problem.detail
    key = ElementKey(_ANALYZE, "values")
    assert key not in missing.elements
    assert _PROFILE in missing.elements
    table["select"] = {"checkpoint": {"index": 0}}
    table["columns"][1]["value"] = {"variable": "mean", "select": {"state_time": {"index": 1}}}
    _summary_table(project, table)
    selected = _compile(project, operations)
    assert not selected.diagnostics
    assert selected.elements[key].outputs == {"table": TablePort()}
    table["rows"] = ["condition", "checkpoint", "state_time"]
    table.pop("select")
    table["columns"][1]["value"] = "mean"
    _summary_table(project, table)
    expanded = _compile(project, operations)
    assert not expanded.diagnostics
    assert key in expanded.elements


def test_table_format_requires_a_floating_point_field():
    project = _report_project()
    _summary_table(project, {
        "rows": ["condition", "checkpoint", "state_time"],
        "columns": [{"value": "count", "format": ".2f"}],
    })
    plan = _compile(project, _operations())
    (problem,) = plan.diagnostics
    assert problem.path == "payload.views.values.table.columns.0.format"
    assert "floating-point" in problem.detail
    assert ElementKey(_ANALYZE, "values") not in plan.elements


@pytest.mark.parametrize("role_collision", [False, True], ids=["figure-product", "shared-role"])
def test_report_table_refuses_figures_at_the_block(role_collision):
    project = _report_project()
    role = "velocity_summary"
    with editing(project, "velocity-report") as report:
        if not role_collision:
            report["blocks"] = [{"markdown": "Text before the table."}]
        index = len(report["blocks"])
        report["blocks"].append({"table": role})
    plan = _compile(project, _operations())
    (problem,) = plan.diagnostics
    assert problem.step == "report"
    assert problem.path == f"payload.blocks.{index}.table"
    assert problem.document == "velocity-report"
    assert all(run.kind != "report" for run in plan.runs)


@pytest.fixture
def compile_forty_step_project(tmp_path):
    project = _report_project()
    analysis = project.steps["analyze"]
    project.documents["edited-analysis"] = BasedDocument(
        label="Edited analysis", schema=project.documents["velocity-analysis"].schema_id,
        base={"document": "velocity-analysis"}, differences={},
    )
    for index in range(36):
        project.steps[f"analyze-{index}"] = Step.model_validate(
            analysis.model_dump(mode="json", exclude_unset=True) | {
                "label": f"Analyze {index}",
                "base": {"document": "velocity-analysis" if index else "edited-analysis"},
            },
        )
    operations = _operations()
    memo = SavedPlanMemo()

    def save():
        for name, content in dump_text_project(
            project, ProjectConfiguration(project="reaching", store="results"),
        ).items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        return load_text_project(tmp_path)

    def read(text, *source_runs):
        return compile_saved_project(
            text, project_id="reaching", store=text.store_path, readers=BaseReaders(),
            operations=operations, memo=memo, source_runs=source_runs,
        ).plan

    return project, operations, save, read


def test_analyze_edit_only_lowers_the_edited_steps_rows(compile_forty_step_project, monkeypatch, first_compile):
    project, operations, save, read = compile_forty_step_project
    read(save())
    lowered = []
    lower = project_plan._Compiler.lower_analyze_row

    def count(self, template, key, *args, **kwargs):
        lowered.append(key)
        return lower(self, template, key, *args, **kwargs)

    monkeypatch.setattr(project_plan._Compiler, "lower_analyze_row", count)
    edited = project.documents["edited-analysis"]
    assert isinstance(edited, BasedDocument)
    project.documents["edited-analysis"] = edited.model_copy(update={"differences": {
        **edited.differences, "/operations/summarize/params/bounds_scale": SetDocumentValue(value=2.0),
    }})
    text = save()
    key = RunKey("default", "analyze-0", "default")
    revised = read(text, key)
    assert lowered == [key]

    first_compile()
    expected = compile_project(text.project, operations=operations, source_runs=(key,))
    assert len(revised.steps) == 40
    assert not expected.diagnostics
    assert replace(revised, requests={}, documents={}) == replace(expected, requests={}, documents={})
    assert revised.requests.keys() == expected.requests.keys()


def test_saved_plan_projects_a_new_run_without_lowering_rows(compile_forty_step_project, monkeypatch):
    _, _, save, read = compile_forty_step_project
    text = save()
    read(text, _ANALYZE)
    projected = []
    project_definition = project_plan._Compiler.project_definition

    def count(self, key, *args, **kwargs):
        projected.append(key)
        return project_definition(self, key, *args, **kwargs)

    def unexpected_lowering(*args, **kwargs):
        pytest.fail("A definition request lowered a row of the revision's existing plan.")

    monkeypatch.setattr(project_plan._Compiler, "project_definition", count)
    monkeypatch.setattr(project_plan._Compiler, "lower_analyze_row", unexpected_lowering)
    monkeypatch.setattr(project_plan._Compiler, "lower_row", unexpected_lowering)
    assert set(read(text, _REPORT).selected_definitions) == {_REPORT}
    assert projected == [_REPORT]


def _scaled(*values: str, other: tuple[str, ...] = ()) -> dict:
    axes = {"scale": {"values": {
        value: {"label": value.title(), "patches": {
            "operations.summarize.params.bounds_scale": {"op": "add", "value": number},
        }}
        for number, value in enumerate(values, 1)
    }}}
    if other:
        axes["other"] = {"values": {
            value: {"patches": {"operations.summarize.params.ddof": {"value": number}}}
            for number, value in enumerate(other)
        }}
    return {"axes": axes}


def _repeating(project: Project, axis: str, **step: object) -> Project:
    with editing(project, "velocity-report") as document:
        document["blocks"][1]["repeat"] = {"axis": axis}
    for name, value in step.items():
        project.steps[name] = Step.model_validate(
            project.steps[name].model_dump(mode="json", exclude_unset=True) | value,
        )
    return project


def _repeat_request(plan):
    (report,) = (run for run in plan.runs if run.kind == "report")
    request = decode_request(plan.requests[report.request_id], plan.documents.__getitem__)
    members = request.inputs["velocity_summary"]
    names = request.spec.repeat_names["velocity_summary"]
    return report, [member.reference.request_id for member in members], [names[member.key] for member in members]


def test_a_repeated_block_binds_every_run_of_its_role_by_value():
    project = _repeating(_report_project(), "scale", analyze={"sweep": _scaled("one", "two")})
    operations = _operations()
    plan = _compile(project, operations)
    assert not plan.diagnostics
    report, requests, names = _repeat_request(plan)
    elements = [plan.elements[ElementKey(RunKey("default", "analyze", row), "profile")] for row in ("scale=one", "scale=two")]
    assert requests == [element.request_id for element in elements]
    assert names == ["One", "Two"]
    assert [binding.element for binding in report.repeated["velocity_summary"]] == [element.key for element in elements]

    report_document = deepcopy(project.documents["velocity-report"])
    report_step = deepcopy(project.steps["report"])
    project = _repeating(project, "scale", analyze={"sweep": _scaled("one", "two", "three")})
    grown = _compile(project, operations)
    assert not grown.diagnostics
    assert project.documents["velocity-report"] == report_document and project.steps["report"] == report_step
    _, requests, names = _repeat_request(grown)
    assert names == ["One", "Two", "Three"] and len(set(requests)) == 3


def test_a_repeat_reads_a_value_carried_through_an_input_axis_and_the_rule_narrows_it():
    from tests.test_project_analyze_plan import _conditions

    project = _report_project()
    conditions = _conditions().model_dump(mode="json", exclude_unset=True)
    conditions["sweep"]["axes"]["mass"]["values"]["light"] = deepcopy(
        conditions["sweep"]["axes"]["mass"]["values"]["nominal"]
    ) | {"value": 0.5}
    for value in conditions["sweep"]["axes"]["mass"]["values"]:
        conditions["sweep"]["axes"]["mass"]["values"][value]["label"] = value.title()
    project.steps["baseline"] = Step.model_validate(conditions | {"label": "Baseline"})
    project = _repeating(project, "mass", analyze={"sweep": {"axes": {"evaluated": {"input": "states"}}}})
    project.steps["report"].inputs["velocity_summary"] = project.steps["report"].inputs["velocity_summary"].model_copy(
        update={"where": StepReference.model_validate(
            {"step": "analyze", "where": {"rule": "mass=heavy,light"}},
        ).where},
    )
    plan = _compile(project, _operations())
    assert not plan.diagnostics
    _, requests, names = _repeat_request(plan)
    assert names == ["Heavy", "Light"]
    assert len(set(requests)) == 2


def test_a_repeat_that_cannot_name_each_run_is_one_problem_on_its_block():
    operations = _operations()
    unknown = _compile(_repeating(_report_project(), "ensemble", analyze={"sweep": _scaled("one", "two")}), operations)
    shared = _compile(
        _repeating(_report_project(), "scale", analyze={"sweep": _scaled("one", "two", other=("x", "y"))}), operations,
    )
    for plan, detail in ((unknown, "ensemble is not swept in Analyze"), (shared, "2 runs have scale One")):
        (problem,) = plan.diagnostics
        assert (problem.path, problem.document) == ("payload.blocks.1.repeat.axis", "velocity-report")
        assert detail in problem.detail
        assert all(run.kind != "report" for run in plan.runs)

    with pytest.raises(ValueError, match="same axis"):
        ReportDocument.model_validate({"title": "Two axes", "blocks": [
            {"figure": "gains", "repeat": {"axis": "ensemble"}}, {"figure": "gains", "repeat": {"axis": "seed"}},
        ]})
    with pytest.raises(ValueError, match="same axis"):
        ReportDocument.model_validate({"title": "One repeats", "blocks": [
            {"figure": "gains", "repeat": {"axis": "ensemble"}}, {"figure": "gains"},
        ]})


def test_a_report_without_a_repeat_stores_and_requests_nothing_of_it():
    plan = _compile(_report_project(), _operations())
    report = _report_run(plan)
    raw = plan.requests[report.request_id]
    assert b"repeat" not in raw
    assert not any(b"repeat" in document for document in plan.documents.values())
    assert not report.repeated
