"""Plan the real saved Evaluate and typed velocity figure without result access."""

from copy import deepcopy
import json
from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from feedbax.builtins.figure_templates import VelocitySummary, VelocitySummarySettings
from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.project_inputs import StepReference, SubsetTerms
from feedbax.contracts.base import sha256_bytes
from feedbax.contracts.figure_document import STORED_FIGURE_DOCUMENT_SCHEMA_ID, StoredFigureDocument
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.project import BasedDocument, RootDocument, DocumentReference, Project, Step
from feedbax.application.project_writer import dump_studio_project, dump_text_project
from feedbax.contracts.project_io import (
    ProjectConfiguration,
    StudioProjectFile,
    load_text_project,
    parse_studio_project,
)
from feedbax.planner.project_plan import (
    ElementChange,
    ElementKey,
    PlannedAnalyzeRun,
    ProjectPlanMemo,
    RunKey,
    compile_project,
    diff_analyze_elements,
)
from feedbax.contracts.project_resolution import BaseReaders, ResolutionCode
from feedbax.contracts.project_sweep import Sweep, model_field_path
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.request_refs import ProductRef
from feedbax.contracts.rollout import RolloutParameters
from feedbax.application.bundle import new_application_registry_bundle
from feedbax.web.app import create_app
from tests.support.managed_train_fixture import managed_evaluation_step, managed_train_project


_KEY = RunKey("default", "analyze", "default")
_FIXTURES = Path(__file__).resolve().parents[1] / "web/e2e/studio/fixtures"


def _project() -> Project:
    project = managed_train_project()
    project.steps["baseline"] = Step.model_validate(managed_evaluation_step("train") | {"label": "Baseline"})
    project.documents["velocity-analysis"] = RootDocument.model_validate(
        {
            "label": "Velocity analysis",
            "schema": ANALYSIS_SCHEMA,
            "payload": json.loads((_FIXTURES / "velocity-analysis.json").read_bytes()) | {
                "inputs": {"states": {"kind": "dataset"}},
            },
        }
    )
    project.documents["velocity-figure"] = RootDocument.model_validate(
        {
            "label": "Velocity figure",
            "schema": STORED_FIGURE_DOCUMENT_SCHEMA_ID,
            "payload": {
                "data": ["summary"],
                "theme": "plotly_white",
                "layout": {"velocity": {"row": 1, "col": 1}},
                "layers": {"bounds": {
                    "mark": "band",
                    "role": "summary",
                    "panel": "velocity",
                    "select": {"checkpoint": {"index": 0}},
                    "group": ["condition"],
                    "encode": {"x": "state_time", "y": "mean", "lower": "lower", "upper": "upper"},
                }},
            },
        }
    )
    project.steps["analyze"] = Step.model_validate(
        {
            "label": "Analyze",
            "kind": "analyze",
            "base": {"document": "velocity-analysis"},
            "inputs": {"states": {"step": "baseline"}},
        }
    )
    return project


def _conditions() -> Step:
    mass = model_field_path(ModelAddress.model_validate({
        "composites": [],
        "element": {"kind": "field", "parent": {"kind": "component", "id": "plant"}, "path": ["fields", "mass"]},
    }))
    return Step.model_validate(managed_evaluation_step("train") | {"sweep": {"axes": {"mass": {"values": {
        name: {"value": value, "patches": {mass: {"value": value}}}
        for name, value in (("nominal", 1), ("heavy", 2))
    }}}}})


def _operations():
    bundle = new_application_registry_bundle()
    bundle.seal()
    return bundle.operations


def _decode(plan, name):
    element = plan.elements[ElementKey(_KEY, name)]
    return decode_request(plan.requests[element.request_id], plan.documents.__getitem__)


def test_text_and_studio_compile_the_same_saved_evaluate_element_plan(tmp_path):
    project = _project()
    project.documents["velocity-analysis"].payload["operations"]["summarize"]["params"]["bounds_scale"] = 1.5
    operations = _operations()
    upstream = project.model_copy(deep=True)
    upstream.steps.pop("analyze")
    baseline = compile_project(upstream)
    for name, content in dump_text_project(
        project, ProjectConfiguration(project="reaching", store="results")
    ).items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(content)
    text = load_text_project(tmp_path)
    studio = parse_studio_project(
        dump_studio_project(StudioProjectFile(project=project, presentation={}))
    )
    plan = compile_project(text.project, operations=operations, source_runs=(_KEY,))
    assert plan == compile_project(studio.project, operations=operations, source_runs=(_KEY,))
    assert not plan.diagnostics
    assert plan.runs == baseline.runs
    assert all(plan.requests[key] == raw for key, raw in baseline.requests.items())
    assert all(plan.documents[key] == raw for key, raw in baseline.documents.items())
    (row,) = (item for item in plan.rows if isinstance(item, PlannedAnalyzeRun))
    assert row.key == _KEY and tuple(key.name for key in row.elements) == ("align", "summarize", "profile")
    assert row.document_ids == {
        "payload": "velocity-analysis",
        "payload.views.profile.figure": "velocity-figure",
    }
    align, summary, figure = (_decode(plan, key.name) for key in row.elements)
    assert [item.kind for item in (align, summary, figure)] == ["analyze", "analyze", "render"]
    evaluate = next(run for run in plan.runs if run.kind == "evaluate")
    assert align.inputs["states"][0].reference == ProductRef(
        request_id=evaluate.request_id, role="states"
    )
    assert summary.inputs["dataset"][0].reference == ProductRef(
        request_id=align.id, role="velocity"
    )
    assert figure.inputs["summary"][0].reference == ProductRef(
        request_id=summary.id, role="summary"
    )
    assert row.elements[ElementKey(_KEY, "profile")].inputs["summary"][0].element == ElementKey(_KEY, "summarize")
    assert figure.spec.document == StoredFigureDocument.model_validate(project.documents["velocity-figure"].payload).lower()
    rollout = decode_request(plan.requests[evaluate.request_id], plan.documents.__getitem__)
    condition = RolloutParameters.model_validate(rollout.spec.params).condition_id()
    assert figure.spec.names["condition"] == {condition: "Baseline"}
    source = plan.sources[_KEY]["/payload/operations/summarize/params/bounds_scale"]
    assert (source.kind, source.name, source.path) == (
        "document",
        "velocity-analysis",
        "/operations/summarize/params/bounds_scale",
    )


def test_speed_template_plans_in_studio_and_labels_evaluate_conditions(tmp_path, monkeypatch):
    project = _project()
    project.documents["heavy-model"] = BasedDocument.model_validate({
        "label": "Heavy model",
        "schema": project.documents["point-mass"].schema_id,
        "base": {"document": "point-mass"},
        "differences": {"/interior/components/plant/fields/mass": {"value": 2}},
    })
    evaluate = managed_evaluation_step("train") | {"label": "Heavy check"}
    evaluate["base"]["inline"]["trial_documents"] = {"model": {"document": "heavy-model"}}
    project.steps["baseline"] = Step.model_validate(evaluate)
    analysis = project.documents["velocity-analysis"].payload
    velocity = analysis["operations"]["align"]["params"]["velocity"]
    analysis["operations"] = {
        "speed": {
            "label": "Speed",
            "operation": "feedbax.trial_speed",
            "params": {"velocity": velocity},
            "inputs": {"states": {"input": "states"}},
        },
    }
    analysis["views"] = {
        "profile": {
            "label": "Profile",
            "figure": {"template": "feedbax.SpeedByTrial"},
            "inputs": {"speed": {"element": "speed", "product": "speed"}},
        },
    }
    bundle = new_application_registry_bundle()
    bundle.seal()
    plan = compile_project(project, operations=bundle.operations, figure_templates=bundle.figure_templates)
    assert not plan.diagnostics
    rollout = next(run for run in plan.runs if run.kind == "evaluate")
    assert not rollout.problems and rollout.label is None
    spec = decode_request(plan.requests[rollout.request_id], plan.documents.__getitem__).spec
    condition = RolloutParameters.model_validate(spec.params).condition_id()
    figure = _decode(plan, "profile")
    assert figure.spec.names["condition"] == {condition: "Heavy check"}
    assert figure.inputs["speed"][0].reference == ProductRef(request_id=_decode(plan, "speed").id, role="speed")
    project.documents["velocity-analysis"].label = "Movement analysis"
    root = tmp_path / "reach"
    for name, content in dump_text_project(project, ProjectConfiguration(project="reach", store="results")).items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(tmp_path / "host"))
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        snapshot = client.get("/api/projects/reach").json()
        assert snapshot["project"]["documents"]["velocity-analysis"]["label"] == "Movement analysis"
        assert snapshot["project"]["documents"]["velocity-figure"]["label"] == "Velocity figure"
        assert snapshot["project"]["steps"]["train"]["label"] == "Train"
        assert snapshot["variant_names"]["default"]["elements"]["analyze"] == {"speed": "Speed", "profile": "Profile"}
        assert "names" not in snapshot
        response = client.get("/api/projects/reach/train-runs", params={"revision": snapshot["revision"], "window_map": True})
        assert response.status_code == 200, response.text
        saved = response.json()
        window = saved["window_map"]
        assert "document_names" not in window
        assert saved["rows"][0]["name"] == "Train"
        assert next(row for row in window["rows"] if row["key"]["step"] == "train")["name"] == "Train"
        elements = {item["name"]: item for item in window["analysis_elements"]}
        assert [request["request_id"] for request in elements["profile"]["requests"]] == [figure.id]


def test_one_unlabelled_run_has_its_steps_display_name():
    project = _project()
    project.steps["train"].label = "Controller training"
    project.steps["train"].sweep = Sweep.model_validate({"rows": {"solo": {}}})
    plan = compile_project(project)
    row = plan.row(RunKey("default", "train", "solo"))
    assert row.label is None
    assert row.name == "Controller training"
    assert next(run for run in plan.runs if run.key == row.key) is row


def test_snapshot_names_follow_authored_edits_and_variant_overrides(tmp_path):
    from feedbax.contracts.studio_project import StudioProjectPatch
    from feedbax.web.services.project_folder import ProjectFolderService

    project = _project()
    project.steps["analyze"].label = "Movement"
    project.documents["velocity-analysis"].label = "Analysis"
    project.documents["velocity-analysis"].payload["operations"]["align"]["label"] = "Align velocity"
    project.documents["broken-document"] = BasedDocument(
        label="Broken document",
        schema=STORED_FIGURE_DOCUMENT_SCHEMA_ID, base={"document": "absent-figure"},
    )
    project.sweep = Sweep.model_validate({"rows": {
        "baseline": {},
        "compare": {"patches": {
            "steps.analyze.label": {"value": "Compare"},
            "documents.velocity-analysis.label": {"value": "Comparison analysis"},
            "documents.velocity-analysis.payload.operations.align.label": {"value": "Align comparison"},
        }},
    }})
    for name, content in dump_text_project(project, ProjectConfiguration(project="reach", store="results")).items():
        path = tmp_path / "reach" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    folders = ProjectFolderService(tmp_path)
    before = folders.read("reach")
    assert before.project.steps["analyze"].label == "Movement"
    assert before.project.documents["velocity-analysis"].payload["operations"]["align"]["label"] == "Align velocity"
    assert before.variant_names["compare"].steps["analyze"] == "Compare"
    assert before.variant_names["compare"].documents["velocity-analysis"] == "Comparison analysis"
    assert before.variant_names["compare"].elements["analyze"]["align"] == "Align comparison"
    problem, = before.problems
    assert problem.missing_subject == "absent-figure"

    after = folders.patch("reach", StudioProjectPatch.model_validate({
        "revision": before.revision,
        "address": {"kind": "document", "id": "velocity-analysis"},
        "patches": [{"op": "replace", "path": "/label", "value": "New name"}],
    }))
    assert after.project.documents["velocity-analysis"].label == "New name"
    assert after.variant_names["baseline"].documents["velocity-analysis"] == "New name"
    assert after.variant_names["compare"].documents["velocity-analysis"] == "Comparison analysis"


def fitting(catalog: dict, element: str, role: str) -> list:
    return [verdict["source"] for verdict in catalog["sources"][element][role] if "refused" not in verdict]


def test_analyze_authoring_returns_the_sources_and_changes_of_a_narrowed_edit(tmp_path, monkeypatch):
    project = _project()
    analysis = project.documents["velocity-analysis"].payload
    velocity = analysis["operations"]["align"]["params"]["velocity"]
    analysis["views"]["profile"] = {"label": "Profile", "figure": {"template": "feedbax.SpeedByTrial"}, "inputs": {}}
    summary = analysis["operations"]["summarize"]
    summary["params"].pop("ddof")
    analysis["views"]["summary"] = {
        "label": "Summary",
        "figure": {"template": "feedbax.VelocitySummary"}, "inputs": {},
    }
    project.steps["other-analysis"] = project.steps["analyze"]
    for name, content in dump_text_project(project, ProjectConfiguration(project="reach", store="results")).items():
        path = tmp_path / "reach" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(tmp_path / "host"))
    url = "/api/projects/reach"
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        revision = client.get(url).json()["revision"]
        body = {"revision": revision, "key": {"variant": "default", "step": "analyze", "row": "default"}}
        initial = client.post(f"{url}/authoring/analyze", json=body)
        assert initial.status_code == 200, initial.text
        before = initial.json()
        catalog = {item["key"]: item for item in before["operations"]}
        align = catalog["feedbax.aligned_velocity"]
        roots = catalog["feedbax.fixed_points"]
        assert align["inputs"]["states"]["label"] == "States"
        assert align["outputs"]["velocity"]["label"] == "Aligned velocity"
        assert {role: port["label"] for role, port in roots["inputs"].items()} == {"model": "Model", "task": "Task"}
        assert before["operation_outputs"]["align"]["velocity"]["label"] == "Aligned velocity"
        assert before["states"] is None
        assert fitting(before, "profile", "speed") == []
        assert {"element": "align", "product": "velocity"} in fitting(before, "summarize", "dataset")
        assert fitting(before, "summary", "summary") == []
        assert [
            (verdict["source"], verdict["refused"]) for verdict in before["sources"]["profile"]["speed"] if verdict.get("refused")
        ] == [
            ({"element": "align", "product": "velocity"}, "Not the data this input reads"),
            ({"input": "states"}, "Its runs are not done"),
        ]
        assert {problem["path"]: problem["place"]["field"] for problem in before["problems"]} == {
            "payload.operations.summarize.params.ddof": "/params/ddof",
            "payload.views.profile.inputs.speed": "/inputs/speed",
            "payload.views.summary.inputs.summary": "/inputs/summary",
        }

        edit = client.post(f"{url}/authoring/analyze", json=body | {
            "change": {"kind": "edit", "edits": [{
                "op": "add", "path": "/operations/trial_speed", "value": {
                    "label": "Operation",
                    "operation": "feedbax.trial_speed", "params": {"velocity": velocity},
                    "inputs": {"states": {"input": "states"}},
                },
            }, {"op": "add", "path": "/operations/summarize/params/ddof", "value": 0}]},
        })
        assert edit.status_code == 200, edit.text
        after = edit.json()
        assert after["document"] == after["created"][0]["id"] != before["document"]
        assert "/operations/trial_speed" in after["changed"]
        assert after["created"][0]["document"]["differences"]["/operations/summarize/params/ddof"] == {"value": 0}
        assert fitting(after, "profile", "speed") == [{"element": "trial_speed", "product": "speed"}]
        assert fitting(after, "summary", "summary") == [{"element": "summarize", "product": "summary"}]
        assert {problem["place"]["field"] for problem in after["problems"]} == {"/inputs/speed", "/inputs/summary"}
        assert client.get(url).json()["revision"] == revision


def test_add_figure_layer_allocates_a_key_across_based_analyses(tmp_path, monkeypatch):
    project = _project()
    profile = project.documents["velocity-analysis"].payload["views"]["profile"]
    profile["figure"] = deepcopy(project.documents["velocity-figure"].payload)
    layer = {
        "mark": "line", "role": "summary", "panel": "velocity",
        "encode": {"x": "state_time", "y": "mean"}, "group": ["condition"],
    }
    project.documents["alternative"] = BasedDocument(
        schema=ANALYSIS_SCHEMA, label="Alternative", base={"document": "velocity-analysis"},
        differences={"/views/profile/figure/layers/line": {"value": layer}},
    )
    root = tmp_path / "reach"
    for name, content in dump_text_project(project, ProjectConfiguration(project="reach", store="results")).items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(tmp_path / "host"))
    url = "/api/projects/reach"
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        revision = client.get(url).json()["revision"]
        response = client.post(f"{url}/authoring/analyze", json={
            "revision": revision, "key": {"variant": "default", "step": "analyze", "row": "default"},
            "change": {"kind": "add_figure_layer", "view": "profile", "layer": layer},
        })
        assert response.status_code == 200, response.text
        edit = response.json()
        assert "trial-summary" in edit["figure"]["layers"]
        assert edit["created_layer"] == "line-2"
        saved = client.patch(url, json={"revision": revision, "files": edit["files"], "created": edit["created"]})
        assert saved.status_code == 200, saved.text
        document = saved.json()["project"]["documents"]["velocity-analysis"]
        layers = document["payload"]["views"]["profile"]["figure"]["layers"]
        assert list(layers) == ["bounds", "line-2"] and layers["line-2"] == layer
    runtime = _decode(compile_project(load_text_project(root).project, operations=_operations()), "profile")
    assert [item.name for item in runtime.spec.document.layers] == ["bounds", "line-2"]


def test_analyze_projects_effective_styles_without_adding_them_to_the_figure(tmp_path, monkeypatch):
    project = _project()
    figure = deepcopy(project.documents["velocity-figure"].payload)
    span = {"mark": "span", "role": "summary", "panel": "velocity", "encode": {"axis": "x", "start": 0, "end": 1}}
    figure["layers"].update({"hold": span, "hidden": span | {"style": {"fill_alpha": 0}}})
    figure["color_scales"] = {"speed": {"kind": "continuous"}, "group": {"kind": "ordinal", "legend": False}}
    project.documents["velocity-analysis"].payload["views"]["profile"]["figure"] = figure
    root = tmp_path / "reach"
    for name, content in dump_text_project(project, ProjectConfiguration(project="reach", store="results")).items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(tmp_path / "host"))
    url = "/api/projects/reach"
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        opened = client.get(url).json()
        revision = opened["revision"]
        stored = opened["project"]["documents"]["velocity-analysis"]["payload"]["views"]["profile"]["figure"]
        assert "style" not in stored["layers"]["hold"]
        assert stored["color_scales"]["speed"] == {"kind": "continuous"}

        body = {"revision": revision, "key": {"variant": "default", "step": "analyze", "row": "default"}}
        response = client.post(f"{url}/authoring/analyze", json=body)
        assert response.status_code == 200, response.text
        values = response.json()["figure_values"]["profile"]
        # A data role is named by its kind and place in the figure, never by its key ("summary").
        assert response.json()["figure_roles"]["profile"] == {"summary": "Data"}
        assert values == {
            "layers": {"bounds": {"name": "Band"}, "hold": {"name": "Span", "fill_alpha": 0.15},
                       "hidden": {"name": "Span 2", "fill_alpha": 0}},
            "color_scales": {"speed": {"name": "Continuous 1", "legend": True, "palette": "viridis"},
                             "group": {"name": "Ordinal 1", "legend": False, "palette": "category10"}},
            "panels": {"velocity": {"name": "Row 1, column 1"}},
        }

        prepared = client.post(f"{url}/authoring/analyze", json=body | {
            "change": {"kind": "edit", "edits": [{
                "op": "add", "path": "/views/profile/figure/layers/hold/style", "value": {"fill_alpha": 0.5},
            }]},
        })
        assert prepared.status_code == 200, prepared.text
        change = prepared.json()
        saved = client.patch(url, json={"revision": revision, "files": change["files"], "created": change["created"]})
        assert saved.status_code == 200, saved.text
        reopened = client.get(url).json()
        stored = reopened["project"]["documents"]["velocity-analysis"]["payload"]["views"]["profile"]["figure"]
        assert stored["layers"]["hold"]["style"] == {"fill_alpha": 0.5}
        assert stored["color_scales"]["speed"] == {"kind": "continuous"}


def test_managed_wire_review_uses_plan_ports_without_writing_a_draft():
    from feedbax.contracts.operation import DatasetPort
    from feedbax.contracts.studio_analyze import StudioAnalyzeWire
    from feedbax.project_folder import preview_authored_files
    from feedbax.web.services.analyze_authoring import OfferedDataset, analyze_edit

    project = _project()
    registry = _operations()
    document = project.documents["velocity-analysis"].payload
    summary = document["operations"]["summarize"]
    ddof = summary["params"].pop("ddof")
    summary["inputs"].clear()
    (draft_row,) = (row for row in compile_project(project, operations=registry).rows if isinstance(row, PlannedAnalyzeRun))
    assert draft_row.inputs["states"][0].producer == RunKey("default", "baseline", "default")
    states_port = registry.resolve("feedbax.aligned_velocity").value.definition.inputs["states"]
    states = OfferedDataset(DatasetPort(schema_ids=(states_port.schema_ids[0],)), operation_output=False)

    def review(element, role, source):
        plan = compile_project(project, operations=registry)
        wire = StudioAnalyzeWire(kind="wire", element=element, role=role, source=source)
        stored, _ = analyze_edit(project, plan, _KEY, "velocity-analysis", wire, frozenset(), registry, states)
        return stored.files

    # The generic operation can be wired to any dataset while its settings are incomplete.
    assert review("summarize", "dataset", {"input": "states"})
    result = review("summarize", "dataset", {"element": "align", "product": "velocity"})
    wired = preview_authored_files(project, result).documents["velocity-analysis"].payload
    assert wired["operations"]["summarize"]["inputs"] == {"dataset": {"element": "align", "product": "velocity"}}
    assert summary["inputs"] == {}
    assert "ddof" not in summary["params"]
    summary["inputs"]["dataset"] = {"element": "align", "product": "velocity"}
    assert not review("summarize", "dataset", {"element": "align", "product": "velocity"})

    summary["params"]["ddof"] = ddof
    view = document["views"]["profile"]
    view["inputs"].clear()
    draft_plan = compile_project(project, operations=registry)
    draft_row = next(row for row in draft_plan.rows if isinstance(row, PlannedAnalyzeRun))
    assert draft_row.figures["profile"].data == ("summary",)
    assert not draft_row.requests("profile")
    reviewed = review("profile", "summary", {"element": "summarize", "product": "summary"})
    wired = preview_authored_files(project, reviewed).documents["velocity-analysis"].payload
    assert wired["views"]["profile"]["inputs"] == {"summary": {"element": "summarize", "product": "summary"}}
    assert view == {"label": "Profile", "figure": {"document": "velocity-figure"}, "inputs": {}}


def test_element_edit_and_upstream_attribution_leave_independent_requests_equal():
    project = _project()
    operations = _operations()
    memo = ProjectPlanMemo()
    original = compile_project(project, operations=operations, memo=memo)
    edited = deepcopy(project)
    edited.documents["velocity-analysis"].payload["operations"]["summarize"]["params"][
        "bounds_scale"
    ] = 2.0
    revised = compile_project(edited, operations=operations, memo=memo)
    assert revised == compile_project(edited, operations=operations)
    assert revised.runs == original.runs
    align, summary, figure = (ElementKey(_KEY, name) for name in ("align", "summarize", "profile"))
    assert diff_analyze_elements(original, revised) == {
        align: ElementChange("unchanged"),
        summary: ElementChange("changed", "payload.operations.summarize.params.bounds_scale"),
        figure: ElementChange("changed", "payload.views.profile.inputs.summary", summary),
    }
    edited.documents["velocity-figure"].payload["theme"] = "plotly_dark"
    figure_edit = compile_project(edited, operations=operations, memo=memo)
    assert diff_analyze_elements(revised, figure_edit) == {
        align: ElementChange("unchanged"),
        summary: ElementChange("unchanged"),
        figure: ElementChange("changed", "payload.views.profile.figure.theme"),
    }


def test_named_figure_matches_inline_and_variant_edit_reaches_both_views():
    project = _project()
    views = project.documents["velocity-analysis"].payload["views"]
    views["second"] = deepcopy(views["profile"])
    views["inline"] = deepcopy(views["profile"])
    views["inline"]["figure"] = deepcopy(project.documents["velocity-figure"].payload)
    project.sweep = Sweep.model_validate({"rows": {"base": {}, "dark": {}}})
    operations = _operations()
    memo = ProjectPlanMemo()
    base, dark = (RunKey(variant, "analyze", "default") for variant in ("base", "dark"))
    initial = compile_project(project, operations=operations, source_runs=(base, dark), memo=memo)
    assert not initial.diagnostics
    keys = {ElementKey(row, view) for row in (base, dark) for view in views}
    (request_id,) = {initial.elements[key].request_id for key in keys}
    inline = deepcopy(project)
    inline_views = inline.documents["velocity-analysis"].payload["views"]
    for view in inline_views.values():
        view["figure"] = deepcopy(inline_views["inline"]["figure"])
    reference = compile_project(inline, operations=operations)
    assert initial.requests[request_id] == reference.requests[request_id]
    assert initial.documents == reference.documents

    pinned = deepcopy(project)
    document = pinned.documents["velocity-figure"]
    raw = json.dumps(document.payload).encode()
    document.payload = {"path": "../shared-figure.json", "sha256": sha256_bytes(raw)}
    reads = []

    def read_external(path):
        reads.append(path)
        return raw

    pin_plan = compile_project(
        pinned, operations=operations, source_runs=(base, dark),
        readers=BaseReaders(figure_external=read_external),
    )
    assert not pin_plan.diagnostics
    assert pin_plan.requests == initial.requests and pin_plan.documents == initial.documents
    assert reads == ["../shared-figure.json"]
    pin_source = pin_plan.sources[dark]["/payload/views/second/figure/theme"]
    assert (pin_source.kind, pin_source.name, pin_source.path) == ("document", "../shared-figure.json", "/theme")

    project.sweep = Sweep.model_validate({"rows": {
        "base": {}, "dark": {"patches": {"documents.velocity-figure.payload.theme": {"value": "plotly_dark"}}},
    }})
    revised = compile_project(project, operations=operations, source_runs=(base, dark), memo=memo)
    assert not revised.diagnostics and revised.runs == initial.runs
    assert revised == compile_project(project, operations=operations, source_runs=(base, dark))
    changes = diff_analyze_elements(initial, revised)
    assert {key: value for key, value in changes.items() if value.state != "unchanged"} == {
        ElementKey(dark, view): ElementChange("changed", f"payload.views.{view}.figure.theme")
        for view in ("profile", "second")
    }
    assert revised.requests[request_id] == initial.requests[request_id]
    assert len({revised.elements[ElementKey(dark, view)].request_id for view in ("profile", "second")}) == 1
    for view in ("profile", "second"):
        source = revised.sources[dark][f"/payload/views/{view}/figure/theme"]
        assert (source.kind, source.name, source.path) == ("variant", "dark", "/documents/velocity-figure/payload/theme")


def test_figure_request_review_uses_keys_and_keeps_layer_order():
    project = _project()
    layers = project.documents["velocity-figure"].payload["layers"]
    layers["zero"] = {"mark": "rule", "role": "summary", "panel": "velocity", "encode": {"axis": "y", "at": 0}}
    operations = _operations()
    before = compile_project(project, operations=operations, capture_sources=True)
    profile = ElementKey(_KEY, "profile")
    assert not before.diagnostics

    edited = deepcopy(project)
    edited.documents["velocity-figure"].payload["layers"]["bounds"]["style"] = {"line_dash": "dash"}
    after = compile_project(edited, operations=operations, capture_sources=True)
    change = diff_analyze_elements(before, after)[profile]
    assert change.path == "payload.views.profile.figure.layers.bounds.style.line_dash"
    assert change.after_source.path == "/layers/bounds/style/line_dash"

    reordered = deepcopy(project)
    reordered.documents["velocity-figure"].payload["layers"] = dict(reversed(list(layers.items())))
    after_order = compile_project(reordered, operations=operations, capture_sources=True)
    assert after_order.elements[profile].request_id != before.elements[profile].request_id
    assert [layer.name for layer in _decode(after_order, "profile").spec.document.layers] == ["zero", "bounds"]
    assert diff_analyze_elements(before, after_order)[profile].path == "payload.views.profile.figure.layers"


def test_installed_figure_template_shares_identity_with_its_inline_figure():
    project = _project()
    authored = project.documents["velocity-figure"]
    profile = project.documents["velocity-analysis"].payload["views"]["profile"]
    saved_source = profile["figure"]
    profile["figure"] = StoredFigureDocument.from_lowered(VelocitySummary(VelocitySummarySettings())).model_dump(
        mode="json", exclude_unset=True,
    )
    bundle = new_application_registry_bundle()
    bundle.seal()
    memo = ProjectPlanMemo()

    def plan():
        return compile_project(
            project, operations=bundle.operations, figure_templates=bundle.figure_templates, memo=memo,
        )

    inline = _decode(plan(), "profile")
    profile["figure"] = saved_source
    authored.payload = {"template": "feedbax.VelocitySummary"}
    named = _decode(plan(), "profile")
    assert named.id == inline.id
    assert named.spec == inline.spec

    authored.payload["settings"] = {"checkpoint_index": 0}
    assert _decode(plan(), "profile").id == inline.id

    authored.payload["settings"]["checkpoint_index"] = 1
    changed = _decode(plan(), "profile")
    assert changed.id != inline.id
    assert changed.spec.document.layers[0].select["checkpoint"].index == 1

    authored.payload["settings"]["checkpoint_index"] = -1
    invalid = plan()
    (problem,) = invalid.diagnostics
    assert problem.document_path == "payload.settings.checkpoint_index"

    authored.payload["template"] = "missing.Figure"
    unresolved = plan()
    (problem,) = unresolved.diagnostics
    assert (problem.path, problem.document_path) == (
        "payload.views.profile.figure.template", "payload.template",
    )
    assert problem.missing_key == "missing.Figure"
    assert set(unresolved.elements) == {ElementKey(_KEY, "align"), ElementKey(_KEY, "summarize")}


def test_named_figure_pin_does_not_supply_an_external_train_base():
    project = _project()
    train = project.steps["train"]
    raw = json.dumps(train.base.inline).encode()
    project.documents["train-pin"] = RootDocument.model_validate({
        "label": "Train pin",
        "schema": STORED_FIGURE_DOCUMENT_SCHEMA_ID,
        "payload": {"path": "train.json", "sha256": sha256_bytes(raw)},
    })
    project.steps["external"] = train.model_copy(update={"base": DocumentReference(document="train-pin")})
    reads = []

    def read_figure(path):
        reads.append(path)
        return raw

    plan = compile_project(project, operations=_operations(), readers=BaseReaders(figure_external=read_figure))
    assert reads == []
    assert not any(run.key.step == "external" for run in plan.runs)
    assert any(problem.step == "external" for problem in plan.diagnostics)


def test_refuses_named_figure_at_its_authored_field_and_keeps_inline_sibling():
    project = _project()
    operations = _operations()
    figure = project.documents["velocity-figure"]
    views = project.documents["velocity-analysis"].payload["views"]
    views["inline"] = deepcopy(views["profile"])
    views["inline"]["figure"] = deepcopy(figure.payload)
    initial = compile_project(project, operations=operations)
    assert not initial.diagnostics
    figure.schema_id = "example.not-a-figure"
    wrong_schema = compile_project(project, operations=operations)
    (problem,) = wrong_schema.diagnostics
    assert (problem.code, problem.document, problem.document_path, problem.path) == (
        ResolutionCode.INVALID_DOCUMENT, "velocity-figure", "schema", "payload.views.profile.figure",
    )

    figure.schema_id = STORED_FIGURE_DOCUMENT_SCHEMA_ID
    figure.payload["layers"]["bounds"].setdefault("style", {})["band_alpha"] = -1
    malformed = compile_project(project, operations=operations)
    (problem,) = malformed.diagnostics
    assert (problem.code, problem.document, problem.document_path, problem.path, problem.element) == (
        ResolutionCode.INVALID_DOCUMENT, "velocity-figure", "payload.layers.bounds.style.band_alpha",
        "payload.views.profile.figure.layers.bounds.style.band_alpha", "profile",
    )
    for refused in (wrong_schema, malformed):
        assert set(refused.elements) == set(initial.elements) - {ElementKey(_KEY, "profile")}
        assert all(refused.elements[key].request_id == initial.elements[key].request_id for key in refused.elements)


def test_element_aliases_share_identity_and_refusals_name_the_authored_element():
    project = _project()
    operations = _operations()
    original = compile_project(project, operations=operations)
    document = project.documents["velocity-analysis"].payload
    document["operations"]["alias"] = deepcopy(document["operations"]["align"])
    document["operations"]["summarize"]["inputs"]["dataset"]["element"] = "alias"
    changed = compile_project(project, operations=operations)
    assert changed.requests == original.requests
    assert changed.elements[ElementKey(_KEY, "alias")].request_id == _decode(original, "align").id
    assert changed.elements[ElementKey(_KEY, "summarize")].inputs["dataset"][0].element == ElementKey(
        _KEY, "alias"
    )

    document["operations"]["summarize"]["params"]["ddof"] = -1
    refused = compile_project(project, operations=operations)
    assert {(item.element, item.path, item.document) for item in refused.diagnostics} == {
        ("summarize", "payload.operations.summarize.params.ddof", "velocity-analysis"),
        ("profile", "payload.views.profile.inputs.summary", "velocity-analysis"),
    }
    assert set(refused.elements) == {ElementKey(_KEY, "align"), ElementKey(_KEY, "alias")}


def test_figure_plans_stacked_member_keys_and_refuses_a_display_name_at_selection(tmp_path, monkeypatch):
    project = _project()
    project.steps["other"] = Step.model_validate(managed_evaluation_step("train") | {"label": "Other rollout"})
    project.steps["analyze"].inputs["states"] = [StepReference(step="baseline"), StepReference(step="other")]
    profile = project.documents["velocity-analysis"].payload["views"]["profile"]
    profile["inputs"]["summary"] = {"input": "states"}
    layers = project.documents["velocity-figure"].payload["layers"]
    layers["bounds"] = {
        "mark": "line", "role": "summary", "panel": "velocity", "group": ["member", "trial"],
        "select": {"member": "baseline/default", "checkpoint": {"index": 0}},
        "encode": {"x": "state_time", "y": {
            "variable": "/v1/model/state/plant/effector~1position", "select": {"xy": "x"},
        }}, "style": {"label": "{member}"},
    }
    operations = _operations()
    plan = compile_project(project, operations=operations)
    assert not plan.diagnostics
    analyzed = plan.row(_KEY)
    assert isinstance(analyzed, PlannedAnalyzeRun)
    states = analyzed.dataset_inputs["states"]
    assert states.coordinates["member"].inline_values == ("baseline/default", "other/default")
    assert states.value_labels["member"] == {"baseline/default": "Baseline", "other/default": "Other rollout"}
    assert _decode(plan, "profile").spec.names["member"] == states.value_labels["member"]

    layers["bounds"]["select"]["member"] = "Baseline"
    refused = compile_project(project, operations=operations)
    assert ElementKey(_KEY, "profile") not in refused.elements
    (problem,) = refused.diagnostics
    assert problem.path == "payload.views.profile.figure.layers.bounds.select.member"
    assert "Member" in problem.detail
    for name, content in dump_text_project(project, ProjectConfiguration(project="reach", store="results")).items():
        path = tmp_path / "reach" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(tmp_path / "host"))
    url = "/api/projects/reach"
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        revision = client.get(url).json()["revision"]
        catalog = client.post(f"{url}/authoring/analyze", json={
            "revision": revision, "key": {"variant": "default", "step": "analyze", "row": "default"},
        })
        assert catalog.status_code == 200, catalog.text
        body = catalog.json()
        assert body["states"]["value_labels"]["member"] == states.value_labels["member"]
        assert set(body["states"]["coordinates"]).isdisjoint({"source", "model"})
        figure_port = body["figure_inputs"]["states"]
        assert figure_port["dimensions"]["source"] == "member"
        members, = [choice for choice in figure_port["selection"] if choice["value"] == "member"]
        assert members["values"]["values"] == [
            {"value": "baseline/default", "label": "Baseline"},
            {"value": "other/default", "label": "Other rollout"},
        ]
        assert "checkpoint" in [choice["value"] for choice in figure_port["index_selection"]]
        assert body["figure_bindings"]["profile"]["/layers/bounds/encode/y/select/xy"] == {
            "kind": "named", "label": "X",
            "coordinate": {"kind": "named", "label": "Cartesian component"},
        }
        assert body["figure_bindings"]["profile"]["/layers/bounds/select/member"]["kind"] == "problem"
        (refusal,) = body["problems"]
        assert refusal["place"]["field"] == "/figure/layers/bounds/select/member"


def test_figure_catalog_matches_plan_for_sweeps_and_shared_color_scales(tmp_path, monkeypatch):
    project = _project()
    project.steps["conditions"] = _conditions()
    project.steps["conditions"].sweep.axes["mass"].label = "Arm mass"
    project.steps["analyze"].inputs["states"] = StepReference(step="conditions")
    profile = project.documents["velocity-analysis"].payload["views"]["profile"]
    profile["inputs"]["summary"] = {"input": "states"}
    figure = project.documents["velocity-figure"].payload
    figure["color_scales"] = {"mass": {"kind": "ordinal"}}
    layer = {
        "mark": "line", "role": "summary", "panel": "velocity", "group": ["mass"], "select": {"mass": "heavy"},
        "encode": {"x": "mass.value", "y": "/v1/model/state/plant/effector~1position",
                   "color": {"field": "mass", "scale": "mass"}},
    }
    figure["layers"] = {"first": layer, "second": deepcopy(layer)}
    operations = _operations()
    valid = compile_project(project, operations=operations)
    assert not valid.diagnostics, valid.diagnostics
    assert ElementKey(_KEY, "profile") in valid.elements

    figure["color_scales"]["mass"]["kind"] = "continuous"
    refused = compile_project(project, operations=operations)
    assert {problem.path for problem in refused.diagnostics} == {
        f"payload.views.profile.figure.layers.{name}.encode.color.field" for name in ("first", "second")
    }
    assert ElementKey(_KEY, "profile") not in refused.elements

    for name, content in dump_text_project(project, ProjectConfiguration(project="reach", store="results")).items():
        path = tmp_path / "reach" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(tmp_path / "host"))
    url = "/api/projects/reach"
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        revision = client.get(url).json()["revision"]
        response = client.post(f"{url}/authoring/analyze", json={
            "revision": revision, "key": {"variant": "default", "step": "analyze", "row": "default"},
        })
    assert response.status_code == 200, response.text
    catalog = response.json()
    offered = catalog["figure_inputs"]["states"]
    assert offered["fields"]["mass"]["dtype"] == "text"
    assert offered["fields"]["mass.value"]["dtype"] == "int"
    assert offered["dimensions"]["mass"] == "mass"
    for kind, expected in (("position", "mass.value"), ("continuous_color", "mass.value"),
                           ("group", "mass"), ("ordinal_color", "mass"), ("line_dash", "mass")):
        assert [choice["value"] for choice in offered[kind] if choice["label"] == "Arm mass"] == [expected]
    statuses = catalog["figure_bindings"]["profile"]
    assert statuses["/layers/first/encode/x"] == {"kind": "named", "label": "Arm mass"}
    assert statuses["/layers/first/encode/color/field"]["kind"] == "problem"

    first = figure["layers"]["first"]
    first["group"] = ["source"]
    first["select"] = {"source": "digest"}
    first["encode"]["x"] = "source"
    rejected = compile_project(project, operations=operations)
    assert {p.path.split("layers.first.", 1)[1] for p in rejected.diagnostics if "layers.first." in p.path} == {
        "group.0", "select.source", "encode.x", "encode.color.field",
    }


def test_figure_binding_fails_closed():
    project = _project()
    operations = _operations()
    project.documents["velocity-figure"].payload["layers"]["bounds"]["encode"]["upper"] = "unknown_upper"
    refused = compile_project(project, operations=operations)
    (problem,) = refused.diagnostics
    assert (problem.document, problem.element, problem.path) == (
        "velocity-figure",
        "profile",
        "payload.views.profile.figure.layers.bounds.encode.upper",
    )
    assert "unknown_upper" not in problem.detail
    assert len(refused.elements) == 2

@pytest.mark.parametrize("held", ["document", "inline"])
def test_a_range_sweep_sets_a_parameter_left_at_its_default(held):
    """Caught: a sweep replacing a parameter its document leaves at the default was refused as a missing key."""
    data = _project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    analyze = data["steps"]["analyze"]
    assert "bounds_scale" not in data["documents"]["velocity-analysis"]["payload"]["operations"]["summarize"]["params"]
    if held == "inline":
        analyze["base"] = {"inline": data["documents"]["velocity-analysis"]["payload"]}
    analyze["sweep"] = {"axes": {"scale": {
        "label": "Scale", "path": "operations.summarize.params.bounds_scale", "range": {"start": 1, "stop": 3, "count": 3},
    }}}
    plan = compile_project(Project.model_validate(data), operations=_operations())
    assert not plan.diagnostics
    scales = sorted(
        decode_request(plan.requests[element.request_id], plan.documents.__getitem__).spec.params["bounds_scale"]
        for key, element in plan.elements.items() if key.name == "summarize"
    )
    assert scales == pytest.approx([1, 2, 3])


def test_a_label_that_names_an_ungrouped_field_is_refused_on_the_figure():
    """Caught: Plan accepted a label naming a field the layer does not group by, and the run failed with a KeyError."""
    project = _project()
    operations = _operations()
    bounds = project.documents["velocity-figure"].payload["layers"]["bounds"]
    bounds["style"] = {"label": "{condition:>4} at {source}"}
    refused = compile_project(project, operations=operations)
    (problem,) = refused.diagnostics
    assert (problem.document, problem.element, problem.path) == (
        "velocity-figure", "profile", "payload.views.profile.figure.layers.bounds.style.label",
    )
    bounds["style"] = {"label": "{condition:>4}"}
    assert not compile_project(project, operations=operations).diagnostics


def test_analyze_collects_static_rows_in_each_named_variant():
    project = _project()
    project.steps["conditions"] = _conditions()
    project.sweep = Sweep.model_validate({"rows": {"base": {}, "compare": {"from": "base"}}})
    project.steps["analyze"] = Step.model_validate(
        {
            "label": "Analyze",
            "kind": "analyze",
            "base": {"document": "velocity-analysis"},
            "inputs": {"states": {"step": "conditions", "where": {"rule": "mass=heavy,nominal"}}},
        }
    )
    operations = _operations()
    plan = compile_project(project, operations=operations)
    assert not plan.diagnostics
    sources = {
        run.key.variant: tuple(binding.producer for binding in run.inputs["states"])
        for run in plan.rows if isinstance(run, PlannedAnalyzeRun)
    }
    assert sources == {
        name: (RunKey(name, "conditions", "mass=nominal"), RunKey(name, "conditions", "mass=heavy"))
        for name in ("base", "compare")
    }
    assert plan.elements[ElementKey(RunKey("base", "analyze", "default"), "align")].request_id == (
        plan.elements[ElementKey(RunKey("compare", "analyze", "default"), "align")].request_id
    )

    project.steps["analyze"].inputs["states"] = project.steps["analyze"].inputs["states"].model_copy(update={"where": None})
    assert compile_project(project, operations=operations).elements == plan.elements


def test_unconstrained_axis_selection_omits_clauses():
    assert "clauses" not in SubsetTerms().model_dump(mode="json")
    for clauses in ([], [{}], [{"seed": [{"id": "a", "label": "A"}]}, {}]):
        with pytest.raises(ValidationError, match="clauses"):
            SubsetTerms.model_validate({"clauses": clauses})


def test_axis_pin_widens_when_its_source_gains_an_unconstrained_axis():
    project = _project()
    project.steps["analyze"].inputs["states"] = StepReference.model_validate({
        "step": "baseline",
    })
    operations = _operations()
    before = compile_project(project, operations=operations)
    assert not before.diagnostics
    assert len(_decode(before, "align").inputs["states"]) == 1

    project.steps["baseline"].sweep = Sweep.model_validate({"axes": {
        "seed": {"path": "params.seed", "values": [0, 1, 2]},
    }})
    after = compile_project(project, operations=operations)
    assert not after.diagnostics
    assert len(_decode(after, "align").inputs["states"]) == 3
    assert {row.coordinates["seed"].axis_label for row in after.rows if row.key.step == "baseline"} == {"Seed"}


def test_missing_axis_value_points_to_the_original_pin_and_names_remaining_values():
    project = _project()
    project.steps["conditions"] = _conditions()
    project.steps["analyze"].inputs["states"] = StepReference.model_validate({
        "step": "conditions",
        "where": {"clauses": [{"mass": [{"id": "heavy", "label": "Heavy load"}]}]},
    })
    operations = _operations()
    assert not compile_project(project, operations=operations).diagnostics

    values = project.steps["conditions"].sweep.axes["mass"].values
    del values["heavy"]
    values["nominal"].label = "Nominal load"
    broken = compile_project(project, operations=operations)
    (problem,) = broken.diagnostics
    assert (problem.step, problem.path) == ("analyze", "inputs.states.where.clauses.0.mass.0")
    assert (problem.authored_file, problem.authored_path) == (
        "steps/analyze.json", "/inputs/states/where/clauses/0/mass/0",
    )
    assert problem.selection_value.model_dump() == {
        "clause_index": 0,
        "axis": "mass",
        "missing": {"id": "heavy", "label": "Heavy load"},
        "remaining": [{"id": "nominal", "label": "Nominal load"}],
    }
    assert {row.key.step for row in broken.runs} == {"train", "baseline", "conditions"}


def test_analyze_clause_value_order_does_not_change_the_request():
    project = _project()
    operations = _operations()
    project.steps["conditions"] = _conditions()
    selection = [{"id": key, "label": key} for key in ("heavy", "nominal")]

    def choose(rows):
        project.steps["analyze"] = Step.model_validate({
            "label": "Analyze",
            "kind": "analyze",
            "base": {"document": "velocity-analysis"},
            "inputs": {"states": {"step": "conditions", "where": {"clauses": [{"mass": rows}]}}},
        })
        return compile_project(project, operations=operations)

    ordered = choose(selection)
    reversed_plan = choose(selection[::-1])
    assert not ordered.diagnostics and not reversed_plan.diagnostics
    first, second = _decode(ordered, "align"), _decode(reversed_plan, "align")
    assert first.inputs["states"] == second.inputs["states"]
    assert first.id == second.id
    assert len(ordered.elements) == len(reversed_plan.elements) == 3

    project.steps["analyze"].sweep = Sweep.model_validate({"axes": {"source": {"input": "states"}}})
    expanded = compile_project(project, operations=operations)
    assert not expanded.diagnostics
    assert len(expanded.elements) == 6
    assert {
        tuple(binding.member.key for binding in element.inputs["states"])
        for element in expanded.elements.values() if element.key.name == "align"
    } == {("mass=heavy",), ("mass=nominal",)}


def test_diagonal_axis_clauses_widen_and_keep_their_other_matches():
    project = _project()
    conditions = _conditions()
    project.steps["conditions"] = conditions
    axes = conditions.sweep.axes
    mass = axes["mass"].values
    mass["a"], mass["b"] = mass.pop("nominal"), mass.pop("heavy")
    axes["seed"] = Sweep.model_validate({"axes": {"seed": {"values": {
        str(value): {"patches": {"params.seed": {"value": value}}} for value in (1, 2)
    }}}}).axes["seed"]
    chosen = [
        {"mass": [{"id": mass_id, "label": label}], "seed": [{"id": str(seed), "label": str(seed)}]}
        for mass_id, label, seed in (("a", "Nominal", 1), ("b", "Heavy", 2))
    ]
    operations = _operations()

    def plan(clauses):
        project.steps["analyze"].inputs["states"] = StepReference.model_validate({
            "step": "conditions", "where": {"clauses": clauses},
        })
        return compile_project(project, operations=operations)

    def producers(compiled):
        align = compiled.elements[ElementKey(_KEY, "align")]
        return [compiled.row(binding.producer).coordinates for binding in align.inputs["states"]]

    first = plan(chosen)
    opposite = plan([chosen[1], chosen[0], chosen[1]])
    assert not first.diagnostics and not opposite.diagnostics
    assert len(producers(first)) == 2
    assert {coordinates["seed"].axis_label for coordinates in producers(first)} == {"Seed"}
    assert _decode(first, "align").id == _decode(opposite, "align").id
    assert project.steps["analyze"].inputs["states"].where.model_dump(exclude_unset=True) == {"clauses": chosen}

    axes["replicate"] = Sweep.model_validate({"axes": {"replicate": {"values": {
        value: {} for value in ("x", "y", "z")
    }}}}).axes["replicate"]
    wider = plan(chosen)
    assert not wider.diagnostics
    assert len(producers(wider)) == 6
    assert {
        (row["mass"].value_id, row["seed"].value_id, row["replicate"].value_id) for row in producers(wider)
    } == {(mass_id, seed, replicate) for mass_id, seed in (("a", "1"), ("b", "2")) for replicate in ("x", "y", "z")}

    del mass["b"]
    broken = plan(chosen)
    (problem,) = broken.diagnostics
    assert problem.path == "inputs.states.where.clauses.1.mass.0"
    assert problem.selection_value.model_dump() == {
        "clause_index": 1, "axis": "mass", "missing": {"id": "b", "label": "Heavy"},
        "remaining": [{"id": "a", "label": "Mass 1"}],
    }
    assert len(producers(broken)) == 3
    assert {(row["mass"].value_id, row["seed"].value_id) for row in producers(broken)} == {("a", "1")}


def test_operation_cycle_keeps_independent_elements_plannable():
    project = _project()
    document = project.documents["velocity-analysis"].payload
    document["operations"]["independent"] = deepcopy(document["operations"]["align"])
    document["operations"]["align"]["inputs"]["states"] = {
        "element": "summarize",
        "product": "summary",
    }
    plan = compile_project(project, operations=_operations())
    assert set(plan.elements) == {ElementKey(_KEY, "independent")}
    cycle = [item for item in plan.diagnostics if "dependency cycle" in item.detail]
    assert {item.element for item in cycle} == {"align", "summarize"}
    assert all(item.document == "velocity-analysis" for item in cycle)


def test_plan_refuses_a_set_in_trials_on_an_analyze_step_rather_than_dropping_it():
    from tests.test_evaluate_condition_coordinates import _project as _set_project

    raw = _set_project()
    raw["steps"]["analyze"]["set_fields"] = raw["steps"]["rollout"]["set_fields"]
    plan = compile_project(Project.model_validate(raw), operations=_operations())
    (problem,) = [problem for problem in plan.diagnostics if problem.step == "analyze"]
    assert problem.path == "/set_fields/load"
    assert not [run for run in plan.runs if run.key.step == "analyze"]
