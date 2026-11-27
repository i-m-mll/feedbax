"""Exercise table and Report products from retained scientific data and through the saved Plan."""

from pathlib import PurePosixPath
import re
from xml.etree import ElementTree

from fastapi.testclient import TestClient
from markdown_it import MarkdownIt
import numpy as np

from feedbax.contracts.dataset import DATASET_MEDIA_TYPE
from feedbax.contracts.effective_success import BoundMember, success_content_ref
from feedbax.contracts.project import Project
from feedbax.contracts.project_inputs import StepReference
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.table_document import TABLE_MEDIA_TYPE, TableContent
from feedbax.host.light_jobs import _verify_staged_product, validate_light_request
from feedbax.host.light_worker import _compute, operation_application
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import publish_dataset
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.host import job_row, token, wait_until
from tests.test_builtin_operations import _PARAMETERS, _states
from tests.test_canonical_evaluate_admission import _save_project
from tests.test_project_report_plan import _compile, _operations, _report_project
from tests.test_saved_light_run import _saved_light_definition


def _table_view(checkpoint, *, state_time):
    return {
        "label": "Mean velocity",
        "table": {
            "rows": ["condition"],
            "columns": [
                {"value": "condition", "header": "Condition"},
                {
                    "value": {"variable": "mean", "select": {"state_time": {"index": state_time}}},
                    "format": ".2f",
                },
                {"value": {"variable": "count", "select": {"state_time": {"index": state_time}}}},
            ],
            "select": {"checkpoint": {"index": checkpoint}} if checkpoint is not None else {},
        },
        "inputs": {"summary": {"element": "summarize", "product": "summary"}},
    }


def _table_binding():
    return {"step": "analyze", "element": "values", "product": "table"}


def _html_table(content):
    (table,) = re.findall(r"<table>.*?</table>", content, flags=re.S)
    return ElementTree.fromstring(table)


def _body(table):
    return tuple(tuple(cell.text or "" for cell in row) for row in table.findall("./tbody/tr"))


def test_saved_render_formats_seeded_evaluate_values_once_for_the_report(tmp_path):
    project = _report_project()
    analysis = project.documents["velocity-analysis"].payload
    analysis["operations"]["align"]["params"] = _PARAMETERS.model_dump()
    analysis["views"]["values"] = _table_view(1, state_time=1)
    report_doc = project.documents["velocity-report"].payload
    report_doc["blocks"].append({"table": "values", "caption": "By condition"})
    project.steps["report"].inputs["values"] = StepReference.model_validate(_table_binding())
    plan = _compile(project, _operations())
    assert not plan.diagnostics, plan.diagnostics
    requests = {key.name: node.request_id for key, node in plan.elements.items()}
    requests["report"] = next(run.request_id for run in plan.runs if run.kind == "report")

    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    labels = ("control", "<b>")
    states, parallel, _ = _states(conditions=labels)
    seeded = publish_dataset(store, states)

    def compute(name, inputs):
        request = decode_request(plan.requests[requests[name]], plan.documents.__getitem__)
        role, operation = validate_light_request(request, registry=operation_application())
        bindings = {
            key: (BoundMember(key=request.inputs[key][0].key, content=content, descriptor=descriptor),)
            for key, (content, descriptor) in inputs.items()
        }
        product = _compute(store, request, bindings, name, role, operation)
        _verify_staged_product(store, request, bindings, product, operation.value.definition if operation else None)
        return product

    def artifact(product):
        return product.content, product.descriptor

    aligned = compute("align", {"states": (
        seeded.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}),
        {"descriptor_sha256": seeded.descriptor_sha256},
    )})
    summary = compute("summarize", {"velocity": artifact(aligned)})
    table = compute("values", {"summary": artifact(summary)})
    content = TableContent.model_validate_json(store.get_object(success_content_ref(table.content)))
    expected = tuple(
        (label, format(mean, ".2f"), "3") for label, mean in zip(labels, parallel[1, :, :, 1].mean(axis=-1), strict=True)
    )
    assert content.rows == expected
    assert [(col.header, col.numeric) for col in content.columns] == [
        ("Condition", False), ("Mean (m/s)", True), ("Count", True),
    ]
    figure = compute("profile", {"summary": artifact(summary)})
    report = compute("report", {"velocity_summary": artifact(figure), "values": artifact(table)})
    tree = store.get_tree(success_content_ref(report.content))
    assets = {file.relative_path: file.object for file in tree.files}
    html = store.get_object(assets["report.html"]).decode()
    markdown = store.get_object(assets["report.md"]).decode()
    table_html = _html_table(html)
    assert _body(table_html) == expected == _body(_html_table(MarkdownIt().enable("table").render(markdown)))
    assert table_html.find(".//b") is None and "&lt;b&gt;" in html
    assert table_html.find("./tbody/tr/td[2]").attrib == {"class": "numeric"}
    assert "<figcaption>By condition</figcaption>" in html
    assert "\n\nBy condition\n" in markdown
    assert any(PurePosixPath(path).parent.name == "figures" for path in assets)


def test_a_revised_operation_replaces_the_saved_table_and_report(host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    definition = _saved_light_definition()
    analysis = definition["documents"]["velocity-analysis"]["payload"]
    analysis["views"]["values"] = _table_view(0, state_time=2)
    report = definition["documents"]["velocity-report"]["payload"]
    report["blocks"] = [{"markdown": "Velocity summary."}, {"table": "values"}]
    definition["steps"]["report"]["inputs"] = {"values": _table_binding()}
    folders = ProjectFolderService(tmp_path)
    path = "/api/projects/velocity"

    def expect(response, code=200):
        assert response.status_code == code, response.text
        return response

    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        def save():
            _save_project(folders, "velocity", Project.model_validate(definition))
            return expect(client.get(path)).json()["revision"]

        def observe(revision):
            window = expect(client.get(f"{path}/train-runs", params={
                "revision": revision, "window_map": True,
            })).json()["window_map"]
            assert not window["problems"], window["problems"]
            elements = {item["name"]: item for item in window["analysis_elements"]}
            (report,) = (row for row in window["rows"] if row["key"]["step"] == "report")
            assert elements["values"]["view"] == _table_binding()
            return elements["summarize"]["requests"][0], elements["values"]["requests"][0], report

        def run(revision, name, steps):
            submitted = expect(client.post(f"{path}/train-runs", json={
                "revision": revision, "token": token(name),
                "run_keys": [{"variant": "default", "step": step, "row": "default"} for step in steps],
            }), 202).json()
            for item in submitted["items"]:
                if item["disposition"] == "reused":
                    continue
                assert item["disposition"] == "admitted", item
                job = wait_until(lambda: (
                    observed if (observed := job_row(host, item["job_id"])) and observed["outcome"] is not None else None
                ))
                assert job["state"] == "succeeded", job["outcome"]

        def read(views):
            _, table, report = views
            assert [item["status"] for item in views] == ["succeeded"] * 3
            saved_table = table["result"]["products"]["table"]
            response = expect(client.get(saved_table))
            assert response.headers["content-type"].split(";")[0] == TABLE_MEDIA_TYPE
            content = TableContent.model_validate_json(response.content)
            saved_report = report["light"]["result"]["products"]["report"]
            rendered = expect(client.get(saved_report))
            assert _body(_html_table(rendered.text)) == content.rows
            assert "script-src 'none'" in rendered.headers["content-security-policy"]
            return content

        revision = save()
        authoring = expect(client.post(f"{path}/authoring/analyze", json={
            "revision": revision, "key": {"variant": "default", "step": "analyze", "row": "default"},
        })).json()
        assert authoring["table_values"]["values"]["columns"] == [
            {"header": "Condition", "format": None},
            {"header": "Mean (m/s)", "format": ".3g"},
            {"header": "Count", "format": None},
        ]
        run(revision, "initial-table", ("train", "baseline", "analyze", "report"))
        old = observe(revision)
        before = read(old)
        analysis["operations"]["summarize"]["params"]["variable"] = "lateral_velocity"
        edited = save()
        stale = observe(edited)
        assert [item["status"] for item in stale] == ["stale"] * 3
        assert stale[1]["previous"]["request_id"] == old[1]["request_id"]
        assert stale[2]["light"]["previous"]["request_id"] == old[2]["light"]["result"]["request_id"]
        run(edited, "updated-table", ("analyze", "report"))
        current = observe(edited)
        assert [item["request_id"] for item in current[:2]] != [item["request_id"] for item in old[:2]]
        assert current[2]["light"]["result"]["request_id"] != old[2]["light"]["result"]["request_id"]
        after = read(current)
        assert [row[1] for row in after.rows] != [row[1] for row in before.rows]
