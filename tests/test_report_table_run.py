"""Exercise table and Report products from retained scientific data and through the saved Plan."""

import re
from xml.etree import ElementTree

from fastapi.testclient import TestClient
from markdown_it import MarkdownIt
import pytest
from pytest import approx

from feedbax.contracts.dataset import DATASET_MEDIA_TYPE
from feedbax.contracts.effective_success import BoundMember, success_content_ref
from feedbax.contracts.project import Project
from feedbax.contracts.project_inputs import StepReference
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.table_document import TABLE_MEDIA_TYPE, StoredTableContent, TableContent
from feedbax.host.light_jobs import _verify_staged_product, validate_light_request
from feedbax.host.light_worker import _compute, operation_application
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import publish_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.host import job_row, token, wait_until
from tests.test_builtin_operations import _PARAMETERS, _states
from tests.test_canonical_evaluate_admission import _save_project
from tests.test_evaluate_condition_coordinates import DISTANCE, _project as listed_set_project
from tests.support.documents import editing
from tests.test_project_report_plan import _compile, _operations, _report_project


@pytest.fixture
def host(inline_host):
    return inline_host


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


def test_saved_table_keeps_the_exact_selected_values(tmp_path):
    project = _report_project()
    with editing(project, "velocity-analysis") as analysis:
        analysis["operations"]["align"]["params"] = _PARAMETERS.model_dump()
        analysis["views"]["values"] = _table_view(1, state_time=1)
    with editing(project, "velocity-report") as report_doc:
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
    summary = compute("summarize", {"dataset": artifact(aligned)})
    table = compute("values", {"summary": artifact(summary)})
    content = StoredTableContent.model_validate_json(store.get_object(success_content_ref(table.content)))
    expected = tuple(
        (label, float(mean), 3) for label, mean in zip(labels, parallel[1, :, :, 1].mean(axis=-1), strict=True)
    )
    for row, (label, mean, count) in zip(content.rows, expected, strict=True):
        assert row == (label, approx(mean), count)


def test_table_and_report_use_current_set_names_without_rerunning_table(host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    host.policy(compute=1, light=1)

    from feedbax.contracts.rollout_dataset import listed_set_entry_key
    from feedbax.planner.project_plan import ElementKey, RunKey

    entry = listed_set_entry_key("load")
    definition = listed_set_project()
    reach = definition["documents"]["simple-reaches-task"]["payload"]["validation_trials"]["reach"]
    reach["over"]["length"] = "linspace(0.25 m, 1 m, 2)"
    analysis = definition["documents"]["speed-analysis"]["payload"]
    analysis["operations"]["load-summary"] = {
        "label": "Speed by load", "operation": "feedbax.summarize",
        "inputs": {"dataset": {"element": "speed", "product": "speed"}},
        "params": {"variable": "speed", "over": ["trial"], "by": [entry, DISTANCE], "ddof": 0},
    }
    analysis["views"] = {
        "values": {
            "label": "By load",
            "inputs": {"summary": {"element": "load-summary", "product": "summary"}},
            "table": {
                "rows": [entry], "select": {"condition": {"index": 0}, DISTANCE: {"index": 1}},
                "columns": [
                    {"value": entry},
                    {"value": {"variable": "mean", "select": {"state_time": {"index": 1}}}, "format": ".2f"},
                    {"value": DISTANCE, "format": ".2f"},
                ],
            },
        },
    }
    for name, blocks in (("report", [{"table": "values"}]), ("plain-report", [{"markdown": "Overview"}])):
        definition["documents"][name] = {
            "label": name, "schema": "feedbax.report_document.v1", "payload": {"title": name, "blocks": blocks},
        }
        definition["steps"][name] = {
            "kind": "report", "label": name, "base": {"document": name},
            "inputs": {"values": _table_binding()} if name == "report" else {},
        }

    project = "listed-table"
    url = f"/api/projects/{project}"
    folders = ProjectFolderService(tmp_path)
    _save_project(folders, project, Project.model_validate(definition))
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        revision = client.get(url).raise_for_status().json()["revision"]

        def run(steps):
            response = client.post(f"{url}/train-runs", json={
                "revision": revision, "token": token("listed-table-" + "-".join(steps)),
                "run_keys": [{"variant": "default", "step": step, "row": "default"} for step in steps],
            })
            assert response.status_code == 202, response.text
            items = response.json()["items"]
            for item in items:
                if item["disposition"] == "reused":
                    continue
                job = wait_until(lambda: (
                    saved if (saved := job_row(host, item["job_id"])) and saved["outcome"] is not None else None
                ))
                assert job["state"] == "succeeded", job["outcome"]
            return items

        def views():
            window = client.get(f"{url}/train-runs", params={
                "revision": revision, "window_map": True,
            }).raise_for_status().json()["window_map"]
            assert not window["problems"], window["problems"]
            (table,) = next(item["requests"] for item in window["analysis_elements"] if item["name"] == "values")
            report = next(row for row in window["rows"] if row["key"]["step"] == "report")
            return table, report

        def request_bytes():
            plan = folders.read_plan(project, revision=revision).plan
            table = plan.elements[ElementKey(RunKey("default", "analyze", "default"), "values")]
            plain = plan.row(RunKey("default", "plain-report", "default"))
            return plan.requests[table.request_id], plan.requests[plain.request_id]

        def read_table(table, labels):
            served = client.get(table["result"]["products"]["table"]).raise_for_status()
            assert served.headers["content-type"].split(";")[0] == TABLE_MEDIA_TYPE
            content = TableContent.model_validate_json(served.content)
            assert tuple(row[0] for row in content.rows) == labels
            assert content.columns[1].header == "Mean (m/s)"
            assert all(re.fullmatch(r"-?\d+\.\d{2}", row[1]) for row in content.rows)
            assert tuple(row[2] for row in content.rows) == ("1.00", "1.00")
            return content

        def read(table, report, labels):
            content = read_table(table, labels)
            report_url = report["result"]["products"]["report"]
            served = client.get(report_url).raise_for_status()
            assert "script-src 'none'" in served.headers["content-security-policy"]
            html = served.text
            markdown = client.get(report_url.replace("report.html", "report.md")).raise_for_status().text
            table_html = _html_table(html)
            assert _body(table_html) == content.rows == _body(_html_table(MarkdownIt().enable("table").render(markdown)))
            assert table_html.find(".//b") is None
            assert table_html.find("./tbody/tr/td[2]").attrib == {"class": "numeric"}

        before_bytes = request_bytes()
        run(("rollout", "analyze", "report"))
        table, report = views()
        read(table, report["light"], ("Quiet", "Shifted"))
        authoring = client.post(f"{url}/authoring/analyze", json={
            "revision": revision, "key": {"variant": "default", "step": "analyze", "row": "default"},
        }).raise_for_status().json()
        assert [column["header"] for column in authoring["table_values"]["values"]["columns"]] == [
            column.header for column in read_table(table, ("Quiet", "Shifted")).columns
        ]
        store = ImmutableArtifactBlobProvider(tmp_path / project / "results")
        receipt = SuccessView(store).read_attempt(table["result"]["job_id"]).receipt
        (product,) = receipt.products["table"]
        raw = StoredTableContent.model_validate_json(store.get_object(success_content_ref(product.content)))
        assert tuple(row[0] for row in raw.rows) == ("quiet", "shift")
        assert all(isinstance(row[1], float) for row in raw.rows)

        edited = client.patch(url, json={
            "revision": revision, "address": {"kind": "document", "id": "loads"},
            "patches": [{"op": "replace", "path": "/payload/entries/shift/label", "value": "<b>Disturbed</b>"}],
        })
        assert edited.status_code == 200, edited.text
        revision = edited.json()["revision"]
        current, stale = views()
        assert request_bytes() == before_bytes
        assert current["status"] == "succeeded"
        assert current["result"]["receipt"] == table["result"]["receipt"]
        read_table(current, ("Quiet", "<b>Disturbed</b>"))
        assert stale["status"] == "stale" and stale["on_run"] == "submit"
        assert stale["light"]["changed"] == {"path": "inputs.values", "place": {"part": "input", "role": "values"}}
        assert stale["light"]["previous"]["receipt"] == report["light"]["result"]["receipt"]
        assert stale["light"]["result"] is None

        submissions = run(("report",))
        admitted = [item["run_key"] for item in submissions if item["disposition"] == "admitted"]
        assert admitted == ['["default","report","default"]']
        current, updated = views()
        assert updated["light"]["result"]["request_id"] != report["light"]["result"]["request_id"]
        read(current, updated["light"], ("Quiet", "<b>Disturbed</b>"))
