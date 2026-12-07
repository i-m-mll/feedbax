"""Exercise saved Run and product custody through the real local Host."""

from base64 import b64decode, b64encode
from copy import deepcopy
from contextlib import ExitStack, closing
from dataclasses import asdict, replace
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

from feedbax.application.bundle import new_application_registry_bundle
from feedbax.builtins.figure_templates import SpeedByTrial, SpeedByTrialSettings
from feedbax.cli import main
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.code_validity import SourcePath
from feedbax.contracts.figure_document import StoredFigureDocument
from feedbax.contracts.project import Project
from feedbax.contracts.receipt_validity import (
    CheckConditions, EnvironmentDifference, FileDifference, ReceiptValidity, ValidityCheckDelivery,
)
from feedbax.planner.project_plan import ElementKey, RunKey, compile_project
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.studio_figure import FigureProduct
from feedbax.jobs import JobService, plan_attempt_key
from feedbax.examples import load_shipped_projects
from feedbax.host import AdmissionItem, HostError
from feedbax.host.check_worker import _check_light
from feedbax.host.light_jobs import dataset_member
from feedbax.host.plan_history import plan_ref_key
from feedbax.host.store import Store
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import open_stored_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.validity.project_admission import ProjectValidity
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanService, admit_run_selection, read_settled_project_plan
from tests.test_canonical_evaluate_admission import _save_project, managed_evaluation_definition
from tests.support.finite_train import install_inline_finite_gate
from tests.support.host import INLINE_SOURCE, admit, held_until_released, job_row, inline_job, token, wait_until
from tests.support.inline_host import InlineHost
from tests.support.managed_train_fixture import managed_train_project
from tests.test_project_analyze_plan import _operations
from tests.test_project_history_replay import _replay_body
from tests.test_project_report_plan import _report_project
from web.e2e.studio.fixtures.report_task_names import report_task_names_project


@pytest.fixture
def host(inline_host):
    return inline_host

_TRIALS = ["0", "1"]


def test_saved_figure_and_regenerated_report_take_current_task_names(host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    project = "signal-rename"
    url = f"/api/projects/{project}"
    _save_project(ProjectFolderService(tmp_path), project, report_task_names_project())
    rollout = {"variant": "default", "step": "rollout", "row": "default"}
    plot = rollout | {"step": "plot"}

    def json_object(response, status=200):
        assert response.status_code == status, response.text
        return response.json()

    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        revision = json_object(client.get(url))["revision"]

        def window():
            result = json_object(client.get(f"{url}/train-runs", params={
                "revision": revision, "window_map": True,
            }))["window_map"]
            assert not result["problems"], result["problems"]
            return result

        def element():
            (request,) = next(item for item in window()["analysis_elements"] if item["name"] == "target")["requests"]
            return request

        def report_result():
            row = next(row for row in window()["rows"] if row["key"]["step"] == "report")
            return row["light"] | {"status": row["status"], "on_run": row["on_run"]}

        def wait_for_jobs(job_ids):
            for job_id in job_ids:
                job = wait_until(lambda: (
                    job if (job := job_row(host, job_id)) and job["outcome"] is not None else None
                ))
                assert job["state"] == "succeeded", job["outcome"]

        def run(name, rows):
            submitted = json_object(client.post(f"{url}/train-runs", json={
                "revision": revision, "token": token(name), "run_keys": rows,
            }), 202)
            wait_for_jobs(item["job_id"] for item in submitted["items"])

        def exported_figure(report):
            report_url = report["result"]["products"]["report"]
            html = client.get(report_url)
            assert html.status_code == 200, html.text
            asset = re.search(r"figures/[0-9a-f]{64}\.json", html.text).group()
            return json_object(client.get(f"{report_url.removesuffix('report.html')}{asset}"))

        report = rollout | {"step": "report"}
        run("signal-figure", [rollout, plot, report])
        original = element()
        before = json_object(client.get(original["result"]["products"]["figure"]))
        assert before["layout"]["yaxis"]["title"]["text"] == "Requested target (m)"
        original_report = report_result()
        assert exported_figure(original_report)["layout"]["yaxis"]["title"]["text"] == "Requested target (m)"

        store = ImmutableArtifactBlobProvider(tmp_path / project / "results")
        source, = before["layout"]["meta"]["runs"]["states"]
        rollout_success = SuccessView(store).read_attempt(source["job_id"]).receipt
        with open_stored_dataset(store, dataset_member(rollout_success.products["states"][0])) as data:
            descriptor = data.descriptor.json_value()
            layout = descriptor["attrs"]["trial_record"]
            assert "move" in layout["epochs"]
            assert all(isinstance(epoch, str) for epoch in layout["epochs"])
            assert all(isinstance(variable, str) for variable in layout["discrete_variables"])
            assert "label" not in descriptor["variables"]["/v1/task/output/target_pos"]

            from feedbax.dataset import Dataset
            from feedbax.persistence.dataset import publish_dataset

            legacy_layout = layout | {
                "epochs": [[epoch, "Earlier epoch"] for epoch in layout["epochs"]],
                "discrete_variables": [
                    {"id": variable, "label": "Earlier variable"} for variable in layout["discrete_variables"]
                ],
            }
            legacy_data = Dataset.bind(
                descriptor | {"attrs": descriptor["attrs"] | {"trial_record": legacy_layout}},
                tensor_shapes={field: data.descriptor.shape(field) for field in data.descriptor.tensor_names},
                load_tensor=data.data,
            )
            legacy = publish_dataset(store, legacy_data)

        def rename_task_members(*members):
            nonlocal revision
            changed = json_object(client.post(f"{url}/authoring/trials", json={
                "revision": revision, "run": rollout,
                "change": {"kind": "structure", "changes": [
                    {"op": "rename", "member": kind, "id": key, "name": name}
                    for kind, key, name in members
                ]},
            }))
            revision = json_object(client.patch(url, json={"revision": revision, "files": changed["files"]}))["revision"]

        rename_task_members(
            ("signal", "target_vel", "Requested velocity"),
            ("variable", "target", "Reach goal"),
            ("epoch", "move", "Reach interval"),
        )
        same_report = report_result()
        assert same_report["status"] == "succeeded"
        assert same_report["result"]["request_id"] == original_report["result"]["request_id"]
        assert same_report["result"]["receipt"] == original_report["result"]["receipt"]

        rename_task_members(("signal", "target_pos", "Renamed target"))
        current = element()
        assert current["status"] == "succeeded"
        assert current["request_id"] == original["request_id"]
        assert current["result"]["job_id"] == original["result"]["job_id"]
        assert current["result"]["receipt"] == original["result"]["receipt"]
        after = json_object(client.get(current["result"]["products"]["figure"]))
        assert after["layout"]["yaxis"]["title"]["text"] == "Renamed target (m)"
        assert after["layout"]["meta"] == before["layout"]["meta"]
        mean = json_object(client.post(f"{url}/figures/mean", json={
            "revision": revision, "job_id": current["result"]["job_id"], "mean": {"by": ["target"], "align": "move"},
        }))
        assert mean["layout"]["meta"]["panels"]["position"]["time"]["zero_epoch"] == "move"
        assert mean["layout"]["yaxis"]["title"]["text"] == "Renamed target (m)"
        assert [trace["name"] for trace in mean["data"] if trace.get("showlegend", True)] == [
            "Reach goal=[0.4, -0.05]", "Reach goal=[0.212, 0.341]",
        ]
        renamed_report = report_result()
        assert renamed_report["status"] == "stale"
        assert renamed_report["on_run"] == "submit"
        assert renamed_report["result"] is None
        assert renamed_report["previous"]["receipt"] == original_report["result"]["receipt"]
        assert renamed_report["changed"] == {"path": "inputs.target", "place": {"part": "input", "role": "target"}}
        retained = exported_figure({"result": renamed_report["previous"]})
        assert retained["layout"]["yaxis"]["title"]["text"] == "Requested target (m)"
        run("renamed-target-report", [report])
        regenerated = report_result()
        assert regenerated["result"]["job_id"] != original_report["result"]["job_id"]
        assert regenerated["result"]["request_id"] != original_report["result"]["request_id"]
        assert exported_figure(regenerated)["layout"]["yaxis"]["title"]["text"] == "Renamed target (m)"
        assert [(trace["x"], trace["y"]) for trace in after["data"]] == [
            (trace["x"], trace["y"]) for trace in before["data"]
        ]

        published = SuccessView(store).read_attempt(regenerated["result"]["job_id"])
        assert published is not None
        replay = _check_light(ValidityCheckDelivery(
            project_root=tmp_path / project, store_root=store.root,
            request_id=published.receipt.request.id, receipt=published.ref,
            checks=("environment",), conditions=CheckConditions(code=(), environment=()),
        ), "report-quick-replay")
        assert replay.environment.outcome == "equal", replay

        # Supply an authentic old dataset header after the usual receipt check.
        # The Plan can diagnose that record without decoding it or reusing it.
        from feedbax import result_accounts

        read_evaluation = result_accounts._read_evaluation

        def with_legacy_states(store, success):
            result = read_evaluation(store, success)
            return replace(result, states=legacy) if success.attempt == source["job_id"] else result

        monkeypatch.setattr(result_accounts, "_read_evaluation", with_legacy_states)
        result_accounts._store_accounts.cache_clear()
        (unreadable,) = window()["evaluations"]
        assert unreadable["status"] == "corrupt"
        assert unreadable["result"] is None and unreadable["can_run"]
        assert "Run Evaluate again" in unreadable["reason"]
        run("rerun-unreadable-rollout", [rollout])
        (new_evaluation,) = window()["evaluations"]
        assert new_evaluation["status"] == "succeeded"
        assert new_evaluation["result"]["job_id"] != source["job_id"]
        assert new_evaluation["request_id"] == unreadable["request_id"]


def test_relabelling_one_member_renames_its_stacked_field_without_changing_results(host, tmp_path, monkeypatch):
    """A relabel must not make results out of date, and saving a result must not change the names in the pickers."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    definition = report_task_names_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    reach = definition["documents"]["simple-reaches-task"]
    hold = definition["documents"]["hold-task"] = deepcopy(reach)
    reach_signal, hold_signal = (task["payload"]["signals"]["target_pos"] for task in (reach, hold))
    reach_signal["label"], hold_signal["label"] = "Reach target", "Hold target"
    reach_variables, hold_variables = (task["payload"]["variables"] for task in (reach, hold))
    for variables, size in ((reach_variables, "Reach size"), (hold_variables, "Hold size")):
        variables["size"] = {"label": size, "type": {"base": "real"}, "value": "U(0.1, 0.5)"}
        variables["shared"] = {"label": "Shared pace", "type": {"base": "real"}, "value": "1 + time / (1 s)"}
    steps = definition["steps"]
    del steps["report"], definition["documents"]["targets-report"]
    steps["hold"] = deepcopy(steps["rollout"]) | {"label": "Hold"}
    steps["hold"]["inputs"]["task"]["source"]["document"] = "hold-task"
    steps["plot"]["inputs"]["states"] = [{"step": "rollout"}, {"step": "hold"}]
    analysis = definition["documents"]["targets-analysis"]["payload"]
    analysis["operations"] = {"selected": {
        "operation": "feedbax.select", "label": "Select trials", "inputs": {"dataset": {"input": "states"}},
        "params": {"dimension": "trial", "selection": {"kind": "position", "from": 0, "to": 1}},
    }}
    analysis["views"]["target"]["figure"]["layers"]["target-x"]["group"] = ["member", "trial"]
    field = "/v1/task/output/target_pos"
    analysis["operations"]["summary"] = {
        "operation": "feedbax.summarize", "label": "Summary", "inputs": {"dataset": {"input": "states"}},
        "params": {"variable": field, "over": ["trial"], "ddof": 0},
    }
    analysis["views"]["table"] = {
        "label": "Target values", "inputs": {"states": {"input": "states"}},
        "table": {"rows": ["source", "condition", "trial", "transition", "xy"], "columns": [{"value": field}]},
    }
    path = "/api/projects/stack"
    folders = ProjectFolderService(tmp_path)
    _save_project(folders, "stack", Project.model_validate(definition))
    plot = {"variant": "default", "step": "plot", "row": "default"}
    store = ImmutableArtifactBlobProvider(tmp_path / "stack" / "results")

    def succeeded(job_ids):
        for job_id in job_ids:
            job = wait_until(lambda: (
                observed if (observed := job_row(host, job_id)) and observed["outcome"] is not None else None
            ))
            assert job["state"] == "succeeded", job["outcome"]

    def products(elements):
        return {
            name: {
                role: [(item.content, item.descriptor) for item in items]
                for role, items in SuccessView(store).read_attempt(request["result"]["job_id"]).receipt.products.items()
            }
            for name, request in elements.items()
        }

    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        def current():
            revision = client.get(path).json()["revision"]
            response = client.get(f"{path}/train-runs", params={"revision": revision, "window_map": True})
            assert response.status_code == 200, response.text
            window = response.json()["window_map"]
            assert not window["problems"], window["problems"]
            elements = {element["name"]: element["requests"][0] for element in window["analysis_elements"]}
            assert elements.keys() == {"selected", "summary", "target", "table"}
            return revision, window, elements

        def heading(elements):
            response = client.get(elements["table"]["result"]["products"]["table"])
            assert response.status_code == 200, response.text
            assert "/v1/" not in response.text
            (column,) = response.json()["columns"]
            return column["header"]

        def catalog_names():
            revision = client.get(path).json()["revision"]
            response = client.post(f"{path}/authoring/analyze", json={"revision": revision, "key": plot})
            assert response.status_code == 200, response.text
            catalog = response.json()
            states = catalog["states"]["variables"] | catalog["states"]["coordinates"]
            offered = catalog["figure_inputs"]["states"]["fields"]
            selected = catalog["operation_outputs"]["selected"]["dataset"]
            products = selected["variables"] | selected["coordinates"]
            size = "/v1/task/variable/size"
            expected = {
                field: f"{reach_signal['label']} / {hold_signal['label']}",
                size: f"{reach_variables['size']['label']} / {hold_variables['size']['label']}",
                "/v1/task/variable/shared": "Shared pace",
            }
            for fields in (states, offered, products):
                assert {name: fields[name]["label"] for name in expected} == expected
            for setting, name in (("variable", field), ("by", size)):
                choices = catalog["choices"]["summary"][setting]["choices"]
                assert {"value": name, "label": expected[name]} in choices

        catalog_names()
        revision, _, _ = current()
        submitted = client.post(f"{path}/train-runs", json={
            "revision": revision, "token": token("stack"),
            "run_keys": [plot | {"step": step} for step in ("rollout", "hold", "plot")],
        })
        assert submitted.status_code == 202, submitted.text
        succeeded(item["job_id"] for item in submitted.json()["items"])
        catalog_names()
        _, _, before = current()
        assert heading(before).startswith(f"{reach_signal['label']} / {hold_signal['label']}")
        stored = products(before)

        hold_signal["label"] = "Held position"
        hold_variables["size"]["label"] = "Held size"
        _save_project(folders, "stack", Project.model_validate(definition))
        catalog_names()
        _, window, relabelled = current()
        assert heading(relabelled).startswith(f"{reach_signal['label']} / {hold_signal['label']}")
        assert {row["status"] for row in (*window["evaluations"], *relabelled.values())} == {"succeeded"}
        assert {name: (item["request_id"], item["result"]["job_id"]) for name, item in relabelled.items()} == {
            name: (item["request_id"], item["result"]["job_id"]) for name, item in before.items()
        }

        assert main(["run", str(tmp_path / "stack"), "plot"]) == 0
        started = {job["id"] for job in host.jobs(project=folders.open("stack").snapshot.project_id)} - {item["job_id"] for item in submitted.json()["items"]}
        succeeded(started)
        _, _, rerun = current()
        assert all(rerun[name]["result"]["job_id"] != before[name]["result"]["job_id"] for name in before)
        assert products(rerun) == stored


def _saved_light_definition(*, paired=False):
    project = _report_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    evaluation = managed_evaluation_definition()
    train = evaluation["steps"]["train"]
    task = load_shipped_projects()["point-mass-reaching"].documents["simple-reaches-task"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    task["payload"]["fixed_steps"] = 8
    del task["payload"]["validation_trials"]
    task["payload"]["epochs"]["move"]["end"]["length"] = "8 st"
    evaluation["documents"]["task"] = task
    project["documents"] = evaluation["documents"] | {
        name: project["documents"][name]
        for name in ("velocity-analysis", "velocity-figure", "velocity-report")
    }
    project["documents"]["velocity-figure"]["payload"]["layers"]["bounds"]["style"] = {"label": "{condition}"}
    project["steps"]["train"] = train
    step = "conditions" if paired else "baseline"
    project["steps"][step] = evaluation["steps"][step]
    for evaluate in project["steps"].values():
        if evaluate.get("kind") == "evaluate":
            evaluate["base"]["inline"]["params"]["trial_set"] = {"kind": "sample", "count": len(_TRIALS)}
    project["documents"]["velocity-analysis"]["payload"]["operations"]["align"]["params"]["target"] = (
        "/v1/task/output/target_pos"
    )
    return project


def test_run_uses_the_exact_checkpoint_a_stopped_train_holds(host, tmp_path, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    jobs = JobService(host, new_application_registry_bundle())
    folders = ProjectFolderService(tmp_path / "projects")
    service = ProjectPlanService(folders, jobs)
    project = "stopped-train"
    definition = _saved_light_definition()
    definition["steps"] = {step: definition["steps"][step] for step in ("train", "baseline")}
    training = definition["steps"]["train"]["base"]["inline"]["training_config"]
    training.update(n_batches=6, checkpoints=[{"every": 2}])
    subject = definition["steps"]["baseline"]["inputs"]["subject"]
    subject["checkpoint"] = "last"
    train = RunKey("default", "train", "default")
    evaluate = RunKey("default", "baseline", "default")

    def save():
        _save_project(folders, project, Project.model_validate(definition))
        settled = folders.read_plan(project, revision=None)
        assert not settled.plan.diagnostics
        return settled

    settled = save()
    host.policy(compute=1)
    install_inline_finite_gate(monkeypatch, tmp_path, stop_at=3, resume_at=4)
    (producer,) = jobs.admit_plan(folders, settled, run_keys=(train,), token=token("producer")).items
    assert producer.disposition == "admitted"
    wait_until(lambda: (tmp_path / "before-stop").exists())
    jobs.stop([producer.job_id], "checkpoint")
    stopped = wait_until(lambda: (
        row if (row := job_row(host, producer.job_id))["outcome"] is not None else None
    ))
    assert stopped["state"] == "stopped"
    assert stopped["outcome"]["checkpoint"]["completed_updates"] == 3

    subject["checkpoint"] = {"at": 3}
    read = service.read(project, revision=save().revision)
    assert read.history[train].status.value == "stopped"
    (edge,) = read.window_map().edges
    assert edge.from_key.step == train.step and edge.to_key.step == evaluate.step
    assert edge.settled
    (item,) = admit_run_selection(read, (evaluate,), folders, jobs, token=token("exact-checkpoint")).items
    assert item.run_key == plan_attempt_key(evaluate)
    assert item.disposition == "admitted"
    evaluated = wait_until(lambda: (
        row if (row := job_row(host, item.job_id))["outcome"] is not None else None
    ))
    assert evaluated["state"] == "succeeded", evaluated["outcome"]
    (member,) = evaluated["edges"][0]["binding"]["checkpoint_selection"]["members"]
    assert member["checkpoint"] == stopped["outcome"]["checkpoint"]["pointer"]

    training["n_batches"] = 7
    redefined = service.read(project, revision=save().revision)
    assert redefined.settled.plan.row(train).request_id != read.settled.plan.row(train).request_id
    (new_edge,) = redefined.window_map().edges
    assert not new_edge.settled


def test_run_on_a_report_starts_the_confirmed_chain_once(host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    projects = tmp_path / "projects"
    folders = ProjectFolderService(projects)
    definition = _saved_light_definition()
    _save_project(folders, "reaching", Project.model_validate(definition))
    path = "/api/projects/reaching/train-runs"

    def key(step):
        return {"variant": "default", "step": step, "row": "default"}

    with TestClient(create_app(projects_dir=projects, automatic_run="off")) as client:
        def plan(revision):
            response = client.get(path, params={"revision": revision, "window_map": True})
            assert response.status_code == 200, response.text
            return response.json()["window_map"]

        def assert_actions(window, items):
            actions = {row["key"]["step"]: row["on_run"] for row in window["rows"]}
            status_actions = {"not_run": "submit", "waiting": "submit", "stale": "submit", "succeeded": "settled"}
            elements = {(element["key"]["step"], element["name"]): status_actions[request["status"]]
                        for element in window["analysis_elements"] for request in element["requests"]}
            expected = {}
            for request in window["requests"]:
                run = RunKey(**request["key"])
                name = request.get("element")
                key = run if name is None else ElementKey(run, name, request.get("member"))
                action = actions[run.step] if name is None else elements[run.step, name]
                expected[plan_attempt_key(key)] = {"submit": "admitted", "settled": "reused"}[action]
            assert {item["run_key"]: item["disposition"] for item in items} == expected

        revision = folders.open("reaching").snapshot.revision
        cold = plan(revision)
        assert {row["on_run"] for row in cold["rows"]} == {"submit"}
        body = {"revision": revision, "token": token("run-report"), "run_keys": [key("report")]}
        refused = client.post(path, json=body)
        assert refused.status_code == 409, refused.text
        assert refused.json()["detail"] == {"code": "trains_unconfirmed", "run_keys": [key("train")]}
        assert not host.jobs(project=folders.open("reaching").snapshot.project_id)
        assert not (projects / "reaching" / "results").exists()

        submitted = client.post(path, json={**body, "start_trains": [key("train")]})
        assert submitted.status_code == 202, submitted.text
        items = submitted.json()["items"]
        assert [item["disposition"] for item in items] == ["admitted"] * 6, items
        assert_actions(cold, items)
        request_ids = []
        for item in items:
            job_id = item["job_id"]
            job = wait_until(lambda: job_row(host, job_id, "succeeded") or job_row(host, job_id, "failed"))
            assert job["state"] == "succeeded", job["outcome"]
            request_ids.append(job["request"])
        assert [request.partition(":")[0] for request in request_ids] == [
            "train", "evaluate", "analyze", "analyze", "render", "report",
        ]
        settled = plan(revision)
        assert {entry["request_id"] for entry in settled["requests"]} == set(request_ids)
        assert {(row["status"], row["on_run"]) for row in settled["rows"]} == {("succeeded", "settled")}

        reused = client.post(path, json={**body, "token": token("report-current")})
        assert reused.status_code == 202, reused.text
        assert [item["disposition"] for item in reused.json()["items"]] == ["reused"] * 6
        assert_actions(settled, reused.json()["items"])

        definition["documents"]["velocity-analysis"]["payload"]["operations"]["summarize"]["params"]["bounds_scale"] = 2
        _save_project(folders, "reaching", Project.model_validate(definition))
        revision = folders.open("reaching").snapshot.revision
        edited = plan(revision)
        assert {row["key"]["step"]: row["on_run"] for row in edited["rows"]} == {
            "train": "settled", "baseline": "settled", "analyze": "submit", "report": "submit",
        }
        changed = client.post(path, json={**body, "revision": revision, "token": token("report-edited")})
        assert changed.status_code == 202, changed.text
        items = changed.json()["items"]
        assert [item["disposition"] for item in items] == ["reused"] * 3 + ["admitted"] * 3
        assert_actions(edited, items)
        for item in items[3:]:
            job = wait_until(lambda: job_row(host, item["job_id"], "succeeded") or job_row(host, item["job_id"], "failed"))
            assert job["state"] == "succeeded", job["outcome"]

    shared = projects / "reaching" / "results"
    project_a = folders.open("reaching").snapshot.project_id
    forbidden = (str(shared).encode(), project_a.encode())
    store_id = ImmutableArtifactBlobProvider(shared).store_id.encode()
    leaks = []
    for file in shared.rglob("*"):
        if file.is_file():
            data = file.read_bytes()
            disallowed = forbidden if file == shared / "store.json" else (*forbidden, store_id)
            if any(value in data for value in disallowed):
                leaks.append(file.relative_to(shared))
    assert not leaks, leaks
    for job in host.jobs(project=project_a):
        if completion := (job.get("outcome") or {}).get("completion"):
            assert all(value not in json.dumps(completion).encode() for value in forbidden), job["id"]

    copy = tmp_path / "other-folders" / "reaching"
    shutil.copytree(projects / "reaching", copy, ignore=shutil.ignore_patterns("results"))
    moved = copy / "results"
    shared.rename(moved)
    host_b = tmp_path / "reader"
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host_b))
    with TestClient(create_app(projects_dir=copy.parent, automatic_run="off")) as client, ExitStack() as served:
        plan_response = client.get(path, params={"revision": revision, "window_map": True})
        assert plan_response.status_code == 200, plan_response.text
        window = plan_response.json()["window_map"]
        assert {row["key"]["step"]: row["status"] for row in window["rows"]} == {
            "train": "succeeded", "baseline": "succeeded", "analyze": "succeeded", "report": "succeeded",
        }
        assert not host_b.exists()
        served.callback(InlineHost(host_b).stop)
        response = client.post(path, json={**body, "revision": revision, "token": token("shared-store")})
        assert response.status_code == 202, response.text
        assert [item["disposition"] for item in response.json()["items"]] == ["reused"] * 6
        new_host = client.app.state.job_service.host
        assert new_host.jobs() == []

        definition["steps"]["baseline"]["base"]["inline"]["params"]["seed"] += 1
        moved_folders = client.app.state.project_folders
        _save_project(moved_folders, "reaching", Project.model_validate(definition))
        new_revision = moved_folders.open("reaching").snapshot.revision
        response = client.post(path, json={
            "revision": new_revision, "token": token("evaluate-moved-store"), "run_keys": [key("baseline")],
        })
        assert response.status_code == 202, response.text
        new_evaluate = next(item for item in response.json()["items"] if item["run_key"] == plan_attempt_key(
            RunKey("default", "baseline", "default"),
        ))
        assert new_evaluate["disposition"] == "admitted"
        evaluated = wait_until(lambda: (
            job_row(new_host, new_evaluate["job_id"], "succeeded") or job_row(new_host, new_evaluate["job_id"], "failed")
        ))
        assert evaluated["state"] == "succeeded", evaluated["outcome"]
        assert {job["request"].partition(":")[0] for job in new_host.jobs()} == {"evaluate"}
        view = SuccessView(ImmutableArtifactBlobProvider(moved))
        (bound,) = view.read_attempt(evaluated["id"]).receipt.inputs["subject"]
        assert bound.evaluation_subject.terminal_receipt == view.authored_ref(request_ids[0])

    original_train = next(job for job in host.jobs(project=project_a) if job["request"] == request_ids[0])
    assert ImmutableArtifactBlobProvider(shared).store_id.encode() != store_id
    with pytest.raises(HostError) as error:
        host.checkpoint_for_export(
            job_id=original_train["id"], project=project_a, manifest_root=str(shared),
            update=original_train["progress"]["completed_updates"],
        )
    assert error.value.code == "checkpoint_unavailable"



def test_an_invalid_upstream_refuses_only_its_own_branch(host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    folders = ProjectFolderService(tmp_path)
    definition = _saved_light_definition()
    definition["steps"]["broken-train"] = broken = deepcopy(definition["steps"]["train"])
    broken["base"]["inline"]["trial_documents"]["objective"] = {"document": "broken-objective"}
    definition["documents"]["broken-objective"] = objective = deepcopy(definition["documents"]["objective"])
    objective["payload"]["terms"]["effort"]["weight"] = "undefined_weight + 1"
    definition["steps"]["broken-evaluate"] = broken = deepcopy(definition["steps"]["baseline"])
    broken["inputs"]["subject"]["step"] = "broken-train"
    _save_project(folders, "reaching", Project.model_validate(definition))
    snapshot = folders.open("reaching").snapshot
    path = "/api/projects/reaching/train-runs"

    def key(step):
        return {"variant": "default", "step": step, "row": "default"}

    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        window = client.get(path, params={"revision": snapshot.revision, "window_map": True}).json()["window_map"]
        problems = {problem["step"]: problem["detail"] for problem in window["problems"]}
        assert "undefined_weight" in problems["broken-train"]
        assert {row["key"]["step"]: row["on_run"] for row in window["rows"] if row["key"]["step"].startswith("broken")} == {
            "broken-train": "cannot", "broken-evaluate": "cannot",
        }

        def run(*steps):
            response = client.post(path, json={
                "revision": snapshot.revision, "token": token("-".join(steps)), "run_keys": [key(step) for step in steps],
                "start_trains": [key("broken-train"), key("train")],
            })
            assert response.status_code == 202, response.text
            return response.json()["items"]

        broken = run("broken-evaluate")
        assert [item["run_key"] for item in broken] == [
            plan_attempt_key(RunKey(**key(step))) for step in ("broken-train", "broken-evaluate")
        ]
        for item in broken:
            assert item["disposition"] == "rejected" and item["job_id"] is None, item
            assert problems["broken-train"] in item["reason"]
        assert not host.jobs(project=snapshot.project_id)

        mixed = run("broken-evaluate", "baseline")
        assert mixed[:2] == broken
        assert [item["run_key"] for item in mixed[2:]] == [
            plan_attempt_key(RunKey(**key(step))) for step in ("train", "baseline")
        ]
        assert [item["disposition"] for item in mixed[2:]] == ["admitted", "admitted"]
        assert {job["id"] for job in host.jobs(project=snapshot.project_id)} == {item["job_id"] for item in mixed[2:]}


def test_authored_train_from_another_folder_joins_the_shared_store_attempt(host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    host.policy(compute=1)
    folders = ProjectFolderService(tmp_path)
    project = Project.model_validate(_saved_light_definition())
    _save_project(folders, "first", project)
    _save_project(folders, "second", project)
    store = tmp_path / "first" / "results"
    store.mkdir()
    (tmp_path / "second" / "results").symlink_to(store, target_is_directory=True)
    first = folders.open("first").snapshot
    second = folders.open("second").snapshot
    assert first.project_id != second.project_id
    first_ref = plan_ref_key(first.project_id, str(store.resolve()))
    second_ref = plan_ref_key(second.project_id, str(store.resolve()))

    release = tmp_path / "release-gate"
    gate = inline_job("gate", held_until_released(release))
    admit(host, token("shared-store-gate"), gate)
    wait_until(lambda: job_row(host, gate.id, "running"))
    jobs = [gate.id]
    try:
        with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
            def run(name, snapshot):
                response = client.post(f"/api/projects/{name}/train-runs", json={
                    "revision": snapshot.revision,
                    "token": token(name),
                    "run_keys": [{"variant": "default", "step": "train", "row": "default"}],
                })
                assert response.status_code == 202, response.text
                (item,) = response.json()["items"]
                return item

            admitted = run("first", first)
            assert admitted["disposition"] == "admitted"
            jobs.insert(0, admitted["job_id"])
            assert job_row(host, admitted["job_id"], "queued")
            original_plan = host.record_get(first_ref)
            assert original_plan is not None and host.record_get(second_ref) is None

            attached = run("second", second)
            assert (attached["disposition"], attached["job_id"]) == ("attached", admitted["job_id"])
            assert host.record_get(first_ref) == original_plan
            assert host.record_get(second_ref) is not None
            assert [
                row["id"]
                for row in host.jobs(request=job_row(host, admitted["job_id"])["request"])
                if Path(row["data"]["manifest_root"]).resolve() == store.resolve()
            ] == [admitted["job_id"]]
    finally:
        host.stop(jobs, "force")
        release.touch()


def test_running_train_is_joined_and_a_failed_chain_can_be_retried(host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    folders = ProjectFolderService(tmp_path)
    _save_project(folders, "reaching", Project.model_validate(_saved_light_definition()))
    revision = folders.open("reaching").snapshot.revision
    path = "/api/projects/reaching/train-runs"
    release = tmp_path / "fail-train"

    def key(step):
        return {"variant": "default", "step": step, "row": "default"}

    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        def plan():
            response = client.get(path, params={"revision": revision, "window_map": True})
            assert response.status_code == 200, response.text
            return {row["key"]["step"]: row for row in response.json()["window_map"]["rows"]}

        def run(name, step, *, start_trains=()):
            response = client.post(path, json={
                "revision": revision, "token": token(name), "run_keys": [key(step)],
                "start_trains": [key(train) for train in start_trains],
            })
            assert response.status_code == 202, response.text
            return response.json()["items"]

        service = client.app.state.job_service
        with monkeypatch.context() as patch:
            # Hold the actual saved Train admission open, then fail its exact Host attempt on cue.
            crash = held_until_released(release) + "raise RuntimeError('The Train fails on cue.')"
            patch.setattr(service, "_training_worker", replace(
                service._training_worker, argv=(sys.executable, crash), warm_entrypoint=INLINE_SOURCE,
            ))
            (train,) = run("train-alone", "train")
            assert train["disposition"] == "admitted"
            try:
                wait_until(lambda: job_row(host, train["job_id"], "running"))
                rows = plan()
                assert rows["train"]["on_run"] == "live"
                assert rows["baseline"]["on_run"] == "submit"

                attached, evaluate = run("join-train", "baseline")
                assert (attached["disposition"], attached["job_id"]) == ("attached", train["job_id"])
                assert evaluate["disposition"] == "admitted"
                rows = plan()
                assert (rows["baseline"]["status"], rows["baseline"]["on_run"]) == ("queued", "live")
                assert rows["baseline"]["reason"] == "Waiting for Train."
            finally:
                release.touch()

        wait_until(lambda: job_row(host, train["job_id"], "failed"))
        wait_until(lambda: job_row(host, evaluate["job_id"], "blocked"))
        rows = plan()
        assert (rows["train"]["status"], rows["train"]["on_run"]) == ("failed", "submit")
        assert (rows["baseline"]["status"], rows["baseline"]["on_run"]) == ("blocked", "submit")
        retry = run("retry-evaluate", "baseline", start_trains=("train",))
        assert [item["disposition"] for item in retry] == ["admitted", "admitted"]
        assert {item["job_id"] for item in retry}.isdisjoint({train["job_id"], evaluate["job_id"]})
        for item in retry:
            job = wait_until(lambda: job_row(host, item["job_id"], "succeeded") or job_row(host, item["job_id"], "failed"))
            assert job["state"] == "succeeded", job["outcome"]


@pytest.mark.parametrize(
    "edge,target,cut,downstream",
    [
        ("train-evaluate", "baseline", "train", ("baseline",)),
        ("train-continuation", "successor", "train", ("successor",)),
        ("evaluate-operation", "report", "baseline", ("align", "summarize", "profile", "report")),
        ("operation-report", "report", "summarize", ("profile", "report")),
    ],
    ids=["train-evaluate", "train-continuation", "evaluate-operation", "operation-report"],
)
def test_a_late_host_refusal_prunes_only_descendants(host, tmp_path, monkeypatch, edge, target, cut, downstream):
    definition = _saved_light_definition()
    definition["steps"]["independent"] = independent = deepcopy(definition["steps"]["train"])
    independent["base"]["inline"]["seed"] = 7
    definition["steps"]["successor"] = {
        "label": "Successor", "kind": "train", "base": {"step": "train"},
        "inputs": {"checkpoint": {"step": "train", "checkpoint": "last"}},
        "deltas": [{"layer_id": "initialize", "patches": [
            {"path": "checkpoint_initialization", "op": "add", "value": "initialize_from"},
            {"path": "seed", "op": "add", "value": 8},
        ]}],
    }
    registry = new_application_registry_bundle()
    folders = ProjectFolderService(tmp_path / "projects", operations=registry.operations,
                                   figure_templates=registry.figure_templates)
    _save_project(folders, "late-admission", Project.model_validate(definition))
    reviewed = folders.read_plan("late-admission", revision=None)
    assert not reviewed.plan.diagnostics, reviewed.plan.diagnostics
    jobs = JobService(host, registry)
    read = read_settled_project_plan(reviewed, jobs)

    def run(step):
        return RunKey("default", step, "default")

    def name(step):
        if step in ("align", "summarize", "profile"):
            return plan_attempt_key(ElementKey(run("analyze"), step))
        return plan_attempt_key(run(step))

    store = Store(tmp_path / "host.db")
    with closing(store.db):
        def admit_after_live_binding(token, items, *, record):
            raw = json.loads(json.dumps([asdict(item) for item in items]))
            assert all(item["job"] is not None for item in raw), raw
            by_name = {item["run_key"]: item["job"] for item in raw}
            by_id = {job["id"]: job for job in by_name.values()}
            positions = {job_id: i for i, job_id in enumerate(by_id)}
            assert all(
                positions[dependency["job_id"]] < positions[job_id]
                for job_id, job in by_id.items() for dependency in job["edges"]
            )
            seed_ids = {}
            seeds = []

            def seed(job):
                parent_ids = {edge["job_id"]: seed(by_id[edge["job_id"]]) for edge in job["edges"]}
                if job["id"] in seed_ids:
                    return seed_ids[job["id"]]
                seeded = deepcopy(job)
                seeded["id"] = seed_ids[job["id"]] = "live-" + job["id"]
                for dependency in seeded["edges"]:
                    dependency["job_id"] = parent_ids[dependency["job_id"]]
                if job is by_name[name(cut)]:
                    launch = seeded["launch"]
                    if cut == "train":
                        launch["payload"]["checkpoint_catalog"] = [1]
                    else:
                        launch["env"]["TEST_LATE_BINDING"] = edge
                seeds.append(asdict(AdmissionItem(seeded["id"])) | {"job": seeded})
                return seeded["id"]

            seed(by_name[name(cut)])
            inserted = store.admit("seed-live", seeds, {"target": record["target"]}, allow_completion=True)
            assert [item["disposition"] for item in inserted["items"]] == ["admitted"] * len(seeds), inserted

            for item in raw:
                # The production snapshot predates this Store's events. The only new matching rows are live.
                item["checked_through"] = 0
            result = store.admit(token, raw, record, allow_completion=True)
            expected_refused = {name(step) for step in (cut, *downstream)}
            results = {item["run_key"]: item for item in result["items"]}
            assert {key for key, item in results.items() if item["disposition"] == "rejected"} == expected_refused
            assert "different" in results[name(cut)]["reason"]
            for key, item in results.items():
                proposed = by_name[key]["id"]
                if key in expected_refused:
                    assert item["job_id"] is None and item["reason"], item
                    assert store.get(proposed) is None
                elif proposed in seed_ids:
                    assert (item["disposition"], item["job_id"]) == ("attached", seed_ids[proposed])
                else:
                    assert (item["disposition"], item["job_id"]) == ("admitted", proposed)
                    assert store.get(proposed)["state"] == "queued"
            assert results[name("independent")]["disposition"] == "admitted"
            return result

        monkeypatch.setattr(host, "admit", admit_after_live_binding)
        submitted = admit_run_selection(read, (run(target), run("independent")), folders, jobs,
                                        token=token(edge), start_trains=(run("train"),))
        (independent,) = [item for item in submitted.items if item.run_key == name("independent")]
        assert independent.disposition == "admitted"


def test_cli_run_confirms_upstream_trains_and_only_repeats_named_targets(host, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    folders = ProjectFolderService(tmp_path)
    _save_project(folders, "reaching", Project.model_validate(_saved_light_definition()))
    project = folders.read_plan("reaching", revision=None).project_id
    invoke = ["run", str(tmp_path / "reaching"), "analyze", "--json"]
    assert main(invoke) == 2
    output = capsys.readouterr()
    assert output.out == ""
    (line,) = output.err.splitlines()
    problem = json.loads(line)
    assert problem["code"] == "trains_unconfirmed"
    assert "train" in problem["detail"] and "--start-trains" in problem["detail"]
    assert not host.jobs(project=project)
    assert not (tmp_path / "reaching" / "results").exists()

    assert main([*invoke, "--start-trains"]) == 0
    output = capsys.readouterr()
    assert not output.err
    admitted = json.loads(output.out)["items"]
    assert [item["disposition"] for item in admitted] == ["admitted"] * 5
    for item in admitted:
        job = wait_until(lambda: job_row(host, item["job_id"], "succeeded") or job_row(host, item["job_id"], "failed"))
        assert job["state"] == "succeeded", job["outcome"]
    assert main(invoke) == 0
    output = capsys.readouterr()
    assert not output.err
    rerun = json.loads(output.out)["items"]
    assert [item["disposition"] for item in rerun] == ["reused"] * 2 + ["admitted"] * 3
    for old, new in zip(admitted[2:], rerun[2:], strict=True):
        assert new["job_id"] != old["job_id"]
        job = wait_until(lambda: job_row(host, new["job_id"], "succeeded") or job_row(host, new["job_id"], "failed"))
        assert job["state"] == "succeeded", job["outcome"]


def test_saved_run_can_be_admitted_while_a_receipt_check_is_live(host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    host.policy(light=1)
    titles = {"previous": "Previous report", "next": "Next report"}
    project = Project.model_validate({
        "documents": {
            step: {"schema": "feedbax.report_document.v1", "label": title,
                   "payload": {"title": title, "blocks": [{"markdown": title}]}}
            for step, title in titles.items()
        },
        "steps": {step: {"kind": "report", "label": title, "base": {"document": step}} for step, title in titles.items()},
    })
    _save_project(ProjectFolderService(tmp_path), "reports", project)
    app = create_app(projects_dir=tmp_path, quick_duration=timedelta(0))
    with TestClient(app) as client:
        url = "/api/projects/reports"
        snapshot = client.get(url).json()
        project_id, revision = snapshot["project_id"], snapshot["revision"]

        def run(step):
            response = client.post(f"{url}/train-runs", json={
                "revision": revision, "token": token(step),
                "run_keys": [{"variant": "default", "step": step, "row": "default"}],
            })
            assert response.status_code == 202, response.text
            item, = response.json()["items"]
            assert item["disposition"] == "admitted", item
            return item["job_id"]

        previous = run("previous")
        wait_until(lambda: job_row(host, previous, "succeeded"))
        inspect = ProjectValidity.inspect

        def changed_environment(observer, view, published, **kwargs):
            observation = inspect(observer, view, published, **kwargs)
            if published.receipt.attempt != previous:
                return observation
            return replace(observation, decision=ReceiptValidity(
                receipt=published.ref, state="unchecked", checks=("environment",),
            ), conditions=CheckConditions(code=(), environment=(
                EnvironmentDifference(distribution="fixture", before="1", after="2"),
            )))

        monkeypatch.setattr(ProjectValidity, "inspect", changed_environment)
        release = tmp_path / "release-light"
        gate = inline_job("light-gate", held_until_released(release), project=project_id, slot="light")
        admit(host, token("light-gate"), gate)
        try:
            wait_until(lambda: job_row(host, gate.id, "running"))
            first = client.get(f"{url}/train-runs", params={"revision": revision})
            assert first.status_code == 200, first.text
            check, = (job for job in host.jobs(project=project_id) if "validity_check" in job["data"])
            assert check["state"] == "queued"

            refreshed = client.get(f"{url}/train-runs", params={"revision": revision})
            assert refreshed.status_code == 200, refreshed.text
            assert job_row(host, check["id"], "queued") is not None
            assert job_row(host, run("next"), "queued") is not None
            assert [job["id"] for job in host.jobs(project=project_id) if "validity_check" in job["data"]] == [check["id"]]
        finally:
            release.touch()


def test_saved_operation_products_can_be_read_without_a_figure(host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    definition = _report_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    shipped = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    task = shipped["documents"]["simple-reaches-task"]
    authored = task["payload"]["validation_trials"]
    task["payload"]["validation_trials"] = {
        "left": authored["trial-1"] | {"label": "Left reach"}, "right": authored["trial-2"] | {"label": "Right reach"},
    }
    task["payload"]["fixed_steps"] = 8
    task["payload"]["epochs"]["move"]["end"]["length"] = "8 st"
    definition["documents"] = {
        "point-mass": shipped["documents"]["point-mass"], "task": task,
        "velocity-analysis": definition["documents"]["velocity-analysis"],
    }
    definition["steps"] = {
        "analyze": definition["steps"]["analyze"],
        "baseline": {
            "label": "Baseline",
            "kind": "evaluate",
            "base": {"inline": {"evaluation_type": "feedbax.rollout", "params": {
                "seed": 17, "trial_policy": "paired", "variation": [],
                "trial_set": {"kind": "every_condition"}, "input_bindings": {"target_pos": "target_pos"},
            }}},
            "inputs": {
                "subject": {"kind": "initial_model", "source": {"document": "point-mass"}},
                "task": {"kind": "task", "source": {"document": "task"}},
            },
        },
    }
    analysis = definition["documents"]["velocity-analysis"]["payload"]
    del analysis["views"]

    path = "/api/projects/datasets"
    folders = ProjectFolderService(tmp_path)
    _save_project(folders, "datasets", Project.model_validate(definition))

    def expect(response, status=200):
        assert response.status_code == status, response.text
        return response.json()

    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        def projection():
            revision = expect(client.get(path))["revision"]
            window = expect(client.get(f"{path}/train-runs", params={
                "revision": revision, "window_map": True,
            }))["window_map"]
            assert not window["problems"], window["problems"]
            assert all(element["kind"] == "analyze" for element in window["analysis_elements"])
            return revision, {element["name"]: element["requests"][0] for element in window["analysis_elements"]}

        revision, _ = projection()
        submission = expect(client.post(f"{path}/train-runs", json={
            "revision": revision, "token": token("operation-datasets"),
            "run_keys": [{"variant": "default", "step": step, "row": "default"} for step in ("baseline", "analyze")],
        }), 202)
        for item in submission["items"]:
            job = wait_until(lambda: (
                observed if (observed := job_row(host, item["job_id"])) and observed["outcome"] is not None else None
            ))
            assert job["state"] == "succeeded", job["outcome"]

        _, elements = projection()
        summary = elements["summarize"]["result"]
        url = summary["products"]["summary"]
        descriptor = expect(client.get(url))
        assert descriptor["variables"]["mean"]["units"] == "m/s"
        assert descriptor["variables"]["mean"]["dims"] == ["condition", "state_time"]
        assert descriptor["coords"]["condition"]["inline_values"] == ["Baseline"]
        total = descriptor["dimensions"]["state_time"]
        assert expect(client.get(f"{url}/values", params={"field": "count", "offset": total - 2, "limit": 3})) == {
            "field": "count", "offset": total - 2, "total": total, "values": [2, 2],
        }
        aligned = elements["align"]["result"]
        velocity = aligned["products"]["velocity"]
        assert expect(client.get(velocity))["coords"]["trial"]["inline_values"] == ["Left reach", "Right reach"]
        assert expect(client.get(f"{velocity}/values", params={"field": "trial"}))["values"] == ["Left reach", "Right reach"]
        sample = expect(client.get(f"{velocity}/values", params={
            "field": "parallel_velocity", "offset": total - 2, "limit": 4,
        }))
        assert sample["total"] == 2 * total
        store = ImmutableArtifactBlobProvider(tmp_path / "datasets" / "results")
        success = SuccessView(store)
        ref = success.attempt_ref(aligned["job_id"])
        assert ref is not None
        receipt = success.read_receipt(ref)
        with open_stored_dataset(store, dataset_member(receipt.products["velocity"][0])) as retained:
            expected = np.asarray(retained.data("parallel_velocity")).ravel()[total - 2:total + 2]
        np.testing.assert_array_equal(sample["values"], expected)
        expect(client.get(f"{url}/values", params={"field": "absent"}), 404)
        expect(client.get(f"{url}/values", params={"field": "mean", "limit": 257}), 422)

        analysis["operations"]["summarize"]["params"]["bounds_scale"] = 2.0
        _save_project(folders, "datasets", Project.model_validate(definition))
        _, revised = projection()
        previous = revised["summarize"]["previous"]
        assert revised["summarize"]["status"] == "stale"
        assert previous["job_id"] == summary["job_id"]
        assert expect(client.get(previous["products"]["summary"])) == descriptor


def test_saved_light_chain_reuses_exact_receipts_and_retains_a_stale_figure(host, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    host.policy(compute=1, light=1)
    projects = tmp_path / "projects"
    project = "reaching"
    definition = _saved_light_definition()
    model_key = definition["steps"]["train"]["base"]["inline"]["trial_documents"]["model"]["document"]
    definition["documents"][model_key]["payload"]["interior"]["components"]["plant"]["label"] = "Point mass"
    folders = ProjectFolderService(projects)
    _save_project(folders, project, Project.model_validate(definition))
    project_id = folders.open(project).snapshot.project_id
    path = f"/api/projects/{project}"

    def expect(response, code=200):
        assert response.status_code == code, response.text
        return response

    def terminal(count):
        def settled():
            jobs = host.jobs(project=project_id)
            return jobs if len(jobs) == count and all(job["outcome"] is not None for job in jobs) else None

        jobs = wait_until(settled)
        assert all(job["state"] == "succeeded" for job in jobs), {
            job["request"]: job["outcome"] for job in jobs if job["state"] != "succeeded"
        }
        return jobs

    with TestClient(create_app(projects_dir=projects)) as client:
        def revision():
            return expect(client.get(path)).json()["revision"]

        def run(rev, name, *steps):
            return expect(client.post(f"{path}/train-runs", json={
                "revision": rev, "token": token(name),
                "run_keys": [{"variant": "default", "step": step, "row": "default"} for step in steps],
            }), 202).json()["items"]

        def projection(rev):
            window = expect(client.get(f"{path}/train-runs", params={
                "revision": rev, "window_map": True,
            })).json()["window_map"]
            elements = {element["name"]: request for element in window["analysis_elements"]
                        for request in element["requests"]}
            (report,) = (row for row in window["rows"] if row["key"]["step"] == "report")
            return elements, report

        rev = revision()
        started = run(rev, "walkthrough", "train", "baseline", "analyze", "report")
        assert [item["disposition"] for item in started] == ["admitted"] * 6, started
        jobs = terminal(6)
        by_id = {job["id"]: job for job in jobs}
        by_kind = {job["request"].partition(":")[0]: job for job in jobs}
        light = [job for job in jobs if job["slot"] == "light"]
        assert len(light) == 4
        assert all(job["delivery"] == 1 for job in light)
        activity = expect(client.get("/api/jobs", params={"project": project_id})).json()
        assert {job["kind"] for job in activity["jobs"]} == {
            "train", "evaluate", "analyze", "render", "report",
        }
        catalog = expect(client.post(f"{path}/authoring/analyze", json={
            "revision": rev, "key": {"variant": "default", "step": "analyze", "row": "default"},
        })).json()
        assert catalog["states"] is not None
        assert {"source": {"input": "states"}} in catalog["sources"]["align"]["states"]
        velocity = "/v1/model/state/plant/effector~1velocity"
        assert {"value": velocity, "label": "Point mass · effector velocity"} in catalog["choices"]["align"]["velocity"]["choices"]
        root = projects / project / "results"
        store = SuccessView(ImmutableArtifactBlobProvider(root))
        for job in light:
            ref = ContentObjectRef.model_validate(job["outcome"]["store_success"])
            retained = store.read_owned_success(ref).receipt
            assert (retained.attempt, retained.request.id) == (job["id"], job["request"])
            assert job["outcome"]["receipt"]["manifest_sha256"] == ref.sha256
            (edge,) = job["edges"]
            (role,) = retained.inputs
            (bound,) = retained.inputs[role]
            assert bound.selection.receipt == ContentObjectRef.model_validate(by_id[edge["job_id"]]["outcome"]["store_success"])
            assert edge["satisfied"]

        elements, report = projection(rev)
        assert all(element["status"] == "succeeded" for element in elements.values())
        assert report["status"] == "succeeded"
        aligned_descriptor = expect(client.get(elements["align"]["result"]["products"]["velocity"])).json()
        figure = elements["profile"]["result"]
        figure_url = figure["products"]["figure"]
        figure_response = expect(client.get(figure_url))
        assert [trace["name"] for trace in figure_response.json()["data"] if trace.get("showlegend", True)] == [
            definition["steps"]["baseline"]["label"],
        ]
        report_url = report["light"]["result"]["products"]["report"]
        rendered = expect(client.get(report_url))
        asset = re.search(r"figures/[0-9a-f]{64}\.json", rendered.text).group()
        assert expect(client.get(f"{report_url.removesuffix('report.html')}{asset}")).content == figure_response.content
        script = expect(client.get(report_url.replace("report.html", "plotly.min.js")))
        inline = re.search(r"<script>(.*?)</script>", rendered.text, re.S).group(1).encode()
        external_integrity = "sha256-" + b64encode(sha256(script.content).digest()).decode()
        inline_integrity = "sha256-" + b64encode(sha256(inline).digest()).decode()
        assert f'src="plotly.min.js" integrity="{external_integrity}"' in rendered.text
        policy = rendered.headers["Content-Security-Policy"]
        scripts = policy.split("script-src ")[1].split(";")[0].split()
        assert {f"'{inline_integrity}'", f"'{external_integrity}'"} <= set(scripts)
        assert "connect-src 'self';" in policy
        expect(client.get(report_url.replace("report.html", "not-published.json")), 404)

        assert main(["run", str(projects / project)]) == 0
        unchanged = capsys.readouterr().out
        assert unchanged.count(" reused ") == 6
        assert {job["id"] for job in host.jobs(project=project_id)} == set(by_id)
        assert projection(rev) == (elements, report)

        definition["documents"]["velocity-analysis"]["payload"]["operations"]["summarize"]["params"]["bounds_scale"] = 2.0
        _save_project(folders, project, Project.model_validate(definition))
        edited = revision()
        stale, stale_report = projection(edited)
        stable_align, old_align = stale["align"]["result"], elements["align"]["result"]
        assert stable_align | {"products": old_align["products"]} == old_align
        assert expect(client.get(stable_align["products"]["velocity"])).json() == aligned_descriptor
        assert {stale[name]["status"] for name in ("summarize", "profile")} == {stale_report["status"]} == {"stale"}
        analysis = definition["documents"]["velocity-analysis"]["payload"]
        assert stale["summarize"]["changed"]["place"] == {
            "part": "analysis", "element": "summarize", "name": analysis["operations"]["summarize"]["label"],
            "field": "/params/bounds_scale",
        }
        assert "bounds_scale" in stale["summarize"]["changed"]["path"]
        assert stale["profile"]["changed"]["place"] == {
            "part": "analysis", "element": "profile", "name": analysis["views"]["profile"]["label"], "field": "/inputs/summary",
        }
        assert "inputs.summary" in stale["profile"]["changed"]["path"]
        assert stale_report["light"]["changed"]["place"] == {"part": "input", "role": "velocity_summary"}
        previous_url = stale["profile"]["previous"]["products"]["figure"]
        assert stale["profile"]["previous"]["job_id"] == figure["job_id"]
        assert expect(client.get(previous_url)).content == figure_response.content
        assert main(["status", str(projects / project)]) == 0
        assert "bounds_scale" in capsys.readouterr().out

        rerun = run(edited, "scoped-rerun", "report")
        assert [item["disposition"] for item in rerun] == ["reused"] * 3 + ["admitted"] * 3, rerun
        rerun_jobs = {job["id"]: job for job in terminal(9)}
        assert rerun_jobs[by_kind["evaluate"]["id"]] == by_kind["evaluate"]
        current, current_report = projection(edited)
        assert all(element["status"] == "succeeded" for element in current.values())
        assert current_report["status"] == "succeeded"
        assert current["profile"]["previous"] == stale["profile"]["previous"]
        assert current["profile"]["result"]["job_id"] != figure["job_id"]
        assert current_report["light"]["previous"]["job_id"] == report["light"]["result"]["job_id"]
        assert expect(client.get(previous_url)).content == figure_response.content

        with monkeypatch.context() as upgraded:
            upgraded.setattr("plotly.offline.get_plotlyjs", lambda: "upgraded Plotly bytes")
            previous_report_url = current_report["light"]["previous"]["products"]["report"]
            historic = expect(client.get(previous_report_url))
            assert historic.content == rendered.content
            assert historic.headers["Content-Security-Policy"] == policy
            assert expect(client.get(previous_report_url.replace("report.html", "plotly.min.js"))).content == script.content

        definition["steps"]["baseline"]["inputs"]["subject"] = {"run": by_kind["train"]["request"]}
        _save_project(folders, project, Project.model_validate(definition))
        assert main(["run", str(projects / project)]) == 0
        assert capsys.readouterr().out.count(" reused ") == 6
        assert {job["id"] for job in host.jobs(project=project_id)} == set(rerun_jobs)

        assert main(["run", str(projects / project), "train"]) == 0
        assert " admitted " in capsys.readouterr().out
        (new_train,) = [job for job in terminal(10) if job["id"] not in rerun_jobs]
        assert new_train["request"] == by_kind["train"]["request"]
        assert main(["run", str(projects / project), "baseline"]) == 0
        (new_evaluate,) = [
            job for job in terminal(11)
            if job["request"] == by_kind["evaluate"]["request"] and job["id"] not in rerun_jobs
        ]
        assert not new_evaluate["edges"]
        ref = ContentObjectRef.model_validate(new_evaluate["outcome"]["store_success"])
        retained = SuccessView(ImmutableArtifactBlobProvider(root)).read_receipt(ref)
        subject = retained.inputs["subject"][0].evaluation_subject
        assert subject.terminal_receipt.model_dump(mode="json") == new_train["outcome"]["store_success"]



def test_model_edit_retains_exact_saved_attempts_and_waits_on_the_train(host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    host.policy(compute=1, light=1)
    projects = tmp_path / "projects"
    folders = ProjectFolderService(projects)
    definition = _saved_light_definition()
    shipped = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    documents = definition["documents"]
    shipped["documents"]["simple-reaches-task"] = documents["task"]
    definition["documents"] = shipped["documents"] | {
        name: documents[name] for name in ("velocity-analysis", "velocity-figure", "velocity-report")
    }
    definition["steps"]["train"] = shipped["steps"]["train"]
    definition["steps"]["train"]["label"] = "Fit reaching controller"
    definition["steps"]["baseline"]["label"] = "Check reaching trials"
    definition["steps"]["copy"] = deepcopy(definition["steps"]["baseline"])
    _save_project(folders, "reaching", Project.model_validate(definition))
    project_id = folders.open("reaching").snapshot.project_id
    path = "/api/projects/reaching"

    def key(step):
        return {"variant": "default", "step": step, "row": "default"}

    def expect(response, code=200):
        assert response.status_code == code, response.text
        return response.json()

    with TestClient(create_app(projects_dir=projects, quick_duration=timedelta(minutes=5))) as client:
        def plan(revision):
            return expect(client.get(f"{path}/train-runs", params={"revision": revision, "window_map": True}))

        def step_trials(revision, step):
            return expect(client.get(f"{path}/step-trials", params={
                "revision": revision, "variant": "default", "step": step,
            }))

        def replay(revision, job_id, step, code=200):
            def refuse_project_wide_read(**_):
                pytest.fail("Replaying one saved attempt should not join the project's full job history.")

            with monkeypatch.context() as patch:
                patch.setattr(client.app.state.job_service, "read_plan_attempts", refuse_project_wide_read)
                return expect(client.post(f"{path}/evaluate-replay", json={
                    "revision": revision, "job_id": job_id, "key": key(step), "show": {"kind": "trial", "id": _TRIALS[0]},
                }), code)

        original_snapshot = expect(client.get(path))
        model_address = {"composites": [], "element": {
            "kind": "field", "parent": {"kind": "component", "id": "plant"}, "path": ["fields", "mass"],
        }}
        edited = expect(client.post(f"{path}/model/edit", json={
            "revision": original_snapshot["revision"],
            "presentation_revision": original_snapshot["presentation_revision"],
            "document": "point-mass", "command": {"operation": {
                "op": "set_field", "address": model_address, "value": 2.5,
            }},
        }))
        assert edited["result"]["status"] == "applied", edited
        revision = expect(client.get(path))["revision"]
        release = tmp_path / "release"
        gate = inline_job("gate", held_until_released(release), project=project_id)
        admit(host, token("gate"), gate)
        wait_until(lambda: job_row(host, gate.id, "running"))
        try:
            items = expect(client.post(f"{path}/train-runs", json={
                "revision": revision, "token": token("retained"),
                "run_keys": [key(step) for step in ("train", "baseline", "copy", "analyze")],
            }), 202)["items"]
            train, evaluate, copy, *light = items
            assert train["disposition"] == evaluate["disposition"] == "admitted"
            assert copy["disposition"] == "attached" and copy["job_id"] == evaluate["job_id"]
            window = plan(revision)["window_map"]
            waiting = {row["key"]["step"]: row for row in window["evaluations"]}
            assert waiting["baseline"]["status"] == "queued"
            assert waiting["baseline"]["reason"] == "Waiting for Fit reaching controller."
            assert waiting["baseline"]["can_run"]
            assert not any(row.get("step") == "baseline" for row in window["problems"])
        finally:
            release.touch()
        jobs = {item["job_id"] for item in (train, evaluate, *light)}

        def finished():
            observed = [job for job in host.jobs(project=project_id) if job["id"] in jobs]
            return observed if len(observed) == len(jobs) and all(job["outcome"] is not None for job in observed) else None

        assert all(job["state"] == "succeeded" for job in wait_until(finished))
        before = plan(revision)
        baseline = next(row for row in before["window_map"]["evaluations"] if row["key"]["step"] == "baseline")
        (saved_trials,) = step_trials(revision, "baseline")["recorded"]
        assert baseline["result"]["trials"] == len(saved_trials)
        assert [trial["id"] for trial in saved_trials] == _TRIALS
        assert [trial["name"] for trial in saved_trials] == ["Trial 1", "Trial 2"]
        replayed = replay(revision, evaluate["job_id"], "baseline")
        figure = next(
            request["result"] for element in before["window_map"]["analysis_elements"]
            if element["name"] == "profile" for request in element["requests"]
        )

        original_figure = client.get(figure["products"]["figure"])
        assert original_figure.status_code == 200
        rename = expect(client.post(f"{path}/authoring/trials", json={
            "revision": revision, "run": key("train"), "change": {"kind": "structure", "changes": [{
                "op": "rename", "member": "signal", "id": "target_pos", "name": "Aim",
            }]},
        }))
        snapshot = expect(client.patch(path, json={"revision": revision, "files": rename["files"]}))
        revision = snapshot["revision"]
        renamed = plan(revision)
        assert renamed["rows"][0]["status"] == "succeeded"
        assert renamed["rows"][0]["result"]["job_id"] == train["job_id"]
        assert all(row["can_run"] for row in renamed["window_map"]["evaluations"])
        catalog = expect(client.post(f"{path}/authoring/analyze", json={"revision": revision, "key": key("analyze")}))
        assert {"value": "/v1/task/output/target_pos", "label": "Aim"} in [
            choice for settings in catalog["choices"].values() for setting in settings.values()
            for choice in setting.get("choices", ())
        ]
        projection = expect(client.post(f"{path}/model/projection", json={
            "revision": revision, "document": "point-mass", "run": key("train"),
        }))
        (binding,) = (row for row in projection["task_inputs"] if row["signal_id"] == "target_pos")
        assert binding["element"]["end"]["port"] == "target_pos"
        assert next(row["label"] for row in projection["task_signals"] if row["id"] == "target_pos") == "Aim"
        jobs_before_undo = {job["id"] for job in host.jobs(project=project_id)}
        expect(client.post(f"{path}/history/replay", json=_replay_body(
            client, snapshot, original_snapshot, ("document", "point-mass"), url=path,
        )))
        undone = expect(client.get(path))
        changed = undone["revision"]
        assert changed != revision
        after = plan(changed)
        assert {job["id"] for job in host.jobs(project=project_id)} == jobs_before_undo
        (old_train,) = after["rows"]
        assert old_train["status"] == "stale"
        assert old_train["request_id"] != old_train["previous"]["request_id"]
        assert old_train["previous"]["job_id"] == train["job_id"]
        assert old_train["previous"]["revision"] == before["revision"]

        window = after["window_map"]
        evaluations = {row["key"]["step"]: row for row in window["evaluations"]}
        for step in ("baseline", "copy"):
            row = evaluations[step]
            assert row["status"] == "stale" and not row["can_run"]
            assert row["reason"] == "Fit reaching controller is out of date."
            assert row["result"] is None and row["request_id"] != row["previous"]["request_id"]
            assert row["previous"]["job_id"] == evaluate["job_id"]
            assert row["previous"]["revision"] == before["revision"]
            assert row["previous"]["trials"] == len(saved_trials)
            assert step_trials(changed, step)["recorded"] == [saved_trials]
            assert step_trials(changed, step)["results"] == {evaluate["job_id"]: 0}
            assert row["previous"]["checkpoint_source"]["job_id"] == train["job_id"]
            assert replay(changed, evaluate["job_id"], step) == replayed
        replay(changed, evaluate["job_id"], "analyze", code=404)

        (analysis,) = [row for row in window["rows"] if row["key"]["step"] == "analyze"]
        assert analysis["status"] == "stale"
        assert analysis["reason"] == "Check reaching trials is out of date."
        profile = next(
            request for element in window["analysis_elements"]
            if element["name"] == "profile" for request in element["requests"]
        )
        assert profile["previous"]["job_id"] == figure["job_id"]
        assert profile["previous"]["revision"] == before["revision"]
        response = client.get(profile["previous"]["products"]["figure"])
        assert response.status_code == 200
        assert response.content == original_figure.content

        # Redo restores an exact quick receipt, which can now be stale after a source edit.
        inspect = ProjectValidity.inspect

        def inspect_with_changed_train_source(observer, view, published, **kwargs):
            observation = inspect(observer, view, published, **kwargs)
            if published.receipt.request.id != old_train["previous"]["request_id"]:
                return observation
            return replace(observation, decision=ReceiptValidity(
                receipt=published.ref, state="stale",
                reasons=(FileDifference(
                    kind="file", path=SourcePath(scope="project", path="train.py"),
                    before="a" * 64, after="b" * 64,
                ),),
            ))

        monkeypatch.setattr(ProjectValidity, "inspect", inspect_with_changed_train_source)
        expect(client.post(f"{path}/history/replay", json=_replay_body(
            client, undone, snapshot, ("document", "point-mass"), url=path,
        )))
        restored_revision = expect(client.get(path))["revision"]
        assert restored_revision == revision
        restored = plan(restored_revision)
        assert {job["id"] for job in host.jobs(project=project_id)} == jobs_before_undo
        (restored_train,) = restored["rows"]
        assert restored_train["status"] == "stale"
        assert restored_train["result"]["job_id"] == train["job_id"]
        for row in restored["window_map"]["evaluations"]:
            assert row["result"]["job_id"] == evaluate["job_id"]
            assert replay(restored_revision, evaluate["job_id"], row["key"]["step"]) == replayed


@pytest.mark.round("One Train and five distinct rollout requests exercise real Store-backed Analyze and Report jobs.")
def test_kicks_with_different_set_signals_finish_one_analysis_and_report(host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    host.policy(compute=1, light=1)
    project = load_shipped_projects()["point-mass-set-campaign"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    del project["steps"]["kick-analysis"]["inputs"]["states"]["where"]
    _save_project(ProjectFolderService(tmp_path), "campaign", Project.model_validate(project))

    path = "/api/projects/campaign"
    with TestClient(create_app(projects_dir=tmp_path)) as client:
        revision = client.get(path).json()["revision"]
        review = client.app.state.project_folders.read_plan("campaign", revision=revision)
        plan = review.plan
        assert not plan.diagnostics, plan.diagnostics
        kicks = [run.key for run in plan.runs if run.key.step == "kick-check"]
        analyze = RunKey("default", "kick-analysis", "default")
        response = client.post(f"{path}/train-runs", json={
            "revision": revision,
            "token": token("all-kicks"),
            "run_keys": [asdict(key) for key in (
                RunKey("default", "train", "default"), *kicks, analyze, RunKey("default", "kick-report", "default"),
            )],
        })
        assert response.status_code == 202, response.text
        assert [item["disposition"] for item in response.json()["items"]] == ["admitted"] * 11, response.text

        def terminal():
            rows = host.jobs(project=review.project_id)
            return rows if len(rows) == 11 and all(row["outcome"] is not None for row in rows) else None

        jobs = wait_until(terminal)
        assert {job["state"] for job in jobs} == {"succeeded"}, jobs

    aligned = plan.elements[ElementKey(analyze, "aligned")]
    (job,) = (job for job in jobs if job["request"] == aligned.request_id)
    store = ImmutableArtifactBlobProvider(tmp_path / "campaign" / "results")
    receipt = SuccessView(store).read_success(ContentObjectRef.model_validate(job["outcome"]["store_success"])).receipt
    with open_stored_dataset(store, dataset_member(receipt.products["velocity"][0])) as data:
        assert data.data("kick").tolist() == [
            "drift", "pulse-x-minus", "pulse-x-plus", "pulse-y-minus", "pulse-y-plus",
        ]


def test_saved_paired_evaluate_rows_make_one_figure_and_report(host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    host.policy(compute=1, light=1)
    projects = tmp_path / "projects"
    project = "paired"
    path = f"/api/projects/{project}"
    definition = _saved_light_definition(paired=True)
    analysis = definition["documents"]["velocity-analysis"]["payload"]
    analysis["operations"]["speed"] = {
        "label": "Speed",
        "operation": "feedbax.trial_speed",
        "params": {"velocity": analysis["operations"]["align"]["params"]["velocity"]},
        "inputs": {"states": {"input": "states"}},
    }
    analysis["views"]["profile"]["figure"] = {"template": "feedbax.VelocitySummary"}
    speed_figure = StoredFigureDocument.from_lowered(SpeedByTrial(SpeedByTrialSettings())).model_dump(
        mode="json", exclude_unset=True,
    )
    color = {"field": "mass.value", "scale": "load"}
    scales = {"load": {"kind": "continuous", "legend": False}}
    speed_figure["color_scales"] = scales
    speed_figure["layers"]["trial-speed"]["encode"]["color"] = color
    analysis["views"]["by_trial"] = {
        "label": "By trial",
        "figure": speed_figure,
        "inputs": {"speed": {"element": "speed", "product": "speed"}},
    }
    analysis["views"]["motion"] = {
        "label": "Motion",
        "figure": {
            "data": ["states"], "layout": {"motion": {"row": 1, "col": 1}},
            "color_scales": scales,
            "layers": {"motion": {
                "mark": "trajectory", "role": "states", "panel": "motion",
                "group": ["member", "condition", "trial"], "select": {"checkpoint": {"index": 0}},
                "encode": {
                    axis: {
                        "variable": "/v1/model/state/plant/effector~1position",
                        "select": {"xy": {"index": index}},
                    } for index, axis in enumerate(("x", "y"))
                } | {"color": color},
            }},
        },
        "inputs": {"states": {"input": "states"}},
    }
    steps = definition["steps"]
    mass_values = steps["conditions"]["sweep"]["axes"]["mass"]["values"]
    mass_values["heavy"]["label"] = "Heavy load"
    mass_values["nominal"]["label"] = "Nominal load"
    upstream = Project.model_validate(definition | {"steps": {
        name: steps[name] for name in ("train", "conditions")
    }})
    rows = {
        run.coordinates["mass"].value_id: run.key.row
        for run in compile_project(upstream).runs if run.key.step == "conditions"
    }
    order = tuple(rows)
    selected = [{"id": key, "label": mass_values[key]["label"]} for key in order]
    steps["analyze"]["inputs"]["states"] = {"step": "conditions", "where": {"clauses": [{"mass": selected}]}}
    del steps["baseline"]
    from feedbax.application.composition import load_application

    bundle = load_application().bundle
    folders = ProjectFolderService(projects, operations=bundle.operations, figure_templates=bundle.figure_templates)
    _save_project(folders, project, Project.model_validate(definition))

    def address(step, row="default"):
        return {"variant": "default", "step": step, "row": row}

    review = folders.read_plan(project, revision=None)
    plan = review.plan
    assert not plan.diagnostics
    analyze = RunKey("default", "analyze", "default")
    assert {element.name for element in plan.elements if element.run == analyze} == {
        "align", "summarize", "profile", "speed", "by_trial", "motion",
    }
    align = plan.elements[ElementKey(analyze, "align")]
    decoded = decode_request(plan.requests[align.request_id], plan.documents.__getitem__)
    request_ids = {run.key: run.request_id for run in plan.runs}
    members = [rows[key] for key in order]
    evaluation_ids = [request_ids[RunKey("default", "conditions", row)] for row in members]
    assert [(item.key, item.reference.request_id) for item in decoded.inputs["states"]] == list(
        zip(members, evaluation_ids, strict=True)
    )

    with TestClient(create_app(projects_dir=projects)) as client:
        revision = client.get(path).json()["revision"]
        response = client.post(f"{path}/train-runs", json={
            "revision": revision,
            "token": token("paired"),
            "run_keys": [
                address("train"), *(address("conditions", rows[key]) for key in order),
                address("analyze"), address("report"),
            ],
        })
        assert response.status_code == 202, response.text
        assert [item["disposition"] for item in response.json()["items"]] == ["admitted"] * 10, response.text

        def terminal():
            jobs = host.jobs(project=review.project_id)
            return jobs if len(jobs) == 10 and all(job["outcome"] is not None for job in jobs) else None

        jobs = wait_until(terminal)
        assert all(job["state"] == "succeeded" for job in jobs), [
            job["outcome"] for job in jobs if job["state"] != "succeeded"
        ]

    by_request = {job["request"]: job for job in jobs}
    store = ImmutableArtifactBlobProvider(projects / project / "results")
    view = SuccessView(store)

    def proof(request):
        ref = ContentObjectRef.model_validate(by_request[request]["outcome"]["store_success"])
        return ref, view.read_success(ref).receipt

    evaluations = [proof(request) for request in evaluation_ids]
    align_ref, aligned = proof(align.request_id)
    assert [item.key for item in aligned.inputs["states"]] == members
    assert [item.selection.receipt for item in aligned.inputs["states"]] == [ref for ref, _ in evaluations]
    assert {edge["job_id"] for edge in by_request[align.request_id]["edges"]} == {
        by_request[request]["id"] for request in evaluation_ids
    }
    train_ref, trained = proof(request_ids[RunKey("default", "train", "default")])
    assert trained.continuation is not None
    for _, receipt in evaluations:
        subject = receipt.inputs["subject"][0].evaluation_subject
        assert subject is not None and subject.terminal_receipt == train_ref
        assert subject.terminal_checkpoint == trained.continuation.provenance

    conditions, source_attrs, times = [], [], []
    for _, receipt in evaluations:
        with open_stored_dataset(store, dataset_member(receipt.products["states"][0])) as data:
            hand = "/v1/model/state/plant/effector~1position"
            producer = next(run for run in plan.runs if run.request_id == receipt.request.id)
            declared = producer.dataset_port.variables[hand]
            assert declared.model_copy(update={"dtype": None}) == data.descriptor.variables[hand]
            assert declared.dtype == data.field_dtype(hand)
            assert declared.dims == ("checkpoint", "condition", "trial", "state_time", "xy")
            conditions.extend(data.data("condition").tolist())
            assert data.data("trial").tolist() == _TRIALS
            assert data.data("checkpoint").tolist() == [trained.continuation.clock.completed_updates]
            times.append(np.asarray(data.data("state_time")).copy())
            source_attrs.append(data.descriptor.attrs)
    assert len(set(conditions)) == 2
    np.testing.assert_array_equal(*times)
    varied = {
        name: [attrs.get(name) for attrs in source_attrs]
        for name in ("effective_graph_sha256", "effective_task_sha256", "variation_sha256")
        if len({attrs.get(name) for attrs in source_attrs}) > 1
    }
    assert varied
    summary = plan.elements[ElementKey(analyze, "summarize")]
    summary_ref, summarized = proof(summary.request_id)
    assert summarized.inputs["dataset"][0].selection.receipt == align_ref
    for product, element in ((aligned, "velocity"), (summarized, "summary")):
        with open_stored_dataset(store, dataset_member(product.products[element][0])) as data:
            assert data.data("mass").tolist() == list(order)
            assert data.data("member").tolist() == members
            assert summary.names["source"][data.data("source").item()].key == "conditions"
            assert data.data("condition").tolist() == [[condition] for condition in conditions]
            np.testing.assert_array_equal(data.data("state_time"), times[0])
            assert {name: data.data(name).tolist() for name in varied} == varied
    with open_stored_dataset(store, dataset_member(summarized.products["summary"][0])) as data:
        mean = np.asarray(data.data("mean")).copy()
        assert np.all(data.data("count") == len(_TRIALS))
    assert mean.shape == (2, 1, 1, len(times[0]))
    assert not np.allclose(mean[0], mean[1])

    def array(values):
        if isinstance(values, dict):
            return np.frombuffer(b64decode(values["bdata"]), dtype=values["dtype"])
        return np.asarray(values)

    with TestClient(create_app(projects_dir=projects)) as reopened:
        response = reopened.get(f"{path}/train-runs", params={"revision": revision, "window_map": True})
        assert response.status_code == 200, response.text
        window = response.json()["window_map"]
        assert [edge["from_key"] for edge in window["edges"] if edge["to_key"] == address("analyze")] == [
            address("conditions", rows[key]) for key in order
        ]
        response = reopened.post(f"{path}/authoring/analyze", json={"revision": revision, "key": address("analyze")})
        assert response.status_code == 200, response.text
        catalog = response.json()
        for port in (catalog["states"], catalog["operation_outputs"]["speed"]["speed"]):
            assert {field: port["coordinates"][field]["dims"] for field in ("member", "mass", "mass.value")} == {
                "member": ["mass"], "mass": ["mass"], "mass.value": ["mass"],
            }
        assert {"source": {"input": "states"}} in catalog["sources"]["motion"]["states"]
        assert {"source": {"element": "speed", "product": "speed"}} in catalog["sources"]["by_trial"]["speed"]
        motion, = (element["requests"][0] for element in window["analysis_elements"] if element["name"] == "motion")
        motion_figure = reopened.get(motion["result"]["products"]["figure"])
        assert motion_figure.status_code == 200, motion_figure.text
        motion_traces = motion_figure.json()["data"]
        assert {trace["meta"]["group"]["member"] for trace in motion_traces} == set(members)
        assert len({trace["line"]["color"] for trace in motion_traces}) == 2
        (profile,) = (element["requests"][0] for element in window["analysis_elements"] if element["name"] == "profile")
        figure_ref, rendered_figure = proof(profile["request_id"])
        assert rendered_figure.inputs["summary"][0].selection.receipt == summary_ref
        figure = reopened.get(profile["result"]["products"]["figure"])
        assert figure.status_code == 200, figure.text
        traces = [trace for trace in figure.json()["data"] if trace.get("showlegend", True)]
        assert [trace["name"] for trace in traces] == [mass_values[key]["label"] for key in order]
        assert [trace["meta"]["group"]["member"] for trace in traces] == members
        for index, trace in enumerate(traces):
            np.testing.assert_allclose(array(trace["x"]), times[0])
            np.testing.assert_allclose(array(trace["y"]), mean[index, 0, 0])
        (by_trial,) = (
            element["requests"][0] for element in window["analysis_elements"] if element["name"] == "by_trial"
        )
        speed = reopened.get(by_trial["result"]["products"]["figure"])
        assert speed.status_code == 200, speed.text
        product = FigureProduct.model_validate_json(speed.content)
        assert len({trace["line"]["color"] for trace in speed.json()["data"]}) == 2
        assert product.layout.meta.panels["speed"].model_dump(exclude_none=True) == {
            "time": {}, "time_title": "Time", "x_axis": "x", "y_axis": "y",
        }
        assert [run.model_dump() for run in product.layout.meta.runs["speed"]] == [
            {"job_id": by_request[request]["id"], "request_id": request}
            for request in evaluation_ids
        ]
        assert [trace.meta.model_dump() for trace in product.data] == [
            {"layer": "trial-speed", "group": {"member": member, "condition": condition, "trial": trial}}
            for member, condition in zip(members, conditions, strict=True) for trial in _TRIALS
        ]
        averaged = reopened.post(f"{path}/figures/mean", json={
            "revision": revision, "job_id": by_trial["result"]["job_id"], "mean": {"by": [], "align": "move"},
        })
        assert averaged.status_code == 200, averaged.text
        assert averaged.json()["layout"]["meta"]["panels"]["speed"]["time"] == {"zero_epoch": "move"}
        for member, condition in zip(members, conditions, strict=True):
            originals = [trace.y for trace in product.data if trace.meta.group["condition"] == condition]
            band = [
                trace for trace in averaged.json()["data"]
                if trace["meta"]["group"] == {"member": member, "condition": condition}
            ]
            assert len(band) == 3
            average = band[-1]
            np.testing.assert_allclose(average["y"], np.mean([array(samples) for samples in originals], axis=0))
        (report,) = (row for row in window["rows"] if row["key"]["step"] == "report")
        _, published_report = proof(request_ids[RunKey("default", "report", "default")])
        assert published_report.inputs["velocity_summary"][0].selection.receipt == figure_ref
        report_url = report["light"]["result"]["products"]["report"]
        rendered = reopened.get(report_url)
        assert rendered.status_code == 200, rendered.text
        asset = re.search(r"figures/[0-9a-f]{64}\.json", rendered.text).group()
        assert reopened.get(f"{report_url.removesuffix('report.html')}{asset}").content == figure.content


@pytest.mark.round(
    "A real Train step and two saved Evaluate runs are authored as one Analyze input that names the step without a row."
)
def test_a_states_input_without_a_row_reads_every_saved_run_of_its_step(host, tmp_path, monkeypatch):
    """A hand-written `states: {step: conditions}` is authored over both saved mass rows, not refused as empty."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    host.policy(compute=1, light=1)
    projects = tmp_path / "projects"
    definition = _saved_light_definition(paired=True)
    definition["steps"]["analyze"]["inputs"]["states"] = {"step": "conditions"}
    del definition["steps"]["baseline"]
    folders = ProjectFolderService(projects, operations=_operations())
    _save_project(folders, "rowless", Project.model_validate(definition))
    review = folders.read_plan("rowless", revision=None)
    evaluations = [run.key for run in review.plan.runs if run.key.step == "conditions"]
    assert len(evaluations) == 2

    with TestClient(create_app(projects_dir=projects)) as client:
        response = client.post("/api/projects/rowless/train-runs", json={
            "revision": review.revision, "token": token("rowless"),
            "run_keys": [
                {"variant": key.variant, "step": key.step, "row": key.row}
                for key in (RunKey("default", "train", "default"), *evaluations)
            ],
        })
        assert response.status_code == 202, response.text
        jobs = wait_until(lambda: (
            jobs if len(jobs := host.jobs(project=review.project_id)) == 3 and all(job["outcome"] for job in jobs)
            else None
        ))
        assert all(job["state"] == "succeeded" for job in jobs), [job["outcome"] for job in jobs]
        response = client.post("/api/projects/rowless/authoring/analyze", json={
            "revision": review.revision, "key": {"variant": "default", "step": "analyze", "row": "default"},
        })
    assert response.status_code == 200, response.text
    assert "/v1/model/state/plant/effector~1velocity" in response.json()["states"]["variables"]
