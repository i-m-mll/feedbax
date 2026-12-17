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

from feedbax.contracts.refusal import Refused
from feedbax.builtins.figure_templates import SpeedByTrial, SpeedByTrialSettings
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.code_validity import SourcePath
from feedbax.contracts.figure_document import StoredFigureDocument
from feedbax.contracts.project import Project
from feedbax.contracts.request_refs import by_member
from feedbax.contracts.receipt_validity import (
    FileDifference, ReceiptValidity,
)
from feedbax.planner.project_plan import ElementKey, RunKey, compile_project
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.studio_figure import FigureProduct
from feedbax.jobs import JobService, plan_attempt_key
from feedbax.examples import load_shipped_projects
from feedbax.host import AdmissionItem
from feedbax.persistence.dataset import dataset_member
from feedbax.host.store import Store
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import open_stored_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.validity.project_admission import ProjectValidity
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanService, admit_run_selection, read_settled_project_plan
from feedbax.validity.admission import LONG_RUN_THRESHOLD
from tests.support.checked_runs import requested_train_runs, whole_train_runs, with_run_details
from tests.support.commands import command
from tests.support.saved_project import save_project
from tests.support.finite_train import install_inline_finite_gate
from tests.support.host import ended, INLINE_SOURCE, admit, held_until_released, job_row, inline_job, token, wait_until
from tests.support.inline_host import InlineHost
from tests.support.managed_train_fixture import managed_train_project
from tests.support.project_analyze_plan import _operations
from tests.support.project_history_replay import replay_body
from tests.support.project_report_plan import report_project
from web.e2e.studio.fixtures.report_task_names import report_task_names_project
from tests.support.saved_light_run import TRIALS, saved_light_definition
from tests.support.application_registry import application_registries, new_application_registry_bundle
from tests.support.refusals import placed


def test_saved_figure_and_regenerated_report_take_current_task_names(inline_host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    project = "signal-rename"
    url = f"/api/projects/{project}"
    save_project(ProjectFolderService(tmp_path, application_registries()).root / project, report_task_names_project())
    rollout = {"variant": "default", "step": "rollout", "row": "default"}
    plot = rollout | {"step": "plot"}

    def json_object(response, status=200):
        assert response.status_code == status, response.text
        return response.json()

    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        revision = json_object(client.post(url + "/op/readProject", json={}))["revision"]

        def window():
            result = whole_train_runs(client, project, revision)["window_map"]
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
                job = ended(inline_host, job_id)
                assert job["state"] == "succeeded", job["outcome"]

        def run(name, rows, *, again=False):
            submitted = json_object(client.post(f"{url}/train-runs", json={
                "revision": revision, "token": token(name), "run_keys": rows, "again": again,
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
        source, = original["result"]["drawn_from"]
        rollout_success = SuccessView(store).read_attempt(source).receipt
        result = JobService(inline_host, application_registries()).read_evaluation_result(
            store=store.root, job_id=rollout_success.attempt,
        )
        with result.open(result.outputs) as data:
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
            changed = json_object(client.post(f"{url}/op/readTrialAuthoring", json={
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
        }))["figure"]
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

        # Supply an authentic old dataset header after the usual receipt check.
        # The Plan can diagnose that record without decoding it or reusing it.
        from feedbax import result_accounts

        read_evaluation, read_descriptor = result_accounts.read_evaluation_detail, result_accounts._states_descriptor

        def with_legacy_states(store, success):
            if success.attempt != source:
                return read_evaluation(store, success)
            with monkeypatch.context() as patch:
                patch.setattr(result_accounts, "_states_descriptor", lambda store, states: read_descriptor(store, legacy))
                return read_evaluation(store, success)

        monkeypatch.setattr(result_accounts, "read_evaluation_detail", with_legacy_states)
        result_accounts._store_accounts.cache_clear()
        (shown,) = with_run_details(client, project, whole_train_runs(client, project, revision))["window_map"][
            "evaluations"
        ]
        assert "trials" not in shown["result"]
        # The first show records the failure in the Store, which every later read reports.
        (unreadable,) = window()["evaluations"]
        assert unreadable["status"] == "corrupt"
        assert unreadable["result"] is None and unreadable["can_run"]
        assert "Run Evaluate again" in unreadable["reason"]
        run("rerun-unreadable-rollout", [rollout])
        (new_evaluation,) = window()["evaluations"]
        assert new_evaluation["status"] == "succeeded"
        assert new_evaluation["result"]["job_id"] != source
        assert new_evaluation["request_id"] == unreadable["request_id"]

        # A figure drawn again from inputs made again with the same bytes has the same bytes; the attempts it was drawn
        # from are stated beside it.
        drawn = element()
        run("redraw-plot", [plot], again=True)
        redrawn = element()
        assert redrawn["result"]["job_id"] != drawn["result"]["job_id"]
        assert redrawn["result"]["drawn_from"] == [new_evaluation["result"]["job_id"]]
        assert client.get(redrawn["result"]["products"]["figure"]).content == client.get(
            drawn["result"]["products"]["figure"]
        ).content


def test_a_figure_of_the_earlier_form_reads_out_of_date_and_a_run_redraws_it_and_its_report(
    inline_host, tmp_path, monkeypatch,
):
    """Caught: a figure stored before figures had a media type of their own (when its bytes named the jobs it read)
    reads as current, offers its plot, or is left as it was by Run; or the Report holding it reads as current."""
    from feedbax.contracts import figure_document
    from feedbax.contracts.figure_document import PLOTLY_MEDIA_TYPE
    from feedbax.host import light_worker

    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    project = "earlier-figure"
    url = f"/api/projects/{project}"
    save_project(ProjectFolderService(tmp_path, application_registries()).root / project, report_task_names_project())
    rollout = {"variant": "default", "step": "rollout", "row": "default"}
    rows = [rollout, rollout | {"step": "plot"}, rollout | {"step": "report"}]
    earlier = "application/json"

    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        revision = client.post(url + "/op/readProject", json={}).json()["revision"]

        def window():
            return whole_train_runs(client, project, revision)["window_map"]

        def figure():
            (request,) = next(item for item in window()["analysis_elements"] if item["name"] == "target")["requests"]
            return request

        def report():
            return next(row for row in window()["rows"] if row["key"]["step"] == "report")

        def run(name):
            response = client.post(f"{url}/train-runs", json={"revision": revision, "token": token(name), "run_keys": rows})
            assert response.status_code == 202, response.text
            for item in response.json()["items"]:
                assert ended(inline_host, item["job_id"])["state"] in {"succeeded", "reused"}
            return {item["run_key"]: item["disposition"] for item in response.json()["items"]}

        with monkeypatch.context() as patch:
            patch.setattr(figure_document, "PLOTLY_MEDIA_TYPE", earlier)
            patch.setattr(light_worker, "PLOTLY_MEDIA_TYPE", earlier)
            run("earlier")
        old = figure()
        assert old["status"] == "stale", old
        assert old["result"]["validity"]["reasons"] == [{"kind": "output_form", "role": "figure", "before": earlier, "after": PLOTLY_MEDIA_TYPE}]
        assert "figure" not in old["result"]["products"]
        held = report()
        assert held["status"] == "stale", held
        assert [reason["before"] for reason in held["light"]["result"]["validity"]["reasons"]] == [earlier]

        dispositions = run("redraw")
        assert sorted(dispositions.values()) == ["admitted", "admitted", "reused"], dispositions
        redrawn = figure()
        assert redrawn["status"] == "succeeded" and redrawn["result"]["job_id"] != old["result"]["job_id"]
        FigureProduct.model_validate_json(client.get(redrawn["result"]["products"]["figure"]).content)
        assert report()["status"] == "succeeded"


def test_relabelling_one_member_renames_its_stacked_field_without_changing_results(inline_host, tmp_path, monkeypatch):
    """A relabel must not make results out of date, and saving a result must not change the names in the pickers."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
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
    folders = ProjectFolderService(tmp_path, application_registries())
    save_project(folders.root / "stack", Project.model_validate(definition))
    plot = {"variant": "default", "step": "plot", "row": "default"}
    store = ImmutableArtifactBlobProvider(tmp_path / "stack" / "results")

    def succeeded(job_ids):
        for job_id in job_ids:
            job = ended(inline_host, job_id)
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
            revision = client.post(path + "/op/readProject", json={}).json()["revision"]
            window = whole_train_runs(client, "stack", revision)["window_map"]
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
            revision = client.post(path + "/op/readProject", json={}).json()["revision"]
            response = client.post(f"{path}/op/readAnalyzeAuthoring", json={"revision": revision, "key": plot})
            assert response.status_code == 200, response.text
            catalog = response.json()
            states = catalog["states"]["variables"] | catalog["states"]["coordinates"]
            offered = catalog["figure_inputs"]["states"]["fields"]
            size = "/v1/task/variable/size"
            expected = {
                field: f"{reach_signal['label']} / {hold_signal['label']}",
                size: f"{reach_variables['size']['label']} / {hold_variables['size']['label']}",
                "/v1/task/variable/shared": "Shared pace",
            }
            for fields in (states, offered):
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
        save_project(folders.root / "stack", Project.model_validate(definition))
        catalog_names()
        _, window, relabelled = current()
        assert heading(relabelled).startswith(f"{reach_signal['label']} / {hold_signal['label']}")
        assert {row["status"] for row in (*window["evaluations"], *relabelled.values())} == {"succeeded"}
        assert {name: (item["request_id"], item["result"]["job_id"]) for name, item in relabelled.items()} == {
            name: (item["request_id"], item["result"]["job_id"]) for name, item in before.items()
        }

        assert command(client.app.state, "run", tmp_path / "stack", "plot", "--again")[0] == 0
        started = {job["id"] for job in inline_host.jobs(project=folders.open("stack").snapshot.project_id)} - {item["job_id"] for item in submitted.json()["items"]}
        succeeded(started)
        _, _, rerun = current()
        assert all(rerun[name]["result"]["job_id"] != before[name]["result"]["job_id"] for name in before)
        assert products(rerun) == stored


def test_run_uses_the_exact_checkpoint_a_stopped_train_holds(inline_host, tmp_path, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    jobs = JobService(inline_host, new_application_registry_bundle())
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    service = ProjectPlanService(folders, jobs)
    project = "stopped-train"
    definition = saved_light_definition()
    definition["steps"] = {step: definition["steps"][step] for step in ("train", "baseline")}
    training = definition["steps"]["train"]["base"]["inline"]["training_config"]
    training.update(n_batches=6, checkpoints=[{"every": 2}])
    subject = definition["steps"]["baseline"]["inputs"]["subject"]
    subject["checkpoint"] = "last"
    train = RunKey("default", "train", "default")
    evaluate = RunKey("default", "baseline", "default")

    def save():
        save_project(folders.root / project, Project.model_validate(definition))
        settled = folders.read_plan(project, revision=None)
        assert not settled.plan.diagnostics
        return settled

    settled = save()
    inline_host.policy(compute=1)
    install_inline_finite_gate(monkeypatch, tmp_path, stop_at=3, resume_at=4)
    (producer,) = jobs.admit_plan(folders, settled, run_keys=(train,), token=token("producer")).items
    assert producer.disposition == "admitted"
    wait_until(lambda: (tmp_path / "before-stop").exists())
    jobs.stop([producer.job_id], "checkpoint")
    stopped = wait_until(lambda: (
        row if (row := job_row(inline_host, producer.job_id))["outcome"] is not None else None
    ))
    assert stopped["state"] == "stopped"
    assert stopped["outcome"]["checkpoint"]["completed_updates"] == 3

    subject["checkpoint"] = {"at": 3}
    read = service.read(project, revision=save().revision)
    assert read.history[train].status.value == "stopped"
    (edge,) = read.window_map().edges
    assert edge.from_key.step == train.step and edge.to_key.step == evaluate.step
    assert edge.settled
    (item,) = admit_run_selection(read, (evaluate,), folders, jobs, token=token("exact-checkpoint"), long_run=LONG_RUN_THRESHOLD, named=(evaluate,)).items
    assert item.run_key == plan_attempt_key(evaluate)
    assert item.disposition == "admitted"
    evaluated = wait_until(lambda: (
        row if (row := job_row(inline_host, item.job_id))["outcome"] is not None else None
    ))
    assert evaluated["state"] == "succeeded", evaluated["outcome"]
    launch = inline_host.jobs(job_id=item.job_id, include_launch=True)[0]["launch"]["payload"]
    (member,) = launch["canonical_request"]["held"]["checkpoints"]
    assert member["pointer"] == stopped["outcome"]["checkpoint"]["pointer"]

    training["n_batches"] = 7
    redefined = service.read(project, revision=save().revision)
    assert redefined.settled.plan.row(train).request_id != read.settled.plan.row(train).request_id
    (new_edge,) = redefined.window_map().edges
    assert not new_edge.settled


def test_an_admission_with_every_optional_member_admitted_again_by_its_token_returns_its_first(
    inline_host, tmp_path, monkeypatch,
):
    """Mistake: a machine whose admission ended without a reply admits it again by its token, and the command it
    records the second time differs in a member the first recorded, so the token is refused as another action's."""
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    jobs = JobService(inline_host, new_application_registry_bundle())
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    definition = saved_light_definition()
    definition["steps"]["train"]["base"]["inline"]["training_config"].update(n_batches=2, checkpoints=[{"every": 1}])
    save_project(folders.root / "members", Project.model_validate(definition))
    settled = folders.read_plan("members", revision=None)
    train = RunKey("default", "train", "default")

    def admit():
        return jobs.admit_plan(
            folders, settled, run_keys=(train, RunKey("default", "analyze", "default")), token=token("members"),
            again=(train,), until=2,
        )

    first = admit()
    (record,) = inline_host.submissions(token=token("members"))
    assert {"again", "selected_runs", "until"} <= record["record"]["command"].keys()
    assert admit() == first
    admitted = {item.job_id for item in first.items if item.job_id is not None}
    project = folders.open("members").snapshot.project_id
    assert {row["id"] for row in inline_host.jobs(project=project)} == admitted
    wait_until(lambda: all(job_row(inline_host, job)["outcome"] is not None for job in admitted))


def test_an_invalid_upstream_refuses_only_its_own_branch(inline_host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    folders = ProjectFolderService(tmp_path, application_registries())
    definition = saved_light_definition()
    definition["steps"]["broken-train"] = broken = deepcopy(definition["steps"]["train"])
    broken["base"]["inline"]["trial_documents"]["objective"] = {"document": "broken-objective"}
    definition["documents"]["broken-objective"] = objective = deepcopy(definition["documents"]["objective"])
    objective["payload"]["terms"]["effort"]["weight"] = "undefined_weight + 1"
    definition["steps"]["broken-evaluate"] = broken = deepcopy(definition["steps"]["baseline"])
    broken["inputs"]["subject"]["step"] = "broken-train"
    save_project(folders.root / "reaching", Project.model_validate(definition))
    snapshot = folders.open("reaching").snapshot
    path = "/api/projects/reaching/train-runs"

    def key(step):
        return {"variant": "default", "step": step, "row": "default"}

    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        window = whole_train_runs(client, "reaching", snapshot.revision)["window_map"]
        problems = {placed(problem, "step"): problem["detail"] for problem in window["problems"]}
        assert "undefined_weight" in problems["broken-train"]
        assert {row["key"]["step"]: row["on_run"] for row in window["rows"] if row["key"]["step"].startswith("broken")} == {
            "broken-train": "cannot", "broken-evaluate": "cannot",
        }

        def run(*steps):
            response = client.post(path, json={
                "revision": snapshot.revision, "token": token("-".join(steps)), "run_keys": [key(step) for step in steps],
                "confirmed": [key("broken-train"), key("train")],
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
        assert not inline_host.jobs(project=snapshot.project_id)

        inline_host.policy(compute=1)
        release = tmp_path / "release-gate"
        gate = inline_job("gate", held_until_released(release))
        admit(inline_host, token("hold-compute"), gate)
        wait_until(lambda: job_row(inline_host, gate.id, "running"))
        admitted = [gate.id]
        try:
            mixed = run("broken-evaluate", "baseline")
            admitted += [item["job_id"] for item in mixed[2:] if item["job_id"]]
            assert mixed[:2] == broken
            assert [item["run_key"] for item in mixed[2:]] == [
                plan_attempt_key(RunKey(**key(step))) for step in ("train", "baseline")
            ]
            assert [item["disposition"] for item in mixed[2:]] == ["admitted", "admitted"]
            assert {job["id"] for job in inline_host.jobs(project=snapshot.project_id)} == {item["job_id"] for item in mixed[2:]}
        finally:
            inline_host.stop(admitted, "force")
            release.touch()


def test_authored_train_from_another_folder_joins_the_shared_store_attempt(inline_host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    inline_host.policy(compute=1)
    folders = ProjectFolderService(tmp_path, application_registries())
    project = Project.model_validate(saved_light_definition())
    save_project(folders.root / "first", project)
    save_project(folders.root / "second", project)
    store = tmp_path / "first" / "results"
    store.mkdir()
    (tmp_path / "second" / "results").symlink_to(store, target_is_directory=True)
    first = folders.open("first").snapshot
    second = folders.open("second").snapshot
    assert first.project_id != second.project_id

    release = tmp_path / "release-gate"
    gate = inline_job("gate", held_until_released(release))
    admit(inline_host, token("shared-store-gate"), gate)
    wait_until(lambda: job_row(inline_host, gate.id, "running"))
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
            assert job_row(inline_host, admitted["job_id"], "queued")

            attached = run("second", second)
            assert (attached["disposition"], attached["job_id"]) == ("attached", admitted["job_id"])
            assert [
                row["id"]
                for row in inline_host.jobs(request=job_row(inline_host, admitted["job_id"])["request"])
                if Path(row["data"]["manifest_root"]).resolve() == store.resolve()
            ] == [admitted["job_id"]]
    finally:
        inline_host.stop(jobs, "force")
        release.touch()


def test_running_train_is_joined_and_a_failed_chain_can_be_retried(inline_host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    folders = ProjectFolderService(tmp_path, application_registries())
    save_project(folders.root / "reaching", Project.model_validate(saved_light_definition()))
    revision = folders.open("reaching").snapshot.revision
    path = "/api/projects/reaching/train-runs"
    release = tmp_path / "fail-train"

    def key(step):
        return {"variant": "default", "step": step, "row": "default"}

    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        def plan():
            return {row["key"]["step"]: row for row in whole_train_runs(client, "reaching", revision)["window_map"]["rows"]}

        def run(name, step, *, confirmed=()):
            response = client.post(path, json={
                "revision": revision, "token": token(name), "run_keys": [key(step)],
                "confirmed": [key(train) for train in confirmed],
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
                wait_until(lambda: job_row(inline_host, train["job_id"], "running"))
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

        wait_until(lambda: job_row(inline_host, train["job_id"], "failed"))
        wait_until(lambda: job_row(inline_host, evaluate["job_id"], "blocked"))
        rows = plan()
        assert (rows["train"]["status"], rows["train"]["on_run"]) == ("failed", "submit")
        assert (rows["baseline"]["status"], rows["baseline"]["on_run"]) == ("blocked", "submit")
        retry = run("retry-evaluate", "baseline", confirmed=("train",))
        assert [item["disposition"] for item in retry] == ["admitted", "admitted"]
        assert {item["job_id"] for item in retry}.isdisjoint({train["job_id"], evaluate["job_id"]})
        for item in retry:
            job = ended(inline_host, item["job_id"])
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
def test_a_late_host_refusal_prunes_only_descendants(inline_host, tmp_path, monkeypatch, edge, target, cut, downstream):
    definition = saved_light_definition()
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
    folders = ProjectFolderService(tmp_path / "projects", registry)
    save_project(folders.root / "late-admission", Project.model_validate(definition))
    reviewed = folders.read_plan("late-admission", revision=None)
    assert not reviewed.plan.diagnostics, reviewed.plan.diagnostics
    jobs = JobService(inline_host, registry)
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
                        launch["payload"]["demanded"] = [1]
                    else:
                        launch["env"]["TEST_LATE_BINDING"] = edge
                seeds.append(asdict(AdmissionItem(seeded["id"])) | {"job": seeded})
                return seeded["id"]

            seed(by_name[name(cut)])
            inserted = store.admit("seed-live", seeds, {"target": record["target"]})
            assert [item["disposition"] for item in inserted["items"]] == ["admitted"] * len(seeds), inserted

            for item in raw:
                # The production snapshot predates this Store's events. The only new matching rows are live.
                item["checked_through"] = {"instance": store.instance, "position": 0}
            result = store.admit(token, raw, record)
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

        monkeypatch.setattr(inline_host, "admit", admit_after_live_binding)
        ran = (run(target), run("independent"))
        submitted = admit_run_selection(read, ran, folders, jobs, token=token(edge), long_run=LONG_RUN_THRESHOLD, named=ran, confirmed=(run("train"),))
        (independent,) = [item for item in submitted.items if item.run_key == name("independent")]
        assert independent.disposition == "admitted"


def test_saved_operation_products_can_be_read_without_a_figure(inline_host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    definition = report_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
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
    folders = ProjectFolderService(tmp_path, application_registries())
    save_project(folders.root / "datasets", Project.model_validate(definition))

    def expect(response, status=200):
        assert response.status_code == status, response.text
        return response.json()

    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        def projection():
            revision = expect(client.post(path + "/op/readProject", json={}))["revision"]
            window = whole_train_runs(client, "datasets", revision)["window_map"]
            assert not window["problems"], window["problems"]
            assert all(element["kind"] == "analyze" for element in window["analysis_elements"])
            return revision, {element["name"]: element["requests"][0] for element in window["analysis_elements"]}

        revision, _ = projection()
        submission = expect(client.post(f"{path}/train-runs", json={
            "revision": revision, "token": token("operation-datasets"),
            "run_keys": [{"variant": "default", "step": step, "row": "default"} for step in ("baseline", "analyze")],
        }), 202)
        for item in submission["items"]:
            job = ended(inline_host, item["job_id"])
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
        absent = expect(client.get(f"{url}/values", params={"field": "absent"}), 422)
        assert [refusal["code"] for refusal in absent["refusals"]] == ["dataset_field_missing"]
        assert set(expect(client.get(f"{url}/values", params={"field": "mean", "limit": 257}), 500)) == {"defect"}

        analysis["operations"]["summarize"]["params"]["bounds_scale"] = 2.0
        save_project(folders.root / "datasets", Project.model_validate(definition))
        _, revised = projection()
        previous = revised["summarize"]["previous"]
        assert revised["summarize"]["status"] == "stale"
        assert previous["job_id"] == summary["job_id"]
        assert expect(client.get(previous["products"]["summary"])) == descriptor


def test_saved_light_chain_starts_once_reuses_exact_receipts_and_moves_with_its_store(inline_host, tmp_path, monkeypatch):
    """One Train → Evaluate → Analyze → Report chain, from confirmation through reuse, edits and a moved Store."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    inline_host.policy(compute=1, light=1)
    projects = tmp_path / "projects"
    project = "reaching"
    folder = str(projects / project)
    definition = saved_light_definition()
    model_key = definition["steps"]["train"]["base"]["inline"]["trial_documents"]["model"]["document"]
    definition["documents"][model_key]["payload"]["interior"]["components"]["plant"]["label"] = "Point mass"
    folders = ProjectFolderService(projects, application_registries())
    save_project(folders.root / project, Project.model_validate(definition))
    project_id = folders.open(project).snapshot.project_id
    path = f"/api/projects/{project}"
    runs = f"{path}/train-runs"

    def key(step):
        return {"variant": "default", "step": step, "row": "default"}

    def expect(response, code=200):
        assert response.status_code == code, response.text
        return response

    def terminal(count):
        def settled():
            jobs = inline_host.jobs(project=project_id)
            return jobs if len(jobs) == count and all(job["outcome"] is not None for job in jobs) else None

        jobs = wait_until(settled)
        assert all(job["state"] == "succeeded" for job in jobs), {
            job["request"]: job["outcome"] for job in jobs if job["state"] != "succeeded"
        }
        return jobs

    def cli_json(*arguments, code=0):
        exit_code, out, err = command(client.app.state, "run", folder, *arguments, "--json")
        assert exit_code == code
        if code:
            assert out == ""
            (line,) = err.splitlines()
            return json.loads(line)
        assert not err
        return json.loads(out)["items"]

    with TestClient(create_app(projects_dir=projects, automatic_run="off")) as client:
        def revision():
            return expect(client.post(path + "/op/readProject", json={})).json()["revision"]

        def window(rev):
            return whole_train_runs(client, project, rev)["window_map"]

        def projection(rev):
            current = window(rev)
            elements = {element["name"]: request for element in current["analysis_elements"]
                        for request in element["requests"]}
            (report,) = (row for row in current["rows"] if row["key"]["step"] == "report")
            return elements, report

        def assert_actions(current, items):
            actions = {row["key"]["step"]: row["on_run"] for row in current["rows"]}
            status_actions = {"not_run": "submit", "waiting": "submit", "stale": "submit", "succeeded": "settled"}
            elements = {(element["key"]["step"], element["name"]): status_actions[request["status"]]
                        for element in current["analysis_elements"] for request in element["requests"]}
            expected = {}
            for request in current["requests"]:
                run = RunKey(**request["key"])
                name = request.get("element")
                element = run if name is None else ElementKey(run, name, request.get("member"))
                action = actions[run.step] if name is None else elements[run.step, name]
                expected[plan_attempt_key(element)] = {"submit": "admitted", "settled": "reused"}[action]
            assert {item["run_key"]: item["disposition"] for item in items} == expected

        rev = revision()
        cold = window(rev)
        assert {row["on_run"] for row in cold["rows"]} == {"submit"}
        body = {"revision": rev, "token": token("run-report"), "run_keys": [key("report")]}
        refused = expect(client.post(runs, json=body), 422)
        assert refused.json() == {"refusals": [{
            "code": "runs_unconfirmed", "at": {"path": "/runs"}, "runs": [key("train")], "reasons": [{"cause": "train"}],
        }]}
        assert cli_json("analyze", code=2) == refused.json()["refusals"][0]
        assert not inline_host.jobs(project=project_id)
        assert not (projects / project / "results").exists()

        started = cli_json("report", "--start-long")
        assert [item["disposition"] for item in started] == ["admitted"] * 6, started
        assert_actions(cold, started)
        jobs = terminal(6)
        by_id = {job["id"]: job for job in jobs}
        request_ids = [by_id[item["job_id"]]["request"] for item in started]
        assert [request.partition(":")[0] for request in request_ids] == [
            "train", "evaluate", "analyze", "analyze", "render", "report",
        ]
        by_kind = {job["request"].partition(":")[0]: job for job in jobs}
        light = [job for job in jobs if job["slot"] == "light"]
        assert len(light) == 4
        assert all(job["delivery"] == 1 for job in light)
        activity = expect(client.get("/api/jobs", params={"project": project_id})).json()
        assert {job["kind"] for job in activity["jobs"]} == {
            "train", "evaluate", "analyze", "render", "report",
        }
        catalog = expect(client.post(f"{path}/op/readAnalyzeAuthoring", json={"revision": rev, "key": key("analyze")})).json()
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
            (items,) = by_member(retained.inputs[role]).values()
            assert all(
                item.selection.receipt
                == ContentObjectRef.model_validate(by_id[edge["job_id"]]["outcome"]["store_success"])
                for item in items
            )
            assert edge["satisfied"]

        settled = window(rev)
        assert {entry["request_id"] for entry in settled["requests"]} == set(request_ids)
        assert {(row["status"], row["on_run"]) for row in settled["rows"]} == {("succeeded", "settled")}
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
        unpublished = expect(client.get(report_url.replace("report.html", "not-published.json")), 422).json()
        assert [refusal["code"] for refusal in unpublished["refusals"]] == ["job_missing"]

        reused = expect(client.post(runs, json={**body, "token": token("report-current")}), 202).json()["items"]
        assert [item["disposition"] for item in reused] == ["reused"] * 6
        assert_actions(settled, reused)
        assert {job["id"] for job in inline_host.jobs(project=project_id)} == set(by_id)
        assert projection(rev) == (elements, report)

        # A window's reads keep the request's check here and the address's at the edit, which the undone edit joins.
        requested_train_runs(client, project_id, rev)
        definition["documents"]["velocity-analysis"]["payload"]["operations"]["summarize"]["params"]["bounds_scale"] = 2.0
        save_project(folders.root / project, Project.model_validate(definition))
        edited = revision()
        edited_window = window(edited)
        assert {row["key"]["step"]: row["on_run"] for row in edited_window["rows"]} == {
            "train": "settled", "baseline": "settled", "analyze": "submit", "report": "submit",
        }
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
        code, out, _ = command(client.app.state, "status", folder)
        assert code == 0 and "bounds_scale" in out

        params = analysis["operations"]["summarize"]["params"]
        del params["bounds_scale"]
        train_label = definition["steps"]["train"]["label"]
        requested_train_runs(client, project_id, edited)
        definition["steps"]["train"]["label"] = f"{train_label} again"
        save_project(folders.root / project, Project.model_validate(definition))
        undone = requested_train_runs(client, project_id, revision())["window_map"]
        shown = {element["name"]: request for element in undone["analysis_elements"] for request in element["requests"]}
        (shown["report"],) = (row["light"] for row in undone["rows"] if row["key"]["step"] == "report")
        for name, first in {**elements, "report": report["light"]}.items():
            assert shown[name]["result"]["job_id"] == first["result"]["job_id"]
            assert shown[name].get("previous") is None, f"{name} names its result as its own previous one"
        definition["steps"]["train"]["label"] = train_label
        params["bounds_scale"] = 2.0
        save_project(folders.root / project, Project.model_validate(definition))
        assert revision() == edited

        rerun = expect(client.post(runs, json={**body, "revision": edited, "token": token("report-edited")}), 202)
        rerun = rerun.json()["items"]
        assert [item["disposition"] for item in rerun] == ["reused"] * 3 + ["admitted"] * 3, rerun
        assert_actions(edited_window, rerun)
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

        named = cli_json("analyze", "--again")
        assert [item["disposition"] for item in named] == ["reused"] * 2 + ["admitted"] * 3, named
        assert {item["job_id"] for item in named[2:]}.isdisjoint(rerun_jobs)
        rerun_jobs = {job["id"]: job for job in terminal(12)}

        step_subject = definition["steps"]["baseline"]["inputs"]["subject"]
        definition["steps"]["baseline"]["inputs"]["subject"] = {"run": by_kind["train"]["request"]}
        save_project(folders.root / project, Project.model_validate(definition))
        code, out, _ = command(client.app.state, "run", folder)
        assert code == 0 and out.count(" reused ") == 6
        assert {job["id"] for job in inline_host.jobs(project=project_id)} == set(rerun_jobs)

        code, out, _ = command(client.app.state, "run", folder, "train", "--again")
        assert code == 0 and " admitted " in out
        (new_train,) = [job for job in terminal(13) if job["id"] not in rerun_jobs]
        assert new_train["request"] == by_kind["train"]["request"]
        assert command(client.app.state, "run", folder, "baseline", "--again")[0] == 0
        (new_evaluate,) = [
            job for job in terminal(14)
            if job["request"] == by_kind["evaluate"]["request"] and job["id"] not in rerun_jobs
        ]
        assert not new_evaluate["edges"]
        ref = ContentObjectRef.model_validate(new_evaluate["outcome"]["store_success"])
        retained = SuccessView(ImmutableArtifactBlobProvider(root)).read_receipt(ref)
        subject = retained.inputs["subject"][0].evaluation_subject
        assert subject.terminal_receipt.model_dump(mode="json") == new_train["outcome"]["store_success"]
        definition["steps"]["baseline"]["inputs"]["subject"] = step_subject
        save_project(folders.root / project, Project.model_validate(definition))

    store_id = ImmutableArtifactBlobProvider(root).store_id.encode()
    forbidden = (str(root).encode(), project_id.encode())
    leaks = []
    for file in root.rglob("*"):
        if file.is_file():
            data = file.read_bytes()
            disallowed = forbidden if file == root / "store.json" else (*forbidden, store_id)
            if any(value in data for value in disallowed):
                leaks.append(file.relative_to(root))
    assert not leaks, leaks
    for job in inline_host.jobs(project=project_id):
        if completion := (job.get("outcome") or {}).get("completion"):
            assert all(value not in json.dumps(completion).encode() for value in forbidden), job["id"]

    copy = tmp_path / "other-folders" / project
    shutil.copytree(projects / project, copy, ignore=shutil.ignore_patterns("results"))
    moved = copy / "results"
    root.rename(moved)
    host_b = tmp_path / "reader"
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host_b))
    with TestClient(create_app(projects_dir=copy.parent, automatic_run="off")) as client, ExitStack() as served:
        moved_revision = expect(client.post(path + "/op/readProject", json={})).json()["revision"]
        moved_rows = whole_train_runs(client, project, moved_revision)["window_map"]["rows"]
        assert {row["key"]["step"]: row["status"] for row in moved_rows} == {
            "train": "succeeded", "baseline": "succeeded", "analyze": "succeeded", "report": "succeeded",
        }
        assert not host_b.exists()
        served.callback(InlineHost(host_b).stop)
        response = expect(client.post(runs, json={
            **body, "revision": moved_revision, "token": token("shared-store"),
        }), 202)
        assert [item["disposition"] for item in response.json()["items"]] == ["reused"] * 6
        new_host = client.app.state.job_service.host
        assert new_host.jobs() == []

        definition["steps"]["baseline"]["base"]["inline"]["params"]["seed"] += 1
        moved_folders = client.app.state.project_folders
        save_project(moved_folders.root / project, Project.model_validate(definition))
        response = expect(client.post(runs, json={
            "revision": expect(client.post(path + "/op/readProject", json={})).json()["revision"], "token": token("evaluate-moved-store"),
            "run_keys": [key("baseline")],
        }), 202)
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

    assert ImmutableArtifactBlobProvider(root).store_id.encode() != store_id
    with pytest.raises(Refused) as error:
        inline_host.checkpoint_for_export(
            job_id=by_kind["train"]["id"], project=project_id, manifest_root=str(root),
            update=by_kind["train"]["progress"]["completed"],
        )
    assert error.value.refusals[0].code == "checkpoint_unreadable"


def test_model_edit_retains_exact_saved_attempts_and_waits_on_the_train(inline_host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    inline_host.policy(compute=1, light=1)
    projects = tmp_path / "projects"
    folders = ProjectFolderService(projects, application_registries())
    definition = saved_light_definition()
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
    save_project(folders.root / "reaching", Project.model_validate(definition))
    project_id = folders.open("reaching").snapshot.project_id
    path = "/api/projects/reaching"

    def key(step):
        return {"variant": "default", "step": step, "row": "default"}

    def expect(response, code=200):
        assert response.status_code == code, response.text
        return response.json()

    with TestClient(create_app(projects_dir=projects, quick_duration=timedelta(minutes=5))) as client:
        def plan(revision):
            return with_run_details(client, "reaching", whole_train_runs(client, "reaching", revision))

        def step_trials(revision, step):
            return expect(client.get(f"{path}/step-trials", params={
                "revision": revision, **key(step),
            }))

        def replay(revision, job_id, step, code=200):
            def refuse_project_wide_read(**_):
                pytest.fail("Replaying one saved attempt should not join the project's full job history.")

            with monkeypatch.context() as patch:
                patch.setattr(client.app.state.job_service, "read_plan_attempts", refuse_project_wide_read)
                return expect(client.post(f"{path}/evaluate-replay", json={
                    "revision": revision, "job_id": job_id, "key": key(step), "show": {"kind": "trial", "id": TRIALS[0]},
                }), code)

        original_snapshot = expect(client.post(path + "/op/readProject", json={}))
        model_address = {"composites": [], "element": {
            "kind": "field", "parent": {"kind": "component", "id": "plant"}, "path": ["fields", "mass"],
        }}
        edited = expect(client.post(f"{path}/op/editModel", json={
            "revision": original_snapshot["revision"],
            "presentation_revision": original_snapshot["presentation_revision"],
            "document": "point-mass", "command": {"operation": {
                "op": "set_field", "address": model_address, "value": 2.5,
            }},
        }))
        assert edited["result"]["status"] == "applied", edited
        revision = expect(client.post(path + "/op/readProject", json={}))["revision"]
        release = tmp_path / "release"
        gate = inline_job("gate", held_until_released(release), project=project_id)
        admit(inline_host, token("gate"), gate)
        wait_until(lambda: job_row(inline_host, gate.id, "running"))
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
            observed = [job for job in inline_host.jobs(project=project_id) if job["id"] in jobs]
            return observed if len(observed) == len(jobs) and all(job["outcome"] is not None for job in observed) else None

        assert all(job["state"] == "succeeded" for job in wait_until(finished))
        before = plan(revision)
        baseline = next(row for row in before["window_map"]["evaluations"] if row["key"]["step"] == "baseline")
        (saved_trials,) = step_trials(revision, "baseline")["recorded"]
        assert baseline["result"]["trials"] == len(saved_trials)
        assert [trial["id"] for trial in saved_trials] == TRIALS
        assert [trial["name"] for trial in saved_trials] == ["Trial 1", "Trial 2"]
        replayed = replay(revision, evaluate["job_id"], "baseline")
        figure = next(
            request["result"] for element in before["window_map"]["analysis_elements"]
            if element["name"] == "profile" for request in element["requests"]
        )

        original_figure = client.get(figure["products"]["figure"])
        assert original_figure.status_code == 200
        rename = expect(client.post(f"{path}/op/readTrialAuthoring", json={
            "revision": revision, "run": key("train"), "change": {"kind": "structure", "changes": [{
                "op": "rename", "member": "signal", "id": "target_pos", "name": "Aim",
            }]},
        }))
        expect(client.patch(path, json={"revision": revision, "files": rename["files"]}))
        snapshot = expect(client.post(path + "/op/readProject", json={}))
        revision = snapshot["revision"]
        renamed = plan(revision)
        assert renamed["rows"][0]["status"] == "succeeded"
        assert renamed["rows"][0]["result"]["job_id"] == train["job_id"]
        assert all(row["can_run"] for row in renamed["window_map"]["evaluations"])
        catalog = expect(client.post(f"{path}/op/readAnalyzeAuthoring", json={"revision": revision, "key": key("analyze")}))
        assert {"value": "/v1/task/output/target_pos", "label": "Aim"} in [
            choice for settings in catalog["choices"].values() for setting in settings.values()
            for choice in setting.get("choices", ())
        ]
        projection = expect(client.post(f"{path}/op/readModelProjection", json={
            "revision": revision, "document": "point-mass", "run": key("train"),
        }))
        (binding,) = (row for row in projection["task_inputs"] if row["signal_id"] == "target_pos")
        assert binding["element"]["end"]["port"] == "target_pos"
        assert next(row["label"] for row in projection["task_signals"] if row["id"] == "target_pos") == "Aim"
        jobs_before_undo = {job["id"] for job in inline_host.jobs(project=project_id)}
        expect(client.post(f"{path}/op/replayProject", json=replay_body(
            client, snapshot, original_snapshot, ("document", "point-mass"), url=path,
        )))
        undone = expect(client.post(path + "/op/readProject", json={}))
        changed = undone["revision"]
        assert changed != revision
        after = plan(changed)
        assert {job["id"] for job in inline_host.jobs(project=project_id)} == jobs_before_undo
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
        assert [refusal["code"] for refusal in replay(changed, evaluate["job_id"], "analyze", code=422)["refusals"]] == [
            "job_missing",
        ]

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
            return ReceiptValidity(
                receipt=published.ref, state="stale",
                reasons=(FileDifference(
                    kind="file", path=SourcePath(scope="project", path="train.py"),
                    before="a" * 64, after="b" * 64,
                ),),
            )

        monkeypatch.setattr(ProjectValidity, "inspect", inspect_with_changed_train_source)
        expect(client.post(f"{path}/op/replayProject", json=replay_body(
            client, undone, snapshot, ("document", "point-mass"), url=path,
        )))
        restored_revision = expect(client.post(path + "/op/readProject", json={}))["revision"]
        assert restored_revision == revision
        restored = plan(restored_revision)
        assert {job["id"] for job in inline_host.jobs(project=project_id)} == jobs_before_undo
        (restored_train,) = restored["rows"]
        assert restored_train["status"] == "stale"
        assert restored_train["result"]["job_id"] == train["job_id"]
        for row in restored["window_map"]["evaluations"]:
            assert row["result"]["job_id"] == evaluate["job_id"]
            assert replay(restored_revision, evaluate["job_id"], row["key"]["step"]) == replayed


def test_kicks_with_different_set_signals_finish_one_analysis_and_report(inline_host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    inline_host.policy(compute=1, light=1)
    project = load_shipped_projects()["point-mass-set-campaign"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    del project["steps"]["kick-analysis"]["inputs"]["states"]["where"]
    save_project(tmp_path / "campaign", Project.model_validate(project))

    path = "/api/projects/campaign"
    with TestClient(create_app(projects_dir=tmp_path)) as client:
        revision = client.post(path + "/op/readProject", json={}).json()["revision"]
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
            rows = inline_host.jobs(project=review.project_id)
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


def test_saved_paired_evaluate_rows_make_one_figure_and_report(inline_host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    inline_host.policy(compute=1, light=1)
    projects = tmp_path / "projects"
    project = "paired"
    path = f"/api/projects/{project}"
    definition = saved_light_definition(paired=True)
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
        for run in compile_project(upstream, application_registries()).runs if run.key.step == "conditions"
    }
    order = tuple(rows)
    selected = [{"id": key, "label": mass_values[key]["label"]} for key in order]
    steps["analyze"]["inputs"]["states"] = {"step": "conditions", "where": {"clauses": [{"mass": selected}]}}
    del steps["baseline"]

    bundle = application_registries()
    folders = ProjectFolderService(projects, bundle)
    save_project(folders.root / project, Project.model_validate(definition))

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
        revision = client.post(path + "/op/readProject", json={}).json()["revision"]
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
            jobs = inline_host.jobs(project=review.project_id)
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
    assert list(by_member(aligned.inputs["states"])) == members
    assert [items[0].selection.receipt for items in by_member(aligned.inputs["states"]).values()] == [
        ref for ref, _ in evaluations
    ]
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
    reader = JobService(inline_host, application_registries())
    for _, receipt in evaluations:
        result = reader.read_evaluation_result(store=store.root, job_id=receipt.attempt)
        with result.open(result.outputs) as data:
            hand = "/v1/model/state/plant/effector~1position"
            producer = next(run for run in plan.runs if run.request_id == receipt.request.id)
            declared = producer.dataset_port.variables[hand]
            assert declared.model_copy(update={"dtype": None}) == data.descriptor.variables[hand]
            assert declared.dtype == data.field_dtype(hand)
            assert declared.dims == ("checkpoint", "condition", "trial", "state_time", "xy")
            conditions.extend(data.data("condition").tolist())
            assert data.data("trial").tolist() == TRIALS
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
            assert summary.step_names["source", data.data("source").item()].key == "conditions"
            assert data.data("condition").tolist() == [[condition] for condition in conditions]
            np.testing.assert_array_equal(data.data("state_time"), times[0])
            assert {name: data.data(name).tolist() for name in varied} == varied
    with open_stored_dataset(store, dataset_member(summarized.products["summary"][0])) as data:
        mean = np.asarray(data.data("mean")).copy()
        assert np.all(data.data("count") == len(TRIALS))
    assert mean.shape == (2, 1, 1, len(times[0]))
    assert not np.allclose(mean[0], mean[1])

    def array(values):
        if isinstance(values, dict):
            return np.frombuffer(b64decode(values["bdata"]), dtype=values["dtype"])
        return np.asarray(values)

    with TestClient(create_app(projects_dir=projects)) as reopened:
        window = whole_train_runs(reopened, project, revision)["window_map"]
        assert [edge["from_key"] for edge in window["edges"] if edge["to_key"] == address("analyze")] == [
            address("conditions", rows[key]) for key in order
        ]
        response = reopened.post(f"{path}/op/readAnalyzeAuthoring", json={"revision": revision, "key": address("analyze")})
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
        assert by_trial["result"]["drawn_from"] == [by_request[request]["id"] for request in evaluation_ids]
        assert [trace.meta.model_dump() for trace in product.data] == [
            {"layer": "trial-speed", "group": {"member": member, "condition": condition, "trial": trial}}
            for member, condition in zip(members, conditions, strict=True) for trial in TRIALS
        ]
        averaged = reopened.post(f"{path}/figures/mean", json={
            "revision": revision, "job_id": by_trial["result"]["job_id"], "mean": {"by": [], "align": "move"},
        })
        assert averaged.status_code == 200, averaged.text
        averaged_figure = averaged.json()["figure"]
        assert averaged_figure["layout"]["meta"]["panels"]["speed"]["time"] == {"zero_epoch": "move"}
        for member, condition in zip(members, conditions, strict=True):
            originals = [trace.y for trace in product.data if trace.meta.group["condition"] == condition]
            band = [
                trace for trace in averaged_figure["data"]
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


def test_a_states_input_without_a_row_reads_every_saved_run_of_its_step(inline_host, tmp_path, monkeypatch):
    """A hand-written `states: {step: conditions}` is authored over both saved mass rows, not refused as empty."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    inline_host.policy(compute=1, light=1)
    projects = tmp_path / "projects"
    definition = saved_light_definition(paired=True)
    definition["steps"]["analyze"]["inputs"]["states"] = {"step": "conditions"}
    del definition["steps"]["baseline"]
    folders = ProjectFolderService(projects, application_registries(operations=_operations()))
    save_project(folders.root / "rowless", Project.model_validate(definition))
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
            jobs if len(jobs := inline_host.jobs(project=review.project_id)) == 3 and all(job["outcome"] for job in jobs)
            else None
        ))
        assert all(job["state"] == "succeeded" for job in jobs), [job["outcome"] for job in jobs]
        response = client.post("/api/projects/rowless/op/readAnalyzeAuthoring", json={
            "revision": review.revision, "key": {"variant": "default", "step": "analyze", "row": "default"},
        })
    assert response.status_code == 200, response.text
    assert "/v1/model/state/plant/effector~1velocity" in response.json()["states"]["variables"]
