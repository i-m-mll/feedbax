"""Saved replay response budgets and semantic checks on the shipped reaching example."""

import json
from pathlib import Path
from statistics import median
from time import perf_counter

from fastapi.testclient import TestClient
import pytest

from feedbax.contracts.project import Project
from feedbax.contracts.trial_record import TrialRecord
from feedbax.execution.trial_record import shared_trial_records
from feedbax.examples import load_shipped_projects
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.host import job_row, token, wait_until
from tests.support.trial_replay import trial_rows
from tests.test_canonical_evaluate_admission import _save_project


@pytest.fixture
def host(inline_host):
    return inline_host


@pytest.fixture(params=["simple-reaches"])
def shipped_replay(host, tmp_path, monkeypatch, request):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    host.policy(compute=1, light=1)
    definition = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    definition["steps"] = {
        "train": definition["steps"][request.param],
        "rollout": {
            "label": "Replay",
            "kind": "evaluate",
            "base": {"inline": {"evaluation_type": "feedbax.rollout", "params": {
                "seed": 17, "trial_policy": "paired", "trial_set": {"kind": "every_condition"},
            }}},
            "inputs": {"subject": {"step": "train", "checkpoint": "last"}},
        },
    }
    project = "replay-reaching"
    _save_project(ProjectFolderService(tmp_path), project, Project.model_validate(definition))
    url = f"/api/projects/{project}"
    key = {"variant": "default", "step": "rollout", "row": "default"}

    def require(response, code=200):
        assert response.status_code == code, response.text
        return response.json()

    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        revision = require(client.get(url))["revision"]
        start = require(client.post(f"{url}/train-runs", json={
            "revision": revision, "token": token(project),
            "run_keys": [key | {"step": "train"}, key],
        }), 202)
        assert [item["disposition"] for item in start["items"]] == ["admitted", "admitted"]

        def finished():
            rows = [job_row(host, item["job_id"]) for item in start["items"]]
            return rows if all(row is not None and row["outcome"] is not None for row in rows) else None

        rows = wait_until(finished)
        assert all(row["state"] == "succeeded" for row in rows), [row["outcome"] for row in rows]
        return_path = f"{url}/evaluate-replay"
        body = {"revision": revision, "key": key, "job_id": rows[1]["id"]}
        yield client, return_path, body, request.param


def _read(client, path, body, **selection):
    started = perf_counter()
    response = client.post(path, json=body | selection)
    elapsed_ms = (perf_counter() - started) * 1000
    assert response.status_code == 200, response.text
    return response, elapsed_ms


def test_shared_trial_records_follow_the_common_leaves_fixture():
    fixture = Path(__file__).parent / "fixtures" / "trial_replay_records.json"
    for case in json.loads(fixture.read_bytes())["cases"]:
        records = [TrialRecord.model_validate(row) for row in case["records"]]
        wire = shared_trial_records(records)
        assert wire.model_dump(mode="json") == case["wire"]


def test_shipped_replay_response_budgets(shipped_replay, record_property):
    client, path, body, step = shipped_replay
    draws = {}
    measured = {}
    for mode, show, budget in (
        ("all", {"kind": "trials"}, 950_000),
        ("mean", {"kind": "mean"}, 700_000),
    ):
        _read(client, path, body, show=show)
        samples = [_read(client, path, body, show=show) for _ in range(5)]
        response = samples[0][0]
        size = len(response.content)
        elapsed = median(value for _, value in samples)
        record_property(f"{mode}_bytes", size)
        record_property(f"{mode}_warm_median_ms", elapsed)
        print(f"{step} {mode}: {size} bytes, {elapsed:.2f} ms median warm wall time")
        measured[mode] = size, budget
        draws[mode] = response.json()

    all_trials, mean = draws["all"], draws["mean"]
    records = trial_rows(all_trials["drawn"])
    assert len(records) == 28
    assert all("observations" not in record for record in records)
    assert set(mean["drawn"]) == {"kind", "mean"}
    assert mean["drawn"]["kind"] == "mean"
    assert "mean" not in mean
    grouped = mean["drawn"]["mean"]["conditions"]
    assert {trial for condition in grouped for trial in condition["trials"]} == {row["id"] for row in records}
    assert mean["mean_options"] == all_trials["mean_options"]
    assert mean["state_time"] == all_trials["state_time"]
    assert mean["receipt"] == all_trials["receipt"]

    for trial in (records[0], records[-1]):
        response, _ = _read(client, path, body, show={"kind": "trial", "id": trial["id"]})
        assert trial_rows(response.json()["drawn"]) == [trial]
    response, _ = _read(client, path, body, show={"kind": "aggregate"})
    assert response.json()["drawn"]["kind"] == "aggregate"
    if step == "simple-reaches":
        assert all(size <= budget for size, budget in measured.values()), measured
