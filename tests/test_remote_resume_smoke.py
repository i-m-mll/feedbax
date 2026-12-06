"""The remote resume smoke's bounds and procedure, without renting anything."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from feedbax.contracts.project import Project
from feedbax.web.app import create_app
from scripts.remote_resume_smoke import (
    DEFAULT_INTERVAL, DEFAULT_UPDATES, Bounds, Studio, parameter_difference, read_checkpoints, resume_checks, subject_project, write_project,
)

INTERVAL = DEFAULT_INTERVAL
CUT = 2 * INTERVAL


def _train(control: dict, updates: int, continuation: dict | None = None) -> dict:
    step = deepcopy(control)
    step["base"]["inline"]["training_config"]["n_batches"] = updates
    if continuation is not None:
        step["base"]["inline"]["checkpoint_initialization"] = {
            "mode": "continue_from", "source_completed_updates": CUT, "rng": "carry", **continuation,
        }
        step["inputs"] = {"checkpoint": {"step": "prefix", "checkpoint": "last"}}
    return step


def _discrimination_project(updates: int) -> Project:
    """The default subject cut short after ``CUT + INTERVAL`` updates, its first ``CUT`` updates, and continuations
    from those that are exact, reset the optimizer, or restart the schedule, and the first ``INTERVAL`` updates
    again from the initial state."""
    raw = subject_project(updates=updates, interval=INTERVAL).model_dump(mode="json", by_alias=True, exclude_unset=True)
    control = raw["steps"].pop("train")
    raw["steps"] = {
        "control": _train(control, CUT + INTERVAL),
        "prefix": _train(control, CUT),
        "exact": _train(control, INTERVAL, {"state": "preserve", "schedule": "continue"}),
        "optimizer-reset": _train(control, INTERVAL, {"state": "reset", "schedule": "continue"}),
        "schedule-restart": _train(control, INTERVAL, {"state": "preserve", "schedule": "restart"}),
        "from-zero": _train(control, INTERVAL),
    }
    return Project.model_validate(raw)


@pytest.mark.round("Five real Trains on This Mac show that the smoke's bounds reject resumes that lose training state.")
def test_bounds_reject_resumes_that_lose_optimizer_schedule_or_progress(host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    folder = tmp_path / "projects" / "discrimination"
    write_project(folder, _discrimination_project(updates=DEFAULT_UPDATES))
    with TestClient(create_app(projects_dir=folder.parent)) as client:
        studio = Studio(client, poll_seconds=0.2, deadline_seconds=240)
        project = studio.project_id(folder)
        rows = [studio.row(project, step) for step in ("control", "prefix", "exact", "optimizer-reset", "schedule-restart", "from-zero")]
        response = client.post(f"/api/projects/{project}/train-runs", json={
            "revision": rows[0]["revision"], "run_keys": [row["key"] for row in rows], "token": "discrimination",
            "start_trains": [row["key"] for row in rows],
        })
        assert response.status_code == 202, response.text
        assert all(item["job_id"] for item in response.json()["items"]), response.text
        attempts = {}
        for row in rows:
            step = row["key"]["step"]
            attempts[step] = studio.wait(step, lambda step=step: next((
                job["job_id"] for job in studio.jobs(project)
                if job["stage_id"] == step and job["status"] == "succeeded"
            ), None))
    store = folder / "results"
    control = read_checkpoints(store, attempts["control"])
    bound = Bounds().this_mac

    def worst(name: str) -> float:
        return max(check.value for check in resume_checks(
            name, control, read_checkpoints(store, attempts[name]), at=CUT, interval=INTERVAL, bound=bound,
        ))

    measured = {name: worst(name) for name in ("exact", "optimizer-reset", "schedule-restart")}
    zero = read_checkpoints(store, attempts["from-zero"])[INTERVAL]
    relabelled = replace(zero, losses={update + CUT: loss for update, loss in zero.losses.items()})
    measured["from-zero"] = max(
        parameter_difference(zero.parameters, control[CUT + INTERVAL].parameters),
        *(check.value for check in resume_checks(
            "from-zero", control, {CUT + INTERVAL: relabelled}, at=CUT, interval=INTERVAL, bound=bound,
        )),
    )
    print(measured)
    assert measured["exact"] <= Bounds().baseline, measured
    assert all(measured[name] > bound for name in ("optimizer-reset", "schedule-restart", "from-zero")), measured
