"""The remote resume smoke's bounds and procedure, without renting anything."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from feedbax.contracts.project import Project
from feedbax.web.app import create_app
from scripts.remote_resume_smoke import (
    DEFAULT_INTERVAL, DEFAULT_UPDATES, SUBJECT_STEP, Bounds, Studio, parameter_difference, read_checkpoints, resume_checks, subject_project, write_project,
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


REHEARSAL_UPDATES = 6000
CEILING_MICROUSD = 400_000


@pytest.mark.round(
    "The smoke script runs its whole procedure through Studio's HTTP API against three loopback machines: one "
    "deleted mid-Train, one that resumes and is deleted mid-Train, and This Mac finishing the Train. One Touch ID "
    "grants a budget that opens all three; a quote past what is left of it asks for Touch ID again."
)
def test_smoke_rehearsal_on_loopback_machines(host, tmp_path, monkeypatch):
    import sys
    import time
    from pathlib import Path
    from uuid import uuid4

    from feedbax.contracts.execution_target import SessionTargetProfile
    from feedbax.contracts.jobs import StudioMachineQuote
    from feedbax.desktop.attestation import DesktopApproval
    from feedbax.orchestration.session import KeepOpen, SessionDriver, SessionRequest
    from feedbax.orchestration.session_jobs import SessionJobs
    from feedbax.orchestration.venue_jobs import VenueJobs
    from feedbax.web.services.remote_runs import StudioRemoteRuns, StudioVenue, StudioVenueQuote
    from scripts.remote_resume_smoke import Machines, Smoke
    from tests.support.session_venue import ENVIRONMENT, LocalVenueProvider
    from tests.support.store_transport import loopback_store

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    prompts: list[str] = []

    def touch_id(_launcher, challenge, reason):
        prompts.append(reason)
        return challenge

    approval = DesktopApproval(tmp_path / "studio-approval.json", tmp_path / "launcher", native_proof=touch_id)
    provider = LocalVenueProvider(tmp_path / "provider")
    driver = SessionDriver(tmp_path / "controller", provider, verify_authorization=approval.verify)
    transport = loopback_store(tmp_path / "transfer", tmp_path / "ssh").endpoint.connection

    def venue_jobs(driver, session_id):
        directory = provider.directory(driver.record(session_id).venue)
        return SessionJobs(driver, session_id, venue_jobs=VenueJobs(
            transport, python=sys.executable, cwd=Path.cwd(), host_root=directory / "host",
            projects_root=directory / "projects", stores_root=directory / "stores",
        ))

    profile = SessionTargetProfile(
        kind="session", id="cpu-rehearsal", label="CPU rehearsal", driver=provider.target,
        resources={"compute": 1}, lifecycle=KeepOpen(), maximum_microusd=CEILING_MICROUSD,
    )
    owner = StudioRemoteRuns(
        (profile,), (StudioVenue(driver, ENVIRONMENT, venue_jobs, 600, lambda _: StudioVenueQuote(provider.rate)),),
        attest=approval, spending=approval,
    )
    approval.spend = owner.session_spend
    projects = tmp_path / "projects"
    subject = tmp_path / "subject"
    write_project(subject, subject_project(updates=REHEARSAL_UPDATES, interval=INTERVAL))
    lines: list[str] = []
    with TestClient(create_app(projects_dir=projects, remote_runs=owner)) as client:
        budget = {"mode": "budget", "budget_microusd": 3 * CEILING_MICROUSD, "expires_at_ms": int(time.time() * 1000) + 3_600_000}
        assert client.put("/api/machine-spending", json=budget).status_code == 204
        assert len(prompts) == 1
        try:
            smoke = Smoke(
                Studio(client, poll_seconds=0.2, deadline_seconds=240),
                Machines(tmp_path / "controller", provider.remove, provider.inventory),
                projects, profile.id, subject, SUBJECT_STEP, INTERVAL, log=lines.append,
            )
            started = time.monotonic()
            checks = smoke.run()
            print(f"rehearsal {time.monotonic() - started:.0f} s", *lines, *(check.line() for check in checks), sep="\n")
        finally:
            owner.stop_collection()
    assert all(check.judged and check.passed for check in checks), [check.line() for check in checks]
    assert len(smoke.sessions) == 3 and not provider.inventory()
    assert len(prompts) == 1, prompts
    spending = owner.state().spending
    assert spending.mode == "budget" and spending.held_microusd == 0 and 0 < spending.spent_microusd < 3 * CEILING_MICROUSD
    remaining = spending.budget_microusd - spending.spent_microusd
    session = uuid4()
    request = SessionRequest(
        id=session, target=provider.target, profile=profile.id, resources=profile.resources, environment=ENVIRONMENT,
        lifecycle=KeepOpen(), maximum_microusd=remaining + 1,
    )
    approval(StudioMachineQuote(
        id=session, machine=profile.label, resources={}, hourly_microusd=provider.rate, ceiling_microusd=remaining + 1,
        expires_at_ms=int(time.time() * 1000) + 600_000, idle_timeout_seconds=None, idle_with_results="on",
        status="awaiting_authorization", rows=[{"key": {"variant": "v", "step": SUBJECT_STEP, "row": "r"}, "label": "Train", "axes": {}}],
    ), request)
    assert len(prompts) == 2, "a quote past what is left of the budget asks for Touch ID"
