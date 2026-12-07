"""The remote resume smoke's bounds and procedure, without renting anything."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from feedbax.contracts.project import Project
from feedbax.web.app import create_app
from scripts.remote_resume_smoke import (
    DEFAULT_INTERVAL, DEFAULT_UPDATES, SUBJECT_STEP, Bounds, Studio, open_window, parameter_difference, read_checkpoints,
    resume_checks, subject_project, write_project,
)
from tests.support.desktop_service import desktop_service

INTERVAL = DEFAULT_INTERVAL
CUT = 2 * INTERVAL


@contextmanager
def _studio(app, **timing) -> Iterator[tuple[Studio, Path]]:
    """The smoke's client of ``app``, served as the desktop app serves it, and the app's control socket."""
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as short:
        control = Path(short) / "service.sock"
        with desktop_service(app, control):
            studio = Studio(partial(open_window, control), **timing)
            try:
                yield studio, control
            finally:
                studio.close_windows()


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


@pytest.mark.real_process("Five real Trains on This Mac show that the smoke's bounds reject resumes that lose training state.")
def test_bounds_reject_resumes_that_lose_optimizer_schedule_or_progress(host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    folder = tmp_path / "projects" / "discrimination"
    write_project(folder, _discrimination_project(updates=DEFAULT_UPDATES))
    with _studio(create_app(projects_dir=folder.parent), poll_seconds=0.2, deadline_seconds=240) as (studio, _):
        project = studio.open(folder)
        rows = [studio.row(project, step) for step in ("control", "prefix", "exact", "optimizer-reset", "schedule-restart", "from-zero")]
        response = studio.windows[project].post(f"/api/projects/{project}/train-runs", json={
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


def _loopback_owner(root: Path):
    """The app's owner of remote runs, with one profile of loopback machines on This Mac, approving with Studio's
    Touch ID approval; the owner, its provider, its profile, its approval and the reason of each Touch ID prompt."""
    import sys

    from feedbax.contracts.execution_target import SessionTargetProfile
    from feedbax.desktop.attestation import DesktopApproval
    from feedbax.orchestration.session import KeepOpen, SessionDriver
    from feedbax.orchestration.session_jobs import SessionJobs
    from feedbax.orchestration.venue_jobs import VenueJobs
    from feedbax.web.services.remote_runs import StudioRemoteRuns, StudioVenue, StudioVenueQuote
    from tests.support.session_venue import ENVIRONMENT, LocalVenueProvider
    from tests.support.store_transport import loopback_store

    prompts: list[str] = []

    def touch_id(_launcher, challenge, reason):
        prompts.append(reason)
        return challenge

    approval = DesktopApproval(root / "studio-approval.json", root / "launcher", native_proof=touch_id)
    provider = LocalVenueProvider(root / "provider")
    driver = SessionDriver(root / "controller", provider, verify_authorization=approval.verify)
    transport = loopback_store(root / "transfer", root / "ssh").endpoint.connection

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
    return owner, provider, profile, approval, prompts


def test_quote_reaches_studio_as_a_window_and_opens_nothing(tmp_path, capsys):
    from scripts.remote_resume_smoke import main

    owner, provider, profile, _, prompts = _loopback_owner(tmp_path)
    with _studio(create_app(projects_dir=tmp_path / "projects", remote_runs=owner)) as (_, control):
        try:
            code = main([
                "--quote", "--control", str(control), "--venue", f"loopback:{profile.id}",
                "--workdir", str(tmp_path / "work"), "--updates", "200",
            ])
        finally:
            owner.stop_collection()
    quote = json.loads(capsys.readouterr().out)
    assert code == 0
    assert quote["ceiling_microusd"] == profile.maximum_microusd
    assert not provider.inventory() and not prompts


@pytest.mark.real_process(
    "The smoke script runs its whole procedure through Studio's HTTP API against three loopback machines: one "
    "deleted mid-Train, one that resumes and is deleted mid-Train, and This Mac finishing the Train. One Touch ID "
    "grants a budget that opens all three; a quote past what is left of it asks for Touch ID again."
)
def test_smoke_rehearsal_on_loopback_machines(host, tmp_path, monkeypatch):
    import time
    from uuid import uuid4

    from feedbax.contracts.execution_target import KeepOpen
    from feedbax.contracts.jobs import StudioMachineQuote, StudioSpendingBudget
    from feedbax.orchestration.session import SessionRequest
    from scripts.remote_resume_smoke import Machines, Smoke
    from tests.support.session_venue import ENVIRONMENT

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    owner, provider, profile, approval, prompts = _loopback_owner(tmp_path)
    owner.change_spending(StudioSpendingBudget(
        mode="budget", budget_microusd=3 * CEILING_MICROUSD, expires_at_ms=int(time.time() * 1000) + 3_600_000,
    ))
    assert len(prompts) == 1
    projects = tmp_path / "projects"
    subject = tmp_path / "subject"
    write_project(subject, subject_project(updates=REHEARSAL_UPDATES, interval=INTERVAL))
    lines: list[str] = []
    with _studio(create_app(projects_dir=projects, remote_runs=owner), poll_seconds=0.2, deadline_seconds=240) as (studio, _):
        try:
            smoke = Smoke(
                studio,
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


def test_the_smoke_refuses_a_machine_that_could_spend_past_its_dollar_or_stop_too_soon():
    from feedbax.contracts.jobs import RunPodMachine
    from scripts.remote_resume_smoke import SmokeFailed, check_smoke_machine

    affordable = RunPodMachine(label="A40", gpu="NVIDIA A40", hourly_microusd=400_000, maximum_microusd=333_333)
    check_smoke_machine(affordable)
    with pytest.raises(SmokeFailed, match="per approval"):
        check_smoke_machine(affordable.model_copy(update={"maximum_microusd": None}))
    with pytest.raises(SmokeFailed, match="cheaper GPU"):
        check_smoke_machine(affordable.model_copy(update={"hourly_microusd": 1_500_000}))


def test_the_smoke_stops_with_a_machine_that_failed_to_open(tmp_path):
    from uuid import uuid4

    from scripts.remote_resume_smoke import Smoke, SmokeFailed

    failure = "RunPod SSH readiness exceeded its opening deadline."
    opened: list = []

    class FailedOpening(Studio):
        def open(self, folder):
            return folder.name

        def quote(self, project, step, target, *, continues=None):
            return {"id": project, "machine": "A40", "hourly_microusd": 400_000, "ceiling_microusd": 333_333}

        def approve(self, project, quote):
            opened.append(uuid4())
            return opened[-1]

        def jobs(self, project):
            return []

        def sessions(self, project):
            return {opened[-1]: {"state": "off", "opening_failure": failure, "opening_observations": [
                {"step": "acquiring", "observed_at_ms": 1_000},
                {"step": "connecting", "observed_at_ms": 2_000, "venue": {"status": "PROVISIONING", "ssh": "unpublished"}},
            ]}}

    class NoMachines:
        def remaining(self, sessions):
            return ()

    subject = tmp_path / "subject"
    subject.mkdir()
    studio = FailedOpening(lambda _folder: None, poll_seconds=0.01, deadline_seconds=30)
    smoke = Smoke(studio, NoMachines(), tmp_path / "work", "runpod-a40", subject, SUBJECT_STEP, INTERVAL, log=lambda _: None)
    with pytest.raises(SmokeFailed, match="SSH readiness exceeded") as raised:
        smoke.run()
    assert "PROVISIONING" in str(raised.value)
