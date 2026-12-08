"""The remote resume smoke's bounds and procedure, without renting anything."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from functools import partial
import json
import os
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
import threading
import time
from uuid import UUID, uuid4

import numpy as np
import pytest

from feedbax.contracts.project import Project
from feedbax.web.app import create_app
from feedbax.orchestration.session import ProviderResource
from scripts.remote_resume_smoke import (
    DEFAULT_INTERVAL, DEFAULT_UPDATES, Bounds, Checkpoint, Smoke, Timing, first_loss_difference, read_checkpoints,
    resume_checks,
)
from scripts.remote_studio import (
    SUBJECT_STEP, Holding, Installation, Machines, Studio, StudioFailed, open_window, preflight, signals_tear_down,
    subject_project, write_project,
)
from tests.support.desktop_service import desktop_service
from tests.support.host import wait_until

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
    resumed = {name: read_checkpoints(store, attempts[name]) for name in ("exact", "optimizer-reset", "schedule-restart")}
    zero = read_checkpoints(store, attempts["from-zero"])
    resumed["from-zero"] = {
        update + CUT: replace(checkpoint, losses={step + CUT: loss for step, loss in checkpoint.losses.items()})
        for update, checkpoint in zero.items()
    }
    first = {name: first_loss_difference(held, control, at=CUT) for name, held in resumed.items()}
    later = {
        name: max(check.value for check in resume_checks(name, control, resumed[name], at=CUT, interval=INTERVAL, bound=0))
        for name in ("optimizer-reset", "schedule-restart")
    }
    print(first, later)
    bounds = Bounds()
    assert first["exact"] <= bounds.first_loss < first["from-zero"], first
    assert all(value > bounds.same_gpu for value in later.values()), later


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
    from scripts.remote_resume_smoke import Smoke, held_updates
    from scripts.remote_studio import Machines, driver_holdings, driver_publications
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
                Machines(
                    partial(driver_holdings, tmp_path / "controller"), provider.remove, provider.inventory,
                    partial(driver_publications, tmp_path / "controller"),
                ),
                projects, profile.id, subject, SUBJECT_STEP, INTERVAL, spend_limit_microusd=3 * CEILING_MICROUSD,
                log=lines.append,
            )
            started = time.monotonic()
            report = smoke.run()
            print(f"rehearsal {time.monotonic() - started:.0f} s", *lines, *report.lines(), sep="\n")
        finally:
            owner.stop_collection()
    assert report.code == 0 and not report.failures, report.lines()
    assert all(check.verdict == "pass" for check in (report.baseline, *report.checks)), report.lines()
    assert max(held_updates(projects / "control" / "results", smoke.control.attempt)) == REHEARSAL_UPDATES
    assert len(smoke.sessions) == 3 and not provider.inventory()
    assert len(smoke.cut.lost) == 2 and all(lost.seconds is not None and lost.lags for lost in smoke.cut.lost), smoke.cut.lost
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
    from scripts.remote_resume_smoke import check_smoke_machine

    affordable = RunPodMachine(label="A40", gpu="NVIDIA A40", hourly_microusd=400_000, maximum_microusd=333_333)
    check_smoke_machine(affordable)
    with pytest.raises(StudioFailed, match="per approval"):
        check_smoke_machine(affordable.model_copy(update={"maximum_microusd": None}))
    with pytest.raises(StudioFailed, match="cheaper GPU"):
        check_smoke_machine(affordable.model_copy(update={"hourly_microusd": 1_500_000}))


# The procedure against a simulated Studio and provider

TOTAL = 20 * INTERVAL
CEILING = 300_000
FAILED_OPENING = "RunPod SSH readiness exceeded its opening deadline."
FAST = Timing(
    machine_grace_seconds=0, this_mac_seconds=5, retry_seconds=0, settle_seconds=0.05, queue_seconds=0.05,
    close_opening_seconds=1, close_seconds=2,
)


def _intent(session: UUID) -> str:
    return f"feedbax-session-{session.hex}{session.hex}"


class Sim(Studio):
    """Studio and RunPod as the smoke sees them. Each read of a project's jobs advances its running Trains one
    interval, and each checkpoint a Train reaches is held on This Mac at once."""

    def __init__(
        self, *, failures: dict[str, list[int]] | None = None, spent: int = 0, stalled=(), lagging=(), perturbed=(),
        closes_at: dict[str, int] | None = None, observed_after: float = 0.0,
    ):
        super().__init__(open_window=None, poll_seconds=0.001, deadline_seconds=10)
        self.failures = {project: list(charges) for project, charges in (failures or {}).items()}
        """The charge of each failed opening, in order, by project."""
        self.spent = spent
        self.mode = "budget"
        self.stalled, self.lagging, self.perturbed = set(stalled), set(lagging), set(perturbed)
        self.closes_at = closes_at or {}
        self.observed_after = observed_after
        """Seconds between a machine publishing a checkpoint and Studio seeing it."""
        self.listed: dict[UUID, dict] = {}
        self.trains: dict[str, dict] = {}
        self.kept: dict[str, list[int]] = {}
        self.published: dict[str, dict[int, float]] = {}
        self.venues: dict[UUID, ProviderResource] = {}
        self.live: set[UUID] = set()
        self.continues: dict[str, str | None] = {}
        self.approvals: list[str] = []
        self.closes: list[tuple[UUID, float]] = []
        self.lock = threading.RLock()

    def open(self, folder):
        return folder.name

    def quote(self, project, step, target, *, continues=None):
        quote = {"id": str(uuid4()), "machine": "A40", "hourly_microusd": 590_000, "ceiling_microusd": CEILING}
        self.continues[quote["id"]] = continues
        return quote

    def approve(self, project, quote):
        with self.lock:
            session = UUID(quote["id"])
            self.approvals.append(project)
            machine = {"id": quote["id"], "state": "open", "closes_at_ms": self.closes_at.get(project, int(time.time() * 1000) + 3_600_000)}
            if self.failures.get(project):
                machine |= {"state": "off", "opening_failure": FAILED_OPENING}
                self.spent += self.failures[project].pop(0)
            else:
                self.venues[session] = ProviderResource(id=f"pod-{len(self.venues)}", intent=_intent(session), kind="venue")
                self.live.add(session)
                continues = self.continues[quote["id"]]
                origin = max(self.kept[continues]) if continues else 0
                job = f"{project}-{sum(train['project_id'] == project for train in self.trains.values()) + 1}"
                self.trains[job] = {
                    "job_id": job, "project_id": project, "kind": "train", "continues": continues, "status": "running",
                    "can_resume": False, "progress": {"completed_updates": origin, "total_updates": TOTAL}, "session": session,
                }
                self.kept[job] = []
            self.listed[session] = machine
            return session

    def jobs(self, project):
        with self.lock:
            for job in self.trains.values():
                if job["project_id"] != project or job["status"] != "running":
                    continue
                if job["session"] not in self.live:
                    job |= {"status": "interrupted", "can_resume": True}
                    continue
                if project in self.stalled:
                    continue
                progress = job["progress"]["completed_updates"] + INTERVAL
                job["progress"] = {"completed_updates": progress, "total_updates": TOTAL}
                self.published.setdefault(job["job_id"], {})[progress] = time.time() - self.observed_after
                self.kept[job["job_id"]].append(progress - INTERVAL if job["job_id"] in self.lagging else progress)
                if progress == TOTAL:
                    job["status"] = "succeeded"
            return [deepcopy(job) for job in self.trains.values() if job["project_id"] == project]

    def resume_here(self, project, job_id, token):
        with self.lock:
            here = f"{project}-here"
            self.trains[here] = {
                "job_id": here, "project_id": project, "kind": "train", "continues": job_id, "status": "succeeded",
                "progress": {"completed_updates": TOTAL, "total_updates": TOTAL}, "session": None,
            }
            self.kept[here] = list(range(max(self.kept[job_id]) + INTERVAL, TOTAL + 1, INTERVAL))
            return here

    def spending(self, project):
        with self.lock:
            if self.mode != "budget":
                return {"mode": self.mode}
            held = CEILING * sum(machine["state"] != "off" for machine in self.listed.values())
            return {"mode": "budget", "budget_microusd": 5_000_000, "expires_at_ms": int(time.time() * 1000) + 86_400_000,
                    "spent_microusd": self.spent, "held_microusd": held}

    def sessions(self, project):
        with self.lock:
            return {session: dict(machine) for session, machine in self.listed.items()}

    def close(self, project, session, *, timeout=60):
        with self.lock:
            self.closes.append((session, timeout))
            machine = self.listed.get(session)
            if machine is None or machine.get("refuses_close"):
                raise StudioFailed(f"POST /api/sessions/{session}/close: {machine and machine['refuses_close'] or 'HTTP 404 Unknown machine'}")
            if machine["state"] != "off":
                self.spent += 10_000
                machine["state"] = "off"
            self.live.discard(session)

    def holdings(self):
        with self.lock:
            return {
                session: Holding(_intent(session), venue, self.listed[session]["state"] == "off")
                for session, venue in self.venues.items() if session in self.listed
            }

    def remove(self, resource):
        with self.lock:
            self.live -= {session for session, venue in self.venues.items() if venue == resource}

    def inventory(self):
        with self.lock:
            return tuple(self.venues[session] for session in self.live)

    def publications(self, session, attempt):
        with self.lock:
            return dict(self.published.get(attempt, {}))

    def machines(self) -> Machines:
        return Machines(self.holdings, self.remove, self.inventory, self.publications, retry_seconds=0)

    def held(self, store, attempt):
        return tuple(self.kept.get(attempt, ()))

    def checkpoints(self, store, attempt):
        shift = 1.0 if attempt in self.perturbed else 0.0
        return {
            update: Checkpoint(update, {"w": np.array([update + 1.0 + shift])}, {i: 1.0 / i for i in range(1, update + 1)}, (update, 0, 1))
            for update in self.kept[attempt]
        }


def _smoke(sim: Sim, tmp_path: Path, **options) -> Smoke:
    subject = tmp_path / "subject"
    subject.mkdir(exist_ok=True)
    return Smoke(
        sim, sim.machines(), tmp_path / "work", "runpod-a40", subject, SUBJECT_STEP, INTERVAL, timing=FAST,
        log=lambda _: None, held=sim.held, checkpoints=sim.checkpoints, **options,
    )


def test_the_smoke_passes_when_both_arms_agree_and_spending_reaches_its_limit_exactly(tmp_path):
    sim = Sim(spent=1_000_000 - 3 * CEILING)
    report = _smoke(sim, tmp_path).run()
    assert report.code == 0 and not report.failures, report.lines()
    assert all(check.verdict == "pass" for check in (report.baseline, *report.checks)), report.lines()
    assert len(sim.approvals) == 3 and not sim.live


def test_the_spend_check_refuses_a_cent_past_the_limit(tmp_path):
    sim = Sim(spent=1_010_000 - 3 * CEILING)
    smoke = _smoke(sim, tmp_path)
    report = smoke.run()
    assert set(smoke.failures) == {"control", "cut"}
    assert report.code == 1 and not sim.approvals


@pytest.mark.parametrize(("charge", "replaced"), [(0, True), (200_000, False)])
def test_a_failed_opening_is_replaced_only_while_its_charge_leaves_room(tmp_path, charge, replaced):
    sim = Sim(failures={"control": [charge], "cut": [0, 0, 0]})
    smoke = _smoke(sim, tmp_path)
    report = smoke.run()
    assert sim.approvals.count("control") == (2 if replaced else 1)
    assert (smoke.control is not None) == replaced
    assert "cut" in smoke.failures and report.code == 1
    assert not sim.live


def test_a_control_arm_past_its_machine_end_leaves_the_cut_arm_judged(tmp_path):
    sim = Sim(stalled={"control"}, closes_at={"control": int(time.time() * 1000) - 1})
    smoke = _smoke(sim, tmp_path)
    report = smoke.run()
    assert set(smoke.failures) == {"control"} and report.code == 1
    verdicts = [check.verdict for check in (report.baseline, *report.checks)]
    assert verdicts.count("pass") == 4 and verdicts.count("unavailable") == 3, report.lines()
    assert not sim.live


def test_a_baseline_disagreement_runs_to_the_end_unjudged_and_exits_2(tmp_path):
    sim = Sim(perturbed={"cut-1"})
    smoke = _smoke(sim, tmp_path)
    report = smoke.run()
    assert report.code == 2 and not report.failures, report.lines()
    assert report.baseline.verdict == "FAIL" and smoke.cut.here is not None
    against_control = [check for check in report.checks if check.name.startswith(("new machine:", "This Mac:", "final"))]
    assert against_control and all(check.verdict == "not judged" for check in against_control), report.lines()


def test_a_sync_lag_failure_leaves_later_comparisons_judged(tmp_path):
    sim = Sim(lagging={"cut-1"})
    report = _smoke(sim, tmp_path, sync_bound_seconds=0).run()
    verdicts = [check.verdict for check in report.checks]
    assert report.checks[0].verdict == "FAIL" and report.code == 1, report.lines()
    assert "not judged" not in verdicts and verdicts.count("FAIL") == 1, report.lines()


def test_sync_lag_and_lost_training_count_from_the_machines_publication(tmp_path):
    sim = Sim(observed_after=100)
    smoke = _smoke(sim, tmp_path, sync_bound_seconds=1000)
    report = smoke.run()
    assert report.code == 0, report.lines()
    assert len(smoke.cut.lost) == 2
    for lost in smoke.cut.lost:
        assert lost.seconds is not None and lost.seconds >= 100 and lost.updates == 0
        assert lost.lags and all(lag >= 100 for lag in lost.lags.values())


def test_teardown_reaches_the_provider_past_failed_queued_and_opening_sessions(tmp_path):
    sim = Sim()
    failed, queued, opening = uuid4(), uuid4(), uuid4()
    sim.listed = {
        failed: {"id": str(failed), "state": "off", "closes_at_ms": 1, "opening_failure": FAILED_OPENING},
        queued: {"id": str(queued), "state": "queued", "closes_at_ms": 1, "refuses_close": "HTTP 404 Unknown machine"},
        opening: {"id": str(opening), "state": "opening", "closes_at_ms": 1, "refuses_close": "timed out"},
    }
    sim.venues[opening] = ProviderResource(id="pod-opening", intent=_intent(opening), kind="venue")
    sim.live.add(opening)
    smoke = _smoke(sim, tmp_path)
    smoke.sessions = dict.fromkeys((failed, queued, opening), "control")
    assert smoke.teardown() == []
    assert not sim.live
    assert dict(sim.closes)[opening] == FAST.close_opening_seconds and dict(sim.closes)[failed] == FAST.close_seconds


def test_deletion_retries_until_the_inventory_confirms_it():
    from feedbax.orchestration.session import SessionError

    resource = ProviderResource(id="pod", intent=_intent(uuid4()), kind="venue")
    present = [resource]
    calls = []

    def flaky(_resource):
        calls.append(_resource)
        if len(calls) < 3:
            raise SessionError("RunPod resource deletion returned HTTP 500.")
        present.clear()

    Machines(dict, flaky, lambda: tuple(present), lambda *_: {}, retry_seconds=0).delete(resource)
    assert len(calls) == 3 and not present
    present.append(resource)
    with pytest.raises(StudioFailed):
        Machines(dict, lambda _resource: None, lambda: tuple(present), lambda *_: {}, retry_seconds=0).delete(resource)


def test_sigterm_stops_the_smoke_and_runs_teardown(tmp_path):
    sim = Sim(stalled={"control", "cut"})
    smoke = _smoke(sim, tmp_path)

    def terminate():
        wait_until(lambda: len(sim.approvals) >= 2)
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=terminate, daemon=True).start()
    with signals_tear_down(smoke):
        report = smoke.run()
    assert any("SIGTERM" in failure for failure in report.failures) and report.code == 1
    assert len(sim.venues) == 2 and not sim.live


@pytest.mark.parametrize("fault", [None, "closing", "installed", "running", "window", "every_run", "unclosed", "stuck", "owned"])
def test_preflight_requires_the_commit_a_window_a_budget_and_nothing_left_open(tmp_path, fault):
    sim = Sim()
    earlier = uuid4()
    sim.listed[earlier] = {"id": str(earlier), "state": "off", "closes_at_ms": 1}
    sim.venues[earlier] = ProviderResource(id="pod-earlier", intent=_intent(earlier), kind="venue")
    if fault == "every_run":
        sim.mode = "every_run"
    if fault == "unclosed":
        opening = uuid4()
        sim.listed[opening] = {"id": str(opening), "state": "opening", "closes_at_ms": 1}
        sim.venues[opening] = ProviderResource(id="pod-opening", intent=_intent(opening), kind="venue")
    if fault in ("closing", "stuck"):
        closing = uuid4()
        sim.listed[closing] = {"id": str(closing), "state": "closing", "closes_at_ms": 1}
        sim.venues[closing] = ProviderResource(id="pod-closing", intent=_intent(closing), kind="venue")
        if fault == "closing":
            listing = sim.sessions

            def settling(project):
                listed = listing(project)
                sim.listed[closing]["state"] = "off"
                return listed

            sim.sessions = settling
    if fault == "owned":
        stray = uuid4()
        sim.venues[stray] = ProviderResource(id="pod-stray", intent=_intent(stray), kind="venue")
        sim.live.add(stray)
    installation = Installation(
        installed_commit=lambda: "0000000" if fault == "installed" else "abc1234def",
        serving_commit=lambda: "0000000" if fault == "running" else "abc1234def",
        window_open=lambda: fault != "window",
    )
    run = partial(preflight, sim, "control", sim.machines(), installation, commit="abc1234", settle_seconds=0.05)
    if fault in (None, "closing"):
        run()
        assert earlier in dict(sim.closes)
    else:
        with pytest.raises(StudioFailed, match="Preflight"):
            run()
