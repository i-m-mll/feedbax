"""Restart the controller across the durable Jobs approval boundary."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import signal
import subprocess
import sys
import threading
from time import perf_counter_ns
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from feedbax.contracts.execution_target import KeepOpen, SessionTargetProfile
from feedbax.contracts.jobs import RunPodMachine, StudioJobSubmission
from feedbax.contracts.project import Project
from feedbax.desktop.attestation import DesktopApproval
from feedbax.desktop.machines import SettingsMachines, read_machines
from feedbax.desktop.release import AppPaths, Release
from feedbax.desktop import remote_runs as installed_remote
from feedbax.orchestration.repo_snapshot import seal_repo_snapshot
from feedbax.orchestration.runpod import SubprocessRunPodTransport
from feedbax.orchestration.runpod_session import RunPodEnvironment
from feedbax.orchestration.session import ProviderResource, SessionDriver, SessionError, SessionOpeningFailed
from feedbax.orchestration.session_jobs import SessionJobs
from feedbax.orchestration.venue_jobs import VenueJobs
from feedbax.jobs import JobService
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.remote_runs import _OPENING_STALLED as OPENING_STALLED
from feedbax.web.services.remote_runs import ProjectRemoteRuns, StudioRemoteRuns, StudioVenue, StudioVenueQuote
from tests.support.checked_runs import whole_train_runs
from tests.support.git_fixtures import run_fixture_git
from tests.support.runpod_session import FakeRunPod, MemoryCredentials, runpod_platform, runpod_resources
from tests.support.session_venue import ENVIRONMENT, LocalVenueProvider
from tests.support.store_transport import loopback_store
from tests.test_canonical_evaluate_admission import _save_project
from tests.test_document_train_pair import authored_documents, document_project
from tests.support.host import wait_until
from tests.test_session_rehearsal import EVALUATE, PROJECT, TRAIN
from tests.support.hang import HANG_SECONDS


PROFILE = "recovery"
RUNS = (TRAIN, EVALUATE)
API = f"/api/projects/{PROJECT}/train-runs"
REFUSED = "The original machine refused initialization."


def _park(root: Path) -> None:
    (root / "boundary").touch()
    signal.pause()
    raise AssertionError("The controller must be killed by the test.")


class _Provider(LocalVenueProvider):
    def __init__(self, root: Path, action: str):
        super().__init__(root / "venues")
        self.action = action

    def acquire(self, launch):
        resource = super().acquire(launch)
        if self.action == "after-acquisition":
            _park(self.root.parent)
        return resource

    def realize(self, *args, **kwargs):
        if self.action == "refuse":
            raise SessionOpeningFailed(REFUSED)
        return super().realize(*args, **kwargs)


def _app(root: Path, action: str, native_proof=None):
    provider = _Provider(root, action)

    def attest(_launcher, challenge, _reason):
        assert action in ("after-acquisition", "before-delegation"), "Recovery must use the original approval."
        return challenge

    approval = DesktopApproval(root / "approval.json", root / "launcher", native_proof=native_proof or attest)
    driver = SessionDriver(root / "controller", provider, verify_authorization=approval.verify)
    transport = loopback_store(root / "transfer", root / f"ssh-{action}").endpoint.connection
    profile = SessionTargetProfile(
        kind="session", id=PROFILE, label="Recovery machine", driver=provider.target,
        resources={"compute": 1}, lifecycle=KeepOpen(), maximum_microusd=90_000,
    )

    def jobs(driver, session_id):
        if action == "before-delegation":
            _park(root)
        venue = driver.record(session_id).venue
        assert venue is not None
        directory = provider.directory(venue)
        return SessionJobs(driver, session_id, venue_jobs=VenueJobs(
            transport, python=sys.executable, cwd=Path.cwd(), host_root=directory / "host",
            projects_root=directory / "projects", stores_root=directory / "stores",
        ))

    venue = StudioVenue(driver, ENVIRONMENT, jobs, 90, lambda request: StudioVenueQuote(
        driver.provider.hourly_microusd(request),
    ))
    remote = StudioRemoteRuns((profile,), (venue,), attest=approval)
    return create_app(projects_dir=root / "projects", remote_runs=remote), driver


def _first_controller(root: Path, action: str) -> None:
    app, driver = _app(root, action)
    with TestClient(app) as client:
        reviewed = app.state.project_folders.read_plan(PROJECT, revision=None)
        quote = client.post(f"{API}/quote", json={
            "revision": reviewed.revision, "target": PROFILE, "run_keys": [asdict(key) for key in RUNS],
        })
        quote.raise_for_status()
        assert all(resource.intent is None for resource in driver.inventory())
        quote_id = quote.json()["id"]
        (root / "quote-id").write_text(quote_id)
        accepted = client.post(f"{API}/approve", json={"quote": quote_id})
        assert accepted.status_code == 202 and accepted.json() == {"session_id": quote_id}
        (root / "acknowledged").touch()
        signal.pause()
    raise AssertionError("The first controller must be killed during recovery.")


def _kill_controller(root: Path, action: str) -> UUID:
    output = root / "first-controller.log"
    with output.open("wb") as log, subprocess.Popen(
        [sys.executable, "-m", "tests.test_approved_session_recovery", str(root), action],
        stdin=subprocess.DEVNULL, stdout=log, stderr=log,
    ) as child:
        def reached_boundary():
            assert child.poll() is None, output.read_text()
            return (root / "boundary").is_file() and (root / "acknowledged").is_file()

        try:
            wait_until(reached_boundary)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=HANG_SECONDS)
        assert child.returncode == -signal.SIGKILL, output.read_text()
    return UUID((root / "quote-id").read_text())


def _local_project(tmp_path: Path, monkeypatch, host):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    folders = ProjectFolderService(tmp_path / "projects")
    raw = document_project(authored_documents(), evaluation=True)
    _save_project(folders, PROJECT, Project.model_validate(raw))
    foreign = ProviderResource(id="foreign", kind="venue", intent=None)
    LocalVenueProvider(tmp_path / "venues")._write_resource(foreign)
    return folders, foreign


def _approval_row(driver, quote_id):
    with driver.connection() as db:
        return db.execute(
            """SELECT d.submission, a.failure FROM session_openings a
               JOIN session_delegations d ON d.session=a.session AND d.token=a.session WHERE a.session=?""",
            (str(quote_id),),
        ).fetchone()


def test_native_refusal_and_edit_during_approval_leave_no_admission(tmp_path, monkeypatch, local_host):
    folders, foreign = _local_project(tmp_path, monkeypatch, local_host)
    reviewed = folders.read_plan(PROJECT, revision=None)
    challenges = []

    def native_proof(launcher, challenge, reason):
        assert launcher == tmp_path / "launcher" and "Approve 2 runs" in reason
        challenges.append(challenge)
        if len(challenges) == 1:
            raise SessionError("Touch ID was cancelled.")
        if len(challenges) == 2:
            return challenges[0]
        changed_path = folders.root / PROJECT / "steps/train.json"
        document = json.loads(changed_path.read_bytes())
        document["base"]["inline"]["settings"]["optimizer"] = {
            "type": "adam", "learning_rate": {"type": "constant_schedule", "value": 0.002},
        }
        changed_path.write_text(json.dumps(document))
        return challenge

    app, driver = _app(tmp_path, "recover", native_proof)
    with TestClient(app) as client:
        quote = client.post(f"{API}/quote", json={
            "revision": reviewed.revision, "target": PROFILE, "run_keys": [asdict(key) for key in RUNS],
        })
        quote.raise_for_status()
        quote_id = quote.json()["id"]
        assert challenges == [] and _approval_row(driver, quote_id) is None
        assert driver.inventory() == (foreign,)

        untrusted = client.post(f"{API}/approve", json={"quote": quote_id, "evidence": "browser-proof"})
        assert untrusted.status_code == 422 and challenges == []
        for _ in range(3):
            assert client.post(f"{API}/approve", json={"quote": quote_id}).status_code == 409
            assert _approval_row(driver, quote_id) is None
            assert driver.inventory() == (foreign,)
        assert len(set(challenges)) == 3
        assert client.post(f"{API}/approve", json={"quote": quote_id}).status_code == 409
        assert len(challenges) == 3


def test_an_opening_that_cannot_deliver_says_so_on_its_runs(tmp_path, monkeypatch, local_host):
    """Mistake: delivery errors are only logged, so the runs read as being sent while nothing is admitted."""
    folders, _ = _local_project(tmp_path, monkeypatch, local_host)
    reviewed = folders.read_plan(PROJECT, revision=None)
    app, _ = _app(tmp_path, "recover", lambda _launcher, challenge, _reason: challenge)
    failures = iter(())

    def resume(folders, session_id, **kwargs):
        if next(failures, None):
            raise OSError("Connection reset by peer")
        raise SessionError("The approved machine is closing.")

    with TestClient(app) as client:
        remote = app.state.remote_runs.owner
        (openings,) = remote._openings.values()
        monkeypatch.setattr(openings, "resume", resume)
        quote = client.post(f"{API}/quote", json={
            "revision": reviewed.revision, "target": PROFILE, "run_keys": [asdict(key) for key in RUNS],
        })
        quote.raise_for_status()
        assert client.post(f"{API}/approve", json={"quote": quote.json()["id"]}).status_code == 202

        def reasons():
            remote.advance_openings(folders)
            return [row.reason for opening in remote.state().openings for row in opening.rows]

        stalled = [OPENING_STALLED] * len(RUNS)
        wait_until(lambda: reasons() == stalled)
        failures = iter((True,))
        assert reasons() == stalled, "a different error on the same opening keeps one stated reason"
        monkeypatch.setattr(openings, "resume", lambda *args, **kwargs: None)
        assert OPENING_STALLED not in reasons(), "a delivered opening drops the reason"


def test_staging_one_hundred_saved_runs_replies_before_provider_acquisition(
    tmp_path, monkeypatch, local_host, record_property,
):
    folders, foreign = _local_project(tmp_path, monkeypatch, local_host)
    raw = document_project(authored_documents())
    base = raw["steps"].pop("train")
    for index in range(100):
        step = deepcopy(base)
        step["base"]["inline"]["settings"]["optimizer"]["learning_rate"]["value"] += index / 1e6
        raw["steps"][f"train-{index}"] = step
    _save_project(folders, PROJECT, Project.model_validate(raw))
    reviewed = folders.read_plan(PROJECT, revision=None)
    selected = [run for run in reviewed.plan.runs if run.key.step.startswith("train-")]
    assert len(selected) == 100
    attested_ns = None
    staged_ns = None
    quote_id = None

    def native_proof(_launcher, challenge, _reason):
        nonlocal attested_ns
        attested_ns = perf_counter_ns()
        return challenge

    app, driver = _app(tmp_path, "refuse", native_proof)

    async def check_response(scope, receive, send):
        async def observe(message):
            nonlocal staged_ns
            if scope.get("path") == f"{API}/approve" and message["type"] == "http.response.body":
                staged_ns = perf_counter_ns()
                assert _approval_row(driver, quote_id) == (None, None)
                assert not await asyncio.to_thread(
                    app.state.remote_runs.approve, app.state.project_folders, PROJECT, UUID(quote_id),
                )
                await asyncio.to_thread(app.state.remote_runs.advance_openings, app.state.project_folders)
                assert driver.records() == () and driver.inventory() == (foreign,)
            await send(message)
        await app(scope, receive, observe)

    with TestClient(check_response) as client:
        quote = client.post(f"{API}/quote", json={
            "revision": reviewed.revision, "target": PROFILE,
            "run_keys": [asdict(run.key) for run in selected],
        })
        quote.raise_for_status()
        quote_id = quote.json()["id"]
        reply = client.post(f"{API}/approve", json={"quote": quote_id})
        assert reply.status_code == 202 and reply.json() == {"session_id": quote_id}
        assert staged_ns is not None and attested_ns is not None
        elapsed_ms = (staged_ns - attested_ns) / 1e6
        record_property("approval_stage_ms", round(elapsed_ms, 3))
        with driver.connection() as db:
            (stored,) = db.execute("SELECT request FROM session_delegations WHERE session=?", (quote_id,)).fetchone()
        delegation = json.loads(stored)
        assert delegation["run_keys"] == [asdict(run.key) for run in selected]
        assert delegation["request_ids"] == [run.request_id for run in selected]
        assert wait_until(lambda: _approval_row(driver, quote_id)[1]) == REFUSED


RUNPOD_MACHINE = "runpod-rtx-4090"


def _install_runpod_machine(paths: AppPaths) -> None:
    paths.settings.mkdir(mode=0o700, parents=True, exist_ok=True)
    resources = runpod_resources()
    machine = RunPodMachine(label="RTX 4090", gpu=resources.gpu_id, hourly_microusd=resources.hourly_microusd,
                            maximum_microusd=90_000)
    assert SettingsMachines(paths.settings, runpod_platform()).add(machine) == RUNPOD_MACHINE


@pytest.fixture
def installed_runpod(tmp_path, monkeypatch, local_host):
    folders, _ = _local_project(tmp_path, monkeypatch, local_host)
    source = tmp_path / "source"
    package = source / "feedbax"
    package.mkdir(parents=True)
    run_fixture_git(source, "init")
    (source / "pyproject.toml").write_text('[project]\nname = "feedbax"\nversion = "0.0.0"\n')
    (package / "__init__.py").touch()
    run_fixture_git(source, "add", "pyproject.toml", "feedbax/__init__.py")
    run_fixture_git(source, "commit", "-m", "Fixture source")
    snapshot = seal_repo_snapshot("feedbax", source, snapshot_parent=tmp_path / "snapshots")
    toolchain = b"isolated Linux uv fixture"
    wheel = b"release Feedbax wheel fixture"
    environment = RunPodEnvironment(
        platform=runpod_platform(), workspace="/workspace", bootstrap_python="/usr/bin/python3", uv_sha256=hashlib.sha256(toolchain).hexdigest(),
        uv_version="0.11.0", snapshot=snapshot.record, feedbax_wheel_sha256=hashlib.sha256(wheel).hexdigest(),
        backend="gpu",
    )
    resources = runpod_resources()
    fake = FakeRunPod(resources)

    def provider_response(request):
        accepted = {f"Bearer {key}" for key in ("fixture-key", *fake.signup.issued)}
        if request.url.host == "api.runpod.io" and not request.url.path.startswith("/v2/signup/") and (
            request.headers["Authorization"] not in accepted
        ):
            return httpx.Response(401, json={"title": "Unauthorized", "status": 401, "detail": "invalid key"})
        return fake.handle(request)

    monkeypatch.setattr(
        installed_remote, "SubprocessRunPodTransport",
        lambda: SubprocessRunPodTransport(http_transport=httpx.MockTransport(provider_response)),
    )
    monkeypatch.setattr(installed_remote, "computer_name", lambda: "Fixture Mac")
    monkeypatch.setenv("RUNPOD_API_KEY", "unselected-fixture-key")
    paths = AppPaths.resolve(instance_root=tmp_path / "installed")
    paths.control.mkdir(mode=0o700, parents=True)
    launcher = tmp_path / "Contents" / "MacOS" / "feedbax-studio"
    launcher.parent.mkdir(parents=True)
    launcher.touch()
    venue = launcher.parent.parent / "Resources" / "runpod"
    venue.mkdir(parents=True)
    shutil.copytree(snapshot.staging_root, venue / "source")
    (venue / "environment.json").write_text(environment.model_dump_json())
    (venue / "uv").write_bytes(toolchain)
    (venue / "wheel").mkdir()
    (venue / "wheel" / "feedbax-0.0.0-py3-none-any.whl").write_bytes(wheel)
    (launcher.parent.parent / "Resources" / "uv").write_bytes(toolchain)
    release = Release(launcher.parent.parent, {
        "source_commit": snapshot.record.commit, "resources": {
            "launcher": "MacOS/feedbax-studio", "uv": "Resources/uv",
            "runpod_environment": "Resources/runpod/environment.json",
            "runpod_uv": "Resources/runpod/uv", "runpod_source": "Resources/runpod/source",
            "runpod_feedbax_wheel": "Resources/runpod/wheel/feedbax-0.0.0-py3-none-any.whl",
        },
    }, "fixture")
    unconfigured = installed_remote.load_remote_runs(paths, release, credentials=MemoryCredentials())
    assert [option.profile.id for option in ProjectRemoteRuns(unconfigured).catalog(("train",)).targets] == ["local"]
    credentials = MemoryCredentials("fixture-key")
    _install_runpod_machine(paths)
    return folders, paths, release, fake, credentials


def test_installed_runpod_composes_the_real_read_only_quote(installed_runpod):
    folders, paths, release, fake, credentials = installed_runpod
    resources = fake.resources
    reviewed = folders.read_plan(PROJECT, revision=None)
    other_release = Release(release.contents, release.document | {"source_commit": "0" * 40}, "other")
    with pytest.raises(ValueError, match="must match the installed Studio source commit"):
        installed_remote.load_remote_runs(paths, other_release, credentials=credentials)
    remote = installed_remote.load_remote_runs(paths, release, credentials=credentials)
    wait_until(lambda: remote.state().runpod.account)
    fake.requests.clear()
    with TestClient(create_app(projects_dir=folders.root, remote_runs=remote)) as client:
        quote = client.post(f"{API}/quote", json={
            "revision": reviewed.revision, "target": RUNPOD_MACHINE, "run_keys": [asdict(key) for key in RUNS],
        })
        quote.raise_for_status()
        assert quote.json()["hourly_microusd"] == resources.hourly_microusd
        assert {key: quote.json()["resources"][key] for key in ("region", "stock", "cloud")} == {
            "region": "Any", "stock": "Low", "cloud": "Secure",
        }
        assert fake.requests == [("GET", f"/v2/catalog/gpus/{resources.gpu_id}")]
        fake.quoted_rate = 0.76
        refused = client.post(f"{API}/quote", json={
            "revision": reviewed.revision, "target": RUNPOD_MACHINE, "run_keys": [asdict(key) for key in RUNS],
        })
        assert refused.status_code == 409
        assert all(method == "GET" for method, _ in fake.requests)
        assert not fake.pods and not fake.secrets
    requests = len(fake.requests)
    unavailable = installed_remote.load_remote_runs(paths, release, credentials=MemoryCredentials())
    configured = next(choice for choice in ProjectRemoteRuns(unavailable).catalog(("train",)).targets if choice.profile.id == RUNPOD_MACHINE)
    assert configured.availability.state == "no_account"
    assert len(fake.requests) == requests


@contextmanager
def runpod_surfaces(installed_runpod, monkeypatch):
    """Studio's page and ``feedbax runpod``, each a client of one service whose Keychain is in memory."""
    from fastapi import FastAPI

    from feedbax.__main__ import main as feedbax_main
    from feedbax.desktop.remote_control import RemoteRunsClient, register_remote_runs_control
    from tests.support.desktop_service import desktop_service

    folders, _, release, _, _ = installed_runpod
    keychain = MemoryCredentials()
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as short:
        paths = AppPaths.resolve(instance_root=Path(short))
        paths.control.mkdir(mode=0o700, parents=True)
        _install_runpod_machine(paths)
        owner = installed_remote.load_remote_runs(paths, release, credentials=keychain)
        service = FastAPI()
        register_remote_runs_control(service, owner, lambda: None)

        def cli(*args: str, key: str = "") -> tuple[int, str]:
            monkeypatch.setattr("sys.stdin", io.StringIO(key))
            with redirect_stdout(io.StringIO()) as out:
                code = feedbax_main(["runpod", *args, "--home", short])
            return code, out.getvalue()

        with desktop_service(service, paths.control / "service.sock"), TestClient(create_app(
            projects_dir=folders.root, remote_runs=RemoteRunsClient(paths.control / "service.sock"),
        )) as page:

            def shown(state: str):
                snapshot = page.get("/api/jobs").json()
                targets = page.get("/api/orchestration/targets", params={"kind": "train"}).json()["targets"]
                machine = next(target for target in targets if target["profile"]["id"] == RUNPOD_MACHINE)
                return snapshot["runpod"] if snapshot["runpod"]["state"] == state else None, machine["availability"]

            yield page, cli, shown, keychain, paths


def test_runpod_connects_from_either_surface_and_the_other_sees_it_without_a_restart(
    installed_runpod, monkeypatch,
):
    fake = installed_runpod[3]
    with runpod_surfaces(installed_runpod, monkeypatch) as (page, cli, shown, keychain, paths):
        assert wait_until(lambda: shown("none")[0]) == {"state": "none"}
        assert shown("none")[1] == {"state": "no_account", "driver": "runpod"}

        assert cli("connect", "--yes", key="fixture-key\n") == (
            0, "Account  owner@example.com\nBalance  US$42.18\nConnected\n",
        )
        assert keychain.secret == "fixture-key"
        assert wait_until(lambda: shown("connected")[0])["account"] == {
            "email": "owner@example.com", "balance_microusd": 42_180_000,
        }
        assert shown("connected")[1] == {"state": "ready"}

        assert page.post("/api/runpod-account/disconnect").json() == {}
        assert keychain.secret is None
        assert cli("status") == (0, "Not connected\n")
        assert wait_until(lambda: shown("none")[0]) == {"state": "none"}
        assert page.get("/api/runpod-machines/offers").json() == {"state": "no_account"}
        assert cli("machines") == (1, "")

        checked = page.post("/api/runpod-account/check", json={"method": "api_key", "key": "fixture-key"}).json()
        assert checked["account"]["email"] == "owner@example.com"
        assert keychain.secret is None
        assert page.post("/api/runpod-account/connect", json={"candidate": checked["candidate"]}).json() == {}
        assert keychain.secret == "fixture-key"
        assert cli("status") == (0, "Connected\nAccount  owner@example.com\nBalance  US$42.18\n")

        code, listed = cli("machines")
        assert code == 0 and [line.split()[:2] for line in listed.splitlines()] == [["A40", "48"], ["RTX", "4090"]]
        assert cli("machines", "--add", "A40", "--hourly", "0.3") == (1, "")
        assert cli("machines", "--add", "A40", "--maximum", "0.333333", "--runs-at-once", "6") == (0, "Added runpod-a40\n")
        offers = page.get("/api/runpod-machines/offers").json()["offers"]
        rtx = next(offer for offer in offers if offer["name"] == "RTX 4090")
        added = page.post("/api/runpod-machines", json={
            "label": "RTX 4090", "gpu": rtx["gpu"], "hourly_microusd": rtx["hourly_microusd"],
        }).json()
        assert added == {"machine": "runpod-rtx-4090-2"}
        def machines_shown():
            targets = page.get("/api/orchestration/targets", params={"kind": "train"}).json()["targets"]
            shown = {target["profile"]["id"]: target for target in targets}
            return shown if "runpod-rtx-4090-2" in shown else None

        shown_machines = wait_until(machines_shown)
        assert shown_machines["runpod-a40"]["availability"] == {"state": "ready"}
        assert shown_machines["runpod-a40"]["profile"]["maximum_microusd"] == 333_333
        assert shown_machines["runpod-rtx-4090-2"]["profile"]["maximum_microusd"] == rtx["hourly_microusd"]
        assert read_machines(paths.settings).stored()["machines"]["runpod-a40"] == {
            "label": "A40", "gpu": "NVIDIA A40", "hourly_microusd": 400_000, "maximum_microusd": 333_333,
            "compute_slots": 6,
        }
        assert shown_machines["runpod-a40"]["profile"]["resources"]["compute_slots"] == 6

        fake.refused.add("/v2/billing/balance")
        assert page.post("/api/runpod-account/check", json={"method": "api_key", "key": "fixture-key"}).json() == {
            "problem": "refused", "route": "balance",
        }
        assert page.post("/api/runpod-account/check", json={"method": "api_key", "key": "other-key"}).json() == {
            "problem": "rejected",
        }
        assert page.post("/api/runpod-account/connect", json={"candidate": checked["candidate"]}).json() == {
            "problem": {"problem": "expired"},
        }
        assert keychain.secret == "fixture-key"


def test_runpod_connects_by_email_code_and_each_refusal_is_a_problem(installed_runpod, monkeypatch):
    signup = installed_runpod[3].signup
    code = signup.code
    wrong = "000000"
    with runpod_surfaces(installed_runpod, monkeypatch) as (page, cli, shown, keychain, _):

        def send(email: str) -> str:
            sent = page.post("/api/runpod-account/email-code", json={"email": email}).json()
            return sent["attempt"]

        def check(attempt: str, typed: str) -> dict:
            return page.post("/api/runpod-account/check", json={
                "method": "email_code", "attempt": attempt, "code": typed,
            }).json()

        assert cli("connect", "--email", "owner@example.com", "--yes", key=f"{wrong}\n{code}\n") == (
            0, "Account  owner@example.com\nBalance  US$42.18\nConnected\n",
        )
        assert keychain.secret == signup.issued[-1]
        assert {attempt.key_name for attempt in signup.attempts.values()} == {"Feedbax Studio (Fixture Mac)"}
        assert wait_until(lambda: shown("connected")[0])["account"]["email"] == "owner@example.com"
        assert page.post("/api/runpod-account/disconnect").json() == {}

        assert page.post("/api/runpod-account/email-code", json={"email": "owner@example"}).json() == {
            "problem": "email_rejected",
        }

        attempt = send("owner@example.com")
        assert [check(attempt, wrong) for _ in range(5)] == [{"problem": "wrong_code"}] * 4 + [{"problem": "code_locked"}]
        assert check(attempt, code) == {"problem": "code_locked"}

        attempt = send("owner@example.com")
        signup.expire()
        assert check(attempt, code) == {"problem": "code_expired"}

        signup.sign_in_refused.add("sso@example.com")
        assert check(send("sso@example.com"), code) == {"problem": "sign_in_refused"}
        assert keychain.secret is None
        assert cli("connect", "--email", "sso@example.com", "--yes", key=f"{code}\nfixture-key\n") == (
            0, "Account  owner@example.com\nBalance  US$42.18\nConnected\n",
        )
        assert keychain.secret == "fixture-key"
        assert page.post("/api/runpod-account/disconnect").json() == {}

        checked = check(send("owner@example.com"), code)
        assert checked["account"] == {"email": "owner@example.com", "balance_microusd": 42_180_000}
        assert keychain.secret is None
        assert page.post("/api/runpod-account/connect", json={"candidate": checked["candidate"]}).json() == {}
        assert keychain.secret == signup.issued[-1]
        assert cli("status") == (0, "Connected\nAccount  owner@example.com\nBalance  US$42.18\n")


def test_plain_text_runpod_rejection_becomes_a_failed_saved_run(installed_runpod, monkeypatch):
    folders, paths, release, fake, credentials = installed_runpod
    reviewed = folders.read_plan(PROJECT, revision=None)
    handle = fake.handle
    expected = "RunPod HTTP 400: The container entrypoint exceeds the allowed length for [redacted]."

    def reject_pod(request):
        if (request.method, request.url.path) != ("POST", "/v2/pods"):
            return handle(request)
        fake.requests.append((request.method, request.url.path))
        assert "dataCenterIds" not in json.loads(request.content)
        return httpx.Response(
            400, text="The container entrypoint exceeds the allowed length for fixture-key.",
            headers={"Content-Type": "text/plain; charset=utf-8"},
        )

    monkeypatch.setattr(fake, "handle", reject_pod)
    monkeypatch.setattr(installed_remote, "DesktopApproval", lambda key_path, launcher: DesktopApproval(
        key_path, launcher, native_proof=lambda _launcher, challenge, _reason: challenge,
    ))
    remote = installed_remote.load_remote_runs(paths, release, credentials=credentials)
    with TestClient(create_app(projects_dir=folders.root, remote_runs=remote)) as client:
        quote = client.post(f"{API}/quote", json={
            "revision": reviewed.revision, "target": RUNPOD_MACHINE, "run_keys": [asdict(TRAIN)],
        })
        quote.raise_for_status()
        session_id = quote.json()["id"]
        assert client.post(f"{API}/approve", json={"quote": session_id}).status_code == 202

        def failed_row():
            plan = whole_train_runs(client, PROJECT, reviewed.revision)
            row = next(row for row in plan["window_map"]["rows"] if row["key"] == asdict(TRAIN))
            return row if row["status"] == "failed" else None

        row = wait_until(failed_row)
        assert row["reason"] == expected
        assert row["opening_step"] == "acquiring"
        sessions = client.get("/api/sessions")
        sessions.raise_for_status()
        machine = next(machine for machine in sessions.json() if machine["id"] == session_id)
        assert machine["state"] == "off"
        assert fake.requests.count(("POST", "/v2/pods")) == 1
        assert not fake.pods and not fake.secrets


@pytest.mark.real_process(
    "A controller process is killed after approval, and its restart delivers the selection to a"
    " venue Host with real workers."
)
def test_controller_restart_delivers_approved_selection_on_the_same_machine(tmp_path, monkeypatch, private_host):
    host = private_host
    from feedbax.contracts.studio_project import StudioProjectRename

    folders, foreign = _local_project(tmp_path, monkeypatch, host)
    authored = folders.read(PROJECT)
    renamed = folders.rename(PROJECT, StudioProjectRename(revision=authored.revision, name="renamed_experiment"))
    assert renamed.snapshot.project_id == authored.project_id
    reviewed = folders.read_plan(PROJECT, revision=None)
    files = folders.read_authored_snapshot(PROJECT, revision=reviewed.revision).files
    requests = {run.key: str(run.request_id) for run in reviewed.plan.runs}

    quote_id = _kill_controller(tmp_path, "before-delegation")
    app, restarted = _app(tmp_path, "recover")
    opened = restarted.record(quote_id)
    assert opened.phase == "open" and opened.venue is not None
    venue = restarted.provider.directory(opened.venue)

    try:
        assert _approval_row(restarted, quote_id) == (None, None)
        assert restarted.attach(quote_id).jobs() == []
        changed = "steps/train.json"
        changed_path = folders.root / PROJECT / changed
        document = json.loads(files[changed])
        document["base"]["inline"]["seed"] = 17
        changed_path.write_text(json.dumps(document))
        edited = folders.read_plan(PROJECT, revision=None)
        assert edited.revision != reviewed.revision
        assert str(next(run.request_id for run in edited.plan.runs if run.key == TRAIN)) != requests[TRAIN]

        def project_backend_absent(*_args, **_kwargs):
            raise ConnectionError("the project's backend is not running")

        with TestClient(app) as client:
            with monkeypatch.context() as absent:
                absent.setattr(JobService, "mirror_session_attempt", project_backend_absent)
                accepted = wait_until(lambda: _approval_row(restarted, quote_id)[0])
                submission = StudioJobSubmission.model_validate_json(accepted)
                reply = client.post(f"{API}/approve", json={"quote": str(quote_id)})
                assert reply.status_code == 202 and reply.json() == {"session_id": str(quote_id)}
                assert submission.target == opened.placement
                assert submission.project_id == reviewed.project_id
                assert [item.disposition for item in submission.items] == ["admitted", "admitted"]
                venue_host = restarted.attach(quote_id)
                assert len(venue_host.submissions(token=str(quote_id))) == 1
                assert [row["request"] for row in venue_host.jobs()] == [requests[key] for key in RUNS]
                installed = venue / "projects" / reviewed.revision / reviewed.project_id
                assert {name: (installed / name).read_bytes() for name in files} == files
                assert (venue / "stores" / reviewed.project_id).is_dir()
                assert set(restarted.inventory()) == {opened.venue, foreign}
                assert list((tmp_path / "venues").glob(".used-*")) == [tmp_path / "venues" / f".used-{opened.venue.id}"]

                def acknowledged_both():
                    collections = venue_host.session_status()["collections"]
                    return collections if len(collections) == 2 else None

                acknowledged = wait_until(acknowledged_both)
                local = SuccessView(ImmutableArtifactBlobProvider(reviewed.store_path))
                for item in submission.items:
                    ref = local.attempt_ref(item.job_id)
                    assert ref is not None and ref.sha256 == acknowledged[item.job_id]
                    assert not host.jobs(job_id=item.job_id)
            transfers = (tmp_path / "ssh-recover" / "trace").read_text().count("--server")
            app.state.remote_runs.mirror_held(app.state.job_service, app.state.project_folders)
            mirrored = {row["id"]: row for row in host.jobs()}
            for item in submission.items:
                row = mirrored[item.job_id]
                assert row["state"] == "succeeded" and row["data"]["manifest_root"] == str(reviewed.store_path)
            assert (tmp_path / "ssh-recover" / "trace").read_text().count("--server") == transfers
            assert restarted.close(quote_id).remaining == ()
    finally:
        restarted.provider.remove(opened.venue)
    assert restarted.inventory() == (foreign,)


@pytest.mark.real_process(
    "A controller process is killed after it acquires a machine, and its restart closes that machine when opening fails."
)
def test_recovered_opening_failure_closes_the_original_machine(tmp_path, monkeypatch, private_host):
    folders, foreign = _local_project(tmp_path, monkeypatch, private_host)
    quote_id = _kill_controller(tmp_path, "after-acquisition")
    challenges = []

    def attest(_launcher, challenge, _reason):
        challenges.append(challenge)
        return challenge

    app, restarted = _app(tmp_path, "refuse", attest)
    original = restarted.record(quote_id)
    assert original.phase == "opening" and original.venue is None
    assert _approval_row(restarted, quote_id) == (None, None)
    (owned,) = [item for item in restarted.inventory() if item.intent == original.launch.intent]

    with TestClient(app) as client:
        failure = wait_until(lambda: _approval_row(restarted, quote_id)[1])
        reply = client.post(f"{API}/approve", json={"quote": str(quote_id)})
        assert reply.status_code == 202 and reply.json() == {"session_id": str(quote_id)} and failure == REFUSED
        closed = restarted.record(quote_id)
        assert closed.phase == "closed" and closed.venue == owned
        assert closed.close_evidence is not None
        assert closed.close_evidence.owned == (owned,) and closed.close_evidence.remaining == ()
        assert restarted.inventory() == (foreign,)
        assert list((tmp_path / "venues").glob(".used-*")) == [tmp_path / "venues" / f".used-{owned.id}"]
        assert challenges == []

        revised = folders.read_plan(PROJECT, revision=None)

        def failed_rows():
            plan = client.get(API, params={"revision": revised.revision, "window_map": "true"})
            plan.raise_for_status()
            rows = [row for row in plan.json()["window_map"]["rows"] if row["key"] in [asdict(key) for key in RUNS]]
            return rows if len(rows) == len(RUNS) and all(row["status"] == "failed" for row in rows) else None

        wait_until(failed_rows)
        new_quote = client.post(f"{API}/quote", json={
            "revision": revised.revision, "target": PROFILE, "run_keys": [asdict(key) for key in RUNS],
        })
        new_quote.raise_for_status()
        next_id = new_quote.json()["id"]
        assert next_id != str(quote_id)
        assert client.post(f"{API}/approve", json={"quote": next_id}).status_code == 202
        assert len(challenges) == 1
        assert wait_until(lambda: _approval_row(restarted, next_id)[1]) == REFUSED
        assert restarted.inventory() == (foreign,)


if __name__ == "__main__":
    _first_controller(Path(sys.argv[1]), sys.argv[2])


def test_a_machine_that_is_still_opening_does_not_hold_up_the_next(tmp_path, monkeypatch):
    """Mistake: openings advance one after another, so a machine waiting for its pod leaves the next one unacquired."""
    provider = LocalVenueProvider(tmp_path / "venues")
    driver = SessionDriver(tmp_path / "controller", provider, verify_authorization=lambda _: None)
    profile = SessionTargetProfile(
        kind="session", id=PROFILE, label="Recovery machine", driver=provider.target,
        resources={"compute": 1}, lifecycle=KeepOpen(), maximum_microusd=90_000,
    )
    remote = StudioRemoteRuns(
        (profile,), (StudioVenue(driver, ENVIRONMENT, lambda *_: None, 90, lambda _: StudioVenueQuote(provider.rate)),),
        attest=lambda *_: None,
    )
    (openings,) = remote._openings.values()
    first, second = uuid4(), uuid4()
    second_acquired, first_released = threading.Event(), threading.Event()
    first_saw_second: list[bool] = []
    calls: list[UUID] = []

    def resume(_folders, session_id, **_kwargs):
        calls.append(session_id)
        if session_id == second:
            second_acquired.set()
            return
        first_saw_second.append(second_acquired.wait(HANG_SECONDS))
        first_released.wait(HANG_SECONDS)

    monkeypatch.setattr(openings, "pending", lambda: (first, second))
    monkeypatch.setattr(openings, "resume", resume)
    try:
        remote.advance_openings(None)
        assert wait_until(lambda: first_saw_second) == [True]
        remote.advance_openings(None)
        assert calls.count(first) == 1, "an opening already advancing is not started again"
    finally:
        first_released.set()
