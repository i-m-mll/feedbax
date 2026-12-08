"""RunPod controller path over injected HTTP and a local subprocess venue."""

from __future__ import annotations

import hashlib
import io
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tarfile
from contextlib import suppress
from dataclasses import asdict
from functools import partial
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.execution_target import SessionTargetProfile, attempt_target
from feedbax.contracts.jobs import GPU_COMPUTE_SLOTS
from feedbax.contracts.project import Project
from feedbax.application.project_writer import dump_text_project
from feedbax.contracts.project_io import ProjectConfiguration
from feedbax.host.protocol import HostError
from feedbax.jobs import JobService
from feedbax.orchestration.repo_snapshot import seal_repo_snapshot
from feedbax.orchestration.repo_tree import snapshot_tree_identity
from feedbax.orchestration.runpod import SubprocessRunPodTransport
from feedbax.orchestration.runpod_cutoff import NativeRunPodCutoff
from feedbax.orchestration.runpod_session import RunPodEnvironment, RunPodSessionProvider
from feedbax.orchestration.runpod_session_provider import RunPodAcquisition, SshIdentity
from feedbax.orchestration.session import KeepOpen, SessionDriver, SessionError, SessionRequest
from feedbax.orchestration.targets import TargetRegistry
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.application.bundle import new_application_registry_bundle
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.remote_runs import StudioRemoteRuns, StudioVenue, StudioVenueQuote, remote_opening_rows
from tests.support.checked_runs import whole_train_runs
from tests.support.runpod_native import ACCOUNT_KEY, NativeLoopbackRunPod
from tests.support.runpod_session import runpod_platform, runpod_resources
from tests.support.session_venue import verify_authorization
from tests.test_document_train_pair import authored_documents, document_project
from tests.test_session_rehearsal import EVALUATE, ISSUER_KEY, PROJECT, TRAIN, _authorization, _jobs, _terminal_without_rpc
from tests.support.host import wait_until
from tests.support.hang import HANG_SECONDS



def _loopback_ssh(path, *, gate, lost_reply, trace, resources, login, authorized):
    path.write_text(f"""#!{sys.executable}
import os
from pathlib import Path
from types import SimpleNamespace
import shlex
import subprocess
import sys

arguments = sys.argv[1:]
if "root@127.0.0.1" in arguments:
    position = arguments.index("root@127.0.0.1")
    options = arguments[:position]
else:
    position = arguments.index("127.0.0.1")
    assert arguments[position - 2:position] == ["-l", "root"]
    options = arguments[:position - 2]
assert "StrictHostKeyChecking=yes" in options and "IdentitiesOnly=yes" in options and "2222" in options
identity = options[options.index("-i") + 1]
offered = subprocess.run(["ssh-keygen", "-y", "-f", identity], capture_output=True, text=True, check=True).stdout
assert " ".join(offered.split()[:2]) in Path({str(authorized)!r}).read_text().splitlines()
forwarded = shlex.split(" ".join(arguments[position + 1:]))
with open({str(trace)!r}, "a") as log:
    log.write(("rsync" if "--server" in forwarded else " ".join(forwarded[:3])) + "\\n")
if forwarded[0] == "nvidia-smi":
    print({f'{resources.gpu_id}, {resources.min_driver_major}.86.10, 8.9, GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee'!r})
    sys.exit(0)
if "-m" in forwarded and "feedbax.host" in forwarded and "attach" in forwarded:
    assert "-n" not in options
    if Path({str(gate)!r}).is_file():
        sys.exit(74)
os.chdir({str(login)!r})
os.environ["UV_OFFLINE"] = "true"
os.environ.pop("PYTHONPATH", None)
os.environ.pop("PYTHONDONTWRITEBYTECODE", None)
if "feedbax.orchestration.venue_jobs" in forwarded and Path({str(lost_reply)!r}).exists():
    result = subprocess.run(forwarded, input=sys.stdin.buffer.read(), capture_output=True, check=True)
    assert b'"value"' in result.stdout
    Path({str(lost_reply)!r}).unlink()
    sys.exit(74)
os.execvp(forwarded[0], forwarded)
""")
    path.chmod(0o700)


def _terminate_local_venue(venue):
    if not venue.exists():
        return
    (venue / "ready").unlink(missing_ok=True)
    rows = subprocess.check_output(["ps", "-axo", "pid=,command="], timeout=HANG_SECONDS, text=True)
    for line in rows.splitlines():
        pid, _, command = line.strip().partition(" ")
        watchdog = f"watchdog.py --config {venue / 'watchdog.json'}"
        host = f"-m feedbax.host --root {venue / 'host'} serve --require-session"
        if watchdog in command or host in command:
            with suppress(ProcessLookupError):
                os.kill(int(pid), signal.SIGTERM)
    for directory, _, _ in os.walk(venue):
        Path(directory).chmod(0o700)
    shutil.rmtree(venue)


@pytest.fixture(scope="module")
def release_venue(tmp_path_factory):
    """This checkout's sealed venue source and the Feedbax wheel built from it, as a release carries them."""
    parent = tmp_path_factory.mktemp("release-venue")
    snapshot = seal_repo_snapshot(
        "feedbax", Path(__file__).resolve().parents[1], snapshot_parent=parent / "snapshots",
        exclude_gitlinks=("vendor/window-shell",),
    )
    subprocess.run(
        ["uv", "build", "--wheel", "--offline", "--out-dir", str(parent / "dist"), str(snapshot.staging_root)],
        env=os.environ | {"VIRTUAL_ENV": ""}, check=True, capture_output=True, timeout=HANG_SECONDS,
    )
    (built,) = (parent / "dist").glob("feedbax-*.whl")
    (parent / "wheel").mkdir()
    return snapshot, built.rename(parent / "wheel" / built.name)


@pytest.fixture(scope="module")
def uv_release(tmp_path_factory):
    """This Mac's uv in a release archive at a local URL, as a machine fetches it, and the binary's SHA-256."""
    uv = shutil.which("uv")
    assert uv is not None
    binary = Path(uv).resolve().read_bytes()
    archive = tmp_path_factory.mktemp("uv-release") / "uv.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=1) as package:
        member = tarfile.TarInfo("uv-x86_64-unknown-linux-gnu/uv")
        member.size, member.mode = len(binary), 0o755
        package.addfile(member, io.BytesIO(binary))
    return archive.as_uri(), hashlib.sha256(binary).hexdigest()


@pytest.fixture
def native_execution(tmp_path, release_venue, uv_release):
    controller = tmp_path / "controller"
    workspace = tmp_path / "venue-workspace"
    login = tmp_path / "ssh-login"
    login.mkdir()
    resources = runpod_resources()
    venue = workspace / "feedbax-sessions" / NativeLoopbackRunPod.pod_id
    fake = NativeLoopbackRunPod(
        resources, workspace=workspace, scratch=tmp_path,
        on_delete=lambda pod_id: _terminate_local_venue(venue) if pod_id == fake.pod_id else None,
    )
    gate, trace = tmp_path / "sshd-link-down", tmp_path / "ssh.trace"
    ssh, lost_reply = tmp_path / "injected-ssh", tmp_path / "lost-admission-reply"
    _loopback_ssh(ssh, gate=gate, lost_reply=lost_reply, trace=trace, resources=resources, login=login,
                  authorized=fake.login_ssh / "authorized_keys")
    uv = shutil.which("uv")
    assert uv is not None
    uv_version = subprocess.check_output([uv, "--version"], text=True, timeout=HANG_SECONDS).split()[1]
    snapshot, wheel = release_venue
    uv_url, uv_sha256 = uv_release
    environment = RunPodEnvironment(
        platform=runpod_platform(), workspace=str(workspace), bootstrap_python=sys._base_executable,
        uv_url=uv_url, uv_sha256=uv_sha256, uv_version=uv_version,
        snapshot=snapshot.record, feedbax_wheel_sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),
        backend="cpu", extras=("web",),
    )
    with fake.serve_scoped() as origin:
        acquisition = RunPodAcquisition(
            controller / "provider", SubprocessRunPodTransport(http_transport=httpx.MockTransport(fake.handle)),
            api_key=ACCOUNT_KEY, identity=SshIdentity.ensure(tmp_path / "control" / "ssh"),
            running_cutoff=NativeRunPodCutoff(str(workspace), sys._base_executable, _test_origin=origin),
            ssh_executable=str(ssh),
        )
        provider = RunPodSessionProvider(
            acquisition, environment, snapshot, feedbax_wheel=wheel, lock_uv=Path(uv),
        )
        verifier = partial(verify_authorization, key=ISSUER_KEY)
        driver = SessionDriver(controller / "sessions", provider, verify_authorization=verifier)
        try:
            yield SimpleNamespace(controller=controller, venue=venue, resources=resources, fake=fake,
                                  gate=gate, trace=trace, lost_reply=lost_reply, environment=environment,
                                  provider=provider, verifier=verifier, driver=driver)
        finally:
            _terminate_local_venue(venue)


@pytest.mark.real_process(
    "Studio opens a venue through the real pod entrypoint, a real `uv sync` into the venue "
    "environment and the watchdog's Host."
)
def test_approved_runpod_offer_opens_in_another_region_and_projects_its_stages(
    host, native_execution, monkeypatch,
):
    run = native_execution
    provider, driver, fake = run.provider, run.driver, run.fake
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    projects = run.controller / "projects"
    for name, data in dump_text_project(
        Project.model_validate(document_project(authored_documents(), evaluation=True)),
        ProjectConfiguration(project=PROJECT, store=str(run.controller / "results")),
    ).items():
        target = projects / PROJECT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    folders = ProjectFolderService(projects)
    reviewed = folders.read_plan(PROJECT, revision=None)
    profile = SessionTargetProfile(
        kind="session", id="runpod-witness", label="RunPod witness", driver=provider.target,
        resources=run.resources.model_dump(mode="json"), lifecycle=KeepOpen(), maximum_microusd=750_000,
    )
    acquire, endpoint = provider.acquire, provider.acquisition.endpoint
    release_create, release_ssh = Event(), Event()

    def delayed_create(launch):
        assert release_create.wait(HANG_SECONDS)
        return acquire(launch)

    def delayed_ssh(resource, **kwargs):
        if kwargs.get("opening"):
            assert release_ssh.wait(HANG_SECONDS)
        return endpoint(resource, **kwargs)

    def review_quote(request):
        provider.review_quote(request)
        return StudioVenueQuote(provider.hourly_microusd(request))

    monkeypatch.setattr(provider, "acquire", delayed_create)
    monkeypatch.setattr(provider.acquisition, "endpoint", delayed_ssh)
    remote = StudioRemoteRuns(
        (profile,), (StudioVenue(driver, run.environment.digest, provider.jobs, 120, review_quote),),
        attest=lambda quote, request: _authorization(request, expires_at_ms=quote.expires_at_ms),
    )
    path = f"/api/projects/{PROJECT}/train-runs"
    with TestClient(create_app(projects_dir=projects, remote_runs=remote)) as client:
        quote = client.post(f"{path}/quote", json={
            "revision": reviewed.revision, "target": profile.id, "run_keys": [asdict(TRAIN)],
        })
        quote.raise_for_status()
        session_id = quote.json()["id"]
        assert not fake.pods and not fake.secrets

        def projected_stage(stage):
            return any(
                row["key"] == asdict(TRAIN) and row["status"] == "starting" and row.get("opening_step") == stage
                for row in whole_train_runs(client, PROJECT, reviewed.revision)["window_map"]["rows"]
            )

        def activity_with_region():
            response = client.get("/api/sessions")
            response.raise_for_status()
            return next((machine for machine in response.json()
                         if machine["id"] == session_id and machine.get("region")), None)

        try:
            accepted = client.post(f"{path}/approve", json={"quote": session_id})
            assert accepted.status_code == 202
            wait_until(lambda: projected_stage("acquiring"))
            release_create.set()
            wait_until(lambda: projected_stage("connecting"))
            release_ssh.set()
            machine = wait_until(activity_with_region)
            assert machine["region"] == "EU-TEST-2"
            observations = machine["opening_observations"]
            steps = [item["step"] for item in observations]
            assert list(dict.fromkeys(steps)) == ["acquiring", "connecting", "copying", "installing", "starting_host"]
            assert observations[steps.index("copying") - 1]["venue"]["ssh"] == "answered"
            opened = driver.record(UUID(session_id))
            assert opened.realization.probe["placement"]["region"] == "EU-TEST-2"
            assert opened.realization.probe["placement"]["realized_hourly_usd"] == 0.75
            assert "dataCenterIds" not in fake.created_pod
            assert fake.requests.count(("POST", "/v2/pods")) == 1
        finally:
            release_create.set()
            release_ssh.set()


@pytest.mark.real_process(
    "A local RunPod rehearsal installs the project's lock and the wheel built at its sealed commit beside Studio's "
    "Feedbax wheel, and trains with it."
)
def test_remote_train_syncs_the_project_lock_at_the_quoted_commit(host, native_execution, monkeypatch):
    from feedbax.persistence.train_metrics import read_final_train_metrics
    from feedbax.project_environment import ENVIRONMENT_VARIABLE
    from tests.support.git_fixtures import run_fixture_git
    from tests.support.managed_train_fixture import managed_train_project

    run = native_execution
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    feedbax_root = Path(__file__).resolve().parents[1]
    feedbax_commit = run_fixture_git(feedbax_root, "rev-parse", "HEAD").strip()
    locked_commit = run_fixture_git(feedbax_root, "rev-parse", "HEAD~1").strip()
    mirror = run.controller / "feedbax-mirror.git"
    run_fixture_git(feedbax_root, "clone", "--quiet", "--bare", "--shared", str(feedbax_root), str(mirror))
    repository = run.controller / "custom-source"
    project = repository / "method-package"
    module = project / "remote_method_probe" / "__init__.py"
    module.parent.mkdir(parents=True)
    (repository / ".gitignore").write_text("__pycache__/\n")
    (project / "pyproject.toml").write_text(f'''[project]
name = "remote-method-probe"
version = "0.1"
requires-python = ">=3.12"

[project.entry-points."feedbax.plugins"]
probe = "remote_method_probe"

[dependency-groups]
remote = ["feedbax[web]"]
dev = ["pytest"]

[tool.uv.sources]
feedbax = {{ git = "{mirror.as_uri()}", rev = "{locked_commit}", group = "remote" }}

[build-system]
requires = ["uv_build>=0.7,<1"]
build-backend = "uv_build"

[tool.uv.build-backend]
module-root = ""
''')
    original = '''import jax.numpy as jnp
from pydantic import BaseModel
from feedbax.training.methods import Metric, TrainingState, training_method

class Settings(BaseModel):
    pass

def init(settings, model, key):
    return TrainingState(model)

@training_method(settings=Settings, init=init, metrics=(Metric("package_value", "Package value"),))
def observe(state, ctx):
    return state, {"package_value": jnp.asarray(27.5)}
'''
    module.write_text(original)
    subprocess.run(
        ["uv", "lock", "--python", sys.executable], cwd=project, env=os.environ | {"VIRTUAL_ENV": ""},
        check=True, capture_output=True, text=True, timeout=HANG_SECONDS,
    )
    run_fixture_git(repository, "init")
    run_fixture_git(repository, "add", ".")
    run_fixture_git(repository, "commit", "-m", "Locked training method")
    commit = run_fixture_git(repository, "rev-parse", "HEAD").strip()

    site = run.controller / "package-site"
    subprocess.run(
        ["uv", "pip", "install", "--offline", "--no-deps", "--target", str(site), "--editable", str(project)],
        check=True, capture_output=True, text=True, timeout=HANG_SECONDS,
    )
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.syspath_prepend(str(project))
    monkeypatch.setenv(ENVIRONMENT_VARIABLE, str(project))

    raw = managed_train_project(batches=1).model_dump(mode="json", by_alias=True, exclude_unset=True)
    authored = raw["steps"]["train"]["base"]["inline"]
    authored.update(method="remote_method_probe.observe", settings={})
    projects = run.controller / "projects"
    for name, data in dump_text_project(
        Project.model_validate(raw), ProjectConfiguration(project=PROJECT, store="results"),
    ).items():
        path = projects / PROJECT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    provider = run.provider
    profile = SessionTargetProfile(
        kind="session", id="runpod-witness", label="RunPod witness", driver=provider.target,
        resources=run.resources.model_dump(mode="json"), lifecycle=KeepOpen(), maximum_microusd=750_000,
    )
    quote_requests = []

    def review_quote(request):
        quote_requests.append(request)
        provider.review_quote(request)
        return StudioVenueQuote(provider.hourly_microusd(request))

    venue = StudioVenue(
        run.driver, run.environment.digest, provider.jobs, 120, review_quote, seal_project=provider.seal_project,
    )
    remote = StudioRemoteRuns((profile,), (venue,),
        attest=lambda quote, request: _authorization(request, expires_at_ms=quote.expires_at_ms),
    )
    try:
        with TestClient(create_app(projects_dir=projects, remote_runs=remote)) as client:
            reviewed = client.app.state.project_folders.read_plan(PROJECT, revision=None)
            (train,) = reviewed.plan.runs
            assert train.admission_problem is None and train.metric_names == {"package_value"}
            route = f"/api/projects/{PROJECT}/train-runs"
            body = {"revision": reviewed.revision, "target": profile.id, "run_keys": [asdict(TRAIN)]}
            module.write_text(original.replace("27.5", "99.0"))
            dirty = client.post(f"{route}/quote", json=body)
            assert dirty.status_code == 409 and not quote_requests and not run.fake.pods

            module.write_text(original)
            quote = client.post(f"{route}/quote", json=body)
            assert quote.status_code == 200, quote.text
            (request,) = quote_requests
            assert request.project is not None
            assert (request.project.project_dir, request.project.snapshot.commit, request.project.feedbax) == (
                "method-package", commit, feedbax_commit,
            )
            module.write_text(original.replace("27.5", "99.0"))
            shutil.rmtree(mirror)
            approved = client.post(f"{route}/approve", json={"quote": quote.json()["id"]})
            assert approved.status_code == 202, approved.text

            def terminal():
                opening = remote_opening_rows(remote.state(), reviewed).get(TRAIN)
                assert opening is None or opening.status != "failed", opening.reason if opening else None
                return _terminal_without_rpc(run.venue / "host" / "host.sqlite", count=1)

            settled = wait_until(terminal)
            assert [row[1] for row in settled] == ["succeeded"], settled
            record = run.driver.record(request.id)
            assert record.realization.probe["project"] == request.project.model_dump(mode="json")
            installed = subprocess.check_output([
                str(run.venue / "venv" / "bin" / "python"), "-I", "-c",
                "from feedbax.revision import resolve_feedbax_revision; print(resolve_feedbax_revision())",
            ], text=True, timeout=HANG_SECONDS).strip()
            assert installed == feedbax_commit
            imported = subprocess.run([
                str(run.venue / "venv" / "bin" / "python"), "-I", "-c",
                "import importlib.util, remote_method_probe; print(importlib.util.find_spec('pytest') is None)",
            ], cwd=run.controller, capture_output=True, text=True, timeout=HANG_SECONDS)
            assert imported.stdout.strip() == "True", imported.stderr
            session = provider.jobs(run.driver, request.id)
            assert session.host.policy()["compute"] == GPU_COMPUTE_SLOTS
            assert record.realization.probe["placement"]["compute_slots"] == GPU_COMPUTE_SLOTS
            (job,) = session.host.jobs_snapshot()["jobs"]
            store = ImmutableArtifactBlobProvider(run.venue / "stores" / reviewed.project_id)
            ref = ContentObjectRef.model_validate(job["outcome"]["store_success"])
            receipt = SuccessView(store).read_owned_success(ref).receipt
            assert read_final_train_metrics(store, receipt, train.request_id)("package_value") == 27.5
    finally:
        _terminate_local_venue(run.venue)
        sys.modules.pop("remote_method_probe", None)


@pytest.mark.real_process(
    "A saved plan runs real Train and Evaluate workers in a venue built by a real `uv sync`, "
    "and is collected over SSH."
)
def test_runpod_saved_plan_uses_real_venue_paths_and_collects_over_ssh(host, native_execution):
    run = native_execution
    controller, venue, fake = run.controller, run.venue, run.fake
    gate, trace, lost_reply = run.gate, run.trace, run.lost_reply
    provider, driver, verifier = run.provider, run.driver, run.verifier
    profile = SessionTargetProfile(
        kind="session", id="runpod-witness", label="RunPod witness", driver=provider.target,
        resources=run.resources.model_copy(update={"compute_slots": 6}).model_dump(mode="json"),
        lifecycle=KeepOpen(), maximum_microusd=750_000,
    )
    targets = TargetRegistry((profile,), (provider,))
    request = targets.session_request(profile.id, session_id=uuid4(), environment=run.environment.digest)
    quote = provider.acquisition.review_quote(request)
    assert quote["gpu_hourly_usd"] == 0.75 and quote["ephemeral_disk_gb"] == 40
    assert quote["authorized_total_hourly_microusd"] == run.resources.hourly_microusd
    assert not fake.pods and not fake.secrets
    authorization = _authorization(request)
    adoption = secrets.token_urlsafe()
    with pytest.raises(SessionError):
        driver.open(request.model_copy(update={"profile": "runpod-other"}), authorization, adoption_token=adoption)
    assert all(method != "POST" for method, _ in fake.requests)
    local_folders = ProjectFolderService(controller / "projects")
    project_root = local_folders.root / PROJECT
    local_store = project_root / "local-results"
    for name, data in dump_text_project(
        Project.model_validate(document_project(authored_documents(), evaluation=True)),
        ProjectConfiguration(project=PROJECT, store=str(local_store)),
    ).items():
        target = project_root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    approved = local_folders.read_plan(PROJECT, revision=None)
    assert approved.store_path == local_store
    project_id = approved.project_id
    approved_files = local_folders.read_authored_snapshot(project_id, revision=approved.revision).files

    opened = driver.open(request, authorization, adoption_token=adoption)
    assert fake.boot_armed.is_file()
    assert opened.realization.probe["running_cutoff"] == {
        "version": 1, "pod_id": fake.pod_id, "intent": opened.launch.intent, "ends_at_ms": opened.launch.ends_at_ms,
    }
    assert opened.realization.probe["probe_result"] == 5
    assert opened.realization.probe["python"] == str(venue / "venv" / "bin" / "python")
    assert not provider.supports_suspension
    seal = run.environment.snapshot
    assert snapshot_tree_identity(venue / "repo") == (seal.content_sha256, seal.file_count)
    session = provider.jobs(driver, request.id)
    assert session.host.policy()["compute"] == 6
    assert opened.realization.probe["placement"]["compute_slots"] == 6

    def submit_to_venue(selected, folders, reviewed, *, run_keys, token, reuse_completed):
        assert selected == profile and not reuse_completed
        return session.delegate(folders, reviewed, run_keys=run_keys, token=token)

    typed_jobs = JobService(
        host, new_application_registry_bundle(), targets=targets, submit_session=submit_to_venue,
    )
    lost_reply.touch()
    with pytest.raises(OSError, match="exited 74"):
        typed_jobs.submit_plan(local_folders, approved, target=profile.id,
                               run_keys=(TRAIN, EVALUATE), token="saved-chain")
    assert not lost_reply.exists()
    changed_file = next(name for name in approved_files if name.endswith(".json"))
    (project_root / changed_file).write_bytes(approved_files[changed_file] + b"\n")
    assert local_folders.read_plan(project_id, revision=None).revision != approved.revision
    gate.touch()
    rows = wait_until(lambda: _terminal_without_rpc(venue / "host" / "host.sqlite"))
    assert [row[1] for row in rows] == ["succeeded", "succeeded"], rows
    gate.unlink()

    reconnected = provider.jobs(driver, request.id)
    reconnected.replay(local_folders)
    submitted = reconnected.delegate(
        local_folders, approved, run_keys=(TRAIN, EVALUATE), token="saved-chain",
    )
    assert all(item.disposition == "admitted" for item in submitted.items), submitted.items
    assert submitted.project_id == project_id
    assert submitted.target == opened.placement and submitted.target.profile == profile.id
    saved = venue / "projects" / approved.revision / project_id
    assert {name: (saved / name).read_bytes() for name in approved_files} == approved_files
    first = session.poll(limit=1)
    second = reconnected.poll(limit=1)
    assert second["events"][0]["cursor"] > first["cursor"]
    assert reconnected.delegate(
        local_folders, approved, run_keys=(TRAIN, EVALUATE), token="saved-chain",
    ) == submitted
    train_id, evaluate_id = (item.job_id for item in submitted.items)
    venue_rows = reconnected.host.jobs_snapshot(include_launch=True)["jobs"]
    assert len(venue_rows) == 2
    assert all(row["project"] == project_id for row in venue_rows)
    assert all(attempt_target(row["data"]["target"]) == opened.placement for row in venue_rows)
    assert all(row["launch"]["argv"] == [opened.realization.probe["python"]] for row in venue_rows)
    venue_store_path = venue / "stores" / project_id
    assert all(row["data"]["manifest_root"] == str(venue_store_path) for row in venue_rows)
    train_row, evaluate_row = venue_rows
    (edge,) = evaluate_row["edges"]
    assert edge["job_id"] == train_id and edge["authenticated_completion"]
    assert edge["binding"]["terminal"]["receipt"] == train_row["outcome"]["store_success"]

    original = []
    venue_store = ImmutableArtifactBlobProvider(venue_store_path)
    for row in venue_rows:
        ref = ContentObjectRef.model_validate(row["outcome"]["store_success"])
        original.append((ref, venue_store.get_object(ref)))
    assert len(original) == 2
    assert reconnected.host.session_status()["pending"]

    gate.touch()
    local_jobs = _jobs(host)
    copied = reconnected.collect_project(approved, observed_only=True)
    assert {item.attempt_id for item in copied} == {train_id, evaluate_id}
    gate.unlink()
    assert set(reconnected.host.session_status()["pending"]) == {train_id, evaluate_id}
    assert reconnected.collect_project(approved) == copied
    assert not reconnected.host.session_status()["pending"]
    assert "rsync" in trace.read_text().splitlines()
    assert snapshot_tree_identity(venue / "repo") == (seal.content_sha256, seal.file_count)

    adopted = SessionDriver(controller / "adopted", provider, verify_authorization=verifier)
    assert adopted.adopt(request, authorization, adoption_token=adoption).epoch == 1
    with pytest.raises(HostError) as stale:
        driver.close(request.id)
    assert stale.value.code == "session_fenced"
    foreign = {"id": "foreign-pod", "name": "another user's job"}
    fake.pods["foreign-pod"] = foreign
    close = adopted.close(request.id)
    assert {item.kind for item in close.owned} == {"venue", "secret"}
    assert not close.remaining
    assert fake.pods == {"foreign-pod": foreign}
    assert not venue.exists()

    destination = ImmutableArtifactBlobProvider(local_store)
    assert [(ref, destination.get_object(ref)) for ref, _ in original] == original
    view = SuccessView(destination)
    assert all(view.read_owned_success(ref).receipt.target == opened.placement for ref, _ in original)
    recorded = view.read_owned_success(view.attempt_ref(evaluate_id)).receipt
    subject = recorded.inputs["subject"][0].evaluation_subject
    assert subject.terminal_receipt == original[0][0]
    assert subject.terminal_checkpoint.run_id == train_id
    result = local_jobs.read_evaluation_result(store=local_store, job_id=evaluate_id)
    with result.open_states(verify=True) as states:
        assert states.descriptor.dimensions["checkpoint"] == 1



@pytest.mark.real_process(
    "A venue built by a real `uv sync` removes its own pod at an 18 s cutoff after its Host and"
    " controller detach."
)
def test_runpod_native_cutoff_removes_only_its_pod_after_host_and_controller_detach(native_execution):
    run = native_execution
    driver, fake = run.driver, run.fake
    # An 18 s machine is created only when its pod may take less than that to open.
    resources = run.resources.model_copy(update={"startup_seconds": 10})
    request = SessionRequest(
        id=uuid4(), target=run.provider.target, resources=resources.model_dump(mode="json"),
        environment=run.environment.digest, lifecycle=KeepOpen(), maximum_microusd=3_750,
    )
    opened = driver.open(request, _authorization(request), adoption_token=secrets.token_urlsafe())
    assert opened.launch.ends_at_ms - opened.launch.acquired_at_ms == 18_000
    assert run.fake.boot_armed.is_file()
    assert opened.realization.probe["running_cutoff"]["ends_at_ms"] == opened.launch.ends_at_ms
    foreign = {"id": "other-pod", "name": "unrelated run"}
    fake.pods[foreign["id"]] = foreign
    fake.refuse_delete_once = True
    pid = driver.attach(request.id).ping()["pid"]
    # Disable this fixture's Host readiness so the watcher cannot replace the killed daemon.
    (run.venue / "ready").unlink()
    os.kill(pid, signal.SIGKILL)
    fake.controller_attached = False
    wait_until(lambda: any(method == "GET" and status == 404 for method, _, status, _ in fake.scoped_requests))
    assert fake.pods == {foreign["id"]: foreign}
    requests = [(status, when) for method, path, status, when in fake.scoped_requests
                if method == "DELETE" and path == f"/v2/pods/{fake.pod_id}"]
    assert [status for status, _ in requests] == [503, 204]
    assert all(when >= opened.launch.ends_at_ms for _, when in requests)
    assert not run.venue.exists()

    # The detached venue uses only its pod key, leaving its account-level boot secret.
    assert fake.secret_id in fake.secrets
    fake.controller_attached = True
    close = driver.close(request.id)
    assert {item.kind for item in close.owned} == {"venue", "secret"}
    assert not close.remaining and not fake.secrets
    assert fake.pods == {foreign["id"]: foreign}
