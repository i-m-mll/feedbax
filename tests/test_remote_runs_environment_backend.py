"""A project served from its own environment uses the app's one owner of machines and custody."""

from contextlib import contextmanager, nullcontext
from http.cookiejar import CookieJar
import inspect
import json
import os
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.request import HTTPCookieProcessor, Request, build_opener
from uuid import UUID

import pytest
import uvicorn

from feedbax.application.project_writer import dump_text_project
from feedbax.backends import end_group
from feedbax.contracts.execution_target import KeepOpen, SessionTargetProfile
from feedbax.contracts.project import Project
from feedbax.contracts.project_io import ProjectConfiguration, project_declaration_name
from feedbax.desktop.attestation import DesktopApproval
from feedbax.desktop.backends import BackendRecord, OpenedFolder
from feedbax.desktop.control import _LocalConnection, call_ticket
from feedbax.desktop.remote_control import register_remote_runs_control
from feedbax.host import HostClient
from feedbax.orchestration.project_lock import ProjectLock
from feedbax.orchestration.repo_snapshot import seal_repo_snapshot
from feedbax.orchestration.session import SessionDriver
from feedbax.orchestration.session_jobs import SessionJobs
from feedbax.orchestration.venue_jobs import VenueJobs
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.project_environment import ENVIRONMENT_VARIABLE
from feedbax.project_folder import ProjectFolderLocation
from feedbax.web.app import create_app
from feedbax.web.services.remote_runs import StudioRemoteRuns, StudioVenue, StudioVenueQuote
from tests.support import external_method_witness
from tests.support.git_fixtures import run_fixture_git
from tests.support.hang import HANG_SECONDS
from tests.support.host import private_host as host_fixture, wait_until
from tests.support.managed_train_fixture import managed_train_project
from tests.support.session_venue import ENVIRONMENT, LocalVenueProvider
from tests.support.store_transport import loopback_store
from tests.test_run_project_runtime import _interpreter

host = host_fixture
PROJECT = "remote_probe_project"
PROFILE = "environment-machine"
PACKAGE = "remote_method_probe"


def _environment(repository: Path, hold: Path) -> Path:
    """A uv project whose package alone supplies the Train method; a Train holds while ``hold`` exists."""
    package = repository / "src" / PACKAGE
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("from . import methods  # noqa: F401\n")
    witness = inspect.getsource(external_method_witness)
    entry = "def adversarial(state, ctx):\n    _check_adversarial_allowed()\n"
    assert entry in witness
    (package / "methods.py").write_text(witness.replace(entry, entry + "    jax.debug.callback(_hold, ctx.step)\n") + f"""

def _hold(_step):
    deadline = time.monotonic() + {HANG_SECONDS}
    while Path({str(hold)!r}).exists():
        if time.monotonic() > deadline:
            raise TimeoutError("The test did not release the held Train")
        time.sleep(.05)
""")
    (repository / "pyproject.toml").write_text('[project]\nname = "remote-method-probe"\nversion = "0.1"\n')
    interpreter = _interpreter(repository / ".venv", package.parent)
    (site,) = (repository / ".venv/lib").glob("python*/site-packages")
    metadata = site / "remote_method_probe-0.1.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: remote-method-probe\nVersion: 0.1\n")
    (metadata / "entry_points.txt").write_text(f"[feedbax.plugins]\nprobe = {PACKAGE}\n")
    return interpreter


def _project(folder: Path, store: Path) -> None:
    raw = managed_train_project(batches=2).model_dump(mode="json", by_alias=True, exclude_unset=True)
    train = raw["steps"]["train"]["base"]["inline"]
    train.update(method=f"{PACKAGE}.adversarial", settings={"learning_rate": 0.03, "limit": 0.25}, seed=19)
    train["training_config"].update(batch_size=2)
    second = json.loads(json.dumps(raw["steps"]["train"]))
    second["label"] = "Second"
    second["base"]["inline"]["seed"] = 23
    raw["steps"]["second"] = second
    for name, data in dump_text_project(
        Project.model_validate(raw), ProjectConfiguration(project=PROJECT, store=str(store)),
    ).items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)


def _lock(root: Path) -> ProjectLock:
    source = root / "sealed"
    source.mkdir(parents=True)
    run_fixture_git(source, "init")
    (source / "pyproject.toml").write_text('[project]\nname = "sealed"\nversion = "0"\n')
    run_fixture_git(source, "add", "pyproject.toml")
    run_fixture_git(source, "commit", "-m", "Sealed fixture")
    snapshot = seal_repo_snapshot("sealed", source, snapshot_parent=root / "snapshots")
    return ProjectLock(project_dir=".", snapshot=snapshot.record, feedbax="0" * 40)


class _Server(uvicorn.Server):
    def capture_signals(self):
        return nullcontext()


@contextmanager
def _owner(app, address: Path):
    server = _Server(uvicorn.Config(app, uds=str(address), lifespan="on", log_level="warning"))
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    try:
        wait_until(lambda: server.started or not thread.is_alive())
        assert server.started
        yield
    finally:
        server.should_exit = True
        thread.join(HANG_SECONDS)


def _owner_get(address: Path, path: str):
    connection = _LocalConnection(address, timeout=HANG_SECONDS)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        assert response.status == 200, response.read()
        return json.load(response)
    finally:
        connection.close()


@contextmanager
def _project_backend(root: Path, interpreter: Path, environment: Path, location: ProjectFolderLocation, owner: Path):
    """The project's environment backend, as the app starts it, and a browser session in its window."""
    record = root / "backend.json"
    control = root / "backend.sock"
    with socket.socket() as listener, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        control.unlink(missing_ok=True)
        channel.bind(str(control))
        channel.listen()
        port = listener.getsockname()[1]
        BackendRecord(
            port=port, generation="fixture", session="fixture", frontend=root, preferences=root / "preferences.json",
            last_seen=root / "last-seen", folders=(OpenedFolder(path=location.path, identity=location.identity),),
            remote_runs=owner,
        ).write(record)
        process = subprocess.Popen(
            [str(interpreter), "-I", "-m", "feedbax.desktop.serve", "--fd", str(listener.fileno()),
             "--control-fd", str(channel.fileno()), "--owner", str(os.getpid()), "--desktop-record", str(record)],
            pass_fds=(listener.fileno(), channel.fileno()), process_group=0, cwd=environment,
            env=os.environ | {ENVIRONMENT_VARIABLE: str(environment)},
        )
    try:
        ticket = call_ticket(control, {
            "project_file": str(location.path / project_declaration_name(PROJECT)),
            "folder_identity": list(location.identity),
        }, timeout=HANG_SECONDS)["ticket"]
        origin = f"http://127.0.0.1:{port}"
        browser = build_opener(HTTPCookieProcessor(CookieJar()))
        exchange = Request(f"{origin}/_desktop/exchange", method="POST", headers={"Origin": origin, "X-Feedbax-Ticket": ticket})
        with browser.open(exchange, timeout=HANG_SECONDS) as response:
            assert response.headers["X-Feedbax-Project"] == location.project_id

        def call(path: str, body: dict | None = None):
            request = Request(
                f"{origin}/api{path}", method="GET" if body is None else "POST",
                data=None if body is None else json.dumps(body).encode(),
                headers={"Origin": origin, "content-type": "application/json"},
            )
            with browser.open(request, timeout=HANG_SECONDS) as response:
                return response.status, (json.loads(data) if (data := response.read()) else None)

        yield call
    finally:
        end_group(process)


@pytest.mark.round(
    "Two Studio backends, the app's and a project environment's with a Train method only it has, share one owner"
    " of a fake machine: quote, one approval, live rows, Stop, custody while the project backend is down, and Close."
)
def test_a_project_in_its_own_environment_trains_on_the_apps_machine(host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("FEEDBAX_WEB_DATA", str(tmp_path / "web"))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as short:
        _run(host, tmp_path, Path(short).resolve())


def _run(host: HostClient, tmp_path: Path, short: Path) -> None:
    hold = tmp_path / "hold"
    hold.touch()
    repository = tmp_path / "repository"
    interpreter = _environment(repository, hold)
    folder = repository / "project"
    store = (tmp_path / "results").resolve()
    _project(folder, store)
    location = ProjectFolderLocation.selected(folder)
    with pytest.raises(ModuleNotFoundError):
        __import__(PACKAGE)

    provider = LocalVenueProvider(tmp_path / "venues")
    challenges = []

    def native_proof(_launcher, challenge, _reason):
        challenges.append(challenge)
        return challenge

    approval = DesktopApproval(tmp_path / "approval.json", tmp_path / "launcher", native_proof=native_proof)
    driver = SessionDriver(tmp_path / "controller", provider, verify_authorization=approval.verify)
    transfer = loopback_store(tmp_path / "transfer", tmp_path / "ssh")
    sealed = []
    lock = _lock(tmp_path)

    def seal(root: Path) -> ProjectLock:
        sealed.append(root)
        return lock

    def jobs(driver, session_id):
        directory = provider.directory(driver.record(session_id).venue)
        return SessionJobs(driver, session_id, venue_jobs=VenueJobs(
            transfer.endpoint.connection, python=str(interpreter), cwd=repository, host_root=directory / "host",
            projects_root=directory / "projects", stores_root=directory / "stores",
        ))

    profile = SessionTargetProfile(
        kind="session", id=PROFILE, label="Environment machine", driver=provider.target,
        resources={"compute": 1}, lifecycle=KeepOpen(), maximum_microusd=900_000,
    )
    owner = StudioRemoteRuns((profile,), (StudioVenue(
        driver, ENVIRONMENT, jobs, 90, lambda request: StudioVenueQuote(provider.hourly_microusd(request)),
        seal_project=seal,
    ),), attest=approval)
    app = create_app(projects_dir=tmp_path / "app-projects", remote_runs=owner)
    register_remote_runs_control(app, owner, lambda: app.state.job_service)
    address = short / "service.sock"
    backend = short / "backend"
    backend.mkdir()
    rsyncs = lambda: transfer.rsync_calls()  # noqa: E731
    try:
        with _owner(app, address):
            with _project_backend(backend, interpreter, repository, location, address) as call:
                _, read = call(f"/projects/{location.project_id}")
                revision = read["revision"]
                _, plan = call(f"/projects/{location.project_id}/train-runs?revision={revision}&window_map=true")
                keys = [row["key"] for row in plan["window_map"]["rows"] if row["key"]["step"] in ("train", "second")]
                assert len(keys) == 2
                _, quote = call(f"/projects/{location.project_id}/train-runs/quote", {
                    "revision": revision, "target": PROFILE, "run_keys": keys,
                })
                assert sealed == [repository]
                status, _ = call(f"/projects/{location.project_id}/train-runs/approve", {"quote": quote["id"]})
                assert status == 202 and len(challenges) == 1

                live = {"starting", "running"}

                def running():
                    _, sessions = call("/sessions")
                    machine = next((item for item in sessions if item["id"] == quote["id"]), None)
                    if machine is None:
                        return None
                    _, snapshot = call(f"/jobs?project={location.project_id}")
                    rows = [job for job in snapshot["jobs"] if job["job_id"] in machine["job_ids"]]
                    return rows if len(rows) == 2 and all(row["status"] in live for row in rows) else None

                rows = {row["stage_id"]: row for row in wait_until(running)}
                machine = next(item for item in _owner_get(address, "/api/sessions") if item["id"] == quote["id"])
                assert set(machine["job_ids"]) == {row["job_id"] for row in rows.values()}
                _, window = call(f"/projects/{location.project_id}/train-runs?revision={revision}&window_map=true")
                shown = {row["key"]["step"]: row["status"] for row in window["window_map"]["rows"] if row["key"] in keys}
                assert shown.keys() == {"train", "second"} and set(shown.values()) <= live, shown

                stopped = rows["second"]["job_id"]
                status, reply = call("/jobs/stop", {"job_ids": [stopped], "mode": "force"})
                assert status == 202 and [item["error"] for item in reply] == [None]
                venue = driver.attach(UUID(quote["id"]))
                wait_until(lambda: venue.jobs(job_id=stopped)[0]["outcome"] is not None)

            trained = rows["train"]["job_id"]
            hold.unlink()
            collected = wait_until(lambda: venue.session_status()["collections"].get(trained))
            assert SuccessView(ImmutableArtifactBlobProvider(store)).attempt_ref(trained).sha256 == collected
            assert not host.jobs(job_id=trained)
            transfers = len(rsyncs())

            with _project_backend(backend, interpreter, repository, location, address) as call:
                (mirrored,) = wait_until(lambda: host.jobs(job_id=trained))
                assert mirrored["state"] == "succeeded"
                assert Path(mirrored["data"]["runtime"]) == interpreter
                assert len(rsyncs()) == transfers

                def result_shown():
                    _, window = call(f"/projects/{location.project_id}/train-runs?revision={revision}&window_map=true")
                    statuses = {row["key"]["step"]: row["status"] for row in window["window_map"]["rows"] if row["key"] in keys}
                    return statuses if statuses.get("train") == "succeeded" else None

                wait_until(result_shown)
                status, _ = call(f"/sessions/{quote['id']}/close", {})
                assert status == 204
                wait_until(lambda: driver.record(UUID(quote["id"])).phase == "closed")
                assert not [item for item in provider.inventory() if item.kind == "venue"]
    finally:
        for resource in provider.inventory():
            provider.remove(resource)
