"""An installed Studio binds native windows to the right environment."""

from contextlib import contextmanager
from http.cookiejar import CookieJar
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
from urllib.error import URLError
from urllib.request import HTTPCookieProcessor, Request, build_opener

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
import uvicorn

from feedbax.backends import end_group, rules_process
from feedbax.desktop import backends
from feedbax.desktop.backends import BackendRecord, Backends
from feedbax.desktop.control import Endpoint, _LocalConnection, call, call_ticket
from feedbax.desktop.release import AppPaths
from feedbax.desktop.transport import DesktopTransport
from feedbax.host import HostClient
from feedbax.host.io import OWNER_ENV
from feedbax.project_environment import EnvironmentFailure, EnvironmentFault, UvProject, environment_root
from feedbax.project_folder import ProjectFolderLocation
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.environment_project import OPERATION, PACKAGE_SOURCE, analysis_step, environment_project
from tests.support.hang import HANG_SECONDS
from tests.support.host import wait_until
from tests.test_run_project_runtime import _fake_uv, _interpreter, _uv_project


@pytest.fixture
def studio_root():
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as workspace:
        yield Path(workspace).resolve()


def test_the_native_open_uses_one_origin_per_environment_without_opening_a_refused_lock(tmp_path, studio_root, monkeypatch):
    """Caught: windows plan in the app's environment, or opening one environment replaces another."""
    paths = AppPaths.resolve(instance_root=studio_root)
    paths.control.mkdir(parents=True, mode=0o700)
    studio = tmp_path / "frontend"
    studio.mkdir()
    release = SimpleNamespace(resource={"studio": studio, "python": Path(sys.executable), "uv": tmp_path / "uv"}.__getitem__)
    sources = tmp_path / "sources"

    def folder(env, name):
        repo = sources / env
        project = repo / name
        project.mkdir(parents=True)
        (repo / "pyproject.toml").touch()
        (project / f"{name}.feedbax").write_text('{"schema_version":"feedbax.project.v1","store":"results"}')
        return project

    first, second = folder("one", "first"), folder("one", "second")
    other, stale = folder("two", "other"), folder("stale", "stale")
    reason = "fixture dependency is missing from the lock"

    def resolve(project, **_):
        root = environment_root(project)
        if root == stale.parent:
            return EnvironmentFailure(EnvironmentFault.LOCK_STALE, root, reason)
        return UvProject(root, Path(sys.executable), tmp_path / "feedbax")

    started = []
    expected = {folder.name: ProjectFolderLocation.selected(folder) for folder in (first, second, other)}

    class Process:
        def __init__(self, _, root):
            started.append(Path(root))

        def wait(self):
            return None

        def close(self):
            pass

    def represented(path, action, *, body, timeout):
        record = BackendRecord.read(path.with_suffix(".json"))
        (match,) = (value for value in expected.values() if value.project_id == body["project_id"])
        assert body["generation"] == record.generation
        return {"declaration": str(match.path / (match.path.name + ".feedbax"))}

    def respond(path, body, *, timeout):
        record = BackendRecord.read(path.with_suffix(".json"))
        declaration = Path(body["project_file"])
        assert declaration.parent in {folder.path for folder in record.folders}
        return {
            "state": "ready", "ticket": "issued", "origin": f"http://127.0.0.1:{record.port}",
            "generation": record.generation,
        }

    monkeypatch.setattr(backends, "project_environment", resolve)
    monkeypatch.setattr(backends, "require_matching_host", lambda host: None)
    monkeypatch.setattr(backends, "BackendProcess", Process)
    monkeypatch.setattr(backends, "call_control", represented)
    monkeypatch.setattr(backends, "call_ticket", respond)
    supervisor = Backends(paths, release, lambda _: None)
    app = FastAPI()
    app.state.project_folders = ProjectFolderService(tmp_path / "projects")
    endpoint = Endpoint.create(32111)
    transport = DesktopTransport(app, endpoint)
    transport.register_ticket_route(lambda: False, backends=supervisor)

    async def unix(scope, receive, send):
        await transport({**scope, "server": ("/fixture/service.sock", None)}, receive, send)

    try:
        with TestClient(unix, base_url="http://localhost") as client:
            def open_folder(path):
                return client.post("/_desktop/ticket", json={"project_folder": str(path)})

            a, b, c = (open_folder(path) for path in (first, second, other))
            assert [reply.status_code for reply in (a, b, c)] == [200, 200, 200]
            def terminal(reply):
                return json.loads(reply.text.splitlines()[-1])

            aa, bb, cc = (terminal(reply) for reply in (a, b, c))
            assert aa["origin"] == bb["origin"]
            assert len({aa["origin"], cc["origin"], endpoint.origin}) == 3
            reopened = client.post("/_desktop/ticket", json={"project_id": expected["first"].project_id})
            assert reopened.status_code == 200 and terminal(reopened)["origin"] == aa["origin"]
            opened_file = client.post("/_desktop/ticket", json={"project_file": str(second / "second.feedbax")})
            assert opened_file.status_code == 200 and terminal(opened_file)["origin"] == aa["origin"]
            refused = open_folder(stale)
            assert refused.status_code == 200
            assert terminal(refused) == {"state": "refused", "fault": "lock_stale"}
            assert started == [first.parent, other.parent]
            represented = client.post("/_desktop/represented-project", json={
                "project_id": expected["first"].project_id, "folder_identity": expected["first"].identity,
                "generation": aa["generation"],
            })
            assert represented.json()["declaration"] == str(first / "first.feedbax")
    finally:
        supervisor.close()


@contextmanager
def _ticket_socket(path: Path, transport: DesktopTransport):
    server = uvicorn.Server(uvicorn.Config(transport, lifespan="off", access_log=False))
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(path))
        listener.listen()
        thread = Thread(target=server.run, kwargs={"sockets": [listener]})
        thread.start()
        try:
            yield
        finally:
            server.should_exit = True
            thread.join(HANG_SECONDS)


def test_opening_streams_before_backend_ready_and_syncs_only_after_an_edit(tmp_path, studio_root, monkeypatch):
    paths = AppPaths.resolve(instance_root=studio_root)
    paths.control.mkdir(parents=True, mode=0o700)
    folder = _uv_project(tmp_path / "repository")
    interpreter = _interpreter(folder.parent / ".venv")
    calls = tmp_path / "calls"
    fake_uv = _fake_uv(tmp_path / "bin", interpreter, calls=calls)
    monkeypatch.delenv("UV_PROJECT_ENVIRONMENT", raising=False)
    release = SimpleNamespace(resource={"studio": tmp_path, "python": Path(sys.executable), "uv": fake_uv / "uv"}.__getitem__)
    backend_ready = Event()
    host_ready = Event()

    class Process:
        def __init__(self, _spawn, _root):
            host_ready.set()

        def wait(self):
            return None

        def close(self):
            pass

    def check_host(_host):
        assert host_ready.wait(HANG_SECONDS)

    def respond(_control, _body, *, timeout):
        assert backend_ready.wait(HANG_SECONDS)
        return {"state": "ready", "ticket": "issued"}

    monkeypatch.setattr(backends, "require_matching_host", check_host)
    monkeypatch.setattr(backends, "BackendProcess", Process)
    monkeypatch.setattr(backends, "call_ticket", respond)
    supervisor = Backends(paths, release, lambda _: None)
    app = FastAPI()
    app.state.project_folders = ProjectFolderService(tmp_path / "projects")
    transport = DesktopTransport(app, Endpoint.create(32111))
    transport.register_ticket_route(lambda: False, backends=supervisor)
    address = paths.control / "service.sock"
    body = {"project_folder": str(folder)}

    try:
        with _ticket_socket(address, transport):
            connection = _LocalConnection(address, timeout=HANG_SECONDS)
            try:
                connection.request(
                    "POST", "/_desktop/ticket", body=json.dumps(body), headers={"Content-Type": "application/json"},
                )
                with connection.getresponse() as response:
                    assert response.status == 200
                    opening = json.loads(response.readline())
                    assert opening["state"] == "opening"
                    assert opening["project"]["title"] == "managed"
                    assert opening["folder"]["path"] == str(folder.resolve())
                    backend_ready.set()
                    assert [json.loads(line)["state"] for line in response] == ["preparing", "starting", "ready"]
            finally:
                backend_ready.set()
                connection.close()

            assert calls.read_text().splitlines() == ["lock", "workspace", "sync"]
            call_ticket(address, body, timeout=HANG_SECONDS)
            assert calls.read_text().splitlines() == ["lock", "workspace", "sync"]

            lock = folder.parent / "uv.lock"
            lock.write_bytes(lock.read_bytes() + b"\n")
            call_ticket(address, body, timeout=HANG_SECONDS)
            assert calls.read_text().splitlines() == ["lock", "workspace", "sync"] * 2

            lock.write_bytes(lock.read_bytes() + b"\n")
            secret = "uv's internal diagnostic"
            (fake_uv / "sync-error").write_text(secret)
            connection = _LocalConnection(address, timeout=HANG_SECONDS)
            try:
                connection.request(
                    "POST", "/_desktop/ticket", body=json.dumps(body), headers={"Content-Type": "application/json"},
                )
                with connection.getresponse() as response:
                    text = response.read().decode()
                    assert secret not in text
                    assert json.loads(text.splitlines()[-1]) == {"state": "refused", "fault": "sync_failed"}
            finally:
                connection.close()
    finally:
        supervisor.close()


def test_project_backend_parent_starts_workers_without_importing_their_applications(studio_root):
    address = studio_root / "backend.sock"
    record = studio_root / "backend.json"
    code = """
import runpy
import sys
from feedbax.web.serve import _Reload

start_worker = _Reload._start
def start(self):
    assert 'feedbax.web.app' not in sys.modules
    assert 'feedbax.web.rules' not in sys.modules
    return start_worker(self)

_Reload._start = start
sys.argv.pop(0)
runpy.run_module("feedbax.desktop.serve", run_name="__main__", alter_sys=True)
"""
    with socket.socket() as listener, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as control:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        control.bind(str(address))
        control.listen()
        BackendRecord(
            port=listener.getsockname()[1], generation="fixture", session="fixture",
            frontend=studio_root, preferences=studio_root / "preferences.json",
            last_seen=studio_root / "last-seen", folders=(),
        ).write(record)
        process = subprocess.Popen(
            [sys.executable, "-B", "-c", code, "desktop.serve", "--fd", str(listener.fileno()),
             "--control-fd", str(control.fileno()), "--owner", str(os.getpid()), "--desktop-record", str(record)],
            pass_fds=(listener.fileno(), control.fileno()), process_group=0,
            env=os.environ | {
                "FEEDBAX_HOST_ROOT": str(studio_root / "host"),
                "FEEDBAX_WEB_DATA": str(studio_root / "web"),
            },
        )
    try:
        assert call_ticket(address, {}, timeout=HANG_SECONDS)["ticket"]
    finally:
        end_group(process)


def _serve_fixture(root: Path, uv: Path) -> None:
    import asyncio

    from feedbax import revision
    from feedbax.desktop import remote_runs
    from feedbax.desktop.__main__ import _serve
    from feedbax.desktop.control import bind_studio

    contents = Path(sys.executable).resolve().parent.parent
    release = SimpleNamespace(
        contents=contents, digest="fixture",
        resource={
            "uv": uv, "python": Path(sys.executable), "studio": root / "studio", "dependencies": root / "dependencies",
        }.__getitem__,
        document={"source_commit": "fixture", "dependency_manifest_sha256": "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"},
    )
    revision.assert_feedbax_revision_exact = lambda _: "fixture"
    remote_runs.load_remote_runs = lambda *_: None
    paths = AppPaths.resolve(instance_root=root)
    paths.configure_studio()
    os.environ["FEEDBAX_DESKTOP_RELEASE_ROOT"] = str(contents)
    os.chdir(paths.workspace)
    with bind_studio(paths) as listener, rules_process({Endpoint(listener.getsockname()[1], "").origin}) as rules:
        asyncio.run(_serve(release, paths, listener, rules))


@pytest.mark.round(
    "a real uv sync supplies an editable package to the desktop service, a real worker computes with it, "
    "and a saved edit restarts the backend while keeping the existing browser session",
)
def test_desktop_project_backend_runs_its_package_and_keeps_the_open_window_through_reload(tmp_path, studio_root):
    """Caught: a packaged window uses bundled declarations, or an editable package save disconnects the window."""
    folder = environment_project(tmp_path / "repository")
    paths = AppPaths.resolve(instance_root=studio_root)
    (studio_root / "studio").mkdir()
    (studio_root / "studio/index.html").write_text("<!doctype html>")
    (studio_root / "dependencies").write_text("{}")
    command = (
        "import sys; from pathlib import Path; "
        "from tests.test_desktop_environment_open import _serve_fixture; "
        "_serve_fixture(Path(sys.argv[1]), Path(sys.argv[2]))"
    )
    log_path = tmp_path / "service.log"
    client = build_opener(HTTPCookieProcessor(CookieJar()))
    host = HostClient(paths.host, interpreter=None)

    def health():
        try:
            return call(paths, "health", timeout=HANG_SECONDS)
        except (OSError, TimeoutError):
            return None

    with log_path.open("wb") as log, subprocess.Popen(
        [sys.executable, "-B", "-c", command, str(studio_root), shutil.which("uv")],
        env=os.environ | {OWNER_ENV: str(os.getpid())}, stdout=log, stderr=log,
    ) as service:
        try:
            wait_until(lambda: health() or service.poll() is not None)
            assert service.poll() is None, log_path.read_text()
            ticket = call_ticket(paths.control / "service.sock", {"project_folder": str(folder)}, timeout=HANG_SECONDS)
            origin = ticket["origin"]
            assert origin != health()["origin"]
            token = ticket["ticket"]
            exchange = Request(f"{origin}/_desktop/exchange", method="POST",
                               headers={"Origin": origin, "X-Feedbax-Ticket": token})
            with client.open(exchange, timeout=HANG_SECONDS) as response:
                project_id = response.headers["X-Feedbax-Project"]
            project = f"{origin}/api/projects/{project_id}"

            def get(path):
                with client.open(path, timeout=HANG_SECONDS) as response:
                    return json.load(response)

            def window():
                revision = get(project)["revision"]
                return revision, get(f"{project}/train-runs?revision={revision}&window_map=true")["window_map"]

            revision, plan = window()
            assert plan["problems"] == []
            run = json.dumps({
                "revision": revision, "token": "desktop-environment",
                "run_keys": [row["key"] for row in plan["rows"]],
            }).encode()
            with client.open(Request(
                f"{project}/train-runs", data=run, headers={"Origin": origin, "content-type": "application/json"},
            ), timeout=HANG_SECONDS) as response:
                assert response.status == 202
            jobs = wait_until(lambda: (rows := host.jobs(project=project_id)) and all(row["outcome"] for row in rows) and rows)
            assert {row["state"] for row in jobs} == {"succeeded"}, jobs
            assert {Path(row["data"]["runtime"]) for row in jobs} == {folder.parent / ".venv/bin/python"}
            host_pid = host.ping()["pid"]

            source = folder.parent / PACKAGE_SOURCE / "__init__.py"
            original = source.read_text()
            extra = original[original.index("@operation"):original.index("class Readout")].replace("def speed(", "def speed_again(")
            source.write_text(original + "\n\n" + extra)
            (folder / "steps/again.json").write_text(json.dumps(analysis_step(f"{OPERATION}_again", "rollout")))

            def updated():
                try:
                    _, plan = window()
                except (URLError, OSError):
                    return None
                return (
                    any(row["key"]["step"] == "again" for row in plan["rows"])
                    and not any(problem["step"] == "again" for problem in plan["problems"])
                )

            wait_until(updated)
            assert host.ping()["pid"] == host_pid
        finally:
            if service.poll() is None:
                service.terminate()
                service.wait(timeout=HANG_SECONDS)
            host.shutdown()
