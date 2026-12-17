"""An installed Studio binds native windows to the right environment."""

from contextlib import contextmanager
from http.cookiejar import CookieJar
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from urllib.error import URLError
from urllib.request import HTTPCookieProcessor, Request, build_opener

from fastapi import FastAPI
from fastapi.testclient import TestClient
import psutil
import pytest

from feedbax.backends import end_group
from feedbax.contracts.service import ServiceRuntimeInfo
from feedbax.contracts.refusal import HostDisconnected, HostSourceDiffers, HostUnanswered, ProtocolVersionDiffers, Refused
from feedbax.desktop import backends
from feedbax.desktop.backends import BackendRecord, Backends, ProjectWindow
from feedbax.desktop.control import _LocalConnection, call_ticket
from feedbax.desktop.release import AppPaths, ServiceRuntime, addressed_home
from feedbax.desktop.service import service_at
from feedbax.desktop.service_operations import mount_service
from feedbax.desktop.transport import ControlRouter
from feedbax.host import HostClient
from feedbax.host.python import BYTECODE_DIRECTORY, python_argv
from feedbax.host.source import host_source
from feedbax.project_environment import EnvironmentFailure, EnvironmentFault, UvProject, environment_root
from feedbax.project_location import ProjectFolderLocation
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.checked_runs import checked_train_runs
from tests.support.bytecode_store import share_store
from tests.support.environment_project import OPERATION, PACKAGE_SOURCE, analysis_step, environment_project
from tests.support.hang import HANG_SECONDS
from tests.support.home_service import end_service
from tests.support.host import wait_until
from tests.support.refusals import placed
from tests.support.uvicorn_thread import serving
from tests.support.run_project_runtime import _fake_uv, install_package, _interpreter, uv_project
from tests.support.application_registry import application_registries


@pytest.fixture
def studio_root():
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as workspace:
        yield Path(workspace).resolve()


def test_the_native_open_uses_one_origin_per_environment_without_opening_a_refused_lock(tmp_path, studio_root, monkeypatch):
    """Caught: windows plan in the app's environment, opening one environment replaces another, or a project whose
    environment imports another Feedbax is not told which Feedbax project to lock."""
    paths = AppPaths.resolve(instance_root=studio_root)
    paths.control.mkdir(parents=True, mode=0o700)
    studio = tmp_path / "frontend"
    studio.mkdir()
    release = ServiceRuntime(Path(sys.executable), tmp_path / "uv", studio, tmp_path, None)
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
    unlocked = folder("unlocked", "unlocked")
    reason = "fixture dependency is missing from the lock"
    studio_feedbax = tmp_path / "Studio.app" / "Contents" / "Resources" / "feedbax-project"

    def resolve(project, **_):
        root = environment_root(project)
        if root == stale.parent:
            return EnvironmentFailure(EnvironmentFault.LOCK_STALE, root, reason)
        if root == unlocked.parent:
            return EnvironmentFailure(EnvironmentFault.FEEDBAX_DIFFERS, root, reason, studio_feedbax)
        return UvProject(root, Path(sys.executable), tmp_path / "feedbax", {"package": "", "sha256": "current"})

    started, restarted, loaded = [], [], {}
    expected = {folder.name: ProjectFolderLocation.selected(folder) for folder in (first, second, other)}

    class Process:
        """A backend; the one for ``other`` started from source edited since."""

        def __init__(self, _, root):
            self.root = Path(root)
            started.append(self.root)
            loaded[self.root] = "earlier" if self.root == other.parent else "current"

        def restart(self):
            restarted.append(self.root)
            loaded[self.root] = "current"

        def wait(self):
            return None

        def close(self):
            pass

    def record_of(control: Path) -> BackendRecord:
        (record,) = (
            BackendRecord.read(saved) for saved in paths.control.glob("b*.json")
            if paths.backend_socket(int(saved.stem[1:])) == control
        )
        return record

    def represented(path, id, body, *, timeout):
        assert id == "representedDeclaration"
        record = record_of(path)
        (match,) = (value for value in expected.values() if value.project_id == body["project_id"])
        assert body["generation"] == record.generation
        return {"declaration": str(match.path / (match.path.name + ".feedbax"))}

    def respond(path, body, *, timeout, connected):
        record = record_of(path)
        declaration = Path(body["project_file"])
        assert declaration.parent in {folder.path for folder in record.folders}
        return {
            "state": "ready", "ticket": "issued", "origin": f"http://127.0.0.1:{record.port}",
            "generation": record.generation,
            "source": {"package": "", "sha256": loaded[environment_root(declaration.parent)]},
        }

    monkeypatch.setattr(backends, "project_environment", resolve)
    monkeypatch.setattr(backends, "require_matching_host", lambda host, expected: None)
    monkeypatch.setattr(backends, "BackendProcess", Process)
    monkeypatch.setattr(backends, "call_operation", represented)
    monkeypatch.setattr(backends, "call_ticket", respond)
    supervisor = Backends(paths, release)
    app = FastAPI()
    app.state.project_folders = ProjectFolderService(tmp_path / "projects", application_registries())
    transport = ControlRouter(app)
    transport.register_ticket_route(lambda: False, backends=supervisor, locations=app.state.project_folders.locations)
    mount_service(
        app, stopping=lambda: False, backends=supervisor, release=None,
        runtime=ServiceRuntimeInfo(python="python", python_version="3", source_commit=None),
    )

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
            assert aa["origin"] != cc["origin"]
            reopened = client.post("/_desktop/ticket", json={"project_id": expected["first"].project_id})
            assert reopened.status_code == 200 and terminal(reopened)["origin"] == aa["origin"]
            opened_file = client.post("/_desktop/ticket", json={"project_file": str(second / "second.feedbax")})
            assert opened_file.status_code == 200 and terminal(opened_file)["origin"] == aa["origin"]
            (second / "notes").mkdir()
            located = client.post("/_desktop/ticket", json={"project_path": str(second / "notes")})
            assert located.status_code == 200 and terminal(located)["origin"] == aa["origin"]
            assert restarted == [other.parent] and cc["source"]["sha256"] == "current"
            refused = open_folder(stale)
            assert refused.status_code == 200
            assert terminal(refused) == {"state": "refused", "fault": "lock_stale"}
            assert terminal(open_folder(unlocked)) == {
                "state": "refused", "fault": "feedbax_differs", "feedbax": str(studio_feedbax),
            }
            assert started == [first.parent, other.parent]
            represented = client.post("/_desktop/op/representedProject", json={
                "project_id": expected["first"].project_id, "folder_inode": expected["first"].inode,
                "generation": aa["generation"],
            })
            assert represented.json()["declaration"] == str(first / "first.feedbax")
    finally:
        supervisor.close()


def test_a_ticket_waits_for_a_starting_backend_until_it_exits_and_then_says_it_failed(tmp_path, studio_root, monkeypatch):
    """Caught: a ticket gives up on a backend that is still starting, or calls a backend that never answered one that
    stopped."""
    paths = AppPaths.resolve(instance_root=studio_root)
    paths.control.mkdir(parents=True, mode=0o700)
    release = ServiceRuntime(Path(sys.executable), tmp_path / "uv", None, tmp_path, None)
    folder = tmp_path / "repository" / "slow"
    folder.mkdir(parents=True)
    (folder.parent / "pyproject.toml").touch()
    (folder / "slow.feedbax").write_text('{"schema_version":"feedbax.project.v1","store":"results"}')
    exits, asked = Event(), Event()

    class Process:
        """A backend whose startup has not finished: its control socket listens and nothing answers."""

        def __init__(self, _spawn, _root):
            pass

        def wait(self):
            assert exits.wait(HANG_SECONDS)
            return 3

        def close(self):
            pass

    def calling(*args, **kwargs):
        asked.set()
        return call_ticket(*args, **kwargs)

    monkeypatch.setattr(backends, "project_environment", lambda project, **_: UvProject(
        environment_root(project), Path(sys.executable), tmp_path / "feedbax", {"package": "", "sha256": "current"},
    ))
    monkeypatch.setattr(backends, "require_matching_host", lambda host, expected: None)
    monkeypatch.setattr(backends, "BackendProcess", Process)
    monkeypatch.setattr(backends, "call_ticket", calling)
    supervisor = Backends(paths, release)
    outcome = []

    def ticket():
        try:
            outcome.append(supervisor.ticket(
                ProjectWindow(ProjectFolderLocation.selected(folder), "slow.feedbax"),
                preparing=lambda: None, starting=lambda: None,
            ))
        except Exception as error:
            outcome.append(error)

    waiting = Thread(target=ticket)
    try:
        waiting.start()
        assert asked.wait(HANG_SECONDS)
        assert not outcome
        exits.set()
        waiting.join(HANG_SECONDS)
        (refused,) = outcome
        assert isinstance(refused, Refused)
        (failed,) = refused.refusals
        assert failed.code == "backend_failed"
        assert Path(failed.log).is_file()
    finally:
        exits.set()
        waiting.join(HANG_SECONDS)
        supervisor.close()


def _host_check_refusal(tmp_path: Path, studio_root: Path, monkeypatch, interpreter: Path):
    """The refusal of a ticket whose backend starts under ``interpreter`` and does not answer, and whose Host check
    runs the home's Host under the same interpreter."""
    paths = AppPaths.resolve(instance_root=studio_root)
    paths.control.mkdir(parents=True, mode=0o700)
    release = ServiceRuntime(Path(sys.executable), tmp_path / "uv", None, tmp_path, None)
    folder = tmp_path / "repository" / "hostless"
    folder.mkdir(parents=True)
    (folder.parent / "pyproject.toml").touch()
    (folder / "hostless.feedbax").write_text('{"schema_version":"feedbax.project.v1","store":"results"}')
    closed = Event()

    class Process:
        def __init__(self, _spawn, _root):
            pass

        def wait(self):
            assert closed.wait(HANG_SECONDS)
            return 0

        def close(self):
            closed.set()

    monkeypatch.setattr(backends, "project_environment", lambda project, **_: UvProject(
        environment_root(project), interpreter, tmp_path / "feedbax", {"package": "", "sha256": "current"},
    ))
    monkeypatch.setattr(backends, "BackendProcess", Process)
    supervisor = Backends(paths, release)
    try:
        with pytest.raises(Refused) as refused:
            supervisor.ticket(
                ProjectWindow(ProjectFolderLocation.selected(folder), "hostless.feedbax"),
                preparing=lambda: None, starting=lambda: None,
            )
    finally:
        closed.set()
        supervisor.close()
    (refusal,) = refused.value.refusals
    return paths, refusal


@pytest.mark.real_process("The home's Host must really exit before it answers, writing its cause to its log.")
def test_a_ticket_whose_host_cannot_start_names_the_hosts_log(tmp_path, studio_root, monkeypatch):
    """Caught: a Host that did not start is reported as a Host of other Feedbax, or without the log that holds why."""
    interpreter = tmp_path / "python"
    interpreter.write_text("#!/bin/sh\necho 'this Host cannot start' >&2\nexit 1\n")
    interpreter.chmod(0o755)
    paths, refusal = _host_check_refusal(tmp_path, studio_root, monkeypatch, interpreter)
    assert refusal.code == "host_did_not_start"
    assert Path(refusal.log) == paths.host / "host.log"
    assert "this Host cannot start" in Path(refusal.log).read_text()


@pytest.mark.parametrize(("refusal", "code"), [
    (HostSourceDiffers(pid=1, loaded="other", loaded_sha256="other", package="feedbax", sha256="current"), "host_differs"),
    (ProtocolVersionDiffers(expected=1), "host_differs"),
    (HostDisconnected(), "host_disconnected"),
    (HostUnanswered(), "host_unanswered"),
])
def test_a_ticket_states_the_host_checks_refusal(tmp_path, studio_root, monkeypatch, refusal, code):
    """Caught: a Host that is absent or silent is reported as a Host of other Feedbax, or a Host of other source or
    release is not."""
    def check(_host, _expected):
        raise Refused(refusal)

    monkeypatch.setattr(backends, "require_matching_host", check)
    paths, stated = _host_check_refusal(tmp_path, studio_root, monkeypatch, Path(sys.executable))
    assert stated.code == code
    assert getattr(stated, "log", None) == (None if code == "host_differs" else str(paths.host / "host.log"))


@contextmanager
def _ticket_socket(path: Path, transport: ControlRouter):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(path))
        with serving(transport, [listener], lifespan="off"):
            yield


@pytest.mark.real_process("Opening a project runs its uv and its environment's interpreter as real processes.")
def test_opening_streams_before_backend_ready_and_syncs_only_after_an_edit(tmp_path, studio_root, monkeypatch):
    paths = AppPaths.resolve(instance_root=studio_root)
    paths.control.mkdir(parents=True, mode=0o700)
    folder = uv_project(tmp_path / "repository")
    interpreter = _interpreter(folder.parent / ".venv")
    calls = tmp_path / "calls"
    fake_uv = _fake_uv(tmp_path / "bin", interpreter, calls=calls)
    monkeypatch.delenv("UV_PROJECT_ENVIRONMENT", raising=False)
    release = ServiceRuntime(Path(sys.executable), fake_uv / "uv", tmp_path, tmp_path, None)
    backend_ready = Event()
    host_ready = Event()

    class Process:
        def __init__(self, _spawn, _root):
            host_ready.set()

        def wait(self):
            return None

        def close(self):
            pass

    def check_host(_host, _expected):
        assert host_ready.wait(HANG_SECONDS)

    source = host_source()

    def respond(_control, _body, *, timeout, connected):
        assert backend_ready.wait(HANG_SECONDS)
        return {"state": "ready", "ticket": "issued", "source": source}

    monkeypatch.setattr(backends, "require_matching_host", check_host)
    monkeypatch.setattr(backends, "BackendProcess", Process)
    monkeypatch.setattr(backends, "call_ticket", respond)
    supervisor = Backends(paths, release)
    app = FastAPI()
    app.state.project_folders = ProjectFolderService(tmp_path / "projects", application_registries())
    transport = ControlRouter(app)
    transport.register_ticket_route(lambda: False, backends=supervisor, locations=app.state.project_folders.locations)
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

            compiled = ["lock", "workspace", "sync", "sync"]
            assert calls.read_text().splitlines() == compiled
            connection = _LocalConnection(address, timeout=HANG_SECONDS)
            try:
                connection.request(
                    "POST", "/_desktop/ticket", body=json.dumps(body), headers={"Content-Type": "application/json"},
                )
                with connection.getresponse() as response:
                    assert [json.loads(line)["state"] for line in response][1:] == ["ready"]
            finally:
                connection.close()
            assert calls.read_text().splitlines() == compiled

            lock = folder.parent / "uv.lock"
            lock.write_bytes(lock.read_bytes() + b"\n")
            call_ticket(address, body, timeout=HANG_SECONDS)
            assert calls.read_text().splitlines() == [*compiled, "lock", "workspace", "sync"]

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


@contextmanager
def _project_backend(root: Path, *command: str):
    """Run ``command`` as a desktop backend's parent, with its files in ``root``, once its worker gives a ticket."""
    address = root / "backend.sock"
    record = root / "backend.json"
    with socket.socket() as listener, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as control:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        address.unlink(missing_ok=True)
        control.bind(str(address))
        control.listen()
        BackendRecord(
            port=listener.getsockname()[1], generation="fixture", session="fixture",
            frontend=root, preferences=root / "preferences.json",
            last_seen=root / "last-seen", folders=(),
        ).write(record)
        process = subprocess.Popen(
            [*command, "--fd", str(listener.fileno()), "--control-fd", str(control.fileno()),
             "--owner", str(os.getpid()), "--desktop-record", str(record)],
            pass_fds=(listener.fileno(), control.fileno()), process_group=0,
            env=os.environ | {"FEEDBAX_HOST_ROOT": str(root / "host"), "FEEDBAX_WEB_DATA": str(root / "web")},
        )
    try:
        assert call_ticket(address, {}, timeout=HANG_SECONDS)["ticket"]
        yield process
    finally:
        end_group(process)


@pytest.mark.real_process("A desktop backend's parent process starts its worker before it has imported Studio's application.")
def test_project_backend_parent_starts_workers_without_importing_their_applications(studio_root):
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
    with _project_backend(studio_root, sys.executable, "-B", "-c", code, "desktop.serve"):
        pass


@pytest.mark.real_process(
    "A project's desktop backend is started twice in a real environment, and its second start compiles only the"
    " module edited between them."
)
def test_a_backends_second_start_compiles_no_unchanged_module_and_runs_an_edited_ones_new_code(tmp_path, studio_root):
    """Caught: opening an unchanged project compiles Feedbax, its package or the standard library from source again, or
    runs a module's old code after a save of the same length and time."""
    repository = tmp_path / "repository"
    package = repository / PACKAGE_SOURCE
    package.mkdir(parents=True)
    ran, compiled = tmp_path / "ran", tmp_path / "compiled"
    (package / "__init__.py").write_text(
        "from pathlib import Path\nfrom .recorded_value import value\n"
        f"with Path({str(ran)!r}).open('a') as ran: ran.write(value)\n"
    )
    edited = package / "recorded_value.py"
    edited.write_text("value = '1'\n")
    stamp = edited.stat()
    interpreter = _interpreter(repository / ".venv", package.parent)
    install_package(repository)
    (site,) = (repository / ".venv/lib").glob("python*/site-packages")
    (site / "record_compiled.py").write_text(
        "from importlib.machinery import SourceFileLoader\n"
        "compile_source = SourceFileLoader.source_to_code\n"
        "def source_to_code(self, data, path, *args, **kwargs):\n"
        f"    with open({str(compiled)!r}, 'a') as compiled: compiled.write(f'{{path}}\\n')\n"
        "    return compile_source(self, data, path, *args, **kwargs)\n"
        "SourceFileLoader.source_to_code = source_to_code\n"
    )
    (site / "a_record_compiled.pth").write_text("import record_compiled\n")
    (repository / ".venv" / BYTECODE_DIRECTORY).mkdir()

    def start():
        ran.unlink(missing_ok=True)
        compiled.write_text("")
        return _project_backend(studio_root, *python_argv(str(interpreter), "-I", "-m", "feedbax.desktop.serve"))

    def compiled_sources():
        """What was compiled outside installed packages, whose bytecode `uv sync` saves."""
        return {path for path in map(Path, compiled.read_text().splitlines()) if "site-packages" not in path.parts}

    def saving(backend):
        return any(
            child.status() != psutil.STATUS_ZOMBIE and any(Path(part).name == "bytecode.py" for part in child.cmdline())
            for child in psutil.Process(backend.pid).children()
        )

    with start() as backend:
        wait_until(lambda: not saving(backend))
        assert ran.read_text() == "1"
        assert compiled_sources()

    edited.write_text("value = '2'\n")
    os.utime(edited, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    with start():
        assert ran.read_text() == "2"
        assert compiled_sources() <= {edited}


@pytest.mark.real_process(
    "a real uv sync supplies an editable package to the desktop service, a real worker computes with it, "
    "and a saved edit restarts the backend while keeping the existing browser session",
)
def test_desktop_project_backend_runs_its_package_and_keeps_the_open_window_through_reload(
    tmp_path, studio_root, shared_bytecode_store,
):
    """Caught: a packaged window uses bundled declarations, or an editable package save disconnects the window."""
    folder = environment_project(tmp_path / "repository")
    paths = share_store(AppPaths.resolve(instance_root=studio_root), shared_bytecode_store)
    client = build_opener(HTTPCookieProcessor(CookieJar()))
    host = HostClient(paths.host, interpreter=None)

    service = service_at(addressed_home(studio_root))
    try:
        ticket = call_ticket(service.control, {"project_folder": str(folder)}, timeout=HANG_SECONDS)
        origin = ticket["origin"]
        assert origin != call_ticket(service.control, {}, timeout=HANG_SECONDS)["origin"], "the home backend's"
        token = ticket["ticket"]
        exchange = Request(f"{origin}/_desktop/exchange", method="POST",
                           headers={"Origin": origin, "X-Feedbax-Ticket": token})
        with client.open(exchange, timeout=HANG_SECONDS) as response:
            project_id = response.headers["X-Feedbax-Project"]
        project = f"{origin}/api/projects/{project_id}"

        def read_project(path):
            asked = Request(f"{path}/op/readProject", method="POST", data=b"{}",
                            headers={"Origin": origin, "Content-Type": "application/json"})
            with client.open(asked, timeout=HANG_SECONDS) as response:
                return json.load(response)

        def api(path):
            return client.open(f"{origin}/api{path}", timeout=HANG_SECONDS)

        def window():
            revision = read_project(project)["revision"]
            return revision, checked_train_runs(api, project_id, revision)["window_map"]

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
            """Whether the plan has the new step; None when the backend's restart ends the read, which a window repeats."""
            try:
                _, plan = window()
            except (EOFError, URLError, OSError):
                return None
            return (
                any(row["key"]["step"] == "again" for row in plan["rows"])
                and not any(placed(problem, "step") == "again" for problem in plan["problems"])
            )

        wait_until(updated)
        assert host.ping()["pid"] == host_pid
    finally:
        end_service(paths)
        host.shutdown()
