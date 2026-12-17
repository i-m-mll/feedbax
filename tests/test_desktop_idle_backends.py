"""A project backend that no window, command or job uses ends, and the next ticket for its environment starts another."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
import time

from fastapi import FastAPI
from fastapi.testclient import TestClient
import psutil
import pytest

from feedbax._private_json import write_private_json
from feedbax.desktop import backends
from feedbax.desktop.backends import BackendRecord, Backends, ProjectWindow
from feedbax.desktop.control import Endpoint, _LocalConnection, call_operation
from feedbax.desktop.remote_control import FOLLOW_PATH
from feedbax.desktop.connection import open_window
from feedbax.desktop.last_use import LastUses, UsedProject
from feedbax.desktop.preferences import plan_after_update
from feedbax.desktop.release import FIXTURE_BUNDLE_PREFIX, AppPaths, ServiceRuntime, addressed_home
from feedbax.desktop.serve import working
from feedbax.desktop.transport import DesktopTransport
from feedbax.host import HostClient
from feedbax.host.python import same_python_argv
from feedbax.process_state import ProjectUses, Use
from feedbax.project_environment import UvProject, environment_root
from feedbax.project_location import ProjectFolderLocation, ProjectLocations
from tests.support.desktop_idle_remote import Controller
from tests.support.bytecode_store import share_store
from tests.support.environment_project import environment_project
from tests.support.hang import HANG_SECONDS
from tests.support.host import wait_until

_END_UNUSED = "/_desktop/op/endUnused"


@pytest.fixture
def studio_root():
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as workspace:
        yield Path(workspace).resolve()


class _Clients:
    """A backend's transport, reached on its control socket and, with a window's session, at its origin."""

    def __init__(self, transport: DesktopTransport, stack: ExitStack) -> None:
        self.transport = transport

        async def control(scope, receive, send):
            await transport({**scope, "server": None}, receive, send)

        async def loopback(scope, receive, send):
            if scope["type"] == "http":
                scope = {**scope, "server": tuple(scope["server"])}
            await transport(scope, receive, send)

        self.control = stack.enter_context(TestClient(control, base_url="http://localhost"))
        self.browser = stack.enter_context(TestClient(loopback, base_url=transport.endpoint.origin))
        self.origin = {"Origin": transport.endpoint.origin}

    def end_unused(self) -> dict:
        reply = self.control.post(_END_UNUSED, json={})
        assert reply.status_code == 200, reply.text
        answer = reply.json()
        assert answer.pop("projects") == []
        return answer

    def exchange(self, ticket: str) -> None:
        assert self.browser.post(
            "/_desktop/exchange", headers={**self.origin, "X-Feedbax-Ticket": ticket},
        ).status_code == 204

    @contextmanager
    def page_in_flight(self, released: Event) -> Iterator[None]:
        """A page request, as a window's event stream is, that lasts until ``released``."""
        arrived = Event()
        self.transport.app.state.held = (arrived, released)
        request = Thread(target=self.browser.get, args=("/api/held",))
        request.start()
        try:
            assert arrived.wait(HANG_SECONDS)
            yield
        finally:
            released.set()
            request.join(HANG_SECONDS)


def _app() -> FastAPI:
    app = FastAPI()

    @app.get("/api/held")
    def held():
        arrived, released = app.state.held
        arrived.set()
        assert released.wait(HANG_SECONDS)

    @app.get("/api/ping")
    def ping():
        return {}

    return app


def test_each_holder_alone_keeps_a_backend_and_with_none_it_ends_and_refuses_pages():
    """Caught: a backend ends under an open window's stream, before its window exchanges its ticket, while a job of
    its projects runs or before the idle period has passed; or one that ended still serves a page."""
    now = [0.0]
    job = [False]
    transport = DesktopTransport(_app(), Endpoint.create(41235), use=Use(10, clock=lambda: now[0]))
    transport.register_ticket_route(lambda: False)
    transport.register_end_unused(lambda: job[0])
    with ExitStack() as stack:
        backend = _Clients(transport, stack)

        def ticket() -> str:
            reply = backend.control.post("/_desktop/ticket", json={"activity": True})
            return json.loads(reply.text.splitlines()[-1])["ticket"]

        backend.exchange(ticket())
        now[0] = 4
        assert backend.end_unused() == {"ended": False, "idle_in": 6}
        now[0] = 100
        with backend.page_in_flight(Event()):
            assert backend.end_unused() == {"ended": False, "idle_in": 10}
        now[0] = 200
        issued = ticket()
        now[0] = 300
        unexchanged = backend.end_unused()
        assert not unexchanged["ended"] and 0 < unexchanged["idle_in"] <= 20
        backend.exchange(issued)
        now[0] = 400
        job[0] = True
        assert backend.end_unused() == {"ended": False, "idle_in": 10}
        job[0] = False
        assert backend.end_unused() == {"ended": True, "idle_in": 0}
        ended = backend.browser.get("/api/ping")
        assert ended.status_code == 409 and [item["code"] for item in ended.json()["refusals"]] == ["window_must_reconnect"]


def test_a_request_that_begins_while_the_backend_decides_keeps_it_and_one_after_is_refused():
    """Caught: a request accepted between the last check of use and the setting of ``ended`` is cut off by a backend
    that then ends."""
    now = [0.0]
    asking_used, resume = Event(), Event()

    def used() -> list:
        asking_used.set()
        assert resume.wait(HANG_SECONDS)
        return []

    transport = DesktopTransport(_app(), Endpoint.create(41237), use=Use(10, clock=lambda: now[0]))
    transport.register_ticket_route(lambda: False)
    transport.register_end_unused(lambda: False, used)
    with ExitStack() as stack:
        backend = _Clients(transport, stack)
        reply = backend.control.post("/_desktop/ticket", json={"activity": True})
        backend.exchange(json.loads(reply.text.splitlines()[-1])["ticket"])
        now[0] = 100
        answers: list[dict] = []
        asking = Thread(target=lambda: answers.append(backend.end_unused()))
        asking.start()
        assert asking_used.wait(HANG_SECONDS)
        with backend.page_in_flight(Event()):
            resume.set()
            asking.join(HANG_SECONDS)
            assert answers == [{"ended": False, "idle_in": 10}]
        now[0] = 200
        assert backend.end_unused() == {"ended": True, "idle_in": 0}
        ended = backend.browser.get("/api/ping")
        assert ended.status_code == 409 and [item["code"] for item in ended.json()["refusals"]] == ["window_must_reconnect"]


def _project(sources: Path, name: str) -> ProjectFolderLocation:
    folder = sources / name / name
    folder.mkdir(parents=True)
    (folder.parent / "pyproject.toml").touch()
    (folder / f"{name}.feedbax").write_text('{"schema_version":"feedbax.project.v1","store":"results"}')
    return ProjectFolderLocation.selected(folder)


class _Stubbed:
    """``Backends`` whose backends are in-process transports, each answering its control socket's calls."""

    def __init__(self, tmp_path: Path, studio_root: Path, monkeypatch, end_unused: Callable[["_Stubbed", Path], dict]):
        self.paths = AppPaths.resolve(instance_root=studio_root)
        self.paths.control.mkdir(parents=True, mode=0o700)
        self.started: list[Path] = []
        self.transports: dict[Path, DesktopTransport] = {}
        self.stack = ExitStack()
        self.clients: dict[Path, _Clients] = {}
        stubbed = self

        class Process:
            def __init__(self, _spawn, root):
                stubbed.started.append(Path(root))

            def wait(self):
                return None

            def close(self):
                pass

        def record_of(control: Path) -> BackendRecord:
            (record,) = (
                BackendRecord.read(saved) for saved in self.paths.control.glob("b*.json")
                if self.paths.backend_socket(int(saved.stem[1:])) == control
            )
            return record

        def respond(control, body, *, timeout, connected):
            record = record_of(control)
            if control not in self.transports or self.transports[control].endpoint.generation != record.generation:
                transport = DesktopTransport(
                    _app(), Endpoint(record.port, record.generation), use=Use(record.idle_seconds),
                )
                self.transports[control] = transport
                self.clients[control] = _Clients(transport, self.stack)
            transport = self.transports[control]
            return {
                "state": "ready", "ticket": transport.issue_ticket("project"), "origin": transport.endpoint.origin,
                "generation": transport.endpoint.generation, "source": {"package": "", "sha256": "current"},
            }

        def control(path, id, request=None, *, timeout):
            assert id == "endUnused"
            return {"projects": [], "idle_in": 0} | end_unused(self, path)

        monkeypatch.setattr(backends, "project_environment", lambda project, **_: UvProject(
            environment_root(project), Path(sys.executable), tmp_path / "feedbax", {"package": "", "sha256": "current"},
        ))
        monkeypatch.setattr(backends, "require_matching_host", lambda host, expected: None)
        monkeypatch.setattr(backends, "BackendProcess", Process)
        monkeypatch.setattr(backends, "call_ticket", respond)
        monkeypatch.setattr(backends, "call_operation", control)
        self.runtime = ServiceRuntime(Path(sys.executable), tmp_path / "uv", None, tmp_path, None)

    def ticket(self, service: Backends, location: ProjectFolderLocation) -> dict:
        return service.ticket(
            ProjectWindow(location, location.path.name + ".feedbax"), preparing=lambda: None, starting=lambda: None,
        )


class _WatchedGate:
    """An environment's gate that tells ``waiting`` when an acquire has to wait for it."""

    def __init__(self, waiting: Event) -> None:
        self._lock = Lock()
        self._waiting = waiting

    def acquire(self, blocking: bool = True) -> bool:
        if self._lock.acquire(blocking=False):
            return True
        if not blocking:
            return False
        self._waiting.set()
        return self._lock.acquire()

    def release(self) -> None:
        self._lock.release()


def test_a_ticket_asked_while_its_backend_is_ending_gets_a_ready_backend(tmp_path, studio_root, monkeypatch):
    """Caught: a ticket that arrives while the Service decides to end its environment's backend is refused, or is
    given the backend that is ending."""
    settled = Event()
    outcome: list[dict | Exception] = []
    location = _project(tmp_path / "sources", "ending")

    def ticket() -> None:
        try:
            outcome.append(stubbed.ticket(service, location))
        except Exception as error:
            outcome.append(error)
        finally:
            settled.set()

    asking = Thread(target=ticket)

    def end_unused(stubbed: _Stubbed, control: Path) -> dict:
        """Decide only once the ticket asked meanwhile has either finished or is waiting for the decision."""
        if asking.ident is not None:
            return {"ended": False, "idle_in": HANG_SECONDS}
        asking.start()
        assert settled.wait(HANG_SECONDS)
        return {"ended": True}

    stubbed = _Stubbed(tmp_path, studio_root, monkeypatch, end_unused)
    service = Backends(stubbed.paths, stubbed.runtime, idle_seconds=0.01)
    gates: dict[Path | None, _WatchedGate] = {}
    monkeypatch.setattr(service._supervisor, "gate", lambda root: gates.setdefault(root, _WatchedGate(settled)))
    try:
        first = stubbed.ticket(service, location)
        wait_until(lambda: outcome)
        (ready,) = outcome
        assert isinstance(ready, dict) and ready["state"] == "ready"
        assert ready["generation"] != first["generation"] and len(stubbed.started) == 2
    finally:
        settled.set()
        if asking.ident is not None:
            asking.join(HANG_SECONDS)
        service.close()
        stubbed.stack.close()


class _Release:
    """An installed release, as much of one as the Service reads before it starts a backend."""

    def __init__(self, contents: Path) -> None:
        self.contents = contents

    def resource(self, name: str) -> Path:
        return self.contents / name


def test_an_installed_home_backend_runs_while_remote_runs_need_it_and_otherwise_ends_unused(
    tmp_path, studio_root, monkeypatch,
):
    """Caught: the home backend of an installed Studio starts with the Service though no remote session is live, or
    not when one is; a project backend keeps it running; a call of the remote runs finds it ended instead of starting
    it, or it ends while a call is forwarded to it and not yet accepted."""
    stubbed = _Stubbed(tmp_path, studio_root, monkeypatch, lambda stubbed, control: {"ended": True})
    home = Path("the home backend")
    forwarded, released = Event(), Event()

    def forward(control, method, target, body, accepted):
        forwarded.set()
        assert released.wait(HANG_SECONDS)
        accepted()
        return 200, b'{"sessions": []}'

    monkeypatch.setattr(backends, "forward", forward)
    runtime = ServiceRuntime(Path(sys.executable), tmp_path / "uv", None, tmp_path, _Release(tmp_path / "Contents"))
    service = Backends(stubbed.paths, runtime, idle_seconds=0.01)
    checks: list[bool] = []
    kept_for = service._kept_for
    monkeypatch.setattr(service, "_kept_for", lambda root: checks.append(True) or kept_for(root))
    try:
        service.keep_remote_runs()
        assert stubbed.started == []
        location = _project(tmp_path / "sources", "used")
        stubbed.ticket(service, location)
        assert stubbed.started == [location.path.parent]
        record = BackendRecord.read(next(stubbed.paths.control.glob("b*.json")))
        assert record.remote_runs == stubbed.paths.service_socket

        call = Thread(target=service.remote_runs, args=("POST", "/_desktop/op/readLiveSessions", b"{}"))
        call.start()
        assert forwarded.wait(HANG_SECONDS)
        assert stubbed.started[-1] == home
        seen = len(checks)
        wait_until(lambda: len(checks) >= seen + 3 or not service.running())  # the end loop runs, unaccepted
        assert service._supervisor.kept(None) is not None
        released.set()
        call.join(HANG_SECONDS)
        wait_until(lambda: not service.running())

        Controller(stubbed.paths.runpod_controller).record("open")
        service.keep_remote_runs()
        assert stubbed.started[-1] == home and service._supervisor.kept(None) is not None
    finally:
        released.set()
        service.close()
        stubbed.stack.close()


def test_a_stream_is_delivered_by_a_home_backend_past_its_idle_period_whose_end_loop_runs_before_it_accepts(
    tmp_path, studio_root, monkeypatch,
):
    """Caught: the end loop ends the home backend between the gate's release and the backend's accept of a request, so
    that the stream is refused as unavailable; or the Service still holds the backend once the backend has accepted."""
    asked: list[Path] = []
    stubbed = _Stubbed(tmp_path, studio_root, monkeypatch, lambda stubbed, control: asked.append(control) or {"ended": True})
    runtime = ServiceRuntime(Path(sys.executable), tmp_path / "uv", None, tmp_path, _Release(tmp_path / "Contents"))
    service = Backends(stubbed.paths, runtime, idle_seconds=0.01)
    checks: list[bool] = []
    kept_for = service._kept_for
    monkeypatch.setattr(service, "_kept_for", lambda root: checks.append(True) or kept_for(root))
    before_accept: list[tuple[int, int, bool]] = []

    class Connection:
        def __init__(self, control, *, timeout, connected):
            connected(SimpleNamespace(shutdown=lambda how: None))

        def request(self, method, target):
            seen = len(checks)
            wait_until(lambda: len(checks) >= seen + 3 or not service.running())  # the end loop runs, unaccepted
            before_accept.append((len(asked), len(service._supervisor.active()), service._supervisor.kept(None) is not None))

        def getresponse(self):
            return SimpleNamespace(readline=lambda: b'{"version": 1}\n')

        def close(self):
            pass

    monkeypatch.setattr(backends, "_LocalConnection", Connection)
    try:
        with service.remote_runs_stream("/states") as readline:
            assert readline() == b'{"version": 1}\n'
            assert before_accept == [(0, 1, True)], "the end loop did not ask the backend, which was not ended"
            wait_until(lambda: not service.running())  # accepted, the Service no longer holds it: the backend ends alone
    finally:
        service.close()
        stubbed.stack.close()


def test_a_service_start_removes_the_temporary_files_of_an_earlier_services_backends(tmp_path, studio_root, monkeypatch):
    """Caught: a Service that ended without closing its backends (killed, or the machine stopped) leaves their
    temporary folders under ``<cache>/tmp`` for good."""
    stubbed = _Stubbed(tmp_path, studio_root, monkeypatch, lambda stubbed, control: {"ended": True})
    left = stubbed.paths.cache / "tmp" / "b40123"
    left.mkdir(parents=True)
    (left / "scratch").write_bytes(b"x")
    service = Backends(stubbed.paths, stubbed.runtime)
    try:
        assert not left.exists()
    finally:
        service.close()
        stubbed.stack.close()


class _Host:
    """The home's Host with no live job, counting what it is asked."""

    def __init__(self) -> None:
        self.asked = 0

    def live_projects(self) -> list[str]:
        self.asked += 1
        return []


@pytest.mark.real_process(
    "The Service's idle check runs on the real clock, so how many control requests a used backend gets is counted"
    " against the real time that passed."
)
@pytest.mark.parametrize("periods", [3, 12])
@pytest.mark.parametrize("others", [0, 4])
def test_a_backend_in_use_costs_one_control_request_a_period_and_no_host_question(
    tmp_path, studio_root, monkeypatch, periods, others,
):
    """Caught: the Service asks a used backend more than once a period, asks the backends that scripted windows hold,
    or a backend asks the Host about jobs while a window uses it."""
    period = 0.05
    asked: dict[Path, int] = {}
    hosts: dict[Path, _Host] = {}

    def end_unused(stubbed: _Stubbed, control: Path) -> dict:
        asked[control] = asked.get(control, 0) + 1
        transport = stubbed.transports[control]
        return stubbed.clients[control].end_unused() if transport in registered else {"ended": False, "idle_in": 0}

    registered: set[DesktopTransport] = set()
    stubbed = _Stubbed(tmp_path, studio_root, monkeypatch, end_unused)
    used = _project(tmp_path / "sources", "used")
    held = [_project(tmp_path / "sources", f"held{index}") for index in range(others)]
    held_roots = {location.path.parent for location in held}
    service = Backends(
        stubbed.paths, stubbed.runtime, idle_seconds=period, holds_window=lambda root: root in held_roots,
    )
    released = Event()
    try:
        for location in held:
            stubbed.ticket(service, location)
        began = time.monotonic()
        ready = stubbed.ticket(service, used)
        (control,) = (path for path, transport in stubbed.transports.items() if transport.endpoint.origin == ready["origin"])
        host = hosts[control] = _Host()
        stubbed.transports[control].register_end_unused(lambda: working(host, None, (used,), ProjectUses()))
        registered.add(stubbed.transports[control])
        clients = stubbed.clients[control]
        clients.exchange(ready["ticket"])
        with clients.page_in_flight(released):
            time.sleep(periods * period)  # real clock: the backend is in use for this many idle periods
            requests = sum(asked.values())
            elapsed = time.monotonic() - began
        assert requests <= elapsed / period  # real clock: at most one control request per idle period that passed
        assert set(asked) <= {control}
        assert host.asked == 0
    finally:
        released.set()
        service.close()
        stubbed.stack.close()


_HOME_BACKEND = """
import sys
from pathlib import Path
from feedbax.desktop import release as installed, remote_control, remote_runs, serve
from feedbax.web.services.remote_runs import StudioRemoteRuns

installed.Release.load = classmethod(lambda cls, contents: cls(Path(contents), {document!r}, "fixture"))
serve.installed_runtime = lambda release: None
remote_control.STREAM_REPEAT_SECONDS = 1
remote_runs.load_remote_runs = lambda paths, release: StudioRemoteRuns(
    (), (), attest=lambda *_: None, controllers=(paths.runpod_controller,),
)
serve.main()
"""

_INSTALLED_SERVICE = """
import shutil, sys
from pathlib import Path
import feedbax.revision
from feedbax.desktop import backends, release as installed
from feedbax.host import HostClient
from feedbax.host.python import python_argv

feedbax.revision.assert_feedbax_revision_exact = lambda locked: locked
HostClient.retire_runtime = lambda *_: {{"status": "released"}}  # the Host knows no such release
fixture = installed.Release(Path({contents!r}), {document!r}, "fixture")
installed.ServiceRuntime.checkout = classmethod(
    lambda cls, frontend: cls(Path(sys.executable), Path(shutil.which("uv")), None, fixture.contents, fixture)
)


def backend_argv(interpreter, *arguments):
    start = arguments.index("-m")
    return python_argv(interpreter, *arguments[:start], "-c", {backend!r}, *arguments[start + 2:])


backends.python_argv = backend_argv
"""


def _short_period_service(root: Path, period: float, log: Path, *, installed: bool = False) -> subprocess.Popen:
    """The Service of the home at ``root``, its backends' idle period ``period``, running until it is stopped. With
    ``installed``, it runs as an installed release's Service does and starts its home backend as one, with a release
    manifest and an owner of remote runs made for the home, and a stream that repeats each second so that the backend
    sees a closed stream at once."""
    document = {
        "bundle_id": FIXTURE_BUNDLE_PREFIX + "idle", "fixture_root": str(root), "source_commit": "0" * 40,
        "resources": {"feedbax_project": "."},
    }
    contents = Path(__file__).resolve().parents[1]
    code = (
        "import runpy\n"
        "from feedbax.desktop.backends import Backends\n"
        f"Backends.__init__.__kwdefaults__['idle_seconds'] = {period!r}\n"
        + (
            _INSTALLED_SERVICE.format(
                contents=str(contents), document=document, backend=_HOME_BACKEND.format(document=document),
            ) if installed else ""
        )
        + "runpy.run_module('feedbax.desktop', run_name='__main__', alter_sys=True)\n"
    )
    with log.open("ab") as output:
        return subprocess.Popen(
            same_python_argv("-c", code, "--home", str(root), "serve"),
            stdin=subprocess.DEVNULL, stdout=output, stderr=output, start_new_session=True,
        )


def _health(paths: AppPaths) -> dict | None:
    try:
        return call_operation(paths.service_socket, "health", timeout=HANG_SECONDS)
    except OSError:
        return None


def _backend_of(paths: AppPaths, service: int, folder: Path) -> psutil.Process:
    """The Service's backend that has opened ``folder``."""
    (record,) = (
        saved for saved in paths.control.glob("b*.json")
        if folder in {opened.path for opened in BackendRecord.read(saved).folders}
    )
    (process,) = (child for child in psutil.Process(service).children() if str(record) in child.cmdline())
    return process


def _processes(backend: psutil.Process) -> list[psutil.Process]:
    """The backend and the processes it started, each known by its pid and start time, so that a pid used again by
    another process does not read as the backend's."""
    return [backend, *backend.children(recursive=True)]


@pytest.mark.real_process(
    "A real Service ends a real project backend that nothing uses, keeps one whose window stays open, and starts"
    " another for the ended one's next command."
)
def test_an_unused_backend_ends_and_the_next_command_starts_another_while_an_open_window_keeps_its_own(tmp_path, shared_bytecode_store):
    """Caught: a backend nothing uses keeps its processes, its end takes the Service or another project's backend with
    it, or its project cannot be opened again."""
    from feedbax.bin.project_commands import invoke

    used = environment_project(tmp_path / "used")
    kept = environment_project(tmp_path / "kept")
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as workspace:
        root = Path(workspace).resolve()
        paths = share_store(addressed_home(root).paths, shared_bytecode_store)
        service = _short_period_service(root, 1.0, tmp_path / "service.log")
        try:
            pid = wait_until(lambda: _health(paths))["pid"]

            def command() -> None:
                assert invoke("status", [str(used), "--home", str(root)]) == 0

            with open_window(paths.service_socket, {"project_folder": str(kept)}, client="kept", timeout=HANG_SECONDS):
                kept_backend = _backend_of(paths, pid, kept)
                with open_window(
                    paths.service_socket, {"project_folder": str(used)}, client="used", timeout=HANG_SECONDS,
                ):
                    ended = _backend_of(paths, pid, used)
                    ended_processes = _processes(ended)
                    command()
                    temporary = set((paths.cache / "tmp").glob("b*"))
                    assert len(temporary) == 2
                wait_until(lambda: not any(process.is_running() for process in ended_processes))
                # The ended backend's temporary folder goes with it; the open window's backend keeps its own.
                wait_until(lambda: len(temporary & set((paths.cache / "tmp").glob("b*"))) == 1)
                assert call_operation(paths.service_socket, "health", timeout=HANG_SECONDS)["pid"] == pid
                command()
                assert _backend_of(paths, pid, used) != ended
                assert _backend_of(paths, pid, kept) == kept_backend
        finally:
            service.terminate()
            service.wait(HANG_SECONDS)
            HostClient(paths.host, interpreter=None).shutdown()


def _home_records(paths: AppPaths) -> list[Path]:
    return [saved for saved in paths.control.glob("b*.json") if BackendRecord.read(saved).release is not None]


def _home_backend(paths: AppPaths, service: int) -> psutil.Process | None:
    """The Service's home backend, the one whose record names a release."""
    records = _home_records(paths)
    if not records:
        return None
    (record,) = records
    (process,) = (child for child in psutil.Process(service).children() if str(record) in child.cmdline())
    return process


@pytest.mark.real_process(
    "A real Service's home backend process exists from the start of a held stream of the remote runs' states until"
    " the idle period after the stream is released, and not before or after."
)
def test_the_home_backend_lives_while_a_states_stream_is_held_and_ends_after_it_is_released(tmp_path):
    """Caught: the home backend ends under a held `/states` stream, so that the window's remote runs stop mid-stream;
    or it stays after the stream is released, or the Service ends with it."""
    period = 1.0
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as workspace:
        root = Path(workspace).resolve()
        paths = addressed_home(root).paths
        service = _short_period_service(root, period, tmp_path / "service.log", installed=True)
        try:
            pid = wait_until(lambda: _health(paths))["pid"]
            assert _home_backend(paths, pid) is None, "nothing has asked for the home backend"
            stream = _LocalConnection(paths.service_socket, timeout=HANG_SECONDS)
            try:
                stream.request("GET", FOLLOW_PATH)
                response = stream.getresponse()
                assert response.status == 200 and json.loads(response.readline())["version"] >= 0
                home = _home_backend(paths, pid)
                assert home is not None
                held = _processes(home)
                time.sleep(4 * period)  # real clock: the stream is held for four idle periods
                assert all(process.is_running() for process in held)
            finally:
                stream.close()
            wait_until(lambda: not any(process.is_running() for process in held))
            wait_until(lambda: not _home_records(paths))
            assert call_operation(paths.service_socket, "health", timeout=HANG_SECONDS)["pid"] == pid
        finally:
            service.terminate()
            service.wait(HANG_SECONDS)
            HostClient(paths.host, interpreter=None).shutdown()


def test_a_backend_that_only_the_read_after_an_update_used_ends_at_once_and_one_a_window_asked_for_does_not():
    """Caught: each project read after an update holds its backend for the idle period, or a window that arrives during
    the read loses its backend when the read ends."""
    app = _app()
    app.state.project_folders = SimpleNamespace(locations=ProjectLocations(Path("/absent")))
    transport = DesktopTransport(app, Endpoint.create(41236), use=Use(10, clock=lambda: 0.0))
    transport.register_ticket_route(lambda: False)
    transport.register_end_unused(lambda: False)
    with ExitStack() as stack:
        backend = _Clients(transport, stack)

        def ticket() -> str:
            reply = backend.control.post("/_desktop/ticket", json={"activity": True})
            return json.loads(reply.text.splitlines()[-1])["ticket"]

        own, window = ticket(), ticket()
        transport.spend_ticket(own)
        backend.exchange(window)
        assert backend.end_unused() == {"ended": False, "idle_in": 10}
        transport.asked = 0
        backend.control.post("/_desktop/ticket", json={"project_file": "/absent/none.feedbax"})
        transport.spend_ticket(ticket())
        with transport.use.held():
            assert backend.end_unused() == {"ended": False, "idle_in": 10}
        assert backend.end_unused() == {"ended": True, "idle_in": 0}


def test_an_update_reads_the_projects_not_yet_read_again_within_the_settings_period_whatever_services_ran_since(tmp_path):
    """Caught: a use is lost with the Service that recorded it, whether it stopped or crashed; a read cut short, or one
    that raised, is not made again at the next start; a use of a project loses that it was read; a project is read on
    a restart after its read ended, once older than Plan After Update, or at zero; the latest used is not first; or old
    uses stay for good."""
    settings, path = tmp_path / "studio.json", tmp_path / "last-use.json"
    day, now = 24 * 3600, time.time()

    def use(name: str, days: float) -> UsedProject:
        return UsedProject(path=tmp_path / name, inode=1, used=now - days * day)

    def service(source: str, *, reads: int | None = None) -> tuple[LastUses, list[str]]:
        """A Service started on ``source``, which reads the first ``reads`` of its projects again, or all of them."""
        uses = LastUses(path, lambda: plan_after_update(settings))
        unread = uses.unread(source)
        for project in unread[:reads]:
            uses.read(project, source)
        return uses, [project.path.name for project in unread]

    first, again = service("a")
    assert again == []
    first.used([use("monday", 6), use("last month", 30), use("yesterday", 1)])
    second, again = service("a")  # the first ended without a word
    assert again == ["yesterday", "monday"]
    second.used([use("today", 0), use("monday", 6.5)])
    assert service("a")[1] == ["today"]
    assert service("b", reads=1)[1] == ["today", "yesterday", "monday"]  # cut short after the first
    assert service("b", reads=0)[1] == ["yesterday", "monday"]  # one that raised
    assert service("b")[1] == ["yesterday", "monday"]
    assert service("b")[1] == []
    write_private_json(settings, {"app": {"planAfterUpdate": 2}})
    assert service("c")[1] == ["today", "yesterday"]
    assert "monday" not in path.read_text()
    write_private_json(settings, {"app": {"planAfterUpdate": 0}})
    uses, again = service("d")
    uses.used([use("today", 0)])
    assert again == [] and service("e")[1] == []


@pytest.mark.real_process(
    "Real Services record their projects' uses, one of them killed, and the Service that starts on other code starts a"
    " real backend for each project and ends it before the next."
)
def test_a_service_started_by_an_update_reads_the_used_projects_one_backend_at_a_time(tmp_path, shared_bytecode_store):
    """Caught: an update reads no project again, or not the latest used first; it holds a backend for each; a project
    whose folder is gone stops the others; or the read counts as a use."""
    from feedbax.bin.project_commands import invoke

    earlier, latest = environment_project(tmp_path / "earlier"), environment_project(tmp_path / "latest")
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as workspace:
        root = Path(workspace).resolve()
        paths = share_store(addressed_home(root).paths, shared_bytecode_store)

        def lines(text: str) -> list[str]:
            return [line for line in (tmp_path / "service.log").read_text().splitlines() if text in line]

        def reads() -> list[str]:
            found = [
                (line, log.parent.name.rpartition("-")[0]) for log in (paths.logs / "backends").glob("*/*.log")
                for line in log.read_text().splitlines() if "again after an update in" in line
            ]
            return [name for _, name in sorted(found)]

        def recorded() -> dict:
            return json.loads(paths.last_use.read_text())

        @contextmanager
        def service(*, killed: bool = False) -> Iterator[int]:
            process = _short_period_service(root, 2 * HANG_SECONDS, tmp_path / "service.log", installed=True)
            try:
                yield wait_until(lambda: _health(paths))["pid"]
            finally:
                process.kill() if killed else process.terminate()
                process.wait(HANG_SECONDS)

        try:
            for project in (earlier, latest):
                with service(killed=project is earlier):
                    assert invoke("status", [str(project), "--home", str(root)]) == 0
                    if project is latest:
                        wait_until(lambda: reads() == ["earlier"] and lines("Ending the backend"))
            left = recorded()
            assert [Path(each["path"]) for each in left["projects"]] == [latest, earlier]
            gone = {"path": str(tmp_path / "gone"), "inode": 1, "used": time.time(), "read": None}
            projects = [gone, *({**each, "read": "other"} for each in left["projects"])]
            write_private_json(paths.last_use, {"projects": projects})
            for record in paths.control.glob("b*.json"):
                record.unlink()  # the killed Service's, of a backend that ended with it
            ended = len(lines("Ending the backend"))
            with service():
                def settled() -> bool:
                    assert len(list(paths.control.glob("b*.json"))) <= 1
                    return len(lines("Ending the backend")) == ended + 2 and "other" not in str(recorded())

                wait_until(settled)
            assert reads()[1:] == ["latest", "earlier"]
            assert len(lines("Could not read")) == 1 and str(tmp_path / "gone") in lines("Could not read")[0]
            after = recorded()["projects"]
            assert [{**each, "read": None} for each in after] == [{**each, "read": None} for each in projects], "a read is no use"
            assert [each["read"] for each in after[1:]] == [after[1]["read"]] * 2 and after[1]["read"] not in (None, "other")
            assert after[0]["read"] is None, "a project that could not be read is read again"
        finally:
            HostClient(paths.host, interpreter=None).shutdown()
