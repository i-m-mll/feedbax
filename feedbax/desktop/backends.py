"""Route native windows to backends: a project's window to the backend of its locked environment, and the Start and
Activity windows and every project with no environment of its own to the home backend."""

from __future__ import annotations

import http.client
import json
import logging
import os
import secrets
import shutil
import socket
import subprocess
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from hashlib import sha256
from pathlib import Path
from threading import Event, Lock, Thread

from feedbax._private_json import read_private_json, write_private_json
from feedbax.backends import BackendProcess, BackendSupervisor
from feedbax.contracts.base import StrictModel
from feedbax.contracts.refusal import (
    BackendExited, BackendFailed, BackendUnavailable, HostDidNotStart, HostDisconnected, HostSourceDiffers, HostUnanswered,
    ProtocolVersionDiffers, Refused, RunningServiceDiffers, ServiceStopping, WindowMustReconnect, declared_refusals,
)
from feedbax.desktop.control import (
    CONTROL_ROUTE, Endpoint, _LocalConnection, bind_studio, call_control, call_operation, call_ticket, forward,
)
from feedbax.desktop.last_use import LastUses, UsedProject
from feedbax.desktop.release import AppPaths, ServiceRuntime
from feedbax.host import HostClient, require_matching_host
from feedbax.host.python import python_argv
from feedbax.host.source import host_source
from feedbax.phases import waiting
from feedbax.process_state import IDLE_SECONDS
from feedbax.host.source import HostSource
from feedbax.orchestration.session import RecordsBehind, now_ms, recorded_live_sessions
from feedbax.project_environment import (
    ENVIRONMENT_VARIABLE, EnvironmentFailure, EnvironmentFault, StudioFeedbax, UvProject, environment_root,
    project_environment,
)
from feedbax.project_location import ProjectFolderLocation


_LOG = logging.getLogger("uvicorn.error")
KEPT_LOGS = 5
"""How many of an environment's backend logs remain: the newest."""
BACKEND_ENTRY = "feedbax.desktop.serve"
"""The module each backend runs."""


class HomeWindow(Enum):
    """A window of the home backend that opens no project."""

    START = "start"
    ACTIVITY = "activity"


@dataclass(frozen=True)
class ProjectWindow:
    location: ProjectFolderLocation
    declaration: str
    """The name of the project's declaration file in its folder."""


type Window = HomeWindow | ProjectWindow


def ticket_body(window: Window) -> dict:
    """What a backend's own ticket route is asked for ``window``."""
    match window:
        case ProjectWindow(location=location, declaration=declaration):
            return {"project_file": str(location.path / declaration), "folder_inode": location.inode}
        case HomeWindow.ACTIVITY:
            return {"activity": True}
        case HomeWindow.START:
            return {}


class OpenedFolder(StrictModel):
    path: Path
    inode: int


class BackendRecord(StrictModel):
    port: int
    generation: str
    session: str
    frontend: Path | None
    """The built Studio the backend serves; None for a Service without windows."""
    preferences: Path
    last_seen: Path
    folders: tuple[OpenedFolder, ...]
    remote_runs: Path | None = None
    """The Service's control socket, which forwards a call of the app's remote runs to the home backend that owns them;
    None for the home backend itself and when the app has no machines."""
    remote_records: tuple[Path, ...] = ()
    """With ``remote_runs``, the roots of the controllers whose records the backend reads itself."""
    release: Path | None = None
    """For the home backend of an installed Studio, the release's Contents: it checks the release's runtime at its start
    and owns the app's remote runs."""
    idle_seconds: float = IDLE_SECONDS
    """How long nothing must use the backend before it may end."""

    @classmethod
    def read(cls, path: Path) -> BackendRecord:
        return cls.model_validate(read_private_json(path, max_bytes=1024 * 1024))

    def write(self, path: Path) -> None:
        write_private_json(path, self.model_dump(mode="json"))


@dataclass
class _Backend:
    scope: ExitStack
    record_path: Path
    control: Path
    record: BackendRecord
    process: BackendProcess
    log: Path
    """The file the backend writes its standard output and error to."""
    lock: Lock = field(default_factory=Lock)
    answered: bool = False
    """Whether the backend has answered a ticket: until it does, its exit is a failure to start."""
    closed: Refused | None = None
    calls: set[socket.socket] = field(default_factory=set)
    """The ticket calls waiting on the backend, which closing it shuts down."""
    ended: Event = field(default_factory=Event)

    def ticket(self, window: Window) -> dict:
        """The backend's ready state, waited for as long as the backend runs: its startup imports the project's
        packages before it answers, which takes as long as it takes."""
        # Store the desired state first, so a reloader between this write and the ticket opens the same folder.
        with self.lock:
            if self.closed is not None:
                raise _again(self.closed)
            previous = self.record
            if isinstance(window, ProjectWindow):
                location = window.location
                folders = {entry.path: entry for entry in previous.folders}
                folders[location.path] = OpenedFolder(path=location.path, inode=location.inode)
                if tuple(folders.values()) != previous.folders:
                    updated = previous.model_copy(update={"folders": tuple(folders.values())})
                    updated.write(self.record_path)
                    self.record = updated
        selected = ticket_body(window)
        held: list[socket.socket] = []

        def connected(call: socket.socket) -> None:
            with self.lock:
                if self.closed is not None:
                    raise _again(self.closed)
                self.calls.add(call)
                held.append(call)

        try:
            try:
                ready = call_ticket(self.control, selected, timeout=None, connected=connected)
                with self.lock:
                    self.answered = True
                return ready
            except (OSError, http.client.HTTPException, ValueError, KeyError, Refused) as error:
                with self.lock:
                    closed = self.closed
                if closed is not None:
                    raise _again(closed) from error
                if isinstance(error, Refused):
                    raise
                _LOG.warning("Project backend ticket failed: %s", error)
                raise Refused(BackendFailed(log=str(self.log))) from error
            finally:
                with self.lock:
                    self.calls.difference_update(held)
        except BaseException:
            with self.lock:
                if not self.closed and self.record is not previous:
                    previous.write(self.record_path)
                    self.record = previous
            raise

    def close(self, refusal: Refused | None = None) -> None:
        """Refuse tickets from now on with ``refusal``, by default because the Service stops, and answer the ticket
        calls in flight with it."""
        with self.lock:
            if self.closed is not None:
                return
            self.closed = refusal if refusal is not None else Refused(ServiceStopping())
            calls = tuple(self.calls)
        self.ended.set()
        for call in calls:
            with suppress(OSError):
                call.shutdown(socket.SHUT_RDWR)
        self.scope.close()


@dataclass(frozen=True)
class _Phases:
    """Log how long each phase of one environment's ticket took, as it ends, so that a wait leaves a record."""

    root: Path | None

    @contextmanager
    def __call__(self, phase: str) -> Iterator[None]:
        started = time.monotonic()
        outcome = "failed after"
        try:
            with waiting(phase):
                yield
            outcome = "took"
        finally:
            _LOG.info(
                "Ticket for %s: %s %s %.1f s.", self.root or "the home backend", phase, outcome,
                time.monotonic() - started,
            )

    def call[T](self, phase: str, function: Callable[..., T], *args: object) -> T:
        with self(phase):
            return function(*args)


def _again(refusal: Refused) -> Refused:
    return Refused(*refusal.refusals)


def log_folder(paths: AppPaths, root: Path | None) -> Path:
    """Where the backends of the environment at ``root``, or the home backends, write their logs."""
    return paths.logs / "backends" / (
        "home" if root is None else f"{root.name}-{sha256(os.fsencode(root)).hexdigest()[:12]}"
    )


def _new_log(paths: AppPaths, root: Path | None, port: int) -> Path:
    """A new, empty log for a backend of the environment at ``root``, or the home backend's, in Studio's own folder,
    after which only the newest ``KEPT_LOGS`` of that environment's logs remain."""
    folder = log_folder(paths, root)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    log = folder / f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-b{port}.log"
    log.touch(mode=0o600, exist_ok=False)
    for earlier in sorted(folder.glob("*.log"))[:-KEPT_LOGS]:
        earlier.unlink(missing_ok=True)
    return log


def _reached(call: Callable[[], dict]) -> dict:
    try:
        return call()
    except (ConnectionError, FileNotFoundError, TimeoutError) as error:
        raise Refused(BackendUnavailable()) from error


class Backends:
    """One backend per uv project, the home backend (key None) for every window that has no environment of its own,
    and one Host for the Studio home. A backend that exits, or that no window, command or job has used for
    ``idle_seconds``, ends alone, and the next ticket for its environment starts another. ``holds_window`` says whether
    a scripted window is open on an environment's backend. ``feedbax`` is the Feedbax the Service loaded, which every
    environment imports.

    Where the app has remote runs (an installed release), the home backend owns them: the Service starts it when a
    remote session is live and forwards to it every call of the remote runs, starting it if none runs. It holds itself
    while a session is live, and otherwise ends by the same rule as any backend.

    ``last_uses`` records the use of each project; without it, none is recorded.

    ``entry`` is the module each backend runs: `BACKEND_ENTRY`, or a browser test's stand-in for it."""

    def __init__(
        self, paths: AppPaths, runtime: ServiceRuntime, *,
        idle_seconds: float = IDLE_SECONDS, holds_window: Callable[[Path | None], bool] = lambda root: False,
        entry: str = BACKEND_ENTRY, last_uses: LastUses | None = None,
    ) -> None:
        self._paths = paths
        self._entry = entry
        self.idle_seconds = idle_seconds
        self._holds_window = holds_window
        self._uv = str(runtime.uv)
        self._frontend = runtime.frontend
        self._runtime = runtime
        self.feedbax = StudioFeedbax(host_source(), runtime.feedbax_project)
        self._supervisor = BackendSupervisor[_Backend]()
        self._last_uses = last_uses
        self._closing = Event()
        self._forwarding = 0
        """Requests of the remote runs sent to the home backend that it has not yet begun to answer, which keep it from
        ending."""
        self._forwarding_lock = Lock()
        # Every backend ends with the Service that started it, so an earlier Service's backends have no files.
        for earlier in (paths.cache / "tmp").glob("b[0-9]*"):
            shutil.rmtree(earlier)

    def outdated(self) -> bool:
        """Whether the Feedbax source on disk differs from ``feedbax``, the one the Service loaded."""
        return host_source() != self.feedbax.source

    @property
    def _owns_remote_runs(self) -> bool:
        return self._runtime.release is not None

    def running(self) -> bool:
        """Whether any backend runs."""
        return bool(self._supervisor.active())

    def location(self, project: str) -> ProjectFolderLocation | None:
        for backend in self._supervisor.active():
            with backend.lock:
                for folder in backend.record.folders:
                    location = ProjectFolderLocation(folder.path, folder.inode)
                    if location.project_id == project:
                        return location
        return None

    @contextmanager
    def _gated(self, root: Path | None, timed: _Phases) -> Iterator[None]:
        """Hold the gate of ``root``'s backend: no other ticket for it is issued, and it is not ended, meanwhile."""
        with timed("the environment's earlier ticket"):
            gate = self._supervisor.gate(root)
            gate.acquire()
        try:
            yield
        finally:
            gate.release()

    def ticket(
        self, window: Window, *,
        preparing: Callable[[], None], starting: Callable[[], None],
        routed: Callable[[Path | None], None] = lambda root: None,
    ) -> dict:
        """The ready state of a ticket for ``window`` from the backend of the project's environment, or from the home
        backend; ``routed`` hears that environment's root, None for the home backend, before the backend is asked,
        while no backend of it can end."""
        if isinstance(window, ProjectWindow):
            location = window.location
            self._used([UsedProject(path=location.path, inode=location.inode, used=time.time())])
        return self._ticket(window, preparing, starting, routed)

    def _used(self, projects: Iterable[UsedProject]) -> None:
        if self._last_uses is not None:
            self._last_uses.used(projects)

    def _ticket(
        self, window: Window, preparing: Callable[[], None], starting: Callable[[], None],
        routed: Callable[[Path | None], None],
    ) -> dict:
        if isinstance(window, ProjectWindow) and (root := environment_root(window.location.path)) is not None:
            timed = _Phases(root)
            with self._gated(root, timed):
                with timed("the environment check"):
                    environment = project_environment(
                        window.location.path, uv=self._uv, feedbax=self.feedbax, store=self._paths.cache / "bytecode",
                        preparing=preparing,
                    )
                if isinstance(environment, EnvironmentFailure):
                    _LOG.info("%s", environment)
                    code = "sync_failed" if environment.fault is EnvironmentFault.NO_UV else environment.fault.value
                    refusal = declared_refusals()[code]
                    raise Refused(
                        refusal(feedbax=str(environment.feedbax))
                        if environment.feedbax is not None and code == "feedbax_differs" else refusal(),
                    )
                if isinstance(environment, UvProject):
                    routed(root)
                    return self._ready(root, window, environment.interpreter, environment.source, starting, timed)
        timed = _Phases(None)
        with self._gated(None, timed):
            routed(None)
            return self._ready(None, window, self._runtime.python, self.feedbax.source, starting, timed)

    def read_again(self, projects: Iterable[UsedProject]) -> None:
        """Have the backend of each of ``projects`` read it again, one after another, each backend started if none
        runs, and ended before the next project unless something else uses it. It is no use of the project, and holds no
        window. A project that cannot be read is passed over."""
        for project in projects:
            if self._closing.is_set():
                return
            try:
                self._read_again(project.location)
                if self._last_uses is not None:
                    self._last_uses.read(project, self.feedbax.source["sha256"])
            except Exception as error:  # noqa: BLE001  The other projects are read whatever one of them raises.
                _LOG.warning("Could not read %s again after the update: %r", project.path, error)

    def _read_again(self, location: ProjectFolderLocation) -> None:
        window = ProjectWindow(location, location.verify_declaration().name)
        routed: list[Path | None] = []
        try:
            ticket = self._ticket(window, lambda: None, lambda: None, routed.append)["ticket"]
            self._ask_read(routed[-1], location, ticket)
        finally:
            for root in routed:
                with self._gated(root, _Phases(root)):
                    if (backend := self._supervisor.kept(root)) is not None:
                        self._end_if_unused(root, backend)

    def _ask_read(self, root: Path | None, location: ProjectFolderLocation, ticket: str) -> None:
        """Wait while the backend of ``root`` reads the project it opened with ``ticket``."""
        backend = self._supervisor.kept(root)
        if backend is None:
            raise Refused(BackendUnavailable())
        connection = _LocalConnection(backend.control, timeout=None)
        try:
            connection.request(
                "POST", f"{CONTROL_ROUTE}/read-again",
                body=json.dumps({"project_id": location.project_id, "ticket": ticket}),
                headers={"Content-Type": "application/json"},
            )
            with connection.getresponse() as response:
                states = [line for line in map(json.loads, response) if "seconds" not in line]
        finally:
            connection.close()
        if states != [{"state": "read"}]:
            raise Refused(BackendUnavailable())

    def _ready(
        self, root: Path | None, window: Window, interpreter: Path, source: HostSource, starting: Callable[[], None],
        timed: _Phases,
    ) -> dict:
        """The ready state of ``window`` from the backend of ``root``, which runs ``interpreter`` and must have loaded
        ``source``, once the home's Host matches the Service's Feedbax. Called under the gate of ``root``."""
        host = HostClient(self._paths.host, interpreter=self._runtime.host_interpreter(interpreter))
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="studio-host") as checks:
            matching = checks.submit(timed.call, "the Host check", require_matching_host, host, self.feedbax.source)
            try:
                with timed("the backend's start"):
                    backend = self._serve(root, interpreter, starting)
            except (OSError, ValueError) as error:
                _LOG.warning("Could not start a Studio backend: %s", error)
                raise Refused(BackendFailed()) from error
            if backend is None:
                raise Refused(ServiceStopping())
            try:
                with waiting("the Host check"):
                    matching.result()
            except Refused as error:
                _LOG.warning("Project Host check failed: %s", error)
                raise _host_refusal(error, host.log) from error
        with timed("the backend's ticket"):
            ready = backend.ticket(window)
        if ready["source"]["sha256"] != source["sha256"]:
            _LOG.info("Restarting the backend of %s, which started from other Feedbax source.", root or "the home")
            backend.process.restart()
            with timed("the restarted backend's ticket"):
                ready = backend.ticket(window)
            if ready["source"]["sha256"] != source["sha256"]:
                _LOG.warning("The restarted backend of %s started from other Feedbax source.", root or "the home")
                raise Refused(BackendFailed(log=str(backend.log)))
        return ready

    def _serve(self, root: Path | None, interpreter: Path, starting: Callable[[], None]) -> _Backend | None:
        """The backend of ``root``, started if none runs; None once the Service stops."""
        remote_runs = self._paths.service_socket if root is not None and self._owns_remote_runs else None
        return self._supervisor.serve(root, lambda: self._start(root, interpreter, starting, remote_runs=remote_runs))

    def _start_home(self) -> _Backend:
        return self._start(None, self._runtime.python, lambda: None, remote_runs=None)

    def keep_remote_runs(self) -> None:
        """Start the home backend if the app's remote runs have a session to keep up: one approved, opening, open or
        closing, as the venue's controller recorded it. A session is not closed while one of its attempts is
        uncollected. Records of an earlier release are kept up too: the home backend brings them up to date when it
        starts."""
        if not self._owns_remote_runs:
            return
        try:
            live = bool(recorded_live_sessions(self._paths.runpod_controller, now_ms()))
        except RecordsBehind:
            live = True
        if live:
            with self._gated(None, _Phases(None)):
                self._supervisor.serve(None, self._start_home)

    def _to_home[T](self, send: Callable[[Path, Callable[[], None]], T]) -> T:
        """What ``send(control, accepted)`` returns for the home backend, started if none runs. ``send`` calls
        ``accepted`` once the backend has begun to answer, which is when the backend's own request in flight holds it.
        Until then the Service holds the backend from its gate, so that the end loop cannot end it between the gate and
        the backend's accept; the two holds never overlap."""
        with self._gated(None, _Phases(None)):
            home = self._supervisor.serve(None, self._start_home)
            if home is None:
                raise Refused(ServiceStopping())
            with self._forwarding_lock:
                self._forwarding += 1
        holding = [True]

        def accepted() -> None:
            with self._forwarding_lock:
                if holding:
                    holding.clear()
                    self._forwarding -= 1

        try:
            return send(home.control, accepted)
        except (ConnectionError, FileNotFoundError) as error:
            raise Refused(BackendUnavailable()) from error
        finally:
            accepted()

    def remote_runs(self, method: str, target: str, body: bytes) -> tuple[int, bytes]:
        """The home backend's answer to a call of the app's remote runs, started if none runs."""
        return self._to_home(lambda control, accepted: forward(control, method, target, body, accepted))

    @contextmanager
    def remote_runs_stream(self, target: str) -> Iterator[Callable[[], bytes]]:
        """The lines with which the home backend answers a stream of the app's remote runs at ``target``, started if
        none runs, read one at a time; an empty line once it ends. Leaving the block shuts the stream."""
        held: list[socket.socket] = []
        opened: list[_LocalConnection] = []

        def open_stream(control: Path, accepted: Callable[[], None]) -> Callable[[], bytes]:
            opened.append(_LocalConnection(control, timeout=None, connected=held.append))
            opened[0].request("GET", target)
            response = opened[0].getresponse()
            accepted()
            return response.readline

        try:
            yield self._to_home(open_stream)
        finally:
            for sock in held:
                with suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
            for connection in opened:
                connection.close()

    def live_sessions(self) -> list[str]:
        """The app's live remote sessions, which its home backend owns; none when that backend does not run."""
        home = self._supervisor.kept(None)
        if home is None or not self._owns_remote_runs:
            return []
        return _reached(lambda: call_operation(home.control, "readLiveSessions", timeout=None))["sessions"]

    def _start(
        self, root: Path | None, interpreter: Path, starting: Callable[[], None], *, remote_runs: Path | None,
    ) -> _Backend:
        starting()
        with ExitStack() as scope:
            listener = scope.enter_context(bind_studio(self._paths, environment=root))
            endpoint = Endpoint.create(listener.getsockname()[1])
            control = self._paths.backend_socket(endpoint.port)
            record_path = self._paths.control / f"b{endpoint.port}.json"
            control.unlink(missing_ok=True)
            scope.callback(control.unlink, missing_ok=True)
            scope.callback(record_path.unlink, missing_ok=True)
            channel = scope.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
            channel.bind(str(control))
            control.chmod(0o600)
            # The owner listens before handing off, so ticket requests wait for a starting backend.
            listener.listen()
            channel.listen()
            release = self._runtime.release
            record = BackendRecord(
                port=endpoint.port, generation=endpoint.generation, session=secrets.token_urlsafe(32),
                frontend=self._frontend, preferences=self._paths.settings / "studio.json",
                last_seen=self._paths.last_seen, folders=(), remote_runs=remote_runs,
                remote_records=(self._paths.runpod_controller,) if remote_runs is not None else (),
                release=release.contents if root is None and release is not None else None,
                idle_seconds=self.idle_seconds,
            )
            record.write(record_path)
            # The backend's temporary files end with its process: each process starts with the folder empty, and the
            # folder goes once the backend has ended.
            temporary = self._paths.cache / "tmp" / f"b{endpoint.port}"

            def clear_temporary() -> None:
                if temporary.exists():
                    shutil.rmtree(temporary)

            scope.callback(clear_temporary)
            # One log for the backend, which a restart after a signal appends to.
            log = _new_log(self._paths, root, endpoint.port)
            name = "the home backend" if root is None else str(root)

            def spawn() -> subprocess.Popen:
                fd, private_fd = listener.fileno(), channel.fileno()
                clear_temporary()
                temporary.mkdir(mode=0o700, parents=True)
                env = os.environ | {"TMPDIR": str(temporary)} | (
                    {} if root is None else {ENVIRONMENT_VARIABLE: str(root)}
                )
                env.pop("FEEDBAX_DESKTOP_RELEASE_ROOT", None)
                with log.open("ab") as output:
                    return subprocess.Popen(
                        python_argv(
                            str(interpreter), "-I",
                            "-m", self._entry, "--fd", str(fd), "--owner", str(os.getpid()),
                            "--desktop-record", str(record_path), "--control-fd", str(private_fd),
                        ),
                        env=env, cwd=root if root is not None else self._paths.workspace,
                        pass_fds=(fd, private_fd), process_group=0, stdout=output, stderr=subprocess.STDOUT,
                    )

            process = BackendProcess(spawn, name)
            scope.callback(process.close)
            backend = _Backend(scope.pop_all(), record_path, control, record, process, log)

            def exited(result: int | Exception) -> None:
                with backend.lock:
                    answered = backend.answered
                _LOG.warning("The backend of %s wrote its output to %s.", name, log)
                backend.close(Refused(
                    BackendExited(status=result, log=str(log)) if answered and isinstance(result, int)
                    else BackendFailed(log=str(log))
                ))

            self._supervisor.watch(root, process, f"studio-backend-{endpoint.port}", before_exit=exited)
            Thread(
                target=self._end_when_unused, args=(root, backend), name=f"studio-backend-{endpoint.port}-use",
                daemon=True,
            ).start()
            return backend

    def _kept_for(self, root: Path | None) -> bool:
        """Whether the backend of ``root`` is used by something only the Service knows: a scripted window open on it,
        or, for the home backend, a request of the remote runs it has not yet accepted."""
        if self._holds_window(root):
            return True
        with self._forwarding_lock:
            return root is None and self._forwarding > 0

    def _end_when_unused(self, root: Path | None, backend: _Backend) -> None:
        """Ask ``backend`` whether it is unused each time it could be, and close it when it has ended. The question is
        asked under the environment's gate, so that no ticket is being issued while it is decided, and not while
        something only the Service knows uses the backend."""
        wait = self.idle_seconds
        while not backend.ended.wait(wait):
            gate = self._supervisor.gate(root)
            if not gate.acquire(blocking=False):
                wait = self.idle_seconds
                continue
            try:
                wait = self._end_if_unused(root, backend)
            finally:
                gate.release()

    def _end_if_unused(self, root: Path | None, backend: _Backend) -> float:
        """Close ``backend`` if it has ended as unused, and otherwise give the seconds until it could be. Records the
        uses of projects it answers with. Called under the gate of ``root``."""
        if self._kept_for(root):
            return self.idle_seconds
        try:
            answer = call_control(backend.control, "end-unused", body={}, timeout=None)
        except (OSError, http.client.HTTPException, ValueError, Refused) as error:
            _LOG.warning("Could not ask the backend of %s whether it is used: %s", root or "the home", error)
            return self.idle_seconds
        self._used(UsedProject.model_validate(project) for project in answer["projects"])
        if not answer["ended"]:
            return answer["idle_in"]
        if self._supervisor.discard(root, backend):
            _LOG.info("Ending the backend of %s, which nothing uses.", root or "the home")
            backend.close()
        return self.idle_seconds

    def represented(self, generation: str, body: dict) -> dict:
        control = next(
            (backend.control for backend in self._supervisor.active() if backend.record.generation == generation), None,
        )
        if control is None:
            raise Refused(WindowMustReconnect())
        return _reached(lambda: call_control(control, "represented-project", body=body, timeout=0.5))

    def close(self) -> None:
        self._closing.set()
        self._supervisor.close()


def _host_refusal(refused: Refused, log: Path) -> Refused:
    """What a ticket states for the Host check's refusal: a Host of other source, or of another release, differs; the
    Host's own refusals name its ``log``."""
    match refused.refusals:
        case [HostSourceDiffers() | ProtocolVersionDiffers()]:
            return Refused(RunningServiceDiffers())
        case [HostDidNotStart() | HostDisconnected() | HostUnanswered() as refusal]:
            return Refused(refusal.model_copy(update={"log": str(log)}))
        case _:
            return refused
