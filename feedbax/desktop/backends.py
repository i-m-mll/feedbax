"""Route native project windows to the backend for the project's locked environment."""

from __future__ import annotations

import http.client
import logging
import os
import secrets
import shutil
import socket
import subprocess
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from threading import Event, Lock, Thread

from feedbax._private_json import read_private_json, write_private_json
from feedbax.backends import BackendProcess, BackendSupervisor
from feedbax.contracts.base import StrictModel
from feedbax.contracts.refusal import (
    BackendExited, BackendFailed, BackendUnavailable, Refused, RunningServiceDiffers, ServiceStopping, WindowMustReconnect,
    declared_refusals,
)
from feedbax.desktop.control import Endpoint, bind_studio, call_control, call_ticket
from feedbax.desktop.release import AppPaths, ServiceRuntime
from feedbax.host import HostClient, require_matching_host
from feedbax.host.python import python_argv
from feedbax.host.source import host_source
from feedbax.process_state import IDLE_SECONDS
from feedbax.project_environment import (
    ENVIRONMENT_VARIABLE, EnvironmentFailure, EnvironmentFault, StudioFeedbax, StudioRuntime, UvProject,
    environment_root, project_environment,
)
from feedbax.project_location import ProjectFolderLocation


_LOG = logging.getLogger("uvicorn.error")
KEPT_LOGS = 5
"""How many of an environment's backend logs remain: the newest."""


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
    """The app's control socket, where its one owner of remote runs answers; None when the app has no machines."""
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

    def ticket(self, location: ProjectFolderLocation, declaration: str) -> dict:
        """The backend's ready state, waited for as long as the backend runs: its startup imports the project's
        packages before it answers, which takes as long as it takes."""
        # Store the desired state first, so a reloader between this write and the ticket opens the same folder.
        with self.lock:
            if self.closed is not None:
                raise _again(self.closed)
            previous = self.record
            folders = {entry.path: entry for entry in previous.folders}
            folders[location.path] = OpenedFolder(path=location.path, inode=location.inode)
            if tuple(folders.values()) != previous.folders:
                updated = previous.model_copy(update={"folders": tuple(folders.values())})
                updated.write(self.record_path)
                self.record = updated
        selected = {"project_file": str(location.path / declaration), "folder_inode": location.inode}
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

    root: Path

    @contextmanager
    def __call__(self, phase: str) -> Iterator[None]:
        started = time.monotonic()
        outcome = "failed after"
        try:
            yield
            outcome = "took"
        finally:
            _LOG.info("Ticket for %s: %s %s %.1f s.", self.root, phase, outcome, time.monotonic() - started)

    def call[T](self, phase: str, function: Callable[..., T], *args: object) -> T:
        with self(phase):
            return function(*args)


def _again(refusal: Refused) -> Refused:
    return Refused(*refusal.refusals)


def _new_log(paths: AppPaths, root: Path, port: int) -> Path:
    """A new, empty log for a backend of the environment at ``root``, in Studio's own folder, after which only the
    newest ``KEPT_LOGS`` of that environment's logs remain."""
    folder = paths.logs / "backends" / f"{root.name}-{sha256(os.fsencode(root)).hexdigest()[:12]}"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    log = folder / f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-b{port}.log"
    log.touch(mode=0o600, exist_ok=False)
    for earlier in sorted(folder.glob("*.log"))[:-KEPT_LOGS]:
        earlier.unlink(missing_ok=True)
    return log


def _call(control: Path, action: str, body: dict, *, timeout: float) -> dict:
    try:
        return call_control(control, action, body=body, timeout=timeout)
    except (ConnectionError, FileNotFoundError, TimeoutError) as error:
        raise Refused(BackendUnavailable()) from error


class Backends:
    """One backend per uv project and one Host for the Studio home. A backend that exits, or that no window, command
    or job has used for ``idle_seconds``, ends alone, and the next ticket for its environment starts another.
    ``holds_window`` says whether a scripted window is open on an environment's backend. ``feedbax`` is the Feedbax
    the Service loaded, which every environment imports."""

    def __init__(
        self, paths: AppPaths, runtime: ServiceRuntime, *, remote_runs: Path | None = None,
        idle_seconds: float = IDLE_SECONDS, holds_window: Callable[[Path], bool] = lambda root: False,
    ) -> None:
        self._paths = paths
        self._remote_runs = remote_runs
        self.idle_seconds = idle_seconds
        self._holds_window = holds_window
        self._uv = str(runtime.uv)
        self._frontend = runtime.frontend
        self._runtime = runtime
        self.feedbax = StudioFeedbax(host_source(), runtime.feedbax_project)
        self._supervisor = BackendSupervisor[_Backend]()
        # Every backend ends with the Service that started it, so an earlier Service's backends have no files.
        for earlier in (paths.cache / "tmp").glob("b[0-9]*"):
            shutil.rmtree(earlier)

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

    def ticket(
        self, location: ProjectFolderLocation, declaration: str, *,
        preparing: Callable[[], None], starting: Callable[[], None], routed: Callable[[Path], None] = lambda root: None,
    ) -> dict | None:
        """The ready state of a ticket from the backend of the project's environment; ``routed`` hears that
        environment's root before the backend is asked, while no backend of it can end."""
        root = environment_root(location.path)
        if root is None:
            return None
        timed = _Phases(root)
        with timed("the environment's earlier ticket"):
            gate = self._supervisor.gate(root)
            gate.acquire()
        try:
            with timed("the environment check"):
                environment = project_environment(
                    location.path, uv=self._uv, feedbax=self.feedbax, store=self._paths.cache / "bytecode",
                    preparing=preparing,
                )
            if isinstance(environment, EnvironmentFailure):
                _LOG.info("%s", environment)
                code = "sync_failed" if environment.fault is EnvironmentFault.NO_UV else environment.fault.value
                refusal = declared_refusals()[code]
                raise Refused(
                    refusal(feedbax=str(environment.feedbax)) if environment.feedbax is not None and code == "feedbax_differs"
                    else refusal(),
                )
            if isinstance(environment, StudioRuntime):
                return None
            routed(root)
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="studio-host") as checks:
                matching = checks.submit(timed.call, "the Host check", require_matching_host, HostClient(
                    self._paths.host, interpreter=self._runtime.host_interpreter(environment.interpreter),
                ), self.feedbax.source)
                try:
                    with timed("the backend's start"):
                        backend = self._supervisor.serve(root, lambda: self._start(root, environment, starting))
                except (OSError, ValueError) as error:
                    _LOG.warning("Could not start project backend: %s", error)
                    raise Refused(BackendFailed()) from error
                if backend is None:
                    raise Refused(ServiceStopping())
                try:
                    matching.result()
                except Refused as error:
                    _LOG.warning("Project Host check failed: %s", error)
                    raise Refused(RunningServiceDiffers()) from error
            with timed("the backend's ticket"):
                ready = backend.ticket(location, declaration)
            if ready["source"]["sha256"] != environment.source["sha256"]:
                _LOG.info("Restarting the backend of %s, which started from other Feedbax source.", root)
                backend.process.restart()
                with timed("the restarted backend's ticket"):
                    ready = backend.ticket(location, declaration)
                if ready["source"]["sha256"] != environment.source["sha256"]:
                    _LOG.warning("The restarted backend of %s started from other Feedbax source.", root)
                    raise Refused(BackendFailed(log=str(backend.log)))
            return ready
        finally:
            gate.release()

    def _start(self, root: Path, environment: UvProject, starting: Callable[[], None]) -> _Backend:
        starting()
        with ExitStack() as scope:
            listener = scope.enter_context(bind_studio(self._paths, environment=environment.root))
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
            record = BackendRecord(
                port=endpoint.port, generation=endpoint.generation, session=secrets.token_urlsafe(32),
                frontend=self._frontend, preferences=self._paths.settings / "studio.json",
                last_seen=self._paths.last_seen, folders=(), remote_runs=self._remote_runs,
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

            def spawn() -> subprocess.Popen:
                fd, private_fd = listener.fileno(), channel.fileno()
                clear_temporary()
                temporary.mkdir(mode=0o700, parents=True)
                env = os.environ | {ENVIRONMENT_VARIABLE: str(environment.root), "TMPDIR": str(temporary)}
                env.pop("FEEDBAX_DESKTOP_RELEASE_ROOT", None)
                with log.open("ab") as output:
                    return subprocess.Popen(
                        python_argv(
                            str(environment.interpreter), "-I",
                            "-m", "feedbax.desktop.serve", "--fd", str(fd), "--owner", str(os.getpid()),
                            "--desktop-record", str(record_path), "--control-fd", str(private_fd),
                        ),
                        env=env, cwd=environment.root, pass_fds=(fd, private_fd), process_group=0,
                        stdout=output, stderr=subprocess.STDOUT,
                    )

            process = BackendProcess(spawn, str(environment.root))
            scope.callback(process.close)
            backend = _Backend(scope.pop_all(), record_path, control, record, process, log)

            def exited(result: int | Exception) -> None:
                with backend.lock:
                    answered = backend.answered
                _LOG.warning("The backend of %s wrote its output to %s.", root, log)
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

    def _end_when_unused(self, root: Path, backend: _Backend) -> None:
        """Ask ``backend`` whether it is unused each time it could be, and close it when it has ended. The question is
        asked under the environment's gate, so that no ticket is being issued while it is decided, and not while a
        scripted window is open on the backend."""
        wait = self.idle_seconds
        while not backend.ended.wait(wait):
            wait = self.idle_seconds
            gate = self._supervisor.gate(root)
            if not gate.acquire(blocking=False):
                continue
            try:
                if self._holds_window(root):
                    continue
                try:
                    answer = call_control(backend.control, "end-unused", body={}, timeout=None)
                except (OSError, http.client.HTTPException, ValueError, Refused) as error:
                    _LOG.warning("Could not ask the backend of %s whether it is used: %s", root, error)
                    continue
                if not answer["ended"]:
                    wait = answer["idle_in"]
                    continue
                if self._supervisor.discard(root, backend):
                    _LOG.info("Ending the backend of %s, which nothing has used for %g s.", root, self.idle_seconds)
                    backend.close()
                return
            finally:
                gate.release()

    def represented(self, generation: str, body: dict) -> dict:
        for backend in self._supervisor.active():
            if backend.record.generation == generation:
                return _call(backend.control, "represented-project", body, timeout=0.5)
        raise Refused(WindowMustReconnect())

    def close(self) -> None:
        self._supervisor.close()
