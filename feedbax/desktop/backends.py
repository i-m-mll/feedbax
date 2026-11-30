"""Route native project windows to the backend for the project's locked environment."""

from __future__ import annotations

import os
import secrets
import socket
import subprocess
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock, Thread

from fastapi import HTTPException

from feedbax.backends import BackendProcess
from feedbax.contracts.base import StrictModel
from feedbax.desktop.control import (
    Endpoint, _ControlRefused, _read_private_json, bind_studio, call_control, write_private_json,
)
from feedbax.desktop.release import AppPaths, Release
from feedbax.host import HostClient, HostError, require_matching_host
from feedbax.host.source import host_source
from feedbax.project_environment import (
    ENVIRONMENT_VARIABLE, EnvironmentFailure, StudioRuntime, UvProject, environment_root, project_environment,
)
from feedbax.project_folder import ProjectFolderLocation


class OpenedFolder(StrictModel):
    path: Path
    identity: tuple[int, int]


class BackendRecord(StrictModel):
    port: int
    generation: str
    session: str
    frontend: Path
    preferences: Path
    folders: tuple[OpenedFolder, ...]

    @classmethod
    def read(cls, path: Path) -> BackendRecord:
        return cls.model_validate(_read_private_json(path, max_bytes=1024 * 1024))

    def write(self, path: Path) -> None:
        write_private_json(path, self.model_dump(mode="json"))


@dataclass
class _Backend:
    scope: ExitStack
    record_path: Path
    control: Path
    record: BackendRecord
    lock: Lock = field(default_factory=Lock)
    closed: bool = False

    def ticket(self, location: ProjectFolderLocation, declaration: str | None) -> dict:
        # Store the desired state first, so a reloader between this write and the ticket opens the same folder.
        with self.lock:
            if self.closed:
                raise HTTPException(503, "Studio service is stopping")
            previous = self.record
            folders = {entry.path: entry for entry in previous.folders}
            folders[location.path] = OpenedFolder(path=location.path, identity=location.identity)
            if tuple(folders.values()) != previous.folders:
                updated = previous.model_copy(update={"folders": tuple(folders.values())})
                updated.write(self.record_path)
                self.record = updated
        selected = (
            {"project_file": str(location.path / declaration)} if declaration is not None
            else {"project_folder": str(location.path)}
        )
        try:
            return _call(self.control, "ticket", selected | {"folder_identity": location.identity}, timeout=60)
        except BaseException:
            with self.lock:
                if not self.closed and self.record is not previous:
                    previous.write(self.record_path)
                    self.record = previous
            raise

    def close(self) -> None:
        with self.lock:
            self.closed = True
        self.scope.close()


def _call(control: Path, action: str, body: dict, *, timeout: float) -> dict:
    try:
        return call_control(control, action, body=body, timeout=timeout)
    except _ControlRefused as error:
        raise HTTPException(error.status, str(error)) from error
    except (ConnectionError, FileNotFoundError, TimeoutError) as error:
        raise HTTPException(503, "The project backend is unavailable.") from error


class Backends:
    """One backend per uv project and one Host for the Studio home."""

    def __init__(self, paths: AppPaths, release: Release, on_exit: Callable[[int | Exception], None]) -> None:
        self._paths = paths
        self._uv = str(release.resource("uv"))
        self._frontend = release.resource("studio")
        self._host = HostClient(paths.host, interpreter=release.resource("python"))
        self._source = host_source()
        self._on_exit = on_exit
        self._lock = Lock()
        self._environments: dict[Path, Lock] = {}
        self._running: dict[Path, _Backend] = {}
        self._generations: dict[str, _Backend] = {}
        self._closed = False

    def location(self, project: str) -> ProjectFolderLocation | None:
        with self._lock:
            running = tuple(self._running.values())
        for backend in running:
            with backend.lock:
                for folder in backend.record.folders:
                    location = ProjectFolderLocation(folder.path, folder.identity)
                    if location.project_id == project:
                        return location
        return None

    def ticket(self, location: ProjectFolderLocation, declaration: str | None) -> dict | None:
        root = environment_root(location.path)
        if root is None:
            return None
        location.verify_declaration(expected=declaration)
        with self._lock:
            gate = self._environments.setdefault(root, Lock())
        with gate:
            environment = project_environment(location.path, uv=self._uv, feedbax=self._source)
            if isinstance(environment, EnvironmentFailure):
                raise HTTPException(422, str(environment))
            if isinstance(environment, StudioRuntime):
                return None
            try:
                require_matching_host(self._host)
            except HostError as error:
                raise HTTPException(422, str(error)) from error
            with self._lock:
                if self._closed:
                    raise HTTPException(503, "Studio service is stopping")
                backend = self._running.get(root)
                if backend is None:
                    backend = self._start(environment)
                    self._running[root] = backend
                    self._generations[backend.record.generation] = backend
            return backend.ticket(location, declaration)

    def _start(self, environment: UvProject) -> _Backend:
        with ExitStack() as scope:
            listener = scope.enter_context(bind_studio(self._paths, environment=environment.root))
            endpoint = Endpoint.create(listener.getsockname()[1])
            control = self._paths.control / f"b{endpoint.port}.sock"
            record_path = control.with_suffix(".json")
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
                folders=(),
            )
            record.write(record_path)

            def spawn() -> subprocess.Popen:
                fd, private_fd = listener.fileno(), channel.fileno()
                env = os.environ | {ENVIRONMENT_VARIABLE: str(environment.root)}
                env.pop("FEEDBAX_DESKTOP_RELEASE_ROOT", None)
                return subprocess.Popen(
                    [
                        str(environment.interpreter), "-I", "-B", "-m", "feedbax.desktop.serve",
                        "--fd", str(fd), "--owner", str(os.getpid()),
                        "--desktop-record", str(record_path), "--control-fd", str(private_fd),
                    ],
                    env=env, cwd=environment.root, pass_fds=(fd, private_fd), process_group=0,
                )

            process = BackendProcess(spawn, str(environment.root))
            scope.callback(process.close)
            Thread(target=self._watch, args=(process,), name=f"studio-backend-{endpoint.port}", daemon=True).start()
            return _Backend(scope.pop_all(), record_path, control, record)

    def _watch(self, process: BackendProcess) -> None:
        try:
            code = process.wait()
        except Exception as error:
            self._on_exit(error)
        else:
            if code is not None:
                self._on_exit(code)

    def represented(self, generation: str, body: dict) -> dict:
        with self._lock:
            backend = self._generations.get(generation)
        if backend is None:
            raise HTTPException(409, "The project window needs to reconnect.")
        return _call(backend.control, "represented-project", body, timeout=0.5)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            backends = tuple(self._running.values())
            self._running.clear()
            self._generations.clear()
        for backend in backends:
            backend.close()
