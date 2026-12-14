"""Run Studio from a checkout against its own loopback backend and data home."""

from __future__ import annotations

import argparse
import errno
import fcntl
import os
import shlex
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from hashlib import sha256
from queue import SimpleQueue
from threading import Lock, Thread
from typing import NamedTuple
from urllib.parse import urlencode
from pathlib import Path
from tempfile import mkdtemp
from typing import BinaryIO

from feedbax.backends import BackendProcess, BackendSupervisor, rules_process, stop_process
from feedbax.desktop.release import AppPaths
from feedbax.contracts.refusal import Refused
from feedbax.host import HostClient, require_matching_host
from feedbax.host.io import OWNER_ENV
from feedbax.host.platform import end_with
from feedbax.host.python import python_argv
from feedbax.help import PENDING_FILE as HELP_PENDING_FILE, PENDING_VARIABLE as HELP_PENDING
from feedbax.host.source import host_source
from feedbax.project_environment import (
    ENVIRONMENT_VARIABLE, EnvironmentFailure, StudioFeedbax, StudioRuntime, environment_root, project_environment,
)
from feedbax.project_location import ProjectFolderLocation
from feedbax.web import launcher
from feedbax.web.origin import frontend_origins
from feedbax.web.serve import STUDIO_APP
from tests.support.home_service import end_service

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
HOST = "127.0.0.1"


_held: list[int] | None = None


def exit_on_signal(signum: int, _frame: object) -> None:
    if _held is not None:
        _held.append(signum)
        return
    raise SystemExit(128 + signum)


def spawn(scope: ExitStack, command: list[str], **options) -> subprocess.Popen:
    """Start a child that `scope` stops; a signal that arrives meanwhile ends the launcher once it is registered."""
    global _held
    _held = []
    try:
        process = subprocess.Popen(command, **options)
        scope.callback(stop_process, process)
    finally:
        held, _held = _held, None
    if held:
        raise SystemExit(128 + held[0])
    return process


def process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_until(check: Callable[[], bool], description: str, *, timeout: float = 5) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        if time.monotonic() >= deadline:
            raise TimeoutError(description)
        time.sleep(0.05)


def try_test_lock(lease: BinaryIO) -> bool:
    try:
        fcntl.lockf(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        if error.errno in {errno.EACCES, errno.EAGAIN}:
            return False
        raise
    return True


def stop_isolated_host(root: Path) -> None:
    if root.exists():
        HostClient(root, interpreter=None).shutdown("force")


class Runtime(NamedTuple):
    """The interpreter, working directory and environment of a backend."""

    interpreter: Path
    cwd: Path
    environment: dict[str, str]


STUDIO_RUNTIME = Runtime(Path(sys.executable), ROOT, {})


def backend_runtime(folder: Path | None, paths: AppPaths) -> Runtime | str:
    """The runtime of the backend that serves ``folder``, or why there is none."""
    if folder is None:
        return STUDIO_RUNTIME
    environment = project_environment(
        folder, uv=shutil.which("uv"), feedbax=StudioFeedbax(host_source(), ROOT), store=paths.cache / "bytecode",
    )
    if isinstance(environment, EnvironmentFailure):
        return str(environment)
    if isinstance(environment, StudioRuntime):
        return STUDIO_RUNTIME
    return Runtime(environment.interpreter, environment.root, {ENVIRONMENT_VARIABLE: str(environment.root)})


def project_location(port: int, project_id: str) -> str:
    return f"http://{HOST}:{port}/?{urlencode({'project': project_id})}"


@dataclass
class BrowserBackend:
    scope: ExitStack
    path: Path
    record: launcher.BrowserBackendRecord
    lock: Lock

    def remember(self, folder: launcher.BrowserFolder) -> None:
        with self.lock:
            entries = {entry.path: entry for entry in self.record.folders}
            if entries.get(folder.path) != folder:
                entries[folder.path] = folder
                updated = self.record.model_copy(update={"folders": tuple(entries.values())})
                updated.write(self.path)
                self.record = updated

    def close(self) -> None:
        self.scope.close()


def bind(scope: ExitStack, port: int) -> socket.socket:
    listener = scope.enter_context(socket.socket())
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind((HOST, port))
    except OSError as error:
        raise OSError(f"Could not bind Studio port {port}: {error.strerror}") from error
    listener.listen()
    return listener


class BrowserBackends:
    def __init__(self, paths: AppPaths, frontend: Path | None, app: str, channel: Path) -> None:
        self.paths, self.frontend, self.app, self.channel = paths, frontend, app, channel
        self.exits: SimpleQueue[int | Exception] = SimpleQueue()
        self.supervisor = BackendSupervisor[BrowserBackend](self.exits.put)
        self.records = paths.config / "browser-backends"
        self.records.mkdir(mode=0o700, exist_ok=True)
        records = map(launcher.BrowserBackendRecord.read, sorted(self.records.glob("*.json")))
        self.saved = {record.root: record for record in records}

    def restore(self, selected: Path | None, runtime: Runtime, port: int, backend_port: int) -> str:
        primary = self.start(runtime, (port, backend_port))
        address = (
            self.open(selected, listed=True, running=primary) if selected is not None else f"http://{HOST}:{primary.record.port}/"
        )
        for root, record in self.saved.items():
            if root == primary.record.root or not record.folders:
                continue
            runtime = backend_runtime(root, self.paths)
            if isinstance(runtime, str):
                print(runtime, file=sys.stderr, flush=True)
            else:
                self.start(runtime)
        self.start(STUDIO_RUNTIME)
        return address

    def start(self, runtime: Runtime, ports: tuple[int, int] | None = None) -> BrowserBackend:
        root = runtime.cwd if ENVIRONMENT_VARIABLE in runtime.environment else None
        backend = self.supervisor.serve(root, lambda: self._start(root, runtime, ports))
        if backend is None:
            raise RuntimeError("Studio's launcher is stopping")
        return backend

    def _start(self, root: Path | None, runtime: Runtime, ports: tuple[int, int] | None) -> BrowserBackend:
        saved = self.saved.get(root)
        port, backend_port = ports or (0, 0)
        if saved is not None:
            port, backend_port = saved.port, saved.backend_port
        with ExitStack() as scope:
            if self.frontend is None:
                if not port:
                    with ExitStack() as reservation:
                        port = bind(reservation, 0).getsockname()[1]
                listener = bind(scope, backend_port if backend_port != port else 0)
                second = None
                backend_port = listener.getsockname()[1]
                vite = subprocess.Popen(
                    ["bun", "--bun", "vite", "--host", HOST, "--port", str(port), "--strictPort"],
                    cwd=WEB, env=os.environ | {
                        "VITE_FEEDBAX_API_PORT": str(backend_port),
                        "FEEDBAX_VITE_CACHE_DIR": str(self.paths.cache / "vite" / str(port)),
                    },
                )
                scope.callback(stop_process, vite)
                Thread(target=lambda: self.exits.put(vite.wait()), name=f"studio-frontend-{port}", daemon=True).start()
            else:
                listener = bind(scope, port)
                port = listener.getsockname()[1]
                second = bind(scope, backend_port) if backend_port and backend_port != port else None
                backend_port = second.getsockname()[1] if second is not None else port

            rules = scope.enter_context(rules_process(frontend_origins(port)))
            name = sha256(os.fsencode(root)).hexdigest() if root is not None else "studio"
            path = self.records / f"{name}.json"
            record = launcher.BrowserBackendRecord(
                root=root, port=port, backend_port=backend_port, frontend=self.frontend,
                folders=saved.folders if saved is not None else (),
            )
            record.write(path)
            fd = listener.fileno()
            command = python_argv(
                str(runtime.interpreter), "-m", "feedbax.web.serve", "--owner", str(os.getpid()),
                "--app", self.app, "--frontend-port", str(port), "--launcher", str(self.channel),
                "--rules", rules, "--browser-record", str(path), "--fd", str(fd),
            )
            fds = (fd,)
            if second is not None:
                command.extend(("--also-fd", str(second.fileno())))
                fds = (fd, second.fileno())
            pid_file = self.paths.cache / ("backend.pid" if ports is not None else f"backend-{port}.pid")
            scope.callback(pid_file.unlink, missing_ok=True)

            def start() -> subprocess.Popen:
                process = subprocess.Popen(
                    command, cwd=runtime.cwd, pass_fds=fds, env=os.environ | runtime.environment, process_group=0,
                )
                pid_file.write_text(f"{process.pid}\n")
                return process

            process = BackendProcess(start, str(root) if root is not None else "Studio")
            scope.callback(process.close)
            self.supervisor.watch(root, process, f"studio-backend-{port}")
            return BrowserBackend(scope.pop_all(), path, record, Lock())

    def open(self, folder: Path, *, listed: bool, running: BrowserBackend | None = None) -> str:
        location = ProjectFolderLocation.selected(folder)
        location.verify_declaration()
        with self.supervisor.gate(environment_root(location.path)):
            if running is None:
                runtime = backend_runtime(location.path, self.paths)
                if isinstance(runtime, str):
                    raise ValueError(runtime)
                running = self.start(runtime)
            running.remember(launcher.BrowserFolder(path=location.path, inode=location.inode, listed=listed))
        return project_location(running.record.port, location.project_id)

    def remove(self, folder: Path) -> None:
        for backend in self.supervisor.active():
            for entry in backend.record.folders:
                if entry.path == folder:
                    backend.remember(entry.model_copy(update={"listed": False}))

    def folders(self, *, dialog: bool) -> launcher.OpenedFolders:
        opened: list[Path] = []
        locations: dict[str, str] = {}
        for backend in self.supervisor.active():
            record = backend.record
            for item in record.folders:
                if item.listed:
                    opened.append(item.path)
                project_id = item.location.project_id
                locations[project_id] = project_location(record.port, project_id)
        return launcher.OpenedFolders(folders=sorted(opened), dialog=dialog, locations=locations)

    def wait(self) -> int:
        result = self.exits.get()
        if isinstance(result, Exception):
            raise result
        return result


FOLDER_DIALOG = (
    "osascript", "-e", "try", "-e", "activate", "-e", "POSIX path of (choose folder)",
    "-e", "on error number -128", "-e", 'return ""', "-e", "end try",
)


class FolderLauncher:
    """The private channel through which the backends ask the launcher to show dialogs and open folders."""

    def __init__(self, picker: Sequence[str] | None) -> None:
        self.backends: BrowserBackends
        self.picker = picker
        self.dialog = Lock()

    def answer(self, request: launcher.Folders | launcher.Choose | launcher.Add | launcher.Remove):
        match request:
            case launcher.Folders():
                return self.backends.folders(dialog=self.picker is not None)
            case launcher.Choose():
                return self.choose()
            case launcher.Add(folder=folder, listed=listed):
                try:
                    return launcher.Opened(location=self.backends.open(folder, listed=listed))
                except (OSError, ValueError) as error:
                    return launcher.Refused(reason=str(error))
            case launcher.Remove(folder=folder):
                self.backends.remove(folder)
                return launcher.Done()

    def choose(self) -> launcher.Chosen | launcher.Refused:
        if self.picker is None:
            return launcher.Refused(reason="This Studio cannot show a folder dialog.")
        if not self.dialog.acquire(blocking=False):
            return launcher.Refused(reason="A folder dialog is already open.", busy=True)
        try:
            picked = subprocess.run(self.picker, capture_output=True, text=True, check=False)
        finally:
            self.dialog.release()
        if picked.returncode:
            reason = picked.stderr.strip() or f"The folder dialog exited with {picked.returncode}."
            return launcher.Refused(reason=reason)
        chosen = picked.stdout.strip()
        return launcher.Chosen(folder=Path(chosen) if chosen else None)

    def serve(self, scope: ExitStack) -> Path:
        """Answer the backend on a socket in a new owner-only directory, until ``scope`` closes; return its path."""
        directory = Path(mkdtemp(prefix="feedbax-launcher-", dir="/tmp"))
        scope.callback(shutil.rmtree, directory, ignore_errors=True)
        path = directory / "channel.sock"
        answer = self.answer

        class Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                reply = answer(launcher.LauncherRequest.validate_json(self.rfile.read()))
                self.wfile.write(reply.model_dump_json().encode())

        server = socketserver.ThreadingUnixStreamServer(str(path), Handler)
        server.daemon_threads = True
        scope.callback(server.server_close)
        scope.callback(server.shutdown)
        Thread(target=server.serve_forever, name="launcher-channel", daemon=True).start()
        return path


def seed_jax_cache(shared: Path, host_root: Path) -> None:
    host_root.mkdir(mode=0o700, parents=True)
    subprocess.run(["cp", "-cR", f"{shared}/", str(host_root / "jax")], check=True)
    (host_root / "jax").chmod(0o700)


def publish_jax_cache(host_root: Path, shared: Path) -> None:
    """Link this home's JAX cache entries, which JAX names by content and Feedbax writes whole, into the shared cache."""
    for entry in (host_root / "jax").glob("*-cache"):
        try:
            os.link(entry, shared / entry.name)
        except FileExistsError:
            pass


def stop_host_workers(host_root: Path) -> None:
    """Stop the workers a stopped Host leaves running, which may still write to the home."""
    found = subprocess.run(["pgrep", "-f", str(host_root / "workers")], capture_output=True, text=True)
    pids = [int(pid) for pid in found.stdout.split()]
    for pid in pids:
        with suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    wait_until(lambda: not any(process_exists(pid) for pid in pids), f"Studio workers did not exit in {host_root}")


def finish_test_home(home: Path, host_root: Path, *, remove: bool, jax_cache: Path | None) -> None:
    end_service(AppPaths.resolve(instance_root=home))
    stop_isolated_host(host_root)
    stop_host_workers(host_root)
    if jax_cache is not None and (host_root / "jax").is_dir():
        publish_jax_cache(host_root, jax_cache)
    if remove:
        shutil.rmtree(home)


def claim_test_home(home: Path, paths: AppPaths, args: argparse.Namespace, scope: ExitStack) -> None:
    if paths.host.resolve() != paths.host:
        raise ValueError(f"Studio test host must be contained in {home}")
    home.mkdir(mode=0o700, parents=True, exist_ok=not args.remove_test_home)
    lease = scope.enter_context((home / ".studio-test.lock").open("a+b"))
    if not try_test_lock(lease):
        raise RuntimeError(f"Another Studio test launcher owns {home}")
    if args.jax_cache is not None:
        seed_jax_cache(args.jax_cache, paths.host)
    scope.callback(finish_test_home, home, paths.host, remove=args.remove_test_home, jax_cache=args.jax_cache)


def serve(home: Path, args: argparse.Namespace, scope: ExitStack, backend_app: str) -> int:
    if args.project is not None:
        try:
            ProjectFolderLocation.selected(args.project).verify_declaration()
        except (OSError, ValueError) as error:
            raise SystemExit(str(error)) from error
    paths = AppPaths.resolve(instance_root=home)
    runtime = backend_runtime(args.project, paths)
    if isinstance(runtime, str):
        raise SystemExit(runtime)
    port = args.port or (3009 if args.preview or args.preview_from else 3008)
    backend_port = args.backend_port or (0 if args.preview or args.preview_from else port + 5000)
    if args.owner is not None:
        claim_test_home(home, paths, args, scope)
    folders = FolderLauncher(args.folder_picker)
    channel = folders.serve(scope)
    paths.configure_studio()
    os.environ.update(
        {HELP_PENDING: str(paths.state / HELP_PENDING_FILE)},
        XDG_CACHE_HOME=str(paths.cache),
    )
    os.environ.pop("VITE_FEEDBAX_E2E", None)
    print(f"Studio data home: {home}", flush=True)
    # Saved-project reads observe the host without starting it, so the launcher starts it.
    try:
        require_matching_host(HostClient(paths.host, interpreter=Path(sys.executable)), host_source())
    except Refused as error:
        raise SystemExit(str(error)) from error

    frontend = None
    if args.preview_from:
        if not (args.preview_from / "index.html").is_file():
            raise ValueError(f"No Studio preview built at {args.preview_from}")
        frontend = args.preview_from.resolve()
    if args.preview:
        frontend = paths.cache / "dist"
        # A walkthrough: its build stamps each element with where it is written, and its pages load the notes toolbar.
        os.environ["FEEDBAX_WALKTHROUGH"] = "1"
        build = spawn(
            scope, ["bun", "--bun", "vite", "build", "--outDir", str(frontend), "--emptyOutDir"], cwd=WEB,
        )
        build_code = build.wait()
        if build_code:
            return build_code
    backends = BrowserBackends(paths, frontend, backend_app, channel)
    folders.backends = backends
    scope.callback(backends.supervisor.close)
    location = backends.restore(args.project, runtime, port, backend_port)
    print(f"Studio: {location}", flush=True)
    return backends.wait()


def main(*, backend_app: str = STUDIO_APP) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, help="keep Studio data in this directory")
    parser.add_argument("--port", type=int, help="frontend port (default: 3008 or 3009 with --preview)")
    parser.add_argument("--backend-port", type=int, help="API listener for development or local test tooling")
    parser.add_argument(
        "--project", type=Path,
        help="open this project folder in place, with the backend in the environment of the uv project containing it",
    )
    parser.add_argument(
        "--folder-picker", type=shlex.split, default=FOLDER_DIALOG if sys.platform == "darwin" else None,
        help="the command that shows the folder dialog and prints the chosen folder, or nothing when cancelled",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true",
                      help="build and serve the production frontend for a walkthrough: source-stamped, with the notes toolbar")
    mode.add_argument("--preview-from", type=Path, help="serve the existing production frontend build")
    parser.add_argument(
        "--remove-test-home", action="store_true", help="remove a new test home after its jobs settle"
    )
    parser.add_argument(
        "--jax-cache",
        type=Path,
        help="seed a new test home's JAX compilation cache from this directory and add its new entries back",
    )
    args = parser.parse_args()
    if args.project is not None:
        args.project = args.project.expanduser().resolve()
    raw_owner = os.environ.get(OWNER_ENV)
    args.owner = None
    if raw_owner is not None:
        if not raw_owner.isdecimal() or int(raw_owner) <= 1:
            parser.error(f"{OWNER_ENV} must identify a test runner process")
        args.owner = int(raw_owner)
    if args.owner is not None and args.home is None:
        parser.error("a test runner requires --home")
    if args.remove_test_home and args.owner is None:
        parser.error("--remove-test-home requires the main test launcher")
    if args.jax_cache is not None and (args.owner is None or not args.jax_cache.is_dir()):
        parser.error("--jax-cache requires the main test launcher and an existing directory")

    signal.signal(signal.SIGINT, exit_on_signal)
    signal.signal(signal.SIGTERM, exit_on_signal)
    if args.owner is not None:
        end_with(args.owner)
    with ExitStack() as scope:
        if args.home is None:
            # Retain the home if cleanup fails and a detached worker may still need it.
            home = Path(mkdtemp(prefix="feedbax-studio-")).resolve()
        else:
            home = args.home.expanduser().resolve()
        try:
            return serve(home, args, scope, backend_app)
        finally:
            # A repeated interrupt does not cut the cleanup short; SIGTERM does.
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            scope.close()
            if args.home is None:
                end_service(AppPaths.resolve(instance_root=home))
                stop_isolated_host(AppPaths.resolve(instance_root=home).host)
                shutil.rmtree(home)


if __name__ == "__main__":
    sys.exit(main())
