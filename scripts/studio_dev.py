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
from functools import partial
from queue import SimpleQueue
from threading import Lock, Thread
from typing import NamedTuple
from urllib.parse import urlencode
from pathlib import Path
from tempfile import mkdtemp
from typing import BinaryIO

from feedbax.desktop.release import AppPaths
from feedbax.host import HostClient, HostError, require_matching_host
from feedbax.host.io import OWNER_ENV
from feedbax.host.platform import end_with
from feedbax.help import PENDING_FILE as HELP_PENDING_FILE, PENDING_VARIABLE as HELP_PENDING
from feedbax.host.source import host_source
from feedbax.project_environment import ENVIRONMENT_VARIABLE, EnvironmentFailure, StudioRuntime, project_environment
from feedbax.project_folder import ProjectFolderLocation
from feedbax.web import launcher
from feedbax.web.origin import frontend_origins
from feedbax.web.rules import rules_process
from feedbax.web.serve import STUDIO_APP

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
HOST = "127.0.0.1"


def stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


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
        scope.callback(stop, process)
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


def end_group(process: subprocess.Popen) -> None:
    """Stop ``process``, which leads its own process group, then every process still in that group."""
    stop(process)
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)

    def gone() -> bool:
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return True
        return False

    wait_until(gone, f"The processes of Studio backend {process.pid} did not exit")


def stop_isolated_host(root: Path) -> None:
    if root.exists():
        HostClient(root, interpreter=None).shutdown("force")


class Runtime(NamedTuple):
    """The interpreter, working directory and environment of a backend."""

    interpreter: Path
    cwd: Path
    environment: dict[str, str]


STUDIO_RUNTIME = Runtime(Path(sys.executable), ROOT, {})


def backend_runtime(folder: Path | None) -> Runtime | str:
    """The runtime of the backend that serves ``folder``, or why there is none."""
    if folder is None:
        return STUDIO_RUNTIME
    environment = project_environment(folder, uv=shutil.which("uv"), feedbax=host_source())
    if isinstance(environment, EnvironmentFailure):
        return str(environment)
    if isinstance(environment, StudioRuntime):
        return STUDIO_RUNTIME
    return Runtime(environment.interpreter, environment.root, {ENVIRONMENT_VARIABLE: str(environment.root)})


def project_location(port: int, folder: Path) -> str:
    """The URL of the project window of ``folder``, served by this launcher's frontend."""
    return f"http://{HOST}:{port}/?{urlencode({'project': ProjectFolderLocation.selected(folder).project_id})}"


class Backend:
    """The backend process on the listening socket this launcher holds, replaced when its runtime changes.

    ``command`` is the backend's command after its interpreter, which the runtime names. The backend leads its own
    process group, so that ending the group ends a reloader's child too, which outlives a killed reloader.
    """

    def __init__(self, scope: ExitStack, command: list[str], listener: socket.socket, runtime: Runtime, pid_file: Path):
        self.command = command
        self.listener = listener
        self.runtime = runtime
        self.pid_file = pid_file
        self.lock = Lock()
        self.closed = False
        # The backend ends with this launcher however it ends, SIGKILL included, so a signal before this is safe.
        self.process = self._spawn()
        scope.callback(self.close)

    def _spawn(self) -> subprocess.Popen:
        fd = self.listener.fileno()
        process = subprocess.Popen(
            [str(self.runtime.interpreter), *self.command, "--fd", str(fd)],
            cwd=self.runtime.cwd, pass_fds=(fd,), env=os.environ | self.runtime.environment, process_group=0,
        )
        self.pid_file.write_text(f"{process.pid}\n")
        return process

    def replace(self, runtime: Runtime) -> None:
        """Stop the backend, which finishes the requests it holds, and start one in ``runtime`` on the same socket."""
        with self.lock:
            if self.closed:
                return
            end_group(self.process)
            self.runtime = runtime
            self.process = self._spawn()

    def close(self) -> None:
        with self.lock:
            self.closed = True
            end_group(self.process)

    def wait(self) -> int:
        """Start a backend killed by a signal again; return the code of one that exits by itself."""
        while True:
            process = self.process
            code = process.wait()
            with self.lock:
                if self.closed:
                    return code
                if self.process is not process:
                    continue
                end_group(process)
                if code >= 0:
                    return code
                print(f"Studio backend killed by {signal.Signals(-code).name}; starting it again", file=sys.stderr, flush=True)
                self.process = self._spawn()


def first_exit(*waits: Callable[[], int]) -> int:
    """The code of whichever of ``waits`` returns first, or the error it raises."""
    exits: SimpleQueue[int | BaseException] = SimpleQueue()

    def run(wait: Callable[[], int]) -> None:
        try:
            exits.put(wait())
        except BaseException as error:
            exits.put(error)

    for wait in waits:
        Thread(target=run, args=(wait,), daemon=True).start()
    match exits.get():
        case BaseException() as error:
            raise error
        case code:
            return code


FOLDER_DIALOG = (
    "osascript", "-e", "try", "-e", "activate", "-e", "POSIX path of (choose folder)",
    "-e", "on error number -128", "-e", 'return ""', "-e", "end try",
)


class FolderLauncher:
    """The opened folders and the backend's environment, and the private channel through which the backend asks."""

    def __init__(self, port: int, folders: set[Path], picker: Sequence[str] | None) -> None:
        self.port = port
        self.backend: Backend
        self.folders = folders
        self.picker = picker
        self.lock = Lock()
        self.dialog = Lock()

    def answer(self, request: launcher.Folders | launcher.Choose | launcher.Add | launcher.Remove):
        """The reply to ``request``, and what to do once it is sent."""
        match request:
            case launcher.Folders():
                with self.lock:
                    return launcher.OpenedFolders(folders=sorted(self.folders), dialog=self.picker is not None), None
            case launcher.Choose():
                return self.choose(), None
            case launcher.Add(folder=folder, listed=listed):
                runtime = backend_runtime(folder)
                if isinstance(runtime, str):
                    return launcher.Refused(reason=runtime), None
                if listed:
                    with self.lock:
                        self.folders.add(folder)
                opened = launcher.Opened(location=project_location(self.port, folder))
                if runtime == self.backend.runtime:
                    return opened, None
                return opened, partial(self.backend.replace, runtime)
            case launcher.Remove(folder=folder):
                with self.lock:
                    self.folders.discard(folder)
                return launcher.Done(), None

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
        directory = Path(mkdtemp(prefix="feedbax-launcher-"))
        scope.callback(shutil.rmtree, directory, ignore_errors=True)
        path = directory / "channel.sock"
        answer = self.answer

        class Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                reply, then = answer(launcher.LauncherRequest.validate_json(self.rfile.read()))
                self.wfile.write(reply.model_dump_json().encode())
                self.wfile.flush()
                self.connection.shutdown(socket.SHUT_WR)
                if then is not None:
                    then()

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
    runtime = backend_runtime(args.project)
    if isinstance(runtime, str):
        raise SystemExit(runtime)
    paths = AppPaths.resolve(instance_root=home)
    port = args.port or (3009 if args.preview or args.preview_from else 3008)
    backend_port = args.backend_port or port + 5000
    if args.owner is not None:
        claim_test_home(home, paths, args, scope)
    folders = FolderLauncher(port, {args.project} if args.project is not None else set(), args.folder_picker)
    # Before Studio's temporary directory, under the home, makes the socket's path longer than a Unix socket's.
    channel = folders.serve(scope)
    paths.configure_studio(desktop=False)
    os.environ.update(
        {HELP_PENDING: str(paths.state / HELP_PENDING_FILE)},
        FEEDBAX_REPO_SNAPSHOT_CACHE_DIR=str(paths.cache / "snapshots"),
        VITE_FEEDBAX_API_PORT=str(backend_port),
        FEEDBAX_VITE_CACHE_DIR=str(paths.cache / "vite"),
        XDG_CACHE_HOME=str(paths.cache),
    )
    os.environ.pop("VITE_FEEDBAX_E2E", None)
    print(f"Studio data home: {home}", flush=True)
    # Saved-project reads observe the host without starting it, so the launcher starts it.
    try:
        require_matching_host(HostClient(paths.host, interpreter=Path(sys.executable)))
    except HostError as error:
        raise SystemExit(str(error)) from error

    vite = ["bun", "--bun", "vite"]
    front = vite
    if args.preview_from:
        if not (args.preview_from / "index.html").is_file():
            raise ValueError(f"No Studio preview built at {args.preview_from}")
        front = [*vite, "preview", "--outDir", str(args.preview_from.resolve())]
    if args.preview:
        dist = str(paths.cache / "dist")
        # A walkthrough: its build stamps each element with where it is written, and its pages load the notes toolbar.
        os.environ["FEEDBAX_WALKTHROUGH"] = "1"
        build = spawn(scope, [*vite, "build", "--outDir", dist, "--emptyOutDir"], cwd=WEB)
        build_code = build.wait()
        if build_code:
            return build_code
        front = [*vite, "preview", "--outDir", dist]

    # The rules process belongs to this launcher, so its address stays when the backend is replaced or reloads.
    rules = scope.enter_context(rules_process(frontend_origins(port)))
    listener = scope.enter_context(socket.socket())
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((HOST, backend_port))
    pid_file = paths.cache / "backend.pid"
    command = [
        "-B", "-m", "feedbax.web.serve", "--owner", str(os.getpid()), "--app", backend_app,
        "--frontend-port", str(port), "--launcher", str(channel), "--rules", rules,
    ]
    folders.backend = Backend(scope, command, listener, runtime, pid_file)
    scope.callback(pid_file.unlink, missing_ok=True)
    if args.project is not None:
        print(f"Studio project: {project_location(port, args.project)}", flush=True)
    web = spawn(scope, [*front, "--host", HOST, "--port", str(port), "--strictPort"], cwd=WEB)
    return first_exit(web.wait, folders.backend.wait)


def main(*, backend_app: str = STUDIO_APP) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, help="keep Studio data in this directory")
    parser.add_argument("--port", type=int, help="frontend port (default: 3008 or 3009 with --preview)")
    parser.add_argument("--backend-port", type=int, help="backend port (default: the frontend port plus 5000)")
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
                stop_isolated_host(AppPaths.resolve(instance_root=home).host)
                shutil.rmtree(home)


if __name__ == "__main__":
    sys.exit(main())
