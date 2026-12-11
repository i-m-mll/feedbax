"""Installed Studio service and owner-only native control entrypoint."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import platform
import signal
import socket
import stat
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from feedbax.desktop.control import CONTROL_ROUTE, Endpoint, bind_studio
from feedbax.desktop.release import SERVICE_PROTOCOL, AppPaths, Release, ServiceRuntime
from feedbax.host import HostClient, HostError

if TYPE_CHECKING:
    from feedbax.desktop.transport import ScriptedWindows


class _OwnerHeld(RuntimeError):
    def __init__(self) -> None:
        super().__init__("another Studio service owns this instance")


@contextmanager
def _service_lock(directory: Path, descriptor: int | None):
    """Hold `owner.lock`: the launchd job's descriptor when it passes one, otherwise a lock of our own."""
    path = directory / "owner.lock"
    if descriptor is None:
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    else:
        fd = descriptor
        os.set_inheritable(fd, False)
        current, inherited = os.lstat(path), os.fstat(fd)
        if not stat.S_ISREG(current.st_mode) or (current.st_dev, current.st_ino) != (inherited.st_dev, inherited.st_ino):
            os.close(fd)
            raise RuntimeError("owner lock descriptor does not identify this Studio instance")
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise _OwnerHeld() from exc
        yield
    finally:
        os.close(fd)


def _register_stop(app, server, windows: ScriptedWindows) -> None:
    """A deferred stop waits while a scripted client holds a window, a job runs or a remote session is live; a
    checkpoint or forced stop ends held windows as it ends jobs."""
    from feedbax.contracts.refusal import Refused, ServiceAlreadyStopping, StopModeUnknown

    @app.post(CONTROL_ROUTE + "/stop")
    async def stop(request: dict):
        disposition = request.get("disposition")
        if disposition not in ("defer", "checkpoint", "force"):
            raise Refused(StopModeUnknown())
        async with windows.deciding:
            if server.should_exit:
                raise Refused(ServiceAlreadyStopping())
            if disposition == "defer" and (held := windows.listed()):
                return {
                    "status": "deferred", "disposition": disposition,
                    "jobs": app.state.desktop_jobs.snapshot(), "windows": held,
                }
            result = await app.state.desktop_jobs.stop(disposition=disposition)
            if result["status"] == "ready_to_stop":
                server.should_exit = True
                windows.end()
            return result


async def _serve_until_stopped(
    server, app, sockets, stop_requested: asyncio.Event, *, windows: ScriptedWindows, retire: bool = True,
) -> None:
    """Serve until ``stop_requested``; then, when ``retire``, interrupt the jobs of this Service's runtime first.

    Only an installed release retires its runtime, which an update replaces. A Service at another home leaves its
    Host's jobs running: a Host is not ended by the Service or the command that started it."""
    async def interrupt() -> None:
        await stop_requested.wait()
        while not server.started:
            await asyncio.sleep(0.05)
        if retire:
            result = await app.state.desktop_jobs.stop("interrupt", timeout_seconds=10)
            if result["status"] != "ready_to_stop":
                raise RuntimeError(f"Studio could not release its background runtime: {result}")
        server.should_exit = True
        windows.end()

    serving = asyncio.create_task(server.serve(sockets=sockets))
    stopping = asyncio.create_task(interrupt())
    try:
        done, _ = await asyncio.wait((serving, stopping), return_when=asyncio.FIRST_COMPLETED)
        if stopping in done:
            await stopping
        await serving
    finally:
        for task in (serving, stopping):
            if not task.done():
                task.cancel()
        await asyncio.gather(serving, stopping, return_exceptions=True)


@dataclass(frozen=True)
class Starter:
    """The process that started a Service at a home other than the installed one, and its channel to the Service."""

    pid: int
    channel: socket.socket


async def _end_after_starter(starter: Starter, server, windows: ScriptedWindows) -> None:
    """Stop the Service once its starter has shut its side of the channel and no other client holds a window.

    The starter hears ``ending`` when that is at once, and ``staying`` when the Service serves held windows first."""
    loop = asyncio.get_running_loop()
    channel = starter.channel
    with channel:
        while await loop.sock_recv(channel, 64):
            pass
        async with windows.deciding:
            ending = all(window["pid"] == starter.pid for window in windows.listed())
            if ending:
                server.should_exit = True
                windows.end()
        try:
            await loop.sock_sendall(channel, b"ending\n" if ending else b"staying\n")
        except (BrokenPipeError, ConnectionResetError):
            pass  # The starter has exited, so nobody waits on the reply.
    while not ending:
        await windows.vacated()
        async with windows.deciding:
            ending = not windows.listed()
            if ending:
                server.should_exit = True
                windows.end()


def _installed_runtime(release: Release) -> dict[str, object]:
    """Check the installed release against the running interpreter, and describe what it runs."""
    from hashlib import sha256
    from importlib.metadata import version

    import jax
    import jaxlib

    from feedbax.revision import assert_feedbax_revision_exact

    revision = assert_feedbax_revision_exact(release.document["source_commit"])
    backend = jax.default_backend()
    if backend != "cpu" or platform.machine() != "arm64":
        raise RuntimeError("this Studio release requires the JAX CPU backend on Apple Silicon")
    runtime: dict[str, object] = {
        "python": str(Path(sys.executable).resolve(strict=True)),
        "python_version": platform.python_version(),
        "source_commit": revision,
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "backend": backend,
    }
    dependency_bytes = release.resource("dependencies").read_bytes()
    if sha256(dependency_bytes).hexdigest() != release.document["dependency_manifest_sha256"]:
        raise RuntimeError("Studio dependency manifest does not match the installed release")
    dependencies = json.loads(dependency_bytes)
    profile = dependencies.get("profile", "jax-cpu")
    if profile not in ("jax-cpu", "mjx-cpu"):
        raise RuntimeError(f"unknown Studio dependency profile: {profile!r}")
    runtime["profile"] = profile
    if profile == "mjx-cpu":
        distributions = {name: version(name) for name in ("mujoco-core", "mujoco-mjx")}
        numerical = {"jax": jax.__version__, "jaxlib": jaxlib.__version__, **distributions}
        if any(dependencies["wheels"][name]["version"] != actual for name, actual in numerical.items()):
            raise RuntimeError("Studio numerical distributions do not match the installed release")
        runtime["physics"] = {
            "provider": "mujoco.mjx",
            "implementation": "jax",
            "device": backend,
            "distributions": distributions,
        }
    return runtime


async def _serve(
    service: ServiceRuntime, paths: AppPaths, studio_socket: socket.socket, rules: str,
    starter: Starter | None = None,
) -> None:
    """Serve Studio until stopped. A ``starter`` channel hears ``ready`` once the Service answers, and the Service ends
    once its starter has shut that channel and no other client holds a window."""
    import uvicorn
    from starlette.staticfiles import StaticFiles

    from feedbax.bin.command_route import register_command_route
    from feedbax.desktop.activity import register_activity
    from feedbax.desktop.backends import Backends
    from feedbax.desktop.last_seen import register_last_seen
    from feedbax.desktop.preferences import register_preferences
    from feedbax.desktop.remote_control import register_remote_runs_control
    from feedbax.desktop.remote_runs import load_remote_runs
    from feedbax.desktop.transport import DesktopTransport, ScriptedWindows
    from feedbax.web.app import create_studio_app
    from feedbax.web.serve import log_config

    release = service.release
    runtime: dict[str, object] = (
        _installed_runtime(release) if release is not None
        else {"python": str(Path(sys.executable)), "python_version": platform.python_version()}
    )
    endpoint = Endpoint.create(studio_socket.getsockname()[1])
    remote_runs = load_remote_runs(paths, release) if release is not None else None
    app = create_studio_app(
        desktop_release=service.root, remote_runs=remote_runs, rules=rules,
        host=HostClient(paths.host, interpreter=service.python),
    )
    if remote_runs is not None:
        register_remote_runs_control(app, remote_runs, lambda: app.state.job_service)
    transport = DesktopTransport(app, endpoint)

    class Server(uvicorn.Server):
        def capture_signals(self):
            return nullcontext()

        async def startup(self, sockets=None):
            await super().startup(sockets)
            if starter is not None and self.started:
                starter.channel.sendall(b"ready\n")
                starter.channel.setblocking(False)
                self.ending = asyncio.create_task(_end_after_starter(starter, self, windows))

    server = Server(
        uvicorn.Config(
            transport,
            access_log=False,
            proxy_headers=False,
            timeout_graceful_shutdown=5,
            lifespan="on",
            log_config=log_config(),
        )
    )

    @app.get(CONTROL_ROUTE + "/health")
    async def health():
        return {
            "status": "ready" if not server.should_exit else "stopping",
            "protocol": SERVICE_PROTOCOL,
            "release": release.digest if release is not None else None,
            "installed_path": str(release.contents) if release is not None else None,
            "origin": endpoint.origin,
            "generation": endpoint.generation,
            "pid": os.getpid(),
            "runtime": runtime,
        }

    windows = ScriptedWindows()
    backends = Backends(
        paths, service, remote_runs=paths.service_socket if remote_runs is not None else None,
        holds_window=windows.holds,
    )
    transport.register_ticket_route(
        lambda: server.should_exit,
        rebind_arrangement=register_preferences(app, paths.settings / "studio.json"),
        backends=backends, windows=windows,
    )
    register_last_seen(app, paths.last_seen)
    register_command_route(app)
    if release is not None:
        register_activity(app, release.digest)

    @app.get("/api/desktop/jobs")
    async def jobs():
        return app.state.desktop_jobs.snapshot()

    _register_stop(app, server, windows)

    if service.frontend is not None:
        app.mount("/", StaticFiles(directory=service.frontend, html=True), name="studio")
    control_socket_path = paths.service_socket
    control_socket_path.unlink(missing_ok=True)
    stop_requested = asyncio.Event()
    loop = asyncio.get_running_loop()
    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    for signum in signals:
        loop.add_signal_handler(signum, stop_requested.set)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as control_socket:
        try:
            control_socket.bind(str(control_socket_path))
            control_socket_path.chmod(0o600)
            await _serve_until_stopped(
                server, app, [control_socket, studio_socket], stop_requested, windows=windows,
                retire=service.owns_runtime,
            )
            if not server.started:
                raise RuntimeError("Studio failed before entering its ready state")
        finally:
            backends.close()
            control_socket_path.unlink(missing_ok=True)
            for signum in signals:
                loop.remove_signal_handler(signum)


def _retire_host(release: Release, paths: AppPaths, disposition: str, seconds: float) -> dict:
    import time
    host = HostClient(paths.host, interpreter=None)
    deadline = time.monotonic() + seconds
    while True:
        try:
            result = host.retire_runtime(str(release.resource("python")), str(release.contents), disposition)
        except HostError as error:
            if error.code == "invalid_request":
                raise RuntimeError(
                    "The running Host does not support installed-runtime retirement. "
                    "Stop that Host before replacing or uninstalling Studio."
                ) from error
            raise
        if result["status"] in ("absent", "released"):
            return {"status": "ready_to_stop", "disposition": disposition}
        if result["status"] == "deferred":
            return result
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Studio could not release its background Host: {result}")
        time.sleep(0.1)


def main() -> None:
    parser = argparse.ArgumentParser()
    instance = parser.add_mutually_exclusive_group(required=True)
    instance.add_argument("--contents", type=Path, help="the installed release's Contents")
    instance.add_argument("--home", type=Path, help="serve this home with this interpreter's own resources")
    parser.add_argument("action", choices=("serve", "paths", "retire-host"))
    parser.add_argument("--frontend", type=Path, help="with --home, the built Studio to serve")
    parser.add_argument("--disposition", choices=("defer", "checkpoint", "force", "interrupt"), default="defer")
    parser.add_argument("--owner-fd", type=int)
    parser.add_argument(
        "--starter-fd", type=int,
        help="with --home, a socket to the process that started this Service, which hears when it is ready and which "
        "the Service ends after once the starter shuts it and no other client holds a window",
    )
    parser.add_argument("--starter-pid", type=int, help="with --starter-fd, the starter's process id")
    parser.add_argument("--wait", type=float)
    args = parser.parse_args()
    if args.disposition == "interrupt" and args.action != "retire-host":
        parser.error("the interrupt disposition is reserved for runtime retirement")
    if (args.wait is None) == (args.action == "retire-host"):
        parser.error("--wait is required for retire-host and accepted by nothing else")
    if args.home is not None and args.action != "serve":
        parser.error("--home serves without a release: it takes no other action")
    if args.frontend is not None and args.home is None:
        parser.error("--frontend is for --home; an installed release serves its own")
    if args.starter_fd is not None and args.home is None:
        parser.error("--starter-fd is for --home; launchd owns an installed release")
    if (args.starter_fd is None) != (args.starter_pid is None):
        parser.error("--starter-fd and --starter-pid name one starter together")
    os.umask(0o077)
    if args.home is not None:
        paths = AppPaths.resolve(instance_root=args.home.expanduser().resolve())
        service = ServiceRuntime.checkout(args.frontend.resolve() if args.frontend is not None else None)
    else:
        release = Release.load(args.contents)
        if Path(sys.executable).resolve(strict=True) != release.resource("python"):
            raise RuntimeError("Studio must execute its installed Python runtime")
        paths = AppPaths.resolve(instance_root=release.fixture_root)
        service = ServiceRuntime.installed(release)
    paths.configure_studio()
    if args.action == "paths":
        storage_id = hashlib.sha256(os.fsencode(paths.settings)).digest()[:16]
        print(json.dumps({
            "logs": str(paths.logs),
            "settings": str(paths.settings),
            "control": str(paths.control),
            "service_socket": str(paths.service_socket),
            "projects": str(paths.web / "projects"),
            "storage_id": list(storage_id),
            "release": release.digest,
        }))
        return
    if args.action == "retire-host":
        try:
            with _service_lock(paths.control, args.owner_fd):
                print(json.dumps(_retire_host(release, paths, args.disposition, args.wait)))
        except _OwnerHeld:
            print(json.dumps({"status": "owner_held"}))
        return
    os.environ["FEEDBAX_DESKTOP_RELEASE_ROOT"] = str(service.root)
    os.chdir(paths.workspace)
    from feedbax.backends import rules_process

    with _service_lock(paths.control, args.owner_fd), bind_studio(paths) as studio_socket, rules_process(
        {Endpoint.create(studio_socket.getsockname()[1]).origin},
    ) as rules:
        starter = (
            Starter(args.starter_pid, socket.socket(fileno=args.starter_fd)) if args.starter_fd is not None else None
        )
        if starter is not None:
            starter.channel.set_inheritable(False)
        asyncio.run(_serve(service, paths, studio_socket, rules, starter))


if __name__ == "__main__":
    main()
