"""Installed Studio service and owner-only native control entrypoint."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import logging
import os
import platform
import signal
import socket
import stat
import sys
import time
from collections.abc import Callable
from contextlib import contextmanager, nullcontext, suppress
from functools import partial
from pathlib import Path
from threading import Thread
from typing import TYPE_CHECKING

from feedbax.desktop.control import CONTROL_ROUTE
from feedbax.desktop.release import SERVICE_PROTOCOL, AppPaths, Release, ServiceRuntime
from feedbax.host import HostClient

if TYPE_CHECKING:
    from feedbax.desktop.backends import Backends
    from feedbax.desktop.transport import ScriptedWindows
    from feedbax.host.protocol import ShutdownMode
    from feedbax.process_state import Use

_LOG = logging.getLogger("uvicorn.error")
_DRAIN_POLL_SECONDS = 0.05
"""How often a Service whose code has changed looks again for the windows it waits for."""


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


class Retirement:
    """The runtime a Service stop retires on the home's Host: the jobs that run on the Service's interpreter. A deferred
    stop also waits for ``live_sessions``, which a restart could cut while they are approved, opened or closed."""

    def __init__(
        self, host: HostClient, service: ServiceRuntime, live_sessions: Callable[[], list[str]] = list,
    ) -> None:
        self._host = host
        self._python = os.path.realpath(service.python)
        self._root = str(service.root)
        self._live_sessions = live_sessions

    def retire(
        self, disposition: ShutdownMode, launchd_bound: float | None = None, answered: Callable[[], None] = lambda: None,
    ) -> dict:
        """Retire the runtime by ``disposition``: ``deferred`` while a job or a live session needs it, ``ready_to_stop``
        once the Host has released it. A Host this Service would start is no longer started once it is retired.

        The wait is on the Host's state: while it answers that the runtime is still settling, this asks again, and a
        Host that stops answering ends the wait with `HostClient`'s refusal; ``answered`` runs after each answer that
        the runtime is still settling. ``launchd_bound`` is given only after
        launchd's SIGTERM, when launchd kills the job at its own exit timeout whatever runs: the result is then
        ``timed_out`` once that many seconds have passed."""
        if disposition == "defer" and (sessions := self._live_sessions()):
            return {"status": "deferred", "disposition": disposition, "jobs": {"hosted": [], "remote": sessions}}
        deadline = None if launchd_bound is None else time.monotonic() + launchd_bound
        while True:
            result = self._host.retire_runtime(self._python, self._root, disposition)
            if result["status"] == "deferred":
                return {"status": "deferred", "disposition": disposition, "jobs": {"hosted": result["jobs"]}}
            self._host.prohibit_start()
            if result["status"] in ("released", "absent"):
                return {"status": "ready_to_stop", "disposition": disposition}
            if deadline is not None and time.monotonic() >= deadline:
                return {
                    "status": "timed_out", "disposition": disposition, "unsettled_training": result.get("jobs", []),
                }
            answered()
            time.sleep(0.1)

    async def stop(self, disposition: ShutdownMode) -> dict:
        return await asyncio.to_thread(self.retire, disposition)


class _Alive:
    """Print ``{"seconds": n}``, a line of the stop stream, at most every `STREAM_REPEAT_SECONDS` while called: the
    sign of life that the launcher reading this process's output passes on, as the Service's stop stream does."""

    def __init__(self) -> None:
        self._began = self._said = time.monotonic()

    def __call__(self) -> None:
        from feedbax.desktop.control import STREAM_REPEAT_SECONDS

        if (now := time.monotonic()) - self._said >= STREAM_REPEAT_SECONDS:
            self._said = now
            print(json.dumps({"seconds": round(now - self._began)}), flush=True)


def _register_stop(app, server, windows: ScriptedWindows, retirement: Retirement) -> None:
    """A deferred stop waits while a scripted client holds a window, a job runs or a remote session is live; a
    checkpoint or forced stop ends held windows as it ends jobs.

    A stop that retires the runtime answers in lines, as a ticket does: ``{"seconds": n}`` while the Host settles
    its jobs, then the result, or ``{"status": "refused", "refusals": [...]}`` when the Host stopped answering. Its
    client limits the Service's silence, not the time the jobs take to settle."""
    from starlette.responses import StreamingResponse

    from feedbax.contracts.refusal import Refused, ServiceAlreadyStopping, StopModeUnknown
    from feedbax.desktop.transport import _line, _repeated

    @app.post(CONTROL_ROUTE + "/stop")
    async def stop(request: dict):
        disposition = request.get("disposition")
        if disposition not in ("defer", "checkpoint", "force"):
            raise Refused(StopModeUnknown())
        await windows.deciding.acquire()
        settling = None
        try:
            if server.should_exit:
                raise Refused(ServiceAlreadyStopping())
            if disposition == "defer" and (held := windows.listed()):
                return {"status": "deferred", "disposition": disposition, "windows": held}

            async def settle() -> dict:
                try:
                    result = await retirement.stop(disposition)
                    if result["status"] == "ready_to_stop":
                        server.should_exit = True
                        windows.end()
                    return result
                finally:
                    windows.deciding.release()

            settling = asyncio.create_task(settle())
        finally:
            if settling is None:
                windows.deciding.release()

        async def answer():
            try:
                yield await asyncio.shield(settling)
            except Refused as refused:
                yield {"status": "refused", "refusals": [item.model_dump(mode="json") for item in refused.refusals]}

        async def lines():
            async for line in _repeated(answer()):
                yield _line(line)

        return StreamingResponse(lines(), media_type="application/x-ndjson")


async def _serve_until_stopped(
    server, retirement: Retirement, sockets, stop_requested: asyncio.Event, *, windows: ScriptedWindows,
    retire: bool = True,
) -> None:
    """Serve until ``stop_requested``; then, when ``retire``, interrupt the jobs of this Service's runtime first.

    Only an installed release retires its runtime, which an update replaces. A Service at another home leaves its
    Host's jobs running: a Host is not ended by the Service or the command that started it."""
    async def interrupt() -> None:
        await stop_requested.wait()
        while not server.started:
            await asyncio.sleep(0.05)
        if retire:
            await retirement.stop("interrupt")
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


class _Unused:
    """When a Service at a home other than the installed one ends, which nothing else ends: once no window is held,
    no backend runs and no request has come for the backends' idle period; or, once the Feedbax source it loaded has
    changed, as soon as no window is held. A Service whose code has changed answers as stopping, so that the next
    client waits for it to end and starts one with the code on disk."""

    def __init__(self, server, windows: ScriptedWindows, use: Use, backends: Backends) -> None:
        self.server = server
        self.windows = windows
        self.use = use
        self.backends = backends
        self.changed = False
        self._loop = asyncio.get_running_loop()
        self._woken = asyncio.Event()

    def stopping(self) -> bool:
        return self.server.should_exit or self.changed

    def outdated(self) -> bool:
        """Whether the Feedbax source on disk differs from the one this Service loaded; called on a thread."""
        if not self.changed and self.backends.outdated():
            self.changed = True
            self._loop.call_soon_threadsafe(self._woken.set)
        return self.changed

    async def end(self) -> None:
        wait = self.use.period
        while True:
            with suppress(TimeoutError):
                await asyncio.wait_for(self._woken.wait(), wait)
            self._woken.clear()
            async with self.windows.deciding:
                if self.server.should_exit:
                    return
                held = bool(self.windows.listed())
                if self.changed:
                    why = "its Feedbax source has changed"
                    ending, wait = not held, _DRAIN_POLL_SECONDS
                elif held or self.backends.running():
                    why = ""
                    ending, wait = False, self.use.period
                else:
                    why = f"nothing has used it for {self.use.period:g} s"
                    wait = self.use.idle_in()
                    ending = wait == 0
                if ending:
                    _LOG.info("Ending the Service: %s.", why)
                    self.server.should_exit = True
                    self.windows.end()
                    return


def _runtime(service: ServiceRuntime) -> dict[str, object]:
    """What the Service runs: its interpreter and, for an installed release, the source commit it is checked to load.
    The release's numerical runtime is checked where it is imported, by the home backend at its start."""
    runtime: dict[str, object] = {"python": str(service.python), "python_version": platform.python_version()}
    if service.release is not None:
        from feedbax.revision import assert_feedbax_revision_exact

        runtime["source_commit"] = assert_feedbax_revision_exact(service.release.document["source_commit"])
    return runtime


def _register_remote_runs(app, backends: Backends) -> None:
    """Forward every call of the app's remote runs, from a project backend or a `feedbax runpod` command, to the home
    backend that owns them."""
    from collections.abc import AsyncIterator
    from contextlib import ExitStack

    from starlette.concurrency import run_in_threadpool
    from starlette.responses import Response, StreamingResponse

    from feedbax.desktop.control import REMOTE_RUNS_ROUTE

    async def remote_runs(request) -> Response:
        target = request.url.path + (f"?{request.url.query}" if request.url.query else "")
        status, content = await run_in_threadpool(backends.remote_runs, request.method, target, await request.body())
        return Response(content, status_code=status, media_type="application/json")

    async def remote_runs_states(request) -> Response:
        """The home backend's stream of the remote runs' documents, which holds it while the stream is open."""
        held = ExitStack()
        readline = await run_in_threadpool(held.enter_context, backends.remote_runs_stream(request.url.path))

        async def lines() -> AsyncIterator[bytes]:
            try:
                while line := await run_in_threadpool(readline):
                    yield line
            finally:
                await run_in_threadpool(held.close)

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    app.add_route(REMOTE_RUNS_ROUTE + "/states", remote_runs_states, methods=["GET"], include_in_schema=False)
    app.add_route(REMOTE_RUNS_ROUTE + "/{action:path}", remote_runs, methods=["GET", "POST"], include_in_schema=False)


async def _serve(service: ServiceRuntime, paths: AppPaths, entry: str | None) -> None:
    """Serve the control socket until stopped; at a home other than the installed one, also until `_Unused` ends it.
    The Service builds no application: every window is a backend's, the home backend's when it has no environment, and
    each backend runs the module ``entry``, by default `BACKEND_ENTRY`."""
    import uvicorn
    from fastapi import FastAPI
    from fastapi.exceptions import RequestValidationError

    from feedbax.desktop.activity import BackgroundActivity, register_activity
    from feedbax.desktop.backends import BACKEND_ENTRY, Backends
    from feedbax.desktop.last_use import LastUses
    from feedbax.desktop.preferences import plan_after_update
    from feedbax.desktop.transport import ControlRouter, ScriptedWindows
    from feedbax.process_state import Use
    from feedbax.project_location import ProjectLocations
    from feedbax.web.boundary import RefusalBoundary, request_failed_contract
    from feedbax.web.log import log_config

    release = service.release
    runtime = _runtime(service)
    host = HostClient(paths.host, interpreter=service.python)
    activity = BackgroundActivity(HostClient(paths.host, interpreter=None))
    app = FastAPI(exception_handlers={RequestValidationError: request_failed_contract})
    app.add_middleware(RefusalBoundary)
    windows = ScriptedWindows()
    # Only an installed release is updated; the code of a Service at another home changes as its checkout does.
    last_uses = (
        LastUses(paths.last_use, partial(plan_after_update, paths.settings / "studio.json"))
        if release is not None else None
    )
    backends = Backends(
        paths, service, holds_window=windows.holds, entry=entry or BACKEND_ENTRY, last_uses=last_uses,
    )
    again = last_uses.started(backends.feedbax.source["sha256"]) if last_uses is not None else ()
    transport = ControlRouter(app, use=Use(backends.idle_seconds))

    class Server(uvicorn.Server):
        def capture_signals(self):
            return nullcontext()

        async def startup(self, sockets=None):
            await super().startup(sockets)
            if unused is not None and self.started:
                self.ending = asyncio.create_task(unused.end())
            if again and self.started:
                Thread(target=backends.read_again, args=(again,), name="read-again", daemon=True).start()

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
    unused = None if service.owns_runtime else _Unused(server, windows, transport.use, backends)
    stopping = unused.stopping if unused is not None else lambda: server.should_exit

    @app.get(CONTROL_ROUTE + "/health")
    async def health():
        return {
            "status": "stopping" if stopping() else "ready",
            "protocol": SERVICE_PROTOCOL,
            "release": release.digest if release is not None else None,
            "installed_path": str(release.contents) if release is not None else None,
            "pid": os.getpid(),
            "runtime": runtime,
        }

    transport.register_ticket_route(
        stopping, backends=backends, locations=ProjectLocations(paths.web / "projects"), windows=windows,
        outdated=unused.outdated if unused is not None else lambda: False,
    )
    if release is not None:
        register_activity(app, release.digest, host, activity)
        _register_remote_runs(app, backends)
    retiring = Retirement(host, service, backends.live_sessions)
    _register_stop(app, server, windows, retiring)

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
            if release is not None:
                await asyncio.to_thread(backends.keep_remote_runs)
            await _serve_until_stopped(
                server, retiring, [control_socket], stop_requested, windows=windows, retire=service.owns_runtime,
            )
            if not server.started:
                raise RuntimeError("Studio failed before entering its ready state")
        finally:
            activity.close()
            backends.close()
            control_socket_path.unlink(missing_ok=True)
            for signum in signals:
                loop.remove_signal_handler(signum)


def main(argv: list[str] | None = None, *, backend_entry: str | None = None) -> None:
    """Run the Service's command line; a browser test's Service names its stand-in for each backend's module in
    ``backend_entry``."""
    parser = argparse.ArgumentParser()
    instance = parser.add_mutually_exclusive_group(required=True)
    instance.add_argument("--contents", type=Path, help="the installed release's Contents")
    instance.add_argument("--home", type=Path, help="this home, with this interpreter's own resources: serve it, or ask its live sessions")
    parser.add_argument("action", choices=("serve", "paths", "live-sessions", "retire-host"))
    parser.add_argument("--frontend", type=Path, help="with --home, the built Studio to serve")
    parser.add_argument("--disposition", choices=("defer", "checkpoint", "force", "interrupt"), default="defer")
    parser.add_argument("--owner-fd", type=int)
    parser.add_argument(
        "--wait", type=float, help="with retire-host after launchd's SIGTERM: launchd's bound on the job's exit",
    )
    args = parser.parse_args(argv)
    if args.disposition == "interrupt" and args.action != "retire-host":
        parser.error("the interrupt disposition is reserved for runtime retirement")
    if args.wait is not None and args.action != "retire-host":
        parser.error("--wait is accepted only by retire-host")
    if args.home is not None and args.action in ("paths", "retire-host"):
        parser.error(f"{args.action} needs a release: --home takes serve and live-sessions")
    if args.frontend is not None and args.home is None:
        parser.error("--frontend is for --home; an installed release serves its own")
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
    if args.action == "live-sessions":
        from feedbax.orchestration.session import now_ms
        from feedbax.orchestration.venue_history import staged_answer

        print(json.dumps(staged_answer(paths.runpod_controller, now_ms())))
        return
    if args.action == "retire-host":
        try:
            with _service_lock(paths.control, args.owner_fd):
                result = Retirement(HostClient(paths.host, interpreter=None), service).retire(
                    args.disposition, args.wait, _Alive(),
                )
                print(json.dumps(result))
        except _OwnerHeld:
            print(json.dumps({"status": "owner_held"}))
        return
    os.environ["FEEDBAX_DESKTOP_RELEASE_ROOT"] = str(service.root)
    os.chdir(paths.workspace)
    with _service_lock(paths.control, args.owner_fd):
        asyncio.run(_serve(service, paths, backend_entry))


if __name__ == "__main__":
    main()
