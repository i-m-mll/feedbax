"""Studio's backend entry, run with the interpreter of the environment it serves.

It restarts when a source file of an editable project package changes, so plans, catalogs and Problems always come
from the code a job would run. The listening socket belongs to the launcher, so a request made during a restart waits.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import ExitStack, closing, suppress
from importlib.util import find_spec
import os
from pathlib import Path
import selectors
import signal
import socket
import subprocess
import sys
from threading import Event, Timer
from typing import TYPE_CHECKING

from feedbax.backends import stop_process

from feedbax.host.platform import ProcessExit, end_with
from feedbax.host.python import same_python_argv, save_bytecode
from feedbax.plugins.bootstrap import installed_packages
from feedbax.project_environment import editable_source
from feedbax.web.launcher import BrowserBackendRecord, LAUNCHER_VARIABLE, LauncherChannel
from feedbax.web.origin import StudioOrigin, frontend_origins
from feedbax.web.source_changes import source_changes
from feedbax.web.start_phases import spawned_environment

if TYPE_CHECKING:
    from _typeshed import FileDescriptorLike
    from starlette.types import ASGIApp


OWNER_VARIABLE = "FEEDBAX_STUDIO_OWNER"
APP_VARIABLE = "FEEDBAX_STUDIO_APP"
FRONTEND_VARIABLE = "FEEDBAX_STUDIO_FRONTEND_PORT"
RULES_VARIABLE = "FEEDBAX_STUDIO_RULES"
BROWSER_RECORD_VARIABLE = "FEEDBAX_STUDIO_BROWSER_RECORD"
STUDIO_APP = "feedbax.web.serve:studio_app"

_SETTLE_SECONDS = 0.25
"""How long a save of several files, or the bytecode a new worker writes, has to finish before the files are compared."""

_GRACE_SECONDS = 2
"""How long a worker told to stop lets its requests in flight finish before it cancels them, within the 5 s that
`stop_process` waits before it kills the worker."""


def end_with_owner() -> None:
    """End this process when the owner it was started with exits."""
    if (owner := os.environ.get(OWNER_VARIABLE)) is not None:
        end_with(int(owner))


def studio_app() -> ASGIApp:
    from feedbax.web.app import create_studio_app
    from feedbax.host import HostClient
    from feedbax.project_environment import running_environment

    channel = os.environ.get(LAUNCHER_VARIABLE)
    record = os.environ.get(BROWSER_RECORD_VARIABLE)
    if record is None:
        return create_studio_app(rules=os.environ[RULES_VARIABLE])
    path = Path(record)
    return create_studio_app(
        launcher=LauncherChannel(Path(channel)) if channel else None,
        rules=os.environ[RULES_VARIABLE], host=HostClient(interpreter=None) if running_environment() else None,
        recorded_folders=lambda: (folder.location for folder in BrowserBackendRecord.read(path).folders),
    )


def served_app() -> ASGIApp:
    """The application named by the launcher, refusing what a page of another site could send it."""
    from uvicorn.importer import import_from_string

    end_with_owner()
    target = os.environ[APP_VARIABLE]
    app = studio_app() if target == STUDIO_APP else import_from_string(target)
    if record := os.environ.get(BROWSER_RECORD_VARIABLE):
        frontend = BrowserBackendRecord.read(Path(record)).frontend
        if frontend is not None:
            app = _preview(app, frontend)
    return StudioOrigin(app, origins=frontend_origins(int(os.environ[FRONTEND_VARIABLE])))


def _preview(app: ASGIApp, path: Path) -> ASGIApp:
    from starlette.staticfiles import StaticFiles

    static = StaticFiles(directory=path, html=True)

    async def serve(scope, receive, send) -> None:
        selected = app
        if scope["type"] == "http" and not scope["path"].startswith("/api/"):
            selected = static
        await selected(scope, receive, send)

    return serve


def log_config() -> dict:
    """uvicorn's logging, with each line stamped with its time and process, since the Service and its backends share
    one log."""
    from uvicorn.config import LOGGING_CONFIG

    formatters = {
        name: formatter | {"fmt": "%(asctime)s %(process)d " + formatter["fmt"]}
        for name, formatter in LOGGING_CONFIG["formatters"].items()
    }
    # Feedbax's own loggers write their warnings and errors to the same log; the package's NullHandler would otherwise
    # drop them.
    loggers = LOGGING_CONFIG["loggers"] | {"feedbax": {"handlers": ["default"], "level": "WARNING", "propagate": False}}
    return LOGGING_CONFIG | {"formatters": formatters, "loggers": loggers}


def _serve_worker(factory: str, listeners: list[socket.socket]) -> None:
    import logging

    import uvicorn

    from feedbax.web import start_phases

    class Server(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets)
            if self.started:
                logging.getLogger("uvicorn.error").info("%s", start_phases.summary())

    config = uvicorn.Config(
        factory, factory=True, access_log=False, proxy_headers=False, timeout_graceful_shutdown=_GRACE_SECONDS,
        log_config=log_config(),
    )
    server = Server(config)
    try:
        server.run(sockets=listeners)
    finally:
        # Interpreter exit joins every ThreadPoolExecutor thread, and one may be in a download or a lock wait.
        deadline = Timer(_GRACE_SECONDS, os._exit, (0 if server.started else 3,))
        deadline.daemon = True
        deadline.start()
    if not server.started:
        raise SystemExit(3)


def _any_ready(descriptors: Sequence[FileDescriptorLike], timeout: float | None = None) -> bool:
    with selectors.DefaultSelector() as selector:
        for descriptor in descriptors:
            selector.register(descriptor, selectors.EVENT_READ)
        return bool(selector.select(timeout))


class _Reload:
    """Keep the listeners while restarting a worker when an editable package changes."""

    def __init__(self, factory: str, listeners: list[socket.socket], watched: list[Path]) -> None:
        self.factory = factory
        self.fds = tuple(listener.fileno() for listener in listeners)
        self.watched = watched
        self._saving: subprocess.Popen | None = None

    def _sources(self) -> dict[Path, tuple[int, int]]:
        sources = {}
        for directory in self.watched:
            for path in directory.rglob("*.py"):
                with suppress(OSError):
                    found = path.stat()
                    sources[path] = (found.st_mtime_ns, found.st_size)
        return sources

    def _start(self) -> subprocess.Popen:
        return subprocess.Popen(
            same_python_argv("-m", "feedbax.web.serve", "--worker", self.factory, *map(str, self.fds)),
            pass_fds=self.fds, env=spawned_environment(),
        )

    def _save_bytecode(self) -> None:
        """Save what the starting worker may compile, so that the next one loads it. Nothing waits for this."""
        self._stop_saving()
        self._saving = save_bytecode(Path(__file__).parents[1], *self.watched)

    def _stop_saving(self) -> None:
        if self._saving is not None:
            stop_process(self._saving)

    def _changed(
        self, process: subprocess.Popen, stopped: int, known: dict[Path, tuple[int, int]],
    ) -> dict[Path, tuple[int, int]] | None:
        """Wait for sources that differ from ``known``; none once the worker exits or this process is told to stop."""
        try:
            exit_ = ProcessExit(process.pid)
        except ProcessLookupError:
            return None
        with closing(exit_):
            while not _any_ready([stopped, exit_], _SETTLE_SECONDS):
                with source_changes(self.watched) as changes:
                    sources = self._sources()
                    if sources != known:
                        return sources
                    _any_ready([stopped, exit_, changes])
            return None

    def run(self) -> None:
        stopping = Event()
        stopped, stop_writer = os.pipe()

        def stop(_signum, _frame) -> None:
            stopping.set()
            os.write(stop_writer, b"\0")

        handlers = {signum: signal.signal(signum, stop) for signum in (signal.SIGINT, signal.SIGTERM)}
        try:
            known = self._sources()
            process = self._start()
            try:
                self._save_bytecode()
                while (sources := self._changed(process, stopped, known)) is not None:
                    known = sources
                    stop_process(process)
                    if stopping.is_set():
                        return
                    process = self._start()
                    self._save_bytecode()
                if stopping.is_set():
                    return
                code = process.wait()
            finally:
                stop_process(process)
                self._stop_saving()
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
            os.close(stopped)
            os.close(stop_writer)
        if not stopping.is_set():
            if code < 0:
                if -code != signal.SIGKILL:
                    signal.signal(-code, signal.SIG_DFL)
                os.kill(os.getpid(), -code)
            raise SystemExit(code)


def serve(factory: str, listeners: list[socket.socket], *, supervise: bool = False) -> None:
    """Serve the application ``factory`` names, and restart it when a project package's source changes."""
    watched = project_package_sources()
    if watched or supervise:
        _Reload(factory, listeners, watched).run()
    else:
        os.environ.update(spawned_environment())
        _serve_worker(factory, listeners)


def _worker(arguments: Sequence[str]) -> None:
    factory, *fds = arguments
    with ExitStack() as scope:
        listeners = [scope.enter_context(socket.socket(fileno=int(fd))) for fd in fds]
        _serve_worker(factory, listeners)


def project_package_sources() -> list[Path]:
    """The source directories of the editable packages that supply declarations, Feedbax's own excluded."""
    directories = []
    for source in installed_packages():
        if source.distribution == "feedbax" or editable_source(source.distribution) is None:
            continue
        spec = find_spec(source.package.partition(".")[0])
        if spec is not None and spec.submodule_search_locations:
            directories.extend(Path(location) for location in spec.submodule_search_locations)
    return directories


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] == "--worker":
        _worker(args[1:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd", type=int, required=True, help="serve on this inherited listening socket")
    parser.add_argument("--owner", type=int, required=True, help="exit when this process exits")
    parser.add_argument("--launcher", type=Path, help="the launcher's private channel, which holds the opened folders")
    parser.add_argument("--app", default=STUDIO_APP, help="serve this application instead of Studio's")
    parser.add_argument("--frontend-port", type=int, required=True, help="accept browser requests from this port only")
    parser.add_argument("--rules", required=True, help="the origin of the rules process the launcher started")
    parser.add_argument("--browser-record", type=Path, help="the browser launcher's private backend record")
    parser.add_argument("--also-fd", type=int, help="accept local tooling on this additional inherited socket")
    args = parser.parse_args(args)
    os.environ[OWNER_VARIABLE] = str(args.owner)
    end_with_owner()
    os.environ[APP_VARIABLE] = args.app
    os.environ[FRONTEND_VARIABLE] = str(args.frontend_port)
    os.environ[RULES_VARIABLE] = args.rules
    if args.launcher is not None:
        os.environ[LAUNCHER_VARIABLE] = str(args.launcher)
    if args.browser_record is not None:
        os.environ[BROWSER_RECORD_VARIABLE] = str(args.browser_record)
    with socket.socket(fileno=args.fd) as listener:
        if args.also_fd is None:
            serve("feedbax.web.serve:served_app", [listener])
        else:
            with socket.socket(fileno=args.also_fd) as second:
                serve("feedbax.web.serve:served_app", [listener, second])


if __name__ == "__main__":
    main()
