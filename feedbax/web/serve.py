"""Studio's backend entry, run with the interpreter of the environment it serves.

It restarts when a source file of an editable project package changes, so plans, catalogs and Problems always come
from the code a job would run. The listening socket belongs to the launcher, so a request made during a restart waits.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import suppress
from importlib.util import find_spec
import os
from pathlib import Path
import signal
import socket

import uvicorn
from starlette.types import ASGIApp
from uvicorn.importer import import_from_string
from uvicorn.supervisors.basereload import BaseReload

from feedbax.host.platform import end_with
from feedbax.plugins.bootstrap import installed_packages
from feedbax.project_environment import editable_source
from feedbax.web.launcher import BrowserBackendRecord, LAUNCHER_VARIABLE, LauncherChannel
from feedbax.web.origin import StudioOrigin, frontend_origins

OWNER_VARIABLE = "FEEDBAX_STUDIO_OWNER"
APP_VARIABLE = "FEEDBAX_STUDIO_APP"
FRONTEND_VARIABLE = "FEEDBAX_STUDIO_FRONTEND_PORT"
RULES_VARIABLE = "FEEDBAX_STUDIO_RULES"
BROWSER_RECORD_VARIABLE = "FEEDBAX_STUDIO_BROWSER_RECORD"
STUDIO_APP = "feedbax.web.serve:studio_app"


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

    def opened(project: str):
        for entry in BrowserBackendRecord.read(path).folders:
            location = entry.location
            if location.project_id == project:
                return location
        return None

    return create_studio_app(
        launcher=LauncherChannel(Path(channel)) if channel else None,
        rules=os.environ[RULES_VARIABLE], host=HostClient(interpreter=None) if running_environment() else None,
        opened_folders=tuple((folder.path, folder.identity) for folder in BrowserBackendRecord.read(path).folders),
        opened_location=opened,
    )


def served_app() -> ASGIApp:
    """The application named by the launcher, refusing what a page of another site could send it."""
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


class _Server(uvicorn.Server):
    def run(self, sockets=None) -> None:
        super().run(sockets=sockets)
        if not self.started:
            raise SystemExit(3)


class _Reload(BaseReload):
    """Restart on any change to the watched sources since the worker was started.

    It reports an unrequested worker exit, including a failed first import, to the backend owner.
    """

    def __init__(
        self, config: uvicorn.Config, target: Callable[[list[socket.socket] | None], None],
        sockets: list[socket.socket],
    ) -> None:
        super().__init__(config, target, sockets)
        self.reloader_name = "Feedbax"
        self._started_with: dict[Path, tuple[int, int]] = {}

    def _sources(self) -> dict[Path, tuple[int, int]]:
        sources = {}
        for directory in self.config.reload_dirs:
            for path in directory.rglob("*.py"):
                with suppress(OSError):
                    found = path.stat()
                    sources[path] = (found.st_mtime_ns, found.st_size)
        return sources

    # The state is read before uvicorn stops one worker and starts the next, so no edit in between is missed.
    def startup(self) -> None:
        self._started_with = self._sources()
        super().startup()

    def restart(self) -> None:
        self._started_with = self._sources()
        super().restart()

    def should_restart(self) -> list[Path] | None:
        self.pause()
        return sorted({path for path, _ in self._started_with.items() ^ self._sources().items()}) or None

    def run(self) -> None:
        self.startup()
        try:
            for changes in self:
                if self.process.exitcode is not None:
                    break
                if changes:
                    self.restart()
        finally:
            code = self.process.exitcode
            self.shutdown()
        if not self.should_exit.is_set() and code is not None:
            if code < 0:
                if -code != signal.SIGKILL:
                    signal.signal(-code, signal.SIG_DFL)
                os.kill(os.getpid(), -code)
            raise SystemExit(code)


def serve(factory: str, listeners: list[socket.socket]) -> None:
    """Serve the application ``factory`` names, and restart it when a project package's source changes."""
    watched = project_package_sources()
    config = uvicorn.Config(
        factory, factory=True, reload=bool(watched),
        reload_dirs=[str(directory) for directory in watched], access_log=False, proxy_headers=False,
    )
    server = _Server(config)
    if watched:
        _Reload(config, target=server.run, sockets=listeners).run()
    else:
        server.run(sockets=listeners)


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd", type=int, required=True, help="serve on this inherited listening socket")
    parser.add_argument("--owner", type=int, required=True, help="exit when this process exits")
    parser.add_argument("--launcher", type=Path, help="the launcher's private channel, which holds the opened folders")
    parser.add_argument("--app", default=STUDIO_APP, help="serve this application instead of Studio's")
    parser.add_argument("--frontend-port", type=int, required=True, help="accept browser requests from this port only")
    parser.add_argument("--rules", required=True, help="the origin of the rules process the launcher started")
    parser.add_argument("--browser-record", type=Path, help="the browser launcher's private backend record")
    parser.add_argument("--also-fd", type=int, help="accept local tooling on this additional inherited socket")
    args = parser.parse_args(argv)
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
