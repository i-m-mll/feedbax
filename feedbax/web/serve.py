"""Studio's backend entry, run with the interpreter of the environment it serves.

It restarts when a source file of an editable project package changes, so plans, catalogs and Problems always come
from the code a job would run. The listening socket belongs to the launcher, so a request made during a restart waits.
"""

from __future__ import annotations

import argparse
from importlib.util import find_spec
import os
from pathlib import Path
import signal
import socket

import uvicorn
from starlette.types import ASGIApp
from uvicorn.importer import import_from_string
from uvicorn.supervisors import ChangeReload

from feedbax.host.platform import end_with
from feedbax.plugins.bootstrap import installed_packages
from feedbax.project_environment import editable_source
from feedbax.web.launcher import BrowserBackendRecord, LAUNCHER_VARIABLE, LauncherChannel
from feedbax.web.origin import StudioOrigin, frontend_origins

OWNER_VARIABLE = "FEEDBAX_STUDIO_OWNER"
APP_VARIABLE = "FEEDBAX_STUDIO_APP"
FRONTEND_VARIABLE = "FEEDBAX_STUDIO_FRONTEND_PORT"
RULES_VARIABLE = "FEEDBAX_STUDIO_RULES"
DESKTOP_RECORD_VARIABLE = "FEEDBAX_STUDIO_DESKTOP_RECORD"
BROWSER_RECORD_VARIABLE = "FEEDBAX_STUDIO_BROWSER_RECORD"
STUDIO_APP = "feedbax.web.serve:studio_app"


def _end_with_owner() -> None:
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
    _end_with_owner()
    if record := os.environ.get(DESKTOP_RECORD_VARIABLE):
        return desktop_app(Path(record))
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


def desktop_app(record_path: Path) -> ASGIApp:
    from starlette.staticfiles import StaticFiles

    from feedbax.desktop.backends import BackendRecord
    from feedbax.desktop.control import Endpoint
    from feedbax.desktop.preferences import register_preferences
    from feedbax.desktop.transport import DesktopTransport
    from feedbax.host import HostClient
    from feedbax.web.app import create_studio_app

    record = BackendRecord.read(record_path)
    app = create_studio_app(
        rules=os.environ[RULES_VARIABLE], host=HostClient(interpreter=None),
        opened_folders=tuple((folder.path, folder.identity) for folder in record.folders),
    )
    transport = DesktopTransport(app, Endpoint(record.port, record.generation), session=record.session)
    transport.register_ticket_route(
        lambda: False, rebind_arrangement=register_preferences(app, record.preferences),
    )
    app.mount("/", StaticFiles(directory=record.frontend, html=True), name="studio")
    return transport


class _Server(uvicorn.Server):
    def run(self, sockets=None) -> None:
        super().run(sockets=sockets)
        if not self.started:
            raise SystemExit(3)


class _Reload(ChangeReload):
    """Report an unrequested worker exit, including a failed first import, to the backend owner."""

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


def _serve(listeners: list[socket.socket], watched: list[Path]) -> None:
    config = uvicorn.Config(
        "feedbax.web.serve:served_app", factory=True, reload=bool(watched),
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
    parser.add_argument("--frontend-port", type=int, help="accept browser requests from this port only")
    parser.add_argument("--rules", help="the origin of the rules process the launcher started")
    parser.add_argument("--desktop-record", type=Path, help="the desktop supervisor's private backend record")
    parser.add_argument("--control-fd", type=int, help="serve native control on this inherited socket")
    parser.add_argument("--browser-record", type=Path, help="the browser launcher's private backend record")
    parser.add_argument("--also-fd", type=int, help="accept local tooling on this additional inherited socket")
    args = parser.parse_args(argv)
    os.environ[OWNER_VARIABLE] = str(args.owner)
    _end_with_owner()
    watched = project_package_sources()
    with socket.socket(fileno=args.fd) as listener:
        if args.desktop_record is not None:
            if args.control_fd is None:
                parser.error("--desktop-record requires --control-fd")
            from feedbax.desktop.control import Endpoint
            from feedbax.web.rules import rules_process

            os.environ[DESKTOP_RECORD_VARIABLE] = str(args.desktop_record)
            origin = Endpoint(listener.getsockname()[1], "").origin
            with socket.socket(fileno=args.control_fd) as control, rules_process({origin}) as rules:
                os.environ[RULES_VARIABLE] = rules
                _serve([listener, control], watched)
        else:
            if args.frontend_port is None or args.rules is None:
                parser.error("--frontend-port and --rules are required")
            os.environ[APP_VARIABLE] = args.app
            os.environ[FRONTEND_VARIABLE] = str(args.frontend_port)
            os.environ[RULES_VARIABLE] = args.rules
            if args.launcher is not None:
                os.environ[LAUNCHER_VARIABLE] = str(args.launcher)
            if args.browser_record is not None:
                os.environ[BROWSER_RECORD_VARIABLE] = str(args.browser_record)
            if args.also_fd is None:
                _serve([listener], watched)
            else:
                with socket.socket(fileno=args.also_fd) as second:
                    _serve([listener, second], watched)


if __name__ == "__main__":
    main()
