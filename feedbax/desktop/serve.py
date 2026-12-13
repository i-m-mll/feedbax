"""The desktop app's backend entry, run with the interpreter of the environment it serves."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import socket
from typing import TYPE_CHECKING

from feedbax.backends import rules_process
from feedbax.desktop.control import Endpoint
from feedbax.web.serve import OWNER_VARIABLE, RULES_VARIABLE, end_with_owner, serve

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from starlette.types import ASGIApp

    from feedbax.host import HostClient
    from feedbax.project_location import ProjectFolderLocation
    from feedbax.web.services.remote_runs import RemoteRunsOwner


RECORD_VARIABLE = "FEEDBAX_STUDIO_DESKTOP_RECORD"


def desktop_app() -> ASGIApp:
    """Studio's application and frontend for the backend that the supervisor's record describes."""
    end_with_owner()
    from feedbax.host.source import host_source

    # Taken before the application imports, so the source names every module it loads from the start.
    source = host_source()
    from starlette.staticfiles import StaticFiles

    from feedbax.bin.command_route import register_command_route
    from feedbax.desktop.backends import BackendRecord
    from feedbax.desktop.last_seen import register_last_seen
    from feedbax.desktop.preferences import register_preferences
    from feedbax.desktop.transport import DesktopTransport
    from feedbax.host import HostClient
    from feedbax.process_state import Use
    from feedbax.project_location import ProjectFolderLocation
    from feedbax.web.app import create_studio_app

    from feedbax.desktop.remote_control import RemoteRunsClient

    path = Path(os.environ[RECORD_VARIABLE])
    record = BackendRecord.read(path)
    host = HostClient(interpreter=None)
    remote_runs = RemoteRunsClient(record.remote_runs) if record.remote_runs is not None else None

    def recorded_folders() -> Iterator[ProjectFolderLocation]:
        return (ProjectFolderLocation(folder.path, folder.inode) for folder in BackendRecord.read(path).folders)

    app = create_studio_app(
        rules=os.environ[RULES_VARIABLE], host=host, remote_runs=remote_runs, recorded_folders=recorded_folders,
    )
    register_last_seen(app, record.last_seen)
    register_command_route(app)
    transport = DesktopTransport(
        app, Endpoint(record.port, record.generation), session=record.session, use=Use(record.idle_seconds),
    )
    transport.register_end_unused(lambda: working(host, remote_runs, recorded_folders()))
    transport.register_ticket_route(
        lambda: False, rebind_arrangement=register_preferences(app, record.preferences), source=source,
    )
    if record.frontend is not None:
        app.mount("/", StaticFiles(directory=record.frontend, html=True), name="studio")
    return transport


def working(host: HostClient, remote_runs: RemoteRunsOwner | None, folders: Iterable[ProjectFolderLocation]) -> bool:
    """Whether a job needs this backend: a live remote session, or a live job at the home's Host of a project it has
    opened. The Host is asked in the background, so that the question neither keeps it alive nor starts it; a Host
    that does not answer runs no job."""
    from feedbax.contracts.refusal import HostDisconnected, HostUnanswered, Refused
    from feedbax.host.protocol import LIVE_STATES

    if remote_runs is not None and remote_runs.live_sessions():
        return True
    projects = {folder.project_id for folder in folders}
    if not projects:
        return False
    try:
        jobs = host.jobs_snapshot(states=LIVE_STATES, start_host=False, background=True)["jobs"]
    except Refused as refused:
        if isinstance(refused.refusals[0], (HostDisconnected, HostUnanswered)):
            return False
        raise
    return any(job["project"] in projects for job in jobs)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd", type=int, required=True, help="serve on this inherited listening socket")
    parser.add_argument("--owner", type=int, required=True, help="exit when this process exits")
    parser.add_argument("--desktop-record", type=Path, required=True, help="the supervisor's private backend record")
    parser.add_argument("--control-fd", type=int, required=True, help="serve native control on this inherited socket")
    args = parser.parse_args(argv)
    os.environ[OWNER_VARIABLE] = str(args.owner)
    end_with_owner()
    os.environ[RECORD_VARIABLE] = str(args.desktop_record)
    with socket.socket(fileno=args.fd) as listener:
        origin = Endpoint(listener.getsockname()[1], "").origin
        with socket.socket(fileno=args.control_fd) as control, rules_process({origin}) as rules:
            os.environ[RULES_VARIABLE] = rules
            serve("feedbax.desktop.serve:desktop_app", [listener, control], supervise=True)


if __name__ == "__main__":
    main()
