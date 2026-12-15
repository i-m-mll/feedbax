"""The desktop app's backend entry, run with the interpreter of the environment it serves."""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path
import socket
import sys
from typing import TYPE_CHECKING

from feedbax.backends import rules_process
from feedbax.desktop.control import Endpoint
from feedbax.web.serve import OWNER_VARIABLE, RULES_VARIABLE, end_with_owner, serve

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from feedbax.desktop.release import Release
    from feedbax.desktop.transport import DesktopTransport
    from feedbax.host import HostClient
    from feedbax.process_state import ProjectUses
    from feedbax.project_location import ProjectFolderLocation
    from feedbax.web.services.remote_runs import RemoteRunsOwner, StudioRemoteRuns


RECORD_VARIABLE = "FEEDBAX_STUDIO_DESKTOP_RECORD"


DESKTOP_APP = "feedbax.desktop.serve:desktop_app"


def desktop_app(*, remote_runs: RemoteRunsOwner | None = None) -> DesktopTransport:
    """Studio's application and frontend for the backend that the supervisor's record describes. The home backend of an
    installed Studio first checks the release's runtime, and owns the app's remote runs; a browser test's stand-in gives
    its own ``remote_runs``."""
    end_with_owner()
    from feedbax.host.source import host_source

    # Taken before the application imports, so the source names every module it loads from the start.
    source = host_source()
    from starlette.staticfiles import StaticFiles

    from feedbax.bin.command_route import register_command_route
    from feedbax.desktop.backends import BackendRecord
    from feedbax.desktop.last_seen import register_last_seen
    from feedbax.desktop.preferences import register_preferences
    from feedbax.desktop.read_again import register_read_again, used_projects
    from feedbax.desktop.release import AppPaths, Release
    from feedbax.desktop.transport import DesktopTransport
    from feedbax.host import HostClient
    from feedbax.process_state import Use
    from feedbax.project_location import ProjectFolderLocation
    from feedbax.web.app import create_studio_app

    from feedbax.desktop.remote_client import RemoteRunsClient
    from feedbax.desktop.remote_control import register_remote_runs_control
    from feedbax.desktop.remote_runs import load_remote_runs

    path = Path(os.environ[RECORD_VARIABLE])
    record = BackendRecord.read(path)
    release = Release.load(record.release) if record.release is not None else None
    if release is not None:
        installed_runtime(release)
    # The home backend of an installed Studio runs the release's interpreter, which its Host runs.
    host = HostClient(interpreter=Path(sys.executable) if release is not None else None)
    owner = load_remote_runs(AppPaths.resolve(instance_root=release.fixture_root), release) if release is not None else None
    if remote_runs is None:
        remote_runs = (
            owner if owner is not None
            else RemoteRunsClient(record.remote_runs, record.remote_records) if record.remote_runs is not None else None
        )

    def recorded_folders() -> Iterator[ProjectFolderLocation]:
        return (ProjectFolderLocation(folder.path, folder.inode) for folder in BackendRecord.read(path).folders)

    app = create_studio_app(
        rules=os.environ[RULES_VARIABLE], host=host, remote_runs=remote_runs, recorded_folders=recorded_folders,
    )
    if release is not None:
        assert remote_runs is not None
        register_remote_runs_control(app, remote_runs, lambda: app.state.job_service)
    register_last_seen(app, record.last_seen)
    register_command_route(app)
    transport = DesktopTransport(
        app, Endpoint(record.port, record.generation), session=record.session, use=Use(record.idle_seconds),
    )
    transport.register_end_unused(
        lambda: working(host, owner, recorded_folders(), app.state.project_uses), lambda: used_projects(app.state),
    )
    register_read_again(transport)
    transport.register_ticket_route(
        lambda: False, rebind_arrangement=register_preferences(app, record.preferences), source=source,
    )
    if record.frontend is not None:
        app.mount("/", StaticFiles(directory=record.frontend, html=True), name="studio")
    return transport


def installed_runtime(release: Release) -> None:
    """Check that this interpreter runs ``release``'s numerical runtime: the JAX CPU backend on Apple Silicon, and the
    distributions its dependency manifest names."""
    from hashlib import sha256
    from importlib.metadata import version

    import jax
    import jaxlib

    from feedbax.revision import assert_feedbax_revision_exact

    assert_feedbax_revision_exact(release.document["source_commit"])
    if jax.default_backend() != "cpu" or platform.machine() != "arm64":
        raise RuntimeError("this Studio release requires the JAX CPU backend on Apple Silicon")
    dependency_bytes = release.resource("dependencies").read_bytes()
    if sha256(dependency_bytes).hexdigest() != release.document["dependency_manifest_sha256"]:
        raise RuntimeError("Studio dependency manifest does not match the installed release")
    dependencies = json.loads(dependency_bytes)
    profile = dependencies.get("profile", "jax-cpu")
    if profile not in ("jax-cpu", "mjx-cpu"):
        raise RuntimeError(f"unknown Studio dependency profile: {profile!r}")
    if profile == "mjx-cpu":
        numerical = {
            "jax": jax.__version__, "jaxlib": jaxlib.__version__,
            **{name: version(name) for name in ("mujoco-core", "mujoco-mjx")},
        }
        if any(dependencies["wheels"][name]["version"] != actual for name, actual in numerical.items()):
            raise RuntimeError("Studio numerical distributions do not match the installed release")


def working(
    host: HostClient, remote_runs: StudioRemoteRuns | None, folders: Iterable[ProjectFolderLocation],
    uses: ProjectUses,
) -> bool:
    """Whether a job needs this backend: a live remote session of the remote runs it owns, or a live job at the home's
    Host of a project it has opened, which is a use of that project in ``uses``. The Host is asked in the background, so that the question neither keeps it alive nor starts it; a Host
    that does not answer runs no job."""
    from feedbax.contracts.refusal import HostDisconnected, HostUnanswered, Refused

    if remote_runs is not None and remote_runs.live_sessions():
        return True
    projects = {folder.project_id for folder in folders}
    if not projects:
        return False
    try:
        live = projects.intersection(host.live_projects())
    except Refused as refused:
        if isinstance(refused.refusals[0], (HostDisconnected, HostUnanswered)):
            return False
        raise
    for project in live:
        uses.used(project)
    return bool(live)


def main(argv: list[str] | None = None, *, app: str = DESKTOP_APP) -> None:
    """Serve the application factory ``app`` names: `DESKTOP_APP`, or a browser test's stand-in for it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd", type=int, required=True, help="serve on this inherited listening socket")
    parser.add_argument("--owner", type=int, required=True, help="exit when this process exits")
    parser.add_argument("--desktop-record", type=Path, required=True, help="the supervisor's private backend record")
    parser.add_argument("--control-fd", type=int, required=True, help="serve native control on this inherited socket")
    args = parser.parse_args(argv)
    os.environ[OWNER_VARIABLE] = str(args.owner)
    end_with_owner()
    os.environ[RECORD_VARIABLE] = str(args.desktop_record)
    from feedbax.desktop.backends import BackendRecord

    # An installed release's sources cannot change, so its home backend runs without the reload supervisor.
    installed = BackendRecord.read(args.desktop_record).release is not None
    with socket.socket(fileno=args.fd) as listener:
        origin = Endpoint(listener.getsockname()[1], "").origin
        with socket.socket(fileno=args.control_fd) as control, rules_process({origin}) as rules:
            os.environ[RULES_VARIABLE] = rules
            serve(app, [listener, control], supervise=not installed)


if __name__ == "__main__":
    main()
