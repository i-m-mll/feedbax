"""Run Studio from a checkout: the Studio Service at a data home, and Vite in front of the backend of its window.

Vite serves the source modules, or with ``--preview`` a production build for a walkthrough, whose elements say where
they are written and whose pages load the notes toolbar. A page that has no session at the backend is connected as the
native client connects a window, with a ticket from the Service.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import mkdtemp
from urllib.parse import urlsplit

from feedbax.backends import stop_process
from feedbax.contracts.refusal import Refused
from feedbax.desktop.control import held_ticket
from feedbax.desktop.release import addressed_home
from feedbax.desktop.service import service_at
from feedbax.help import PENDING_FILE, PENDING_VARIABLE
from feedbax.project_location import ProjectFolderLocation
from tests.support.home_service import end_service
from web.e2e.studio.fixtures.studio_service import claimed_home

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
HOST = "127.0.0.1"
CLIENT = "scripts/dev.sh"
SILENCE_SECONDS = 60
"""How long the Service may say nothing about the window before the launch is reported as failed."""


def vite(args: argparse.Namespace, cache: Path, *, backend: int, control: Path, window: dict) -> subprocess.Popen:
    """Start Vite on ``args.port``: the dev server, or a preview of the build in ``cache``."""
    environment = os.environ | {
        "VITE_FEEDBAX_API_PORT": str(backend),
        "FEEDBAX_VITE_CACHE_DIR": str(cache / "vite" / str(args.port)),
        "FEEDBAX_STUDIO_CONTROL": str(control),
        "FEEDBAX_STUDIO_WINDOW": json.dumps(window),
    }
    environment.pop("VITE_FEEDBAX_E2E", None)
    mode = []
    if args.preview:
        built = cache / "dist"
        environment["FEEDBAX_WALKTHROUGH"] = "1"
        build = ["bun", "--bun", "vite", "build", "--outDir", str(built), "--emptyOutDir"]
        if code := subprocess.run(build, cwd=WEB, env=environment).returncode:
            raise SystemExit(code)
        mode = ["preview", "--outDir", str(built)]
    return subprocess.Popen(
        ["bun", "--bun", "vite", *mode, "--host", HOST, "--port", str(args.port), "--strictPort"],
        cwd=WEB, env=environment,
    )


def serve(home: Path, args: argparse.Namespace, scope: ExitStack) -> int:
    window: dict = {}
    if args.project is not None:
        try:
            ProjectFolderLocation.selected(args.project).verify_declaration()
        except (OSError, ValueError) as error:
            raise SystemExit(str(error)) from error
        window = {"project_folder": str(args.project)}
    addressed = addressed_home(home)
    paths = addressed.paths
    # The Service started here passes this to each backend, which then saves help edited in Studio for `feedbax help apply`.
    os.environ[PENDING_VARIABLE] = str(paths.state / PENDING_FILE)
    print(f"Studio data home: {home}", flush=True)
    try:
        service = service_at(addressed)
        ready = scope.enter_context(held_ticket(
            service.control, window, client=CLIENT, timeout=SILENCE_SECONDS,
            on_state=lambda state: print(f"Studio: {state.replace('_', ' ')}", flush=True),
        ))
    except Refused as refused:
        raise SystemExit(str(refused)) from refused
    process = vite(args, paths.cache, backend=urlsplit(ready["origin"]).port, control=service.control, window=window)
    scope.callback(stop_process, process)
    print(f"Studio: http://{HOST}:{args.port}/", flush=True)
    return process.wait()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--home", type=Path, help="keep Studio data in this directory (default: a new one, removed on exit)")
    parser.add_argument("--port", type=int, help="Vite's port (default: 3008, or 3009 with --preview)")
    parser.add_argument(
        "--project", type=Path,
        help="open this project folder in place, with the backend in the environment of the uv project containing it",
    )
    parser.add_argument("--preview", action="store_true", help="build and serve the production frontend for a walkthrough")
    args = parser.parse_args()
    if args.port is None:
        args.port = 3009 if args.preview else 3008
    if args.project is not None:
        args.project = args.project.expanduser().resolve()

    def stop(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    with ExitStack() as scope:
        if args.home is None:
            scratch = Path(mkdtemp(prefix="feedbax-studio-")).resolve()
            scope.callback(shutil.rmtree, scratch, ignore_errors=True)
            home = scratch / "home"
            scope.enter_context(claimed_home(home, jax_cache=None, remove=True))
        else:
            home = args.home.expanduser().resolve()
            scope.callback(end_service, addressed_home(home).paths)
        try:
            return serve(home, args, scope)
        finally:
            # A repeated interrupt does not cut the cleanup short; SIGTERM does.
            signal.signal(signal.SIGINT, signal.SIG_IGN)


if __name__ == "__main__":
    sys.exit(main())
