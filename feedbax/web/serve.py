"""Studio's backend entry, run with the interpreter of the environment it serves.

It restarts when a source file of an editable project package changes, so plans, catalogs and Problems always come
from the code a job would run. The listening socket belongs to the launcher, so a request made during a restart waits.
"""

from __future__ import annotations

import argparse
from importlib.util import find_spec
import os
from pathlib import Path

from starlette.types import ASGIApp
import uvicorn
from uvicorn.importer import import_from_string

from feedbax.host.platform import end_with
from feedbax.plugins.bootstrap import installed_packages
from feedbax.project_environment import editable_source
from feedbax.web.launcher import LAUNCHER_VARIABLE, LauncherChannel
from feedbax.web.origin import StudioOrigin, frontend_origins

OWNER_VARIABLE = "FEEDBAX_STUDIO_OWNER"
APP_VARIABLE = "FEEDBAX_STUDIO_APP"
FRONTEND_VARIABLE = "FEEDBAX_STUDIO_FRONTEND_PORT"
RULES_VARIABLE = "FEEDBAX_STUDIO_RULES"
STUDIO_APP = "feedbax.web.serve:studio_app"


def _end_with_owner() -> None:
    if (owner := os.environ.get(OWNER_VARIABLE)) is not None:
        end_with(int(owner))


def studio_app() -> ASGIApp:
    from feedbax.web.app import create_studio_app

    channel = os.environ.get(LAUNCHER_VARIABLE)
    return create_studio_app(launcher=LauncherChannel(Path(channel)) if channel else None, rules=os.environ[RULES_VARIABLE])


def served_app() -> ASGIApp:
    """The application named by the launcher, refusing what a page of another site could send it."""
    _end_with_owner()
    target = os.environ[APP_VARIABLE]
    app = studio_app() if target == STUDIO_APP else import_from_string(target)
    return StudioOrigin(app, origins=frontend_origins(int(os.environ[FRONTEND_VARIABLE])))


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
    args = parser.parse_args(argv)
    os.environ[OWNER_VARIABLE] = str(args.owner)
    os.environ[APP_VARIABLE] = args.app
    os.environ[FRONTEND_VARIABLE] = str(args.frontend_port)
    os.environ[RULES_VARIABLE] = args.rules
    if args.launcher is not None:
        os.environ[LAUNCHER_VARIABLE] = str(args.launcher)
    _end_with_owner()
    watched = project_package_sources()
    uvicorn.run(
        "feedbax.web.serve:served_app", factory=True, fd=args.fd,
        reload=bool(watched), reload_dirs=[str(directory) for directory in watched],
    )


if __name__ == "__main__":
    main()
