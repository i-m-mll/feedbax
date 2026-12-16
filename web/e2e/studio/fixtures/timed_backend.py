"""Run the real Studio with the work of each of a page's requests logged.

A page names a request by its ``x-profile-request`` header. Once its handler has ended, the home's ``requests.jsonl``
gains a line: the request's name, the epoch seconds at which it arrived and at which its handler ended, and the CPU
seconds its handler threads spent. The rest of that time the request waited: for a compile, or for the interpreter
lock that the other requests' threads hold.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import time
from typing import TYPE_CHECKING

from feedbax import phases
from tests.support.browser_seed_actions import NonSeed
from web.e2e.studio.fixtures.studio_service import run

if TYPE_CHECKING:
    from feedbax.desktop.transport import DesktopTransport

_HEADER = b"x-profile-request"


def log_requests(log: Path) -> None:
    """Make every backend transport of this process log its named requests to ``log``, as the module describes."""
    from feedbax.desktop.transport import DesktopTransport

    timed, requested = DesktopTransport._timed, phases.requested

    async def logged(self, scope, receive, send) -> None:
        name = dict(scope["headers"]).get(_HEADER)
        if name is None:
            await timed(self, scope, receive, send)
            return
        arrived = time()
        with requested() as request:
            try:
                await timed(self, scope, receive, send)
            finally:
                with log.open("a") as lines:
                    lines.write(json.dumps({"id": int(name), "arrived": arrived, "ended": time(), "cpu": request.cpu}) + "\n")

    DesktopTransport._timed = logged


ENTRY = "web.e2e.studio.fixtures.timed_backend"


def desktop_app() -> DesktopTransport:
    from web.e2e.studio.fixtures.studio_service import desktop_app

    log_requests(Path(os.environ["FEEDBAX_STUDIO_TEST_HOME"]).resolve() / "requests.jsonl")
    return desktop_app()


ACTIONS = {"service": NonSeed(lambda: run(ENTRY), "starts a Studio that logs the work of its requests")}


if __name__ == "__main__":
    run(ENTRY)
