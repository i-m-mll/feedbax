"""Run the real Studio with the work of each of a page's requests logged.

A page names a request by its ``x-profile-request`` header. Once its handler has ended, the home's ``requests.jsonl``
gains a line: the request's name, the epoch seconds at which it arrived and at which its handler ended, and the CPU
seconds its handler threads spent. The rest of that time the request waited: for a compile, or for the interpreter
lock that the other requests' threads hold.
"""

from __future__ import annotations

from contextvars import ContextVar
import json
import os
from pathlib import Path
from time import thread_time, time
from typing import TYPE_CHECKING

from tests.support.browser_seed_actions import NonSeed
from web.e2e.studio.fixtures.studio_service import run

if TYPE_CHECKING:
    from feedbax.desktop.transport import DesktopTransport

_HEADER = b"x-profile-request"
_SPENT: ContextVar[list[float] | None] = ContextVar("spent", default=None)


def log_requests(log: Path) -> None:
    """Make every backend transport of this process log its named requests to ``log``, as the module describes."""
    import anyio.to_thread

    from feedbax.desktop.transport import DesktopTransport

    run_sync, timed = anyio.to_thread.run_sync, DesktopTransport._timed

    async def measured(function, *args, **kwargs):
        if (spent := _SPENT.get()) is None:
            return await run_sync(function, *args, **kwargs)

        def work(*given):
            started = thread_time()
            try:
                return function(*given)
            finally:
                spent.append(thread_time() - started)

        return await run_sync(work, *args, **kwargs)

    async def logged(self, scope, receive, send) -> None:
        name = dict(scope["headers"]).get(_HEADER)
        if name is None:
            await timed(self, scope, receive, send)
            return
        arrived, spent = time(), []
        held = _SPENT.set(spent)
        try:
            await timed(self, scope, receive, send)
        finally:
            _SPENT.reset(held)
            with log.open("a") as lines:
                lines.write(json.dumps({"id": int(name), "arrived": arrived, "ended": time(), "cpu": sum(spent)}) + "\n")

    anyio.to_thread.run_sync = measured
    DesktopTransport._timed = logged


ENTRY = "web.e2e.studio.fixtures.timed_backend"


def desktop_app() -> DesktopTransport:
    from web.e2e.studio.fixtures.studio_service import desktop_app

    log_requests(Path(os.environ["FEEDBAX_STUDIO_TEST_HOME"]).resolve() / "requests.jsonl")
    return desktop_app()


ACTIONS = {"service": NonSeed(lambda: run(ENTRY), "starts a Studio that logs the work of its requests")}


if __name__ == "__main__":
    run(ENTRY)
