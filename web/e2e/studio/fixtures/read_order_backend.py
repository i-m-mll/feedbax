"""Run the real Studio with the reads it starts counted, and held while a test says so.

A read is known by its ``x-profile-request`` header, which `openedSteps.ts` gives each request of the page. Between
``POST /api/_probe/hold`` and ``POST /api/_probe/release``, each read that is given a permit keeps it and does not run
its handler. ``GET /api/_probe/reads`` gives the named reads since the hold: those ``started``, which had a permit, and
those ``queued`` for one now; and how many ``permits`` there are.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from starlette.requests import Request
from starlette.responses import Response

from tests.support.browser_seed_actions import NonSeed
from web.e2e.studio.fixtures.studio_service import run

if TYPE_CHECKING:
    from feedbax.desktop.transport import DesktopTransport


def hold_reads(app) -> None:
    """Add the probe routes to ``app`` and follow each read of this process."""
    from feedbax.keeping import READS_AT_ONCE
    from feedbax.web import reads

    routes = len(app.router.routes)
    in_turn = reads._in_turn
    go, started, queued = asyncio.Event(), [], set()
    go.set()

    async def followed(request: Request, answer) -> Response:
        name = request.headers.get("x-profile-request")

        async def held(request: Request) -> Response:
            if name is not None:
                queued.discard(name)
                started.append(int(name))
            await go.wait()
            return await answer(request)

        if name is not None:
            queued.add(name)
        try:
            return await in_turn(request, held)
        finally:
            queued.discard(name)

    reads._in_turn = followed

    @app.post("/api/_probe/hold", include_in_schema=False, status_code=204)
    async def hold() -> None:
        started.clear()
        go.clear()

    @app.post("/api/_probe/release", include_in_schema=False, status_code=204)
    async def release() -> None:
        go.set()

    @app.get("/api/_probe/reads", include_in_schema=False)
    async def state() -> dict:
        return {"started": started, "queued": [int(name) for name in queued], "permits": READS_AT_ONCE}

    # The built Studio is mounted at the root, which would answer these first.
    added = app.router.routes[routes:]
    del app.router.routes[routes:]
    app.router.routes[:0] = added


ENTRY = "web.e2e.studio.fixtures.read_order_backend"


def desktop_app() -> DesktopTransport:
    from web.e2e.studio.fixtures.studio_service import desktop_app

    transport = desktop_app()
    hold_reads(transport.app)
    return transport


ACTIONS = {"service": NonSeed(lambda: run(ENTRY), "starts a Studio that counts and holds the reads it starts")}


if __name__ == "__main__":
    run(ENTRY)
