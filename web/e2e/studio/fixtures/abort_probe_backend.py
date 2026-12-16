"""Run the real Studio with a probe route that tells whether a page's aborted read reaches the backend as a disconnect.

The home page is the probe's own: it holds the reads ``aborted`` and ``kept``, aborts the first and leaves the second.

``GET /api/_probe/hold/<key>`` waits, answering nothing, until the client has gone or ``POST /api/_probe/release/<key>``
arrives. ``GET /api/_probe/state`` gives each key's state: ``waiting``, ``disconnected`` (the ASGI server delivered
``http.disconnect`` to the handler), or ``answered`` (released). The route exists only in this test app.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from starlette.requests import Request
from starlette.responses import HTMLResponse

from tests.support.browser_seed_actions import NonSeed
from web.e2e.studio.fixtures.studio_service import run

if TYPE_CHECKING:
    from feedbax.desktop.transport import DesktopTransport


def register_probe(app) -> None:
    """Add the probe routes to ``app``."""
    routes = len(app.router.routes)
    states: dict[str, str] = {}
    released: dict[str, asyncio.Event] = {}

    async def gone(request: Request) -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    @app.get("/api/_probe/hold/{key}", include_in_schema=False)
    async def hold(key: str, request: Request) -> dict:
        release = released.setdefault(key, asyncio.Event())
        states[key] = "waiting"
        watching = asyncio.create_task(gone(request))
        releasing = asyncio.create_task(release.wait())
        try:
            await asyncio.wait({watching, releasing}, return_when=asyncio.FIRST_COMPLETED)
            states[key] = "answered" if release.is_set() else "disconnected"
        finally:
            watching.cancel()
            releasing.cancel()
        return {"key": key, "state": states[key]}

    @app.post("/api/_probe/release/{key}", include_in_schema=False)
    async def release(key: str) -> None:
        released.setdefault(key, asyncio.Event()).set()

    @app.get("/", include_in_schema=False)
    async def page() -> HTMLResponse:
        return HTMLResponse(PAGE)

    @app.get("/api/_probe/state", include_in_schema=False)
    async def state() -> dict[str, str]:
        return dict(states)

    # The built Studio is mounted at the root, which would answer these first.
    added = app.router.routes[routes:]
    del app.router.routes[routes:]
    app.router.routes[:0] = added


PAGE = """<!doctype html><title>probe</title><script>
const hold = (key, signal) => fetch(`/api/_probe/hold/${key}`, { signal }).then(() => 'answered', (error) => error.name);
const abort = new AbortController();
const aborted = hold('aborted', abort.signal);
hold('kept');
(async () => {
  for (;;) {
    const states = await (await fetch('/api/_probe/state')).json();
    if (states.aborted === 'waiting' && states.kept === 'waiting') break;
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
  abort.abort();
  document.title = await aborted;
})();
</script>"""


ENTRY = "web.e2e.studio.fixtures.abort_probe_backend"


def desktop_app() -> DesktopTransport:
    from web.e2e.studio.fixtures.studio_service import desktop_app

    transport = desktop_app()
    register_probe(transport.app)
    return transport


ACTIONS = {"service": NonSeed(lambda: run(ENTRY), "starts a Studio with a route that reports whether a read was disconnected")}


if __name__ == "__main__":
    run(ENTRY)
