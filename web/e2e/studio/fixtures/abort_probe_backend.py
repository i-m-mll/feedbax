"""Run the real Studio with a probe route that tells whether a page's aborted read reaches the backend as a disconnect.

The home page is the probe's own. It asks for ``cue``, ``aborted`` and ``kept``, then for more reads than a browser
connects to one host at once, ``queued-*``, and for ``last``, so that the later ones wait in the browser. Once ``cue`` is
released it aborts ``aborted`` and the ``queued-*``, and leaves ``kept`` and ``last``. Opening it forgets the keys of the
visit before.

``GET /api/_probe/hold/<key>`` waits, answering nothing, until the client has gone or ``POST /api/_probe/release/<key>``
arrives. ``GET /api/_probe/state`` gives each key's state: ``waiting``, ``disconnected`` (the ASGI server delivered
``http.disconnect`` to the handler), or ``answered`` (released). The route exists only in this test app.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from starlette.requests import Request
from starlette.responses import HTMLResponse

from tests.support.browser_seed_actions import NonSeed
from web.e2e.studio.fixtures.studio_service import run

if TYPE_CHECKING:
    from feedbax.desktop.transport import DesktopTransport


@dataclass(frozen=True)
class _Visit:
    """The reads of one visit to the home page: each key's state, and what releases it."""

    states: dict[str, str] = field(default_factory=dict)
    released: defaultdict[str, asyncio.Event] = field(default_factory=lambda: defaultdict(asyncio.Event))


def register_probe(app) -> None:
    """Add the probe routes to ``app``."""
    routes = len(app.router.routes)
    visit = _Visit()

    async def gone(request: Request) -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    @app.get("/api/_probe/hold/{key}", include_in_schema=False)
    async def hold(key: str, request: Request) -> dict:
        states, release = visit.states, visit.released[key]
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
        visit.released[key].set()

    @app.get("/", include_in_schema=False)
    async def page() -> HTMLResponse:
        nonlocal visit
        visit = _Visit()
        return HTMLResponse(PAGE)

    @app.get("/api/_probe/state", include_in_schema=False)
    async def state() -> dict[str, str]:
        return dict(visit.states)

    # The built Studio is mounted at the root, which would answer these first.
    added = app.router.routes[routes:]
    del app.router.routes[routes:]
    app.router.routes[:0] = added


PAGE = """<!doctype html><title>probe</title><script>
const hold = (key, signal) => fetch(`/api/_probe/hold/${key}`, { signal }).then(() => 'answered', (error) => error.name);
const abort = new AbortController();
const cue = hold('cue');
const aborted = hold('aborted', abort.signal);
hold('kept');
for (let index = 0; index < 20; index += 1) hold(`queued-${index}`, abort.signal);
hold('last');
cue.then(async () => {
  abort.abort();
  document.title = await aborted;
});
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
