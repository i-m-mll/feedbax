"""Which routes are reads, stated where each is declared, and how a read is answered in the order of `feedbax.keeping`.

A read does only what its client needs while it still shows what it asked for. A route whose effect someone needs after
its client has gone is a write. So a read may start work: a compile, a check of statuses, or the automatic runs of a
revision a window shows. Dropping it once its client has gone loses nothing, since the next reader of the same thing
asks for that work again.

A route marked `read` is a read. A route that says nothing is a write: it runs at once and is never dropped. A read of
something outside this Mac is left unmarked. Scripted windows that write nothing send only the reads, from the list that
`scripts/generate_studio_contracts.py` makes of these marks.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine
from contextlib import suppress
import time
from typing import Any

from fastapi.routing import APIRoute
from starlette.requests import ClientDisconnect, Request
from starlette.responses import Response

from feedbax.keeping import Read, ReadGone
from feedbax.phases import waited
from feedbax.web.boundary import CLIENT_GONE

_reads: set[Callable[..., Any]] = set()


def read[EndpointT: Callable[..., Any]](endpoint: EndpointT) -> EndpointT:
    """Mark the handler of a route as a read. It is a plain function, which runs on a handler thread."""
    _reads.add(endpoint)
    return endpoint


class StudioRoute(APIRoute):
    """A route of Studio, whose reads take their turn."""

    @property
    def is_read(self) -> bool:
        return self.endpoint in _reads

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        answer = super().get_route_handler()
        if not self.is_read:
            return answer

        async def answer_in_turn(request: Request) -> Response:
            return await _in_turn(request, answer)

        return answer_in_turn


async def _in_turn(request: Request, answer: Callable[[Request], Awaitable[Response]]) -> Response:
    """The answer to a read once it has a permit; or, when its client goes first, one nobody receives."""
    loop, turn = asyncio.get_running_loop(), asyncio.Event()

    def given() -> None:
        loop.call_soon_threadsafe(turn.set)

    read = Read(given)
    with suppress(ClientDisconnect, ReadGone):
        await request.body()  # What follows it on ``receive`` is the disconnect.
        listening = asyncio.create_task(_left(request, read))
        asked = time.perf_counter()
        try:
            read.ask()
            await turn.wait()
            waited("its turn", asked)
            if not read.gone:
                with read.computed():
                    return await answer(request)
        finally:
            read.end()
            listening.cancel()
    return Response(status_code=CLIENT_GONE)


async def _left(request: Request, read: Read) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass
    read.leave()
