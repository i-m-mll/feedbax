"""Reading Studio's `/api/events` connection in process, frame by frame, until a test has what it waits for."""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from tests.support.hang import HANG_SECONDS


@dataclass(frozen=True)
class Frame:
    event: str
    data: Any
    id: str | None = None


def frames_of(text: str) -> list[Frame]:
    """The server-sent events in ``text``, a whole number of frames."""
    frames = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        frames.append(Frame(fields.get("event", "message"), json.loads(fields["data"]), fields.get("id")))
    return frames


def opened_at(app: Any) -> str:
    """The ``after`` of a window that opens its stream now, as the cursor of a read it just made would give it."""
    cursor = app.state.journal.cursor
    return f"after={cursor.instance}:{cursor.position}"


async def frames_until(
    app: Any,
    query: str,
    until: Callable[[Sequence[Frame]], bool | Awaitable[bool]],
    headers: Sequence[tuple[bytes, bytes]] = (),
) -> list[Frame]:
    """The frames ``app`` sends on `/api/events?{query}` until ``until``, called after each chunk with every frame so
    far, accepts them; then the client disconnects. ``until`` may act on what it sees, such as editing a project."""
    frames: list[Frame] = []
    pending = ""
    done = asyncio.Event()

    async def receive():
        await done.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal pending
        if message["type"] != "http.response.body" or done.is_set():
            return
        pending += message.get("body", b"").decode()
        whole, _, pending = pending.rpartition("\n\n")
        if whole:
            frames.extend(frames_of(whole))
            accepted = until(frames)
            if inspect.isawaitable(accepted):
                accepted = await accepted
            if accepted:
                done.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "method": "GET",
        "path": "/api/events",
        "query_string": query.encode(),
        "headers": list(headers),
        "http_version": "1.1",
        "scheme": "http",
        "server": ("testserver", 80),
    }
    await asyncio.wait_for(app(scope, receive, send), timeout=HANG_SECONDS)
    assert done.is_set(), "The event connection closed before the test had what it waits for."
    return frames
