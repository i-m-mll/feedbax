"""Requests to an application whose clients can go while they wait, as a window's do when it shows something else."""

import asyncio
from dataclasses import dataclass, field

from starlette.types import ASGIApp


@dataclass
class Asked:
    """A request under way; `status` is its answer's, once it has begun."""

    app: ASGIApp
    path: str
    method: str = "GET"
    status: int | None = None
    _messages: asyncio.Queue = field(default_factory=asyncio.Queue)

    def __post_init__(self) -> None:
        self._messages.put_nowait({"type": "http.request", "body": b"", "more_body": False})
        self._task = asyncio.create_task(self._ask())

    async def _ask(self) -> None:
        await self.app({
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": self.method, "scheme": "http",
            "path": self.path, "raw_path": self.path.encode(), "root_path": "", "query_string": b"", "headers": [],
            "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 2),
        }, self._messages.get, self._send)

    async def _send(self, message) -> None:
        if message["type"] == "http.response.start":
            self.status = message["status"]

    def leave(self) -> None:
        """The client closes its connection."""
        self._messages.put_nowait({"type": "http.disconnect"})

    @property
    def heard(self) -> bool:
        """Whether the application has been told everything the client did."""
        return self._messages.empty()

    async def ended(self) -> int | None:
        await self._task
        return self.status


async def until(holds) -> None:
    """Return once ``holds()`` does, as the application runs on this loop."""
    from tests.support.hang import HANG_SECONDS

    async with asyncio.timeout(HANG_SECONDS):
        while not holds():
            await asyncio.sleep(0.001)
