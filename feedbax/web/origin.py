"""Refuse requests to a loopback Studio backend that a page of another site could have made."""

from __future__ import annotations

from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

LOOPBACK_NAMES = frozenset({"localhost", "127.0.0.1", "::1"})


class StudioOrigin:
    """Serve only requests addressed to a loopback name and, when a browser sends one, from Studio's own origins.

    The Host check stops a page whose DNS name rebinds to loopback; the Origin check stops a page of any other origin
    that reaches loopback directly. A request with no Origin is not from a page of another origin: browsers send one on
    every cross-origin request, on every request that is not a GET or HEAD, and on every WebSocket handshake.
    """

    def __init__(self, app: ASGIApp, *, origins: frozenset[str]) -> None:
        self.app = app
        self.origins = origins

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in ("http", "websocket"):
            headers = Headers(scope=scope)
            origin = headers.get("origin")
            if not _loopback(headers.get("host")) or (origin is not None and origin not in self.origins):
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await PlainTextResponse("Forbidden", status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def _loopback(host: str | None) -> bool:
    if host is None:
        return False
    try:
        return urlsplit(f"//{host}").hostname in LOOPBACK_NAMES
    except ValueError:
        return False


def frontend_origins(port: int) -> frozenset[str]:
    """The origins of a Studio frontend served on loopback ``port``."""
    return frozenset(f"http://{name}:{port}" for name in ("localhost", "127.0.0.1"))
