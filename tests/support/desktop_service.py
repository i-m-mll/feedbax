"""Studio's desktop service as the app serves it: one application behind its desktop transport, on a loopback port
for windows and a private control socket for the native client and scripted clients."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import socket

from feedbax.desktop.control import Endpoint
from feedbax.desktop.transport import DesktopTransport, ScriptedWindows
from tests.support.uvicorn_thread import serving


@contextmanager
def desktop_service(app, control: Path) -> Iterator[Endpoint]:
    """Serve ``app`` until the block exits, with its control socket at ``control``, which must be short enough for
    a Unix socket path."""
    with socket.socket() as listener, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        listener.bind(("127.0.0.1", 0))
        endpoint = Endpoint.create(listener.getsockname()[1])
        transport = DesktopTransport(app, endpoint)
        transport.register_ticket_route(lambda: False, windows=ScriptedWindows())
        channel.bind(str(control))
        with serving(transport, [listener, channel], lifespan="on"):
            yield endpoint
