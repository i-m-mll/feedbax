"""Studio's desktop service as the app serves it: one application behind its desktop transport, on a loopback port
for windows and a private control socket for the native client."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
import socket
from threading import Thread

import uvicorn

from feedbax.desktop.control import Endpoint
from feedbax.desktop.transport import DesktopTransport
from tests.support.hang import HANG_SECONDS
from tests.support.host import wait_until


class _Server(uvicorn.Server):
    def capture_signals(self):
        return nullcontext()


@contextmanager
def desktop_service(app, control: Path) -> Iterator[Endpoint]:
    """Serve ``app`` until the block exits, with its control socket at ``control``, which must be short enough for
    a Unix socket path."""
    with socket.socket() as listener, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        listener.bind(("127.0.0.1", 0))
        endpoint = Endpoint.create(listener.getsockname()[1])
        transport = DesktopTransport(app, endpoint)
        transport.register_ticket_route(lambda: False)
        channel.bind(str(control))
        server = _Server(uvicorn.Config(transport, lifespan="on", log_level="warning"))
        thread = Thread(target=server.run, kwargs={"sockets": [listener, channel]}, daemon=True)
        thread.start()
        try:
            wait_until(lambda: server.started or not thread.is_alive())
            assert server.started
            yield endpoint
        finally:
            server.should_exit = True
            thread.join(HANG_SECONDS)
