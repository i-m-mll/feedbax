"""An ASGI application served by uvicorn on a thread of the test's own process."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import socket
from threading import Thread

import uvicorn

from tests.support.hang import HANG_SECONDS
from tests.support.host import wait_until


@contextmanager
def serving(app, sockets: list[socket.socket] | None = None, **config) -> Iterator[uvicorn.Server]:
    """Serve ``app`` on ``sockets``, or where ``config`` says, until the block exits.

    The server leaves the process's logging as it found it: uvicorn's own logging configuration would run
    ``logging.config.dictConfig``, which closes every existing handler, and a handler such as absl's closes its stream
    when that stream is no longer ``sys.stderr``, which under ``capsys`` closes pytest's capture of the worker."""
    server = uvicorn.Server(uvicorn.Config(app, log_config=None, log_level="warning", **config))
    thread = Thread(target=server.run, kwargs={"sockets": sockets}, daemon=True)
    thread.start()
    try:
        wait_until(lambda: server.started or not thread.is_alive())
        assert server.started
        yield server
    finally:
        server.should_exit = True
        thread.join(HANG_SECONDS)
