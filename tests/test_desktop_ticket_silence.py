"""A ticket stream's client limits the Service's silence, not its work: while the Service works on a ticket it repeats
the current state, and a client whose limit is shorter than the work still gets its ticket."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import threading

from fastapi import FastAPI

from feedbax.desktop import transport as transport_module
from feedbax.desktop.control import _LocalConnection, call_ticket
from feedbax.desktop.transport import ControlRouter
from tests.support.hang import HANG_SECONDS
from tests.support.uvicorn_thread import serving

_REPEAT = 0.05
_LIMIT = 0.5
_WORK = 2.0
_READY = {"state": "ready", "origin": "http://127.0.0.1:1", "generation": "g", "ticket": "t"}


class _SlowBackends:
    """A home backend that is silent before its start, then says it is starting, each phase for half of ``_WORK``."""

    def __init__(self) -> None:
        self.release = threading.Event()

    def ticket(self, window, *, preparing, starting, routed) -> dict:
        self.release.wait(_WORK / 2)
        starting()
        self.release.wait(_WORK / 2)
        return _READY


@contextmanager
def _service(monkeypatch) -> Iterator[Path]:
    monkeypatch.setattr(transport_module, "STREAM_REPEAT_SECONDS", _REPEAT)
    app = FastAPI()
    transport = ControlRouter(app)
    transport.register_ticket_route(lambda: False, backends=_SlowBackends(), locations=None)
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as short, \
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        path = Path(short) / "service.sock"
        channel.bind(str(path))
        with serving(transport, [channel], timeout_graceful_shutdown=5):
            yield path


def test_a_ticket_that_takes_longer_than_the_clients_limit_on_silence_is_answered(monkeypatch):
    """Mistake: a client gives up a ticket whose backend takes longer to start than its limit, though the Service is
    working on it; or a client reads a repeated state as a new state, or as the ticket."""
    with _service(monkeypatch) as control:
        assert call_ticket(control, {"activity": True}, timeout=_LIMIT) == _READY


def test_the_service_repeats_its_current_state_with_its_seconds_and_nothing_before_the_first(monkeypatch):
    """Mistake: the Service is silent while a backend starts, or repeats a state it has not sent."""
    with _service(monkeypatch) as control:
        connection = _LocalConnection(control, timeout=HANG_SECONDS)
        try:
            connection.request("POST", "/_desktop/ticket", body=json.dumps({"activity": True}),
                               headers={"Content-Type": "application/json"})
            lines = [json.loads(line) for line in connection.getresponse()]
        finally:
            connection.close()
    states = [line["state"] for line in lines if "seconds" not in line]
    assert states == ["starting", "ready"]
    first = lines.index({"state": "starting"})
    assert lines[:first] and all(set(line) == {"seconds"} for line in lines[:first]), lines
    repeated = lines[first + 1:-1]
    assert repeated and all(line["state"] == "starting" for line in repeated), lines
    assert all(isinstance(line["seconds"], int) for line in lines if "seconds" in line)
