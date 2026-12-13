"""A window a script holds through the control socket keeps a deferred stop from restarting Studio until it closes."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
from typing import Any, Literal

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from feedbax.desktop.__main__ import _register_stop
from feedbax.desktop.control import call_control
from feedbax.desktop.transport import ControlRouter, ScriptedWindows
from tests.support.hang import HANG_SECONDS
from tests.support.host import wait_until
from tests.support.uvicorn_thread import serving

HOLDER = """
import sys
from pathlib import Path
from feedbax.desktop.control import held_ticket

with held_ticket(Path(sys.argv[1]), {"activity": True}, client="holder.py", timeout=60) as state:
    print(state["state"], flush=True)
    sys.stdin.read()
"""


class Runtime:
    """The service's jobs, idle unless ``hold`` keeps a stop deciding."""

    def __init__(self, hold: threading.Event | None = None) -> None:
        self.hold = hold
        self.deciding = threading.Event()

    async def stop(self, disposition: str, timeout_seconds: float = 30) -> dict:
        self.deciding.set()
        if self.hold is not None:
            assert await asyncio.to_thread(self.hold.wait, HANG_SECONDS)
        return {"status": "ready_to_stop", "disposition": disposition}


class _HomeBackend:
    """Backends whose every window is served at once by the home backend."""

    def ticket(self, window, *, preparing, starting, routed) -> dict:
        routed(None)
        return {"state": "ready", "origin": "http://127.0.0.1:41235", "generation": "g", "ticket": "t"}

    def location(self, project_id):
        return None


def _service(
    runtime: Runtime, windows: ScriptedWindows, locations: Any = None,
) -> tuple[ControlRouter, SimpleNamespace]:
    app = FastAPI()
    transport = ControlRouter(app)
    server = SimpleNamespace(should_exit=False)
    transport.register_ticket_route(
        lambda: server.should_exit, backends=_HomeBackend(), locations=locations, windows=windows,
    )
    _register_stop(app, server, windows, runtime)
    return transport, server


def _control(transport: ControlRouter) -> TestClient:
    async def unix_socket(scope, receive, send):
        await transport({**scope, "server": None}, receive, send)

    return TestClient(unix_socket, base_url="http://localhost")


@contextmanager
def _served(transport: ControlRouter) -> Iterator[Path]:
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as short, \
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        path = Path(short) / "service.sock"
        channel.bind(str(path))
        with serving(transport, [channel], timeout_graceful_shutdown=5):
            yield path


@pytest.mark.real_process(
    "A real uvicorn service sees a script's held ticket connection close when the kernel closes the socket of the"
    " SIGKILLed script, with no request from it."
)
def test_a_killed_scripts_window_stops_deferring_the_stop(tmp_path):
    """Mistake: the service relies on cancelling the ticket's stream to notice a client that went away, which Starlette
    does not do, so a dead script's window defers every deploy forever; or a held window does not defer at all."""
    windows = ScriptedWindows()
    transport, server = _service(Runtime(), windows)
    with _served(transport) as control, subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(control)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as holder:
        try:
            assert holder.stdout is not None and holder.stdout.readline().strip() == "ready"
            deferred = call_control(control, "stop", body={"disposition": "defer"})
            assert deferred["status"] == "deferred", deferred
            assert deferred["windows"] == [{"client": "holder.py", "pid": holder.pid, "project": None}]
            assert not server.should_exit
        finally:
            holder.kill()
        wait_until(lambda: call_control(control, "stop", body={"disposition": "defer"})["status"] == "ready_to_stop")
        assert server.should_exit


@pytest.mark.parametrize("opening", ["refused", "failed"])
def test_a_scripted_ticket_that_does_not_open_leaves_no_window(tmp_path, opening):
    """Mistake: a script whose window was refused, or whose opening raised, still defers every deploy."""
    windows = ScriptedWindows()
    locations = SimpleNamespace(folder=lambda *_: (_ for _ in ()).throw(
        FileNotFoundError("gone") if opening == "refused" else RuntimeError("defect"),
    ))
    transport, _ = _service(Runtime(), windows, locations)
    body = {"project_folder": str(tmp_path / "missing"), "client": {"name": "script.py", "pid": 4242}}
    with _control(transport) as control:
        if opening == "refused":
            response = control.post("/_desktop/ticket", json=body)
            refused = json.loads(response.text.splitlines()[-1])
            assert (refused["state"], refused["fault"]) == ("refused", "project_invalid")
        else:
            with pytest.raises(RuntimeError, match="defect"):
                control.post("/_desktop/ticket", json=body)
        assert windows.listed() == []
        assert control.post("/_desktop/stop", json={"disposition": "defer"}).json()["status"] == "ready_to_stop"


def test_a_ticket_during_a_stop_decision_is_refused_when_the_service_stops(tmp_path):
    """Mistake: a window becomes ready while a stop is deciding, and the service then exits under it."""
    waiting = threading.Event()

    class Watched(asyncio.Lock):
        async def acquire(self) -> Literal[True]:
            if self.locked():
                waiting.set()
            return await super().acquire()

    windows = ScriptedWindows(deciding=Watched())
    hold = threading.Event()
    runtime = Runtime(hold)
    transport, server = _service(runtime, windows)
    answers: dict[str, Any] = {}
    with _control(transport) as control:
        stopping = threading.Thread(target=lambda: answers.__setitem__(
            "stop", control.post("/_desktop/stop", json={"disposition": "checkpoint"}).json(),
        ))
        stopping.start()
        assert runtime.deciding.wait(HANG_SECONDS)
        opening = threading.Thread(target=lambda: answers.__setitem__(
            "ticket", control.post("/_desktop/ticket", json={"activity": True}).text,
        ))
        opening.start()
        try:
            wait_until(lambda: waiting.is_set() or "ticket" in answers)
            assert "ticket" not in answers, answers["ticket"]
        finally:
            hold.set()
        stopping.join(HANG_SECONDS)
        opening.join(HANG_SECONDS)
    assert answers["stop"]["status"] == "ready_to_stop" and server.should_exit
    assert json.loads(answers["ticket"].splitlines()[-1]) == {"state": "refused", "fault": "stopping"}
