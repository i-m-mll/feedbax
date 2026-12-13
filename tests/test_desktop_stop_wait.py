"""A Service stop waits on the Host's state: it goes on for as long as the Host answers that it is settling, however
long that is, and says so to its own client meanwhile; only silence ends it."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import threading
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from feedbax.desktop import transport as transport_module
from feedbax.desktop.__main__ import Retirement, _register_stop
from feedbax.desktop.release import ServiceRuntime
from feedbax.desktop.transport import ScriptedWindows
from feedbax.host import HostClient
from feedbax.host import client as client_module
from feedbax.host import daemon
from tests.support.hang import HANG_SECONDS, hold_until
from tests.support.inline_host import inline_host_at

_SILENCE = 0.5
"""The Host's silence limit in these tests, `HANG_SECONDS` in the product."""
_BEYOND = 10
"""The Service's signs of life, each `_SILENCE / 5` apart, that each phase of the Host's work outlasts: twice the
silence limit."""


def test_a_stop_whose_host_writes_and_settles_for_longer_than_any_limit_completes(tmp_path, monkeypatch):
    """Mistake: a stop gives up a Host that answers it is still writing or settling the runtime's jobs, once some
    deadline passes; or the Service stays silent to its client while it waits, so the client cuts it off."""
    monkeypatch.setattr(client_module, "HANG_SECONDS", _SILENCE)
    monkeypatch.setattr(transport_module, "STREAM_REPEAT_SECONDS", _SILENCE / 5)
    runtime = Path(os.path.realpath(sys.executable))
    release = runtime.parent.parent
    monkeypatch.setenv("FEEDBAX_DESKTOP_RELEASE_ROOT", str(release))
    retire, line = daemon.Host._retire, transport_module._line
    written, settled = threading.Event(), threading.Event()
    alive = []

    def counted(state: dict) -> bytes:
        if set(state) == {"seconds"}:
            alive.append(state)
            if len(alive) % _BEYOND == 0:
                (settled if written.is_set() else written).set()
        return line(state)

    def gated(self, *args, **kwargs):
        hold_until(written.is_set, "the Host's write")
        if not settled.is_set():
            return {"status": "settling", "jobs": ["settling"]}
        return retire(self, *args, **kwargs)

    monkeypatch.setattr(transport_module, "_line", counted)
    monkeypatch.setattr(daemon.Host, "_retire", gated)
    with inline_host_at(tmp_path / "host") as host:
        app = FastAPI()
        server = SimpleNamespace(should_exit=False)
        service = ServiceRuntime(runtime, Path("uv"), None, release, None)
        _register_stop(app, server, ScriptedWindows(), Retirement(HostClient(host.root, interpreter=None), service))
        with TestClient(app) as control:
            answer = control.post("/_desktop/stop", json={"disposition": "checkpoint"})
        lines = [json.loads(line) for line in answer.text.splitlines()]
    *repeats, result = lines
    assert result == {"status": "ready_to_stop", "disposition": "checkpoint"}
    assert len(repeats) >= 2 * _BEYOND and all(set(line) == {"seconds"} for line in repeats)
    assert server.should_exit


def test_a_stop_whose_host_is_silent_ends_refused(tmp_path, monkeypatch):
    """Mistake: a Host that holds its lock and has stopped answering, though its socket still accepts, keeps a stop
    waiting for ever, now that no deadline ends it."""
    monkeypatch.setattr(client_module, "HANG_SECONDS", _SILENCE)
    monkeypatch.setattr(transport_module, "STREAM_REPEAT_SECONDS", _SILENCE / 5)
    runtime = Path(os.path.realpath(sys.executable))
    root = Path(tempfile.mkdtemp(prefix="fbx-", dir="/tmp"))
    host = HostClient(root, interpreter=None)
    lock = os.open(root / "host.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with socket.socket(socket.AF_UNIX) as frozen:
            frozen.bind(str(host.address))
            frozen.listen(16)
            app = FastAPI()
            server = SimpleNamespace(should_exit=False)
            service = ServiceRuntime(runtime, Path("uv"), None, runtime.parent.parent, None)
            _register_stop(app, server, ScriptedWindows(), Retirement(host, service))
            answers = []
            with TestClient(app) as control:
                stopping = threading.Thread(
                    target=lambda: answers.append(control.post("/_desktop/stop", json={"disposition": "checkpoint"})),
                )
                stopping.start()
                stopping.join(HANG_SECONDS)
    finally:
        os.close(lock)
        shutil.rmtree(root)
    assert answers, "the stop still waits on a Host that has been silent past the hang limit"
    result = json.loads(answers[0].text.splitlines()[-1])
    assert result["status"] == "refused"
    assert [refusal["code"] for refusal in result["refusals"]] == ["host_unanswered"]
    assert not server.should_exit
