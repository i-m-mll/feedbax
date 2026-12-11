"""A Host write is waited on while the Host reports it writing, and an admission whose answer is lost is looked up
by its token.

The Host here is a stand-in on the Host's socket that answers `ping`, `admit` and `submissions` as each test
scripts, so a test decides when the Host is writing, has committed or has stopped answering.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import threading

import pytest

from feedbax.contracts.refusal import Refused
from feedbax.host import HostClient
from feedbax.host import client as host_client
from feedbax.host.io import encode, socket_path
from feedbax.host.protocol import VERSION
from tests.support.hang import HANG_SECONDS

_TOKEN = "token-1"
_ADMISSION = {"id": "submission-1", "token": _TOKEN, "record": {}, "items": []}


class _Host:
    """A stand-in Host whose `admit` runs `admit(connection)`; it is writing from the admit's start until
    `writing` is cleared, and lists `_ADMISSION` once `committed` is set."""

    def __init__(self, admit: Callable[["_Host", socket.socket], None]):
        self.admit = admit
        self.writing = threading.Event()
        self.committed = threading.Event()
        self.silent = threading.Event()
        self.pings = 0
        self.pinged = threading.Condition()
        self.after_silence = 0
        self.silent_until = threading.Event()

    def answer(self, connection: socket.socket) -> None:
        with connection, connection.makefile("rb") as stream:
            message = json.loads(stream.readline())
            if self.silent.is_set():
                self.after_silence += 1
                self.silent_until.wait(HANG_SECONDS)
                return
            match message["op"]:
                case "admit":
                    self.writing.set()
                    self.admit(self, connection)
                    self.writing.clear()
                case "ping":
                    writing = {"writing": {"op": "admit", "seconds": 1.0}} if self.writing.is_set() else {}
                    connection.sendall(encode({"value": {"version": VERSION, "pid": 1, **writing}}))
                    with self.pinged:
                        self.pings += 1
                        self.pinged.notify_all()
                case "submissions":
                    rows = [_ADMISSION] if self.committed.is_set() and message["token"] == _TOKEN else []
                    connection.sendall(encode({"value": rows}))

    def await_pings(self, count: int) -> None:
        with self.pinged:
            assert self.pinged.wait_for(lambda: self.pings >= count, HANG_SECONDS)


@contextmanager
def _serving(tmp_path: Path, admit: Callable[[_Host, socket.socket], None]) -> Iterator[tuple[_Host, HostClient]]:
    host = _Host(admit)
    root = tmp_path / "host"
    root.mkdir()
    address = socket_path(root.resolve())
    address.unlink(missing_ok=True)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(address))
    listener.listen()

    def accept() -> None:
        while True:
            try:
                connection, _ = listener.accept()
            except OSError:
                return
            threading.Thread(target=host.answer, args=(connection,), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    client = HostClient(root, interpreter=None)
    try:
        yield host, client
    finally:
        host.silent_until.set()
        listener.close()
        address.unlink(missing_ok=True)


@pytest.fixture
def short_hang(monkeypatch):
    """A Host may be silent 0.2 s, so each wait window is 0.1 s."""
    monkeypatch.setattr(host_client, "HANG_SECONDS", 0.2)


def _admit(client: HostClient):
    return client.admit(_TOKEN, [], record={})


@pytest.mark.real_process("The client's wait windows end on the real clock, and each end sends a ping.")
def test_an_admit_that_outlasts_the_hang_limit_returns_its_submission_while_the_host_writes(tmp_path, short_hang):
    """Caught: a write given up after `HANG_SECONDS` though the Host was still writing it, as rlrmp3's 67 s admit."""
    def admit(host: _Host, connection: socket.socket) -> None:
        host.await_pings(4)
        host.committed.set()
        connection.sendall(encode({"value": _ADMISSION}))

    with _serving(tmp_path, admit) as (_, client):
        assert _admit(client) == _ADMISSION


def test_an_admit_whose_answer_is_lost_after_the_host_committed_returns_that_submission(tmp_path, short_hang):
    """Caught: a dropped connection reported as a failure, losing the submission the Host committed."""
    def admit(host: _Host, connection: socket.socket) -> None:
        host.committed.set()

    with _serving(tmp_path, admit) as (_, client):
        assert _admit(client) == _ADMISSION


def test_an_admit_whose_answer_is_lost_before_the_host_committed_fails(tmp_path, short_hang):
    """Caught: an admission that did not commit reported as admitted, or as of unknown outcome."""
    def admit(host: _Host, connection: socket.socket) -> None:
        pass

    with _serving(tmp_path, admit) as (_, client), pytest.raises(Refused) as raised:
        _admit(client)
    assert raised.value.refusals[0].code in ("host_disconnected", "host_unanswered")


@pytest.mark.real_process("The client's wait windows end on the real clock, and each end sends a ping.")
def test_an_admit_on_a_host_that_stops_answering_fails_with_an_unknown_outcome(tmp_path, short_hang):
    """Caught: a Host that stops answering waited on past its hang limit, or its admission reported as failed when
    it may have committed."""
    def admit(host: _Host, connection: socket.socket) -> None:
        host.silent.set()
        host.silent_until.wait(HANG_SECONDS)

    with _serving(tmp_path, admit) as (host, client), pytest.raises(Refused) as raised:
        _admit(client)
    assert raised.value.refusals[0].code == "outcome_unknown"
    assert host.after_silence == 1, "one ping, of half the hang limit, after a window of the other half"
