"""Owner-only endpoint discovery and the native client's local control protocol."""

from __future__ import annotations

import http.client
import json
import os
import secrets
import select
import socket
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path

from pydantic import TypeAdapter

from feedbax import process_state
from feedbax._private_json import read_private_json, write_private_json
from feedbax.contracts.refusal import AnyRefusal, BackendFailed, Refused, ServiceFailed
from feedbax.desktop.release import AppPaths

CONTROL_ROUTE = "/_desktop"
REMOTE_RUNS_ROUTE = CONTROL_ROUTE + "/remote-runs"
"""The app's remote runs, which the home backend of an installed Studio owns and the Service forwards to it."""
STREAM_REPEAT_SECONDS = 15
"""How often the Service repeats a stream's current state, with its seconds, while it works on a ticket or a stop."""
STREAM_SILENCE_SECONDS = 60
"""How long a ticket or stop stream may say nothing before its client gives it up: a limit on silence, not on the
work, which the Service's repeated state shows is going on. The Rust client's `STREAM_SILENCE` is the same."""
_PORT = "port.json"


TICKET_CODES = frozenset({
    "lock_stale", "sync_failed", "no_feedbax", "feedbax_differs", "host_differs", "not_found", "project_invalid",
    "backend_failed", "backend_exited", "stopping", "host_did_not_start", "host_disconnected", "host_unanswered",
})
"""The faults a ticket stream's ``refused`` line states, which the Rust shell reads by these strings."""
_REFUSALS = TypeAdapter(list[AnyRefusal])
_REFUSAL = TypeAdapter(AnyRefusal)


def ticket_state(refused: Refused) -> dict:
    """The ``refused`` line of a ticket stream: the refusal's code as the fault, and its other members.

    A refusal whose code is not a ticket fault also carries its own text, which the shell shows as it is.
    """
    first = refused.refusals[0]
    if first.code in TICKET_CODES:
        (refusal,) = refused.refusals
        return {"state": "refused", "fault": refusal.code} | refusal.model_dump(mode="json", exclude={"code"})
    return {"state": "refused", "fault": first.code, "text": str(refused)} | first.model_dump(mode="json", exclude={"code"})


def ticket_refused(state: dict) -> Refused:
    """The refusal a ``refused`` line states."""
    members = {name: value for name, value in state.items() if name not in ("state", "fault", "text")}
    return Refused(_REFUSAL.validate_python({"code": state["fault"]} | members))


@dataclass(frozen=True)
class Endpoint:
    port: int
    generation: str

    @property
    def origin(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @classmethod
    def create(cls, port: int) -> Endpoint:
        return cls(port, secrets.token_hex(16))


class _LocalConnection(http.client.HTTPConnection):
    """A connection to a local socket; ``connected`` hears its socket once it connects, so that another thread can
    shut it down."""

    def __init__(
        self, path: Path, *, timeout: float | None, connected: Callable[[socket.socket], None] | None = None,
    ) -> None:
        super().__init__("localhost", timeout=timeout)
        self.path = path
        self._connected = connected

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(self.path))
        if self._connected is not None:
            self._connected(self.sock)


def call(paths: AppPaths, action: str, *, body: dict | None = None, timeout: float = 5) -> dict:
    return call_control(paths.service_socket, action, body=body, timeout=timeout)


def call_control(
    path: Path, action: str, *, body: dict | None = None, timeout: float | None = 5,
    on_wait: Callable[[], None] | None = None,
) -> dict:
    """The service's answer to ``action``. ``on_wait`` runs once when the service has accepted the request and not
    answered it within `feedbax.process_state.WAIT_NOTICE_SECONDS`."""
    connection = _LocalConnection(path, timeout=timeout)
    try:
        connection.request(
            "POST" if body is not None else "GET",
            f"{CONTROL_ROUTE}/{action}",
            body=json.dumps(body) if body is not None else None,
            headers={"Content-Type": "application/json"},
        )
        if on_wait is not None and not select.select([connection.sock], [], [], process_state.WAIT_NOTICE_SECONDS)[0]:
            on_wait()
        response = connection.getresponse()
        data = json.load(response)
        if response.status >= 400:
            if "refusals" in data:
                raise Refused(*_REFUSALS.validate_python(data["refusals"]))
            raise Refused(ServiceFailed(detail=f"The local service failed (defect {data.get('defect', response.status)})."))
        return data
    finally:
        connection.close()


def forward(
    path: Path, method: str, target: str, body: bytes, accepted: Callable[[], None] = lambda: None,
) -> tuple[int, bytes]:
    """The status and body with which the local server at ``path`` answers ``method`` on ``target``, waited for as
    long as it takes: the caller's own limit bounds it. ``accepted`` is called once the server has begun to answer."""
    connection = _LocalConnection(path, timeout=None)
    try:
        connection.request(method, target, body=body or None, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        accepted()
        return response.status, response.read()
    finally:
        connection.close()


def call_ticket(
    path: Path, body: dict, *, timeout: float | None, connected: Callable[[socket.socket], None] | None = None,
) -> dict:
    """The ready state of a ticket that holds no window: the native client's, and the service's inner hop. ``timeout``
    bounds each read, so the stream's silence; with none it waits until the socket answers or is shut down.
    ``connected`` hears the socket to shut down."""
    with _ticket(path, body, timeout=timeout, connected=connected) as state:
        return state


def held_ticket(
    path: Path, body: dict, *, client: str, timeout: float, on_state: Callable[[str], None] | None = None,
) -> AbstractContextManager[dict]:
    """Open a window as the scripted client ``client``, this process, and hold it until the block exits.

    While it is held a deferred stop does not restart the service; the window closes when the connection does,
    including when this process dies. ``on_state`` hears each state before ``ready``, and not its repetitions;
    ``timeout`` bounds the stream's silence.
    """
    return _ticket(path, body | {"client": {"name": client, "pid": os.getpid()}}, timeout=timeout, on_state=on_state)


@contextmanager
def _ticket(
    path: Path, body: dict, *, timeout: float | None, on_state: Callable[[str], None] | None = None,
    connected: Callable[[socket.socket], None] | None = None,
) -> Iterator[dict]:
    connection = _LocalConnection(path, timeout=timeout, connected=connected)
    try:
        connection.request(
            "POST", f"{CONTROL_ROUTE}/ticket", body=json.dumps(body),
            headers={"Content-Type": "application/json"},
        )
        with connection.getresponse() as response:
            for line in response:
                state = json.loads(line)
                if "seconds" in state:
                    continue
                if state["state"] == "ready":
                    yield state
                    return
                if state["state"] == "refused":
                    raise ticket_refused(state)
                if on_state is not None:
                    on_state(state["state"])
        raise Refused(BackendFailed())
    finally:
        connection.close()


def bind_studio(paths: AppPaths, *, environment: Path | None = None) -> socket.socket:
    port_path = paths.control / _PORT
    try:
        saved = read_private_json(port_path, max_bytes=128 * 1024)
    except FileNotFoundError:
        saved = {}
    ports = saved if environment is None else saved.setdefault("environments", {})
    key = "port" if environment is None else str(environment)
    port = ports.get(key, 0)
    if key in ports and (type(port) is not int or not 1024 <= port <= 65535):
        raise ValueError("invalid saved desktop Studio port")
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            server_socket.bind(("127.0.0.1", port))
        except OSError as error:
            raise OSError(f"Could not bind Studio port {port}: {error.strerror}") from error
        if not port:
            ports[key] = server_socket.getsockname()[1]
            write_private_json(port_path, saved)
    except BaseException:
        server_socket.close()
        raise
    return server_socket

