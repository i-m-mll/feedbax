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
from enum import StrEnum
from pathlib import Path

from feedbax._private_json import read_private_json, write_private_json
from feedbax.desktop.release import AppPaths

CONTROL_ROUTE = "/_desktop"
WAIT_NOTICE_SECONDS = 1.0
"""How long a caller that waits for the service waits before it is told the service is busy."""
_PORT = "port.json"


class _ControlRefused(ValueError):
    def __init__(self, status: int, detail: str) -> None:
        self.status = status
        super().__init__(detail)


class TicketFault(StrEnum):
    LOCK_STALE = "lock_stale"
    SYNC_FAILED = "sync_failed"
    NO_FEEDBAX = "no_feedbax"
    FEEDBAX_DIFFERS = "feedbax_differs"
    HOST_DIFFERS = "host_differs"
    NOT_FOUND = "not_found"
    PROJECT_INVALID = "project_invalid"
    BACKEND_FAILED = "backend_failed"
    BACKEND_EXITED = "backend_exited"
    STOPPING = "stopping"


class TicketRefused(ValueError):
    """A refused ticket; a ``BACKEND_EXITED`` refusal gives the backend's exit ``status`` and the ``log`` it wrote to,
    when that is a file, and a ``FEEDBAX_DIFFERS`` refusal the Feedbax project the environment must lock."""

    def __init__(
        self, fault: TicketFault, *, status: int | None = None, log: Path | None = None, feedbax: Path | None = None,
    ) -> None:
        self.fault = fault
        self.status = status
        self.log = log
        self.feedbax = feedbax
        super().__init__(fault)

    def state(self) -> dict:
        """The ``refused`` line of a ticket stream."""
        return {"state": "refused", "fault": self.fault} | (
            {"status": self.status} if self.status is not None else {}
        ) | ({"log": str(self.log)} if self.log is not None else {}) | (
            {"feedbax": str(self.feedbax)} if self.feedbax is not None else {}
        )

    @classmethod
    def from_state(cls, state: dict) -> TicketRefused:
        log, feedbax = state.get("log"), state.get("feedbax")
        return cls(
            TicketFault(state["fault"]), status=state.get("status"), log=Path(log) if log is not None else None,
            feedbax=Path(feedbax) if feedbax is not None else None,
        )

    def __str__(self) -> str:
        if self.fault is TicketFault.FEEDBAX_DIFFERS and self.feedbax is not None:
            return f"the project must lock Studio's Feedbax project at {self.feedbax}"
        if self.fault is not TicketFault.BACKEND_EXITED:
            return str(self.fault)
        log = f"; its log is {self.log}" if self.log is not None else ""
        return f"the project's backend exited with status {self.status}{log}"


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
    answered it within `WAIT_NOTICE_SECONDS`."""
    connection = _LocalConnection(path, timeout=timeout)
    try:
        connection.request(
            "POST" if body is not None else "GET",
            f"{CONTROL_ROUTE}/{action}",
            body=json.dumps(body) if body is not None else None,
            headers={"Content-Type": "application/json"},
        )
        if on_wait is not None and not select.select([connection.sock], [], [], WAIT_NOTICE_SECONDS)[0]:
            on_wait()
        response = connection.getresponse()
        data = json.load(response)
        if response.status >= 400:
            raise _ControlRefused(response.status, data.get("detail", f"local service HTTP {response.status}"))
        return data
    finally:
        connection.close()


def call_ticket(
    path: Path, body: dict, *, timeout: float | None, connected: Callable[[socket.socket], None] | None = None,
) -> dict:
    """The ready state of a ticket that holds no window: the native client's, and the service's inner hop. With no
    ``timeout`` it waits until the socket answers or is shut down; ``connected`` hears the socket to shut down."""
    with _ticket(path, body, timeout=timeout, connected=connected) as state:
        return state


def held_ticket(
    path: Path, body: dict, *, client: str, timeout: float, on_state: Callable[[str], None] | None = None,
) -> AbstractContextManager[dict]:
    """Open a window as the scripted client ``client``, this process, and hold it until the block exits.

    While it is held a deferred stop does not restart the service; the window closes when the connection does,
    including when this process dies. ``on_state`` hears each state before ``ready``.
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
                if state["state"] == "ready":
                    yield state
                    return
                if state["state"] == "refused":
                    raise TicketRefused.from_state(state)
                if on_state is not None:
                    on_state(state["state"])
        raise TicketRefused(TicketFault.BACKEND_FAILED)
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

