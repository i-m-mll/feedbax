"""Studio as the desktop app serves it, with one backend: the backend's transport on a loopback port for windows and
on its own control socket, and the Service's router on the home's control socket for the native client and scripted
clients, routing every ticket and every call of the remote runs to that backend."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import socket
from tempfile import TemporaryDirectory

from fastapi import FastAPI

from feedbax.contracts.service import ServiceRuntimeInfo
from feedbax.desktop.__main__ import _register_remote_runs
from feedbax.desktop.backends import Window, ticket_body
from feedbax.desktop.control import Endpoint, call_operation, call_ticket, forward
from feedbax.desktop.service_operations import mount_service
from feedbax.desktop.transport import ControlRouter, DesktopTransport, ScriptedWindows
from tests.support.uvicorn_thread import serving


class _OneBackend:
    """The Service's backends, all of them the one backend at ``control``."""

    def __init__(self, control: Path) -> None:
        self._control = control

    def ticket(self, window: Window, *, preparing, starting, routed) -> dict:
        routed(None)
        return call_ticket(self._control, ticket_body(window), timeout=None)

    def location(self, project_id: str):
        return None

    def represented(self, generation: str, body: dict) -> dict:
        return call_operation(self._control, "representedDeclaration", body, timeout=None)

    def remote_runs(self, method: str, target: str, body: bytes) -> tuple[int, bytes]:
        return forward(self._control, method, target, body)


class _Locations:
    """The backend application's project locations, read once its lifespan has made them."""

    def __init__(self, app) -> None:
        self._app = app

    def __getattr__(self, name: str):
        return getattr(self._app.state.project_folders.locations, name)


@contextmanager
def desktop_service(app, control: Path) -> Iterator[Endpoint]:
    """Serve ``app`` as the one backend until the block exits, with the Service's control socket at ``control``, which
    must be short enough for a Unix socket path."""
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as short, socket.socket() as listener, \
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as private, \
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        listener.bind(("127.0.0.1", 0))
        endpoint = Endpoint.create(listener.getsockname()[1])
        transport = DesktopTransport(app, endpoint)
        transport.register_ticket_route(lambda: False)
        backend = Path(short) / "backend.sock"
        private.bind(str(backend))
        backends = _OneBackend(backend)
        router = ControlRouter(FastAPI())
        router.register_ticket_route(lambda: False, backends=backends, locations=_Locations(app), windows=ScriptedWindows())
        mount_service(
            router.app, stopping=lambda: False, backends=backends, release=None,  # type: ignore[arg-type]
            runtime=ServiceRuntimeInfo(python="python", python_version="3", source_commit=None),
        )
        _register_remote_runs(router.app, backends)
        channel.bind(str(control))
        with serving(transport, [listener, private], lifespan="on"), serving(router, [channel]):
            yield endpoint
