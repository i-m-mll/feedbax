"""Same-origin browser transport bridged through the private native control socket."""

from __future__ import annotations

import hmac
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool
from starlette.requests import HTTPConnection
from starlette.responses import HTMLResponse, JSONResponse, Response

from feedbax.contracts.base import StrictModel
from feedbax.contracts.project_inputs import ProjectName
from feedbax.contracts.project_io import project_declaration_name
from feedbax.desktop.control import CONTROL_ROUTE, Endpoint
from feedbax.project_folder import ProjectFolderLocation
from feedbax.web.services.project_folder import ProjectFolderNotFound

_CONNECT = CONTROL_ROUTE + "/connect"
_EXCHANGE = CONTROL_ROUTE + "/exchange"
_BOOTSTRAP = """<!doctype html>
<meta charset="utf-8"><title>Feedbax Studio</title>
<p id="status">Connecting to Feedbax Studio…</p>
<script>
const ticket = location.hash.slice(1);
history.replaceState(null, "", location.pathname);
fetch("/_desktop/exchange", { method: "POST", headers: {"X-Feedbax-Ticket": ticket} })
  .then(response => {
    if (!response.ok) throw Error();
    const project = response.headers.get("X-Feedbax-Project");
    if (project) location.replace("/?project=" + encodeURIComponent(project));
    else if (response.headers.get("X-Feedbax-Activity") === "1") location.replace("/?activity=1");
    else if (response.headers.get("X-Feedbax-Start") === "1") location.replace("/");
    else throw Error();
  })
  .catch(() => {
    document.querySelector("#status").textContent =
      "Could not connect. Select Reconnect in the Feedbax Studio menu.";
  });
</script>
"""
_BROWSER_HEADERS = {
    "cache-control": "no-store",
    "referrer-policy": "no-referrer",
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
}


class _TicketRequest(StrictModel):
    project_folder: Path | None = None
    project_file: Path | None = None
    project_id: str | None = None
    folder_identity: tuple[int, int] | None = None
    activity: bool = False


class _RepresentedProject(StrictModel):
    project_id: ProjectName
    folder_identity: tuple[int, int]
    generation: str


class _SpecialWindow(Enum):
    START = "x-feedbax-start"
    ACTIVITY = "x-feedbax-activity"


@dataclass(frozen=True)
class _Ticket:
    expires: float
    destination: str | _SpecialWindow


class DesktopTransport:
    def __init__(self, app, endpoint: Endpoint, *, session: str | None = None) -> None:
        self.app = app
        self.endpoint = endpoint
        self.host = f"127.0.0.1:{endpoint.port}"
        self.session = session if session is not None else secrets.token_urlsafe(32)
        self.cookie = f"feedbax_studio_{endpoint.port}"
        self.tickets: dict[str, _Ticket] = {}

    def issue_ticket(self, destination: str | _SpecialWindow) -> str:
        now = time.monotonic()
        self.tickets = {token: ticket for token, ticket in self.tickets.items() if ticket.expires > now}
        if len(self.tickets) >= 32:
            del self.tickets[next(iter(self.tickets))]
        token = secrets.token_urlsafe(32)
        self.tickets[token] = _Ticket(now + 20, destination)
        return token

    def register_ticket_route(
        self, is_stopping: Callable[[], bool],
        *, rebind_arrangement: Callable[[str, ProjectFolderLocation], None] | None = None,
        route_project: Callable[[ProjectFolderLocation, str | None], dict | None] | None = None,
        routed_location: Callable[[str], ProjectFolderLocation | None] | None = None,
        route_represented: Callable[[str, dict], dict] | None = None,
    ) -> None:
        endpoint = {"origin": self.endpoint.origin, "generation": self.endpoint.generation}

        @self.app.post(CONTROL_ROUTE + "/ticket")
        async def ticket(request: _TicketRequest):
            if is_stopping():
                raise HTTPException(503, "Studio service is stopping")
            if sum((
                request.project_folder is not None, request.project_file is not None,
                request.project_id is not None, request.activity,
            )) > 1:
                raise HTTPException(422, "Select one folder, declaration, project, or Activity.")
            if request.folder_identity is not None and request.project_folder is None and request.project_file is None:
                raise HTTPException(422, "Restoring a project requires its folder.")
            if request.activity:
                return endpoint | {"ticket": self.issue_ticket(_SpecialWindow.ACTIVITY)}
            folders = self.app.state.project_folders
            declaration = None
            try:
                if request.project_folder is not None:
                    location = await run_in_threadpool(
                        folders.select_native_folder, request.project_folder, request.folder_identity,
                    )
                elif request.project_file is not None:
                    location = await run_in_threadpool(
                        folders.select_native_document, request.project_file, request.folder_identity,
                    )
                    declaration = request.project_file.name
                elif request.project_id is not None:
                    routed = routed_location(request.project_id) if routed_location is not None else None
                    if routed is None:
                        location = await run_in_threadpool(folders.select_native_id, request.project_id)
                    else:
                        location = await run_in_threadpool(folders.select_native_folder, routed.path, routed.identity)
                else:
                    return endpoint | {"ticket": self.issue_ticket(_SpecialWindow.START)}
                if route_project is not None:
                    routed = await run_in_threadpool(route_project, location, declaration)
                    if routed is not None:
                        return routed
                document = await run_in_threadpool(folders.open_native_selection, location, declaration=declaration)
                if is_stopping():
                    raise HTTPException(503, "Studio service is stopping")
                project_id = document.snapshot.project_id
                if rebind_arrangement is not None and location.path.parent == folders.root:
                    await run_in_threadpool(rebind_arrangement, project_id, location)
            except ProjectFolderNotFound as error:
                raise HTTPException(404, "The selected Studio project folder is missing.") from error
            except (OSError, ValueError) as error:
                raise HTTPException(422, str(error)) from error
            return endpoint | {
                "ticket": self.issue_ticket(project_id),
                "project": {"id": project_id, "title": document.configuration.project},
                "folder": {"path": str(location.path), "identity": location.identity},
                "declaration": str(location.path / project_declaration_name(document.configuration.project)),
            }

        @self.app.post(CONTROL_ROUTE + "/represented-project", include_in_schema=False)
        async def represented_project(request: _RepresentedProject):
            if is_stopping():
                raise HTTPException(409, "The project window needs to reconnect.")
            if request.generation != self.endpoint.generation:
                if route_represented is None:
                    raise HTTPException(409, "The project window needs to reconnect.")
                return await run_in_threadpool(route_represented, request.generation, request.model_dump(mode="json"))
            try:
                path = await run_in_threadpool(
                    self.app.state.project_folders.represented_declaration,
                    request.project_id, request.folder_identity,
                )
            except (OSError, ValueError):
                return {"declaration": None}
            return {"declaration": str(path)}

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return

        connection = HTTPConnection(scope)
        host = connection.headers.get("host")
        origin = connection.headers.get("origin")
        path = scope["path"]
        is_browser = scope["server"] == ("127.0.0.1", self.endpoint.port)
        if scope["server"] is None and host == "localhost" and origin is None:
            if scope["type"] == "http" and path.startswith(f"{CONTROL_ROUTE}/"):
                await self.app(scope, receive, send)
                return
        if not is_browser or host != self.host or origin not in (None, self.endpoint.origin):
            await self._deny(scope, receive, send)
            return

        if scope["type"] == "websocket":
            if origin == self.endpoint.origin and self._authenticated(connection):
                await self.app(scope, receive, send)
            else:
                await self._deny(scope, receive, send)
            return

        method = scope["method"]
        if path == _CONNECT and method == "GET":
            response = HTMLResponse(
                _BOOTSTRAP, headers={
                    **_BROWSER_HEADERS,
                    "content-security-policy": (
                        "default-src 'none'; script-src 'unsafe-inline'; connect-src 'self'"
                    ),
                },
            )
        elif path == _EXCHANGE and method == "POST" and origin == self.endpoint.origin:
            token = connection.headers.get("x-feedbax-ticket", "")
            ticket = self.tickets.pop(token, None)
            if ticket is None or ticket.expires <= time.monotonic():
                await self._deny(scope, receive, send)
                return
            response = Response(status_code=204, headers=_BROWSER_HEADERS)
            if isinstance(ticket.destination, _SpecialWindow):
                response.headers[ticket.destination.value] = "1"
            else:
                response.headers["x-feedbax-project"] = ticket.destination
            response.set_cookie(self.cookie, self.session, httponly=True, samesite="strict")
        elif (
            path.startswith(f"{CONTROL_ROUTE}/")
            or not self._authenticated(connection)
            or (method not in ("GET", "HEAD", "OPTIONS") and origin != self.endpoint.origin)
        ):
            await self._deny(scope, receive, send)
            return
        else:
            async def browser_send(message) -> None:
                if message["type"] == "http.response.start":
                    headers = list(message["headers"])
                    headers = [(key, value) for key, value in headers
                               if key.decode("ascii") not in _BROWSER_HEADERS]
                    headers.extend((key.encode(), value.encode())
                                   for key, value in _BROWSER_HEADERS.items())
                    message = {**message, "headers": headers}
                await send(message)

            await self.app(scope, receive, browser_send)
            return
        await response(scope, receive, send)

    def _authenticated(self, connection: HTTPConnection) -> bool:
        cookie = connection.cookies.get(self.cookie, "")
        return cookie.isascii() and hmac.compare_digest(cookie, self.session)

    @staticmethod
    async def _deny(scope, receive, send) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        else:
            await JSONResponse({"detail": "desktop service authorization required"},
                               status_code=403, headers=_BROWSER_HEADERS)(scope, receive, send)
