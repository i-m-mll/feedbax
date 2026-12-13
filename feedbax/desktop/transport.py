"""Same-origin browser transport bridged through the private native control socket."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import secrets
import time
from time import perf_counter
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import anyio.to_thread
from pydantic import Field
from starlette.concurrency import run_in_threadpool
from starlette.requests import HTTPConnection
from starlette.responses import HTMLResponse, Response, StreamingResponse

from feedbax.contracts.base import StrictModel
from feedbax.contracts.project_inputs import ProjectName
from feedbax.contracts.project_io import PROJECT_DECLARATION_SUFFIX, locate_text_project
from feedbax.desktop.backends import HomeWindow, ProjectWindow
from feedbax.desktop.control import CONTROL_ROUTE, STREAM_REPEAT_SECONDS, TICKET_CODES, Endpoint, ticket_state
from feedbax.process_state import Use
from feedbax.project_location import ProjectFolderInvalid, ProjectFolderLocation, ProjectLocations
from feedbax.contracts.refusal import (
    DesktopUnauthorised, NoScriptedWindows, ProjectFolderGone, ProjectInvalid, Refused, ServiceStopping,
    TicketNeedsOneChoice, WindowMustReconnect,
)
from feedbax.web.boundary import refused_response

if TYPE_CHECKING:
    from feedbax.desktop.backends import Backends
    from feedbax.host.source import HostSource

_LOG = logging.getLogger("uvicorn.error")
_SLOW_SECONDS = 1.0
"""How long a request may take to answer before its timing is logged."""
_CONNECT = CONTROL_ROUTE + "/connect"
_EXCHANGE = CONTROL_ROUTE + "/exchange"
_END_UNUSED = CONTROL_ROUTE + "/end-unused"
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


class ScriptedClient(StrictModel):
    """A process that drives Studio through the control socket, holding its window's ticket connection open."""

    name: str = Field(min_length=1, max_length=256)
    pid: int = Field(gt=0)


class _TicketRequest(StrictModel):
    project_folder: Path | None = None
    project_path: Path | None = None
    """A path in or of a project, which the Service locates as a command takes its project argument."""
    project_file: Path | None = None
    project_id: str | None = None
    folder_inode: int | None = None
    activity: bool = False
    client: ScriptedClient | None = None


@dataclass(frozen=True)
class _Routed:
    root: Path | None
    """The root of the environment whose backend serves a window; None for the home backend."""


@dataclass(eq=False)
class _ScriptedWindow:
    client: ScriptedClient
    project: str | None = None
    backend: _Routed | None = None
    """The backend that serves the window, once its ticket is routed to one."""


@dataclass(eq=False)
class ScriptedWindows:
    """The windows scripted clients hold open through the service's control socket, and the gate a stop decides behind.

    A window is open from its ticket request's arrival until the client closes the connection, or the ticket is
    refused or fails. No ticket becomes ready while a stop holds ``deciding``.
    """

    deciding: asyncio.Lock = field(default_factory=asyncio.Lock)
    _open: set[_ScriptedWindow] = field(default_factory=set)
    _ended: asyncio.Event = field(default_factory=asyncio.Event)

    def listed(self) -> list[dict]:
        return [
            {"client": window.client.name, "pid": window.client.pid, "project": window.project}
            for window in self._open
        ]

    def holds(self, environment: Path | None) -> bool:
        """Whether a window open now is served by the backend of ``environment``, or the home backend for None."""
        return any(window.backend == _Routed(environment) for window in tuple(self._open))

    def end(self) -> None:
        """Close every held window, so that a stopping server need not wait for its clients."""
        self._ended.set()


class _HeldTicket(Response):
    """A ticket stream that stays open after its ``ready`` line until the client disconnects.

    The disconnect is read from ``receive``: under ASGI spec 2.4 Starlette does not cancel a streaming body when its
    client goes away, and uvicorn's ``send`` to a closed connection returns without error.
    """

    def __init__(self, windows: ScriptedWindows, window: _ScriptedWindow, states: AsyncGenerator[dict]) -> None:
        self.status_code = 200
        self.background = None
        self.raw_headers = [(b"content-type", b"application/x-ndjson")]
        self.windows = windows
        self.window = window
        self.states = states

    async def __call__(self, scope, receive, send) -> None:
        self.windows._open.add(self.window)
        try:
            streaming = asyncio.create_task(self._stream(send))
            closed = asyncio.create_task(_disconnected(receive))
            ended = asyncio.create_task(self.windows._ended.wait())
            try:
                done, _ = await asyncio.wait((streaming, closed, ended), return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in (streaming, closed, ended):
                    task.cancel()
                await asyncio.gather(streaming, closed, ended, return_exceptions=True)
            if streaming in done:
                streaming.result()
            if closed not in done:
                await send({"type": "http.response.body", "body": b"", "more_body": False})
        finally:
            self.windows._open.discard(self.window)

    async def _stream(self, send: Callable[[dict], Awaitable[None]]) -> None:
        await send({"type": "http.response.start", "status": self.status_code, "headers": self.raw_headers})
        ready = False
        async with aclosing(self.states) as states:
            async for state in states:
                if "project" in state:
                    self.window.project = state["project"]["title"]
                await send({"type": "http.response.body", "body": _line(state), "more_body": True})
                ready = state["state"] == "ready"
        if ready:
            await asyncio.Event().wait()


async def _disconnected(receive) -> None:
    while (await receive())["type"] != "http.disconnect":
        pass


async def _repeated(states: AsyncGenerator[dict]) -> AsyncGenerator[dict]:
    """``states``, and while none follows for `STREAM_REPEAT_SECONDS`, the current one's ``state`` again with the
    seconds since it was sent (only those seconds before the first, or after a line with no ``state``), so that a
    client limits the Service's silence and not its work."""
    lines: asyncio.Queue[dict | Exception | None] = asyncio.Queue()

    async def produce() -> None:
        try:
            async with aclosing(states) as each:
                async for state in each:
                    lines.put_nowait(state)
        except Exception as error:
            lines.put_nowait(error)
        else:
            lines.put_nowait(None)

    producer = asyncio.create_task(produce())
    current: dict = {}
    since = time.monotonic()
    try:
        while True:
            try:
                line = await asyncio.wait_for(lines.get(), STREAM_REPEAT_SECONDS)
            except TimeoutError:
                yield current | {"seconds": round(time.monotonic() - since)}
                continue
            if line is None:
                return
            if isinstance(line, Exception):
                raise line
            current, since = ({"state": line["state"]} if "state" in line else {}), time.monotonic()
            yield line
    finally:
        producer.cancel()
        await asyncio.gather(producer, return_exceptions=True)


def _line(state: dict) -> bytes:
    return (json.dumps(state, separators=(",", ":")) + "\n").encode()


class _RepresentedProject(StrictModel):
    project_id: ProjectName
    folder_inode: int
    generation: str


_HEADERS = {HomeWindow.START: "x-feedbax-start", HomeWindow.ACTIVITY: "x-feedbax-activity"}
"""The header an exchange answers a home window's ticket with."""


@dataclass(frozen=True)
class _Ticket:
    expires: float
    destination: str | HomeWindow


class DesktopTransport:
    """A backend's transport, serving windows at ``endpoint`` and the Service's calls on its control socket; or, with no
    ``endpoint``, the Service's, which serves its control socket only. ``use`` counts each request in flight as a hold
    and each ticket issued as a use; once the transport has ended as unused it refuses every request."""

    def __init__(
        self, app, endpoint: Endpoint | None, *, session: str | None = None, use: Use | None = None,
    ) -> None:
        self.app = app
        self.endpoint = endpoint
        self.host = f"127.0.0.1:{endpoint.port}" if endpoint is not None else None
        self.session = session if session is not None else secrets.token_urlsafe(32)
        self.cookie = f"feedbax_studio_{endpoint.port}" if endpoint is not None else None
        self.tickets: dict[str, _Ticket] = {}
        self.use = use if use is not None else Use()
        self.ended = False

    def issue_ticket(self, destination: str | HomeWindow) -> str:
        now = time.monotonic()
        self.use.used()
        self.tickets = {token: ticket for token, ticket in self.tickets.items() if ticket.expires > now}
        if len(self.tickets) >= 32:
            del self.tickets[next(iter(self.tickets))]
        token = secrets.token_urlsafe(32)
        self.tickets[token] = _Ticket(now + 20, destination)
        return token

    def register_end_unused(self, working: Callable[[], bool]) -> None:
        """Serve ``end-unused`` on the control socket: end as unused, and refuse every later request, when no request is
        in flight, no issued ticket is unexpired, the idle period has run out and ``working`` (asked only then, on a
        thread) says no job needs this backend; otherwise answer the seconds to wait before asking again."""

        def idle_in() -> float:
            now = time.monotonic()
            unexchanged = max((ticket.expires - now for ticket in self.tickets.values()), default=0.0)
            return max(self.use.idle_in(), unexchanged)

        @self.app.post(_END_UNUSED, include_in_schema=False)
        async def end_unused() -> dict:
            if (wait := idle_in()) > 0:
                return {"ended": False, "idle_in": wait}
            if await run_in_threadpool(working):
                return {"ended": False, "idle_in": self.use.period}
            if (wait := idle_in()) > 0:
                return {"ended": False, "idle_in": wait}
            self.ended = True
            return {"ended": True}

    def register_ticket_route(
        self, is_stopping: Callable[[], bool],
        *, rebind_arrangement: Callable[[str, ProjectFolderLocation], None] | None = None,
        backends: Backends | None = None, locations: ProjectLocations | None = None,
        windows: ScriptedWindows | None = None, source: HostSource | None = None,
        outdated: Callable[[], bool] = lambda: False,
    ) -> None:
        """Serve tickets on the control socket. A backend issues its own and gives the ``source`` it loaded at start,
        which its ready state reports. The Service, with ``backends`` and its ``locations``, issues none: it locates the
        project and routes each ticket to a backend, the home backend for a window with no environment of its own. With
        ``windows``, a ticket that names its client holds a window. Each ticket first asks ``outdated``, on a thread,
        whether this process's code has changed, and is refused as stopping when it has."""

        async def admit(state: Callable[[], dict]) -> dict:
            """The ready ``state``, made only while no stop is deciding and the server is not stopping."""
            if windows is None:
                if is_stopping():
                    raise Refused(ServiceStopping())
                return state()
            async with windows.deciding:
                if is_stopping():
                    raise Refused(ServiceStopping())
                return state()

        def ready(destination: str | HomeWindow) -> Callable[[], dict]:
            assert self.endpoint is not None
            endpoint = {"origin": self.endpoint.origin, "generation": self.endpoint.generation} | (
                {"source": source} if source is not None else {}
            )
            return lambda: {"state": "ready", **endpoint, "ticket": self.issue_ticket(destination)}

        def located() -> ProjectLocations:
            return locations if locations is not None else self.app.state.project_folders.locations

        async def locate(request: _TicketRequest) -> tuple[ProjectFolderLocation, str | None] | HomeWindow:
            """The project folder the request names, with the name of the declaration it names, if any; or the home
            window it asks for."""
            if request.activity:
                return HomeWindow.ACTIVITY
            if request.project_folder is not None:
                return await run_in_threadpool(
                    located().folder, request.project_folder, request.folder_inode,
                ), None
            if request.project_file is not None:
                return await run_in_threadpool(
                    located().document, request.project_file, request.folder_inode,
                ), request.project_file.name
            if request.project_path is not None:
                if not request.project_path.is_absolute():
                    raise ProjectFolderInvalid("Name a project by an absolute path.")
                root, declaration = await run_in_threadpool(locate_text_project, request.project_path)
                return await run_in_threadpool(located().folder, root), declaration
            if request.project_id is not None:
                routed = backends.location(request.project_id) if backends is not None else None
                if routed is None:
                    return await run_in_threadpool(located().named, request.project_id), None
                return await run_in_threadpool(located().folder, routed.path, routed.inode), None
            return HomeWindow.START

        async def route(
            backends: Backends, destination: ProjectWindow | HomeWindow, window: _ScriptedWindow | None,
        ) -> AsyncIterator[dict]:
            """The states of the backend's ticket for ``destination``, then its ready state."""
            loop = asyncio.get_running_loop()

            def record_backend(root: Path | None) -> None:
                if window is not None:
                    window.backend = _Routed(root)

            states: asyncio.Queue[str | dict | Exception] = asyncio.Queue()

            async def open_backend() -> None:
                try:
                    routed = await run_in_threadpool(
                        backends.ticket, destination,
                        preparing=lambda: loop.call_soon_threadsafe(states.put_nowait, "preparing"),
                        starting=lambda: loop.call_soon_threadsafe(states.put_nowait, "starting"),
                        routed=record_backend,
                    )
                except Exception as error:
                    states.put_nowait(error)
                else:
                    states.put_nowait(routed)

            async with asyncio.TaskGroup() as group:
                group.create_task(open_backend())
                while isinstance(routed := await states.get(), str):
                    yield {"state": routed}
            if isinstance(routed, Exception):
                raise routed
            yield await admit(lambda: routed)

        async def open_project(request: _TicketRequest, window: _ScriptedWindow | None) -> AsyncIterator[dict]:
            if is_stopping() or await run_in_threadpool(outdated):
                raise Refused(ServiceStopping())
            target = await locate(request)
            if isinstance(target, HomeWindow):
                if backends is not None:
                    async for state in route(backends, target, window):
                        yield state
                else:
                    yield await admit(ready(target))
                return

            location, declaration = target
            path = await run_in_threadpool(location.verify_declaration, expected=declaration)
            project_id = location.project_id
            identified = {
                "project": {"id": project_id, "title": path.name.removesuffix(PROJECT_DECLARATION_SUFFIX)},
                "folder": {"path": str(location.path), "inode": location.inode},
            }
            yield {"state": "opening", **identified}
            if backends is not None:
                async for state in route(backends, ProjectWindow(location, path.name), window):
                    yield state
                return

            yield {"state": "starting"}
            await run_in_threadpool(self.app.state.project_folders.open_native_selection, location, declaration=path.name)
            if is_stopping():
                raise Refused(ServiceStopping())
            if rebind_arrangement is not None and location.path.parent == located().root:
                await run_in_threadpool(rebind_arrangement, project_id, location)
            yield await admit(lambda: ready(project_id)() | identified | {"declaration": str(path)})

        async def states(request: _TicketRequest, window: _ScriptedWindow | None = None) -> AsyncGenerator[dict]:
            try:
                async for state in open_project(request, window):
                    yield state
                return
            except Refused as error:
                refusal = error if all(item.code in TICKET_CODES for item in error.refusals) else Refused(ProjectFolderGone())
            except (OSError, ValueError) as error:
                _LOG.info("Could not open Studio project: %s", error)
                refusal = Refused(ProjectInvalid(detail=str(error)))
            yield ticket_state(refusal)

        @self.app.post(CONTROL_ROUTE + "/ticket")
        async def ticket(request: _TicketRequest) -> Response:
            if request.client is not None and windows is None:
                raise Refused(NoScriptedWindows())
            if sum((
                request.project_folder is not None, request.project_file is not None, request.project_path is not None,
                request.project_id is not None, request.activity,
            )) > 1 or (
                request.folder_inode is not None
                and request.project_folder is None and request.project_file is None
            ):
                raise Refused(TicketNeedsOneChoice())

            if request.client is not None and windows is not None:
                window = _ScriptedWindow(request.client)
                return _HeldTicket(windows, window, _repeated(states(request, window)))

            async def lines() -> AsyncIterator[bytes]:
                async for state in _repeated(states(request)):
                    yield _line(state)

            return StreamingResponse(lines(), media_type="application/x-ndjson")

        @self.app.post(CONTROL_ROUTE + "/represented-project", include_in_schema=False)
        async def represented_project(request: _RepresentedProject):
            if is_stopping():
                raise Refused(WindowMustReconnect())
            if backends is not None:
                return await run_in_threadpool(backends.represented, request.generation, request.model_dump(mode="json"))
            assert self.endpoint is not None
            if request.generation != self.endpoint.generation:
                raise Refused(WindowMustReconnect())
            try:
                path = await run_in_threadpool(
                    located().represented_declaration, request.project_id, request.folder_inode,
                )
            except (OSError, ValueError, Refused):
                return {"declaration": None}
            return {"declaration": str(path)}

    async def __call__(self, scope, receive, send) -> None:
        """Route the request; log one that took over a second to answer: its time to the start of the answer and to
        its last content, and how many of the threads that run handlers were busy when it arrived. Each request but
        ``end-unused`` holds ``use`` while it lasts."""
        if scope["type"] == "lifespan" or scope["path"] == _END_UNUSED:
            await self._route(scope, receive, send)
            return
        if self.ended:
            await self._refuse_ended(scope, receive, send)
            return
        with self.use.held():
            if scope["type"] != "http":
                await self._route(scope, receive, send)
                return
            await self._timed(scope, receive, send)

    async def _timed(self, scope, receive, send) -> None:
        threads = anyio.to_thread.current_default_thread_limiter()
        busy = threads.borrowed_tokens
        arrived = perf_counter()
        started: float | None = None
        content: float | None = None
        events = False

        async def timed_send(message) -> None:
            nonlocal started, content, events
            if message["type"] == "http.response.start":
                started = perf_counter()
                events = (b"content-type", b"text/event-stream") in (
                    (key.lower(), value.split(b";")[0]) for key, value in message["headers"]
                )
            elif message.get("body"):
                content = perf_counter()
            await send(message)

        try:
            await self._route(scope, receive, timed_send)
        finally:
            answered = (content if content is not None else perf_counter()) - arrived
            if answered > _SLOW_SECONDS and not events:
                _LOG.info(
                    "Slow request %s %s: answered in %.2f s, started after %s, %d of %d handler threads busy on arrival.",
                    scope["method"], scope["path"], answered,
                    f"{started - arrived:.2f} s" if started is not None else "never",
                    busy, threads.total_tokens,
                )

    async def _route(self, scope, receive, send) -> None:
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return

        connection = HTTPConnection(scope)
        host = connection.headers.get("host")
        origin = connection.headers.get("origin")
        path = scope["path"]
        server = scope["server"]
        is_browser = self.endpoint is not None and server == ("127.0.0.1", self.endpoint.port)
        is_private = server is None or server[1] is None
        if is_private and host == "localhost" and origin is None:
            if scope["type"] == "http" and path.startswith(f"{CONTROL_ROUTE}/"):
                await self.app(scope, receive, send)
                return
        if not is_browser or host != self.host or origin not in (None, self.endpoint.origin):
            await self._deny(scope, receive, send)
            return
        assert self.endpoint is not None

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
            if isinstance(ticket.destination, HomeWindow):
                response.headers[_HEADERS[ticket.destination]] = "1"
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
        assert self.cookie is not None
        cookie = connection.cookies.get(self.cookie, "")
        return cookie.isascii() and hmac.compare_digest(cookie, self.session)

    @staticmethod
    async def _refuse_ended(scope, receive, send) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1013})
        else:
            await refused_response(Refused(WindowMustReconnect()), headers=_BROWSER_HEADERS)(scope, receive, send)

    @staticmethod
    async def _deny(scope, receive, send) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        else:
            await refused_response(Refused(DesktopUnauthorised()), headers=_BROWSER_HEADERS)(scope, receive, send)
