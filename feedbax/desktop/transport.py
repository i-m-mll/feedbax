"""The Service's control-socket router, and a backend's same-origin browser transport bridged through its private
control socket."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
import hmac
import json
import logging
import secrets
import time
from time import perf_counter, process_time, thread_time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Coroutine, Generator
from contextlib import aclosing
from functools import wraps
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anyio.to_thread
from pydantic import Field
from starlette.concurrency import run_in_threadpool
from starlette.requests import HTTPConnection
from starlette.responses import HTMLResponse, Response, StreamingResponse

from feedbax.contracts.base import StrictModel
from feedbax.contracts.project_io import PROJECT_DECLARATION_SUFFIX, locate_text_project
from feedbax.desktop.backend_operations import Unused, operations
from feedbax.desktop.backends import HomeWindow, ProjectWindow
from feedbax.desktop.last_use import UsedProject
from feedbax.contracts.service import (
    TICKET_CODES, OpenedProject, ProjectFolder, ProjectTicketReady, RepresentedDeclaration, RepresentedProject,
    TicketOpening, TicketReady,
)
from feedbax.desktop.control import STREAM_REPEAT_SECONDS, Endpoint, ticket_state
from feedbax.phases import Request, by_request, requested, waited
from feedbax.process_state import Use
from feedbax.process_usage import process_usage
from feedbax.project_location import ProjectFolderInvalid, ProjectFolderLocation, ProjectLocations
from feedbax.contracts.refusal import (
    DesktopUnauthorised, NoScriptedWindows, ProjectInvalid, Refused, ServiceStopping,
    TicketNeedsOneChoice, WindowMustReconnect,
)
from feedbax.web.boundary import CLIENT_GONE, refused_response
from feedbax.web.operation_routes import mount
from feedbax.web.operations import CONTROL_ROOT

if TYPE_CHECKING:
    from feedbax.desktop.backends import Backends
    from feedbax.contracts.service import HostSource

_LOG = logging.getLogger("uvicorn.error")
_SLOW_SECONDS = 1.0
"""How long a request may take to answer before its timing is logged."""
_CONNECT = CONTROL_ROOT + "/connect"
_EXCHANGE = CONTROL_ROOT + "/exchange"
_END_UNUSED = operations["endUnused"].path
_TICKET = CONTROL_ROOT + "/ticket"
READ_AGAIN = CONTROL_ROOT + "/read-again"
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


_HEADERS = {HomeWindow.START: "x-feedbax-start", HomeWindow.ACTIVITY: "x-feedbax-activity"}
"""The header an exchange answers a home window's ticket with."""


@dataclass(frozen=True)
class _Ticket:
    expires: float
    destination: str | HomeWindow


def _checked(request: _TicketRequest, windows: ScriptedWindows | None) -> None:
    """Refuse a ticket request that names more than one thing to open, or names a client where no window is held."""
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


async def _locate(
    request: _TicketRequest, located: Callable[[], ProjectLocations],
    opened: Callable[[str], ProjectFolderLocation | None],
) -> tuple[ProjectFolderLocation, str | None] | HomeWindow:
    """The project folder the request names, with the name of the declaration it names, if any; or the home window it
    asks for. ``opened`` gives the folder of a project id that a running backend has open."""
    if request.activity:
        return HomeWindow.ACTIVITY
    if (request.project_folder, request.project_file, request.project_path, request.project_id) == (None,) * 4:
        return HomeWindow.START
    locations = located()
    if request.project_folder is not None:
        return await run_in_threadpool(locations.folder, request.project_folder, request.folder_inode), None
    if request.project_file is not None:
        return await run_in_threadpool(
            locations.document, request.project_file, request.folder_inode,
        ), request.project_file.name
    if request.project_path is not None:
        if not request.project_path.is_absolute():
            raise ProjectFolderInvalid("Name a project by an absolute path.")
        root, declaration = await run_in_threadpool(locate_text_project, request.project_path)
        return await run_in_threadpool(locations.folder, root), declaration
    if request.project_id is not None:
        routed = opened(request.project_id)
        if routed is None:
            return await run_in_threadpool(locations.named, request.project_id), None
        return await run_in_threadpool(locations.folder, routed.path, routed.inode), None
    raise AssertionError("a ticket request names one thing to open")


async def _opened(location: ProjectFolderLocation, declaration: str | None) -> tuple[Path, TicketOpening]:
    """The declaration of the project at ``location``, checked, and the state that identifies the project."""
    path = await run_in_threadpool(location.verify_declaration, expected=declaration)
    return path, TicketOpening(
        project=OpenedProject(id=location.project_id, title=path.name.removesuffix(PROJECT_DECLARATION_SUFFIX)),
        folder=ProjectFolder(path=location.path, inode=location.inode),
    )


async def _refused_last(states: AsyncIterator[dict]) -> AsyncGenerator[dict]:
    """``states``, ending with a ``refused`` line in place of a refusal or an unreadable project."""
    try:
        async for state in states:
            yield state
        return
    except Refused as error:
        refusal = error
        if (code := error.refusals[0].code) not in TICKET_CODES:
            _LOG.info("Studio refused to open a project: %s", code)
    except (OSError, ValueError) as error:
        _LOG.info("Could not open Studio project: %s", error)
        refusal = Refused(ProjectInvalid(detail=str(error)))
    yield ticket_state(refusal)


def _streamed(states: AsyncGenerator[dict]) -> Response:
    async def lines() -> AsyncIterator[bytes]:
        async for state in _repeated(states):
            yield _line(state)

    return StreamingResponse(lines(), media_type="application/x-ndjson")


def _handlers_timed() -> None:
    """Have each function given to a handler thread add to its request its CPU, its wait for that thread, and the wait
    for the event loop to take its result.

    FastAPI and Starlette run every synchronous handler, dependency, encoding and streamed body through
    `anyio.to_thread.run_sync`, and offer no hook there, so this replaces it, once in a process."""
    if hasattr(run_sync := anyio.to_thread.run_sync, "timed"):
        return

    @wraps(run_sync)
    async def timed(function, *args, **kwargs):
        ended: float | None = None

        def run(*given):
            nonlocal ended
            try:
                return function(*given)
            finally:
                ended = perf_counter()

        try:
            return await run_sync(by_request(run), *args, **kwargs)
        finally:
            if ended is not None:
                waited("the event loop", ended)

    setattr(timed, "timed", True)
    anyio.to_thread.run_sync = timed


class _OnLoop:
    """Awaits ``work``, and adds to ``request`` the CPU of the event loop's thread while it runs."""

    def __init__(self, work: Coroutine[Any, Any, None], request: Request) -> None:
        self._work = work
        self._request = request

    def __await__(self) -> Generator[Any, Any, None]:
        advance: Callable[[Any], Any] = self._work.send
        given: Any = None
        while True:
            started = thread_time()
            try:
                awaited = advance(given)
            except StopIteration:
                return
            finally:
                self._request.used(thread_time() - started)
            try:
                given = yield awaited
                advance = self._work.send
            except BaseException as error:  # noqa: BLE001  A cancellation is the work's to handle.
                given = error
                advance = self._work.throw


class _ProcessUsed:
    """What the whole process has used since this was made."""

    def __init__(self) -> None:
        self._cpu, self._core = self._read()

    @staticmethod
    def _read() -> tuple[float, float | None]:
        return process_time(), process_usage().waited_for_core if sys.platform == "darwin" else None

    def __str__(self) -> str:
        cpu, core = self._read()
        waited = f" and waited for a core {max(0.0, core - self._core):.2f} s" if core is not None and self._core is not None else ""
        return f"{cpu - self._cpu:.2f} s of CPU{waited}"


class _Transport:
    """What the Service's router and a backend's transport share: ``use`` counts each request in flight as a hold, and
    a request that takes over a second to answer is logged: its time to the start of the answer and to its last
    content; the CPU of its own handler and what that waited for; and what the whole process used meanwhile, which other
    requests and the compile share. Time that is neither the handler's CPU nor a named wait is ``what is not known``:
    where the process's CPU is about the whole time, most of it is the interpreter lock."""

    def __init__(self, app, use: Use | None) -> None:
        _handlers_timed()
        self.app = app
        self.use = use if use is not None else Use()

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return
        with self.use.held():
            if scope["type"] != "http":
                await self._route(scope, receive, send)
                return
            await self._timed(scope, receive, send)

    async def _route(self, scope, receive, send) -> None:
        raise NotImplementedError

    async def _timed(self, scope, receive, send) -> None:
        threads = anyio.to_thread.current_default_thread_limiter()
        busy = threads.borrowed_tokens
        process = _ProcessUsed()
        arrived = perf_counter()
        started: float | None = None
        content: float | None = None
        unheard = False

        async def timed_send(message) -> None:
            nonlocal started, content, unheard
            if message["type"] == "http.response.start":
                started = perf_counter()
                unheard = message["status"] == CLIENT_GONE or (b"content-type", b"text/event-stream") in (
                    (key.lower(), value.split(b";")[0]) for key, value in message["headers"]
                )
            elif message.get("body"):
                content = perf_counter()
            await send(message)

        with requested() as request:
            try:
                await _OnLoop(self._route(scope, receive, timed_send), request)
            finally:
                answered = (content if content is not None else perf_counter()) - arrived
                if answered > _SLOW_SECONDS and not unheard:
                    unknown = max(0.0, answered - request.cpu - sum(request.waited.values()))
                    waits = [
                        *sorted((wait for wait in request.waited.items() if wait[1] >= 0.01), key=lambda wait: -wait[1]),
                        ("what is not known", unknown),
                    ]
                    _LOG.info(
                        "Slow request %s %s: answered in %.2f s; the answer began after %s; its handler used %.2f s of CPU "
                        "and waited for %s; meanwhile the whole process used %s; "
                        "%d of %d handler threads busy on arrival.",
                        scope["method"], scope["path"], answered,
                        f"{started - arrived:.2f} s" if started is not None else "never",
                        request.cpu, ", ".join(f"{what} {seconds:.2f} s" for what, seconds in waits), process,
                        busy, threads.total_tokens,
                    )

    @staticmethod
    def _private(scope) -> bool:
        """Whether the request came on the control socket, from a local client that is not a page."""
        server = scope["server"]
        headers = HTTPConnection(scope).headers
        return (
            (server is None or server[1] is None) and headers.get("host") == "localhost"
            and headers.get("origin") is None and scope["type"] == "http"
            and scope["path"].startswith(f"{CONTROL_ROOT}/")
        )


class ControlRouter(_Transport):
    """The Service's transport: its control socket only. It issues no ticket and serves no page: it locates the project a
    ticket asks for and routes the ticket to the backend that serves it, the home backend for a window with no
    environment of its own."""

    def __init__(self, app, *, use: Use | None = None) -> None:
        super().__init__(app, use)

    def register_ticket_route(
        self, is_stopping: Callable[[], bool], *, backends: Backends, locations: ProjectLocations,
        windows: ScriptedWindows | None = None, outdated: Callable[[], bool] = lambda: False,
    ) -> None:
        """Serve tickets by routing each to a backend. With ``windows``, a ticket that names
        its client holds a window, and no ticket becomes ready while a stop decides. Each ticket first asks
        ``outdated``, on a thread, whether this process's code has changed, and is refused as stopping when it has."""

        async def admit(ready: dict) -> dict:
            """``ready``, given only while no stop is deciding and the Service is not stopping."""
            if windows is None:
                if is_stopping():
                    raise Refused(ServiceStopping())
                return ready
            async with windows.deciding:
                if is_stopping():
                    raise Refused(ServiceStopping())
                return ready

        async def route(destination: ProjectWindow | HomeWindow, window: _ScriptedWindow | None) -> AsyncIterator[dict]:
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
            yield await admit(routed)

        async def open_project(request: _TicketRequest, window: _ScriptedWindow | None) -> AsyncIterator[dict]:
            if is_stopping() or await run_in_threadpool(outdated):
                raise Refused(ServiceStopping())
            target = await _locate(request, lambda: locations, lambda project_id: backends.location(project_id))
            if isinstance(target, HomeWindow):
                async for state in route(target, window):
                    yield state
                return
            location, declaration = target
            path, opening = await _opened(location, declaration)
            yield opening.model_dump(mode="json")
            async for state in route(ProjectWindow(location, path.name), window):
                yield state

        @self.app.post(CONTROL_ROOT + "/ticket")
        async def ticket(request: _TicketRequest) -> Response:
            _checked(request, windows)
            if request.client is not None and windows is not None:
                window = _ScriptedWindow(request.client)
                return _HeldTicket(windows, window, _repeated(_refused_last(open_project(request, window))))
            return _streamed(_refused_last(open_project(request, None)))

    async def _route(self, scope, receive, send) -> None:
        if self._private(scope):
            await self.app(scope, receive, send)
        else:
            await _deny(scope, receive, send)


class DesktopTransport(_Transport):
    """A backend's transport: its windows at ``endpoint``, and the Service's calls on its control socket. Each ticket
    it issues is also a use; once it has ended as unused it refuses every request. The Service's read of a project after
    an update is no one's use: a backend that has served nothing else has no idle period to wait out."""

    def __init__(self, app, endpoint: Endpoint, *, session: str | None = None, use: Use | None = None) -> None:
        super().__init__(app, use)
        self.endpoint = endpoint
        self.host = f"127.0.0.1:{endpoint.port}"
        self.session = session if session is not None else secrets.token_urlsafe(32)
        self.cookie = f"feedbax_studio_{endpoint.port}"
        self.tickets: dict[str, _Ticket] = {}
        self.ended = False
        self.asked = 0
        """How many tickets were issued and other requests came, but for the Service's questions and its reads after an
        update."""
        app.state.desktop = self
        mount(app, operations)

    def spend_ticket(self, token: str) -> None:
        """Take back the ticket with which the Service opened a project for its read."""
        self.tickets.pop(token, None)
        self.asked -= 1

    def issue_ticket(self, destination: str | HomeWindow) -> str:
        now = time.monotonic()
        self.use.used()
        self.asked += 1
        self.tickets = {token: ticket for token, ticket in self.tickets.items() if ticket.expires > now}
        if len(self.tickets) >= 32:
            del self.tickets[next(iter(self.tickets))]
        token = secrets.token_urlsafe(32)
        self.tickets[token] = _Ticket(now + 20, destination)
        return token

    def register_end_unused(
        self, working: Callable[[], bool], used: Callable[[], list[UsedProject]] = list,
    ) -> None:
        """Answer ``endUnused``: end as unused, and refuse every later request, when no request is in flight, no issued
        ticket is unexpired, the idle period has run out and ``working`` (asked only then, on a thread) says no job needs
        this backend; otherwise answer the seconds to wait before asking again. Each answer gives the projects ``used``
        and when."""
        self._working = working
        self._used = used

    def _idle_in(self) -> float:
        now = time.monotonic()
        unexchanged = max((ticket.expires - now for ticket in tuple(self.tickets.values())), default=0.0)
        return max(self.use.idle_in() if self.asked or self.use.in_use else 0.0, unexchanged)

    def end_unused(self) -> Unused:
        """Called on a handler thread, which does the slow part: whether a job needs the backend, and the projects
        used. The decision is made by one callback on the event loop, which reads whether anything uses the backend
        and sets ``ended`` with no request starting between the two."""
        needed = self._idle_in() <= 0 and self._working()
        projects = self._used()
        decided: Future[Unused] = Future()

        def decide() -> None:
            try:
                wait = self.use.period if needed else self._idle_in()
                self.ended = wait <= 0
                decided.set_result(Unused(ended=self.ended, idle_in=max(wait, 0), projects=projects))
            except BaseException as error:
                decided.set_exception(error)

        self._loop.call_soon_threadsafe(decide)
        return decided.result()

    def represented(self, request: RepresentedProject) -> RepresentedDeclaration:
        """The declaration the title bar of the window ``request`` names represents."""
        if self._stopping() or request.generation != self.endpoint.generation:
            raise Refused(WindowMustReconnect())
        try:
            path = self.app.state.project_folders.locations.represented_declaration(
                request.project_id, request.folder_inode,
            )
        except (OSError, ValueError, Refused):
            return RepresentedDeclaration(declaration=None)
        return RepresentedDeclaration(declaration=path)

    def register_ticket_route(
        self, is_stopping: Callable[[], bool],
        *, rebind_arrangement: Callable[[str, ProjectFolderLocation], None] | None = None,
        source: HostSource | None = None,
    ) -> None:
        """Issue tickets for this backend's windows on the control socket, giving the ``source`` it loaded at start,
        which its ready state reports. ``is_stopping`` is also what ``representedDeclaration`` asks."""
        self._stopping = is_stopping

        def ready(destination: str | HomeWindow) -> TicketReady:
            if is_stopping():
                raise Refused(ServiceStopping())
            return TicketReady(
                origin=self.endpoint.origin, generation=self.endpoint.generation,
                ticket=self.issue_ticket(destination), source=source,
            )

        def locations() -> ProjectLocations:
            return self.app.state.project_folders.locations

        async def open_project(request: _TicketRequest) -> AsyncIterator[dict]:
            if is_stopping():
                raise Refused(ServiceStopping())
            target = await _locate(request, locations, lambda project_id: None)
            if isinstance(target, HomeWindow):
                yield ready(target).model_dump(mode="json")
                return
            location, declaration = target
            path, opening = await _opened(location, declaration)
            yield opening.model_dump(mode="json")
            yield {"state": "starting"}
            await run_in_threadpool(self.app.state.project_folders.open_native_selection, location, declaration=path.name)
            if rebind_arrangement is not None and location.path.parent == locations().root:
                await run_in_threadpool(rebind_arrangement, location.project_id, location)
            connection = ready(location.project_id)
            yield ProjectTicketReady(
                **connection.model_dump(exclude={"state"}), project=opening.project, folder=opening.folder,
                declaration=path,
            ).model_dump(mode="json")

        @self.app.post(CONTROL_ROOT + "/ticket")
        async def ticket(request: _TicketRequest) -> Response:
            _checked(request, None)
            return _streamed(_refused_last(open_project(request)))

    async def __call__(self, scope, receive, send) -> None:
        """Route the request; ``endUnused`` holds no use, and every other is refused once the backend has ended. The
        Service's read after an update holds its own."""
        if scope["type"] != "lifespan" and scope["path"] == _END_UNUSED:
            self._loop = asyncio.get_running_loop()
            await self._route(scope, receive, send)
            return
        if scope["type"] != "lifespan" and self.ended:
            await _refuse_ended(scope, receive, send)
            return
        if scope["type"] != "lifespan":
            if scope["path"] == READ_AGAIN:
                await self._route(scope, receive, send)
                return
            if scope["path"] != _TICKET:
                self.asked += 1
        await super().__call__(scope, receive, send)

    async def _route(self, scope, receive, send) -> None:
        if self._private(scope):
            await self.app(scope, receive, send)
            return
        connection = HTTPConnection(scope)
        host = connection.headers.get("host")
        origin = connection.headers.get("origin")
        path = scope["path"]
        if scope["server"] != ("127.0.0.1", self.endpoint.port) or host != self.host or origin not in (
            None, self.endpoint.origin,
        ):
            await _deny(scope, receive, send)
            return

        if scope["type"] == "websocket":
            if origin == self.endpoint.origin and self._authenticated(connection):
                await self.app(scope, receive, send)
            else:
                await _deny(scope, receive, send)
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
                await _deny(scope, receive, send)
                return
            response = Response(status_code=204, headers=_BROWSER_HEADERS)
            if isinstance(ticket.destination, HomeWindow):
                response.headers[_HEADERS[ticket.destination]] = "1"
            else:
                response.headers["x-feedbax-project"] = ticket.destination
            response.set_cookie(self.cookie, self.session, httponly=True, samesite="strict")
        elif (
            path.startswith(f"{CONTROL_ROOT}/")
            or not self._authenticated(connection)
            or (method not in ("GET", "HEAD", "OPTIONS") and origin != self.endpoint.origin)
        ):
            await _deny(scope, receive, send)
            return
        else:
            async def browser_send(message) -> None:
                """Give a response the browser's headers; one Studio draws in a frame of its own asks for SAMEORIGIN."""
                if message["type"] == "http.response.start":
                    fixed = dict(_BROWSER_HEADERS)
                    if (b"x-frame-options", b"SAMEORIGIN") in message["headers"]:
                        fixed["x-frame-options"] = "SAMEORIGIN"
                    headers = [(key, value) for key, value in message["headers"]
                               if key.decode("ascii") not in fixed]
                    headers.extend((key.encode(), value.encode()) for key, value in fixed.items())
                    message = {**message, "headers": headers}
                await send(message)

            await self.app(scope, receive, browser_send)
            return
        await response(scope, receive, send)

    def _authenticated(self, connection: HTTPConnection) -> bool:
        cookie = connection.cookies.get(self.cookie, "")
        return cookie.isascii() and hmac.compare_digest(cookie, self.session)


async def _refuse_ended(scope, receive, send) -> None:
    if scope["type"] == "websocket":
        await send({"type": "websocket.close", "code": 1013})
    else:
        await refused_response(Refused(WindowMustReconnect()), headers=_BROWSER_HEADERS)(scope, receive, send)


async def _deny(scope, receive, send) -> None:
    if scope["type"] == "websocket":
        await send({"type": "websocket.close", "code": 1008})
    else:
        await refused_response(Refused(DesktopUnauthorised()), headers=_BROWSER_HEADERS)(scope, receive, send)
