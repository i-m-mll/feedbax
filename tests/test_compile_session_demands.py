"""The order of work: the compile session serves the narrowest waiting demand first, and a read that waits holds up no
other and ends if its client has gone."""

import asyncio
from collections.abc import Callable
from threading import Event, Lock, Thread

from fastapi import APIRouter, FastAPI

from feedbax.keeping import READS_AT_ONCE
from feedbax.phases import taken, waiting
from feedbax.planner.compile_session import CompileSession, StepAt, answering, wait_for_quiet
from feedbax.web.boundary import CLIENT_GONE
from feedbax.web.reads import StudioRoute, read
from tests.support.asgi_client import Asked, until
from tests.support.hang import HANG_SECONDS
from tests.support.host import wait_until

STEPS: tuple[StepAt, ...] = tuple(("", name) for name in "abcd")


class _Group:
    computed = 1


class _Work:
    def __init__(self, groups: dict[StepAt, _Group]) -> None:
        self.groups = groups

    def copy(self) -> "_Work":
        return _Work(dict(self.groups))


class _Part:
    diagnostics = ()


class _Plan:
    def __init__(self, steps: tuple[StepAt, ...]) -> None:
        self.parts = dict.fromkeys(steps, _Part())


class _StubCompiler:
    """Compiles each step alone; the first blocks until released, so demands queue behind it."""

    def __init__(self, started: Event, release: Event, compiled: list[StepAt]) -> None:
        self.parts: dict[StepAt, _Part] = {}
        self.trial_preparations: dict = {}
        self.work = _Work({})
        self._started, self._release, self._compiled = started, release, compiled

    def prepare(self) -> None:
        pass

    def order(self) -> tuple[StepAt, ...]:
        return STEPS

    def snapshot(self, definition: Callable) -> _Plan:
        return _Plan(tuple(self.parts))

    def step(self, variant: str, step: str, _inputs: tuple) -> None:
        if not self._compiled:
            self._started.set()
            assert self._release.wait(timeout=HANG_SECONDS)
        self._compiled.append((variant, step))
        self.parts[(variant, step)] = _Part()
        self.work.groups[(variant, step)] = _Group()


def test_a_one_step_demand_is_served_before_a_wider_one_that_arrived_first() -> None:
    started, release, compiled = Event(), Event(), []
    session = CompileSession(background=False)
    state = session.open(lambda: _StubCompiler(started, release, compiled))
    everything = Thread(target=state.plan)
    asked = Thread(target=state.plan, args=([STEPS[3]],))
    everything.start()
    assert started.wait(timeout=HANG_SECONDS)
    asked.start()
    wait_until(lambda: len(state.demands) == 2)
    release.set()
    everything.join(timeout=HANG_SECONDS)
    asked.join(timeout=HANG_SECONDS)
    session.close()
    assert compiled == [STEPS[0], STEPS[3], STEPS[1], STEPS[2]]


def test_a_read_nobody_asked_for_waits_for_every_request_and_for_each_compile_a_window_shows() -> None:
    """Caught: the read after an update takes a step while a command is answered, or between the steps of another
    project that an open window waits to see."""
    started, release, compiled = Event(), Event(), []
    session = CompileSession()
    seen: list[int] = []

    def read() -> None:
        wait_for_quiet(lambda: False)
        seen.append(len(compiled))

    with answering():
        session.open(lambda: _StubCompiler(started, release, compiled)).progress()
        reading = Thread(target=read)
        reading.start()
    assert started.wait(timeout=HANG_SECONDS)
    release.set()
    reading.join(timeout=HANG_SECONDS)
    session.close()
    assert seen == [len(STEPS)]


def test_a_session_begun_by_a_read_nobody_asked_for_goes_on_alone_once_something_asks() -> None:
    """Caught: a window that opens the project during the read after an update sees only the steps that read reached."""
    started, release, compiled = Event(), Event(), []
    release.set()
    session = CompileSession(background=False)
    session.open(lambda: _StubCompiler(started, release, compiled)).plan([STEPS[0]])
    assert compiled == [STEPS[0]]
    session.ask()
    wait_for_quiet(lambda: False)
    session.close()
    assert compiled == list(STEPS)


def _reads_app() -> tuple[FastAPI, APIRouter]:
    return FastAPI(), APIRouter(route_class=StudioRoute)


def test_a_read_waiting_for_a_compile_holds_no_permit_and_one_whose_client_goes_withdraws_what_it_asked() -> None:
    """Caught: reads that wait for a compile keep every other read from starting; a step that only a window which has
    moved on asked for compiles before one that a window shows; or a handler goes on for a client that has gone."""
    started, release, compiled, finished = Event(), Event(), [], []
    session = CompileSession(background=False)
    state = session.open(lambda: _StubCompiler(started, release, compiled))
    app, router = _reads_app()

    @router.get("/step/{name}")
    @read
    def step(name: str) -> None:
        state.plan([("", name)])
        finished.append(name)

    @router.get("/quick")
    @read
    def quick() -> None: ...

    app.include_router(router)

    async def ask() -> None:
        first = Asked(app, "/step/a")
        await until(started.is_set)
        gone, *shown = (Asked(app, f"/step/{name}") for name in ("b", *("d" for _ in range(READS_AT_ONCE))))
        await until(lambda: len(state.demands) == READS_AT_ONCE + 2)
        assert await Asked(app, "/quick").ended() == 200
        gone.leave()
        assert await gone.ended() == CLIENT_GONE
        release.set()
        assert [await each.ended() for each in (first, *shown)] == [200] * (READS_AT_ONCE + 1)

    try:
        asyncio.run(ask())
    finally:
        release.set()
        session.close()
    assert compiled == [STEPS[0], STEPS[3]]
    assert sorted(finished) == ["a", *("d" for _ in range(READS_AT_ONCE))]


def test_a_read_that_ends_a_wait_holding_a_lock_goes_on_though_the_reads_with_permits_wait_for_the_lock() -> None:
    """Caught: a read that has waited must wait for a permit again, while every permit is held by a read that waits for
    a lock of its, so no read of the backend ever answers again."""
    held, inside, go_on, arrived = Lock(), Event(), Event(), []
    app, router = _reads_app()

    @router.get("/holds")
    @read
    def holds() -> None:
        with held:
            with waiting("the Host"):
                inside.set()
                assert go_on.wait(HANG_SECONDS)

    @router.get("/needs")
    @read
    def needs() -> None:
        arrived.append(None)
        with held:
            pass

    app.include_router(router)

    async def ask() -> None:
        reads = [Asked(app, "/holds")]
        await until(inside.is_set)
        reads += [Asked(app, "/needs") for _ in range(READS_AT_ONCE + 1)]
        await until(lambda: len(arrived) == READS_AT_ONCE)
        go_on.set()
        async with asyncio.timeout(HANG_SECONDS):
            assert [await each.ended() for each in reads] == [200] * len(reads)

    asyncio.run(ask())


def test_a_read_whose_client_goes_while_it_waits_for_a_lock_leaves_the_lock_free() -> None:
    """Caught: a read dropped as it takes a lock keeps it, and every later read of the project waits for good."""
    lock, entered = Lock(), []
    app, router = _reads_app()

    @router.get("/locked")
    @read
    def locked() -> None:
        entered.append(None)
        with taken(lock, "a compile"):
            entered.append("inside")

    app.include_router(router)

    async def ask() -> None:
        with lock:
            gone = Asked(app, "/locked")
            await until(lambda: entered)
            gone.leave()
            await until(lambda: gone.heard)
        assert await gone.ended() == CLIENT_GONE

    asyncio.run(ask())
    assert entered == [None] and not lock.locked()
