"""The compile session serves the narrowest waiting demand first."""

from collections.abc import Callable
from threading import Event, Thread

from feedbax.planner.compile_session import CompileSession, StepAt, answering, wait_for_quiet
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
