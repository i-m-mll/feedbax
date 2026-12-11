"""The compile session serves the narrowest waiting demand first."""

from collections.abc import Callable
from threading import Event, Thread

from feedbax.planner.compile_session import CompileSession, StepAt
from tests.support.hang import HANG_SECONDS
from tests.support.host import wait_until

STEPS: tuple[StepAt, ...] = tuple(("", name) for name in "abcd")


class _Group:
    computed = 1


class _Work:
    external_reads: dict = {}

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
        self.runs: dict[StepAt, None] = {}
        self.trial_preparations: dict = {}
        self.work = _Work({})
        self._started, self._release, self._compiled = started, release, compiled

    def prepare(self) -> None:
        pass

    def order(self) -> tuple[StepAt, ...]:
        return STEPS

    def snapshot(self, definition: Callable) -> _Plan:
        return _Plan(tuple(self.runs))

    def step(self, variant: str, step: str, _inputs: tuple) -> None:
        if not self._compiled:
            self._started.set()
            assert self._release.wait(timeout=HANG_SECONDS)
        self._compiled.append((variant, step))
        self.runs[(variant, step)] = None
        self.work.groups[(variant, step)] = _Group()


def test_a_one_step_demand_is_served_before_a_wider_one_that_arrived_first() -> None:
    started, release, compiled = Event(), Event(), []
    session = CompileSession(lambda: _StubCompiler(started, release, compiled), background=False)
    everything = Thread(target=session.plan)
    asked = Thread(target=session.plan, args=([STEPS[3]],))
    everything.start()
    assert started.wait(timeout=HANG_SECONDS)
    asked.start()
    wait_until(lambda: len(session._state.demands) == 2)
    release.set()
    everything.join(timeout=HANG_SECONDS)
    asked.join(timeout=HANG_SECONDS)
    session.close()
    assert compiled == [STEPS[0], STEPS[3], STEPS[1], STEPS[2]]
