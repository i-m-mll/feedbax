"""A project revision's compile, kept open: a step that a request waits for compiles before the rest.

One thread compiles a session's steps, one top-level step at a time under the session's lock. A request names the steps
it needs and waits for them and the steps they read, and for no other; with nothing waiting, the thread compiles the
remaining steps in the compiler's order until the session is cancelled, starting each only while the process answers
no request (`answering`): a step nothing waits for would otherwise slow every request for its whole length. Closing the session stops the thread between
steps and waits for it to end. After each top-level step the thread publishes
the plan compiled so far, and tells its listener which steps that step completed.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from itertools import count
from threading import Condition, Lock, RLock, Thread
from weakref import WeakSet

from feedbax.planner.collection import collect_less_often
from feedbax.planner.project_plan import (
    ProjectDiagnostic, ProjectPlan, RunKey, SelectedRunDefinition, _Compiler, _PlanWork,
)

_numbers = count(1)

type StepAt = tuple[str, str]
"""A step of one variant: ``(variant, step)``."""


@dataclass(frozen=True)
class CompiledSteps:
    """What one top-level step completed: the steps, in the order they completed, and the plan once they had."""

    session: int
    """The session's `CompileSession.number`."""
    steps: tuple[StepAt, ...]
    plan: ProjectPlan
    diagnostics: Mapping[StepAt, tuple[ProjectDiagnostic, ...]]
    """The Problems that arose while each step compiled, the steps it reads excepted."""
    computed: Mapping[StepAt, int]
    """For each step in ``steps``, the work entries this session has computed rather than taken from earlier work."""


@dataclass(frozen=True)
class CompiledPlan:
    """A plan the session published, and for each step it holds the work entries the session computed for it."""

    plan: ProjectPlan
    computed: Mapping[StepAt, int]


type CompiledListener = Callable[[CompiledSteps], None]

type WorkKeeper = Callable[[_PlanWork, bool], None]
"""Told, on the session's thread, of the work after each top-level step, and whether every step is compiled."""


class _Requests:
    """The requests the process is answering, and the sessions whose background compile waits for them to end."""

    def __init__(self) -> None:
        self.lock = Lock()
        self.count = 0
        self.held: WeakSet[CompileSession] = WeakSet()


_requests = _Requests()


@contextmanager
def answering() -> Iterator[None]:
    """A request being answered: until it ends, no session starts a step that nothing waits for.

    An HTTP request's span ends when its response starts: a stream's body and a long poll are not answering. A
    command's span is its work, through its last phase, though its response streams from the start; a phase that only
    waits for runs or follows them would not be answering.
    """
    with _requests.lock:
        _requests.count += 1
    try:
        yield
    finally:
        with _requests.lock:
            _requests.count -= 1
            held: tuple[CompileSession, ...] = ()
            if _requests.count == 0:
                held = tuple(_requests.held)
                _requests.held.clear()
        for session in held:
            with session._changed:
                session._changed.notify_all()


class Held(Enum):
    HELD = "held"
    """A background step remains, and a request is being answered."""


HELD = Held.HELD


class SessionClosed(RuntimeError):
    """The session was closed before it compiled what a request waits for."""


@dataclass(eq=False)
class _Demand:
    steps: frozenset[StepAt] | None
    """None for every step."""
    plan: CompiledPlan | None = None


@dataclass
class _State:
    background: bool
    prepared: ProjectPlan | None = None
    latest: ProjectPlan | None = None
    published: dict[StepAt, None] = field(default_factory=dict)
    computed: dict[StepAt, int] = field(default_factory=dict)
    """The entries computed for each published step, as of the last step published."""
    demands: list[_Demand] = field(default_factory=list)
    running: bool = False
    closed: bool = False
    failure: BaseException | None = None
    observed: dict[str, dict[object, object]] | None = None
    work: _PlanWork | None = None


class CompileSession:
    """One compiler for one project revision, compiling on its own thread once something asks.

    ``open`` makes the compiler, on the session's thread. With ``background``, the thread goes on to compile every
    step once nothing waits, until `cancel`.
    """

    def __init__(
        self, open: Callable[[], _Compiler], *, listener: CompiledListener | None = None, background: bool = True,
        keep: WorkKeeper | None = None,
    ) -> None:
        self.number = next(_numbers)
        """Distinguishes this session from every other in the process."""
        self._open: Callable[[], _Compiler] | None = open
        """Dropped once used: it reads the session before this one, which would otherwise stay alive."""
        self._compiler: _Compiler | None = None
        self._listener = listener
        self._keep = keep
        self._lock = RLock()
        """Held while the compiler runs: by the session's thread for a step, by a request reading a definition."""
        self._changed = Condition()
        self._state = _State(background)
        self._thread: Thread | None = None

    @property
    def failed(self) -> bool:
        return self._state.failure is not None

    def plan(self, steps: Collection[StepAt] | None = None) -> CompiledPlan:
        """The plan once ``steps`` and the steps they read are compiled, or once every step is, without ``steps``.

        A step the project does not have is not waited for. The plan is the one published when the last of them
        compiled, so it holds no step compiled after.
        """
        demand = _Demand(None if steps is None else frozenset(steps))
        with self._changed:
            state = self._state
            if state.prepared is not None and self._satisfied(demand):
                return CompiledPlan(state.latest if state.latest is not None else state.prepared, state.computed)
            state.demands.append(demand)
            self._run()
            self._changed.notify_all()
            while demand.plan is None and state.failure is None:
                self._changed.wait()
            if demand.plan is None:
                assert state.failure is not None
                raise state.failure
            return demand.plan

    def progress(self) -> tuple[ProjectPlan, tuple[StepAt, ...]]:
        """At once, after the documents are read: the plan before any step, and every step in the order the session
        compiles them with nothing asked. Starts the session's thread."""
        with self._changed:
            state = self._state
            self._run()
            while state.prepared is None and state.failure is None:
                self._changed.wait()
            if state.failure is not None:
                raise state.failure
            assert state.prepared is not None
            return state.prepared, self._order()

    def cancel(self) -> None:
        """Stop compiling in the background. Requests are still answered."""
        with self._changed:
            self._state.background = False
            self._changed.notify_all()

    def close(self) -> None:
        """Stop compiling once the step in progress is done, answer each waiting request with `SessionClosed`, and wait
        for the session's thread to end."""
        with self._changed:
            state = self._state
            state.background = False
            state.closed = True
            if state.failure is None:
                state.failure = SessionClosed()
            self._changed.notify_all()
            thread = self._thread
        if thread is not None:
            thread.join()

    def observed(self) -> dict[str, dict[object, object]] | None:
        """Every external read the published steps made, as `observing_plan_inputs` records them; none before the
        documents are read."""
        with self._changed:
            return self._state.observed

    def work(self) -> _PlanWork | None:
        """The compiler's work as of the last step published, for a later session to start from; none before the
        documents are read. The step in progress is not waited for."""
        with self._changed:
            return self._state.work

    def definition(self, key: RunKey) -> SelectedRunDefinition | None:
        with self._lock:
            assert self._compiler is not None
            return self._compiler.run_definition(key)

    def _order(self) -> tuple[StepAt, ...]:
        assert self._compiler is not None
        return self._compiler.order()

    def _satisfied(self, demand: _Demand) -> bool:
        order = self._order()
        wanted = order if demand.steps is None else (at for at in order if at in demand.steps)
        return all(at in self._state.published for at in wanted)

    def _run(self) -> None:
        """Start the thread if it is not running. Called holding ``_changed``."""
        if not self._state.running and self._state.failure is None:
            self._state.running = True
            self._thread = Thread(target=self._compile, name="compile-session", daemon=True)
            self._thread.start()

    def _next(self) -> StepAt | Held | None:
        """The first unpublished step of the waiting request with the fewest unpublished steps (the first to arrive
        among equals), else the next step in order if compiling in the background, or `HELD` while a request is being
        answered. Called holding ``_changed``."""
        state = self._state
        order = self._order()
        pending = [
            [at for at in order if (demand.steps is None or at in demand.steps) and at not in state.published]
            for demand in state.demands
        ]
        if pending:
            return min(pending, key=len)[0]
        if not state.background or (at := next((at for at in order if at not in state.published), None)) is None:
            return None
        with _requests.lock:
            if _requests.count:
                _requests.held.add(self)
                return HELD
        return at

    def _compile(self) -> None:
        try:
            with collect_less_often():
                while True:
                    with self._changed:
                        if self._state.closed:
                            self._state.running = False
                            return
                        if self._state.prepared is None:
                            at = None
                        elif (at := self._next()) is HELD:
                            self._changed.wait()
                            continue
                        elif at is None:
                            self._state.running = False
                            self._changed.notify_all()
                            return
                    if at is None:
                        self._prepare()
                    else:
                        self._step(at)
        except BaseException as error:
            with self._changed:
                self._state.failure = error
                self._state.running = False
                self._changed.notify_all()
            raise

    def _prepare(self) -> None:
        with self._lock:
            open, self._open = self._open, None
            assert open is not None
            self._compiler = compiler = open()
            compiler.prepare()
            prepared = compiler.snapshot(self.definition)
            work = compiler.work.copy()
        with self._changed:
            self._state.prepared = prepared
            self._state.observed = work.external_reads
            self._state.work = work
            self._settle(prepared)

    def _step(self, at: StepAt) -> None:
        compiler = self._compiler
        assert compiler is not None
        with self._lock:
            before = len(compiler.runs)
            start = len(compiler.diagnostics)
            compiler.step(*at, ())
            steps = tuple(compiler.runs)[before:]
            plan = compiler.snapshot(self.definition)
            work = compiler.work.copy()
            diagnostics = _attribute(compiler.diagnostics[start:], steps)
            if complete := len(compiler.runs) == len(compiler.order()):
                compiler.trial_preparations.clear()
        if self._listener is not None:
            self._listener(CompiledSteps(
                self.number, steps, plan, diagnostics, {at: work.computed[at] for at in steps},
            ))
        if self._keep is not None:
            self._keep(work, complete)
        with self._changed:
            self._state.latest = plan
            self._state.published.update(dict.fromkeys(steps))
            self._state.computed = {at: work.computed[at] for at in self._state.published}
            self._state.observed = work.external_reads
            self._state.work = work
            self._settle(plan)

    def _settle(self, plan: ProjectPlan) -> None:
        """Answer each waiting request that ``plan`` completes. Called holding ``_changed``."""
        state = self._state
        for demand in state.demands:
            if self._satisfied(demand):
                demand.plan = CompiledPlan(plan, state.computed)
        state.demands = [demand for demand in state.demands if demand.plan is None]
        self._changed.notify_all()


def _attribute(
    diagnostics: list[ProjectDiagnostic], steps: tuple[StepAt, ...],
) -> dict[StepAt, tuple[ProjectDiagnostic, ...]]:
    """Each Problem by the step it names, or by the last step to complete (the one asked) when it names none of
    ``steps``."""
    owned: dict[StepAt, list[ProjectDiagnostic]] = {at: [] for at in steps}
    for diagnostic in diagnostics:
        owner = next((
            at for at in steps
            if at[1] == diagnostic.step and diagnostic.variant in (None, at[0])
        ), steps[-1])
        owned[owner].append(diagnostic)
    return {at: tuple(found) for at, found in owned.items()}
