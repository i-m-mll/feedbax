"""A project's compile, kept open across its revisions: a step that a request waits for compiles before the rest.

A session holds compile states, one per revision asked for. A state is opened from nothing, or advanced from an earlier
one (`feedbax.planner.project_plan.advance`): it then holds every step of the earlier state that read nothing the
revision changed, as the same part, and compiles only the others. An earlier state is not changed by an advance, so
the plans of earlier revisions stay readable while something holds their state.

One thread compiles a session's steps, one top-level step at a time under the session's lock. A request names the steps
it needs in one state and waits for them and the steps they read, and for no other; a read whose client goes
withdraws what it asked for, and the step in progress is finished. With nothing waiting, the thread
compiles the remaining steps of the latest state in the compiler's order until the session is cancelled, starting each
only while the process answers no request (`answering`): a step nothing waits for would otherwise slow every request
for its whole length. A session that only an `unasked` read has asked compiles no more than that read asks for, so that
read goes a step at a time and waits (`wait_for_quiet`) for whatever else the process makes; the first other request
makes the session one that goes on alone. Closing the session stops the thread between steps and waits for it to end.
After each top-level step the thread publishes the state's plan compiled so far, and tells its listener which steps that
step completed.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from itertools import count
import logging
from threading import Condition, Lock, RLock, Thread
from weakref import WeakSet

from feedbax.keeping import noted, read_gone, underway, wait_until_quiet, woken_when_gone
from feedbax.phases import taken, waiting
from feedbax.planner.collection import collecting_for_compile
from feedbax.planner.project_plan import (
    ProjectDiagnostic, ProjectPlan, RunKey, SelectedRunDefinition, _Compiler, _PlanWork,
)

_numbers = count(1)
_log = logging.getLogger(__name__)

type StepAt = tuple[str, str]
"""A step of one variant: ``(variant, step)``."""


@dataclass(frozen=True)
class CompiledSteps:
    """What one top-level step completed: the steps, in the order they completed, and the plan once they had."""

    session: int
    """The number of the compile state, `CompileState.number`."""
    steps: tuple[StepAt, ...]
    plan: ProjectPlan
    diagnostics: Mapping[StepAt, tuple[ProjectDiagnostic, ...]]
    """The Problems that arose while each step compiled, the steps it reads excepted."""
    computed: Mapping[StepAt, int]
    """For each step in ``steps``, the work entries this state has computed rather than taken from earlier work."""


@dataclass(frozen=True)
class Advanced:
    """A state advanced from another: the steps it carried, and its plan before it compiles any step."""

    base: int
    session: int
    carried: frozenset[StepAt]
    plan: ProjectPlan


@dataclass(frozen=True)
class CompiledPlan:
    """A plan the state published, and the state's work as of that plan."""

    plan: ProjectPlan
    work: _PlanWork
    carried: frozenset[StepAt] = frozenset()

    def computed(self, steps: Collection[StepAt]) -> dict[StepAt, int]:
        """For each of ``steps`` the plan holds, the work entries the state computed for it; none for a step it
        carried."""
        return {
            at: 0 if at in self.carried else self.work.groups[at].computed for at in steps if at in self.plan.parts
        }


type CompiledListener = Callable[[CompiledSteps], None]
type AdvancedListener = Callable[[Advanced], None]

type CompletedListener = Callable[[int, ProjectPlan], None]
"""Told, on the session's thread, of each state's plan once every step is compiled and every request it completes is
answered: the state's number and the plan."""

type WorkKeeper = Callable[[_PlanWork, tuple[StepAt, ...], bool], None]
"""Told, on the session's thread, of the work after each top-level step, the steps it completed, and whether every
step is compiled."""


class _Requests:
    """The requests the process is answering, and the sessions whose background compile waits for them to end."""

    def __init__(self) -> None:
        self.lock = Lock()
        self.count = 0
        self.held: WeakSet[CompileSession] = WeakSet()
        self.compiling: set[CompileSession] = set()
        """The sessions compiling, or waiting to compile, what a window or a command asked for or will show."""


_requests = _Requests()
_unasked: ContextVar[Callable[[], bool] | None] = ContextVar("unasked", default=None)
"""In a read nobody has asked for, whether it has ended."""


@contextmanager
def unasked(ended: Callable[[], bool]) -> Iterator[None]:
    """What this thread reads in the block, nobody has asked for, and it is to stop once ``ended``."""
    token = _unasked.set(ended)
    try:
        yield
    finally:
        _unasked.reset(token)


def is_unasked() -> bool:
    return _unasked.get() is not None


def give_way() -> None:
    """Between two parts of a read: an `unasked` one waits here as it does between steps (`wait_for_quiet`)."""
    if (ended := _unasked.get()) is not None:
        wait_for_quiet(ended)


def wait_for_quiet(ended: Callable[[], bool]) -> None:
    """Wait until the process makes nothing that anyone asked for or a window will show, or ``ended`` holds, which is
    asked again after each `feedbax.keeping.noted`."""
    def quiet() -> bool:
        with _requests.lock:
            return not _requests.compiling

    wait_until_quiet(lambda: ended() or quiet())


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
        with underway():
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


class CompileState:
    """One revision's compile in a session: the steps it carried, and those it compiled since."""

    def __init__(self, session: CompileSession, open: Callable[[], _Compiler] | None, compiler: _Compiler | None) -> None:
        self.number = next(_numbers)
        """Distinguishes this state from every other in the process."""
        self._session = session
        self._open = open
        """Dropped once used: it may read an earlier state, which would otherwise stay alive."""
        self.compiler = compiler
        self.prepared: ProjectPlan | None = None
        self.latest: ProjectPlan | None = None
        self.carried: frozenset[StepAt] = frozenset()
        self.published: dict[StepAt, None] = {}
        self.demands: list[_Demand] = []
        self.wanted = False
        """Whether a request waits for the state's documents to be read."""
        self.failure: BaseException | None = None
        self.work: _PlanWork | None = None
        self._order: tuple[StepAt, ...] | None = None
        if compiler is not None:
            self.carried = frozenset(compiler.parts)
            self.published = dict.fromkeys(compiler.parts)
            self.prepared = compiler.snapshot(self.definition)
            self.work = compiler.work.copy()

    @property
    def failed(self) -> bool:
        return self.failure is not None

    def plan(self, steps: Collection[StepAt] | None = None) -> CompiledPlan:
        """The plan once ``steps`` and the steps they read are compiled, or once every step is, without ``steps``.

        A step the project does not have is not waited for. The plan is the one published when the last of them
        compiled, so it holds no step compiled after.
        """
        return self._session._plan(self, _Demand(None if steps is None else frozenset(steps)))

    def progress(self) -> tuple[ProjectPlan, tuple[StepAt, ...]]:
        """At once, after the documents are read: the plan before the state compiles any step, and every step in the
        order the session compiles them with nothing asked. Starts the session's thread."""
        return self._session._progress(self)

    def published_plan(self) -> ProjectPlan | None:
        """The plan published last, whose parts state what they read; none before the documents are read."""
        with self._session._changed:
            return self.latest if self.latest is not None else self.prepared

    def current_work(self) -> _PlanWork | None:
        """The compiler's work as of the last step published; none before the documents are read. The step in
        progress is not waited for."""
        with self._session._changed:
            return self.work

    def definition(self, key: RunKey) -> SelectedRunDefinition | None:
        with taken(self._session._lock, "a compile"):
            assert self.compiler is not None
            return self.compiler.run_definition(key)

    def order(self) -> tuple[StepAt, ...]:
        """Every step, in the order the session compiles them with nothing asked; read once the documents are."""
        if self._order is None:
            assert self.compiler is not None
            self._order = self.compiler.order()
        return self._order

    def satisfied(self, demand: _Demand) -> bool:
        order = self.order()
        wanted = order if demand.steps is None else (at for at in order if at in demand.steps)
        return all(at in self.published for at in wanted)

    def pending(self, demand: _Demand) -> list[StepAt]:
        return [
            at for at in self.order() if (demand.steps is None or at in demand.steps) and at not in self.published
        ]


class CompileSession:
    """One project's compiles, one state per revision asked for, on the session's own thread once something asks.

    With ``background``, the thread goes on to compile every step of the latest state once nothing waits, until
    `cancel`.
    """

    def __init__(
        self, *, listener: CompiledListener | None = None, background: bool = True, keep: WorkKeeper | None = None,
        completed: CompletedListener | None = None,
    ) -> None:
        self._listener = listener
        self._keep = keep
        self._completed = completed
        self._lock = RLock()
        """Held while a compiler of the session runs: by the session's thread for a step, by a request reading a
        definition or advancing a state."""
        self._changed = Condition()
        self._background = background
        self._head: CompileState | None = None
        """The state compiled in the background: the latest opened or advanced."""
        self._waiting: list[CompileState] = []
        """The states with a request waiting on them."""
        self._running = False
        self._closed = False
        self._thread: Thread | None = None
        self._stepping: CompileState | None = None

    def open(self, open: Callable[[], _Compiler], numbered: Callable[[int], None] | None = None) -> CompileState:
        """A new state, which ``open`` makes the compiler of on the session's thread, and which becomes the latest once
        ``numbered`` has been given its number."""
        state = CompileState(self, open, None)
        if numbered is not None:
            numbered(state.number)
        with self._changed:
            self._head = state
            self._changed.notify_all()
        return state

    def ask(self) -> None:
        """Go on from now on to compile every step of the latest state, as a session not `unasked` does."""
        if self._background:
            return
        with self._changed:
            if self._closed:
                return
            self._background = True
            if self._running:
                self._note_compiling(True)
                self._changed.notify_all()
            elif self._head is not None:
                self._run()

    def _note_compiling(self, compiling: bool) -> None:
        with _requests.lock:
            (_requests.compiling.add if compiling else _requests.compiling.discard)(self)
        if not compiling:
            noted()

    def advance(
        self, base: CompileState, make: Callable[[_Compiler], _Compiler], told: AdvancedListener | None = None,
    ) -> CompileState:
        """A new state, whose compiler ``make`` advances from ``base``'s once the step in progress is done, and which
        becomes the latest once ``told`` has been told of it. ``base`` must have read its documents."""
        with taken(self._lock, "a compile"):
            assert base.compiler is not None
            if base.failure is not None:
                raise base.failure
            state = CompileState(self, None, make(base.compiler))
        if told is not None:
            assert state.prepared is not None
            told(Advanced(base.number, state.number, state.carried, state.prepared))
        with self._changed:
            self._head = state
            self._changed.notify_all()
        return state

    def close(self) -> None:
        """Stop compiling once the step in progress is done, answer each waiting request with `SessionClosed`, and wait
        for the session's thread to end."""
        with self._changed:
            self._background = False
            self._closed = True
            for state in (*self._waiting, *((self._head,) if self._head is not None else ())):
                if state.failure is None:
                    state.failure = SessionClosed()
            self._changed.notify_all()
            thread = self._thread
        if thread is not None:
            thread.join()

    def _plan(self, state: CompileState, demand: _Demand) -> CompiledPlan:
        with self._changed:
            if state.prepared is not None and state.satisfied(demand):
                assert state.work is not None
                return CompiledPlan(state.latest or state.prepared, state.work, state.carried)
            if state.failure is not None:
                raise state.failure
            state.demands.append(demand)
            if state not in self._waiting:
                self._waiting.append(state)
            self._run()
            self._changed.notify_all()
            try:
                with waiting("a compile"), woken_when_gone(self._wake):
                    while demand.plan is None and state.failure is None and not read_gone():
                        self._changed.wait()
            finally:
                if demand.plan is None:
                    self._withdraw(state, demand)
            if demand.plan is None:
                assert state.failure is not None
                raise state.failure
            return demand.plan

    def _wake(self) -> None:
        with self._changed:
            self._changed.notify_all()

    def _withdraw(self, state: CompileState, demand: _Demand) -> None:
        """Wait no more for ``demand``. Called holding ``_changed``."""
        state.demands = [other for other in state.demands if other is not demand]
        if not state.demands and state.prepared is not None:
            self._waiting = [waiting for waiting in self._waiting if waiting is not state]

    def _progress(self, state: CompileState) -> tuple[ProjectPlan, tuple[StepAt, ...]]:
        with self._changed:
            state.wanted = True
            if state.prepared is None and state not in self._waiting:
                self._waiting.append(state)
            self._run()
            self._changed.notify_all()
            with waiting("a compile"):
                while state.prepared is None and state.failure is None:
                    self._changed.wait()
            if state.failure is not None:
                raise state.failure
            assert state.prepared is not None
            return state.prepared, state.order()

    def _run(self) -> None:
        """Start the thread if it is not running. Called holding ``_changed``."""
        if not self._running and not self._closed:
            self._running = True
            if self._background:
                self._note_compiling(True)
            from_nothing = any(
                state.compiler is None for state in (*self._waiting, self._head) if state is not None
            )
            self._thread = Thread(
                target=self._compile, args=(from_nothing,), name="compile-session", daemon=True,
            )
            self._thread.start()

    def _next(self) -> StepAt | Held | None:
        """The first unpublished step of the waiting request with the fewest unpublished steps (the first to arrive
        among equals), else the next step in order of the latest state if compiling in the background, or `HELD`
        while a request is being answered; None when nothing is left. The state it is of is left in ``_stepping``.
        Called holding ``_changed``, with every waiting state's documents read."""
        pending = [
            (state, steps) for state in self._waiting for demand in state.demands
            if (steps := state.pending(demand))
        ]
        if pending:
            self._stepping, steps = min(pending, key=lambda item: len(item[1]))
            return steps[0]
        head = self._head
        if not self._background or head is None or head.compiler is None or head.failure is not None or (
            at := next((at for at in head.order() if at not in head.published), None)
        ) is None:
            return None
        with _requests.lock:
            if _requests.count:
                _requests.held.add(self)
                return HELD
        self._stepping = head
        return at

    def _compile(self, from_nothing: bool) -> None:
        """Compile until nothing is left. ``from_nothing`` is whether a state to compile was opened, not advanced."""
        with collecting_for_compile(from_nothing=from_nothing):
            while True:
                with self._changed:
                    if self._closed:
                        self._running = False
                        self._note_compiling(False)
                        return
                    opening = next((state for state in self._waiting if state.compiler is None), None)
                    if opening is None and self._background and (head := self._head) is not None and (
                        head.compiler is None and head.failure is None
                    ):
                        opening = head
                    if opening is not None:
                        stepping, at = opening, None
                    elif (at := self._next()) is HELD:
                        self._changed.wait()
                        continue
                    elif at is None:
                        self._running = False
                        self._note_compiling(False)
                        self._changed.notify_all()
                        return
                    else:
                        stepping = self._stepping
                assert stepping is not None
                try:
                    if at is None:
                        self._prepare(stepping)
                    else:
                        self._step(at)
                except Exception as error:  # noqa: BLE001  The state's requests are answered with its failure.
                    _log.exception("A compile of a project failed")
                    with self._changed:
                        stepping.failure = error
                        self._waiting = [state for state in self._waiting if state is not stepping]
                        self._changed.notify_all()

    def _prepare(self, state: CompileState) -> None:
        with self._lock:
            open, state._open = state._open, None
            assert open is not None
            state.compiler = compiler = open()
            compiler.prepare()
            prepared = compiler.snapshot(state.definition)
            work = compiler.work.copy()
        with self._changed:
            state.prepared = prepared
            state.work = work
            self._settle(state, prepared)

    def _step(self, at: StepAt) -> None:
        state = self._stepping
        assert state is not None and state.compiler is not None
        compiler = state.compiler
        with self._lock:
            before = len(compiler.parts)
            compiler.step(*at, ())
            steps = tuple(compiler.parts)[before:]
            plan = compiler.snapshot(state.definition)
            work = compiler.work.copy()
            if complete := len(compiler.parts) == len(state.order()):
                compiler.trial_preparations.clear()
        if self._listener is not None:
            self._listener(CompiledSteps(
                state.number, steps, plan, {at: plan.parts[at].diagnostics for at in steps},
                {at: work.groups[at].computed for at in steps},
            ))
        if self._keep is not None:
            self._keep(work, steps, complete)
        with self._changed:
            state.latest = plan
            state.published.update(dict.fromkeys(steps))
            state.work = work
            self._settle(state, plan)
        if complete and self._completed is not None:
            self._completed(state.number, plan)

    def _settle(self, state: CompileState, plan: ProjectPlan) -> None:
        """Answer each waiting request on ``state`` that ``plan`` completes. Called holding ``_changed``."""
        for demand in state.demands:
            if state.satisfied(demand):
                assert state.work is not None
                demand.plan = CompiledPlan(plan, state.work, state.carried)
        state.demands = [demand for demand in state.demands if demand.plan is None]
        if not state.demands:
            self._waiting = [waiting for waiting in self._waiting if waiting is not state]
        self._changed.notify_all()
