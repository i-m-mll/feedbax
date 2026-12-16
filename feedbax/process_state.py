"""The state of a process that a client reaches and does not own, and how long such a process lives.

A kind of process is read from two facts: whether its lock is held, and what it answers.

| State | Lock | Answer |
|---|---|---|
| `Absent` | free | none |
| `Starting` | held | none |
| `Stopping` | held | that it is stopping |
| `Ready` | held | its identity, which the client accepts |
| `Mismatch` | held | an identity the client cannot use |

A process that has closed its endpoint while stopping reads as `Starting`: a client does the same for both. A process
that answers while it works is `Ready` with its `work`. One that has accepted a request and not yet answered is a read
still in progress, which waits. `Failed` is an outcome of reaching, not a state: the process this client started has
exited, its lock is free and nothing answers. A limit applies only to silence, after a process has answered.

A process that nothing owns ends when nothing has used it for the idle period, and the next request starts another.
Use is anything that holds the process, while which the clock does not run, and any request not marked background.
"""

from __future__ import annotations

import fcntl
import os
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

IDLE_SECONDS = 600.0
"""The idle period of every kind of process: long enough to keep a process warm for work resumed minutes after the
last, short enough that an unused one does not hold memory for hours."""

WAIT_NOTICE_SECONDS = 1.0
"""How long a client waits on a process before it is told that it is waiting."""

POLL_SECONDS = 0.05
"""How often a client reads the state of a starting or stopping process again."""


@dataclass(frozen=True, slots=True)
class Work:
    """What a ready process is doing as it answers, and for how long it has been."""

    operation: str
    seconds: float


@dataclass(frozen=True, slots=True)
class Answer[I]:
    """What a process answered: its identity, its work, and whether it is stopping."""

    identity: I
    work: Work | None = None
    stopping: bool = False


@dataclass(frozen=True, slots=True)
class Absent:
    pass


@dataclass(frozen=True, slots=True)
class Starting:
    pass


@dataclass(frozen=True, slots=True)
class Stopping:
    pass


@dataclass(frozen=True, slots=True)
class Ready[I]:
    identity: I
    work: Work | None = None


@dataclass(frozen=True, slots=True)
class Mismatch[I]:
    identity: I


@dataclass(frozen=True, slots=True)
class Failed:
    """The process this client started exited before it answered, with `status`; `log` holds what it wrote."""

    status: int
    log: Path | None


type State[I] = Absent | Starting | Stopping | Ready[I] | Mismatch[I]


@dataclass(frozen=True)
class Kind[I]:
    """A kind of process, as a client reads it.

    `answer` asks the process once: None when nothing listens or the process closed the request unanswered; it waits
    while the process has accepted the request and not answered, calling its argument once the wait is noticeable.
    `accepts` says whether this client can use the process that answered with an identity.
    """

    name: str
    lock: Path
    answer: Callable[[Callable[[], None]], Answer[I] | None]
    accepts: Callable[[I], bool]


@dataclass(frozen=True, slots=True)
class Launched:
    """A process a client started: `exited()` is its exit status once it has exited, and `log` holds its output."""

    exited: Callable[[], int | None]
    log: Path | None = None


type Start = Callable[[int], Launched]
"""Start a process of the kind, handing it the descriptor of its lock, which the caller holds exclusively and closes
once the call returns."""


def held(lock: Path) -> bool:
    """Whether a process holds `lock`, probed with a shared, non-blocking `flock`."""
    try:
        descriptor = os.open(lock, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(descriptor)


def read[I](kind: Kind[I], on_wait: Callable[[], None] = lambda: None) -> State[I]:
    """The state of `kind`, from its answer and then, when nothing answered, its lock."""
    if (answer := kind.answer(on_wait)) is not None:
        if answer.stopping:
            return Stopping()
        if kind.accepts(answer.identity):
            return Ready(answer.identity, answer.work)
        return Mismatch(answer.identity)
    return Starting() if held(kind.lock) else Absent()


def _take(lock: Path) -> int | None:
    """A descriptor holding `lock` exclusively, or None when another process holds it."""
    descriptor = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(descriptor)
        return None
    return descriptor


def reach[I](
    kind: Kind[I], *, start: Start | None, on_wait: Callable[[], None] = lambda: None,
) -> Ready[I] | Absent | Mismatch[I] | Failed:
    """The process of `kind`, once it answers, waiting for as long as it is starting or stopping.

    With nothing running, `start` starts one, after this client has taken its lock, so that concurrent starters start
    one process between them; a starter that does not get the lock reads the state again. Without `start` the result
    is `Absent`. `Failed` is a process this client started that exited with nothing answering. `Mismatch` starts and
    stops nothing. `on_wait` runs once, when the wait has lasted `WAIT_NOTICE_SECONDS`.
    """
    began = time.monotonic()
    noticed = False

    def notice() -> None:
        nonlocal noticed
        if not noticed:
            noticed = True
            on_wait()

    launched: Launched | None = None
    while True:
        state = read(kind, notice)
        match state:
            case Ready() | Mismatch():
                return state
            case Absent() if launched is not None:
                # The lock is free, so the process is gone; its status follows once it is reaped.
                if (status := launched.exited()) is not None:
                    return Failed(status, launched.log)
            case Absent() if start is None:
                return state
            case Absent():
                if (descriptor := _take(kind.lock)) is not None:
                    try:
                        launched = start(descriptor)
                    finally:
                        os.close(descriptor)
                    continue
        if time.monotonic() - began >= WAIT_NOTICE_SECONDS:
            notice()
        time.sleep(POLL_SECONDS)


class ProjectUses:
    """When each project a process serves was last used, by the clock of the day; one is in use while it is held."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._held: Counter[str] = Counter()
        self._last: dict[str, float] = {}

    def used(self, project: str) -> None:
        with self._lock:
            self._last[project] = time.time()

    @contextmanager
    def held(self, projects: Iterable[str]) -> Iterator[None]:
        """Use ``projects`` for the block; its end is a use."""
        projects = tuple(projects)
        with self._lock:
            self._held.update(projects)
        try:
            yield
        finally:
            with self._lock:
                self._held.subtract(projects)
                self._last |= dict.fromkeys(projects, time.time())

    def last(self) -> dict[str, float]:
        """The time of each project's last use, which is now for one held."""
        with self._lock:
            return self._last | dict.fromkeys(+self._held, time.time())


class Use:
    """The holders of a process and the time of its last use, read and changed from one thread."""

    def __init__(self, period: float = IDLE_SECONDS, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.period = period
        self._clock = clock
        self._holders = 0
        self._last = clock()

    def hold(self) -> None:
        self._holders += 1

    def release(self) -> None:
        """End one hold; its end is a use."""
        self._holders -= 1
        self._last = self._clock()

    @contextmanager
    def held(self) -> Iterator[None]:
        """Hold the process for the block."""
        self.hold()
        try:
            yield
        finally:
            self.release()

    def used(self) -> None:
        self._last = self._clock()

    @property
    def in_use(self) -> bool:
        return self._holders > 0

    def idle_in(self) -> float:
        """Seconds until the process could be idle: the whole period while something holds it, zero once it is."""
        if self._holders:
            return self.period
        return max(0.0, self._last + self.period - self._clock())
