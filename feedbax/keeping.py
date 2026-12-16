"""The order of a backend's work, and how what it derived is kept on disk for a later process.

Every thread that computes takes part in one order:

1. What a window or a command asked for. A read computes only while it holds one of `READS_AT_ONCE` permits. It gives
   its permit up wherever it waits (`feedbax.phases.waiting`) and takes one back as the wait ends, without waiting for
   it: the thread may hold a lock that a read with a permit waits for. So while reads end their waits together, more
   than `READS_AT_ONCE` compute, and no other starts until fewer do. A read names what its window shows by staying
   connected: one whose client has gone is never given a permit, and one that has waited ends there (`ReadGone`).
   Nothing else stops part-way, and what it shares with others, a compile's step or a kept read of the Store, is
   finished. A write takes no permit and is never dropped.
2. What a window will show: a compile's background steps start while no request is answered, and a batch of statuses
   while no read holds or waits for a permit (`wait_for_reads`).
3. What nobody asked for, the read after an update and the `Writer`, waits for quiet.

What is kept is written by one thread, as pickles in which a value known by a name elsewhere is written as that name.

Only the code that wrote a file reads it, so a pickle has no format to keep stable.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
import io
import logging
import operator
import pickle
from threading import Condition
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel

_LOG = logging.getLogger(__name__)
READS_AT_ONCE = 3


class _Answers:
    """What the process is answering, the reads that hold and wait for a permit, and how many calls wait for its writes
    to finish whatever is being answered."""

    def __init__(self) -> None:
        self.changed = Condition()
        self.underway = 0
        self.finishing = 0
        self.computing = 0
        self.queued: deque[Read] = deque()


_answers = _Answers()


@contextmanager
def underway() -> Iterator[None]:
    """Something a reader waits for is being made: until it ends, no `Writer` starts its next part."""
    with _answers.changed:
        _answers.underway += 1
    try:
        yield
    finally:
        with _answers.changed:
            _answers.underway -= 1
            _answers.changed.notify_all()


def wait_until_quiet(also: Callable[[], bool]) -> None:
    """Wait until nothing is `underway` and ``also`` holds, which is asked again after each `noted`."""
    with _answers.changed:
        _answers.changed.wait_for(lambda: not _answers.underway and also())


class ReadGone(BaseException):
    """The client of the read this thread computes has gone. Not an error of the read, so no handler of errors takes
    it."""


class Read:
    """One read in the order. ``turn`` is called once, on any thread, when it has a permit or its client has gone."""

    def __init__(self, turn: Callable[[], None]) -> None:
        self.gone = False
        self._turn = turn
        self._computing = False
        self._woken: Callable[[], None] | None = None

    def ask(self) -> None:
        """Wait for a permit, after the reads that wait for one now."""
        with _answers.changed:
            _answers.queued.append(self)
            _start_reads()

    def leave(self) -> None:
        """The client has gone."""
        with _answers.changed:
            self.gone = True
            if self in _answers.queued:
                _answers.queued.remove(self)
                self._turn()
                _answers.changed.notify_all()
            woken = self._woken
        if woken is not None:
            woken()

    def end(self) -> None:
        with _answers.changed:
            if self in _answers.queued:
                _answers.queued.remove(self)
            self._release()

    @contextmanager
    def computed(self) -> Iterator[None]:
        """The block, and each thread that runs in its context, computes this read."""
        token = _read.set(self)
        try:
            yield
        finally:
            _read.reset(token)

    def _take(self) -> None:
        self._computing = True
        _answers.computing += 1

    def _release(self) -> None:
        if self._computing:
            self._computing = False
            _answers.computing -= 1
            _start_reads()
        _answers.changed.notify_all()


def _start_reads() -> None:
    """Give the permits that are free to the reads that wait, in order. Called holding the order's lock."""
    while _answers.queued and _answers.computing < READS_AT_ONCE:
        read = _answers.queued.popleft()
        read._take()
        read._turn()


_read: ContextVar[Read | None] = ContextVar("read", default=None)


def read_gone() -> bool:
    """Whether the client of the read this context computes, if any, has gone."""
    return (read := _read.get()) is not None and read.gone


@contextmanager
def permit_given_up(*, drops: bool) -> Iterator[None]:
    """The block only waits: the read this context computes, if any, holds no permit in it. With ``drops``, `ReadGone`
    ends the block if the client has gone by its end."""
    read = _read.get()
    if read is None or not read._computing:
        yield
        return
    with _answers.changed:
        read._release()
    try:
        yield
    finally:
        with _answers.changed:
            read._take()
    if drops and read.gone:
        raise ReadGone


@contextmanager
def woken_when_gone(wake: Callable[[], None]) -> Iterator[None]:
    """``wake`` is called if the client of the read this context computes goes during the block, which then asks
    `read_gone`."""
    read = _read.get()
    if read is None:
        yield
        return
    with _answers.changed:
        read._woken = wake
    try:
        yield
    finally:
        with _answers.changed:
            read._woken = None


def wait_for_reads(ended: Callable[[], bool]) -> None:
    """Wait until no read holds or waits for a permit, or ``ended`` holds, which is asked again after each `noted`."""
    with _answers.changed:
        _answers.changed.wait_for(lambda: ended() or not (_answers.computing or _answers.queued))


def noted() -> None:
    """Something a `wait_until_quiet` asks about has changed."""
    with _answers.changed:
        _answers.changed.notify_all()


class Writer:
    """One thread that writes what is kept, in the order given, while nothing is `underway`."""

    def __init__(self, name: str) -> None:
        self._thread = ThreadPoolExecutor(1, thread_name_prefix=name)

    def submit(self, write: Callable[[], None]) -> None:
        self._thread.submit(_logged, write)

    def pause(self) -> None:
        """Between the parts of a write, on the writer's thread: wait until nothing is underway or a `flush` waits."""
        with _answers.changed:
            _answers.changed.wait_for(lambda: not _answers.underway or _answers.finishing)

    def wait(self) -> None:
        """Wait for every write submitted so far."""
        self._thread.submit(lambda: None).result()

    def flush(self) -> None:
        """Wait for every write submitted so far, which no longer waits for what is underway."""
        with _answers.changed:
            _answers.finishing += 1
            _answers.changed.notify_all()
        try:
            self.wait()
        finally:
            with _answers.changed:
                _answers.finishing -= 1


def _logged(write: Callable[[], None]) -> None:
    try:
        write()
    except Exception:
        _LOG.error("What was derived could not be kept", exc_info=True)


def mapping_proxy(items: dict) -> MappingProxyType:
    return MappingProxyType(items)


def reduced_type(cls: type) -> Any:
    """How to pickle ``cls`` if it is a generic model of given types, which has no name of its own."""
    if issubclass(cls, BaseModel) and (generic := cls.__pydantic_generic_metadata__)["origin"] is not None:
        arguments = generic["args"]
        return operator.getitem, (generic["origin"], arguments[0] if len(arguments) == 1 else arguments)
    return NotImplemented


class _Pickler(pickle.Pickler):
    def __init__(self, stream: io.BytesIO, name: Callable[[object], object | None]) -> None:
        super().__init__(stream, protocol=5)
        self._name = name

    def persistent_id(self, obj: object) -> object | None:
        return self._name(obj)

    def reducer_override(self, obj: object) -> Any:
        if type(obj) is MappingProxyType:
            return mapping_proxy, (dict(obj),)
        return reduced_type(obj) if isinstance(obj, type) else NotImplemented


class _Unpickler(pickle.Unpickler):
    def __init__(self, stream: io.BufferedIOBase, named: Callable[[Any], object]) -> None:
        super().__init__(stream)
        self._named = named

    def persistent_load(self, pid: object) -> object:
        return self._named(pid)


def dumps(value: object, name: Callable[[object], object | None]) -> bytes:
    """``value`` as a pickle; each object ``name`` gives a name is written as the name."""
    stream = io.BytesIO()
    _Pickler(stream, name).dump(value)
    return stream.getvalue()


def load(stream: io.BufferedIOBase, named: Callable[[Any], object]) -> object:
    """The value `dumps` wrote, with ``named`` giving the object of each name. A damaged pickle can raise anything."""
    return _Unpickler(stream, named).load()
