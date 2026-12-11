"""The Store's journal: the file that serves the Store's feed.

One line per name about to be written. A name is what a reader can hold: ``refs/<name>``, ``objects/<digest>``,
``integrity/<digest>`` or ``retention``. A writer holding the Store's exclusive lock appends the name and syncs it
before it writes the thing itself, so the journal may name a write that a crash prevented and never misses one that
happened. A reader that sees a new line takes the lock shared, which waits for the writer that appended it.

The first line is ``feedbax-journal 1 <instance>``. A position is a byte offset and a cursor is
``Cursor(instance, position)``; a Store with no journal has the cursor ``("", 0)``. Past ``_LIMIT`` bytes the writer
replaces the file with one of a new instance, and every reader reads again.
"""

from __future__ import annotations

import os
import re
import stat
import uuid
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from threading import Lock

from feedbax._atomic import write_bytes_atomic
from feedbax.feeds import Answer, Changed, Cursor, ReadAgain

JOURNAL = "journal"
_LIMIT = 4 * 1024 * 1024
_PREFIX = "feedbax-journal 1 "
_HEADER = re.compile(rf"{_PREFIX}([0-9a-f]{{32}})\n")
_HEADER_SIZE = len(_PREFIX) + 32 + 1
_NONE = Cursor("", 0)


_listeners: dict[Path, dict[int, Callable[[], None]]] = {}
_listeners_lock = Lock()


@contextmanager
def appended(root: Path, callback: Callable[[], None]) -> Iterator[None]:
    """While entered, ``callback`` is called after each append this process makes to the journal of ``root``, as the
    Store's root names it. The writer still holds the Store's lock: the callback only wakes a reader."""
    key = object()
    with _listeners_lock:
        _listeners.setdefault(root, {})[id(key)] = callback
    try:
        yield
    finally:
        with _listeners_lock:
            del _listeners[root][id(key)]
            if not _listeners[root]:
                del _listeners[root]


class JournalError(Exception):
    """The journal file is not one this code wrote."""


def _header(instance: str) -> bytes:
    return f"{_PREFIX}{instance}\n".encode()


def _open(root: Path, flags: int) -> int:
    return os.open(root / JOURNAL, flags | os.O_NOFOLLOW)


def _instance(descriptor: int, path: Path) -> str:
    match = _HEADER.fullmatch(os.pread(descriptor, _HEADER_SIZE, 0).decode("ascii", "replace"))
    if match is None or not stat.S_ISREG(os.fstat(descriptor).st_mode):
        raise JournalError(f"not a Store journal: {path}")
    return match.group(1)


def _replace(root: Path) -> None:
    write_bytes_atomic(root / JOURNAL, _header(uuid.uuid4().hex))


def append(root: Path, names: Iterable[str]) -> None:
    """Append ``names`` and sync, as one write. The caller holds the Store's exclusive lock."""
    data = "".join(f"{name}\n" for name in names).encode()
    if not data:
        return
    try:
        descriptor = _open(root, os.O_RDWR | os.O_APPEND)
    except FileNotFoundError:
        _replace(root)
        descriptor = _open(root, os.O_RDWR | os.O_APPEND)
    try:
        _instance(descriptor, root / JOURNAL)
        size = os.fstat(descriptor).st_size
        if size > _LIMIT:
            os.close(descriptor)
            _replace(root)
            descriptor = _open(root, os.O_RDWR | os.O_APPEND)
        elif os.pread(descriptor, 1, size - 1) != b"\n":
            data = b"\n" + data
        os.write(descriptor, data)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    with _listeners_lock:
        woken = list(_listeners.get(root, {}).values())
    for callback in woken:
        callback()


def _head(root: Path) -> tuple[Cursor, int] | None:
    """The cursor at the end of the journal and the position where its names begin; None with no journal."""
    try:
        descriptor = _open(root, os.O_RDONLY)
    except FileNotFoundError:
        return None
    try:
        return Cursor(_instance(descriptor, root / JOURNAL), os.fstat(descriptor).st_size), _HEADER_SIZE
    finally:
        os.close(descriptor)


def _answer(root: Path, after: Cursor | None, locked: bool) -> Answer | None:
    """The reply from the journal as it is now, or None when it holds names after ``after`` and the lock is not held."""
    head = _head(root)
    if head is None:
        return Changed(frozenset(), after) if after == _NONE else ReadAgain(_NONE)
    end, first = head
    if after is None or after.instance != end.instance or not first <= after.position <= end.position:
        return ReadAgain(end)
    if after.position == end.position:
        return Changed(frozenset(), end)
    if not locked:
        return None
    descriptor = _open(root, os.O_RDONLY)
    try:
        raw = os.pread(descriptor, end.position - after.position, after.position)
    finally:
        os.close(descriptor)
    return Changed(frozenset(raw.decode().split("\n")) - {""}, end)


def changes(root: Path, after: Cursor | None, shared_lock: Callable[[], AbstractContextManager[None]]) -> Answer:
    """The names appended after ``after``, as the feed contract asks.

    With nothing new this takes no lock. Otherwise it takes the Store's lock shared, so that a name it returns is
    one whose writer has finished, and reads under it.
    """
    if (answer := _answer(root, after, locked=False)) is not None:
        return answer
    with shared_lock():
        answer = _answer(root, after, locked=True)
    assert answer is not None
    return answer
