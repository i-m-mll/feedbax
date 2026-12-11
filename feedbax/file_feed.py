"""The file source: which files a backend has read changed, found from the operating system's file events.

A name is a file's absolute path as its reader names it; a link keeps its own name, and a change of its target is
a change of that name. The source holds each watched file's stamp and no content. ``read(names)`` stats the names
asked, which is the exact form of the source (feed rule 9). ``changes`` answers from a ``Journal`` that one watcher
thread fills: the operating system names a path in a watched directory, the source stats it, and appends the name
if its stamp differs from the one held. A directory is watched without its subdirectories, so writes elsewhere
under a watched root reach no Python code.

When the watcher fails, or is restarted because a watched directory was added, events may have been missed: the
source then stats every watched file once and appends those that differ, as a list after a watch begins.
"""

from __future__ import annotations

import logging
import os
import stat
from collections.abc import Callable, Iterable, Mapping
from functools import cache
from os import path as os_path
from threading import Event, Lock, Thread
from typing import Literal, Protocol
from uuid import uuid4

from feedbax.feeds import Answer, Cursor, Follower, Journal

_log = logging.getLogger(__name__)

type FileStamp = tuple[int, int, int, int]
type FileChange = tuple[int, str]


def file_stamp(info: os.stat_result) -> FileStamp:
    return info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _stamp(name: str) -> FileStamp | None:
    """The stamp of the regular file at ``name``, following links; None when there is none."""
    try:
        info = os.stat(name)
    except (FileNotFoundError, NotADirectoryError, PermissionError):
        return None
    return file_stamp(info) if stat.S_ISREG(info.st_mode) else None


class _Interrupt(Protocol):
    def is_set(self) -> bool: ...


class Watcher(Protocol):
    """An operating-system watch over directories, each without its subdirectories (`watchfiles`' ``RustNotify``)."""

    def watch(
        self, debounce_ms: int, step_ms: int, timeout_ms: int, stop_event: _Interrupt | None,
    ) -> set[FileChange] | Literal["signal", "stop", "timeout"]: ...

    def close(self) -> None: ...


def notify_watcher(directories: list[str]) -> Watcher:
    from watchfiles._rust_notify import RustNotify

    return RustNotify(directories, False, False, 50, False, False)


class _Either:
    def __init__(self, *events: Event):
        self._events = events

    def is_set(self) -> bool:
        return any(event.is_set() for event in self._events)


class FileFeed:
    """The file source of one backend process; its instance is new with each feed, so a cursor of an earlier
    process gets ``ReadAgain``."""

    def __init__(
        self, *, capacity: int = 4096, watcher: Callable[[list[str]], Watcher] = notify_watcher,
        debounce_ms: int = 20, step_ms: int = 5, retry_delay: float = 0.5, retry_limit: float = 30.0,
    ) -> None:
        self.journal = Journal(uuid4().hex, capacity)
        self._make_watcher = watcher
        self._debounce_ms = debounce_ms
        self._step_ms = step_ms
        self._retry_delay = retry_delay
        self._retry_limit = retry_limit
        self._lock = Lock()
        self._stamps: dict[str, FileStamp | None] = {}
        self._name_keys: dict[str, frozenset[str]] = {}
        self._keys: dict[str, set[str]] = {}
        self._folders: dict[str, str] = {}
        self._wanted: set[str] = set()
        self._started_over: frozenset[str] = frozenset()
        self._pending: frozenset[str] = frozenset()
        self._restart = Event()
        self._stopped = Event()
        self._thread: Thread | None = None

    def read(self, names: Iterable[str]) -> tuple[Mapping[str, FileStamp | None], Cursor]:
        """Stat ``names``, watch them from now on, and return their stamps with a cursor that follows the stats.

        A name whose stamp differs from the one held, or that is new in a followed folder, is appended as a change, so
        followers hear of it too, under every spelling of the file held, as followers know it by those.
        """
        stamps = {name: _stamp(name) for name in names}
        with self._lock:
            changed: dict[str, FileStamp | None] = {}
            for name, found in stamps.items():
                spellings = {other for key in _keys_of(name) for other in self._keys.get(key, ())} | (
                    {name} if name in self._stamps else set()
                )
                if spellings:
                    if any(self._stamps[other] != found for other in spellings):
                        changed |= dict.fromkeys(spellings | {name}, found)
                elif found is not None and os_path.realpath(os_path.dirname(name)) in self._folders:
                    changed[name] = found
            self._hold(stamps | changed)
        return stamps, self.journal.append(changed) if changed else self.journal.cursor

    def wrote(self, names: Iterable[str]) -> Cursor:
        """Record that this process wrote ``names``: each is a change, appended without waiting for its event."""
        stamps = {name: _stamp(name) for name in names}
        with self._lock:
            self._hold(stamps)
        return self.journal.append(stamps)

    def follow(self, folders: Iterable[str]) -> None:
        """Watch every file directly in ``folders``, so that a file added there is a change of its name too."""
        found: dict[str, FileStamp | None] = {}
        added = False
        for folder in folders:
            real = os_path.realpath(folder)
            with self._lock:
                if self._folders.get(real) == folder:
                    continue
                self._folders[real] = folder
                self._wanted.add(real)
            added = True
            found |= {name: _stamp(name) for name in _files(folder)}
        if added:
            with self._lock:
                self._hold(found)
                self._wake()

    def changes(self, after: Cursor | None, wait: float) -> Answer:
        return self.journal.changes(after, wait)

    def close(self) -> None:
        self._stopped.set()
        if self._thread is not None:
            self._thread.join()

    def __enter__(self) -> FileFeed:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _hold(self, stamps: Mapping[str, FileStamp | None]) -> None:
        for name in stamps.keys() - self._name_keys.keys():
            self._index(name, _keys_of(name))
        self._stamps.update(stamps)
        self._wake()

    def _index(self, name: str, keys: frozenset[str]) -> None:
        for key in self._name_keys.get(name, ()):
            if (held := self._keys.get(key)) is not None:
                held.discard(name)
                if not held:
                    del self._keys[key]
        self._name_keys[name] = keys
        for key in keys:
            self._keys.setdefault(key, set()).add(name)
            self._wanted.add(os_path.dirname(key))

    def _wake(self) -> None:
        """Start the watcher, or restart it when there is a directory to watch that it was not started over."""
        if not self._wanted <= self._started_over:
            self._restart.set()
        if self._thread is None and not self._stopped.is_set():
            self._thread = Thread(target=self._watch, name="file-feed", daemon=True)
            self._thread.start()

    def _watch(self) -> None:
        delay = self._retry_delay
        interrupt = _Either(self._stopped, self._restart)
        while not self._stopped.is_set():
            with self._lock:
                self._restart.clear()
                self._started_over = frozenset(self._wanted)
            watched = {directory: _existing(directory) for directory in self._started_over}
            with self._lock:
                self._pending = frozenset(directory for directory, found in watched.items() if found != directory)
            directories = sorted(set(watched.values()))
            try:
                watcher = self._make_watcher(directories)
            except Exception:
                _log.exception("Could not watch the files read; trying again in %.2f s", delay)
                self._stopped.wait(delay)
                delay = min(2 * delay, self._retry_limit)
                continue
            try:
                self._scan()
                while not interrupt.is_set():
                    answer = watcher.watch(self._debounce_ms, self._step_ms, 0, interrupt)
                    if isinstance(answer, set):
                        self._apply(answer)
                        delay = self._retry_delay
            except Exception:
                _log.exception("The file watcher failed; its events may be lost, so every watched file is read again")
                self._stopped.wait(delay)
                delay = min(2 * delay, self._retry_limit)
            finally:
                watcher.close()

    def _scan(self) -> None:
        with self._lock:
            names = set(self._stamps)
            folders = list(self._folders.values())
        for folder in folders:
            names.update(_files(folder))
        self._restat(names)

    def _apply(self, changes: set[FileChange]) -> None:
        paths = {path for _, path in changes}
        with self._lock:
            names = {name for path in paths for name in self._keys.get(path, ())}
            names.update(
                os_path.join(folder, os_path.basename(path))
                for path in paths if (folder := self._folders.get(os_path.dirname(path))) is not None
            )
            created = any(any(_within(pending, path) for path in paths) for pending in self._pending)
            links = [name for name in names if name in self._name_keys and len(self._name_keys[name]) > 1]
        retargeted = {name: keys for name in links if (keys := _keys_of(name)) != self._name_keys.get(name)}
        if created:
            self._restart.set()
        if retargeted:
            with self._lock:
                for name, keys in retargeted.items():
                    self._index(name, keys)
                self._wake()
        self._restat(names)

    def _restat(self, names: Iterable[str]) -> None:
        stamps = {name: _stamp(name) for name in names}
        with self._lock:
            changed = [name for name, found in stamps.items() if self._stamps.get(name, None) != found]
            self._stamps.update({name: stamps[name] for name in changed})
        if changed:
            self.journal.append(changed)


@cache
def process_files() -> tuple[FileFeed, Follower]:
    """The process's one file source and its one follower, started when first asked for."""
    files = FileFeed()
    follower = Follower(files.changes, files.journal.cursor, name="process-files")
    follower.start()
    return files, follower


def _keys_of(name: str) -> frozenset[str]:
    """The paths an event names when ``name`` changes: its own entry, and the file a link at it resolves to."""
    entry = os_path.join(os_path.realpath(os_path.dirname(name)), os_path.basename(name))
    return frozenset({entry, os_path.realpath(entry)})


def _files(folder: str) -> list[str]:
    try:
        with os.scandir(folder) as entries:
            return [os_path.join(folder, entry.name) for entry in entries if not entry.is_dir()]
    except (FileNotFoundError, NotADirectoryError):
        return []


def _existing(directory: str) -> str:
    while not os_path.isdir(directory):
        directory = os_path.dirname(directory)
    return directory


def _within(directory: str, path: str) -> bool:
    return directory == path or directory.startswith(path.rstrip(os_path.sep) + os_path.sep)
