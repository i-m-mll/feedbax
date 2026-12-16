"""The file source: which files a backend's readers have read changed, found from the operating system's file events.

A name is a file's absolute path as its reader names it; a link keeps its own name, and a change of its target is
a change of that name. The source holds each watched file's stamp and no content. A reader reads through a
``FileHandle``: ``read(names)`` stats the names asked, which is the exact form of the source (feed rule 9).
``changes`` answers from a ``Journal`` that the watchers' threads fill: the operating system names a path, the
source looks its directory up among the watched directories, and only for a watched one stats the path and appends
its name if its stamp differs from the one held.

What is watched belongs to the handles that asked for it, and leaves the source with the last of them. A handle may
declare a root, a tree it reads in: the source keeps one recursive operating-system watcher per live root, and a
directory read under a live root is watched by adding it to a set. A watched directory under no live root is watched
alone. A watcher is started before the first stat of a name it covers, so nothing is missed between the read and the
watch; when a watcher fails, events may have been lost, and the source stats that watcher's files once.
"""

from __future__ import annotations

import logging
import os
import stat
import weakref
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import cache
from os import path as os_path
from threading import Event, Lock, Thread, get_ident
from typing import Literal, Protocol
from uuid import uuid4

from feedbax.feeds import Answer, Cursor, Follower, Journal

_log = logging.getLogger(__name__)

type FileStamp = tuple[int, int, int, int]
type FileChange = tuple[int, str]
_MODIFIED = 2
"""The change of a path that was neither added nor removed, as `watchfiles` numbers it."""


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
    """An operating-system watch over one directory, with its subdirectories when recursive (`watchfiles`'
    ``RustNotify``)."""

    def watch(
        self, debounce_ms: int, step_ms: int, timeout_ms: int, stop_event: _Interrupt | None,
    ) -> set[FileChange] | Literal["signal", "stop", "timeout"]: ...

    def close(self) -> None: ...


type MakeWatcher = Callable[[str, bool], Watcher]
"""Watch the directory at a path, recursively or not."""


def notify_watcher(directory: str, recursive: bool) -> Watcher:
    from watchfiles._rust_notify import RustNotify

    return RustNotify([directory], False, False, 50, recursive, False)


@dataclass(frozen=True, slots=True)
class _Keys:
    """The paths an event names when a name changes: its entry, in its directory resolved, and the file a link at it
    resolves to."""

    entry: str
    target: str

    @property
    def paths(self) -> frozenset[str]:
        return frozenset((self.entry, self.target))

    @property
    def directories(self) -> frozenset[str]:
        return frozenset((os_path.dirname(self.entry), os_path.dirname(self.target)))


def _keys_of(name: str) -> _Keys:
    entry = os_path.join(os_path.realpath(os_path.dirname(name)), os_path.basename(name))
    return _Keys(entry, os_path.realpath(entry))


@dataclass(eq=False)
class _Holdings:
    """What one handle holds of the source."""

    names: set[str] = field(default_factory=set)
    folders: set[str] = field(default_factory=set)
    """The resolved paths of the folders it follows."""
    root: _Watch | None = None


class FileHandle:
    """A reader's hold on the file source. What it reads, writes and follows is watched until it is closed, or
    collected unclosed, unless another handle holds it too."""

    def __init__(self, feed: FileFeed, holdings: _Holdings) -> None:
        self._feed = feed
        self._holdings = holdings
        self._release = weakref.finalize(self, feed._release, holdings)

    @property
    def journal(self) -> Journal:
        return self._feed.journal

    def read(self, names: Iterable[str]) -> tuple[Mapping[str, FileStamp | None], Cursor]:
        """Stat ``names``, watch them from now on, and return their stamps with a cursor that follows the stats.

        A name whose stamp differs from the one held, or that is new in a followed folder, is appended as a change, so
        followers hear of it too, under every spelling of the file held, as followers know it by those.
        """
        return self._feed._read(self._holdings, names)

    def wrote(self, names: Iterable[str]) -> Cursor:
        """Record that this process wrote ``names``: each is a change, appended without waiting for its event."""
        return self._feed._wrote(self._holdings, names)

    def follow(self, folders: Iterable[str]) -> None:
        """Watch every file directly in ``folders``, so that a file added there is a change of its name too."""
        self._feed._follow(self._holdings, folders)

    def release(self, names: Iterable[str]) -> None:
        """Stop holding ``names``; those no other handle holds leave the source."""
        self._feed._release_names(self._holdings, names)

    def close(self) -> None:
        self._release()

    def __enter__(self) -> FileHandle:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class _Watch:
    """One operating-system watcher and the thread that waits on it: over a declared root, recursively, or over one
    directory under no live root. A path that does not exist yet is waited for from its nearest existing ancestor."""

    def __init__(self, feed: FileFeed, path: str, recursive: bool) -> None:
        self.path = path
        self.recursive = recursive
        self.holders = 0
        self.directories: set[str] = set()
        """The watched directories this watcher covers."""
        self._feed = feed
        self._stopped = Event()
        self._missing: str | None = None
        self._thread: Thread | None = None
        if feed._closed:
            self._stopped.set()
            return
        watcher = self._make()
        self._thread = Thread(target=self._run, args=(watcher,), name="file-feed", daemon=True)
        self._thread.start()

    def _make(self) -> Watcher | None:
        existing = _existing(self.path)
        self._missing = None if existing == self.path else self.path
        try:
            return self._feed._make_watcher(existing, self.recursive and self._missing is None)
        except Exception:
            _log.exception("Could not watch %s", self.path)
            return None

    def close(self) -> None:
        self._stopped.set()

    def join(self) -> None:
        if self._thread is not None:
            self._thread.join()

    def _run(self, watcher: Watcher | None) -> None:
        feed = self._feed
        delay = feed._retry_delay
        while not self._stopped.is_set():
            if watcher is None:
                if (watcher := self._make()) is None:
                    self._stopped.wait(delay)
                    delay = min(2 * delay, feed._retry_limit)
                    continue
                feed._scan(self)
            try:
                while not self._stopped.is_set():
                    answer = watcher.watch(feed._debounce_ms, feed._step_ms, 0, self._stopped)
                    if isinstance(answer, set):
                        delay = feed._retry_delay
                        feed._apply(answer)
                        if self._created(answer):
                            break
            except Exception:
                _log.exception("The watcher of %s failed; its events may be lost, so its files are read again", self.path)
                self._stopped.wait(delay)
                delay = min(2 * delay, feed._retry_limit)
            finally:
                watcher.close()
                watcher = None
        feed._watch_ended(self)

    def _created(self, changes: set[FileChange]) -> bool:
        """Whether the path waited for, or one of its ancestors, was made."""
        missing = self._missing
        return missing is not None and any(_within(missing, path) for _, path in changes)


class _SourceLock:
    """The source's lock, which knows the thread inside it. The garbage collector can run a reader's finalizer, which
    releases what the reader held, on a thread already inside the lock; that release waits in ``deferred`` and is
    applied before the thread leaves, as the lock is not reentrant and the state it guards is mid-change."""

    def __init__(self, apply: Callable[[_Holdings], None]) -> None:
        self._lock = Lock()
        self._apply = apply
        self._owner: int | None = None
        self.deferred: list[_Holdings] = []

    def held_here(self) -> bool:
        return self._owner == get_ident()

    def __enter__(self) -> None:
        self._lock.acquire()
        self._owner = get_ident()

    def __exit__(self, *exc: object) -> None:
        try:
            while self.deferred:
                self._apply(self.deferred.pop())
        finally:
            self._owner = None
            self._lock.release()


class FileFeed:
    """The file source of one backend process; its instance is new with each feed, so a cursor of an earlier
    process gets ``ReadAgain``."""

    def __init__(
        self, *, capacity: int = 4096, watcher: MakeWatcher = notify_watcher,
        debounce_ms: int = 20, step_ms: int = 5, retry_delay: float = 0.5, retry_limit: float = 30.0,
    ) -> None:
        self.journal = Journal(uuid4().hex, capacity)
        self._make_watcher = watcher
        self._debounce_ms = debounce_ms
        self._step_ms = step_ms
        self._retry_delay = retry_delay
        self._retry_limit = retry_limit
        self._lock = _SourceLock(self._release_held)
        self._closed = False
        self._stamps: dict[str, FileStamp | None] = {}
        self._name_keys: dict[str, _Keys] = {}
        self._holders: Counter[str] = Counter()
        """By name, the handles that hold it; a name held by none is watched only for a followed folder."""
        self._keys: dict[str, set[str]] = {}
        """By path an event may name, the names it changes."""
        self._folders: dict[str, str] = {}
        """By resolved path, a followed folder as its first follower named it."""
        self._folder_holders: Counter[str] = Counter()
        self._directories: Counter[str] = Counter()
        """By resolved path, the names and folders that need the directory watched."""
        self._directory_keys: dict[str, set[str]] = {}
        """By watched directory, the paths of ``_keys`` in it."""
        self._covers: dict[str, _Watch] = {}
        """By watched directory, the watcher that reports its events."""
        self._roots: dict[str, _Watch] = {}
        self._strays: dict[str, _Watch] = {}
        """By directory under no live root, the watcher of that directory alone."""
        self._ending: set[_Watch] = set()

    def handle(self, root: str | None = None) -> FileHandle:
        """A new hold on the source; given a ``root``, the tree under it is watched while the handle is open."""
        holdings = _Holdings()
        if root is not None:
            with self._lock:
                holdings.root = self._open_root(os_path.realpath(root))
        return FileHandle(self, holdings)

    def watches(self) -> frozenset[str]:
        """The paths of the live operating-system watchers: the live roots, and directories watched alone."""
        with self._lock:
            return frozenset(self._roots) | frozenset(self._strays)

    def changes(self, after: Cursor | None, wait: float) -> Answer:
        return self.journal.changes(after, wait)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            watches = {*self._roots.values(), *self._strays.values(), *self._ending}
            self._roots.clear()
            self._strays.clear()
        for watch in watches:
            watch.close()
        for watch in watches:
            watch.join()

    def __enter__(self) -> FileFeed:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _read(self, holdings: _Holdings, names: Iterable[str]) -> tuple[Mapping[str, FileStamp | None], Cursor]:
        with self._lock:
            asked = {name: self._name_keys.get(name) or _keys_of(name) for name in dict.fromkeys(names)}
            before = {
                name: {other for key in keys.paths for other in self._keys.get(key, ())}
                | ({name} if name in self._stamps else set())
                for name, keys in asked.items()
            }
            self._hold(holdings, asked)
            stamps = {name: _stamp(name) for name in asked}
            changed: dict[str, FileStamp | None] = {}
            for name, found in stamps.items():
                if spellings := before[name]:
                    if any(self._stamps.get(other) != found for other in spellings):
                        changed |= dict.fromkeys(spellings | {name}, found)
                elif found is not None and os_path.dirname(asked[name].entry) in self._folders:
                    changed[name] = found
            self._stamps.update(stamps | changed)
        return stamps, self.journal.append(changed) if changed else self.journal.cursor

    def _wrote(self, holdings: _Holdings, names: Iterable[str]) -> Cursor:
        with self._lock:
            asked = {name: self._name_keys.get(name) or _keys_of(name) for name in dict.fromkeys(names)}
            self._hold(holdings, asked)
            stamps = {name: _stamp(name) for name in asked}
            self._stamps.update(stamps)
        return self.journal.append(stamps)

    def _follow(self, holdings: _Holdings, folders: Iterable[str]) -> None:
        with self._lock:
            added = []
            for folder in folders:
                real = os_path.realpath(folder)
                if real in holdings.folders:
                    continue
                holdings.folders.add(real)
                self._folder_holders[real] += 1
                if real not in self._folders:
                    self._folders[real] = folder
                    self._need(real)
                    added.append(folder)
            files = {name: _keys_of(name) for folder in added for name in _files(folder)}
            for name, keys in files.items():
                if name not in self._name_keys:
                    self._index(name, keys)
            self._stamps.update({name: _stamp(name) for name in files})

    def _hold(self, holdings: _Holdings, asked: Mapping[str, _Keys]) -> None:
        """Hold ``asked`` for ``holdings``, watching their directories before anything stats them."""
        for name, keys in asked.items():
            if name not in self._name_keys:
                self._index(name, keys)
            if name not in holdings.names:
                holdings.names.add(name)
                self._holders[name] += 1

    def _index(self, name: str, keys: _Keys) -> None:
        if (previous := self._name_keys.get(name)) is not None:
            self._unindex(name, previous)
        self._name_keys[name] = keys
        for directory in keys.directories:
            self._need(directory)
        for key in keys.paths:
            self._keys.setdefault(key, set()).add(name)
            self._directory_keys.setdefault(os_path.dirname(key), set()).add(key)

    def _unindex(self, name: str, keys: _Keys) -> None:
        for key in keys.paths:
            held = self._keys[key]
            held.discard(name)
            if not held:
                del self._keys[key]
                in_directory = self._directory_keys[directory := os_path.dirname(key)]
                in_directory.discard(key)
                if not in_directory:
                    del self._directory_keys[directory]
        for directory in keys.directories:
            self._unneed(directory)

    def _need(self, directory: str) -> None:
        self._directories[directory] += 1
        if self._directories[directory] == 1:
            self._cover(directory)

    def _unneed(self, directory: str) -> None:
        self._directories[directory] -= 1
        if not self._directories[directory]:
            del self._directories[directory]
            watch = self._covers.pop(directory)
            watch.directories.discard(directory)
            if self._strays.get(directory) is watch:
                del self._strays[directory]
                self._end(watch)

    def _cover(self, directory: str) -> None:
        """Have the directory reported by the live root it is under, or else by a watcher of its own."""
        watch = self._root_over(directory)
        if watch is None:
            watch = self._strays[directory] = _Watch(self, directory, recursive=False)
        watch.directories.add(directory)
        self._covers[directory] = watch

    def _root_over(self, directory: str) -> _Watch | None:
        while True:
            if (root := self._roots.get(directory)) is not None:
                return root
            parent = os_path.dirname(directory)
            if parent == directory:
                return None
            directory = parent

    def _open_root(self, path: str) -> _Watch:
        root = self._roots.get(path)
        if root is None:
            root = self._roots[path] = _Watch(self, path, recursive=True)
            for directory, stray in list(self._strays.items()):
                if _within(directory, path):
                    del self._strays[directory]
                    root.directories.add(directory)
                    self._covers[directory] = root
                    self._end(stray)
        root.holders += 1
        return root

    def _close_root(self, root: _Watch) -> None:
        root.holders -= 1
        if root.holders:
            return
        del self._roots[root.path]
        for directory in root.directories:
            self._cover(directory)
        self._end(root)

    def _end(self, watch: _Watch) -> None:
        self._ending.add(watch)
        watch.close()

    def _watch_ended(self, watch: _Watch) -> None:
        with self._lock:
            self._ending.discard(watch)

    def _release(self, holdings: _Holdings) -> None:
        if self._lock.held_here():
            self._lock.deferred.append(holdings)
            return
        with self._lock:
            self._release_held(holdings)

    def _release_held(self, holdings: _Holdings) -> None:
        if self._closed:
            return
        self._drop_names(holdings, set(holdings.names))
        for real in holdings.folders:
            self._folder_holders[real] -= 1
            if not self._folder_holders[real]:
                del self._folder_holders[real]
                del self._folders[real]
                for key in list(self._directory_keys.get(real, ())):
                    for name in list(self._keys.get(key, ())):
                        if not self._kept(name):
                            self._drop(name)
                self._unneed(real)
        holdings.folders.clear()
        if (root := holdings.root) is not None:
            holdings.root = None
            self._close_root(root)

    def _release_names(self, holdings: _Holdings, names: Iterable[str]) -> None:
        with self._lock:
            self._drop_names(holdings, holdings.names.intersection(names))

    def _drop_names(self, holdings: _Holdings, names: set[str]) -> None:
        for name in names:
            holdings.names.discard(name)
            self._holders[name] -= 1
            if not self._holders[name]:
                del self._holders[name]
                if not self._kept(name):
                    self._drop(name)

    def _kept(self, name: str) -> bool:
        return name in self._holders or os_path.dirname(self._name_keys[name].entry) in self._folders

    def _drop(self, name: str) -> None:
        self._stamps.pop(name, None)
        self._unindex(name, self._name_keys.pop(name))

    def _scan(self, watch: _Watch) -> None:
        """Stat every file ``watch`` covers once, after it may have lost events."""
        with self._lock:
            names, folders = self._in_directories(watch.directories)
        self._restat(names.union(*map(_files, folders)))

    def _in_directories(self, directories: Iterable[str]) -> tuple[set[str], set[str]]:
        """The names the source holds in watched ``directories``, and the folders followed at them."""
        directories = list(directories)
        return (
            {name for directory in directories for key in self._directory_keys.get(directory, ()) for name in self._keys[key]},
            {folder for directory in directories if (folder := self._folders.get(directory)) is not None},
        )

    def _apply(self, changes: set[FileChange]) -> None:
        """Stat the names that ``changes`` name in watched directories, after nothing but a lookup for the others. A
        watched directory that came to or left its path changes every name in it and in the watched ones under it:
        the operating system tells of the directory alone."""
        with self._lock:
            moved = {path for change, path in changes if change != _MODIFIED and path in self._covers}
            names, folders = self._in_directories(
                directory for path in moved for directory in self._covers[path].directories if _within(directory, path)
            )
            for _, path in changes:
                directory = os_path.dirname(path)
                if directory not in self._covers:
                    continue
                names.update(self._keys.get(path, ()))
                if (folder := self._folders.get(directory)) is not None:
                    names.add(os_path.join(folder, os_path.basename(path)))
            links = [name for name in names if (keys := self._name_keys.get(name)) is not None and keys.entry != keys.target]
        retargeted = {name: keys for name in links if (keys := _keys_of(name)) != self._name_keys.get(name)}
        if retargeted:
            with self._lock:
                for name, keys in retargeted.items():
                    if name in self._name_keys:
                        self._index(name, keys)
        self._restat(names.union(*map(_files, folders)))

    def _restat(self, names: Iterable[str]) -> None:
        with self._lock:
            stamps = {name: _stamp(name) for name in names if name in self._name_keys or self._in_folder(name)}
            changed = [name for name, found in stamps.items() if self._stamps.get(name) != found]
            for name in changed:
                if name not in self._name_keys:
                    self._index(name, _keys_of(name))
                self._stamps[name] = stamps[name]
        if changed:
            self.journal.append(changed)

    def _in_folder(self, name: str) -> bool:
        return os_path.realpath(os_path.dirname(name)) in self._folders


@cache
def process_files() -> tuple[FileFeed, Follower]:
    """The process's one file source and its one follower, started when first asked for."""
    files = FileFeed()
    follower = Follower(files.changes, files.journal.cursor, name="process-files")
    follower.start()
    return files, follower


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
    """Whether ``path`` is ``directory`` or one of its ancestors."""
    return directory == path or directory.startswith(path.rstrip(os_path.sep) + os_path.sep)
