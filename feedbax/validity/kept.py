"""Validity values a backend keeps under what they read: a result's decision, the observation of its traces' files,
and its notice.

A value reads the Store, through a `ResultView` that records the names of what it read; the first-party files the
receipt's traces name, through a catalog that records each file's digest; and, for a notice, the registry and
environment. It is used again while what it read reads the same. Its Store reads are verified by the Store's journal,
which the view follows when it begins. Its files are verified by the backend's file feed:
a value's files outside Feedbax are named to it when the value is computed, and a change the feed names drops the
values that read the file and tells the subscribers which requests' values went. A decision to reuse a result and a
command's status ask for their values ``exact``, which stats their files first.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from itertools import count
from os import path as os_path
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, cast
import weakref

from feedbax.contracts.code_validity import SourcePath
from feedbax.feeds import Answer, Changed, Follower
from feedbax.file_feed import FileFeed, FileHandle, FileStamp, process_files
from feedbax.validity.source import SourceCatalog, SourceFile

if TYPE_CHECKING:
    from feedbax.contracts.request_refs import RequestId
    from feedbax.result_accounts import ResultView, StoreRead
    from feedbax.validity.project_admission import ProjectValidity

type _File = tuple[Path, str, str]
"""A project root and a first-party file's scope and path."""
type _Digest = str | None | type[OSError]
"""A file's digest, None when it is absent, or OSError when it cannot be read."""
type Dropped = Mapping[Path, frozenset[RequestId]]
"""By project root, the requests some of whose kept values were dropped."""


@dataclass(frozen=True)
class _Kept:
    value: object
    store: StoreRead
    files: Mapping[_File, _Digest]
    names: frozenset[str]
    """The files of ``files`` outside Feedbax as the file feed names them."""
    environment: int | None
    root: Path
    request: RequestId


class _RecordingSources(SourceCatalog):
    """A request's catalog that records the digest of each file it is asked about."""

    def __init__(self, catalog: SourceCatalog, root: Path, read: dict[_File, _Digest]):
        self.roots = catalog.roots
        self._files = catalog._files
        self.digests = catalog.digests
        self._catalog = catalog
        self._root = root
        self.read_files = read

    def _record[T](self, source: SourcePath, read: Callable[[], T], digest: Callable[[T], str | None]) -> T:
        key = self._root, source.scope, source.path
        try:
            value = read()
        except OSError:
            self.read_files.setdefault(key, OSError)
            raise
        self.read_files.setdefault(key, digest(value))
        return value

    def read(self, source: SourcePath) -> SourceFile | None:
        return self._record(source, lambda: self._catalog.read(source), lambda file: file.sha256 if file else None)

    def file_digest(self, source: SourcePath) -> str | None:
        return self._record(source, lambda: self._catalog.file_digest(source), lambda digest: digest)


def _names(catalog: SourceCatalog, files: Iterable[_File]) -> frozenset[str]:
    """The names the file feed knows ``files`` by: each path under its root, for the files outside Feedbax."""
    return frozenset(
        os_path.join(root, path) for _, scope, path in files
        if scope != "feedbax" and (root := catalog.roots.get(scope)) is not None
    )


class KeptValidity:
    """One backend's validity values, shared by its checks, admissions, status reads and shown runs.

    ``files`` is the file feed the values' files are verified by, which this keeper follows and closes; by default
    the process's own, which is never closed. The keeper holds a file on the feed while a kept value reads it."""

    def __init__(self, files: FileFeed | None = None) -> None:
        self._lock = Lock()
        self._entries: dict[Hashable, _Kept] = {}
        self._readers: dict[str, set[Hashable]] = {}
        """By file name, the keys of the values that read it."""
        self._stamps: dict[str, FileStamp | None] = {}
        """By file name, its stamp when a value that reads it was last computed."""
        self._environments: dict[Hashable, int] = {}
        self._subscribers: dict[int, Callable[[Dropped], None]] = {}
        self._numbers = count()
        self._given = files
        self._files: FileHandle | None = None
        self._following = ExitStack()

    @property
    def files(self) -> FileHandle:
        """The keeper's handle on the file feed, followed from the first call on."""
        if (files := self._files) is not None:
            return files
        with self._lock:
            if self._files is None:
                if self._given is None:
                    feed, follower = process_files()
                else:
                    feed = self._given
                    follower = self._following.enter_context(Follower(
                        feed.changes, feed.journal.cursor, name="kept-validity-files",
                    ))
                told = weakref.WeakMethod(self._told)

                def tell(answer: Answer) -> None:
                    if (method := told()) is not None:
                        method(answer)

                self._following.enter_context(follower.subscribed(tell))
                handle = self._following.enter_context(feed.handle())
                weakref.finalize(self, self._following.close)
                self._files = handle
            return self._files

    def close(self) -> None:
        """Stop following a feed given to this keeper, and close it."""
        self._following.close()
        if self._given is not None:
            self._given.close()

    @contextmanager
    def subscribed(self, callback: Callable[[Dropped], None]) -> Iterator[None]:
        """While entered, ``callback`` is told the requests whose values a changed file dropped."""
        with self._lock:
            number = next(self._numbers)
            self._subscribers[number] = callback
        try:
            yield
        finally:
            with self._lock:
                del self._subscribers[number]

    def environment(self, observer: ProjectValidity) -> int:
        """Name what ``observer`` reads of the registry and environment by a number, equal for equal readings."""
        environment = observer.environment_key
        with self._lock:
            return self._environments.setdefault(environment, len(self._environments))

    def _told(self, answer: Answer) -> None:
        """Drop the values that read a file the feed names, unless the feed's stamp of it is the one they were read at,
        as when an exact read here appended the change after reading it again."""
        if isinstance(answer, Changed):
            with self._lock:
                dropped, released = self._forget(
                    name for name in answer.names
                    if name not in answer.values or name not in self._stamps
                    or self._stamps[name] != answer.values[name]
                )
                self._release(released)
            self._tell(dropped)
        else:
            with self._lock:
                names = tuple(self._stamps)
            self._verify(names)

    def _verify(self, names: Iterable[str]) -> bool:
        """Stat ``names`` and drop the values that read one whose stamp has changed; whether any was dropped."""
        stamps, _ = self.files.read(names)
        with self._lock:
            dropped, released = self._forget(
                name for name, stamp in stamps.items() if name in self._stamps and self._stamps[name] != stamp
            )
            self._release(released)
        self._tell(dropped)
        return bool(dropped)

    def _forget(self, names: Iterable[str]) -> tuple[dict[Path, set[RequestId]], list[str]]:
        """Drop the values that read ``names``: by root, the requests dropped, and the files no kept value reads now."""
        dropped: dict[Path, set[RequestId]] = {}
        released: list[str] = []
        for name in names:
            self._stamps.pop(name, None)
            for key in tuple(self._readers.get(name, ())):
                if (kept := self._entries.pop(key, None)) is not None:
                    dropped.setdefault(kept.root, set()).add(kept.request)
                    released += self._unread(key, kept.names)
        return dropped, released

    def _unread(self, key: Hashable, names: Iterable[str]) -> list[str]:
        """Stop counting the value at ``key`` among the readers of ``names``; those no value reads now."""
        released = []
        for name in names:
            readers = self._readers.get(name)
            if readers is None:
                continue
            readers.discard(key)
            if not readers:
                del self._readers[name]
                self._stamps.pop(name, None)
                released.append(name)
        return released

    def _release(self, names: list[str]) -> None:
        """Let the feed stop watching ``names``, which no kept value reads; under the keeper's lock, so that no value
        reads one again meanwhile."""
        if names:
            assert self._files is not None, "A kept value read its files through the keeper's handle."
            self._files.release(names)

    def _tell(self, dropped: Mapping[Path, set[RequestId]]) -> None:
        if not dropped:
            return
        with self._lock:
            told = list(self._subscribers.values())
        frozen = {root: frozenset(requests) for root, requests in dropped.items()}
        for callback in told:
            callback(frozen)

    def keep[T](
        self, view: ResultView, key: Hashable, compute: Callable[[SourceCatalog], T], *,
        sources: SourceCatalog, root: Path, request: RequestId, environment: int | None = None, exact: bool = False,
    ) -> T:
        """``compute``'s value for ``request``'s result with the catalog it is to read, kept by ``key`` and, when it
        reads the registry and environment, by their ``environment``. ``sources`` is the catalog of the caller, which
        is told every file the value read whether it is computed or kept. An ``exact`` value has its files statted
        before a kept one is used."""
        kept = self._entries.get(key)
        if kept is not None and exact and kept.names and self._verify(kept.names):
            kept = None
        if kept is not None and kept.environment == environment and view.current(kept.store):
            view.store.reuse(kept.store.names)
            if isinstance(sources, _RecordingSources):
                for file, digest in kept.files.items():
                    sources.read_files.setdefault(file, digest)
            return cast(T, kept.value)
        read: dict[_File, _Digest] = {}
        catalog = _RecordingSources(sources, root, read)
        with view.recorded() as stamp:
            value = compute(catalog)
        if stamp.value is None:
            return value
        names = _names(sources, read)
        stamps, _ = self.files.read(names) if names else ({}, None)
        kept = _Kept(value, stamp.value, read, names, environment, root, request)
        with self._lock:
            dropped, released = self._forget(
                name for name, found in stamps.items() if name in self._stamps and self._stamps[name] != found
            )
            if (previous := self._entries.get(key)) is not None:
                released += self._unread(key, previous.names)
            self._entries[key] = kept
            self._stamps.update(stamps)
            for name in names:
                self._readers.setdefault(name, set()).add(key)
            self._release([name for name in released if name not in names])
        self._tell(dropped)
        return value
