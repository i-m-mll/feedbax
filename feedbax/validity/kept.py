"""Validity values a backend keeps under what they read: a result's decision, the observation of its traces' files,
and its notice.

A value reads the Store, through a `ResultView` that records its index entries and files; the first-party files the
receipt's traces name, through a catalog that records each file's digest; and, for a notice, the registry and
environment. It is used again while what it read reads the same. A request looks at each file some value read once,
however many values read it, and a changed file drops only the values that read it.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, cast

from feedbax.contracts.code_validity import SourcePath
from feedbax.validity.source import SourceCatalog, SourceFile

if TYPE_CHECKING:
    from feedbax.result_accounts import ResultView, StoreStamp
    from feedbax.validity.project_admission import ProjectValidity

type _File = tuple[Path, str, str]
"""A project root and a first-party file's scope and path."""
type _Digest = str | None | type[OSError]
"""A file's digest, None when it is absent, or OSError when it cannot be read."""


@dataclass(frozen=True)
class _Kept:
    value: object
    store: StoreStamp
    files: Mapping[_File, _Digest]
    environment: int | None


class _RecordingSources(SourceCatalog):
    """A request's catalog that records the digest of each file it is asked about."""

    def __init__(self, catalog: SourceCatalog, root: Path, read: dict[_File, _Digest]):
        self.roots = catalog.roots
        self._files = catalog._files
        self._digests = catalog._digests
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


def _digest(catalog: SourceCatalog, scope: str, path: str) -> _Digest:
    try:
        return catalog.file_digest(SourcePath(scope=scope, path=path))
    except OSError:
        return OSError


class KeptValidity:
    """One backend's validity values, shared by its checks, admissions, status reads and shown runs."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._entries: dict[Hashable, _Kept] = {}
        self._readers: dict[_File, set[Hashable]] = {}
        self._digests: dict[_File, _Digest] = {}
        self._environments: dict[Hashable, int] = {}

    def begin(self, observer: ProjectValidity) -> None:
        """Drop the values that read a file of ``observer``'s project that has changed since it was last looked at.

        Called once per request, before its first value."""
        root = observer.root
        with self._lock:
            files = [(key, digest) for key, digest in self._digests.items() if key[0] == root]
        catalog = observer.sources
        changed = [key for key, before in files if _digest(catalog, key[1], key[2]) != before]
        if changed:
            with self._lock:
                for key in changed:
                    self._forget(key)

    def environment(self, observer: ProjectValidity) -> int:
        """Name what ``observer`` reads of the registry and environment by a number, equal for equal readings."""
        environment = observer.environment_key
        with self._lock:
            return self._environments.setdefault(environment, len(self._environments))

    def _forget(self, file: _File) -> None:
        for entry in self._readers.pop(file, ()):
            self._entries.pop(entry, None)
        self._digests.pop(file, None)

    def keep[T](
        self, view: ResultView, key: Hashable, compute: Callable[[SourceCatalog], T], *,
        sources: SourceCatalog, root: Path, environment: int | None = None,
    ) -> T:
        """``compute``'s value with the catalog it is to read, kept by ``key`` and, when it reads the registry and
        environment, by their ``environment``. ``sources`` is the catalog of the caller, which is told every file the
        value read whether it is computed or kept."""
        kept = self._entries.get(key)
        if kept is not None and kept.environment == environment and view.unchanged(kept.store):
            view.store.reuse(kept.store.sources)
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
        kept = _Kept(value, stamp.value, read, environment)
        with self._lock:
            if (previous := self._entries.get(key)) is not None:
                for file in previous.files:
                    self._readers.get(file, set()).discard(key)
            self._entries[key] = kept
            for file, digest in read.items():
                if self._digests.get(file, digest) != digest:
                    self._forget(file)
                self._digests[file] = digest
                self._readers.setdefault(file, set()).add(key)
        return value
