"""The files a project's compile reads through its file readers: where each is, and what each holds now.

A recorded read names a file the way a receipt does, by scope and path under the project's source roots, or by its
absolute path under none; the file feed names it by its absolute path. The process keeps one digest per file a compile
read, from the first time it is asked until the process's file feed names the file: a digest asked for again in
between is answered without reading the file, and one asked for after reads the file's stamp from the feed, which
watches it from then on, and hashes it once per change, or not at all when Studio's cache folder holds the digest of
its path and stamp from an earlier process. A file the project's readers may not read (outside their
authority, or in the Store) is observed as such, as the readers refuse it.
"""

from __future__ import annotations

from collections import deque
from contextlib import ExitStack
from functools import cache
import os
from pathlib import Path
import stat
from threading import Lock

from feedbax.contracts.code_validity import SourcePath
from feedbax.contracts.project_resolution import FileFailure, FileObservation, FileRead
from feedbax.feeds import Answer, Changed
from feedbax.file_feed import FileFeed, process_files
from feedbax.persistence.receipt_summaries import ReceiptSummaries
from feedbax.validity.occurrence import DigestTable, stamped_sha256
from feedbax.validity.source import source_catalog


_NEWS = 4096
"""How many of the feed's answers a reader can ask what changed since."""


class FileDigests:
    """Each file's digest, kept from the time it is first asked for until the file feed names the file."""

    def __init__(self, files: FileFeed, table: DigestTable | None = None) -> None:
        self._files = files
        self._table = table
        self._lock = Lock()
        self._digests: dict[str, FileObservation] = {}
        self._changed: dict[str, int] = {}
        """By name, the position at which the feed last named it."""
        self._position = 0
        self._everything = 0
        """The position at which the feed last said to read everything again."""
        self._news: deque[frozenset[str]] = deque(maxlen=_NEWS)
        """The names of each of the latest answers, the last at ``_position``."""

    @property
    def position(self) -> int:
        """Where the feed's news stands: every change after it is named by `changed_after`."""
        with self._lock:
            return self._position

    def told(self, answer: Answer) -> None:
        """Take the feed's ``answer``: drop the digests of the files it names, or all of them."""
        with self._lock:
            self._position += 1
            if isinstance(answer, Changed):
                self._news.append(answer.names)
                for name in answer.names:
                    self._changed[name] = self._position
                    self._digests.pop(name, None)
            else:
                self._news.append(frozenset())
                self._everything = self._position
                self._digests.clear()

    def changed_after(self, position: int) -> frozenset[str] | None:
        """Every name the feed has named after ``position``; None when it said to read everything again since, or
        when its news no longer reaches back that far."""
        with self._lock:
            if self._everything > position or self._position - position > len(self._news):
                return None
            after = self._position - position
            return frozenset().union(*(self._news[-index] for index in range(1, after + 1))) if after else frozenset()

    def watch(self, name: str) -> None:
        """Have the file feed watch the file at absolute path ``name`` from now on."""
        self._files.read((name,))

    def observe(self, name: str) -> FileObservation:
        """The SHA-256 of the file at absolute path ``name``, or why it cannot be read."""
        with self._lock:
            if name in self._digests:
                return self._digests[name]
            before = self._position
        self._files.read((name,))
        observed = _observe(name, self._table)
        with self._lock:
            if self._everything <= before and self._changed.get(name, 0) <= before:
                self._digests[name] = observed
        return observed


@cache
def process_digests() -> FileDigests:
    """The process's file digests, which follow its file feed."""
    files, follower = process_files()
    digests = FileDigests(files, ReceiptSummaries.studio())
    _subscriptions.enter_context(follower.subscribed(digests.told))
    return digests


_subscriptions = ExitStack()
"""The subscriptions held for the process's life."""


def _observe(name: str, table: DigestTable | None) -> FileObservation:
    path = Path(name)
    try:
        info = path.stat()
        return stamped_sha256(path, info, table) if stat.S_ISREG(info.st_mode) else FileFailure.UNREADABLE
    except (FileNotFoundError, NotADirectoryError):
        return FileFailure.ABSENT
    except OSError:
        return FileFailure.UNREADABLE


class ProjectFiles:
    """The files the readers of the project at ``root`` name, located under the project's source roots, and read
    under the authority its file readers apply: within ``authority`` when there is one, and outside its ``store``."""

    def __init__(
        self, root: Path, store: Path, *, authority: Path | None = None, digests: FileDigests | None = None,
    ) -> None:
        self.root = root
        self.store = store
        self.authority = authority
        self._catalog = source_catalog(root)
        self._digests = digests if digests is not None else process_digests()

    @property
    def position(self) -> int:
        return self._digests.position

    def locate(self, name: str) -> FileRead:
        """The file ``name`` names, which the file feed watches from now on: a reader reads it after this returns."""
        named = Path(os.path.abspath(self.root / name))
        file = self._catalog.locate(named) or named
        if (feed_name := self.name(file)) is not None:
            self._digests.watch(feed_name)
        return file

    def name(self, file: FileRead) -> str | None:
        """The file feed's name for ``file``; None for a scope this project has no root for."""
        if isinstance(file, SourcePath):
            root = self._catalog.roots.get(file.scope)
            return str(root / file.path) if root is not None else None
        return str(file)

    def observe(self, file: FileRead) -> FileObservation:
        name = self.name(file)
        if name is None:
            return FileFailure.ABSENT
        target = Path(os.path.realpath(name))
        if self.authority is not None and not target.is_relative_to(self.authority) or target.is_relative_to(self.store):
            return FileFailure.OUTSIDE
        return self._digests.observe(name)

    def changed_after(self, position: int) -> frozenset[str] | None:
        """Every file the file feed has named after ``position``, by its feed name; None when any may have changed."""
        return self._digests.changed_after(position)

    def file(self, name: str) -> FileRead:
        """The file the feed names ``name``, as a recorded read names it."""
        named = Path(name)
        return self._catalog.locate(named) or named
