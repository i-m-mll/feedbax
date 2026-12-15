"""Caches: folders whose entries can each be made again, kept under a cap by removing the least recently used.

A cache is a folder and a kind: its cap and what an entry is. An entry's modification time is its last use: a write
sets it, and a read sets it with `touch`. A writer adds what it wrote to a running total kept in its process; when the
total passes the cap, `collect` lists the folder and removes entries, least recently used first, until nine tenths of
the cap remain, so that the writes after it do not each list the folder. No interval is polled.

An entry a live writer holds is skipped: one that holds a temporary file of a running process (named by `stage`), and
one the cache's `held` names. A temporary file of a process that has ended is removed. A name that starts with a dot is
work in progress of another kind and is neither listed nor removed.

The Host bootstrap loads this module from the installed files into a project's interpreter, so it imports only the
standard library.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
import contextlib
from dataclasses import dataclass, field
import fcntl
import os
from pathlib import Path
import re
import secrets
import shutil
import threading


@dataclass(frozen=True)
class Kind:
    """A cache's cap in bytes, and what an entry is: a name ending in ``suffix``, ``depth`` folders below the
    cache's."""

    cap: int
    depth: int = 1
    suffix: str = ""


JAX = Kind(1 << 30, suffix="-cache")
"""The JAX compilation cache: one file per compiled program."""
KEPT_COMPILES = Kind(4 << 30, depth=2)
"""Studio's kept compile results, over all projects: ``<project>/<code key>/``."""
KEPT_STORE_READS = Kind(4 << 30, depth=2)
"""What backends read of each Store: ``<Store key>/<code key>/``."""
SNAPSHOTS = Kind(2 << 30, depth=2)
"""Sealed project snapshots and Feedbax wheels for remote sessions: ``<name key>/<sha256>/``, ``feedbax/<commit>/``."""
FRAMES = Kind(256 << 20, suffix=".json")
"""The Host's latest frame of each Train job."""
LOG_CAP = 8 << 20
"""A log larger than this when its launcher opens it is moved aside, replacing the one moved aside before it."""

_KEEP = 0.9
_TEMPORARY = re.compile(r"\.(\d+)\.[0-9a-f]+\.tmp$")
_totals: dict[Path, int] = {}
_totals_lock = threading.Lock()


@dataclass(frozen=True)
class Cache:
    directory: Path
    kind: Kind
    held: Callable[[], Collection[Path]] = field(default=lambda: ())
    """The entries a writer in another process holds, which `collect` skips."""

    def write(self, path: Path, data: bytes) -> None:
        """Replace the file at ``path``, in an entry of this cache, with ``data``, and count it."""
        stage(path, data)
        self.wrote(len(data))

    def wrote(self, size: int) -> None:
        """Count ``size`` bytes this process added; collect when the total passes the cap."""
        with _totals_lock:
            total = _totals.get(self.directory)
            if total is not None:
                total = _totals[self.directory] = total + size
        if total is None or total > self.kind.cap:
            self.collect()

    def collect(self) -> None:
        """Bring the cache within its cap, unless another process is collecting it."""
        with open(self.directory.with_name(self.directory.name + ".lock"), "a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            held = {Path(path) for path in self.held()}
            total = 0
            entries = []
            for item in _level(self.directory, self.kind.depth):
                path = Path(item.path)
                if (pid := _temporary_pid(item.name)) is not None:
                    if _running(pid):
                        total += _size(item)[0]
                    else:
                        _remove(item)
                elif item.name.endswith(self.kind.suffix):
                    size, writing = _size(item)
                    total += size
                    if not writing and path not in held:
                        entries.append((_mtime(item), size, item))
            entries.sort(key=lambda entry: entry[0])
            keep = self.kind.cap * _KEEP if total > self.kind.cap else total
            for _, size, item in entries:
                if total <= keep:
                    break
                _remove(item)
                total -= size
            with _totals_lock:
                _totals[self.directory] = total


def stage(path: Path, data: bytes) -> None:
    """Replace the file at ``path`` with ``data``, readable by this user only, through a temporary file beside it that
    names this process, so that a reader sees all of it or none, and `collect` leaves it while this process runs."""
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        with open(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            stream.write(data)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def touch(entry: Path) -> None:
    """Record a read of ``entry``."""
    with contextlib.suppress(FileNotFoundError):
        os.utime(entry)


def size(path: Path) -> int:
    """The bytes of the file or tree at ``path``."""
    if path.is_dir():
        return sum(
            os.lstat(os.path.join(folder, name)).st_size for folder, _, names in os.walk(path) for name in names
        )
    return path.lstat().st_size


def open_log(path: Path):
    """Open the log at ``path`` to append, first moving it aside to ``<name>.1`` when it is over `LOG_CAP`."""
    with contextlib.suppress(FileNotFoundError):
        if path.stat().st_size > LOG_CAP:
            os.replace(path, path.with_name(path.name + ".1"))
    return path.open("ab")


def _level(directory: Path, depth: int):
    try:
        scan = os.scandir(directory)
    except FileNotFoundError:
        return
    with scan:
        for item in scan:
            if item.name.startswith("."):
                continue
            if depth == 1:
                yield item
            elif item.is_dir(follow_symlinks=False):
                yield from _level(Path(item.path), depth - 1)


def _temporary_pid(name: str) -> int | None:
    match = _TEMPORARY.search(name)
    return None if match is None else int(match[1])


def _running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _size(item: os.DirEntry) -> tuple[int, bool]:
    """The bytes of an entry, and whether a running process is writing in it."""
    if not item.is_dir(follow_symlinks=False):
        with contextlib.suppress(FileNotFoundError):
            return item.stat(follow_symlinks=False).st_size, False
        return 0, False
    total, writing = 0, False
    for folder, _, names in os.walk(item.path):
        for name in names:
            with contextlib.suppress(FileNotFoundError):
                total += os.lstat(os.path.join(folder, name)).st_size
            pid = _temporary_pid(name)
            writing = writing or (pid is not None and _running(pid))
    return total, writing


def _mtime(item: os.DirEntry) -> int:
    try:
        return item.stat(follow_symlinks=False).st_mtime_ns
    except FileNotFoundError:
        return 0


def _remove(item: os.DirEntry) -> None:
    if item.is_dir(follow_symlinks=False):
        shutil.rmtree(item.path, onexc=_writable_then_retry)
    else:
        Path(item.path).unlink(missing_ok=True)


def _writable_then_retry(function: Callable[[str], object], path: str, error: BaseException) -> None:
    """Remove ``path`` from a tree sealed read-only, by making its folder writable; a path already gone is removed."""
    if isinstance(error, FileNotFoundError):
        return
    if not isinstance(error, PermissionError):
        raise error
    os.chmod(os.path.dirname(path), 0o700)
    if function is os.rmdir and os.path.isdir(path):
        os.chmod(path, 0o700)
    function(path)
