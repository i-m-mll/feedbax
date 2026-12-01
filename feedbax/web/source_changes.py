"""Wait for the file system to report a change to Python source files."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
import ctypes
import errno
import os
from pathlib import Path
import select
import sys
from typing import Protocol

_ABSENT = {errno.ENOENT, errno.ENOTDIR, errno.EACCES, errno.EPERM, errno.ELOOP}


class _Watch(Protocol):
    def add(self, path: Path, *, contents: bool) -> None:
        """Report the path's removal and renaming, and with ``contents`` changes to the file or folder itself."""
        ...

    def fileno(self) -> int: ...
    def close(self) -> None: ...


if sys.platform == "darwin":
    import resource

    class _Kqueue:
        def __init__(self) -> None:
            self._queue = select.kqueue()
            self._fds: list[int] = []

        def _open(self, path: Path) -> int:
            try:
                return os.open(path, os.O_EVTONLY)
            except OSError as error:
                if error.errno != errno.EMFILE:
                    raise
            # Each file takes a descriptor, and an app started from the Finder may hold only 256.
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            wanted = soft * 2 if hard == resource.RLIM_INFINITY else min(soft * 2, hard)
            resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))
            return os.open(path, os.O_EVTONLY)

        def add(self, path: Path, *, contents: bool) -> None:
            fd = self._open(path)
            self._fds.append(fd)
            notes = select.KQ_NOTE_DELETE | select.KQ_NOTE_RENAME | select.KQ_NOTE_REVOKE
            if contents:
                notes |= select.KQ_NOTE_WRITE | select.KQ_NOTE_EXTEND | select.KQ_NOTE_ATTRIB
            self._queue.control([select.kevent(
                fd, filter=select.KQ_FILTER_VNODE, flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR, fflags=notes,
            )], 0)

        def fileno(self) -> int:
            return self._queue.fileno()

        def close(self) -> None:
            for fd in self._fds:
                os.close(fd)
            self._queue.close()

    def _watch() -> _Watch:
        return _Kqueue()

else:
    # The flags of <sys/inotify.h>.
    _SELF = 0x400 | 0x800  # IN_DELETE_SELF | IN_MOVE_SELF
    _CONTENTS = 0x2 | 0x4 | 0x40 | 0x80 | 0x100 | 0x200  # IN_MODIFY, ATTRIB, MOVED_FROM, MOVED_TO, CREATE and DELETE
    _MASK_ADD = 0x20000000

    class _Inotify:
        def __init__(self) -> None:
            self._libc = ctypes.CDLL(None, use_errno=True)
            self._libc.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
            self._fd = self._libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
            if self._fd < 0:
                raise OSError(ctypes.get_errno(), "Could not watch for source changes")

        def add(self, path: Path, *, contents: bool) -> None:
            mask = _SELF | _MASK_ADD | (_CONTENTS if contents else 0)
            if self._libc.inotify_add_watch(self._fd, os.fsencode(path), mask) < 0:
                raise OSError(ctypes.get_errno(), "Could not watch for source changes", str(path))

        def fileno(self) -> int:
            return self._fd

        def close(self) -> None:
            os.close(self._fd)

    def _watch() -> _Watch:
        return _Inotify()


def _add(watch: _Watch, path: Path, *, contents: bool) -> bool:
    try:
        watch.add(path, contents=contents)
    except OSError as error:
        if error.errno not in _ABSENT:
            raise
        return False
    return True


def _add_tree(watch: _Watch, directory: Path) -> bool:
    # A folder is watched before it is listed, so a file added in between is either listed or reported.
    if not _add(watch, directory, contents=True):
        return False
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    if entry.name != "__pycache__":
                        _add_tree(watch, Path(entry.path))
                elif entry.name.endswith(".py"):
                    _add(watch, Path(entry.path), contents=True)
    except OSError as error:
        if error.errno not in _ABSENT:
            raise
        return False
    return True


@contextmanager
def source_changes(directories: Iterable[Path]) -> Iterator[int]:
    """Give a descriptor that becomes readable once a ``*.py`` file under one of the folders may have changed.

    It can also become readable for a change to something else there. It reports only what happens after it is given:
    a caller that then reads the files misses nothing. A folder may be absent, and its creation is reported.
    """
    watch = _watch()
    try:
        for directory in directories:
            above = list(reversed(directory.parents))
            for parent in above:
                _add(watch, parent, contents=False)
            if not _add_tree(watch, directory):
                for parent in above:
                    _add(watch, parent, contents=True)
                _add_tree(watch, directory)
        yield watch.fileno()
    finally:
        watch.close()
