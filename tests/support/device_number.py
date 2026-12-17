"""A stand-in for a macOS boot: the directories a test names, usually its own, are a volume whose device number the
boot assigns, and `Boot.reboot` renumbers it as the next boot does. Every stat of a file in them reports that number,
with every other field unchanged.

A test starts the first boot with `boot`, builds its service objects, calls `reboot`, and builds new ones on the same
home, as the processes of the next boot would. Files outside the directory keep their numbers, so a Host the test
session shares, which a real boot would have ended, does not see its root renumbered while it runs. The first boot's
number occurs nowhere else, so a test can search for it to show that nothing persisted it.
"""

from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import sys

import pytest

from feedbax.contracts import project_io

FIRST_BOOT = 7_391_052_846_117
"""A device number that occurs nowhere else, so its decimal digits in a file mean the file recorded a device."""


@dataclass
class Boot:
    volumes: tuple[str, ...]
    device: int

    def reboot(self) -> None:
        self.device += 1


def _descriptor_path(descriptor: int) -> str:
    """The path a descriptor opened, or "" for a pipe or socket, which has none."""
    try:
        if sys.platform == "darwin":
            return os.fsdecode(fcntl.fcntl(descriptor, fcntl.F_GETPATH, bytes(1024)).split(b"\0", 1)[0])
        return os.readlink(f"/proc/self/fd/{descriptor}")
    except OSError:
        return ""


def _stat_path(path: object, dir_fd: int | None) -> str:
    if isinstance(path, int):
        return _descriptor_path(path)
    name = os.fsdecode(path)
    if dir_fd is not None and not os.path.isabs(name):
        return os.path.join(_descriptor_path(dir_fd), name)
    return os.path.abspath(name)


def boot(monkeypatch: pytest.MonkeyPatch, *volumes: Path, device: int = FIRST_BOOT) -> Boot:
    """Report ``device`` as the device number of every stat under ``volumes`` until the test ends; `Path.stat` calls
    `os.stat`."""
    current = Boot(tuple(str(volume.resolve()) for volume in volumes), device)

    def renumbered(info: os.stat_result) -> os.stat_result:
        fields = list(info)
        fields[2] = current.device
        extra = {name: getattr(info, name) for name in dir(info) if name.startswith("st_") and name != "st_dev"}
        return os.stat_result(fields, extra)

    def inside(path: str) -> bool:
        return any(path == volume or path.startswith(volume + os.sep) for volume in current.volumes)

    for module, name in ((os, "stat"), (os, "lstat"), (project_io, "stat_at")):
        original = getattr(module, name)

        def stat(path, *args, _original=original, dir_fd=None, **kwargs) -> os.stat_result:
            info = _original(path, *args, dir_fd=dir_fd, **kwargs)
            return renumbered(info) if inside(_stat_path(path, dir_fd)) else info

        monkeypatch.setattr(module, name, stat)
    original_fstat = os.fstat

    def fstat(descriptor: int) -> os.stat_result:
        info = original_fstat(descriptor)
        return renumbered(info) if inside(_descriptor_path(descriptor)) else info

    monkeypatch.setattr(os, "fstat", fstat)
    original_scandir = os.scandir

    def scandir(path=".") -> _Entries:
        return _Entries(original_scandir(path), _stat_path(path, None), renumbered, inside)

    monkeypatch.setattr(os, "scandir", scandir)
    return current


class _Entry:
    """A directory entry whose `stat` reports the boot's device number, as `os.stat` of its path does."""

    def __init__(self, entry: os.DirEntry, path: str, renumbered, inside) -> None:
        self._entry, self._path, self._renumbered, self._inside = entry, path, renumbered, inside

    def __getattr__(self, name: str):
        return getattr(self._entry, name)

    def __fspath__(self) -> str:
        return os.fspath(self._entry)

    def stat(self, *, follow_symlinks: bool = True) -> os.stat_result:
        info = self._entry.stat(follow_symlinks=follow_symlinks)
        return self._renumbered(info) if self._inside(self._path) else info


class _Entries:
    """`os.scandir` of a directory, yielding `_Entry`s."""

    def __init__(self, entries, directory: str, renumbered, inside) -> None:
        self._entries, self._directory, self._renumbered, self._inside = entries, directory, renumbered, inside

    def __iter__(self) -> "_Entries":
        return self

    def __next__(self) -> _Entry:
        entry = next(self._entries)
        return _Entry(entry, os.path.join(self._directory, entry.name), self._renumbered, self._inside)

    def __enter__(self) -> "_Entries":
        return self

    def __exit__(self, *exc) -> None:
        self._entries.close()

    def close(self) -> None:
        self._entries.close()
