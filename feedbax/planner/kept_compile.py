"""Compile work kept in Studio's cache folder, so that a compile session in a new process starts from it.

A project's kept work is in ``<cache>/<project id>/<code key>/``: one file per step with that step's work entries, each
with what it read. A session uses an entry only by the rule of `_work`: its stamp, every document it read, and every
file and Store read it made are unchanged.

The code key, which the caller gives, names the code that wrote the files: only the same code reads an entry, so
entries are pickles with no format to keep stable. A value a registry holds (a plug-in's method, operation or component)
is pickled by its family and key and read back from the registries the reading session compiles with, so an entry may
hold one whose parts (a metric's local function) pickle by no name of their own. A step whose entries still cannot be
pickled is logged as an error naming it, and has no file.

The files are what this computer derived, not project documents: they are never in the project folder or the Store,
and deleting them changes nothing but time. The folder is a `feedbax.host.cache.KEPT_COMPILES` cache whose entries are
the ``<project id>/<code key>/`` folders: a session's read touches its folder, and the writer counts what it writes.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from functools import cache
from hashlib import sha256
import logging
import os
from pathlib import Path
import shutil
import stat
from typing import Any

from feedbax.host import cache as caches
from feedbax.application.bundle import ApplicationRegistryBundle
from feedbax.keeping import Writer, dumps, load
from feedbax.planner.project_plan import _PlanWork, _StepWork, _WorkEntry

type StepAt = tuple[str, str]

_SUFFIX = ".pickle"
_LOG = logging.getLogger(__name__)


class _Registered:
    """The values of one session's registries, each by its family and key."""

    def __init__(self, registries: ApplicationRegistryBundle) -> None:
        self.values: dict[tuple[str, str], object] = {}
        self.names: dict[int, tuple[str, str]] = {}
        for family, key, value in registries.declarations():
            self.values[family, key] = value
            self.names.setdefault(id(value), (family, key))

    def name(self, value: object) -> tuple[str, str] | None:
        return self.names.get(id(value))


class KeptCompiles:
    """Every project's kept compile work under one cache folder, for one process."""

    def __init__(self, folder: Path, code_key: Callable[[Path], str]) -> None:
        """``code_key`` names the code that compiles the project at a folder."""
        self.folder = folder
        self.cache = caches.Cache(folder, caches.KEPT_COMPILES)
        self.code_key = code_key
        self.writer = Writer("kept")

    def project(self, project_id: str) -> KeptProject:
        return KeptProject(self, self.folder / project_id)


class KeptProject:
    """One project's kept work: read a step at a time as the compiler asks, and written after each step compiles.

    The session's thread reads; the writer's thread writes, in the order the session asked, once nothing is being answered.
    """

    def __init__(self, compiles: KeptCompiles, folder: Path) -> None:
        self._compiles = compiles
        self._project = folder
        self._folder: Path | None = None
        self._registries: ApplicationRegistryBundle | None = None
        self._registered: _Registered | None = None
        self._sent: dict[StepAt, tuple[_WorkEntry, ...]] = {}
        """Each step's entries as read from its file or last given to the writer, for the folder this process writes;
        the writer leaves no file for a step it could not write. Holding them keeps their ``id`` theirs."""

    def bind(self, root: Path, registries: ApplicationRegistryBundle) -> None:
        """Name the folder for the code that compiles the project at ``root``, with ``registries``."""
        folder = self._project / self._compiles.code_key(root)
        if folder != self._folder:
            self._folder = folder
            self._sent = {}
        if self._registries != registries:
            self._registries = registries
            self._registered = _Registered(registries)

    def read(self) -> _PlanWork:
        """The kept work, whose entries are read from disk a step at a time; a step with no file, or a damaged one, has
        none."""
        folder, registered = self._folder, self._registered
        assert folder is not None and registered is not None
        caches.touch(folder)

        def read(at: StepAt) -> _StepWork | None:
            kept = _read(folder / _step_file(at), registered)
            if not isinstance(kept, dict):
                return None
            group = _StepWork(**kept)
            if self._folder == folder:
                self._sent[at] = group.entries()
            return group

        return _PlanWork(_KeptGroups(read))

    def keep(self, work: _PlanWork, steps: tuple[StepAt, ...], complete: bool) -> None:
        """Write each of ``steps``, just compiled, whose entries in ``work`` differ from its file. With ``complete`` (the session has compiled every step), drop the files of steps ``work`` does not
        hold and the work kept for other code."""
        folder, registered = self._folder, self._registered
        if folder is None:
            return
        assert registered is not None
        changed = {}
        for at in steps:
            group = work.groups[at]
            held = group.entries()
            sent = self._sent.get(at)
            if sent is None or len(sent) != len(held) or {*map(id, sent)} != {*map(id, held)}:
                changed[at] = group.kept()
                self._sent[at] = held
        if not changed and not complete:
            return
        held_steps = frozenset(work.groups) if complete else None
        compiles = self._compiles
        compiles.writer.submit(lambda: _write_steps(compiles, folder, registered, changed, held_steps))


def _write_steps(
    compiles: KeptCompiles, folder: Path, registered: _Registered,
    changed: Mapping[StepAt, Mapping[str, Mapping[Hashable, _WorkEntry]]], steps: frozenset[StepAt] | None,
) -> None:
    compiles.writer.pause()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    written = 0
    for at, kept in changed.items():
        compiles.writer.pause()
        path = folder / _step_file(at)
        try:
            data = dumps(kept, registered.name)
            caches.stage(path, data)
            written += len(data)
        except Exception:  # noqa: BLE001  An entry the pickler refuses can raise anything; the step is kept no more.
            path.unlink(missing_ok=True)
            _LOG.error("The compile of step %r of variant %r could not be kept", at[1], at[0], exc_info=True)
    if steps is not None:
        names = {_step_file(at) for at in steps}
        for path in folder.iterdir():
            if path.name not in names:
                path.unlink(missing_ok=True)
        for other in folder.parent.iterdir():
            if other != folder:
                shutil.rmtree(other, ignore_errors=True)
    compiles.cache.wrote(written)


class _KeptGroups(dict[StepAt, _StepWork | None]):
    """Each step's kept group, read from disk on its first lookup; None for a step with no file, or a damaged one."""

    def __init__(self, load: Callable[[StepAt], _StepWork | None]) -> None:
        super().__init__()
        self._load = load

    def get(self, at: StepAt, default: object = None) -> Any:
        if at not in self:
            self[at] = self._load(at)
        group = super().get(at)
        return group if group is not None else default


@cache
def _step_file(at: StepAt) -> str:
    return sha256("\0".join(at).encode()).hexdigest()[:32] + _SUFFIX


def _read(path: Path, registered: _Registered) -> object:
    """The value in ``path``, or None when it is missing, not this user's own private file, or damaged."""
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return None
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            return None
        try:
            return load(stream, registered.values.__getitem__)
        except Exception:  # A damaged pickle can raise anything; it is a miss, and the step is written again.
            return None
