"""Compile work kept in Studio's cache folder, so that a compile session in a new process starts from it.

A project's kept work is the `feedbax.kept_values.KeptValues` in ``<cache>/<project id>/<code key>/``: a group per step
of that step's work entries, each with what it read. A session uses an entry only by the rule of `_work`: its stamp,
every document it read, and every file and Store read it made are unchanged. Once a revision has compiled, the groups
are those of its steps.

The code key, which the caller gives, names the code that wrote the work: only the same code reads an entry, so
entries are pickles with no format to keep stable. A value a registry holds (a plug-in's method, operation or component)
is written as its family and key and read back from the registries the reading session compiles with, so an entry may
hold one whose parts (a metric's local function) pickle by no name of their own. A step whose entries still cannot be
pickled is logged as an error naming it, and has none.

The work is what this computer derived, not project documents: it is never in the project folder or the Store,
and deleting it changes nothing but time. The folder is a `feedbax.host.cache.KEPT_COMPILES` cache whose entries are
the ``<project id>/<code key>/`` folders: a session's read touches its folder, and the writer counts what it writes.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import shutil

from feedbax.application.bundle import ApplicationRegistryBundle
from feedbax.host import cache as caches
from feedbax.keeping import Writer
from feedbax.kept_values import KeptValues
from feedbax.planner.project_plan import EarlierGroups, _PlanWork, _StepWork, _WorkEntry

type StepAt = tuple[str, str]
type Entries = dict[tuple[str, object], _WorkEntry]
"""A step's entries, by kind and key."""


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
        self._values: KeptValues | None = None
        """The kept work of the code that compiles the project, once a session has named it."""
        self._registries: ApplicationRegistryBundle | None = None
        self._registered: _Registered | None = None

    def bind(self, root: Path, registries: ApplicationRegistryBundle) -> None:
        """Name the folder for the code that compiles the project at ``root``, with ``registries``."""
        folder = self._project / self._compiles.code_key(root)
        if self._values is None or folder != self._values.folder:
            self._values = KeptValues(folder)
        if self._registries != registries:
            self._registries = registries
            self._registered = _Registered(registries)

    def read(self) -> _PlanWork:
        """The kept work, whose entries are read from disk a step at a time."""
        values, registered = self._values, self._registered
        assert values is not None and registered is not None
        caches.touch(values.folder)

        def read(at: StepAt) -> _StepWork | None:
            group = _StepWork()
            for (kind, key), entry in values.read(at, registered.values.__getitem__).items():
                getattr(group, kind)[key] = entry
            return group

        return _PlanWork(EarlierGroups(read))

    def keep(self, work: _PlanWork, steps: tuple[StepAt, ...], complete: bool) -> None:
        """Keep the entries in ``work`` of each of ``steps``, just compiled, that are not kept already. With ``complete``
        (the session has compiled every step), drop those of each step ``work`` does not hold, and the work kept for
        other code."""
        values, registered = self._values, self._registered
        if values is None:
            return
        assert registered is not None
        changed = {at: entries for at in steps if not values.holds(at, entries := _entries(work.groups[at]))}
        if not changed and not complete:
            return
        held_steps = frozenset(work.groups) if complete else None
        compiles = self._compiles
        compiles.writer.submit(lambda: _write_steps(compiles, values, registered, changed, held_steps))


def _entries(group: _StepWork) -> Entries:
    return {(kind, key): entry for kind, entries in group.kept().items() for key, entry in entries.items()}


def _write_steps(
    compiles: KeptCompiles, values: KeptValues, registered: _Registered, changed: dict[StepAt, Entries],
    steps: frozenset[StepAt] | None,
) -> None:
    written = values.write(changed, registered.name, steps, compiles.writer.pause)
    if steps is not None:
        for other in values.folder.parent.iterdir():
            if other != values.folder:
                shutil.rmtree(other, ignore_errors=True)
    compiles.cache.wrote(written)
