"""Compile work kept in Studio's cache folder, so that a compile session in a new process starts from it.

A project's kept work is in ``<cache>/<project id>/<code key>/``: one file per step with that step's work entries, and
``reads``, the external reads (Store objects and other non-document inputs) those entries rely on. A session starts
from the kept work only while every one of those reads reads the same, and then uses an entry only by the rule of
`_work`: its stamp and every document it read are unchanged.

The code key, which the caller gives, names the code that wrote the files: only the same code reads an entry, so
entries are pickles with no format to keep stable. A value a registry holds (a plug-in's method, operation or component)
is pickled by its family and key and read back from the registries the reading session compiles with, so an entry may
hold one whose parts (a metric's local function) pickle by no name of their own. A step whose entries still cannot be
pickled is logged as an error naming it, and has no file.

The files are what this computer derived, not project documents: they are never in the project folder or the Store,
and deleting them changes nothing but time.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from hashlib import sha256
import io
import logging
import operator
import os
from pathlib import Path
import pickle
import shutil
import stat
import tempfile
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel

from feedbax.application.bundle import ApplicationRegistryBundle
from feedbax.planner.project_plan import RunKey, _PlanWork, _WorkEntry

type StepAt = tuple[str, str]

_KINDS = ("compositions", "sweeps", "rows", "analyze_rows", "reports", "initial_rows")
"""The fields of `_PlanWork` that hold work entries by step, and are kept."""
_READS = "reads"
_SUFFIX = ".pickle"
_LOG = logging.getLogger(__name__)


def _step_of(key: Hashable) -> StepAt:
    if isinstance(key, RunKey):
        return key.variant, key.step
    assert isinstance(key, tuple) and len(key) == 2
    return key


def _mapping_proxy(items: dict) -> MappingProxyType:
    return MappingProxyType(items)


class _Registered:
    """The values of one session's registries, each by its family and key."""

    def __init__(self, registries: ApplicationRegistryBundle) -> None:
        self.values: dict[tuple[str, str], object] = {}
        self.names: dict[int, tuple[str, str]] = {}
        for family, key, value in registries.declarations():
            self.values[family, key] = value
            self.names.setdefault(id(value), (family, key))


class _Pickler(pickle.Pickler):
    def __init__(self, stream: io.BytesIO, registered: _Registered) -> None:
        super().__init__(stream, protocol=5)
        self._names = registered.names

    def persistent_id(self, obj: object) -> tuple[str, str] | None:
        return self._names.get(id(obj))

    def reducer_override(self, obj: object) -> Any:
        if type(obj) is MappingProxyType:
            return _mapping_proxy, (dict(obj),)
        if isinstance(obj, type) and issubclass(obj, BaseModel):
            generic = obj.__pydantic_generic_metadata__
            if generic["origin"] is not None:
                arguments = generic["args"]
                return operator.getitem, (generic["origin"], arguments[0] if len(arguments) == 1 else arguments)
        return NotImplemented


class _Unpickler(pickle.Unpickler):
    def __init__(self, stream: io.BufferedReader, registered: _Registered) -> None:
        super().__init__(stream)
        self._values = registered.values

    def persistent_load(self, pid: tuple[str, str]) -> object:
        return self._values[pid]


def _dumps(value: object, registered: _Registered) -> bytes:
    stream = io.BytesIO()
    _Pickler(stream, registered).dump(value)
    return stream.getvalue()


class KeptCompiles:
    """Every project's kept compile work under one cache folder, for one process."""

    def __init__(self, folder: Path, code_key: Callable[[Path], str]) -> None:
        """``code_key`` names the code that compiles the project at a folder."""
        self.folder = folder
        self.code_key = code_key
        self._writer = ThreadPoolExecutor(1, thread_name_prefix="kept-compile")

    def project(self, project_id: str) -> KeptProject:
        return KeptProject(self, self.folder / project_id)

    def submit(self, write: Callable[[], None]) -> None:
        self._writer.submit(_logged, write)

    def flush(self) -> None:
        """Wait for every write submitted so far."""
        self._writer.submit(lambda: None).result()


class KeptProject:
    """One project's kept work: read a step at a time as the compiler asks, and written after each step compiles.

    The session's thread reads; one writer thread per process writes, in the order the session asked.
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
        self._reads: Mapping[str, Mapping[object, object]] | None = None

    def bind(self, root: Path, registries: ApplicationRegistryBundle) -> None:
        """Name the folder for the code that compiles the project at ``root``, with ``registries``."""
        folder = self._project / self._compiles.code_key(root)
        if folder != self._folder:
            self._folder = folder
            self._sent = {}
            self._reads = None
        if self._registries != registries:
            self._registries = registries
            self._registered = _Registered(registries)

    def read(self) -> _PlanWork | None:
        """The kept work, whose entries are read from disk a step at a time; None when there is none or it is damaged,
        in which case the folder is cleared before anything else is written to it."""
        folder, registered = self._folder, self._registered
        assert folder is not None and registered is not None
        reads = _read(folder / f"{_READS}{_SUFFIX}", registered)
        if not isinstance(reads, dict):
            self.restart()
            return None
        loaded: set[StepAt] = set()
        entries = {kind: _KeptEntries(lambda at: load(at)) for kind in _KINDS}

        def load(at: StepAt) -> None:
            if at in loaded:
                return
            loaded.add(at)
            kept = _read(folder / _step_file(at), registered)
            if not isinstance(kept, dict):
                return
            for kind, found in kept.items():
                dict.update(entries[kind], found)
            if self._folder == folder:
                self._sent[at] = _entries_of(kept)

        self._reads = reads
        return _PlanWork(
            compositions=entries["compositions"], sweeps=entries["sweeps"], rows=entries["rows"],
            analyze_rows=entries["analyze_rows"], reports=entries["reports"], initial_rows=entries["initial_rows"],
            external_reads=reads,
        )

    def restart(self) -> None:
        """Forget the kept work: the next session starts without it, so what it writes replaces all of it."""
        folder = self._folder
        assert folder is not None
        self._sent = {}
        self._reads = None
        self._compiles.submit(lambda: shutil.rmtree(folder, ignore_errors=True))

    def keep(self, work: _PlanWork, complete: bool) -> None:
        """Write each step whose entries in ``work`` differ from its file, after the reads they rely on. With
        ``complete`` (the session has compiled every step), drop the files of steps ``work`` does not hold and the work
        kept for other code."""
        folder, registered = self._folder, self._registered
        if folder is None:
            return
        assert registered is not None
        by_step: dict[StepAt, dict[str, dict[Hashable, _WorkEntry]]] = {}
        for kind in _KINDS:
            for key, entry in getattr(work, kind).items():
                by_step.setdefault(_step_of(key), {}).setdefault(kind, {})[key] = entry
        changed = {}
        for at, kept in by_step.items():
            held = _entries_of(kept)
            sent = self._sent.get(at)
            if sent is None or len(sent) != len(held) or {*map(id, sent)} != {*map(id, held)}:
                changed[at] = kept
                self._sent[at] = held
        reads = work.external_reads if work.external_reads != self._reads else None
        if reads is not None:
            self._reads = {kind: dict(found) for kind, found in reads.items()}
        if not changed and reads is None and not complete:
            return
        steps = frozenset(by_step)
        self._compiles.submit(lambda: _write_steps(folder, registered, reads, changed, steps if complete else None))


def _write_steps(
    folder: Path, registered: _Registered, reads: Mapping[str, Mapping[object, object]] | None,
    changed: Mapping[StepAt, Mapping[str, Mapping[Hashable, _WorkEntry]]], steps: frozenset[StepAt] | None,
) -> None:
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if reads is not None:
        _write(folder / f"{_READS}{_SUFFIX}", reads, registered)
    for at, kept in changed.items():
        path = folder / _step_file(at)
        try:
            _write(path, kept, registered)
        except Exception:  # noqa: BLE001  An entry the pickler refuses can raise anything; the step is kept no more.
            path.unlink(missing_ok=True)
            _LOG.error("The compile of step %r of variant %r could not be kept", at[1], at[0], exc_info=True)
    if steps is not None:
        names = {_step_file(at) for at in steps} | {f"{_READS}{_SUFFIX}"}
        for path in folder.iterdir():
            if path.name not in names:
                path.unlink(missing_ok=True)
        for other in folder.parent.iterdir():
            if other != folder:
                shutil.rmtree(other, ignore_errors=True)


class _KeptEntries(dict):
    """A kind's kept entries, read from disk a step at a time on the first lookup of a key of that step."""

    def __init__(self, load: Callable[[StepAt], None]) -> None:
        super().__init__()
        self._load = load

    def get(self, key: Hashable, default: object = None) -> Any:
        self._load(_step_of(key))
        return super().get(key, default)


def _entries_of(kept: Mapping[str, Mapping[Hashable, _WorkEntry]]) -> tuple[_WorkEntry, ...]:
    return tuple(entry for kind in _KINDS for entry in kept.get(kind, {}).values())


@cache
def _step_file(at: StepAt) -> str:
    return sha256("\0".join(at).encode()).hexdigest()[:32] + _SUFFIX


def _logged(write: Callable[[], None]) -> None:
    try:
        write()
    except Exception:
        _LOG.error("Compile work could not be kept", exc_info=True)


def _write(path: Path, value: object, registered: _Registered) -> None:
    data = _dumps(value, registered)
    descriptor, name = tempfile.mkstemp(prefix=".write-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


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
            return _Unpickler(stream, registered).load()
        except Exception:  # A damaged pickle can raise anything; it is a miss, and the step is written again.
            return None
