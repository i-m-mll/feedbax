"""Compile work kept in Studio's cache folder, so that a compile session in a new process starts from it.

A project's kept work is in ``<cache>/<project id>/<code key>/``: one file per step with that step's work entries, and
``reads``, the external reads (Store objects and other non-document inputs) those entries rely on. A session starts
from the kept work only while every one of those reads reads the same, and then uses an entry only by the rule of
`_work`: its stamp and every document it read are unchanged.

The code key binds the files to the code that wrote them: the digest of every first-party source file (Feedbax and each
plug-in package, under `source_catalog`'s roots), the installed distributions and the project's lock (an
`EnvironmentSnapshot`), the Python version and the x64 setting. The source digest is taken once per process, at its
first compile session, as the code the process loaded: a file edited later changes the key of later processes only. A
module first imported after that digest, from a file edited in between, is not seen; neither is an editable third-party
package edited in place, as for receipts. Only the same code reads an entry, so entries are pickles with no format to
keep stable.

The files are what this computer derived, not project documents: they are never in the project folder or the Store,
and deleting them changes nothing but time.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from hashlib import sha256
import io
import operator
import os
from pathlib import Path
import pickle
import shutil
import stat
import sys
import tempfile
from threading import Lock
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel

from feedbax.planner.project_plan import RunKey, _PlanWork, _WorkEntry
from feedbax.project_environment import environment_root
from feedbax.validity.environment import EnvironmentSnapshot, installed_versions
from feedbax.validity.source import SourceCatalog, source_catalog

type StepAt = tuple[str, str]

_KINDS = ("compositions", "sweeps", "rows", "analyze_rows", "reports", "initial_rows")
"""The fields of `_PlanWork` that hold work entries by step, and are kept."""
_READS = "reads"
_SUFFIX = ".pickle"


def _step_of(key: Hashable) -> StepAt:
    if isinstance(key, RunKey):
        return key.variant, key.step
    assert isinstance(key, tuple) and len(key) == 2
    return key


def _mapping_proxy(items: dict) -> MappingProxyType:
    return MappingProxyType(items)


class _Pickler(pickle.Pickler):
    def reducer_override(self, obj: object) -> Any:
        if type(obj) is MappingProxyType:
            return _mapping_proxy, (dict(obj),)
        if isinstance(obj, type) and issubclass(obj, BaseModel):
            generic = obj.__pydantic_generic_metadata__
            if generic["origin"] is not None:
                arguments = generic["args"]
                return operator.getitem, (generic["origin"], arguments[0] if len(arguments) == 1 else arguments)
        return NotImplemented


def _dumps(value: object) -> bytes:
    stream = io.BytesIO()
    _Pickler(stream, protocol=5).dump(value)
    return stream.getvalue()


def _source_digest(catalog: SourceCatalog) -> str:
    """The digest of every file under the catalog's roots but bytecode."""
    hasher = sha256()
    for scope, root in sorted(catalog.roots.items()):
        for folder, folders, files in os.walk(root):
            folders[:] = sorted(name for name in folders if name != "__pycache__")
            for name in sorted(files):
                path = Path(folder, name)
                source = catalog.locate(path)
                digest = catalog.file_digest(source) if source is not None else None
                hasher.update(f"{scope}\0{path.relative_to(root).as_posix()}\0{digest}\n".encode())
    return hasher.hexdigest()


def _lock_digest(project: Path) -> str | None:
    root = environment_root(project)
    try:
        return sha256((root / "uv.lock").read_bytes()).hexdigest() if root is not None else None
    except FileNotFoundError:
        return None


def code_key(project: Path, sources: str) -> str:
    """The digest of what a compile's code is: ``sources``, the environment of ``project`` and the interpreter."""
    import jax

    environment = EnvironmentSnapshot(installed_versions(), _lock_digest(project))
    return sha256(repr((
        sources, sorted(environment.versions.items()), environment.lock_sha256, sys.version,
        jax.config.jax_enable_x64,
    )).encode()).hexdigest()


class KeptCompiles:
    """Every project's kept compile work under one cache folder, for one process."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._lock = Lock()
        self._sources: str | None = None
        self._writer = ThreadPoolExecutor(1, thread_name_prefix="kept-compile")

    def project(self, project_id: str) -> KeptProject:
        return KeptProject(self, self.folder / project_id)

    def sources(self) -> str:
        """The digest of the first-party source files, taken at the first call."""
        with self._lock:
            if self._sources is None:
                self._sources = _source_digest(source_catalog(None))
            return self._sources

    def submit(self, write: Callable[[], None]) -> None:
        self._writer.submit(write)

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
        self._written: dict[StepAt, tuple[_WorkEntry, ...]] = {}
        """Each step's entries as its file holds them, for the folder this process writes. Holding them keeps their
        ``id`` theirs."""
        self._reads: Mapping[str, Mapping[object, object]] | None = None

    def bind(self, root: Path) -> None:
        """Name the folder for the code that compiles the project at ``root``."""
        folder = self._project / code_key(root, self._compiles.sources())
        if folder != self._folder:
            self._folder = folder
            self._written = {}
            self._reads = None

    def read(self) -> _PlanWork | None:
        """The kept work, whose entries are read from disk a step at a time; None when there is none or it is damaged,
        in which case the folder is cleared before anything else is written to it."""
        folder = self._folder
        assert folder is not None
        reads = _read(folder / f"{_READS}{_SUFFIX}")
        if not isinstance(reads, dict):
            self.restart()
            return None
        loaded: set[StepAt] = set()
        entries = {kind: _KeptEntries(lambda at: load(at)) for kind in _KINDS}

        def load(at: StepAt) -> None:
            if at in loaded:
                return
            loaded.add(at)
            kept = _read(folder / _step_file(at))
            if not isinstance(kept, dict):
                return
            for kind, found in kept.items():
                dict.update(entries[kind], found)
            if self._folder == folder:
                self._written[at] = _entries_of(kept)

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
        self._written = {}
        self._reads = None
        self._compiles.submit(lambda: shutil.rmtree(folder, ignore_errors=True))

    def keep(self, work: _PlanWork, complete: bool) -> None:
        """Write each step whose entries in ``work`` differ from its file, after the reads they rely on. With
        ``complete`` (the session has compiled every step), drop the files of steps ``work`` does not hold and the work
        kept for other code."""
        folder = self._folder
        if folder is None:
            return
        by_step: dict[StepAt, dict[str, dict[Hashable, _WorkEntry]]] = {}
        for kind in _KINDS:
            for key, entry in getattr(work, kind).items():
                by_step.setdefault(_step_of(key), {}).setdefault(kind, {})[key] = entry
        changed = {}
        for at, kept in by_step.items():
            held = _entries_of(kept)
            written = self._written.get(at)
            if written is None or len(written) != len(held) or {*map(id, written)} != {*map(id, held)}:
                changed[at] = kept
                self._written[at] = held
        reads = work.external_reads if work.external_reads != self._reads else None
        if reads is not None:
            self._reads = {kind: dict(found) for kind, found in reads.items()}
        if not changed and reads is None and not complete:
            return
        steps = frozenset(by_step)
        self._compiles.submit(lambda: self._write(folder, reads, changed, steps if complete else None))

    def _write(
        self, folder: Path, reads: Mapping[str, Mapping[object, object]] | None,
        changed: Mapping[StepAt, Mapping[str, Mapping[Hashable, _WorkEntry]]], steps: frozenset[StepAt] | None,
    ) -> None:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        if reads is not None:
            _write(folder / f"{_READS}{_SUFFIX}", reads)
        for at, kept in changed.items():
            _write(folder / _step_file(at), kept)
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


def _write(path: Path, value: object) -> None:
    data = _dumps(value)
    descriptor, name = tempfile.mkstemp(prefix=".write-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _read(path: Path) -> object:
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
            return pickle.load(stream)
        except Exception:  # A damaged pickle can raise anything; it is a miss, and the step is written again.
            return None
