"""What a backend read and decoded of a Store, kept in Studio's cache folder so that a later backend reads none of it
again while the Store holds what it was read from.

A Store's kept reads are one file, ``<cache>/<Store key>/<code key>/reads.sqlite``, with a row for each value
`feedbax.result_accounts` keeps: what it read of the Store, and the value as a compressed pickle, in which a value another row
holds is named by that row's key. The code key is the one compile work is kept under, so only the same code and
environment read a row. No row says that a result is current: that is decided at each read.

A row is used only if everything it read is unchanged, which `StoreNow` finds without reading it. An object is
unchanged while it has no damage record and its file has the stamp it had when last found sound. One whose stamp
moved, as when a later result wrote the same object again, is hashed once and its stamp kept, so that the results that
share it stay kept. A ref, a manifest or a damage record is unchanged while its file has the stamp it had when the
value was computed, or is still absent. A stamp is kept only if the file had not changed since the view that read it
began, as git trusts its index.

A row goes when the value is computed again, and when no backend has used it for `_UNUSED_DAYS`; the file goes when a
backend with another code key writes the Store's reads, and as any entry of a `feedbax.host.cache.KEPT_STORE_READS`
cache over its cap. A damaged file is deleted. Deleting any of it changes nothing but time.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import shutil
import sqlite3
from threading import Lock
import time

from feedbax.contracts.artifact_custody import ArtifactBlobIntegrityError, ContentObjectRef
from feedbax.host import cache as caches
from feedbax.keeping import Writer
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider, content_object_relative_path
from feedbax.persistence.store_damage import damaged_digests, inspect_without_recording

_LOG = logging.getLogger(__name__)
EVERY_DAMAGE = "integrity/"
"""The name a value reads when it reads which objects have damage records."""
_FILE = "reads.sqlite"
_UNUSED_DAYS = 30
_HASHED = 16 << 20
"""The largest object hashed to find that it is unchanged; a value that read a larger one is read again."""
_TABLES = """
CREATE TABLE IF NOT EXISTS reads (
    key BLOB PRIMARY KEY, used INTEGER NOT NULL, objects BLOB NOT NULL, files TEXT NOT NULL, value BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS reads_by_use ON reads(used);
CREATE TABLE IF NOT EXISTS objects (digest BLOB PRIMARY KEY, used INTEGER NOT NULL, stamp TEXT NOT NULL) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS objects_by_use ON objects(used);
"""

type Stamp = list[int]
"""A file's inode, size, modification and change times: not its device number, which macOS assigns at boot."""


@dataclass(frozen=True)
class Reads:
    """What a value read of a Store: objects by digest, and each other name with what it was then: a file's stamp, None
    for an absent file, and for `EVERY_DAMAGE` the digest `damage_digest` gives."""

    objects: frozenset[str]
    files: Mapping[str, Stamp | str | None]


@dataclass(frozen=True)
class Row:
    key: Hashable
    reads: Reads
    value: bytes


def _stamp(path: Path) -> Stamp | None:
    try:
        found = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    return [found.st_ino, found.st_size, found.st_mtime_ns, found.st_ctime_ns]


def _changed_ns(stamp: Stamp) -> int:
    return stamp[3]


def _today() -> int:
    return int(time.time() // 86400)


def _key(key: Hashable) -> bytes:
    return sha256(repr(key).encode()).digest()


class KeptStoreReads:
    """Every Store's kept reads under one cache folder, for one process."""

    def __init__(self, folder: Path, code_key: Callable[[Path], str], writer: Writer) -> None:
        """``code_key`` names the code and environment that read a Store for the project at a folder."""
        self._cache = caches.Cache(folder, caches.KEPT_STORE_READS)
        self._code_key = code_key
        self.writer = writer
        self._files: dict[Path, ReadsFile] = {}
        self._lock = Lock()

    def of(self, store: Path, project: Path) -> ReadsFile:
        """The kept reads of the Store at ``store``, named by the code of the first project that reads it here."""
        with self._lock:
            if (found := self._files.get(store)) is None:
                name = sha256(str(store).encode()).hexdigest()[:32]
                found = self._files[store] = ReadsFile(
                    self._cache.directory / name / self._code_key(project), self._cache, self.writer,
                )
            return found


class ReadsFile:
    """One Store's kept reads, for one process. A file that cannot be read holds nothing, is logged and is deleted; the
    process then keeps nothing more of the Store."""

    def __init__(self, folder: Path, cache: caches.Cache, writer: Writer) -> None:
        self.writer = writer
        self._folder = folder
        self._cache = cache
        self._lock = Lock()
        self._db: sqlite3.Connection | None = None
        self._inode = 0
        self._failed = False
        self._swept = False
        self._used: set[bytes] = set()
        """The rows read since the last write, whose last use is older than today."""
        with self._lock:
            if (folder / _FILE).exists():
                self._guarded(self._open)
                caches.touch(folder)

    def _open(self) -> sqlite3.Connection:
        path = self._folder / _FILE
        os.close(os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600))
        found = os.lstat(path)
        if found.st_uid != os.getuid() or found.st_mode & 0o077:
            raise sqlite3.DatabaseError("The kept reads are not this user's own private file.")
        self._db = sqlite3.connect(path, timeout=30, check_same_thread=False, isolation_level=None)
        self._inode = found.st_ino
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(_TABLES)
        return self._db

    def _guarded[T](self, use: Callable[[], T]) -> T | None:
        """What ``use`` returns under the lock, or None once the file cannot be used."""
        if self._failed:
            return None
        try:
            return use()
        except sqlite3.Error:
            _LOG.error("The kept reads in %s cannot be used; they are deleted", self._folder, exc_info=True)
            self._failed = True
            if self._db is not None:
                self._db.close()
                self._db = None
            shutil.rmtree(self._folder, ignore_errors=True)
            return None

    def read(self, key: Hashable) -> tuple[Reads, bytes] | None:
        """The row of ``key``: what its value read, and the value's compressed pickle."""
        name = _key(key)

        def read() -> tuple | None:
            return None if self._db is None else self._db.execute(
                "SELECT used, objects, files, value FROM reads WHERE key=?", (name,),
            ).fetchone()

        with self._lock:
            if (row := self._guarded(read)) is None:
                return None
            used, objects, files, value = row
            if used < _today():
                self._used.add(name)
        digests = objects.hex()
        return Reads(frozenset(digests[at:at + 64] for at in range(0, len(digests), 64)), json.loads(files)), value

    def stamp(self, digest: str) -> Stamp | None:
        """The stamp of the object ``digest`` when it was last found sound."""
        def read() -> tuple | None:
            return None if self._db is None else self._db.execute(
                "SELECT stamp FROM objects WHERE digest=?", (bytes.fromhex(digest),),
            ).fetchone()

        with self._lock:
            row = self._guarded(read)
        return None if row is None else json.loads(row[0])

    def write(self, rows: Sequence[Row], stamps: Mapping[str, Stamp]) -> bool:
        """Keep ``rows``, and the ``stamps`` of objects found sound; whether they are kept."""
        today = _today()
        with self._lock:
            used, self._used = self._used, set()

            def write() -> bool:
                try:
                    current = os.lstat(self._folder / _FILE).st_ino == self._inode
                except FileNotFoundError:
                    current = False
                if self._db is None or not current:  # Never written, or removed by a cache collection.
                    if self._db is not None:
                        self._db.close()
                    self._folder.mkdir(mode=0o700, parents=True, exist_ok=True)
                    self._open()
                db = self._db
                assert db is not None
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    db.executemany("INSERT OR REPLACE INTO reads VALUES (?, ?, ?, ?, ?)", [(
                        _key(row.key), today, bytes.fromhex("".join(sorted(row.reads.objects))),
                        json.dumps(dict(row.reads.files)), row.value,
                    ) for row in rows])
                    db.executemany("INSERT OR REPLACE INTO objects VALUES (?, ?, ?)", [
                        (bytes.fromhex(digest), today, json.dumps(stamp)) for digest, stamp in stamps.items()
                    ])
                    for name in used:
                        db.execute("UPDATE reads SET used=? WHERE key=?", (today, name))
                        found = db.execute("SELECT objects FROM reads WHERE key=?", (name,)).fetchone()
                        objects = found[0] if found is not None else b""
                        db.executemany("UPDATE objects SET used=? WHERE digest=? AND used<?", [
                            (today, objects[at:at + 32], today) for at in range(0, len(objects), 32)
                        ])
                    if not self._swept:
                        for table in ("reads", "objects"):
                            db.execute(f"DELETE FROM {table} WHERE used<?", (today - _UNUSED_DAYS,))
                return True

            kept = self._guarded(write) is not None
            first, self._swept = not self._swept, True
        if kept:
            if first:
                for other in self._folder.parent.iterdir():
                    if other != self._folder:
                        shutil.rmtree(other, ignore_errors=True)
            self._cache.wrote(sum(len(row.value) + len(row.reads.objects) * 32 for row in rows))
        return kept

    @property
    def unrecorded(self) -> bool:
        """Whether rows were read whose use is not yet written."""
        return bool(self._used)


class StoreNow:
    """What a Store holds at one moment, as far as the kept reads ask: each file is looked at once."""

    def __init__(self, store: ImmutableArtifactBlobProvider, kept: ReadsFile) -> None:
        self._store = store
        self._kept = kept
        self._files: dict[str, Stamp | None] = {}
        self._sound: dict[str, Stamp | None] = {}
        self.restamped: dict[str, Stamp] = {}
        """The stamps of the objects found unchanged by hashing them."""

    def holds(self, reads: Reads, damaged: Callable[[], Iterable[str]]) -> bool:
        """Whether everything in ``reads`` is as it was read; ``damaged`` gives the objects known to be damaged."""
        return all(
            (damage_digest(damaged()) if name == EVERY_DAMAGE else self.file(name)) == was
            for name, was in reads.files.items()
        ) and all(self.sound(digest) is not None for digest in reads.objects)

    @cached_property
    def _recorded(self) -> frozenset[str]:
        return frozenset(damaged_digests(self._store))

    def file(self, name: str) -> Stamp | None:
        """The stamp of the file ``name`` names: a ref's or a damage record's by its name in the journal, another's by
        its path in the Store."""
        if name not in self._files:
            self._files[name] = self._file(name)
        return self._files[name]

    def _file(self, name: str) -> Stamp | None:
        family, _, rest = name.partition("/")
        if family == "refs":
            return _stamp(self._store._ref_path(rest))
        if family == "integrity":
            if rest not in self._recorded:
                return None
            _, _, prefix, file = content_object_relative_path(rest).parts
            return _stamp(self._store.root / "integrity" / prefix / file)
        return _stamp(self._store.root / name)

    def sound(self, digest: str) -> Stamp | None:
        """The stamp of the object ``digest`` if it is sound: it has no damage record, with which no read returns it, and
        its kept stamp or its bytes say so."""
        if digest not in self._sound:
            stamp = None if digest in self._recorded else _stamp(self._store.root / content_object_relative_path(digest))
            if stamp is not None and stamp != self._kept.stamp(digest):
                stamp = self._restamped(digest, stamp)
            self._sound[digest] = stamp
        return self._sound[digest]

    def _restamped(self, digest: str, stamp: Stamp) -> Stamp | None:
        found = hashed_stamp(self._store, digest, stamp)
        if found is not None:
            self.restamped[digest] = found
        return found


def damage_digest(damaged: Iterable[str]) -> str:
    """What a value that read which objects are damaged read."""
    return sha256("\n".join(sorted(damaged)).encode()).hexdigest()


def hashed_stamp(store: ImmutableArtifactBlobProvider, digest: str, stamp: Stamp) -> Stamp | None:
    """``stamp``, of the object ``digest``, if its bytes are sound and the file did not change while they were read."""
    started = time.time_ns()
    if stamp[1] > _HASHED or _changed_ns(stamp) >= started:
        return None
    try:
        with inspect_without_recording():
            store.verify_object(ContentObjectRef((digest, stamp[1])))
    except (OSError, ArtifactBlobIntegrityError):
        return None
    return stamp if _stamp(store.root / content_object_relative_path(digest)) == stamp else None


def reads_since(
    store: ImmutableArtifactBlobProvider, kept: ReadsFile, names: Iterable[str], began: int, damaged: frozenset[str] | None,
) -> tuple[Reads, dict[str, Stamp]] | None:
    """What a value computed after ``began`` read, from its ``names``, and the stamps of its objects; None when one
    cannot be known to be as it was read. ``damaged`` is the damage it read, None when that is no longer known."""
    now = StoreNow(store, kept)
    objects: dict[str, Stamp] = {}
    files: dict[str, Stamp | str | None] = {}
    for name in names:
        family, _, rest = name.partition("/")
        if family == "objects":
            stamp = _stamp(store.root / content_object_relative_path(rest))
            if stamp is not None and _changed_ns(stamp) >= began and stamp != kept.stamp(rest):
                stamp = hashed_stamp(store, rest, stamp)
            if stamp is None:
                return None
            objects[rest] = stamp
        elif name == EVERY_DAMAGE:
            if damaged is None:
                return None
            files[name] = damage_digest(damaged)
        else:
            files[name] = found = now.file(name)
            if found is not None and _changed_ns(found) >= began:
                return None
    return Reads(frozenset(objects), files), objects
