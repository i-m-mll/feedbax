"""Entries kept on disk for a later process that runs the same code, in which each shared value is kept once.

A `KeptValues` is one SQLite file. An entry belongs to a group (a step's work entries are one) and is a pickle that
names, by content, the shared values it holds; a value is a pickle that names those it holds in turn. A value's name is
its `content_digest`, the same in every process, so a value any entry already holds is found without being written.

Only a value that cannot change is named: a `SharedModel`, a read-only JSON value, a tuple or bytes; and a frozen
dataclass, whose name is computed at each write from what it then holds unless all of that is shared as well. Anything
else is written in the value that holds it, as is a value under `_NAMED` bytes, one that holds something with no
content (a function), and one a registry knows by a key, which is written as that key.

A value counts the entries and values that name it, and goes in the transaction that takes away the last. A write is one
transaction, so a process that ends in the middle of one leaves the file as it was. Another process that writes the same
file is noticed at the next write, which then assumes nothing of what the file holds. A file that is damaged, or is not
this user's own private file, is logged, deleted and begun again.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Hashable, Mapping
from dataclasses import dataclass, fields, is_dataclass
from functools import cache
import io
import logging
import os
from pathlib import Path
import pickle
import shutil
import sqlite3
from threading import Lock
from types import MappingProxyType
from typing import Any, NoReturn
from weakref import WeakValueDictionary

from feedbax._frozen_json import FrozenArray, FrozenObject
from feedbax.contracts.base import SharedModel
from feedbax.contracts.identity import (
    NoContent, content_digest, freeze_json, keep_digest, kept_digest, walked_once, shared_model, unchanging,
)
from feedbax.keeping import mapping_proxy, reduced_type

type Name = bytes
type Family = Any
type Key = Any
"""A family and an entry's key are hashable, and told apart by their ``repr``, which the file holds."""
type Registered = Callable[[object], Hashable | None]
"""The key a registry knows a value by, or None."""

_LOG = logging.getLogger(__name__)
_FILE = "kept.sqlite"
_NAMED = 256
"""The least bytes of a value's pickle for which it is kept apart from the values that hold it."""
_LONG = 64
"""The least members of a tuple that may be kept apart."""
_ATOMS = frozenset((str, int, bool, float, type(None)))
_TABLES = """
CREATE TABLE IF NOT EXISTS shared (
    name BLOB PRIMARY KEY, named BLOB NOT NULL, data BLOB NOT NULL, uses INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS entries (
    family TEXT NOT NULL, key TEXT NOT NULL, named BLOB NOT NULL, data BLOB NOT NULL, PRIMARY KEY (family, key)
);
"""


@dataclass(frozen=True)
class _Data:
    named: tuple[Name, ...]
    data: bytes

    @property
    def size(self) -> int:
        return len(self.data) + 32 * len(self.named)


@dataclass(frozen=True)
class _Group:
    """What a write does to a group: the entries it adds, by key, and the keys it leaves; it drops every other."""

    added: dict[str, _Data]
    kept: frozenset[str]
    whole: bool = True


@dataclass(frozen=True)
class _Encoded:
    groups: dict[Family, _Group]
    shared: dict[Name, _Data]
    """The values pickled for the groups that the file does not have."""


class _Named:
    """Where a value's name stands in the pickle of the value that holds it."""

    __slots__ = ("name",)

    def __init__(self, name: Name) -> None:
        self.name = name


def _shared(at: int) -> NoReturn:
    raise AssertionError("`_Reader` gives the value of each name")


def _registered(name: Hashable) -> NoReturn:
    raise AssertionError("`_Reader` gives the value of each registered name")


def _made(cls: type, members: dict[str, object]) -> object:
    made = object.__new__(cls)
    made.__dict__.update(members)
    return made


@cache
def _by_identity(cls: type) -> bool:
    """Whether ``cls`` is a dataclass without equality, which work stamps compare by identity."""
    return _fields(cls) is not None and cls.__eq__ is object.__eq__


@cache
def _fields(cls: type) -> tuple[str, ...] | None:
    """The fields of a frozen dataclass whose members are in its ``__dict__``; None for any other class."""
    if not is_dataclass(cls) or not cls.__dataclass_params__.frozen or "__reduce__" in cls.__dict__:  # type: ignore[attr-defined]
        return None
    return None if any(base.__dict__.get("__slots__") for base in cls.__mro__) else tuple(item.name for item in fields(cls))


@cache
def _named_by_content(cls: type) -> bool:
    return cls in (FrozenObject, FrozenArray, tuple, bytes) or issubclass(cls, SharedModel) or _fields(cls) is not None


class _Writer:
    """One write's pickles. A value is pickled once however many entries of the write hold it."""

    def __init__(self, known: set[Name], registered: Registered) -> None:
        self.known = known
        self.registered = registered
        self.shared: dict[Name, _Data] = {}
        self._met: dict[int, tuple[object, Name | None]] = {}
        """By ``id``, each value met, which is held so that its ``id`` stays its own, and its name if it has one."""

    def name(self, value: object) -> Name | None:
        """The name ``value`` is kept by, or None if it is written in what holds it."""
        if (met := self._met.get(id(value))) is None:
            if not _named_by_content(type(value)):
                raise TypeError(f"A {type(value).__qualname__} can change, so it is not kept by its content")
            met = self._met[id(value)] = value, self._name(value)
        return met[1]

    def _name(self, value: object) -> Name | None:
        if (name := kept_digest(value)) is not None and name in self.known:
            return name
        cls = type(value)
        data = _Data((), pickle.dumps(value, 5)) if cls is bytes else self.pickled(value)
        if data.size < _NAMED and not _by_identity(cls):
            return None
        try:
            name = bytes.fromhex(content_digest(value))
        except NoContent:
            return None
        if name not in self.known:
            self.shared.setdefault(name, data)
        return name

    def pickled(self, value: object) -> _Data:
        """``value`` itself, with a name for each value kept apart that it holds."""
        return self._dumped(self.members(value) if type(value) is tuple else value, value)

    def entry(self, key: Key, value: object) -> _Data:
        return self._dumped((key, value), value)

    def _dumped(self, pickle: object, root: object) -> _Data:
        pickler = _Pickler(self, root)
        pickler.dump(pickle)
        return _Data(tuple(pickler.named), pickler.stream.getvalue())

    def held(self, value: object) -> object:
        """``value`` as a value that holds it is pickled: a long tuple or bytes in it that is kept apart as its name."""
        cls = type(value)
        if cls is bytes:
            return value if len(value) < _NAMED else self._placed(value)  # type: ignore[arg-type]
        if cls is dict:
            if _ATOMS.issuperset(map(type, value.values())):  # type: ignore[attr-defined]
                return value
            members = {key: self.held(item) for key, item in value.items()}  # type: ignore[attr-defined]
            return members if any(members[key] is not item for key, item in value.items()) else value  # type: ignore[attr-defined]
        if cls is tuple:
            if len(value) >= _LONG and unchanging(value):  # type: ignore[arg-type]
                return self._placed(value)
            return self.members(value)  # type: ignore[arg-type]
        return value

    def members(self, value: tuple) -> tuple:
        if _ATOMS.issuperset(map(type, value)):
            return value
        members = tuple(map(self.held, value))
        return members if any(item is not was for item, was in zip(members, value)) else value

    def _placed(self, value: object) -> object:
        name = self.name(value)
        return value if name is None else _Named(name)


class _Pickler(pickle.Pickler):
    def __init__(self, writer: _Writer, root: object) -> None:
        self.stream = io.BytesIO()
        super().__init__(self.stream, protocol=5)
        self.writer = writer
        self.root = root
        self.named: dict[Name, int] = {}

    def reducer_override(self, obj: Any) -> Any:
        cls = type(obj)
        if cls is _Named:
            return _shared, (self.named.setdefault(obj.name, len(self.named)),)
        writer = self.writer
        if (registered := writer.registered(obj)) is not None:
            return _registered, (registered,)
        if isinstance(obj, type):
            return reduced_type(obj)
        if cls is MappingProxyType:
            return mapping_proxy, (writer.held(dict(obj)),)
        if not _named_by_content(cls):
            return NotImplemented
        if obj is not self.root and (name := writer.name(obj)) is not None:
            return _shared, (self.named.setdefault(name, len(self.named)),)
        if cls is FrozenObject:
            return freeze_json, (writer.held(dict(obj)),)
        if cls is FrozenArray:
            return freeze_json, (list(obj),)
        if (names := _fields(cls)) is not None:
            return _made, (cls, writer.held({name: obj.__dict__[name] for name in names}))
        return shared_model, (cls, writer.held(obj.__dict__), obj.__pydantic_fields_set__)


class _Reader:
    """One read's values: each is read once, and the steps of a process share it as they share one just compiled."""

    def __init__(self, db: sqlite3.Connection, alive: WeakValueDictionary[Name, Any], registered: Callable[[Any], object]):
        self._db = db
        self._alive = alive
        self._read: dict[Name, object] = {}
        self._registered = registered

    def shared(self, name: Name) -> object:
        if (value := self._read.get(name)) is None and (value := self._alive.get(name)) is None:
            named, data = self._db.execute("SELECT named, data FROM shared WHERE name=?", (name,)).fetchone()
            value = self._read[name] = self.load(named, data)
            if type(value) is not tuple and type(value) is not bytes:
                keep_digest(value, name)
                self._alive[name] = value
        return value

    def load(self, named: bytes, data: bytes) -> Any:
        return _Unpickler(self, named, data, self._registered).load()


@cache
def _global(module: str, name: str) -> object:
    return pickle.Unpickler(io.BytesIO()).find_class(module, name)


class _Unpickler(pickle.Unpickler):
    def __init__(self, reader: _Reader, named: bytes, data: bytes, registered: Callable[[Any], object]) -> None:
        super().__init__(io.BytesIO(data))
        self._reader = reader
        self._named = named
        self._registered = registered

    def find_class(self, module: str, name: str) -> object:
        if module == __name__:
            if name == _shared.__name__:
                return self._shared
            if name == _registered.__name__:
                return self._registered
        return _global(module, name)

    def _shared(self, at: int) -> object:
        return self._reader.shared(self._named[at * 32:(at + 1) * 32])


def _names(named: bytes) -> list[Name]:
    return [named[at:at + 32] for at in range(0, len(named), 32)]


class KeptValues:
    """The file in ``folder``, for one process. One thread writes it; another may read it meanwhile."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._lock = Lock()
        self._db: sqlite3.Connection | None = None
        self._inode = 0
        self._version = 0
        """SQLite's count of the writes other processes made, when this one last looked."""
        self._known: set[Name] | None = None
        """The names the file has; None until a write asks."""
        self._held: dict[Family, dict[Key, object]] = {}
        """The entries of each group this process read or wrote last, which the file holds."""
        self._alive: WeakValueDictionary[Name, Any] = WeakValueDictionary()

    def holds(self, family: Family, entries: Mapping[Key, object]) -> bool:
        """Whether the group's entries in the file are known to be ``entries``, the same objects."""
        held = self._held.get(family)
        return held is not None and held.keys() == entries.keys() and all(held[key] is entries[key] for key in held)

    def read(self, family: Family, registered: Callable[[Any], object]) -> dict[Key, Any]:
        """The entries of a group, with ``registered`` giving the value of each key a registry knows one by."""
        with self._lock:
            try:
                if self._db is None and _inode(self.folder / _FILE) is None:
                    return {}
                db = self._opened()
                db.execute("BEGIN")
                try:
                    reader = _Reader(db, self._alive, registered)
                    rows = db.execute("SELECT named, data FROM entries WHERE family=?", (repr(family),)).fetchall()
                    found = dict(reader.load(*row) for row in rows)
                finally:
                    db.execute("COMMIT")
            except Exception:  # noqa: BLE001  A damaged file or pickle can raise anything; what it held is made again.
                self._discard()
                return {}
            self._held[family] = found
            return found

    def write(
        self, groups: Mapping[Family, Mapping[Key, object]], registered: Registered,
        families: Collection[Family] | None = None, pause: Callable[[], None] = lambda: None,
    ) -> int:
        """Make each of ``groups`` hold exactly its entries, and drop every group that is not of ``families``, if given.

        Returns the bytes added. A group with an entry that cannot be pickled is logged and holds none. ``pause`` is
        called before each group is pickled, while a reader can read.
        """
        try:
            with self._lock:
                known = self._names(self._opened())
            encoded = self._encoded(groups, known, registered, pause)
            with self._lock:
                db = self._opened()
                db.execute("BEGIN IMMEDIATE")
                try:
                    if (now := self._names(db)) is not known:
                        known = now
                        encoded = self._encoded(groups, known, registered, lambda: None)
                    size = _written(db, known, encoded, families)
                except BaseException:
                    db.execute("ROLLBACK")
                    self._known = None
                    raise
                db.execute("COMMIT")
                db.execute("PRAGMA wal_checkpoint(TRUNCATE)")  # The log would keep the size of its largest write.
                for family, group in encoded.groups.items():
                    self._held[family] = dict(groups[family]) if group.whole else {}
                if families is not None:
                    self._held = {family: held for family, held in self._held.items() if family in families}
                return size
        except sqlite3.Error:
            with self._lock:
                self._discard()
            return 0

    def _encoded(
        self, groups: Mapping[Family, Mapping[Key, object]], known: set[Name], registered: Registered,
        pause: Callable[[], None],
    ) -> _Encoded:
        writer = _Writer(known, registered)
        found = {}
        for family, entries in groups.items():
            pause()
            held = self._held.get(family, {})
            try:
                with walked_once():
                    added = {
                        repr(key): writer.entry(key, entry) for key, entry in entries.items() if held.get(key) is not entry
                    }
                found[family] = _Group(added, frozenset(repr(key) for key, entry in entries.items() if held.get(key) is entry))
            except Exception:  # noqa: BLE001  An entry the pickler refuses can raise anything; the group is not kept.
                _LOG.error("The work of %r could not be kept", family, exc_info=True)
                found[family] = _Group({}, frozenset(), whole=False)
        return _Encoded(found, writer.shared)

    def _names(self, db: sqlite3.Connection) -> set[Name]:
        """The names the file has: the same set as before, unless something but this process's writes has changed it,
        after which nothing is known of what it holds."""
        (version,) = db.execute("PRAGMA data_version").fetchone()
        if version != self._version:
            self._version, self._known = version, None
            self._held = {}
        if self._known is None:
            self._known = {name for (name,) in db.execute("SELECT name FROM shared")}
        return self._known

    def _opened(self) -> sqlite3.Connection:
        """The connection to the file now at its path, made if there is none: a cache collection can remove it."""
        path = self.folder / _FILE
        if self._db is not None:
            if _inode(path) == self._inode:
                return self._db
            self._close()
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.close(os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600))
        found = os.lstat(path)
        if found.st_uid != os.getuid() or found.st_mode & 0o077:
            raise sqlite3.DatabaseError("The kept values are not this user's own private file.")
        self._db = db = sqlite3.connect(path, timeout=300, check_same_thread=False, isolation_level=None)
        self._inode = found.st_ino
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=NORMAL")
        db.executescript(_TABLES)
        (self._version,) = db.execute("PRAGMA data_version").fetchone()
        return db

    def _close(self) -> None:
        if self._db is not None:
            self._db.close()
        self._db, self._known, self._held = None, None, {}

    def _discard(self) -> None:
        _LOG.error("What is kept in %s cannot be used; it is deleted", self.folder, exc_info=True)
        self._close()
        shutil.rmtree(self.folder, ignore_errors=True)


def _inode(path: Path) -> int | None:
    try:
        return os.lstat(path).st_ino
    except FileNotFoundError:
        return None


def _written(
    db: sqlite3.Connection, known: set[Name], encoded: _Encoded, families: Collection[Family] | None,
) -> int:
    """Make the file hold ``encoded``, and keep ``known`` the names it has; returns the bytes added."""
    uses: Counter[Name] = Counter()
    size = 0

    def drop(family: str, kept: Collection[str]) -> None:
        for key, in db.execute("SELECT key FROM entries WHERE family=?", (family,)).fetchall():
            if key not in kept:
                (named,) = db.execute("SELECT named FROM entries WHERE family=? AND key=?", (family, key)).fetchone()
                uses.subtract(_names(named))
                db.execute("DELETE FROM entries WHERE family=? AND key=?", (family, key))

    for family, group in encoded.groups.items():
        drop(repr(family), group.kept)
        db.executemany("INSERT INTO entries VALUES (?, ?, ?, ?)", [
            (repr(family), key, b"".join(data.named), data.data) for key, data in group.added.items()
        ])
        for data in group.added.values():
            uses.update(data.named)
            size += data.size
    if families is not None:
        current = {repr(family) for family in families}
        for family, in db.execute("SELECT DISTINCT family FROM entries").fetchall():
            if family not in current:
                drop(family, ())

    # Of the values the write pickled, those an entry leads to are added.
    rows = []
    reached = [name for name in uses if name not in known]
    while reached:
        if (name := reached.pop()) not in known:
            known.add(name)
            data = encoded.shared[name]
            rows.append((name, b"".join(data.named), data.data))
            size += data.size
            uses.update(data.named)
            reached.extend(data.named)
    db.executemany("INSERT INTO shared VALUES (?, ?, ?, 0)", rows)

    while uses:
        moved, uses = uses, Counter()
        db.executemany(
            "UPDATE shared SET uses=uses+? WHERE name=?", [(count, name) for name, count in moved.items() if count],
        )
        for name, count in moved.items():
            if count < 0:
                left, named = db.execute("SELECT uses, named FROM shared WHERE name=?", (name,)).fetchone()
                if left == 0:
                    db.execute("DELETE FROM shared WHERE name=?", (name,))
                    known.discard(name)
                    uses.subtract(_names(named))
    return size
