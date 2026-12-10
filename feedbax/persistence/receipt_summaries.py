"""What each receipt names, kept by receipt digest, so that a question about who holds an object is a lookup.

The same is kept for the refs an attempt writes (its job, checkpoint and execution refs), by Store, name and the ref
file's identity on disk, since one is replaced only by writing a new file.

A receipt is immutable and named by its digest, so its summary never changes: its attempt and request, the receipt it
supersedes, the objects it names in its own form and the producer receipts its inputs bound. Summaries are kept in
Studio's cache folder, in a file named by the summary's schema; they are never in a project or a Store, and deleting
them changes only time. One file serves every Store: a lookup returns receipts, which the caller narrows to those its
Store commits.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sqlite3
import threading

from pydantic import ValidationError

from feedbax.contracts.artifact_custody import ContentObjectRef, ContentTreeRef
from feedbax.contracts.effective_success import read_success_object
from feedbax.contracts.strict_json import StrictJsonError
from feedbax.home import CACHE_VARIABLE
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider, content_object_relative_path
from feedbax.persistence.receipt_closure import ReceiptClosure

SCHEMA = 1
_DIGEST = re.compile(rb"[0-9a-f]{64}")
_OWN, _PRODUCT, _INPUT = 0, 1, 2

_TABLES = """
CREATE TABLE IF NOT EXISTS receipts (
    receipt TEXT PRIMARY KEY, size INTEGER NOT NULL, attempt TEXT, request TEXT, supersedes TEXT,
    supersedes_size INTEGER, scanned INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS receipts_by_supersedes ON receipts(supersedes);
CREATE TABLE IF NOT EXISTS objects (
    receipt TEXT NOT NULL, object TEXT NOT NULL, size INTEGER NOT NULL, part INTEGER NOT NULL,
    PRIMARY KEY (receipt, part, object)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS objects_by_object ON objects(object);
CREATE TABLE IF NOT EXISTS producers (
    receipt TEXT NOT NULL, producer TEXT NOT NULL, size INTEGER NOT NULL, PRIMARY KEY (receipt, producer)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS producers_by_producer ON producers(producer);
CREATE TABLE IF NOT EXISTS checkpoints (
    receipt TEXT NOT NULL, attempt TEXT NOT NULL, PRIMARY KEY (receipt, attempt)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS retirements (record TEXT PRIMARY KEY, attempts TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS refs (
    store TEXT NOT NULL, name TEXT NOT NULL, signature TEXT NOT NULL, error TEXT, PRIMARY KEY (store, name)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS ref_objects (
    store TEXT NOT NULL, name TEXT NOT NULL, object TEXT NOT NULL, size INTEGER, receipt INTEGER NOT NULL,
    PRIMARY KEY (store, name, object)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS ref_objects_by_object ON ref_objects(store, object);
CREATE INDEX IF NOT EXISTS ref_objects_receipts ON ref_objects(store, name) WHERE receipt = 1;
CREATE TABLE IF NOT EXISTS trees (
    tree TEXT NOT NULL, object TEXT NOT NULL, size INTEGER NOT NULL, PRIMARY KEY (tree, object)
) WITHOUT ROWID;
"""


@dataclass(frozen=True)
class ReceiptSummary:
    receipt: ContentObjectRef
    attempt: str | None
    """None when the receipt fails the current format."""
    request: str | None
    supersedes: ContentObjectRef | None
    scanned: bool
    """The receipt fails the current format, so ``own`` is every stored object its bytes reach by digest."""
    own: tuple[ContentObjectRef, ...]
    """The receipt itself and what only its custody holds: its request and documents, evidence, continuation,
    exclusion proofs and content inputs."""
    products: tuple[ContentObjectRef, ...]
    """Its products' objects in the receipt's own form."""
    inputs: tuple[ContentObjectRef, ...]
    """What its inputs need that a producer's custody holds."""
    producers: tuple[ContentObjectRef, ...]
    checkpoints: tuple[str, ...]
    """The attempts whose checkpoint publications its inputs bound."""


@dataclass(frozen=True)
class RefSummary:
    """What one ref names: objects it holds itself, and receipts whose holds it holds; or why it cannot be walked."""

    name: str
    signature: str
    objects: frozenset[str] = frozenset()
    receipts: tuple[ContentObjectRef, ...] = ()
    error: str | None = None


def format_error(error: BaseException) -> bool:
    """Whether ``error`` says some bytes fail the current format."""
    return isinstance(error, (ValidationError, StrictJsonError)) or (
        error.__cause__ is not None and format_error(error.__cause__)
    )


def scan_references(store: ImmutableArtifactBlobProvider, roots: Iterable[ContentObjectRef]) -> dict[str, int]:
    """Every stored object reachable by digest from ``roots``, with its size: each 64-hex string that names a stored
    object, scanning every such object that is JSON in turn. Over-counts, which is safe both for what is kept and for
    what is removed."""
    found: dict[str, int] = {}
    pending = [ref.sha256 for ref in roots]
    while pending:
        digest = pending.pop()
        if digest in found:
            continue
        path = store.root / content_object_relative_path(digest)
        try:
            with open(path, "rb") as stream:
                found[digest] = os.fstat(stream.fileno()).st_size
                first = stream.read(1)
                if first not in (b"{", b"["):
                    continue
                raw = first + stream.read()
        except FileNotFoundError:
            continue
        pending.extend(match.decode() for match in set(_DIGEST.findall(raw)))
    return found


def _summarise(closure: ReceiptClosure, ref: ContentObjectRef) -> ReceiptSummary:
    try:
        receipt = read_success_object(ref, closure.read)
        parts = closure.parts(ref)
    except (ValueError, OSError) as error:
        if not format_error(error):
            raise
        own = tuple(ContentObjectRef(item) for item in scan_references(closure.store, (ref,)).items())
        return ReceiptSummary(ref, None, None, None, True, own, (), (), (), ())
    return ReceiptSummary(
        ref, receipt.attempt, receipt.request.id, receipt.supersedes, False,
        parts.own, parts.products, parts.inputs, parts.producers, parts.checkpoints,
    )


def _refs(rows: Iterable[tuple[str, int]]) -> tuple[ContentObjectRef, ...]:
    return tuple(ContentObjectRef((digest, size)) for digest, size in rows)


class ReceiptSummaries:
    """The summaries kept in ``folder``, or in memory for this object's life when ``folder`` is None."""

    def __init__(self, folder: Path | None) -> None:
        if folder is None:
            target = ":memory:"
        else:
            folder.mkdir(parents=True, exist_ok=True)
            target = str(folder / f"summaries-v{SCHEMA}.sqlite")
        self._db = sqlite3.connect(target, timeout=30, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_TABLES)
        self._lock = threading.Lock()
        self._held: dict[str, ReceiptSummary] = {}

    @classmethod
    def studio(cls) -> ReceiptSummaries:
        """The summaries in the cache folder this process's Studio home names; in memory when it names none."""
        folder = os.environ.get(CACHE_VARIABLE)
        return cls(Path(folder) / "receipts" if folder else None)

    def close(self) -> None:
        self._db.close()

    def _query(self, sql: str, *values: object) -> list[tuple]:
        with self._lock:
            return self._db.execute(sql, values).fetchall()

    def known(self, receipts: Collection[str]) -> set[str]:
        """Those of ``receipts`` that have a summary."""
        return {row[0] for row in self._query(
            "SELECT receipt FROM receipts WHERE receipt IN (SELECT value FROM json_each(?))", json.dumps(sorted(receipts)),
        )}

    def ensure(self, closure: ReceiptClosure, refs: Iterable[ContentObjectRef]) -> dict[str, str]:
        """Summarise and keep each receipt of ``refs`` that has no summary, reading through ``closure``; why each that
        could not be summarised could not, by digest."""
        wanted = {ref.sha256: ref for ref in refs}
        missing = [wanted[digest] for digest in sorted(wanted.keys() - self.known(wanted))]
        made, failed = [], {}
        for ref in missing:
            try:
                made.append(_summarise(closure, ref))
            except (ValueError, OSError) as error:
                failed[ref.sha256] = str(error)
        if made:
            self._keep(made)
        return failed

    def _keep(self, summaries: list[ReceiptSummary]) -> None:
        with self._lock, self._db:
            self._db.execute("BEGIN")
            for item in summaries:
                if self._db.execute(
                    "INSERT OR IGNORE INTO receipts VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (item.receipt.sha256, item.receipt.size_bytes, item.attempt, item.request,
                     *((None, None) if item.supersedes is None else (item.supersedes.sha256, item.supersedes.size_bytes)),
                     int(item.scanned)),
                ).rowcount == 0:
                    continue
                self._db.executemany("INSERT OR IGNORE INTO objects VALUES (?, ?, ?, ?)", [
                    (item.receipt.sha256, ref.sha256, ref.size_bytes, part)
                    for part, refs in ((_OWN, item.own), (_PRODUCT, item.products), (_INPUT, item.inputs))
                    for ref in refs
                ])
                self._db.executemany("INSERT OR IGNORE INTO producers VALUES (?, ?, ?)", [
                    (item.receipt.sha256, ref.sha256, ref.size_bytes) for ref in item.producers
                ])
                self._db.executemany("INSERT OR IGNORE INTO checkpoints VALUES (?, ?)", [
                    (item.receipt.sha256, attempt) for attempt in item.checkpoints
                ])

    def get(self, closure: ReceiptClosure, ref: ContentObjectRef) -> ReceiptSummary:
        """The summary of the receipt at ``ref``, made and kept first if it has none; raises when it cannot be made."""
        if (held := self._held.get(ref.sha256)) is not None:
            return held
        if (error := self.ensure(closure, (ref,)).get(ref.sha256)) is not None:
            raise ValueError(error)
        ((size, attempt, request, supersedes, superseded_size, scanned),) = self._query(
            "SELECT size, attempt, request, supersedes, supersedes_size, scanned FROM receipts WHERE receipt=?", ref.sha256,
        )
        parts: dict[int, list[tuple[str, int]]] = {_OWN: [], _PRODUCT: [], _INPUT: []}
        for digest, object_size, part in self._query("SELECT object, size, part FROM objects WHERE receipt=?", ref.sha256):
            parts[part].append((digest, object_size))
        superseded = None if supersedes is None else ContentObjectRef((supersedes, superseded_size))
        summary = self._held[ref.sha256] = ReceiptSummary(
            ContentObjectRef((ref.sha256, size)), attempt, request, superseded, bool(scanned),
            _refs(parts[_OWN]), _refs(parts[_PRODUCT]), _refs(parts[_INPUT]),
            _refs(self._query("SELECT producer, size FROM producers WHERE receipt=?", ref.sha256)),
            tuple(row[0] for row in self._query("SELECT attempt FROM checkpoints WHERE receipt=?", ref.sha256)),
        )
        return summary

    def holders(self, objects: Collection[str]) -> dict[str, set[str]]:
        """Each of ``objects`` that some summarised receipt names, with those receipts."""
        found: dict[str, set[str]] = {}
        for digest, receipt in self._query(
            "SELECT object, receipt FROM objects WHERE object IN (SELECT value FROM json_each(?))",
            json.dumps(sorted(objects)),
        ):
            found.setdefault(digest, set()).add(receipt)
        return found

    def readers(self, receipts: Collection[str]) -> dict[str, set[str]]:
        """Each of ``receipts`` that a summarised receipt's inputs bound, with the receipts that bound it."""
        found: dict[str, set[str]] = {}
        for producer, receipt in self._query(
            "SELECT producer, receipt FROM producers WHERE producer IN (SELECT value FROM json_each(?))",
            json.dumps(sorted(receipts)),
        ):
            found.setdefault(producer, set()).add(receipt)
        return found

    def successors(self, receipts: Collection[str]) -> dict[str, set[str]]:
        """Each of ``receipts`` that a summarised receipt supersedes, with the receipts that supersede it."""
        found: dict[str, set[str]] = {}
        for superseded, receipt in self._query(
            "SELECT supersedes, receipt FROM receipts WHERE supersedes IN (SELECT value FROM json_each(?))",
            json.dumps(sorted(receipts)),
        ):
            found.setdefault(superseded, set()).add(receipt)
        return found

    def attempts(self, receipts: Collection[str]) -> dict[str, tuple[str | None, str | None]]:
        """The attempt and request of each of ``receipts`` that has a summary."""
        return {receipt: (attempt, request) for receipt, attempt, request in self._query(
            "SELECT receipt, attempt, request FROM receipts WHERE receipt IN (SELECT value FROM json_each(?))",
            json.dumps(sorted(receipts)),
        )}

    def tree(self, store: ImmutableArtifactBlobProvider, tree: ContentTreeRef) -> tuple[ContentObjectRef, ...]:
        """The descriptor and member objects of ``tree``, read from the Store once."""
        digest = tree.descriptor.sha256
        rows = self._query("SELECT object, size FROM trees WHERE tree=?", digest)
        if rows:
            return _refs(rows)
        members = (tree.descriptor, *(member.object for member in store.get_tree(tree).files))
        with self._lock, self._db:
            self._db.execute("BEGIN")
            self._db.executemany("INSERT OR IGNORE INTO trees VALUES (?, ?, ?)", [
                (digest, ref.sha256, ref.size_bytes) for ref in members
            ])
        return members

    def ref_signatures(self, store: str) -> dict[str, str]:
        """The identity on disk of each ref of ``store`` that has a summary, by name."""
        return dict(self._query("SELECT name, signature FROM refs WHERE store=?", store))

    def keep_refs(self, store: str, made: Iterable[RefSummary], gone: Collection[str]) -> None:
        """Keep ``made``, replacing any earlier summary of the same names, and forget ``gone``."""
        made = list(made)
        with self._lock, self._db:
            self._db.execute("BEGIN")
            for name in (*gone, *(item.name for item in made)):
                self._db.execute("DELETE FROM refs WHERE store=? AND name=?", (store, name))
                self._db.execute("DELETE FROM ref_objects WHERE store=? AND name=?", (store, name))
            for item in made:
                self._db.execute("INSERT INTO refs VALUES (?, ?, ?, ?)", (store, item.name, item.signature, item.error))
                self._db.executemany("INSERT OR IGNORE INTO ref_objects VALUES (?, ?, ?, ?, ?)", [
                    *((store, item.name, digest, None, 0) for digest in item.objects),
                    *((store, item.name, ref.sha256, ref.size_bytes, 1) for ref in item.receipts),
                ])

    def ref_holders(self, store: str, objects: Collection[str]) -> dict[str, set[str]]:
        """Each of ``objects`` that a summarised ref of ``store`` names directly, with those refs' names."""
        found: dict[str, set[str]] = {}
        for digest, name in self._query(
            "SELECT object, name FROM ref_objects WHERE store=? AND object IN (SELECT value FROM json_each(?))",
            store, json.dumps(sorted(objects)),
        ):
            found.setdefault(digest, set()).add(name)
        return found

    def ref_receipts(self, store: str) -> dict[str, tuple[ContentObjectRef, ...]]:
        """The receipts each summarised ref of ``store`` names as receipt roots, for those that name any."""
        found: dict[str, list[tuple[str, int]]] = {}
        for name, digest, size in self._query(
            "SELECT name, object, size FROM ref_objects WHERE store=? AND receipt=1", store,
        ):
            found.setdefault(name, []).append((digest, size))
        return {name: _refs(rows) for name, rows in found.items()}

    def ref_errors(self, store: str) -> dict[str, str]:
        """Why each summarised ref of ``store`` that cannot be walked cannot be."""
        return dict(self._query("SELECT name, error FROM refs WHERE store=? AND error IS NOT NULL", store))

    def retired(self, records: Collection[str], read: Callable[[str], Iterable[str]]) -> frozenset[str]:
        """The attempts the retirement records ``records`` retired, reading with ``read`` only records not read
        before."""
        wanted = json.dumps(sorted(records))
        known = dict(self._query(
            "SELECT record, attempts FROM retirements WHERE record IN (SELECT value FROM json_each(?))", wanted,
        ))
        new = {record: sorted(read(record)) for record in sorted(set(records) - known.keys())}
        if new:
            with self._lock, self._db:
                self._db.execute("BEGIN")
                self._db.executemany("INSERT OR IGNORE INTO retirements VALUES (?, ?)", [
                    (record, json.dumps(attempts)) for record, attempts in new.items()
                ])
        return frozenset(
            attempt for attempts in (*map(json.loads, known.values()), *new.values()) for attempt in attempts
        )
