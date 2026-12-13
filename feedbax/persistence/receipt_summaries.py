"""The record: what each receipt names, kept by receipt digest, and what each ref of a Store names, kept per Store and
advanced by the Store's journal, so that a question about who holds an object is a lookup.

A receipt is immutable and named by its digest, so its summary never changes: its attempt, request and effective
binding, the receipt it supersedes, the objects it names in its own form, the producer receipts
its inputs bound and the files outside Feedbax its evidence recorded. A ref's summary is kept under the Store's root with the journal cursor it
holds; `ReceiptSummaries.sync` reads only the refs the journal names after that cursor. The record is kept in Studio's
cache folder, in a file named by its schema; it is never in a project or a Store, and deleting it changes only time.
Opening the file deletes the ref summaries of each Store whose folder is gone.
One file serves every Store: a receipt lookup returns receipts, which the caller narrows to those its Store commits.
A receipt's recorded files are also made alone, when a status asks for them (`files`), without its parts.
The same file keeps, for a backend, the digest of each data file it hashed, by the file's path and stamp, so that a
restarted backend hashes no unchanged file (`feedbax.validity.occurrence.DigestTable`).
A retirement record's ref is summarised with the attempts the retirement removed, so that the record that removed an
attempt's result is a lookup (`removal`).
A Train's publication is summarised once, by its digest, with the publication before it in its lineage and what it
adds; its attempt header once for all of its publications. A ref naming a publication keeps only that publication, and
`chain` follows the lineage through the summaries, so a new publication costs the record what it adds.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sqlite3
import threading

from pydantic import ValidationError

from feedbax.contracts.artifact_custody import ContentObjectRef, ContentTreeRef
from feedbax.contracts.code_validity import SourcePath
from feedbax.contracts.effective_success import read_success_object
from feedbax.contracts.store_closure import StoreClosureRef
from feedbax.contracts.strict_json import StrictJsonError, strict_json_loads
from feedbax.feeds import Changed, Cursor
from feedbax.file_feed import FileStamp
from feedbax.home import CACHE_VARIABLE
from feedbax.persistence.artifact_custody import (
    ImmutableArtifactBlobProvider, _read_store_document, content_object_relative_path,
)
from feedbax.persistence.evidence import RecordedFile, recorded_files
from feedbax.persistence.store_refs import ref_files, ref_names
from feedbax.persistence.store_snapshot import RETIRED_REFS
from feedbax.persistence.receipt_closure import ReceiptClosure, selection_roots
from feedbax.persistence.train_job import (
    TrainAttempt, TrainPublication, attempt_parts, publication_parts, read_attempt_header, read_publication_object,
)

SCHEMA = 10
_DIGEST = re.compile(rb"[0-9a-f]{64}")
_OWN, _PRODUCT, _INPUT, _RELEASABLE = 0, 1, 2, 3
_OBJECT, _RECEIPT, _PUBLICATION, _TREE = 0, 1, 2, 3
"""What a row of ``ref_objects`` or ``publication_objects`` names: an object; a receipt whose holds it holds; in a ref,
the newest publication of a Train chain it holds; in a publication, a tree by its descriptor, whose members ``trees``
keeps."""

_TABLES = """
CREATE TABLE IF NOT EXISTS receipts (
    receipt TEXT PRIMARY KEY, size INTEGER NOT NULL, attempt TEXT, request TEXT, effective TEXT, supersedes TEXT,
    supersedes_size INTEGER, scanned INTEGER NOT NULL, recovery TEXT
);
CREATE INDEX IF NOT EXISTS receipts_by_supersedes ON receipts(supersedes);
CREATE TABLE IF NOT EXISTS objects (
    receipt TEXT NOT NULL, object TEXT NOT NULL, size INTEGER NOT NULL, part INTEGER NOT NULL, output TEXT NOT NULL,
    PRIMARY KEY (receipt, part, object, output)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS objects_by_object ON objects(object);
CREATE TABLE IF NOT EXISTS producers (
    receipt TEXT NOT NULL, producer TEXT NOT NULL, size INTEGER NOT NULL, PRIMARY KEY (receipt, producer)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS producers_by_producer ON producers(producer);
CREATE TABLE IF NOT EXISTS files (
    receipt TEXT NOT NULL, scope TEXT NOT NULL, path TEXT NOT NULL, sha256 TEXT, indeterminate INTEGER NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS files_by_receipt ON files(receipt, scope, path, ifnull(sha256, ''), indeterminate);
CREATE TABLE IF NOT EXISTS files_made (receipt TEXT PRIMARY KEY) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS stores (store TEXT PRIMARY KEY, instance TEXT NOT NULL, position INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS refs (
    store TEXT NOT NULL, name TEXT NOT NULL, held INTEGER NOT NULL, accepted TEXT, error TEXT, gap TEXT,
    PRIMARY KEY (store, name)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS unstated (
    store TEXT NOT NULL, request TEXT NOT NULL, since TEXT NOT NULL, PRIMARY KEY (store, request)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS ref_objects (
    store TEXT NOT NULL, name TEXT NOT NULL, object TEXT NOT NULL, size INTEGER, kind INTEGER NOT NULL,
    PRIMARY KEY (store, name, object)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS ref_objects_by_object ON ref_objects(store, object);
CREATE INDEX IF NOT EXISTS ref_objects_receipts ON ref_objects(store, name) WHERE kind = 1;
CREATE TABLE IF NOT EXISTS publications (
    publication TEXT PRIMARY KEY, size INTEGER NOT NULL, previous TEXT, previous_size INTEGER, header TEXT NOT NULL,
    manifest TEXT NOT NULL, prefix TEXT, prefix_size INTEGER, completed INTEGER NOT NULL, parts INTEGER NOT NULL
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS publications_by_previous ON publications(previous);
CREATE INDEX IF NOT EXISTS publications_by_manifest ON publications(manifest);
CREATE TABLE IF NOT EXISTS train_attempts (
    header TEXT PRIMARY KEY, attempt TEXT NOT NULL, request TEXT NOT NULL, resumed TEXT, resumed_size INTEGER
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS publication_objects (
    node TEXT NOT NULL, object TEXT NOT NULL, size INTEGER NOT NULL, kind INTEGER NOT NULL, PRIMARY KEY (node, object)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS removed_attempts (
    store TEXT NOT NULL, name TEXT NOT NULL, attempt TEXT NOT NULL, at TEXT NOT NULL, PRIMARY KEY (store, attempt, name)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS digests (
    path TEXT PRIMARY KEY, ino INTEGER NOT NULL, size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL,
    ctime_ns INTEGER NOT NULL, sha256 TEXT NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS trees (
    tree TEXT NOT NULL, object TEXT NOT NULL, size INTEGER NOT NULL, PRIMARY KEY (tree, object)
) WITHOUT ROWID;
"""


@dataclass(frozen=True)
class ReceiptSummary:
    receipt: ContentObjectRef
    attempt: str | None
    """None when the receipt itself fails the current format."""
    request: str | None
    effective: str | None
    supersedes: ContentObjectRef | None
    scanned: bool
    """The receipt, its parts or its files fail the current format, so ``own`` is every stored object its bytes reach
    by digest, and it names no products, inputs or producers."""
    own: tuple[ContentObjectRef, ...]
    """The receipt itself and what only its custody holds: its request and documents, evidence, continuation,
    exclusion proofs and content inputs."""
    products: tuple[tuple[str, ContentObjectRef], ...]
    """Its products' objects in the receipt's own form, each with its product's name."""
    inputs: tuple[ContentObjectRef, ...]
    """What its inputs need that a producer's custody holds."""
    producers: tuple[ContentObjectRef, ...]
    releasable: tuple[tuple[str, ContentObjectRef], ...]
    """Those of ``products`` a release can drop: the kept datasets'."""
    files: frozenset[RecordedFile] = frozenset()
    recovery: str | None = None
    """The Train attempt whose checkpoint this result's attempt resumed from, whose entry its lineage reads."""


@dataclass(frozen=True)
class RefSummary:
    """What one ref names: objects it holds itself, and receipts whose holds it holds; or why it cannot be walked. An
    attempt ref names its receipt and holds nothing."""

    name: str
    objects: Mapping[str, int | None] = field(default_factory=dict)
    """Each object the ref names itself, with its size where the ref's form gives it."""
    receipts: tuple[ContentObjectRef, ...] = ()
    held: bool = True
    accepted: datetime | None = None
    error: str | None = None
    gap: str | None = None
    """What the liveness cannot say about this ref's form, which blocks removing unreferenced objects."""
    retirement: Retirement | None = None
    """What a retirement record's ref says the retirement removed."""
    publications: tuple[ContentObjectRef, ...] = ()
    """The newest publication of each Train chain the ref holds; `ReceiptSummaries.chain` gives what each holds."""


@dataclass(frozen=True)
class Chain:
    """What a Train publication chain holds: its objects with their sizes, and the producer receipts its attempts'
    inputs bound, whose holds it holds."""

    objects: Mapping[str, int]
    receipts: tuple[ContentObjectRef, ...]


@dataclass(frozen=True)
class Retirement:
    """The attempts one retirement removed from its Store, and when."""

    at: datetime
    attempts: tuple[str, ...]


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


def _summarise(
    closure: ReceiptClosure, ref: ContentObjectRef, made: frozenset[RecordedFile] | None = None,
) -> ReceiptSummary:
    """The summary of the receipt at ``ref``. When the receipt reads but its parts or files fail the current format, it
    keeps what the receipt says (attempt, request, effective id, ``supersedes``, recovery) and is scanned; only a
    receipt that itself fails the format says none of these."""
    receipt = None
    try:
        receipt = read_success_object(ref, closure.read)
        parts = closure.parts(ref)
        files = recorded_files(closure.store, receipt) if made is None else made
    except (ValueError, OSError) as error:
        if not format_error(error):
            raise
        own = tuple(ContentObjectRef(item) for item in scan_references(closure.store, (ref,)).items())
        if receipt is None:
            return ReceiptSummary(ref, None, None, None, None, True, own, (), (), (), ())
        return ReceiptSummary(
            ref, receipt.attempt, receipt.request.id, receipt.effective, receipt.supersedes, True, own, (), (), (), (),
            recovery=None if receipt.recovery is None else receipt.recovery.run_id,
        )
    return ReceiptSummary(
        ref, receipt.attempt, receipt.request.id, receipt.effective, receipt.supersedes, False,
        parts.own, parts.products, parts.inputs, parts.producers, parts.releasable, files,
        None if receipt.recovery is None else receipt.recovery.run_id,
    )


def _ref_value(store: ImmutableArtifactBlobProvider, name: str) -> dict | None:
    record = _read_store_document(store._ref_path(name))
    return None if record is None else record[1]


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
            for other in folder.glob("summaries-v*.sqlite*"):
                if not other.name.startswith(f"summaries-v{SCHEMA}.sqlite"):
                    other.unlink(missing_ok=True)
        self._db = sqlite3.connect(target, timeout=30, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_TABLES)
        if folder is not None:
            self._forget_gone_stores()
        self._lock = threading.Lock()
        self._syncing = threading.Lock()
        self._held: dict[str, ReceiptSummary] = {}

    def _forget_gone_stores(self) -> None:
        """Delete the ref and unstated rows of each Store whose folder is gone."""
        gone = [(store,) for (store,) in self._db.execute("SELECT store FROM stores") if not Path(store).is_dir()]
        if gone:
            with self._db:
                self._db.execute("BEGIN IMMEDIATE")
                for table in ("ref_objects", "refs", "unstated", "removed_attempts", "stores"):
                    self._db.executemany(f"DELETE FROM {table} WHERE store=?", gone)

    @classmethod
    def studio(cls) -> ReceiptSummaries:
        """This process's summaries, in the cache folder its Studio home names; in memory when it names none. Its
        connection is shared by every thread, each statement under one lock."""
        return _studio(os.environ.get(CACHE_VARIABLE))

    def digest(self, path: str, stamp: FileStamp) -> str | None:
        """The digest kept for the file at ``path`` when its stamp was ``stamp``."""
        rows = self._query(
            "SELECT sha256 FROM digests WHERE path=? AND ino=? AND size=? AND mtime_ns=? AND ctime_ns=?", path, *stamp,
        )
        return rows[0][0] if rows else None

    def keep_digest(self, path: str, stamp: FileStamp, sha256: str) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO digests VALUES (?, ?, ?, ?, ?, ?)", (path, *stamp, sha256))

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
                made.append(_summarise(closure, ref, self._made_files(ref.sha256)))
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
                    "INSERT OR IGNORE INTO receipts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (item.receipt.sha256, item.receipt.size_bytes, item.attempt, item.request, item.effective,
                     *((None, None) if item.supersedes is None else (item.supersedes.sha256, item.supersedes.size_bytes)),
                     int(item.scanned), item.recovery),
                ).rowcount == 0:
                    continue
                self._db.executemany("INSERT OR IGNORE INTO objects VALUES (?, ?, ?, ?, ?)", [
                    (item.receipt.sha256, ref.sha256, ref.size_bytes, part, output)
                    for part, refs in (
                        (_OWN, (("", ref) for ref in item.own)), (_PRODUCT, item.products),
                        (_INPUT, (("", ref) for ref in item.inputs)), (_RELEASABLE, item.releasable),
                    )
                    for output, ref in refs
                ])
                if not item.scanned:
                    self._keep_files(item.receipt.sha256, item.files)
                self._db.executemany("INSERT OR IGNORE INTO producers VALUES (?, ?, ?)", [
                    (item.receipt.sha256, ref.sha256, ref.size_bytes) for ref in item.producers
                ])

    def _keep_files(self, receipt: str, files: Iterable[RecordedFile]) -> None:
        """Keep the files ``receipt`` recorded, and that they are made; the caller holds the lock in a transaction."""
        self._db.executemany("INSERT OR IGNORE INTO files VALUES (?, ?, ?, ?, ?)", [
            (receipt, path.scope, path.path, sha256, int(indeterminate)) for path, sha256, indeterminate in files
        ])
        self._db.execute("INSERT OR IGNORE INTO files_made VALUES (?)", (receipt,))

    def _made_files(self, receipt: str) -> frozenset[RecordedFile] | None:
        """The files kept for ``receipt``, or None when they are not made."""
        if not self._query("SELECT 1 FROM files_made WHERE receipt=?", receipt):
            return None
        return frozenset(
            (SourcePath(scope=scope, path=path), sha256, bool(indeterminate))
            for scope, path, sha256, indeterminate in self._query(
                "SELECT scope, path, sha256, indeterminate FROM files WHERE receipt=?", receipt,
            )
        )

    def files(self, receipt: ContentObjectRef, read: Callable[[], Iterable[RecordedFile]]) -> frozenset[RecordedFile]:
        """The files outside Feedbax that the receipt at ``receipt`` recorded, with its evidence and the evidence it
        continues: kept by its digest, and made with ``read`` the first time they are asked for, without the rest of
        its summary."""
        if (made := self._made_files(receipt.sha256)) is not None:
            return made
        found = frozenset(file for file in read() if file[0].scope != "feedbax")
        with self._lock, self._db:
            self._db.execute("BEGIN")
            self._keep_files(receipt.sha256, found)
        return found

    def get(self, closure: ReceiptClosure, ref: ContentObjectRef) -> ReceiptSummary:
        """The summary of the receipt at ``ref``, made and kept first if it has none; raises when it cannot be made."""
        if (held := self._held.get(ref.sha256)) is not None:
            return held
        if (error := self.ensure(closure, (ref,)).get(ref.sha256)) is not None:
            raise ValueError(error)
        ((size, attempt, request, effective, supersedes, superseded_size, scanned, recovery),) = self._query(
            "SELECT size, attempt, request, effective, supersedes, supersedes_size, scanned, recovery FROM receipts "
            "WHERE receipt=?", ref.sha256,
        )
        parts: dict[int, dict[tuple[str, str], int]] = {_OWN: {}, _PRODUCT: {}, _INPUT: {}, _RELEASABLE: {}}
        for digest, object_size, part, output in self._query(
            "SELECT object, size, part, output FROM objects WHERE receipt=?", ref.sha256,
        ):
            parts[part][output, digest] = object_size

        def plain(part: int) -> tuple[ContentObjectRef, ...]:
            return _refs({digest: object_size for (_, digest), object_size in parts[part].items()}.items())

        def named(part: int) -> tuple[tuple[str, ContentObjectRef], ...]:
            return tuple((output, ContentObjectRef((digest, size))) for (output, digest), size in parts[part].items())

        files = self._made_files(ref.sha256) or frozenset()
        superseded = None if supersedes is None else ContentObjectRef((supersedes, superseded_size))
        summary = self._held[ref.sha256] = ReceiptSummary(
            ContentObjectRef((ref.sha256, size)), attempt, request, effective, superseded, bool(scanned),
            plain(_OWN), named(_PRODUCT), plain(_INPUT),
            _refs(self._query("SELECT producer, size FROM producers WHERE receipt=?", ref.sha256)),
            named(_RELEASABLE), files, recovery,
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

    def recoveries(self, receipts: Collection[str]) -> dict[str, str]:
        """The attempt each of ``receipts`` that resumed a Train resumed from, by receipt."""
        return dict(self._query(
            "SELECT receipt, recovery FROM receipts WHERE recovery IS NOT NULL "
            "AND receipt IN (SELECT value FROM json_each(?))", json.dumps(sorted(receipts)),
        ))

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

    def sync(self, store: ImmutableArtifactBlobProvider, closure: ReceiptClosure | None = None) -> str:
        """Bring the summaries of ``store``'s refs up to date: read the refs its journal names after the cursor kept,
        or every ref when the journal cannot say, and summarise each receipt they newly name, reading through
        ``closure``; the key the ref summaries are kept under."""
        key = str(store.root)
        with self._syncing:
            while True:
                kept = self.cursor(key)
                answer = store.changes(kept)
                if isinstance(answer, Changed):
                    if answer.cursor == kept:
                        return key
                    names = sorted({name.removeprefix("refs/") for name in answer.names if name.startswith("refs/")})
                    values = {name: self._read(store, name) for name in names}
                else:
                    with store._shared_lock():
                        values = {
                            name: self._read(store, name) for name, _ in ref_files(store)
                            if not any(part.startswith(".") for part in name.split("/"))
                        }
                made = [self._ref_summary(store, name, value) for name, value in values.items() if value is not None]
                self.ensure(closure or ReceiptClosure(store), (ref for item in made for ref in item.receipts))
                gone = [name for name, value in values.items() if value is None]
                if self._keep_refs(key, kept, answer.cursor, made, gone, every=not isinstance(answer, Changed)):
                    return key

    @staticmethod
    def _read(store: ImmutableArtifactBlobProvider, name: str) -> dict | BaseException | None:
        try:
            return _ref_value(store, name)
        except (ValueError, OSError) as error:
            return error

    def _ref_summary(self, store: ImmutableArtifactBlobProvider, name: str, value: dict | BaseException) -> RefSummary:
        try:
            if isinstance(value, BaseException):
                raise value
            names = ref_names(name, value)
            found: list[ContentObjectRef] = []
            receipts: tuple[ContentObjectRef, ...] = ()
            publications: tuple[ContentObjectRef, ...] = ()
            if names.selection is not None:
                roots = selection_roots(names.selection)
                receipts = tuple(root.receipt for root in roots.receipts)
                publications = roots.publications
                for tip in publications:
                    self._index(store, tip)
                found.extend(item for root in roots.receipts for item in root.validity_records)
                found.extend(roots.objects)
                for tree in roots.trees:
                    found.extend(self.tree(store, tree))
            for target in names.targets:
                if target.ref_kind == "tree":
                    assert target.tree is not None
                    found.extend(self.tree(store, target.tree))
                elif target.ref_kind == "object":
                    assert target.object is not None
                    found.append(target.object)
                else:
                    assert target.manifest is not None
                    found.append(target.manifest.object)
            retirement = _retirement(store, names.selection) if name.startswith(f"{RETIRED_REFS}/") else None
        except (ValueError, OSError) as error:
            return RefSummary(name, error=str(error))
        objects = {item.sha256: item.size_bytes for item in found}
        gap = "; ".join(names.gaps) or None
        return RefSummary(
            name, objects, receipts, names.held, names.accepted, gap=gap, retirement=retirement, publications=publications,
        )

    def record(
        self, header_ref: ContentObjectRef, header: TrainAttempt,
        published: Sequence[tuple[ContentObjectRef, TrainPublication]],
    ) -> None:
        """Index publications as their write or collection makes them, from the objects in hand: one row each, and
        their attempt's header once. What each holds is summarised when a walk of their chain first asks for it."""
        own, bound = attempt_parts(header_ref, header)
        resumed = header.resumed
        with self._lock, self._db:
            self._db.execute("BEGIN")
            if self._db.execute(
                "INSERT OR IGNORE INTO train_attempts VALUES (?, ?, ?, ?, ?)",
                (header_ref.sha256, header.attempt, header.request.id,
                 *((None, None) if resumed is None else (resumed.sha256, resumed.size_bytes))),
            ).rowcount:
                self._db.executemany("INSERT OR IGNORE INTO publication_objects VALUES (?, ?, ?, ?)", [
                    *((header_ref.sha256, item.sha256, item.size_bytes, _OBJECT) for item in own),
                    *((header_ref.sha256, item.sha256, item.size_bytes, _RECEIPT) for item in bound),
                ])
            self._db.executemany("INSERT OR IGNORE INTO publications VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)", [
                _publication_row(ref, publication, publication.previous or resumed) for ref, publication in published
            ])

    def _index(self, store: ImmutableArtifactBlobProvider, tip: ContentObjectRef) -> None:
        """Index each publication of the lineage from ``tip`` back to the first one the record has: what was
        published since the record last saw the lineage, read once."""
        ref: ContentObjectRef | None = tip
        while ref is not None and not self._query("SELECT 1 FROM publications WHERE publication=?", ref.sha256):
            publication = read_publication_object(store, ref)
            header = publication.attempt
            known = self._query("SELECT attempt, resumed, resumed_size FROM train_attempts WHERE header=?", header.sha256)
            if known:
                ((attempt, resumed, resumed_size),) = known
                previous = publication.previous or (
                    None if resumed is None else ContentObjectRef((resumed, resumed_size))
                )
                if publication.checkpoint.pointer.run_id != attempt:
                    raise ValueError("A Train publication names a checkpoint of another attempt")
                with self._lock, self._db:
                    self._db.execute(
                        "INSERT OR IGNORE INTO publications VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)",
                        _publication_row(ref, publication, previous),
                    )
            else:
                decoded = read_attempt_header(store, header)
                if publication.checkpoint.pointer.run_id != decoded.attempt:
                    raise ValueError("A Train publication names a checkpoint of another attempt")
                self.record(header, decoded, ((ref, publication),))
                previous = publication.previous or decoded.resumed
            ref = previous

    def _complete(self, store: ImmutableArtifactBlobProvider, tip: ContentObjectRef) -> None:
        """Index each publication of the lineage from ``tip`` the record lacks: those published since it last saw the
        lineage, and any whose row a removal forgot."""
        while gaps := self._query("""WITH RECURSIVE chain(publication, size) AS (
                SELECT ?, ? UNION SELECT p.previous, p.previous_size FROM publications p
                JOIN chain c ON p.publication = c.publication WHERE p.previous IS NOT NULL)
            SELECT publication, size FROM chain WHERE publication NOT IN (SELECT publication FROM publications)""",
            tip.sha256, tip.size_bytes,
        ):
            for gap in gaps:
                self._index(store, ContentObjectRef(gap))

    def lineage(
        self, store: ImmutableArtifactBlobProvider, tip: ContentObjectRef,
    ) -> tuple[tuple[ContentObjectRef, int], ...]:
        """Each publication of the lineage from ``tip``, newest first, with the update it saved, from the record."""
        self._complete(store, tip)
        return tuple((ContentObjectRef((digest, size)), completed) for digest, size, completed in self._query(
            """WITH RECURSIVE chain(publication, size, depth) AS (
                SELECT ?, ?, 0 UNION ALL SELECT p.previous, p.previous_size, c.depth + 1 FROM publications p
                JOIN chain c ON p.publication = c.publication WHERE p.previous IS NOT NULL)
            SELECT c.publication, c.size, p.completed FROM chain c JOIN publications p ON p.publication = c.publication
            ORDER BY c.depth""", tip.sha256, tip.size_bytes,
        ))

    def _parts(self, store: ImmutableArtifactBlobProvider, tip: ContentObjectRef) -> None:
        """Summarise what each publication of the lineage from ``tip`` holds beyond the one before it, for those the
        record has not: itself, its metric chunks after the previous prefix, and its checkpoint's trees."""
        for digest, size, prefix, prefix_size in self._query(
            """WITH RECURSIVE chain(publication) AS (
                SELECT ? UNION SELECT p.previous FROM publications p
                JOIN chain c ON p.publication = c.publication WHERE p.previous IS NOT NULL)
            SELECT p.publication, p.size, b.prefix, b.prefix_size FROM publications p
            LEFT JOIN publications b ON b.publication = p.previous
            WHERE p.publication IN chain AND p.parts = 0""", tip.sha256,
        ):
            ref = ContentObjectRef((digest, size))
            before = None if prefix is None else ContentObjectRef((prefix, prefix_size))
            parts = publication_parts(store, ref, read_publication_object(store, ref), before)
            rows = [(digest, item.sha256, item.size_bytes, _OBJECT) for item in parts.objects]
            for tree in parts.trees:
                self.tree(store, tree)
                rows.append((digest, tree.descriptor.sha256, tree.descriptor.size_bytes, _TREE))
            with self._lock, self._db:
                self._db.execute("BEGIN")
                self._db.executemany("INSERT OR IGNORE INTO publication_objects VALUES (?, ?, ?, ?)", rows)
                self._db.execute("UPDATE publications SET parts = 1 WHERE publication=?", (digest,))

    def chain(self, store: ImmutableArtifactBlobProvider, tip: ContentObjectRef) -> Chain:
        """What the publication chain from ``tip`` holds, from its publications' summaries."""
        self._complete(store, tip)
        self._parts(store, tip)
        objects: dict[str, int] = {}
        receipts: list[ContentObjectRef] = []
        for digest, size, kind in self._query("""WITH RECURSIVE chain(publication) AS (
                SELECT ? UNION SELECT p.previous FROM publications p
                JOIN chain c ON p.publication = c.publication WHERE p.previous IS NOT NULL),
            nodes(node) AS (
                SELECT publication FROM chain
                UNION SELECT header FROM publications WHERE publication IN (SELECT publication FROM chain))
            SELECT object, size, kind FROM publication_objects WHERE node IN nodes AND kind IN (0, 1)
            UNION SELECT t.object, t.size, 0 FROM publication_objects o JOIN trees t ON t.tree = o.object
            WHERE o.node IN nodes AND o.kind = 3""", tip.sha256,
        ):
            if kind == _RECEIPT:
                receipts.append(ContentObjectRef((digest, size)))
            else:
                objects[digest] = size
        return Chain(objects, tuple(receipts))

    def publication(self, store: ImmutableArtifactBlobProvider, tip: ContentObjectRef) -> tuple[str, str]:
        """The attempt and request of the publication at ``tip``."""
        self._index(store, tip)
        ((attempt, request),) = self._query(
            "SELECT a.attempt, a.request FROM publications p JOIN train_attempts a ON a.header = p.header "
            "WHERE p.publication=?", tip.sha256,
        )
        return attempt, request

    def publishers(self, store: str, manifest: str) -> frozenset[str]:
        """The refs of ``store`` whose chains hold the publication of the checkpoint with transaction ``manifest``."""
        return frozenset(row[0] for row in self._query("""WITH RECURSIVE later(publication) AS (
                SELECT publication FROM publications WHERE manifest = ?
                UNION SELECT p.publication FROM publications p JOIN later l ON p.previous = l.publication)
            SELECT name FROM ref_objects WHERE store = ? AND kind = 2 AND object IN later""", manifest, store,
        ))

    def cursor(self, key: str) -> Cursor | None:
        """The journal cursor the refs of the Store kept under ``key`` were last brought up to."""
        rows = self._query("SELECT instance, position FROM stores WHERE store=?", key)
        return Cursor(*rows[0]) if rows else None

    def _keep_refs(
        self, key: str, kept: Cursor | None, cursor: Cursor, made: list[RefSummary], gone: Collection[str], *,
        every: bool,
    ) -> bool:
        """Keep ``made`` and forget ``gone`` (every other ref of the Store, when ``every``) with ``cursor``, unless
        another process moved the cursor from ``kept`` meanwhile; whether they were kept."""
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            rows = self._db.execute("SELECT instance, position FROM stores WHERE store=?", (key,)).fetchall()
            if (Cursor(*rows[0]) if rows else None) != kept:
                return False
            for table in ("refs", "ref_objects", "removed_attempts"):
                if every:
                    self._db.execute(f"DELETE FROM {table} WHERE store=?", (key,))
                for name in (*gone, *(item.name for item in made)):
                    self._db.execute(f"DELETE FROM {table} WHERE store=? AND name=?", (key, name))
            for item in made:
                accepted = None if item.accepted is None else item.accepted.isoformat()
                self._db.execute(
                    "INSERT INTO refs VALUES (?, ?, ?, ?, ?, ?)",
                    (key, item.name, int(item.held), accepted, item.error, item.gap),
                )
                self._db.executemany("INSERT OR IGNORE INTO ref_objects VALUES (?, ?, ?, ?, ?)", [
                    *((key, item.name, digest, size, _OBJECT) for digest, size in item.objects.items()),
                    *((key, item.name, ref.sha256, ref.size_bytes, _RECEIPT) for ref in item.receipts),
                    *((key, item.name, ref.sha256, ref.size_bytes, _PUBLICATION) for ref in item.publications),
                ])
                if (retirement := item.retirement) is not None:
                    self._db.executemany("INSERT OR IGNORE INTO removed_attempts VALUES (?, ?, ?, ?)", [
                        (key, item.name, attempt, retirement.at.isoformat()) for attempt in retirement.attempts
                    ])
            self._db.execute("INSERT OR REPLACE INTO stores VALUES (?, ?, ?)", (key, cursor.instance, cursor.position))
        return True

    def refs(self, store: str) -> frozenset[str]:
        """Every ref of ``store`` at its last sync."""
        return frozenset(row[0] for row in self._query("SELECT name FROM refs WHERE store=?", store))

    def ref(self, store: str, name: str) -> RefSummary | None:
        """The summary of the ref ``name`` of ``store``."""
        rows = self._query("SELECT held, accepted, error, gap FROM refs WHERE store=? AND name=?", store, name)
        if not rows:
            return None
        ((held, accepted, error, gap),) = rows
        objects: dict[str, int | None] = {}
        receipts, publications = [], []
        for digest, size, kind in self._query(
            "SELECT object, size, kind FROM ref_objects WHERE store=? AND name=?", store, name,
        ):
            if kind == _RECEIPT:
                receipts.append(ContentObjectRef((digest, size)))
            elif kind == _PUBLICATION:
                publications.append(ContentObjectRef((digest, size)))
            else:
                objects[digest] = size
        return RefSummary(
            name, objects, tuple(receipts), bool(held),
            None if accepted is None else datetime.fromisoformat(accepted), error, gap, publications=tuple(publications),
        )

    def ref_publications(self, store: str) -> dict[str, tuple[ContentObjectRef, ...]]:
        """The newest publication of each Train chain each summarised ref of ``store`` holds, for those that hold any."""
        found: dict[str, list[tuple[str, int]]] = {}
        for name, digest, size in self._query(
            "SELECT name, object, size FROM ref_objects WHERE store=? AND kind=2", store,
        ):
            found.setdefault(name, []).append((digest, size))
        return {name: _refs(rows) for name, rows in found.items()}

    def attempt_receipts(self, store: str) -> dict[str, ContentObjectRef]:
        """Each attempt of ``store`` with an attempt ref, with the receipt it names."""
        return {name.removeprefix("attempts/"): ContentObjectRef((digest, size)) for name, digest, size in self._query(
            "SELECT name, object, size FROM ref_objects WHERE store=? AND kind=1 AND name >= 'attempts/' "
            "AND name < 'attempts0'", store,
        )}

    def unsummarised(self, store: str) -> dict[str, ContentObjectRef]:
        """Each receipt an attempt ref of ``store`` names that has no summary, by attempt."""
        return {name.removeprefix("attempts/"): ContentObjectRef((digest, size)) for name, digest, size in self._query(
            "SELECT name, object, size FROM ref_objects WHERE store=? AND kind=1 AND name >= 'attempts/' "
            "AND name < 'attempts0' AND object NOT IN (SELECT receipt FROM receipts)", store,
        )}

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
            "SELECT name, object, size FROM ref_objects WHERE store=? AND kind=1", store,
        ):
            found.setdefault(name, []).append((digest, size))
        return {name: _refs(rows) for name, rows in found.items()}

    def ref_errors(self, store: str) -> dict[str, str]:
        """Why each summarised ref of ``store`` that cannot be walked cannot be."""
        return dict(self._query("SELECT name, error FROM refs WHERE store=? AND error IS NOT NULL", store))

    def ref_gaps(self, store: str) -> dict[str, str]:
        """What the liveness cannot say about the form of each summarised ref of ``store`` that has such a gap."""
        return dict(self._query("SELECT name, gap FROM refs WHERE store=? AND gap IS NOT NULL", store))

    def accepted(self, store: str) -> dict[str, datetime]:
        """When the result of each attempt of ``store`` with an attempt ref was first accepted, by attempt."""
        return {name.removeprefix("attempts/"): datetime.fromisoformat(accepted) for name, accepted in self._query(
            "SELECT name, accepted FROM refs WHERE store=? AND name >= 'attempts/' AND name < 'attempts0' "
            "AND accepted IS NOT NULL", store,
        )}

    def note_stated(self, store: str, stated: Collection[str], now: datetime) -> None:
        """Record which requests with a run ref in ``store`` the project no longer states: each such request not in
        ``stated`` keeps the time it was first seen unstated, ``now`` when it is new; a request stated again, or with
        no run ref, loses its row."""
        wanted = json.dumps(sorted(stated))
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            self._db.execute("""DELETE FROM unstated WHERE store=? AND (
                request IN (SELECT value FROM json_each(?))
                OR 'runs/' || substr(request, 1, instr(request, ':') - 1) || '/' || request
                    NOT IN (SELECT name FROM refs WHERE store=?))""", (store, wanted, store))
            self._db.execute("""INSERT OR IGNORE INTO unstated
                SELECT ?, substr(name, instr(substr(name, 6), '/') + 6), ? FROM refs
                WHERE store=? AND name >= 'runs/' AND name < 'runs0'
                AND substr(name, instr(substr(name, 6), '/') + 6) NOT IN (SELECT value FROM json_each(?))""",
                (store, now.isoformat(), store, wanted))

    def unstated(self, store: str) -> dict[str, datetime]:
        """Each request of ``store`` the project was last seen not to state, with when it was first seen so."""
        return {request: datetime.fromisoformat(since) for request, since in self._query(
            "SELECT request, since FROM unstated WHERE store=?", store,
        )}

    def forget(self, objects: Collection[str]) -> None:
        """Delete the summary of each receipt among ``objects`` that no ref of any Store names, once a removal has taken
        it out of its Store; a receipt read again is summarised again."""
        wanted = json.dumps(sorted(objects))
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            gone = [row[0] for row in self._db.execute(
                "SELECT receipt FROM receipts WHERE receipt IN (SELECT value FROM json_each(?)) "
                "AND receipt NOT IN (SELECT object FROM ref_objects WHERE kind=1)", (wanted,),
            )]
            for table in ("receipts", "objects", "producers", "files", "files_made"):
                self._db.executemany(f"DELETE FROM {table} WHERE receipt=?", [(receipt,) for receipt in gone])
            for statement in (
                "DELETE FROM publications WHERE publication IN (SELECT value FROM json_each(?))",
                "DELETE FROM train_attempts WHERE header IN (SELECT value FROM json_each(?))",
                "DELETE FROM publication_objects WHERE node IN (SELECT value FROM json_each(?))",
            ):
                self._db.execute(statement, (wanted,))
            for receipt in gone:
                self._held.pop(receipt, None)

    def removal(self, store: str, attempt: str) -> tuple[str, datetime] | None:
        """The retirement record of ``store`` that removed ``attempt``'s result, by its ref's name, and when; the
        latest when more than one did."""
        rows = self._query(
            "SELECT name, at FROM removed_attempts WHERE store=? AND attempt=? ORDER BY at DESC LIMIT 1", store, attempt,
        )
        return (rows[0][0], datetime.fromisoformat(rows[0][1])) if rows else None


def _publication_row(
    ref: ContentObjectRef, publication: TrainPublication, previous: ContentObjectRef | None,
) -> tuple:
    """A publication's index row, before its ``parts`` flag: the publication before it in its lineage, its header,
    manifest, metric prefix and update."""
    checkpoint = publication.checkpoint
    prefix = checkpoint.metrics_prefix
    return (
        ref.sha256, ref.size_bytes, *((None, None) if previous is None else (previous.sha256, previous.size_bytes)),
        publication.attempt.sha256, checkpoint.pointer.manifest_sha256,
        *((None, None) if prefix is None else (prefix.sha256, prefix.size_bytes)), checkpoint.pointer.completed_updates,
    )


def _retirement(store: ImmutableArtifactBlobProvider, selection: StoreClosureRef | None) -> Retirement:
    """What the retirement record a retired ref names removed."""
    from feedbax.persistence.retirement import RetirementRecord

    if selection is None or len(selection.roots) != 1 or not isinstance(root := selection.roots[0], ContentObjectRef):
        raise ValueError("a retirement ref names one record object")
    record = RetirementRecord.model_validate(strict_json_loads(store.get_object(root)))
    return Retirement(
        record.retired_at, tuple(item.attempt for item in record.plan.attempts),
    )


@lru_cache(maxsize=4)
def _studio(folder: str | None) -> ReceiptSummaries:
    return ReceiptSummaries(Path(folder) / "receipts" if folder else None)
