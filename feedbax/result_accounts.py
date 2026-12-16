"""What a Store says about its results, kept while what they read is unchanged.

A kept value is a function of what it read of one Store, each part by the name the Store's journal gives it: a ref
(``refs/<name>``), an object (``objects/<digest>``), or a damage record (``integrity/<digest>``, or ``integrity/``
for the whole set). A view begins with one call to the journal on the cursor the Store's accounts hold, and a value
is used again while the journal has named nothing it read since it was computed; when the journal cannot say what
changed, nothing kept is used. Which result is current is a ref, kept like any other value.

Given a `KeptStoreReads` file, the accounts also keep each value on disk once nothing is being answered, and a value
this process does not hold is read from there before it is computed, if everything it read is unchanged. A value that
reads only refs or damage records, or something other than the Store, is not, nor is one made whole from another: each process reads or makes it again.

The accounts also keep, for each name, the requests whose statuses read it, and a backend follows each Store it
shows through ``store_followed``: a change the journal names is told as the requests whose statuses read it.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Hashable, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache, partial
from hashlib import sha256
from io import BytesIO
from itertools import count, islice
import logging
from pathlib import Path
from threading import Event, Lock, RLock
import time
from typing import TYPE_CHECKING, Any, Literal, cast
import zlib

from pydantic import BaseModel

from feedbax import phases
from feedbax.contracts.artifact_custody import ArtifactBlobIntegrityError, ContentObjectRef
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.code_validity import AttemptProvenance, ReceiptEvidence, SourceSnapshot
from feedbax.contracts.dataset import REPLICATE_DIM, DatasetDescriptor, DatasetProductRef
from feedbax.contracts.effective_success import (
    EvaluationSubjectValue, RequestObject, Success, TerminalTrainSubject, UncommittedReceipt, last_checkpoint,
    read_success_object, read_success_request,
)
from feedbax.contracts.execution_target import attempt_target
from feedbax.contracts.jobs import (
    JobReceipt, StudioEvaluationCheckpointGap, StudioTrainCheckpointSource,
)
from feedbax.contracts.loaded_model import ImportedModelProvenance
from feedbax.contracts.model_origin import ModelOrigin
from feedbax.contracts.refusal import ObjectInTrash
from feedbax.contracts.request_identity import DecodedRequest, effective_binding_id, restore_request
from feedbax.contracts.request_refs import (
    BestRank, ContentRef, ProductRef, RequestId, is_synthesized_model_product,
)
from feedbax.feeds import Answer, Changed, Cursor, Follower
from feedbax.file_feed import process_files
from feedbax.keeping import dumps, load
from feedbax.kept_store_reads import EVERY_DAMAGE, ReadsFile, Row, StoreNow, reads_since
from feedbax.persistence import store_journal
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.committed import attempt_ref_name
from feedbax.persistence.outputs import read_result
from feedbax.persistence.effective_success import SuccessView, run_ref_name, terminal_train_subject
from feedbax.persistence.receipt_summaries import ReceiptSummaries
from feedbax.persistence.trash import InTrash
from feedbax.persistence.evidence import (
    EvidenceSegment, read_evidence_segment, read_sources, segment_objects, walk_evidence,
)
from feedbax.persistence.store_damage import (
    READ_FAILURES, checking_explicitly, observe_unreadable, outstanding_digests, require_sound,
)

if TYPE_CHECKING:
    from feedbax.planner.project_plan import ProjectPlan

_LOG = logging.getLogger(__name__)



def _object(ref: ContentObjectRef) -> str:
    return f"objects/{ref.sha256}"


@dataclass(frozen=True)
class StoreRead:
    """What a kept value read of a Store, by the journal's names (and a path in the Store that the journal does not
    name), the accounts' advance it was read after, and when the view that read it last asked the journal."""

    names: frozenset[str]
    at: int
    began: int


@dataclass
class _Reads:
    """What one computation has read, by name."""

    names: set[str] = field(default_factory=set)
    complete: bool = True


class _ObservedStore(ImmutableArtifactBlobProvider):
    """A Store reader that records what each kept computation reads, for one request."""

    _computing: list[_Reads]
    _statuses: list[set[str]]
    _bytes: dict[tuple[str, int], bytes]
    _sound: set[str]

    def __init__(self, root: Path, *, recorded: bool = False) -> None:
        for name, value in (("_computing", []), ("_statuses", []), ("_bytes", {}), ("_sound", set())):
            object.__setattr__(self, name, value)
        super().__init__(root, recorded=recorded)  # Opening the Store may convert it, through the overrides below.

    @contextmanager
    def status(self) -> Iterator[set[str]]:
        """Collect every name read or reused inside the block, for the status of one request."""
        names: set[str] = set()
        self._statuses.append(names)
        try:
            yield names
        finally:
            self._statuses.pop()
            for outer in self._statuses:
                outer |= names

    def _attribute(self, names: Iterable[str]) -> None:
        if self._statuses:
            self._statuses[-1].update(names)

    @contextmanager
    def recording(self) -> Iterator[_Reads]:
        reads = _Reads()
        self._computing.append(reads)
        try:
            yield reads
        except BaseException:
            reads.complete = False
            raise
        finally:
            self._computing.pop()
            if self._computing:
                parent = self._computing[-1]
                parent.names |= reads.names
                parent.complete &= reads.complete
            else:
                self._bytes.clear()

    def record(self, *names: str) -> None:
        """Record that the current computation, and the status being read, read ``names``."""
        if self._computing:
            self._computing[-1].names.update(names)
        self._attribute(names)

    def reuse(self, names: Iterable[str]) -> None:
        self.record(*names)

    def check_sound(self, ref: ContentObjectRef) -> None:
        """Look up known damage once per object."""
        self.record(f"{EVERY_DAMAGE}{ref.sha256}")
        if ref.sha256 not in self._sound:
            require_sound(self, ref)
            self._sound.add(ref.sha256)

    def read_completely(self) -> bool:
        """Whether every read of the current computation has succeeded so far."""
        return not self._computing or self._computing[-1].complete

    def damage_changed(self) -> None:
        """Forget the damage looked up in this request, after it has recorded some."""
        self._sound.clear()

    def read_ref(self, name: str):
        self.record(f"refs/{name}")
        return super().read_ref(name)

    @contextmanager
    def reading(self, *names: str) -> Iterator[None]:
        """Read inside the current computation: a read that fails leaves it incomplete, and ``names`` are recorded."""
        if not self._computing:
            yield
            return
        reads = self._computing[-1]
        reads.names.update(names)
        self._attribute(names)
        try:
            yield
        except BaseException:
            reads.complete = False
            raise

    def get_object(self, object_ref: ContentObjectRef | str, *, size_bytes: int | None = None) -> bytes:
        if not self._computing or not isinstance(object_ref, ContentObjectRef) or size_bytes is not None:
            return super().get_object(object_ref, size_bytes=size_bytes)
        source = object_ref.root
        with self.reading(_object(object_ref)):
            if source not in self._bytes:
                self._bytes[source] = super().get_object(object_ref)
                _counted(object_ref)
            return self._bytes[source]

    @contextmanager
    def open_owned_object(
        self, object_ref: ContentObjectRef, *, allow_damaged: bool = False,
    ) -> Iterator[Path]:
        with self.reading(_object(object_ref)), super().open_owned_object(
            object_ref, allow_damaged=allow_damaged,
        ) as path:
            _counted(object_ref)
            yield path

    def verify_object(self, object_ref: ContentObjectRef, *, verifier: str = "object verification") -> None:
        with self.reading(_object(object_ref)):
            if not self._computing or object_ref.root not in self._bytes:
                super().verify_object(object_ref, verifier=verifier)
                _counted(object_ref)


def _counted(ref: ContentObjectRef) -> None:
    phases.count("objects")
    phases.count("bytes", ref.size_bytes)


@dataclass
class _Recorded:
    value: StoreRead | None = None


@dataclass(frozen=True)
class _Kept:
    value: Any
    read: StoreRead


class _NotHeld(Exception):
    """A value that another value's row names is not held, here or on disk."""


_KEPT_AT_ONCE = 64
"""How many values are written before the writer looks again for something being answered."""


class _StoreAccounts:
    """One Store's kept values, limited to what recent requests used, and the journal cursor they are current at.

    Each call to the journal that names something is one advance. A value read after advance ``a`` is current while
    no name it read has moved in a later advance and the journal has not answered ``ReadAgain`` since."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._following = Lock()
        self._entries: dict[Hashable, _Kept] = {}
        self._used: dict[Hashable, int] = {}
        self._requests = 0
        self._last_project_read = 0
        self._cursor: Cursor | None = None
        self._advance = 0
        self._floor = 0
        """The advance of the last ``ReadAgain``: nothing read before it is current."""
        self._moved: dict[str, int] = {}
        """By name, the last advance that named it, since the floor."""
        self._statuses: dict[RequestId, tuple[int, frozenset[str]]] = {}
        """By request, the names its status read, with the request of the view that read them last."""
        self._readers: dict[str, set[RequestId]] = {}
        """By name, the requests whose statuses read it."""
        self._disk: ReadsFile | None = None
        self._store: ImmutableArtifactBlobProvider | None = None
        """The Store as the writer's thread reads it."""
        self._ids: dict[int, Hashable] = {}
        """By a held value's id, its key."""
        self._on_disk: set[Hashable] = set()
        """The keys of the held values whose rows hold them."""
        self._unwritten: dict[Hashable, _Kept] = {}
        self._writing = False
        self._now: tuple[int, StoreNow] | None = None
        """What the Store holds, as looked at after an advance."""

    def keep_in(self, disk: ReadsFile, store: ImmutableArtifactBlobProvider) -> None:
        """Keep the values computed from now on in ``disk`` too, and use those it holds."""
        if self._disk is None:
            with self._lock:
                self._store, self._disk = store, disk

    def _hold(self, key: Hashable, kept: _Kept) -> None:
        """Hold ``kept`` under ``key``; the caller holds the lock."""
        held = self._entries.get(key)
        if held is not None and held.value is not kept.value:
            self._drop(key)
        self._entries[key] = kept
        if isinstance(kept.value, _NAMED) and kept.value != ():
            self._ids[id(kept.value)] = key

    def _drop(self, key: Hashable) -> None:
        held = self._entries.pop(key)
        if self._ids.get(id(held.value)) == key:
            del self._ids[id(held.value)]
        self._on_disk.discard(key)

    def _name(self, value: object) -> Hashable | None:
        """The key of the row that holds ``value``, if one does."""
        key = self._ids.get(id(value))
        if key is None or key not in self._on_disk:
            return None
        held = self._entries.get(key)
        return key if held is not None and held.value is value else None

    def begin(self) -> int:
        with self._lock:
            self._requests += 1
            return self._requests

    def follow(self, store: ImmutableArtifactBlobProvider) -> int:
        """Apply what the Store's journal names after the kept cursor; the advance a value read from now on is read
        after."""
        with self._following:
            answer = store.changes(self._cursor)
            with self._lock:
                if not isinstance(answer, Changed):
                    self._advance += 1
                    self._floor = self._advance
                    self._moved.clear()
                    self._entries.clear()
                    self._ids.clear()
                    self._on_disk.clear()
                    self._used.clear()
                elif answer.names:
                    self._advance += 1
                    for name in answer.names:
                        self._moved[name] = self._advance
                        if name.startswith(EVERY_DAMAGE):
                            self._moved[EVERY_DAMAGE] = self._advance
                self._cursor = answer.cursor
                return self._advance

    def current(self, read: StoreRead) -> bool:
        """Whether nothing ``read`` read has moved since it was read."""
        moved = self._moved
        return read.at >= self._floor and all(moved.get(name, 0) <= read.at for name in read.names)

    def get(self, key: Hashable) -> _Kept | None:
        kept = self._entries.get(key)
        return kept if kept is not None and self.current(kept.read) else None

    def publish(self, key: Hashable, kept: _Kept, request: int, *, lasting: bool = False) -> None:
        """Hold ``kept`` as used by ``request``; a ``lasting`` one, just computed, is written to disk later."""
        with self._lock:
            self._hold(key, kept)
            self._used[key] = max(request, self._used.get(key, 0))
            if lasting and self._disk is not None:
                self._unwritten.pop(key, None)
                self._unwritten[key] = kept
                self._write_later()

    def _write_later(self) -> None:
        if not self._writing and self._disk is not None:
            self._writing = True
            self._disk.writer.submit(self._write)

    def load(self, key: Hashable, view: ResultView) -> _Kept | None:
        """The value the disk holds for ``key``, if what it read is as it was; it is then held as ``view`` read it."""
        if (disk := self._disk) is None or checking_explicitly(view.store) or (row := disk.read(key)) is None:
            return None
        reads, data = row
        at, began = view.position
        if self._now is None or self._now[0] != at:
            assert self._store is not None
            self._now = at, StoreNow(self._store, disk)
        now = self._now[1]
        if not now.holds(reads, view.damaged):
            return None

        def named(other: Hashable) -> object:
            if (held := self.get(other) or self.load(other, view)) is None:
                raise _NotHeld(other)
            return held.value

        try:
            value = load(BytesIO(zlib.decompress(data)), named)
        except _NotHeld:
            return None
        except Exception:  # A damaged pickle can raise anything; it is a miss, and the value is written again.
            _LOG.error("A kept read of %s could not be read", key, exc_info=True)
            return None
        kept = _Kept(value, StoreRead(frozenset((*map("objects/{}".format, reads.objects), *reads.files)), at, began))
        with self._lock:
            self._hold(key, kept)
            self._on_disk.add(key)
            self._used.setdefault(key, 0)
            if now.restamped or disk.unrecorded:
                self._write_later()
        phases.count("kept")
        return kept

    def _write(self) -> None:
        """Write what was computed since the last write, a part at a time, on the writer's thread."""
        try:
            self._write_parts()
        except BaseException:
            with self._lock:
                self._writing = False
            raise

    def _write_parts(self) -> None:
        disk, store = self._disk, self._store
        assert disk is not None and store is not None
        while True:
            disk.writer.pause()
            with self._lock:
                part = dict(islice(self._unwritten.items(), _KEPT_AT_ONCE))
                for key in part:
                    del self._unwritten[key]
                restamped = {} if self._now is None else self._now[1].restamped
                stamps = dict(restamped)
                restamped.clear()
                if not part and not stamps and not disk.unrecorded:
                    self._writing = False
                    return
                damaged = self._entries.get("damaged")
            found = {
                key: reads_since(
                    store, disk, kept.read.names, kept.read.began, damaged.value if damaged is not None else None,
                ) for key, kept in part.items()
            }
            # What the journal names is looked at after the files are, so a value whose reads moved meanwhile is left.
            self.follow(store)
            if damaged is not None and not self.current(damaged.read):
                found = {key: reads for key, reads in found.items() if EVERY_DAMAGE not in part[key].read.names}
            rows = []
            for key, reads in found.items():
                if reads is None or not self.current(part[key].read):
                    continue
                try:
                    data = zlib.compress(dumps(part[key].value, partial(self._name_beside, part[key].value)), 1)
                except Exception:
                    _LOG.error("What was read for %s could not be kept", key, exc_info=True)
                    continue
                rows.append(Row(key, reads[0], data))
                stamps |= reads[1]
                with self._lock:
                    if (held := self._entries.get(key)) is not None and held.value is part[key].value:
                        self._on_disk.add(key)
            if not disk.write(rows, stamps):
                with self._lock:
                    self._disk, self._writing = None, False
                    self._unwritten.clear()
                return

    def _name_beside(self, root: object, value: object) -> Hashable | None:
        return None if value is root else self._name(value)

    def finish_project_read(self, request: int) -> None:
        """Drop what no request has used since the previous whole-project read began."""
        with self._lock:
            for key in [key for key, used in self._used.items() if used < self._last_project_read]:
                self._drop(key)
                del self._used[key]
            for status in [status for status, (used, _) in self._statuses.items() if used < self._last_project_read]:
                self._unread(status)
            self._last_project_read = max(request, self._last_project_read)

    def read_by(self, status: RequestId, names: Collection[str], request: int) -> None:
        """Note that the status of ``status`` read ``names`` in the view of ``request``: with what it read earlier in
        that view, they replace what an earlier view read for it."""
        with self._lock:
            held = self._statuses.get(status)
            if held is not None and held[0] == request:
                names = held[1] | frozenset(names)
            elif held is not None:
                self._unread(status)
            self._statuses[status] = request, frozenset(names)
            for name in names:
                self._readers.setdefault(name, set()).add(status)

    def reuse(self, statuses: Iterable[RequestId], request: int) -> frozenset[RequestId]:
        """Note that the view of ``request`` uses the statuses of ``statuses`` as last read, so that what they read
        is kept as read by them; the ones whose reads are no longer held."""
        unheld = set()
        with self._lock:
            for status in statuses:
                if (held := self._statuses.get(status)) is None:
                    unheld.add(status)
                else:
                    self._statuses[status] = max(request, held[0]), held[1]
        return frozenset(unheld)

    def _unread(self, status: RequestId) -> None:
        _, names = self._statuses.pop(status)
        for name in names:
            readers = self._readers[name]
            readers.discard(status)
            if not readers:
                del self._readers[name]

    def readers(self, names: Iterable[str]) -> frozenset[RequestId]:
        """The requests whose statuses read one of ``names``; a damage record's name is read by every standing."""
        found: set[RequestId] = set()
        with self._lock:
            for name in names:
                found |= self._readers.get(name, set())
                if name.startswith(EVERY_DAMAGE):
                    found |= self._readers.get(EVERY_DAMAGE, set())
        return frozenset(found)


_NAMED = (BaseModel, EvidenceSegment, tuple)
"""The kinds of value another value's row names rather than repeats."""


@lru_cache(maxsize=16)
def _store_accounts(_root: Path) -> _StoreAccounts:
    return _StoreAccounts()


type StatusesChanged = Callable[[frozenset[RequestId] | None], None]
"""Told the requests whose statuses read what a Store's journal named, or None when it cannot say what changed."""


class _StoreFeed:
    """A process's one follower on a Store's journal, while anything in the process follows the Store.

    It waits on the journal file through the process's file source and on the appends this process makes, and then
    asks the journal what changed. Its subscribers are told the requests whose statuses read a name the journal
    gives. A decision does not rely on it: a view asks the journal itself when it begins."""

    def __init__(self, root: Path) -> None:
        store = ImmutableArtifactBlobProvider(root)
        self._store = store
        self._accounts = _store_accounts(store.root)
        self._wake = Event()
        self._wake.set()
        self._closed = Event()
        self._subscribers: dict[int, StatusesChanged] = {}
        self._numbers = count()
        self._lock = Lock()
        files, file_follower = process_files()
        journal = str(store.root / store_journal.JOURNAL)
        self._following = ExitStack()
        self._following.enter_context(file_follower.subscribed(
            lambda answer: self._wake.set() if not isinstance(answer, Changed) or journal in answer.names else None,
        ))
        self._following.enter_context(store_journal.appended(store.root, self._wake.set))
        self._following.enter_context(files.handle()).read([journal])
        follower = Follower(self._changes, store.changes(None).cursor, name="store-feed")
        self._following.enter_context(follower.subscribed(self._told))
        follower.start()
        self._following.callback(follower.close)

    def close(self) -> None:
        self._closed.set()
        self._wake.set()
        self._following.close()

    def _changes(self, after: Cursor | None, wait: float) -> Answer:
        """Ask the journal once something has woken this feed since it last asked; it asks nothing on an interval."""
        if after is not None and (self._closed.is_set() or not self._wake.wait(wait)):
            return Changed(frozenset(), after)
        self._wake.clear()
        return self._store.changes(after)

    def _told(self, answer: Answer) -> None:
        if isinstance(answer, Changed):
            if not (requests := self._accounts.readers(answer.names)):
                return
        else:
            requests = None
        with self._lock:
            told = list(self._subscribers.values())
        for callback in told:
            callback(requests)

    @contextmanager
    def subscribed(self, callback: StatusesChanged) -> Iterator[None]:
        with self._lock:
            number = next(self._numbers)
            self._subscribers[number] = callback
        try:
            yield
        finally:
            with self._lock:
                del self._subscribers[number]


_feeds: dict[Path, tuple[_StoreFeed, int]] = {}
_feeds_lock = Lock()


@contextmanager
def store_followed(root: Path, callback: StatusesChanged) -> Iterator[None]:
    """While entered, ``callback`` is told, on the Store's follower thread, the requests whose statuses read what
    changed in the Store at ``root``. The process follows a Store once, while anything follows it."""
    with _feeds_lock:
        feed, users = _feeds.get(root) or (_StoreFeed(root), 0)
        _feeds[root] = feed, users + 1
    try:
        with feed.subscribed(callback):
            yield
    finally:
        with _feeds_lock:
            _, users = _feeds.pop(root)
            if users > 1:
                _feeds[root] = feed, users - 1
        if users == 1:
            feed.close()


@dataclass(frozen=True)
class EvaluationDetail:
    """What an Evaluate result shows beyond its standing: its trials, replicates, checkpoints and Model."""

    checkpoint_gaps: tuple[StudioEvaluationCheckpointGap, ...] | None
    placement: Literal["ordinary", "live"]
    checkpoint_source: StudioTrainCheckpointSource | None = None
    checkpoint_sources: tuple[StudioTrainCheckpointSource, ...] = ()
    bound_subject: BoundBest | None = None
    trials: tuple[str, ...] = ()
    loaded_model: ImportedModelProvenance | None = None
    model_origin: ModelOrigin | None = None
    replicates: int | None = None


@dataclass(frozen=True)
class ResultStanding:
    """What a status, a reuse decision and an admission read of one committed result: its receipt, the evidence of
    its execution, and that nothing it owns is known to be damaged. Not whether it is current."""

    ref: ContentObjectRef
    success: Success
    provenance: AttemptProvenance | None
    checkpoint_source: StudioTrainCheckpointSource | None
    evaluated_size: int | None = None
    """The bytes the Store keeps of an Evaluate's result, as its reading lists them; None for another kind."""

    @property
    def receipt(self) -> JobReceipt:
        if (manifest := self.success.evaluation_manifest) is not None:
            from feedbax.persistence.canonical_evaluate import evaluation_manifest_id

            return JobReceipt(manifest_id=evaluation_manifest_id(self.success.attempt), manifest_sha256=manifest.sha256)
        return JobReceipt(manifest_id=self.success.attempt, manifest_sha256=self.ref.sha256)


type Unread = str | ObjectInTrash
"""Why a result cannot be read: an object it owns is in the trash, or a reason that names nothing typed."""
UNREAD = (str, ObjectInTrash)


def unread(error: Exception, reason: str) -> Unread:
    """Why a failed Store read leaves a result unread: the removal holding the object it missed, else ``reason``."""
    return error.refusal() if isinstance(error, InTrash) else reason


@dataclass(frozen=True)
class ResultRemoved:
    """A succeeded job's result that a retirement removed from the Store: its attempt has no ref, and a retirement
    record names it."""

    at: datetime
    """When the retirement removed it."""


@dataclass(frozen=True)
class ResultNotKnown:
    """A result in a Store reached through a record that this release does not read: why, as Studio states it."""

    reason: str


class ResultView(SuccessView):
    """One request's view of a Store, whose parsed content outlives the request.

    With ``plan``, a request the plan holds is read from the plan, not decoded from the Store: its ID is the digest of
    its content. A view ``recorded`` reads a Store reached through a record (see `ImmutableArtifactBlobProvider`).
    """

    store: _ObservedStore

    def __init__(self, root: Path, plan: ProjectPlan | None = None, *, recorded: bool = False) -> None:
        super().__init__(_ObservedStore(root, recorded=recorded))
        self._accounts = _store_accounts(self.store.root)
        self._request = self._accounts.begin()
        self._follow()
        self.plan = plan
        self.decoded_receipts: set[tuple[str, int]] = set()
        """The receipts this view decoded from the Store rather than found kept."""
        self.lock = RLock()
        """Held while reading through this view, which reads in one thread at a time."""

    def _follow(self) -> None:
        began = time.time_ns()
        self.position = self._accounts.follow(self.store), began
        """The accounts' advance this view reads after, and when it asked for it."""

    def keep_in(self, disk: ReadsFile) -> None:
        """Keep what is read of this Store from now on in ``disk`` too."""
        self._accounts.keep_in(disk, ImmutableArtifactBlobProvider(self.store.root))

    @contextmanager
    def status_of(self, request: RequestId) -> Iterator[None]:
        """Note what the block reads of the Store as read by the status of ``request``, so that a change to it checks
        that status again."""
        with self.store.status() as names:
            yield
        self._accounts.read_by(request, names, self._request)

    def reuse_statuses(self, requests: Iterable[RequestId]) -> frozenset[RequestId]:
        """Use the statuses of ``requests`` as some earlier view read them, so that a change to what they read still
        names them; the ones whose reads this Store's accounts no longer hold, which must be read again."""
        return self._accounts.reuse(requests, self._request)

    def keep[T](self, key: Hashable, compute: Callable[[], T], *, lasting: bool = True) -> T:
        """Return a function of Store content, computed again if the journal has named anything it read.

        ``compute`` reads only through this view. A computation in which a read fails is not kept. A ``lasting`` value
        is kept for later processes too.
        """
        kept = self._accounts.get(key)
        if kept is None and lasting:
            kept = self._accounts.load(key, self)
        if kept is None:
            with self.recorded() as read:
                value = compute()
            if read.value is None:
                return value
            kept = _Kept(value, read.value)
            self._accounts.publish(key, kept, self._request, lasting=lasting)
        else:
            self.store.reuse(kept.read.names)
            self._accounts.publish(key, kept, self._request)
        return cast(T, kept.value)

    @contextmanager
    def recorded(self) -> Iterator[_Recorded]:
        """Record what the block reads through this view; its value is set when every read succeeded."""
        at, began = self.position
        recorded = _Recorded()
        with self.store.recording() as reads:
            yield recorded
        if reads.complete:
            recorded.value = StoreRead(frozenset(reads.names), at, began)

    def current(self, read: StoreRead) -> bool:
        """Whether the journal has named nothing ``read`` read since."""
        return self._accounts.current(read)

    def read_store_id(self) -> str | None:
        """The Store's identity, kept once it exists: only a Store replaced whole changes it, and that reads again."""
        if (kept := self._accounts.get("store id")) is not None:
            return cast(str, kept.value)
        found = self.store.read_store_id()
        if found is not None:
            self._accounts.publish("store id", _Kept(found, StoreRead(frozenset(), *self.position)), self._request)
        return found

    def authored_ref(self, request_id: RequestId) -> ContentObjectRef | None:
        def read() -> ContentObjectRef | None:
            self.store.record(f"refs/{run_ref_name(request_id)}")
            return super(ResultView, self).authored_ref(request_id)

        with self.status_of(request_id):
            return self.keep(("authored", request_id), read, lasting=False)

    def attempt_ref(self, attempt: str) -> ContentObjectRef | None:
        def read() -> ContentObjectRef | None:
            self.store.record(f"refs/{attempt_ref_name(attempt)}")
            return super(ResultView, self).attempt_ref(attempt)

        return self.keep(("attempt", attempt), read, lasting=False)

    def finish_project_read(self) -> None:
        self._accounts.finish_project_read(self._request)

    def _decoded_receipt(self, ref: ContentObjectRef) -> Success:
        def decode() -> Success:
            self.decoded_receipts.add(ref.root)
            return read_success_object(ref, self.store.get_object)

        return self.keep(("receipt", ref.root), decode)

    def held_receipt(self, ref: ContentObjectRef) -> Success | None:
        return self._decoded_receipt(ref) if self.store.holds(ref) else None

    def read_receipt(self, ref: ContentObjectRef) -> Success:
        receipt = self._decoded_receipt(ref)
        if self.attempt_ref(receipt.attempt) != ref:
            raise UncommittedReceipt("Receipt has no attempt in this committed Store generation")
        return receipt

    def read_request(self, request: RequestObject) -> DecodedRequest:
        if (plan := self.plan) is not None and (data := plan.requests.get(request.id)) is not None:
            return plan.once(
                ("restored request", request.id), lambda: restore_request(request.id, data, plan.documents.__getitem__),
            )
        key = "request", request.id, request.object.root, tuple(ref.root for ref in request.documents)
        return self.keep(key, lambda: read_success_request(request, self.store.get_object))

    def read_sources(self, roster: ContentObjectRef | None) -> tuple[SourceSnapshot, ...]:
        """A source list, decoded once however many executions name it."""
        if roster is None:
            return ()
        return self.keep(("sources", roster.root), lambda: read_sources(self.store, roster))

    def _segment(self, ref: ContentObjectRef) -> EvidenceSegment:
        return self.keep(
            ("segment", ref.sha256),
            lambda: read_evidence_segment(self.store, ref, sources=self.read_sources),
        )

    def _receipt_segment(self, receipt: Success) -> EvidenceSegment | None:
        if receipt.evidence is None:
            return None
        segment = self._segment(receipt.evidence)
        if segment.attempt != receipt.attempt:
            raise ValueError("Receipt evidence belongs to a different attempt.")
        return segment

    def read_execution_evidence(self, ref: ContentObjectRef) -> ReceiptEvidence:
        return self.keep(("evidence", ref.sha256), lambda: self._segment(ref).evidence(), lasting=False)

    def read_result_evidence(self, receipt: Success) -> ReceiptEvidence | None:
        if self._receipt_segment(receipt) is None:
            return None
        assert receipt.evidence is not None
        return self.read_execution_evidence(receipt.evidence)

    def read_source(self, ref: ContentObjectRef) -> bytes:
        return self.keep(("source", ref.root), lambda: self.store.get_object(ref), lasting=False)

    def terminal_train_subject(self, run: RequestId) -> TerminalTrainSubject | None:
        with self.store.reading(f"refs/{run_ref_name(run)}"):
            return terminal_train_subject(self.store, run, read=self.terminal_train_subject_at)

    def terminal_train_subject_at(
        self, receipt: ContentObjectRef, request: RequestId, selection: ProductRef | None = None,
    ) -> TerminalTrainSubject:
        """The model product ``selection`` of ``request`` chooses in the committed receipt ``receipt``, by default its
        last."""
        from feedbax.persistence.evaluation_subject import terminal_train_subject_at

        selected = selection.model_dump_json() if selection is not None else None
        return self.keep(
            ("terminal", receipt.root, request, selected),
            lambda: terminal_train_subject_at(
                self.store, receipt, request, selection=selection, decode=self._effective_success,
            ),
        )

    def _effective_success(self, ref: ContentObjectRef) -> tuple[Success, DecodedRequest]:
        """A committed receipt and its effective request, the request read from the plan when it holds it."""
        success = self.read_receipt(ref)
        decoded = self.read_request(success.request)
        if effective_binding_id(decoded, success.inputs, excluded=success.excluded) != success.effective:
            raise ValueError("Receipt effective identity differs from its recorded bindings")
        return success, decoded

    def evidence_objects(self, receipt: Success) -> tuple[ContentObjectRef, ...]:
        if self._receipt_segment(receipt) is None:
            return ()
        assert receipt.evidence is not None
        distinct: dict[tuple[str, int], ContentObjectRef] = {}
        for segment, objects in walk_evidence(
            (receipt.evidence,), self._segment_objects, lambda item: item[0].prefixes,
        ):
            distinct.update((ref.root, ref) for ref in objects)
        return tuple(distinct.values())

    def _segment_objects(
        self, ref: ContentObjectRef,
    ) -> tuple[EvidenceSegment, tuple[ContentObjectRef, ...]]:
        def compute() -> tuple[EvidenceSegment, tuple[ContentObjectRef, ...]]:
            segment = self._segment(ref)
            return segment, tuple(segment_objects(self.store, segment))

        return self.keep(("evidence objects", ref.sha256), compute)

    def owned_objects(self, ref: ContentObjectRef, receipt: Success) -> tuple[ContentObjectRef, ...]:
        return self.keep(("owned", ref.root), lambda: super(ResultView, self).owned_objects(ref, receipt))

    def require_sound(self, ref: ContentObjectRef) -> None:
        self.store.check_sound(ref)

    def damaged(self) -> frozenset[str]:
        if checking_explicitly(self.store):
            return frozenset()

        def listed() -> frozenset[str]:
            self.store.record(EVERY_DAMAGE)
            return outstanding_digests(self.store)

        return self.keep("damaged", listed, lasting=False)

    def standing(self, request: RequestId, ref: ContentObjectRef) -> ResultStanding | Unread:
        """Read a result's standing, or say why something it owns cannot be read: a function of the Store alone.

        Raises ValueError or KeyError when the receipt is not a valid current receipt of the request.
        """
        with phases.attributed(f"standing {request.partition(':')[0]}"), self.status_of(request):
            return self.keep(("standing", request, ref.root), lambda: self._standing(request, ref))

    def _standing(self, request: RequestId, ref: ContentObjectRef) -> ResultStanding | Unread:
        try:
            success = self.read_receipt(ref)
        except (OSError, ArtifactBlobIntegrityError) as error:
            return unread(error, str(error))
        if success.request.id != request:
            raise ValueError("The Store receipt names a different request.")
        try:
            if (damage := self.owned_damage(success.attempt, ref)) is not None:
                return damage
            segment = self._receipt_segment(success)
        except (OSError, TypeError, KeyError, ValueError) as error:
            return unread(error, f"Cannot assess the committed result: {error}")
        return ResultStanding(
            ref, success, segment.provenance if segment is not None else None,
            self._collected_checkpoint(success),
            evaluated_size=read_result(self, ref).kept_bytes() if success.evaluation_manifest is not None else None,
        )

    def detail(self, ref: ContentObjectRef) -> EvaluationDetail | Unread | None:
        """Read what an Evaluate result shows beyond its standing, checking the format of the objects it reads, or say
        why it cannot be read; None for a result of another kind.

        A failure in which every Store read succeeded is recorded in the Store as damage to the result's manifest, so
        that the result's standing says so in every process until a detail read succeeds.
        """
        return self.keep(("detail", ref.root), lambda: self._detail(ref))

    def _detail(self, ref: ContentObjectRef) -> EvaluationDetail | Unread | None:
        try:
            success = self.read_receipt(ref)
            return read_evaluation_detail(self.store, success)
        except (OSError, TypeError, KeyError, ValueError, ArtifactBlobIntegrityError) as error:
            if isinstance(found := unread(error, f"Cannot assess the committed result: {error}"), ObjectInTrash):
                return found
            if self.store.read_completely() and not isinstance(error, READ_FAILURES):
                observe_unreadable(self.store, success.evaluation_manifest or ref, error)
                self.store.damage_changed()
                self._follow()
            return found

    def removal(self, attempt: str) -> ResultRemoved | None:
        """How a retirement removed ``attempt``'s result, when its attempt has no ref and a retirement record names it;
        a restore puts the ref back, and the result is the attempt's again."""
        def read() -> ResultRemoved | None:
            if self.attempt_ref(attempt) is not None:
                return None
            summaries = ReceiptSummaries.studio()
            found = summaries.removal(summaries.sync(ImmutableArtifactBlobProvider(self.store.root, recorded=self.store.recorded)), attempt)
            return None if found is None else ResultRemoved(found[1])

        return self.keep(("removal", attempt), read, lasting=False)

    def job_standing(self, job: dict[str, Any]) -> ResultStanding | ResultRemoved | Unread:
        """Read the standing of the result a succeeded Host job published, or say how a retirement removed it or why it
        is not that job's result. A removed result's receipt is not read."""
        if self.attempt_ref(job["id"]) is None and (removed := self.removal(job["id"])) is not None:
            return removed
        kind = job["request"].partition(":")[0]
        try:
            outcome = job["outcome"]
            ref = ContentObjectRef.model_validate(outcome["store_success"])
            standing = self.standing(job["request"], ref)
            if isinstance(standing, UNREAD):
                return standing
            if standing.success.attempt != job["id"]:
                raise ValueError("its receipt names another attempt.")
            if kind == "train":
                return standing
            if (
                JobReceipt.model_validate(outcome["receipt"]) != standing.receipt
                or standing.success.target != attempt_target(job["data"].get("target"))
            ):
                label = {"train": "training", "evaluate": "evaluation"}.get(kind, kind)
                return f"The {label} receipt is missing or has changed."
        except (TypeError, ValueError, KeyError) as error:
            return f"Cannot authenticate the committed result: {error}"
        return standing

    def final_train_metrics(self, ref: ContentObjectRef, request: RequestId) -> Callable[[str], float]:
        from feedbax.persistence.train_metrics import read_final_train_metrics

        success = self.read_receipt(ref)
        return self.keep(
            ("final metrics", ref.root, request),
            lambda: read_final_train_metrics(self.store, success, request),
        )

    def _collected_checkpoint(self, result: Success) -> StudioTrainCheckpointSource | None:
        checkpoints = result.inputs.get("checkpoint", ())
        if last_checkpoint(result) is None or len(checkpoints) != 1 or (selection := checkpoints[0].selection) is None:
            return None
        try:
            source = self.read_receipt(selection.receipt)
            last = last_checkpoint(source)
            if last is None or last.occurrence.provenance != selection.occurrence:
                return None
            return StudioTrainCheckpointSource(
                job_id=source.attempt, request_id=source.request.id,
                completed_updates=last.update,
            )
        except (OSError, TypeError, ValueError, KeyError):
            return None


def read_evaluation_detail(store: ImmutableArtifactBlobProvider, success: Success) -> EvaluationDetail | None:
    """The detail of an Evaluate success, decoding its manifest, request, binding and states descriptor once each."""
    from feedbax.contracts.rollout_request import evaluation_checkpoint_coordinates
    from feedbax.persistence.canonical_evaluate import recorded_rollout_trials, summary_ref
    from feedbax.persistence.evaluation_subject import read_success_evaluation, verify_evaluation_success_evidence
    from feedbax.persistence.evaluation_trial_records import read_trial_layout

    if success.evaluation_manifest is None:
        if success.request.id.startswith("evaluate:"):
            raise ValueError("Evaluate result has no committed manifest.")
        return None
    read = read_success_evaluation(store, success)
    manifest, subject = read.manifest, read.subject
    descriptor = _states_descriptor(store, summary_ref(manifest))
    verify_evaluation_success_evidence(store, success, verify_bound_closure=False, read=read, descriptor=descriptor)
    if "trial" in descriptor.dimensions:
        read_trial_layout(descriptor)
    if (replicates := descriptor.dimensions.get(REPLICATE_DIM)) == 0:
        raise ValueError("The retained Evaluate has no replicate members.")
    (bound,) = success.inputs["subject"]
    trials = recorded_rollout_trials(read.binding)
    if isinstance(subject, ContentRef) or is_synthesized_model_product(subject):
        return EvaluationDetail(
            None, "ordinary", trials=trials, loaded_model=manifest.loaded_model,
            model_origin=manifest.model_origin, replicates=replicates,
        )
    source = bound.evaluation_subject
    assert source is not None
    value = EvaluationSubjectValue.model_validate(bound.descriptor)
    members = value.resolved.members if value.resolved is not None else ()
    occurrences = (
        (source.terminal_checkpoint,) if source.terminal_checkpoint is not None
        else tuple(checkpoint.occurrence for checkpoint in source.checkpoints)
    )
    checkpoints = tuple(
        StudioTrainCheckpointSource(
            job_id=checkpoint.run_id, request_id=source.producer.id, completed_updates=member.coordinate,
        )
        for checkpoint, member in zip(occurrences, members, strict=True)
    )
    single = evaluation_checkpoint_coordinates(subject) is None
    checkpoint_source = None
    if single:
        (checkpoint_source,) = checkpoints
    gaps = None
    if value.axis == "update":
        gaps = tuple(StudioEvaluationCheckpointGap(update=gap.update, reason=gap.reason) for gap in value.gaps)
    best = None
    if isinstance(subject, BestRank):
        evidence = manifest.provenance.metadata["best_rank"]["candidates"]
        (checkpoint,) = checkpoints
        chosen = subject.candidates[subject.winner([candidate["score"] for candidate in evidence])]
        if chosen.request_id != checkpoint.request_id:
            raise ValueError("Collected Best result differs from its selected Train subject.")
        best = project_best_subject(subject, success.attempt, checkpoint, evidence)
    return EvaluationDetail(
        checkpoint_gaps=gaps,
        placement="live" if manifest.metadata.get("placement") == "live" else "ordinary",
        checkpoint_source=checkpoint_source,
        checkpoint_sources=() if single else checkpoints,
        bound_subject=best,
        trials=trials,
        replicates=replicates,
    )


def _states_descriptor(store: ImmutableArtifactBlobProvider, states: DatasetProductRef) -> DatasetDescriptor:
    from feedbax.persistence.dataset import open_stored_dataset

    with open_stored_dataset(store, states) as dataset:
        return dataset.descriptor


@dataclass(frozen=True)
class BoundBest:
    """The Best subject an Evaluate attempt ``consumer_job_id`` is bound to: the winning Train's request and attempt,
    and a digest of the ranking. Studio names the rank and the winner's run from the plan (`_planned_bound`)."""

    consumer_job_id: str
    producer_job_id: str
    producer_request_id: RequestId
    completed_updates: int
    selection_sha256: str


def project_best_subject(
    rank: BestRank, attempt: str, checkpoint: StudioTrainCheckpointSource, evidence: Any,
) -> BoundBest:
    selection = {
        "metric": rank.metric, "order": rank.order, "count": rank.count,
        "candidates": [item.model_dump(mode="json") for item in rank.candidates],
        "evidence": evidence,
    }
    return BoundBest(
        consumer_job_id=attempt, producer_job_id=checkpoint.job_id, producer_request_id=checkpoint.request_id,
        completed_updates=checkpoint.completed_updates,
        selection_sha256=sha256(canonical_json_v2_bytes(selection)).hexdigest(),
    )


