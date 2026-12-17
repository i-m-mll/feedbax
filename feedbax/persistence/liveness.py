"""What in a Store is live, which results are past and since when, and the plan of what a collection removes.

Liveness is computed from the roots and the record (`receipt_summaries`) and stored nowhere. The roots are: the run
ref of every request the saved project states, every ref outside the attempt and run families (a side run, a Train's
entry and checkpoints, a staged ref, a retirement record, a packet), what the project's documents name, and what each
job that may still run names (`JobBinding`). A root that names a receipt holds the result that receipt's attempt states
whole, as readers and status read it. A committed attempt that no root reaches is a past result: since the
successor that superseded it was accepted, or since the backend first saw its request unstated, the earlier of the two.
A past result's request is what its receipt says, also when its parts fail the current format and it is summarised by
scanning. A past result is due once the keep period has passed; a Train's never is, nor is one whose receipt states no
request, since its kind is unknown. Past results not yet due, and those never due, are roots when choosing what to
remove, so a due result one of them reads stays.

A job's binding holds each request it names with that request's documents and content inputs, read as every reader
reads a request. An object a binding names that the Store does not hold (missing, in the trash, or damaged) holds
nothing: the job fails the same read when it runs, so nothing reachable only through it is lost. The rest of the
binding is held, and the plan states the absence once, on that job, as a gap that blocks nothing. This is for
bindings only: a ref, a document or a result that cannot be walked, and any other failure to walk a binding, refuses
what it bears on.

A result that only jobs reach is past as any other is, superseded or unstated, and waits with the jobs that hold it,
whatever its keep period, until no job that may still run holds it.

The plan is computed without the Store lock, at the journal cursor the record was brought up to, which its id carries.
It opens no receipt the record has, lists the object directories once, and `stat`s only the objects nothing holds.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from functools import cached_property
import os
from pathlib import Path
import sqlite3
from typing import TYPE_CHECKING, Literal, Protocol

from feedbax.contracts.artifact_custody import CONTENT_OBJECT_REF_PREFIX, ContentObjectRef, ContentRetentionTarget
from feedbax.contracts.document_kinds import NAMES_NOTHING, document_kinds
from feedbax.contracts.effective_success import (
    CheckpointPublicationSource, RequestObject, custody_chain, read_success_request,
)
from feedbax.contracts.job_bindings import JobBinding
from feedbax.contracts.manifest import canonical_manifest_path, training_run_manifest_id
from feedbax.contracts.project import Project
from feedbax.contracts.project_resolution import ProjectDiagnostic, compose_document
from feedbax.contracts.refusal import Refused
from feedbax.contracts.request_refs import ContentRef
from feedbax.contracts.side_run import SIDE_RUN_REFS, SideRunRecord
from feedbax.contracts.store_closure import StoreClosureRef, read_store_closure_ref
from feedbax.contracts.store_collection import COLLECTION_LIST_SCHEMA, CollectionList
from feedbax.contracts.stored_regions import StoredRegionResolver
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider, _read_store_document
from feedbax.persistence.committed import ATTEMPT_REFS, CommittedResults
from feedbax.persistence.store_refs import store_files
from feedbax.persistence.receipt_closure import ReceiptClosure
from feedbax.persistence.receipt_content import success_content_objects
from feedbax.persistence.receipt_summaries import ReceiptSummaries, ReceiptSummary
from feedbax.persistence.store_damage import KnownDamage, ObjectVerificationError

if TYPE_CHECKING:
    from feedbax.planner.project_plan import PlanPart, ProjectPlan


GRACE = timedelta(days=1)
"""No removal takes an object written, or written again, more recently than this: what a job is given between its
admission storing its objects and the Host binding them."""


@dataclass(frozen=True)
class Days:
    """How long a past result stays readable after it became past: ``"none"`` is zero."""

    days: int

    @classmethod
    def read(cls, value: object) -> Days:
        """The keep period a project setting or a command states."""
        if value is None or value == "none":
            return cls(0)
        if type(value) is not int or value < 0:
            raise ValueError("a keep period is a nonnegative number of days or 'none'")
        return cls(value)

    def json(self) -> int | Literal["none"]:
        return self.days or "none"


DEFAULT_KEEP = Days(14)


def keep_superseded(settings: Mapping[str, object]) -> Days:
    """The project's keep period for past results."""
    return Days.read(settings["keep_superseded"]) if "keep_superseded" in settings else DEFAULT_KEEP


def keep_removed(settings: Mapping[str, object]) -> Days:
    """How long the project's trash holds what a removal took out of the Store: none deletes it at once."""
    return Days.read(settings["keep_removed"]) if "keep_removed" in settings else DEFAULT_KEEP


def due(past: datetime, keep: Days, now: datetime) -> bool:
    """Whether a result past since ``past`` is due for removal at ``now``."""
    return now - past >= timedelta(days=keep.days)


# The roots, and what each holds


class Results:
    """The results a Store commits: the attempt refs as the record states them at one sync, and the run refs of the
    requests asked about, each read from its file."""

    def __init__(self, store: ImmutableArtifactBlobProvider, receipts: dict[str, ContentObjectRef]) -> None:
        self._receipts = receipts
        self._runs = CommittedResults(store)

    def attempt_refs(self) -> dict[str, ContentObjectRef]:
        return self._receipts

    def attempt_ref(self, attempt: str) -> ContentObjectRef | None:
        return self._receipts.get(attempt)

    def authored_ref(self, request: str) -> ContentObjectRef | None:
        return self._runs.authored_ref(request)

    def run(self, request: str) -> StoreClosureRef | None:
        return self._runs.run(request)


class Roots:
    """The Store's roots as one reading takes them, without the lock: the record of its refs and receipts, brought up
    to date from the Store's journal once, and each ref's value by name, read once when first asked for."""

    def __init__(self, store: ImmutableArtifactBlobProvider, summaries: ReceiptSummaries) -> None:
        self.store = store
        self.summaries = summaries
        self.closures = ReceiptClosure(store)
        self.errors: list[str] = []
        self._refs: dict[str, dict | None] = {}

    def ref(self, name: str) -> dict | None:
        if name not in self._refs:
            value = None
            try:
                record = _read_store_document(self.store._ref_path(name))
                value = None if record is None else record[1]
            except (ValueError, OSError) as error:
                self.errors.append(f"ref {name}: {error}")
            self._refs[name] = value
        return self._refs[name]

    @cached_property
    def key(self) -> str:
        """The key the record keeps this Store's refs under, once it is brought up to date."""
        return self.summaries.sync(self.store, self.closures)

    @cached_property
    def ref_names(self) -> frozenset[str]:
        return self.summaries.refs(self.key)

    def names(self, directory: str) -> list[str]:
        """The names of the refs under ``directory``."""
        return sorted(name for name in self.ref_names if name.startswith(f"{directory}/"))

    @cached_property
    def results(self) -> Results:
        return Results(self.store, self.summaries.attempt_receipts(self.key))

    @cached_property
    def committed(self) -> ReceiptClosure:
        return self.closures.committed(self.results)

    def summary(self, ref: ContentObjectRef) -> ReceiptSummary:
        return self.summaries.get(self.closures, ref)

    def targets(self, targets: Iterable[ContentRetentionTarget]) -> set[str]:
        """The objects a document's targets name."""
        found = set()
        for target in targets:
            if target.ref_kind == "tree":
                assert target.tree is not None
                found.update(ref.sha256 for ref in self.summaries.tree(self.store, target.tree))
            elif target.ref_kind == "object":
                assert target.object is not None
                found.add(target.object.sha256)
            else:
                raise ValueError(f"a document names a {target.ref_kind}, which no document kind names")
        return found


_ABSENT = (FileNotFoundError, KnownDamage, ObjectVerificationError)
"""How a read finds that the Store does not hold an object: missing (or in the trash), or recorded or found damaged."""


class _Absent(Exception):
    """A read of an object a job's binding names, which the Store does not hold."""


def _absent(subject: str, error: Exception) -> str:
    return f"names {subject}, which the Store does not hold ({error})"


@dataclass(frozen=True)
class BindingHolds:
    """What a job's binding, or one request it names, holds; and each object it names that the Store does not hold,
    which holds nothing. A job fails the same read when it runs, so nothing reachable only through such an object is
    lost to it."""

    held: frozenset[str]
    absent: tuple[str, ...] = ()


class Holds:
    """What each root holds, for one reading. ``after`` gives the products of attempts a retirement gives a new newest
    receipt, in its form."""

    def __init__(self, roots: Roots, after: Mapping[str, frozenset[str]]) -> None:
        self.roots = roots
        self.after = after
        self._receipts: dict[str, frozenset[str]] = {}
        self._requests: dict[str, BindingHolds] = {}
        self._chains: dict[str, frozenset[str]] = {}

    def receipt(self, ref: ContentObjectRef) -> frozenset[str]:
        """What a root naming the receipt at ``ref`` holds: the result it states, as readers read it. That is the
        receipt and what its custody holds, its attempt's products in their newest form, and what its producers'
        receipts hold."""
        if (found := self._receipts.get(ref.sha256)) is not None:
            return found
        summary = self.roots.summary(ref)
        held = {ref.sha256, *(item.sha256 for item in (*summary.own, *summary.inputs))}
        if not summary.scanned:
            assert summary.attempt is not None
            newest = self.roots.results.attempt_ref(summary.attempt)
            if summary.attempt in self.after:
                held |= self.after[summary.attempt]
            elif newest is None or newest == ref:
                held.update(item.sha256 for _, item in summary.products)
            else:
                held.update(item.sha256 for _, item in self.roots.summary(newest).products)
            for producer in summary.producers:
                held |= self.receipt(producer)
        found = self._receipts[ref.sha256] = frozenset(held)
        return found

    def ref(self, name: str) -> frozenset[str]:
        """What the ref ``name`` holds, as the record summarises it; raises when it cannot be walked."""
        summary = self.roots.summaries.ref(self.roots.key, name)
        if summary is None or not summary.held:
            return frozenset()
        if summary.error is not None:
            raise ValueError(summary.error)
        return frozenset(summary.objects.keys()).union(
            *(self.receipt(receipt) for receipt in summary.receipts), *(self.chain(tip) for tip in summary.publications),
        )

    def chain(self, tip: ContentObjectRef) -> frozenset[str]:
        """What the Train publication chain from ``tip`` holds: its objects, and what each receipt its attempts' inputs
        bound holds."""
        if (found := self._chains.get(tip.sha256)) is not None:
            return found
        chain = self.roots.summaries.chain(self.roots.store, tip)
        found = self._chains[tip.sha256] = frozenset(chain.objects).union(
            *(self.receipt(receipt) for receipt in chain.receipts),
        )
        return found

    def binding(self, binding: JobBinding) -> BindingHolds:
        """What a job that may still run holds: the objects its launch names, what the ref naming each checkpoint
        publication it reads holds, each request object with the documents and content inputs it reads, and what each
        receipt it binds holds. An object it names that the Store does not hold holds nothing, and the rest is walked;
        raises when no ref of the Store names a publication it reads, or on any other failure to walk."""
        held = {ref.sha256 for ref in binding.objects}
        absent: list[str] = []
        for source in binding.publications:
            held |= self.ref(self.publisher(source))
        for request in binding.requests:
            found = self.request(request)
            held |= found.held
            absent.extend(found.absent)
        for receipt in binding.receipts:
            try:
                self.roots.store.get_object(receipt)
            except _ABSENT as error:
                absent.append(_absent(f"receipt {CONTENT_OBJECT_REF_PREFIX}{receipt.sha256}", error))
                continue
            held |= self.receipt(receipt)
        return BindingHolds(frozenset(held), tuple(absent))

    def publisher(self, source: CheckpointPublicationSource) -> str:
        """The ref that names a checkpoint publication: its checkpoint ref, else the job ref of a Train whose chain
        holds it, its own attempt's first; raises when neither does."""
        name = f"checkpoints/{source.pointer.run_id}/{source.pointer.transaction_id}"
        if name in self.roots.ref_names:
            return name
        own = f"jobs/{source.pointer.run_id}"
        summaries, key = self.roots.summaries, self.roots.key

        def entries() -> list[str]:
            return sorted(
                entry for entry in summaries.publishers(key, source.transaction.sha256) if entry.startswith("jobs/")
            )

        if not (found := entries()):
            for tips in summaries.ref_publications(key).values():  # Summarise again what a removal forgot.
                for tip in tips:
                    self.chain(tip)
            found = entries()
        if not found:
            raise ValueError(
                f"checkpoint {source.pointer.transaction_id} of run {source.pointer.run_id} is named by no ref",
            )
        return own if own in found else found[0]

    def request(self, request: RequestObject) -> BindingHolds:
        """A request object, its documents, and the objects of its content inputs; with each of these the Store does
        not hold, through which nothing further is held."""
        if (found := self._requests.get(request.object.sha256)) is not None:
            return found
        store = self.roots.store
        held = {request.object.sha256, *(ref.sha256 for ref in request.documents)}
        absent: list[str] = []

        def read(ref: ContentObjectRef) -> bytes:
            try:
                return store.get_object(ref)
            except _ABSENT as error:
                raise _Absent(_absent(f"{CONTENT_OBJECT_REF_PREFIX}{ref.sha256}", error)) from error

        try:
            decoded = read_success_request(request, read)
        except _Absent as error:
            absent.append(str(error))
        else:
            for members in decoded.inputs.values():
                for member in members:
                    if isinstance(member.reference, ContentRef):
                        try:
                            held.update(ref.sha256 for ref in success_content_objects(store, member.reference))
                        except _ABSENT as error:
                            absent.append(_absent(f"content input {CONTENT_OBJECT_REF_PREFIX}{member.reference.sha256}", error))
        found = self._requests[request.object.sha256] = BindingHolds(frozenset(held), tuple(absent))
        return found

    def side_run(self, value: dict) -> frozenset[str]:
        """A side run keeps its record and the current result of its request."""
        (record,) = read_store_closure_ref(value).roots
        if not isinstance(record, ContentObjectRef):
            raise ValueError("a side run's ref names its record object")
        request = SideRunRecord.model_validate_json(self.roots.store.get_object(record)).request_id
        held = {record.sha256}
        if (current := self.roots.results.authored_ref(request)) is not None:
            held |= self.receipt(current)
        return frozenset(held)


@dataclass(frozen=True)
class DocumentRoot:
    """What one project document names in the Store."""

    name: str
    targets: tuple[ContentRetentionTarget, ...]


def document_roots(project: Project, regions: StoredRegionResolver) -> tuple[tuple[DocumentRoot, ...], tuple[str, ...]]:
    """The objects the project's documents name, read from the authored snapshot without a compile; and why each
    document of a kind that names objects could not be read, which a retirement and a release refuse on."""
    roots, errors = [], []
    for name, document in project.documents.items():
        traverse = document_kinds()[document.schema_id].store_roots
        if traverse == NAMES_NOTHING:
            continue
        composed = compose_document(project.documents.get, name, regions=regions)
        if isinstance(composed, ProjectDiagnostic):
            errors.append(f"document {name}: {composed.detail}")
            continue
        try:
            targets = traverse(composed.payload)
        except ValueError as error:
            errors.append(f"document {name}: {error}")
            continue
        if targets:
            roots.append(DocumentRoot(f"document:{name}", targets))
    return tuple(roots), tuple(errors)


class StatedRequests:
    """The requests plans of the saved project state, reading each step's part once while successive plans share it,
    so that a plan's cost grows only with the steps compiled since the last."""

    def __init__(self) -> None:
        self._parts: dict[int, tuple[PlanPart, frozenset[str] | None]] = {}

    def __call__(self, plan: ProjectPlan) -> frozenset[str] | None:
        """Every request ``plan``, a plan of every step of the saved project in every variant, states; None when some
        step did not compile, so that what the project states is not known."""
        known, self._parts = self._parts, {}
        for part in plan.parts.values():
            found = known.get(id(part))
            if found is None or found[0] is not part:
                found = (part, None if part.diagnostics else frozenset(part.requests))
            self._parts[id(part)] = found
        requests = [found for _, found in self._parts.values() if found is not None]
        if plan.uncompiled or plan.project_diagnostics or len(requests) < len(self._parts):
            return None
        return frozenset().union(*requests)


def stated_requests(plan: ProjectPlan) -> frozenset[str] | None:
    """Every request ``plan``, a plan of every step of the saved project in every variant, states; None when some step
    did not compile, so that what the project states is not known."""
    return StatedRequests()(plan)


def note_stated(store_path: Path, stated: frozenset[str] | None, *, now: datetime | None = None) -> None:
    """Record in Studio's record when each request with a result in the Store at ``store_path`` was first seen unstated,
    from ``stated``, what a plan of every step of the saved project states; nothing when that is not known or the
    Store does not exist. Run after the compile's requests are answered, so that none waits for it. It reads no receipt and no
    ref: a run ref the record does not have yet is noted by the next collection plan, which syncs the record first.
    A failure to write leaves the times as they were, which makes a result past later and never earlier, so it is
    not raised."""
    if stated is None or not (store_path / "refs").is_dir():
        return
    try:
        key = str(ImmutableArtifactBlobProvider(store_path).root)
        ReceiptSummaries.studio().note_stated(key, stated, datetime.now(UTC) if now is None else now)
    except (OSError, ValueError, sqlite3.Error):
        return


class BindingSource(Protocol):
    def bindings(self, store_id: str, root: str) -> Sequence[JobBinding]: ...


def job_bindings(host: BindingSource, store: ImmutableArtifactBlobProvider) -> tuple[tuple[JobBinding, ...], tuple[str, ...]]:
    """The Host's jobs of ``store`` that may still run, which every removal treats as roots; or why the Host could not
    say, which refuses it. A job may still run when it is live, or ended without success with reads in `job_reads`,
    and was admitted under the Store's current rule for request ids: a job from before a conversion of the Store
    (`feedbax.host.conversions`) is history and holds nothing."""
    if (store_id := store.read_store_id()) is None:
        return (), ()
    try:
        return tuple(host.bindings(store_id, str(store.root))), ()
    except Refused as error:
        return (), (f"Host job bindings unavailable: {error}",)


class HostRecord(Protocol):
    def ended_attempts(self, store_id: str) -> Sequence[tuple[str, int, Sequence[tuple[str, bool]]]]: ...

    def forget(self, store_id: str, attempts: Sequence[str], aged: Sequence[str] = ()) -> object: ...


def forget_on_host(
    host: HostRecord, store: ImmutableArtifactBlobProvider, removed: Iterable[str], *,
    keep: Days | None = None, now: datetime | None = None,
) -> None:
    """Name to the Host the attempts whose results left ``store``, so that it forgets their jobs: ``removed``, and for
    a collection, which passes its ``keep`` period, also each attempt of an ended, seen job whose result the Store no
    longer has; and, as aged, each that made no result and whose job ended ``keep`` ago. The Host keeps the jobs it
    must (`feedbax.host.store.Store.forget`). A Host that does not answer is told by the next collection."""
    if (store_id := store.read_store_id()) is None:
        return
    named = dict.fromkeys(removed)
    aged: dict[str, None] = {}
    try:
        if keep is not None:
            now = datetime.now(UTC) if now is None else now
            committed = CommittedResults(store)
            for _, ended_ms, attempts in host.ended_attempts(store_id):
                ended = datetime.fromtimestamp(ended_ms / 1000, UTC)
                for attempt, made in attempts:
                    if made and committed.attempt_ref(attempt) is None:
                        named[attempt] = None
                    elif not made and attempt not in named and due(ended, keep, now):
                        aged[attempt] = None
        if named or aged:
            host.forget(store_id, list(named), list(aged))
    except Refused:
        return


# The plan


@dataclass(frozen=True)
class Refusal:
    """Why a removal of Store bytes is refused: its subject and what about it."""

    subject: str
    detail: str


type Blocks = Literal["removal", "unreferenced", "unstated", "nothing"]


@dataclass(frozen=True)
class Gap:
    """Something the plan cannot say, and the part of it this blocks: every removal of past results and unreferenced
    objects (a refusal of removal), removing unreferenced objects, finding results past because their request is
    unstated, or nothing (a finding only)."""

    subject: str
    detail: str
    blocks: Blocks


@dataclass(frozen=True)
class HoldingJob:
    """A job that may still run, and holds a past result no other root holds; Dismiss on the job releases it."""

    job: str
    label: str | None
    state: str


@dataclass(frozen=True)
class PastResult:
    attempt: str
    request: str | None
    why: Literal["superseded", "unstated"]
    since: datetime
    due_at: datetime | None
    """When it is due; None for a Train's, which never is."""
    size: int
    """What removing it frees, less what another due result also holds; for one that is not due, what it holds alone."""
    read_by_waiting: bool = False
    """It would be due, but a past result that stays reads it: one not yet due, a Train's, or one due that the reviewed
    list does not name."""
    held_by: tuple[HoldingJob, ...] = ()
    """The jobs that may still run and hold it, when no other root does."""


@dataclass(frozen=True)
class TrainEntry:
    """The entry of a Train attempt that did not succeed, which a later success of its request did not continue."""

    attempt: str
    request: str
    size: int


@dataclass(frozen=True)
class Leftover:
    path: str
    size: int


@dataclass(frozen=True)
class Removal:
    """A removal whose files the trash holds."""

    record: str
    removed_at: datetime | None
    """None when no retirement record of that name is left, so that nothing can restore it."""
    size: int


@dataclass(frozen=True)
class CollectionPlan:
    store: str
    stored_id: str | None
    """The id the Store's ``store.json`` states, if it has one."""
    at: datetime
    keep: Days
    due: tuple[PastResult, ...]
    """Past results the collection removes."""
    waiting: tuple[PastResult, ...]
    """Past results the collection leaves, each with when it is due: not yet due, read by one that is not, held by
    jobs that may still run and by no other root, or due while a refusal (a gap that blocks removal) stops every
    removal."""
    trains: tuple[PastResult, ...]
    """Past Train results: listed, and removed only by `feedbax store retire`."""
    train_entries: tuple[TrainEntry, ...]
    unreferenced: tuple[ContentObjectRef, ...]
    """Objects nothing holds, older than the grace period; none while a gap blocks them."""
    young: tuple[ContentObjectRef, ...]
    """Objects nothing holds, younger than the grace period: reported and left."""
    leftovers: tuple[Leftover, ...]
    """What a crash left in the Store, older than the grace period."""
    gaps: tuple[Gap, ...]
    keep_removed: Days = DEFAULT_KEEP
    emptied: tuple[Removal, ...] = ()
    """Removals the trash has held for the Keep Removed period: the collection deletes their files."""
    unlisted: tuple[PastResult, ...] = ()
    """Past results that are due and stay, since the reviewed list does not name them."""
    keep_stated: bool = False
    """``keep`` was asked for in place of the project's period."""

    @property
    def removes(self) -> int:
        """What the collection takes out of the Store: into the trash, or deleted at once when it holds nothing. It is
        freed when the trash is deleted, which `freed` counts for the earlier removals."""
        return sum(item.size for item in self.due) + sum(ref.size_bytes for ref in self.unreferenced) + sum(
            item.size for item in self.leftovers
        )

    @property
    def freed(self) -> int:
        """What the collection frees at once: the files of the removals in ``emptied``."""
        return sum(item.size for item in self.emptied)

    @property
    def listed(self) -> CollectionList:
        """The list an apply of this plan is held to."""
        return CollectionList(
            schema_version=COLLECTION_LIST_SCHEMA, store=self.stored_id, path=os.path.realpath(self.store),
            keep=self.keep.json() if self.keep_stated else None,
            attempts=tuple(sorted(item.attempt for item in self.due)),
            objects=tuple(sorted(ref.sha256 for ref in self.unreferenced)),
            leftovers=tuple(sorted(item.path for item in self.leftovers)),
            removals=tuple(sorted(item.record for item in self.emptied)),
        )

    @property
    def id(self) -> str:
        return self.listed.id


@dataclass
class Listing:
    """The Store's object directories, listed once by name."""

    objects: set[str]
    leftovers: list[Path]
    gaps: list[Gap]


_HEX = frozenset("0123456789abcdef")
_STAGING = ".feedbax-materialization-staging"


def list_objects(store: ImmutableArtifactBlobProvider) -> Listing:
    """The object directories listed once, by name: the objects, a crash's leftovers, and anything else as a gap."""
    root = store.root / "artifacts" / "sha256"
    listing = Listing(set(), [], [])
    try:
        prefixes = list(os.scandir(root))
    except FileNotFoundError:
        return listing
    for prefix in prefixes:
        if not (len(prefix.name) == 2 and set(prefix.name) <= _HEX and prefix.is_dir(follow_symlinks=False)):
            listing.gaps.append(Gap(f"artifacts/sha256/{prefix.name}", "no code writes this entry", "unreferenced"))
            continue
        for entry in os.scandir(prefix.path):
            name = entry.name
            if len(name) == 64 and set(name) <= _HEX and name[:2] == prefix.name:
                listing.objects.add(name)
            elif name.startswith(".") and name.endswith(".tmp"):
                listing.leftovers.append(Path(entry.path))
            elif name == _STAGING and entry.is_dir(follow_symlinks=False):
                listing.leftovers.extend(Path(staged.path) for staged in os.scandir(entry.path))
            else:
                listing.gaps.append(Gap(f"artifacts/sha256/{prefix.name}/{name}", "not an object", "unreferenced"))
    return listing


def _summary_reader(roots: Roots) -> Callable[[ContentObjectRef], ReceiptSummary | None]:
    """A receipt's summary, None when the Store does not hold the receipt."""
    return lambda older: roots.summary(older) if roots.store.holds(older) else None


def custody(roots: Roots, newest: ContentObjectRef) -> tuple[ContentObjectRef, ...]:
    """The receipts of the attempt whose newest receipt is ``newest``, newest first: it and each earlier custody
    receipt it supersedes in turn, the same result with its outputs in another form, as the record summarises them. A
    scanned summary ends the chain."""
    found = []
    for ref, summary in custody_chain(newest, roots.summary(newest), _summary_reader(roots)):
        found.append(ref)
        if summary.scanned:
            break
    return tuple(found)


def owned_objects(roots: Roots, newest: ContentObjectRef) -> dict[str, int]:
    """What the attempt whose newest receipt is ``newest`` owns of the Store's objects, as every removal takes it, with
    sizes: each of its custody receipts and what each names itself (custody, outputs, inputs). Some may be absent,
    as a release's outputs are."""
    found: dict[str, int] = {}
    for ref in custody(roots, newest):
        summary = roots.summary(ref)
        for item in (*summary.own, *(item for _, item in summary.products), *summary.inputs):
            found[item.sha256] = item.size_bytes
    return found


_MANIFEST_KINDS = ("TrainingRunManifest", "EvaluationRunManifest")


def manifest_ids(attempt: str) -> frozenset[str]:
    """The ids of the manifests an attempt writes."""
    from feedbax.persistence.canonical_evaluate import evaluation_manifest_id

    return frozenset((training_run_manifest_id(attempt), evaluation_manifest_id(attempt)))


@dataclass(frozen=True)
class AttemptFiles:
    """The Store files an attempt owns, as every removal takes them."""

    files: tuple[tuple[str, int], ...]
    """Each by its path in the Store, with its size: its checkpoint files, its manifests' reference files and its
    manifest files."""
    manifest_refs: tuple[str, ...]
    """Those of ``files`` that are manifest reference files."""


def attempt_files(store: ImmutableArtifactBlobProvider, attempt: str) -> AttemptFiles:
    """The Store files ``attempt`` owns."""
    from feedbax.persistence.artifact_custody import _manifest_reference_key

    root = store.root
    files = [(path.relative_to(root).as_posix(), path.lstat().st_size) for path in store_files(root / "checkpoints" / attempt)]
    ids = sorted(manifest_ids(attempt))
    references = []
    for kind in _MANIFEST_KINDS:
        for manifest_id in ids:
            path = store._manifest_reference_path(_manifest_reference_key(kind, manifest_id))
            if os.path.lexists(path):
                references.append((path.relative_to(root).as_posix(), path.lstat().st_size))
    files = sorted((*files, *references))
    for kind in _MANIFEST_KINDS:
        for manifest_id in ids:
            path = canonical_manifest_path(kind, manifest_id, root=root)
            if os.path.lexists(path):
                files.append((path.relative_to(root).as_posix(), path.lstat().st_size))
    return AttemptFiles(tuple(files), tuple(sorted(path for path, _ in references)))


def _request_of_run(name: str) -> str:
    return name.rsplit("/", 1)[1]


def plan_collection(
    store: ImmutableArtifactBlobProvider,
    *,
    stated: Collection[str] | None,
    documents: Sequence[DocumentRoot] = (),
    refusals: Sequence[Refusal] = (),
    bindings: Sequence[JobBinding] = (),
    keep: Days = DEFAULT_KEEP,
    only: Collection[str] | None = None,
    trash: Sequence[Removal] = (),
    keep_removed: Days = DEFAULT_KEEP,
    now: datetime | None = None,
    summaries: ReceiptSummaries | None = None,
) -> CollectionPlan:
    """The plan of what a collection of ``store`` removes at ``now``, without the Store lock.

    ``stated`` is every request the saved project states, or None when that is not known (some step did not compile):
    then no result is past for being unstated, and every run ref is a root. ``documents`` and ``bindings`` are the
    roots the project's documents and the Host's jobs that may still run name; ``refusals`` (`removal_roots`) say why
    no removal can be made, which blocks every past result and unreferenced object. ``only``, when given, is the
    attempts whose results may be removed: any other due result stays, and what it reads with it. ``trash`` is what the
    trash holds, emptied of each removal older than ``keep_removed``. Records in ``summaries`` when each request with a result was first seen
    unstated."""
    now = datetime.now(UTC) if now is None else now
    summaries = summaries if summaries is not None else ReceiptSummaries(None)
    roots = Roots(store, summaries)
    key = roots.key
    gaps: list[Gap] = [Gap(refusal.subject, refusal.detail, "removal") for refusal in refusals]
    committed = roots.results.attempt_refs()
    unsummarised = summaries.unsummarised(key)
    for digest, error in sorted(summaries.ensure(roots.closures, unsummarised.values()).items()):
        attempt = next(attempt for attempt, ref in unsummarised.items() if ref.sha256 == digest)
        gaps.append(Gap(f"result of attempt {attempt}", f"cannot be read: {error}", "unreferenced"))
    receipts = {ref.sha256 for ref in unsummarised.values()}
    unreadable = receipts - summaries.known(receipts)
    for name, error in sorted(summaries.ref_errors(key).items()):
        gaps.append(Gap(f"ref {name}", f"cannot be walked: {error}", "unreferenced"))
    for name, detail in sorted(summaries.ref_gaps(key).items()):
        gaps.append(Gap(f"ref {name}", detail, "unreferenced"))
    if os.path.lexists(store.root / "jobs"):
        gaps.append(Gap("jobs", "no code writes this entry of the Store", "unreferenced"))
    if stated is None:
        gaps.append(Gap("project", "some step does not compile, so no result is found past for being unstated", "unstated"))
        unstated: dict[str, datetime] = {}
    else:
        summaries.note_stated(key, stated, now)
        unstated = summaries.unstated(key)

    holds = Holds(roots, {})
    live: set[str] = set()

    def hold(subject: str, resolve: Callable[[], Iterable[str]]) -> None:
        try:
            live.update(resolve())
        except (ValueError, OSError) as error:
            gaps.append(Gap(subject, f"cannot be walked: {error}", "unreferenced"))

    for name in sorted(roots.ref_names):
        family = name.split("/", 1)[0]
        if family == ATTEMPT_REFS or (family == "runs" and stated is not None and _request_of_run(name) not in stated):
            continue
        if family == SIDE_RUN_REFS:
            if (value := roots.ref(name)) is not None:
                hold(f"ref {name}", lambda value=value: holds.side_run(value))
        else:
            hold(f"ref {name}", lambda name=name: holds.ref(name))
    for document in documents:
        hold(document.name, lambda document=document: roots.targets(document.targets))
    rooted = frozenset(live)
    jobs: list[tuple[HoldingJob, frozenset[str]]] = []
    for binding in bindings:
        try:
            found = holds.binding(binding)
        except (ValueError, OSError) as error:
            gaps.append(Gap(f"job {binding.name}", f"cannot be walked: {error}", "unreferenced"))
            continue
        live.update(found.held)
        jobs.append((HoldingJob(binding.job, binding.label, binding.state), found.held))
        if found.absent:
            gaps.append(Gap(f"job {binding.name}", "; ".join(found.absent), "nothing"))

    successors = summaries.successors({ref.sha256 for ref in committed.values()})
    attempts_of = summaries.attempts({receipt for found in successors.values() for receipt in found})
    accepted = summaries.accepted(key)
    candidates: list[PastResult] = []
    trains: list[PastResult] = []
    waiting: list[PastResult] = []
    for attempt, newest in sorted(committed.items()):
        if newest.sha256 in rooted or newest.sha256 in unreadable:
            continue
        summary = roots.summary(newest)
        times: list[tuple[datetime, Literal["superseded", "unstated"]]] = []
        for successor in successors.get(newest.sha256, ()):
            other = attempts_of.get(successor, (None, None))[0]
            if other is not None and other != attempt and (time := accepted.get(other)) is not None:
                times.append((time, "superseded"))
        if summary.request is not None and (time := unstated.get(summary.request)) is not None:
            times.append((time, "unstated"))
        held_by = tuple(job for job, held in jobs if newest.sha256 in held) if newest.sha256 in live else ()
        if held_by and not times:
            continue
        if not times:
            gaps.append(Gap(f"result of attempt {attempt}", "no root reaches it and it is neither superseded nor unstated", "nothing"))
            hold(f"result of attempt {attempt}", lambda newest=newest: holds.receipt(newest))
            continue
        since, why = min(times)
        past = PastResult(attempt, summary.request, why, since, None, 0)
        if summary.request is None or summary.request.startswith("train:"):
            trains.append(replace(past, held_by=held_by))
        elif held_by:
            waiting.append(replace(past, due_at=since + timedelta(days=keep.days), held_by=held_by))
        elif due(since, keep, now):
            candidates.append(replace(past, due_at=since + timedelta(days=keep.days)))
        else:
            waiting.append(replace(past, due_at=since + timedelta(days=keep.days)))
    for item in (*trains, *waiting):
        hold(f"result of attempt {item.attempt}", lambda item=item: holds.receipt(committed[item.attempt]))
    excluded = [] if only is None else [item for item in candidates if item.attempt not in only]
    unlisted = [item for item in excluded if committed[item.attempt].sha256 not in live and not refusals]
    if only is not None:
        candidates = [item for item in candidates if item.attempt in only]
    for item in excluded:
        hold(f"result of attempt {item.attempt}", lambda item=item: holds.receipt(committed[item.attempt]))

    listing = list_objects(store)
    gaps.extend(listing.gaps)
    owns = {
        item.attempt: {
            **{digest: size for digest, size in owned_objects(roots, committed[item.attempt]).items() if digest in listing.objects},
            **dict(attempt_files(store, item.attempt).files),
        }
        for item in (*trains, *waiting, *candidates)
    }
    due_results: list[PastResult] = []
    for item in candidates:
        if committed[item.attempt].sha256 in live or refusals:
            waiting.append(replace(item, read_by_waiting=committed[item.attempt].sha256 in live))
        else:
            due_results.append(item)
    removed: dict[str, int] = {}
    sharers: dict[str, int] = {}
    for item in due_results:
        for digest, size in owns[item.attempt].items():
            if digest not in live:
                removed[digest] = size
                sharers[digest] = sharers.get(digest, 0) + 1
    due_results = [
        replace(item, size=sum(size for digest, size in owns[item.attempt].items() if sharers.get(digest) == 1))
        for item in due_results
    ]
    trains = [replace(item, size=sum(owns[item.attempt].values())) for item in trains]
    waiting = [replace(item, size=sum(owns[item.attempt].values())) for item in waiting]

    entries = _train_entries(roots, holds, committed)
    unreferenced, young = [], []
    cutoff = (now - GRACE).timestamp()
    for digest in sorted(listing.objects - live - removed.keys()):
        try:
            info = os.lstat(store.root / "artifacts" / "sha256" / digest[:2] / digest)
        except FileNotFoundError:
            continue
        (unreferenced if info.st_mtime <= cutoff else young).append(ContentObjectRef((digest, info.st_size)))
    leftovers = []
    for path in listing.leftovers:
        try:
            info = os.lstat(path)
        except FileNotFoundError:
            continue
        if info.st_mtime <= cutoff:
            leftovers.append(Leftover(path.relative_to(store.root).as_posix(), info.st_size))
    gaps.extend(Gap("Store", error, "unreferenced") for error in roots.errors)
    if any(gap.blocks in ("removal", "unreferenced") for gap in gaps):
        unreferenced = []
    emptied = tuple(
        removal for removal in trash
        if removal.removed_at is None or due(removal.removed_at, keep_removed, now)
    )
    return CollectionPlan(
        str(store.root), store.read_stored_id(), now, keep, tuple(due_results), tuple(waiting), tuple(trains),
        tuple(entries), tuple(unreferenced), tuple(young), tuple(leftovers), tuple(gaps), keep_removed, emptied,
        tuple(unlisted),
    )


def _train_entries(
    roots: Roots, holds: Holds, committed: Mapping[str, ContentObjectRef],
) -> list[TrainEntry]:
    """The entry of each Train attempt with no result whose request has a current result that neither holds it nor
    resumed from it, as the record summarises its publications."""
    summaries = roots.summaries
    resumed = set(summaries.recoveries({ref.sha256 for ref in committed.values()}).values())
    found = []
    for name, tips in sorted(summaries.ref_publications(roots.key).items()):
        if not name.startswith("jobs/"):
            continue
        try:
            (tip,) = tips
            attempt, request = summaries.publication(roots.store, tip)
            current = roots.results.authored_ref(request)
            if attempt in committed or attempt in resumed or current is None or tip.sha256 in holds.receipt(current):
                continue
            size = sum(summaries.chain(roots.store, tip).objects.values())
        except (ValueError, OSError):
            continue
        found.append(TrainEntry(attempt, request, size))
    return found
