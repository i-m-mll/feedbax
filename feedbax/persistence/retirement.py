"""Retire chosen attempts from a Store: what only they own leaves it whole, with a record of what and why.

A retirement names a set of attempts, or releases the kept output of results whose nodes are now marked not kept: each
such result's newest receipt is superseded by the same result not kept, and the output's objects that nothing else
holds leave the Store. A retirement names a set of attempts. `OWNERSHIP` declares, per namespace, how to find what an attempt owns; a new
attempt-keyed namespace adds a row there. The plan is computed without the Store lock from a snapshot of the Store's
root authorities; `apply_retirement` takes the lock only to walk the roots that changed since the scan and commit.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
import os
from pathlib import Path
import re
import sqlite3
from typing import Literal

from pydantic import AwareDatetime, Field, JsonValue, ValidationError, model_validator

from feedbax.contracts.artifact_custody import ContentObjectRef, ContentRetentionIndex, ContentTreeRef
from feedbax.contracts.base import StrictModel
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.jobs import StudioSubmissionActor
from feedbax.contracts.request_refs import Sha256
from feedbax.contracts.effective_success import INDEX_REF, Success, SuccessIndex, decode_success_index
from feedbax.contracts.manifest import canonical_manifest_path, training_run_manifest_id
from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef, read_store_closure_ref
from feedbax.contracts.strict_json import StrictJsonError, strict_json_loads
from feedbax.persistence._store_metadata import sync_directory
from feedbax.persistence.artifact_custody import (
    ImmutableArtifactBlobProvider, _encode_store_document, content_object_relative_path,
)
from feedbax.persistence.content_retention import _read_index, _target_objects, _write_index
from feedbax.persistence.reachability import (
    RootObservation,
    _files,
    manifest_ref_files,
    manifest_root,
    read_manifest_ref,
    read_ref_file,
    ref_files,
    ref_root,
    retention_roots,
)
from feedbax.persistence.receipt_closure import ReceiptClosure
from feedbax.persistence.store_damage import clear_damage, inspect_without_recording, read_damage


RECORD_SCHEMA = "feedbax.store.retirement.v1"
RETIRING_REF = "retiring"
RETIRED_REFS = "retired"
_MANIFEST_KINDS = ("TrainingRunManifest", "EvaluationRunManifest")
_DIGEST = re.compile(rb"[0-9a-f]{64}")
_ATTEMPT = re.compile(r"[A-Za-z0-9_-]+")


class RetirementRefused(ValueError):
    """The set cannot be retired as planned; nothing was removed."""

    def __init__(self, refusals: tuple[Refusal, ...]) -> None:
        self.refusals = refusals
        super().__init__("; ".join(f"{item.subject}: {item.detail}" for item in refusals))


class PlanChanged(ValueError):
    """The Store changed after the plan the caller reviewed."""

    def __init__(self, planned: Planned) -> None:
        self.planned = planned
        super().__init__(f"The plan is now {planned.plan.id}; review it and apply that id.")


# What a retirement records


class IndexEntry(StrictModel):
    """One entry of the proof index, and what it becomes: absent, or the remaining receipt it falls back to."""

    field: Literal["attempts", "authored", "effective", "supersession_times"]
    key: str
    before: JsonValue
    after: JsonValue = None


class RefEntry(StrictModel):
    name: str
    before: dict[str, JsonValue]
    after: dict[str, JsonValue] | None = None


class StoreFile(StrictModel):
    path: str
    size: int


class AttemptRetirement(StrictModel):
    attempt: str
    request: str | None = None
    receipt: ContentObjectRef | None = None
    scanned: bool = False
    """The receipt fails the current format, so what it reaches was found by scanning it for object digests."""
    index: tuple[IndexEntry, ...] = ()
    refs: tuple[RefEntry, ...] = ()
    files: tuple[StoreFile, ...] = ()
    retention: tuple[str, ...] = ()
    manifest_rows: tuple[str, ...] = ()

    @property
    def wrote_nothing(self) -> bool:
        return not (self.index or self.refs or self.files or self.retention or self.manifest_rows)


class Release(StrictModel):
    """The kept output of one result released: its newest receipt ``kept`` is superseded by ``released``, the same
    result not kept, which names the output's descriptor objects ``descriptors``. The producer is not retired."""

    attempt: str
    request: str
    label: str | None = None
    """The step and node of the result, as Studio shows them."""
    kept: ContentObjectRef
    released: ContentObjectRef
    descriptors: tuple[ContentObjectRef, ...]
    output: tuple[ContentObjectRef, ...]
    """The output's objects; those no remaining root holds are among the plan's ``objects``."""
    index: tuple[IndexEntry, ...] = ()
    refs: tuple[RefEntry, ...] = ()


class RetirementPlan(StrictModel):
    attempts: tuple[AttemptRetirement, ...] = ()
    releases: tuple[Release, ...] = Field(default=(), exclude_if=lambda releases: not releases)
    import_roots: tuple[str, ...] = ()
    objects: tuple[ContentObjectRef, ...] = ()
    damage: tuple[str, ...] = ()
    shared: tuple[ContentObjectRef, ...] = Field(default=(), exclude=True)
    """Objects a retired attempt reaches that a remaining root also reaches; kept."""

    @property
    def id(self) -> str:
        return sha256(canonical_json_v2_bytes(self.model_dump(mode="json"))).hexdigest()[:16]


class RetirementCommand(StrictModel):
    """The command that released kept outputs, recorded in place of a reason: Studio's, or `feedbax result
    stop-keeping --remove-kept`."""

    command: Literal["stopKeepingResult", "removeKeptResult"]
    subject: str
    """The node or step it was invoked on, as ``/steps/<step>[/<operation>]``."""
    actor: StudioSubmissionActor
    revision: Sha256
    """The saved revision whose marks it released."""


class RetirementRecord(StrictModel):
    schema_version: Literal["feedbax.store.retirement.v1"] = RECORD_SCHEMA
    retired_at: AwareDatetime
    source: str
    reason: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)
    command: RetirementCommand | None = Field(default=None, exclude_if=lambda value: value is None)
    selectors: tuple[str, ...]
    plan: RetirementPlan
    shared: tuple[ContentObjectRef, ...] = ()

    @model_validator(mode="after")
    def _one_cause(self) -> RetirementRecord:
        if (self.reason is None) == (self.command is None):
            raise ValueError("A retirement record states a reason or the command that made it, not both")
        return self

    @property
    def why(self) -> str:
        """Its reason, or the command and what it was invoked on."""
        if self.command is None:
            assert self.reason is not None
            return self.reason
        return f"{self.command.command} {self.command.subject}"

    @property
    def id(self) -> str:
        """The digest it is stored under."""
        return sha256(canonical_json_v2_bytes(self.model_dump(mode="json"))).hexdigest()


@dataclass(frozen=True)
class Refusal:
    subject: str
    detail: str


@dataclass(frozen=True)
class Selection:
    """The attempts a command's selectors name, with what the Host knew of each, or the results whose kept outputs it
    releases."""

    selectors: tuple[str, ...]
    attempts: tuple[str, ...]
    requests: Mapping[str, str] = field(default_factory=dict)
    live: tuple[str, ...] = ()
    """Attempts the selecting Host database still has queued or running."""
    releases: Mapping[str, str | None] | None = None
    """For a release, the requests whose current results' kept outputs are released, each with its step and node."""


@dataclass(frozen=True)
class Planned:
    plan: RetirementPlan
    selection: Selection
    snapshot: StoreSnapshot
    refusals: tuple[Refusal, ...]
    remaining: frozenset[str]
    """Every object a remaining root or observation reaches, at the scan."""
    labels: Mapping[str, str] = field(default_factory=dict)
    """The step and node of each attempt the Host knows, as Studio showed them, by attempt."""


# The Store's root authorities, read without the lock


@dataclass
class StoreSnapshot:
    """The bytes of every root authority of a Store: the refs, the manifest refs and the retention index."""

    store: ImmutableArtifactBlobProvider
    refs: dict[str, tuple[bytes, dict]]
    manifest_refs: dict[str, tuple[bytes, object]]
    retention: ContentRetentionIndex
    retention_bytes: bytes
    errors: list[str]

    @property
    def index(self) -> SuccessIndex:
        return decode_success_index(self.refs[INDEX_REF][1] if INDEX_REF in self.refs else None)

    @property
    def fingerprint(self) -> str:
        hasher = sha256()
        for name, (raw, _) in sorted(self.refs.items()):
            hasher.update(f"ref\0{name}\0".encode() + raw)
        for name, (raw, _) in sorted(self.manifest_refs.items()):
            hasher.update(f"manifest\0{name}\0".encode() + raw)
        hasher.update(b"retention\0" + self.retention_bytes)
        return hasher.hexdigest()


def read_snapshot(store: ImmutableArtifactBlobProvider) -> StoreSnapshot:
    errors: list[str] = []
    refs = {}
    for name, path in ref_files(store):
        try:
            refs[name] = read_ref_file(store, name, path)
        except (ValueError, OSError) as error:
            errors.append(f"ref {name}: {error}")
    manifests = {}
    for path in manifest_ref_files(store):
        relative = path.relative_to(store.root).as_posix()
        try:
            manifests[relative] = read_manifest_ref(store, path)
        except (ValueError, OSError) as error:
            errors.append(f"{relative}: {error}")
    path = store.root / "retention" / "index.json"
    raw = path.read_bytes() if path.exists() else b""
    return StoreSnapshot(store, refs, manifests, _read_index(store), raw, errors)


def scan_references(store: ImmutableArtifactBlobProvider, roots: Iterable[ContentObjectRef]) -> set[str]:
    """Every object reachable by digest from ``roots``: each 64-hex string that names a stored object, scanning
    every such object that is JSON in turn. Over-counts, which is safe both for what is kept and for what is
    removed."""
    found: set[str] = set()
    pending = [ref.sha256 for ref in roots]
    while pending:
        digest = pending.pop()
        if digest in found:
            continue
        path = store.root / content_object_relative_path(digest)
        try:
            with open(path, "rb") as stream:
                first = stream.read(1)
                found.add(digest)
                if first not in (b"{", b"["):
                    continue
                raw = first + stream.read()
        except FileNotFoundError:
            continue
        pending.extend(match.decode() for match in set(_DIGEST.findall(raw)))
    return found


def _format_error(error: BaseException) -> bool:
    return isinstance(error, (ValidationError, StrictJsonError)) or (
        error.__cause__ is not None and _format_error(error.__cause__)
    )


class _Walker:
    """Resolves roots to object digests in one snapshot, sharing receipt derivations across roots. ``staged`` holds
    receipts the snapshot names that are not yet written, by digest."""

    def __init__(self, snapshot: StoreSnapshot, staged: dict[str, bytes] | None = None) -> None:
        self.store = snapshot.store
        self.index = snapshot.index
        self.closures = ReceiptClosure(self.store).committed(self.index)
        if staged:
            self.closures.stage(staged)
        self.unreadable: set[str] = set()

    def receipt(self, ref: ContentObjectRef) -> Success | None:
        """The receipt, or None when it fails the current format."""
        if ref.sha256 in self.unreadable:
            return None
        try:
            return self.closures.receipt_at(ref)
        except (ValidationError, StrictJsonError):
            self.unreadable.add(ref.sha256)
            return None

    def earlier_receipts(self, ref: ContentObjectRef) -> tuple[ContentObjectRef, ...]:
        """The earlier custody receipts of the attempt whose newest receipt is at ``ref``; none when that receipt fails
        the current format."""
        return self.closures.earlier_receipts(ref) if self.receipt(ref) is not None else ()

    def receipt_closure(self, ref: ContentObjectRef) -> set[str]:
        """What the attempt whose newest receipt is at ``ref`` reaches, through each of its custody receipts."""
        if self.receipt(ref) is not None:
            try:
                selection = StoreClosureRef(
                    roots=tuple(ReceiptRoot(receipt=item) for item in (ref, *self.earlier_receipts(ref))),
                    include_ancestry=True,
                )
                return {item.sha256 for item in self.closures.walk(selection)}
            except (ValueError, OSError) as error:
                if not _format_error(error):
                    raise
        return scan_references(self.store, (ref,))

    def ref_closure(self, name: str, value: dict) -> set[str]:
        try:
            observed = ref_root(self.store, self.closures, name, value, retention_gaps=[])
        except (ValueError, OSError) as error:
            if not _format_error(error):
                raise
            closure = read_store_closure_ref(value)
            starts = []
            for root in closure.roots:
                if isinstance(root, ReceiptRoot):
                    starts.append(root.receipt)
                elif isinstance(root, ContentObjectRef):
                    starts.append(root)
                elif isinstance(root, ContentTreeRef):
                    starts.append(root.descriptor)
            return scan_references(self.store, starts)
        return self.targets(observed)

    def targets(self, root: RootObservation) -> set[str]:
        return {ref.sha256 for target in root.targets for ref in _target_objects(self.store, target)}


# What an attempt owns


@dataclass
class _Owned:
    """What one attempt owns, found in a snapshot."""

    attempt: str
    receipt: ContentObjectRef | None = None
    request: str | None = None
    index: list[IndexEntry] = field(default_factory=list)
    refs: list[RefEntry] = field(default_factory=list)
    files: list[StoreFile] = field(default_factory=list)
    retention: list[str] = field(default_factory=list)
    manifest_refs: list[str] = field(default_factory=list)
    manifest_rows: list[str] = field(default_factory=list)
    objects: list[ContentObjectRef] = field(default_factory=list)
    """Objects owned by derivation, though no root of the attempt reaches them."""


@dataclass(frozen=True)
class _Context:
    snapshot: StoreSnapshot
    walker: _Walker
    retired: frozenset[str]
    retired_receipts: frozenset[str]


type _Finder = Callable[[_Context, _Owned], None]


def _ref(entry: ContentObjectRef | None) -> JsonValue:
    return None if entry is None else entry.model_dump(mode="json")


def _fallback(context: _Context, ref: ContentObjectRef, key: str | None) -> ContentObjectRef | None:
    """The nearest remaining receipt down ``ref``'s supersession chain, with effective key ``key`` if given."""
    committed = {item.sha256 for item in context.snapshot.index.attempts.values()}
    committed.update(item.sha256 for item in context.walker.earlier_receipts(ref))
    receipt = context.walker.receipt(ref)
    while receipt is not None and (previous := receipt.supersedes) is not None:
        if previous.sha256 not in committed:
            return None
        receipt = context.walker.receipt(previous)
        if previous.sha256 in context.retired_receipts:
            continue
        if receipt is None or key is None or receipt.effective == key:
            return previous
    return None


def _index_entries(context: _Context, owned: _Owned) -> None:
    index = context.snapshot.index
    if (ref := index.attempts.get(owned.attempt)) is None:
        return
    owned.receipt = ref
    receipt = context.walker.receipt(ref)
    if receipt is not None:
        owned.request = receipt.request.id
    owned.index.append(IndexEntry(field="attempts", key=owned.attempt, before=_ref(ref)))
    for request, value in index.authored.items():
        if value == ref:
            owned.request = owned.request or request
            owned.index.append(IndexEntry(
                field="authored", key=request, before=_ref(ref), after=_ref(_fallback(context, ref, None)),
            ))
    for key, value in index.effective.items():
        if value == ref:
            owned.index.append(IndexEntry(
                field="effective", key=key, before=_ref(ref), after=_ref(_fallback(context, ref, key)),
            ))
    raw = context.snapshot.refs[INDEX_REF][1]
    for receipt_ref in (ref, *context.walker.earlier_receipts(ref)):
        if (when := raw.get("supersession_times", {}).get(receipt_ref.sha256)) is not None:
            owned.index.append(IndexEntry(field="supersession_times", key=receipt_ref.sha256, before=when))


def _run_refs(context: _Context, owned: _Owned) -> None:
    if owned.receipt is None:
        return
    authored = {entry.key: entry.after for entry in owned.index if entry.field == "authored"}
    for name, (_, value) in context.snapshot.refs.items():
        if not name.startswith("runs/"):
            continue
        try:
            closure = read_store_closure_ref(value)
        except ValueError:
            continue
        if not any(isinstance(root, ReceiptRoot) and root.receipt == owned.receipt for root in closure.roots):
            continue
        previous = authored.get(name.split("/", 2)[-1])
        after = None if previous is None else StoreClosureRef(
            roots=(ReceiptRoot(receipt=ContentObjectRef.model_validate(previous)),),
        ).model_dump(mode="json")
        owned.refs.append(RefEntry(name=name, before=value, after=after))


def _side_run_refs(context: _Context, owned: _Owned) -> None:
    """A side run whose request keeps no result once the attempt is retired."""
    from feedbax.contracts.side_run import SIDE_RUN_REFS, SideRunRecord

    if owned.request is None or any(
        entry.field == "authored" and entry.key == owned.request and entry.after is not None for entry in owned.index
    ):
        return
    for name, (_, value) in sorted(context.snapshot.refs.items()):
        if not name.startswith(f"{SIDE_RUN_REFS}/"):
            continue
        (root,) = read_store_closure_ref(value).roots
        assert isinstance(root, ContentObjectRef)
        if SideRunRecord.model_validate_json(context.snapshot.store.get_object(root)).request_id == owned.request:
            owned.refs.append(RefEntry(name=name, before=value))


def _attempt_refs(context: _Context, owned: _Owned) -> None:
    attempt = owned.attempt
    for name, (_, value) in sorted(context.snapshot.refs.items()):
        parts = name.split("/")
        if (
            name == f"jobs/{attempt}"
            or (parts[0] == "checkpoints" and len(parts) == 3 and parts[1] == attempt)
            or (parts[0] == "execution" and len(parts) == 3 and parts[2] == attempt)
        ):
            owned.refs.append(RefEntry(name=name, before=value))


def _earlier_job_entries(context: _Context, owned: _Owned) -> None:
    """The entries the attempt stored before its current one: each is the current entry with its checkpoints cut to
    a proper prefix, since an advance accepts only an entry that extends the one held."""
    from feedbax.persistence.train_job import TrainJobEntry

    found = context.snapshot.refs.get(f"jobs/{owned.attempt}")
    if found is None:
        return
    store = context.snapshot.store
    (ref, *_) = read_store_closure_ref(found[1]).roots
    assert isinstance(ref, ContentObjectRef)
    entry = TrainJobEntry.model_validate_json(store.get_object(ref))
    for length in range(1, len(entry.checkpoints)):
        raw = canonical_json_v2_bytes(
            entry.model_copy(update={"checkpoints": entry.checkpoints[:length]}).model_dump(mode="json"),
        )
        earlier = ContentObjectRef((sha256(raw).hexdigest(), len(raw)))
        try:
            present = store.object_path(earlier).lstat().st_size == len(raw)
        except FileNotFoundError:
            present = False
        if present:
            owned.objects.append(earlier)


def _store_files(root: Path, directory: Path) -> list[StoreFile]:
    return [
        StoreFile(path=path.relative_to(root).as_posix(), size=path.lstat().st_size) for path in _files(directory)
    ]


def _checkpoint_files(context: _Context, owned: _Owned) -> None:
    root = context.snapshot.store.root
    owned.files.extend(_store_files(root, root / "checkpoints" / owned.attempt))


def _transactions(context: _Context, attempt: str) -> set[str]:
    root = context.snapshot.store.root
    found = {
        name.split("/")[2] for name in context.snapshot.refs if name.startswith(f"checkpoints/{attempt}/")
    }
    try:
        found.update(os.listdir(root / "checkpoints" / attempt / "transactions"))
    except FileNotFoundError:
        pass
    return found


def _retention_records(context: _Context, owned: _Owned) -> None:
    from feedbax.persistence.content_retention import light_staging_id
    from feedbax.persistence.canonical_evaluate import evaluation_manifest_id

    keys = {light_staging_id(owned.attempt), evaluation_manifest_id(owned.attempt)}
    for transaction in _transactions(context, owned.attempt):
        keys.update((f"checkpoint-custody:{transaction}", f"checkpoint-model-custody:{transaction}"))
    index = context.snapshot.retention
    for records, key in ((index.roots, "root_id"), (index.holds, "hold_id"), (index.leases, "lease_id")):
        owned.retention.extend(getattr(record, key) for record in records if getattr(record, key) in keys)


def _manifest_ids(attempt: str) -> set[str]:
    from feedbax.persistence.canonical_evaluate import evaluation_manifest_id

    return {training_run_manifest_id(attempt), evaluation_manifest_id(attempt)}


def _manifests(context: _Context, owned: _Owned) -> None:
    store = context.snapshot.store
    ids = _manifest_ids(owned.attempt)
    for name, (_, ref) in sorted(context.snapshot.manifest_refs.items()):
        if ref.id in ids:  # type: ignore[attr-defined]
            owned.manifest_refs.append(name)
            owned.files.append(StoreFile(path=name, size=(store.root / name).lstat().st_size))
    for kind in _MANIFEST_KINDS:
        for manifest_id in sorted(ids):
            path = canonical_manifest_path(kind, manifest_id, root=store.root)
            if os.path.lexists(path):
                owned.files.append(StoreFile(path=path.relative_to(store.root).as_posix(), size=path.lstat().st_size))
    database = store.root / "index" / "feedbax.sqlite"
    if database.exists():
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        try:
            marks = ",".join("?" * len(ids))
            owned.manifest_rows.extend(sorted(
                row[0] for row in connection.execute(f"SELECT id FROM manifests WHERE id IN ({marks})", tuple(ids))
            ))
        finally:
            connection.close()


OWNERSHIP: tuple[tuple[str, _Finder], ...] = (
    ("proof index", _index_entries),
    ("run refs", _run_refs),
    ("side runs", _side_run_refs),
    ("job, checkpoint and execution refs", _attempt_refs),
    ("earlier Train job entries", _earlier_job_entries),
    ("checkpoint files", _checkpoint_files),
    ("retention records", _retention_records),
    ("manifests", _manifests),
)
"""Per namespace, how to find what an attempt owns. The proof index comes first: the run refs read its result.

A set also owns each `studio-train-plan` import root whose plan lists a request of a retired attempt and no request
with a remaining attempt or a live job (`_owned_plans`), since nothing a job writes points back at the plan that
admitted it."""


def _owned(context: _Context, attempt: str) -> _Owned:
    owned = _Owned(attempt)
    for _, find in OWNERSHIP:
        find(context, owned)
    return owned


# Selection


def select_attempts(
    store: ImmutableArtifactBlobProvider, *, attempts: Iterable[str] = (), requests: Iterable[str] = (),
    host_jobs: Iterable[tuple[str, str, str]] = (), selectors: tuple[str, ...],
) -> Selection:
    """Resolve selectors to attempt ids. ``host_jobs`` holds (job id, request, state) from a Host database."""
    snapshot = read_snapshot(store)
    walker = _Walker(snapshot)
    chosen: dict[str, None] = {}
    known: dict[str, str] = {}
    live: list[str] = []
    context = _Context(snapshot, walker, frozenset(), frozenset())
    for attempt in attempts:
        if _ATTEMPT.fullmatch(attempt) is None or _owned(context, attempt) == _Owned(attempt):
            raise ValueError(f"No attempt {attempt!r} in the Store")
        chosen[attempt] = None
    index = snapshot.index
    for request in requests:
        found = []
        for attempt, ref in index.attempts.items():
            receipt = walker.receipt(ref)
            if receipt is not None and receipt.request.id == request:
                found.append(attempt)
        for name, (_, value) in snapshot.refs.items():
            if name.startswith("jobs/") and _job_request(store, value) == request:
                found.append(name.removeprefix("jobs/"))
        if not found:
            raise ValueError(f"No attempt of {request!r} in the Store")
        for attempt in found:
            chosen[attempt] = None
            known[attempt] = request
    for job, request, state in host_jobs:
        chosen[job] = None
        known[job] = request
        if state in ("queued", "assigned", "running", "stopping"):
            live.append(job)
    return Selection(selectors, tuple(chosen), known, tuple(live))


def _job_request(store: ImmutableArtifactBlobProvider, value: dict) -> str | None:
    from feedbax.persistence.train_job import TrainJobEntry

    try:
        closure = read_store_closure_ref(value)
        entry = TrainJobEntry.model_validate_json(store.get_object(closure.roots[0]))  # type: ignore[arg-type]
    except (ValueError, OSError):
        return None
    return entry.request.id


# The plan


def plan_retirement(
    store: ImmutableArtifactBlobProvider,
    selection: Selection,
    *,
    observations: tuple[RootObservation, ...] = (),
    observation_errors: tuple[str, ...] = (),
    live_jobs: Iterable[tuple[str, str]] = (),
    labels: Mapping[str, str] | None = None,
) -> Planned:
    """Plan the retirement of ``selection`` without the Store lock.

    ``observations`` are the project's and the Host's roots; ``live_jobs`` holds (job id, request) of every job the
    Host has queued or running against this Store; ``labels`` names the step and node of each attempt the Host knows.
    """
    with inspect_without_recording():
        return _plan(read_snapshot(store), selection, observations, observation_errors, tuple(live_jobs), labels or {})


@dataclass(frozen=True)
class _Root:
    subject: str
    identity: bytes
    resolve: Callable[[], set[str]]
    receipt: ContentObjectRef | None = None


def _remaining_roots(
    snapshot: StoreSnapshot, walker: _Walker, *, retired: frozenset[str], owned_refs: set[str],
    owned_manifests: set[str], skipped_retention: set[str], observations: tuple[RootObservation, ...],
) -> Iterator[_Root]:
    """Every root that stays after the retirement, each with the bytes that name it."""
    for attempt, ref in snapshot.index.attempts.items():
        if attempt not in retired:
            yield _Root(
                f"success:{attempt}", f"{attempt}\0{ref.sha256}".encode(),
                lambda ref=ref: walker.receipt_closure(ref), ref,
            )
    for name, (raw, value) in snapshot.refs.items():
        if name not in (INDEX_REF, RETIRING_REF) and name not in owned_refs:
            yield _Root(f"ref:{name}", raw, lambda name=name, value=value: walker.ref_closure(name, value))
    for name, (raw, ref) in snapshot.manifest_refs.items():
        if name not in owned_manifests:
            yield _Root(name, raw, lambda ref=ref: walker.targets(manifest_root(ref)))  # type: ignore[arg-type]
    for key, root in retention_roots(snapshot.retention, datetime.now(UTC), [], retention_gaps=[]):
        if key not in skipped_retention:
            yield _Root(root.name, canonical_json_v2_bytes([
                target.model_dump(mode="json") for target in root.targets
            ]), lambda root=root: walker.targets(root))
    for root in observations:
        if root.name.removeprefix("job:") not in retired:
            yield _Root(root.name, b"", lambda root=root: walker.targets(root))


def _retired_receipts(walker: _Walker, retired: Iterable[str]) -> frozenset[str]:
    """The receipts of the `retired` attempts: each one's newest, and its earlier custody receipts."""
    found = set()
    for attempt in retired:
        if (ref := walker.index.attempts.get(attempt)) is not None:
            found.add(ref.sha256)
            found.update(earlier.sha256 for earlier in walker.earlier_receipts(ref))
    return frozenset(found)


def _result(walker: _Walker, attempt: str, labels: Mapping[str, str]) -> str:
    """A result by request id, with its step and node where known."""
    ref = walker.index.attempts.get(attempt)
    receipt = walker.receipt(ref) if ref is not None else None
    name = receipt.request.id if receipt is not None else f"attempt {attempt}"
    return f"{name} ({label})" if (label := labels.get(attempt)) else name


def _walk_remaining(
    roots: Iterable[_Root], walker: _Walker, retired: frozenset[str], refusals: list[Refusal],
    labels: Mapping[str, str],
) -> set[str]:
    retired_receipts = _retired_receipts(walker, retired)
    kept: set[str] = set()
    for root in roots:
        try:
            reached = root.resolve()
        except (ValueError, OSError) as error:
            refusals.append(Refusal(root.subject, f"cannot be walked: {error}"))
            continue
        if used := reached & retired_receipts:
            attempts = sorted(a for a in retired if _retired_receipts(walker, (a,)) & used)
            reader = (
                f"The result of {_result(walker, root.subject.removeprefix('success:'), labels)}"
                if root.receipt is not None else root.subject
            )
            refusals.append(Refusal(root.subject, (
                f"{reader} reaches the retired result of "
                f"{', '.join(_result(walker, attempt, labels) for attempt in attempts)}"
            )))
        if root.receipt is not None and (receipt := walker.receipt(root.receipt)) is not None:
            if receipt.supersedes is not None and receipt.supersedes.sha256 in retired_receipts:
                refusals.append(Refusal(root.subject, "supersedes a retired result"))
        kept |= reached
    return kept


def _plan(
    snapshot: StoreSnapshot, selection: Selection, observations: tuple[RootObservation, ...],
    observation_errors: tuple[str, ...], live_jobs: tuple[tuple[str, str], ...], labels: Mapping[str, str],
) -> Planned:
    store = snapshot.store
    refusals = [Refusal("Store", error) for error in snapshot.errors]
    refusals.extend(Refusal("project", error) for error in observation_errors)
    if RETIRING_REF in snapshot.refs:
        refusals.append(Refusal(f"refs/{RETIRING_REF}", "an earlier retirement is unfinished"))
    walker = _Walker(snapshot)
    retired = frozenset(selection.attempts)
    retired_receipts = _retired_receipts(walker, retired)
    context = _Context(snapshot, walker, retired, retired_receipts)
    owned = [_owned(context, attempt) for attempt in selection.attempts]
    requests = {item.request or selection.requests.get(item.attempt) for item in owned} - {None}
    for job, request in live_jobs:
        if job in retired or request in requests:
            refusals.append(Refusal(f"job:{job}", f"the Host has a live job of {request}"))
    for job in selection.live:
        refusals.append(Refusal(f"job:{job}", "the selecting Host still has this job queued or running"))

    owned_refs = {entry.name for item in owned for entry in item.refs}
    owned_manifests = {name for item in owned for name in item.manifest_refs}
    owned_retention = {key for item in owned for key in item.retention}
    imports = {
        record.root_id: record for record in snapshot.retention.roots
        if record.root_kind == "import" and not record.released and record.root_id not in owned_retention
    }
    kept = _walk_remaining(
        _remaining_roots(
            snapshot, walker, retired=retired, owned_refs=owned_refs, owned_manifests=owned_manifests,
            skipped_retention=owned_retention | imports.keys(), observations=observations,
        ),
        walker, retired, refusals, labels,
    )

    removed: set[str] = set()

    def walk(subject: str, resolve: Callable[[], set[str]]) -> None:
        try:
            removed.update(resolve())
        except (ValueError, OSError) as error:
            refusals.append(Refusal(subject, f"cannot be walked: {error}"))

    retention = dict(retention_roots(snapshot.retention, datetime.now(UTC), [], retention_gaps=[]))
    for item in owned:
        if item.receipt is not None:
            walk(f"success:{item.attempt}", lambda ref=item.receipt: walker.receipt_closure(ref))
        for entry in item.refs:
            if not entry.name.startswith("runs/"):
                walk(f"ref:{entry.name}", lambda e=entry: walker.ref_closure(e.name, e.before))
        for name in item.manifest_refs:
            ref = snapshot.manifest_refs[name][1]
            walk(name, lambda ref=ref: walker.targets(manifest_root(ref)))  # type: ignore[arg-type]
        for key in item.retention:
            if (root := retention.get(key)) is not None:
                walk(root.name, lambda root=root: walker.targets(root))
        removed.update(ref.sha256 for ref in item.objects)
    for root in observations:
        if root.name.removeprefix("job:") in retired:
            walk(root.name, lambda root=root: walker.targets(root))
    for key in _owned_plans(snapshot, walker, imports, retired, requests, {request for _, request in live_jobs}):
        removed.update(walker.targets(RootObservation(key, imports[key].targets)))

    import_roots = []
    for key, record in sorted(imports.items()):
        protected = walker.targets(RootObservation(key, record.targets))
        if protected and protected <= removed - kept:
            import_roots.append(key)
        else:
            kept |= protected

    objects, shared = [], []
    for digest in sorted(removed):
        try:
            size = (store.root / content_object_relative_path(digest)).lstat().st_size
        except FileNotFoundError:
            continue
        (shared if digest in kept else objects).append(ContentObjectRef((digest, size)))
    plan = RetirementPlan(
        attempts=tuple(
            AttemptRetirement(
                attempt=item.attempt,
                request=item.request or selection.requests.get(item.attempt),
                receipt=item.receipt,
                scanned=item.receipt is not None and item.receipt.sha256 in walker.unreadable,
                index=tuple(item.index), refs=tuple(item.refs), files=tuple(item.files),
                retention=tuple(sorted(item.retention)), manifest_rows=tuple(item.manifest_rows),
            )
            for item in owned
        ),
        import_roots=tuple(import_roots),
        objects=tuple(objects),
        damage=tuple(ref.sha256 for ref in objects if read_damage(store, ref.sha256) is not None),
        shared=tuple(shared),
    )
    return Planned(plan, selection, snapshot, tuple(refusals), frozenset(kept), labels)


def _owned_plans(
    snapshot: StoreSnapshot, walker: _Walker, imports: Mapping[str, object], retired: frozenset[str],
    requests: set[str], live: set[str],
) -> Iterator[str]:
    """The `studio-train-plan` import roots whose plan lists at least one request of a retired attempt, and no
    request that a remaining attempt or a queued or live job has. A plan admitted with more rows than were run lists
    requests that never ran; they keep it only while work admitted under it remains."""
    remaining = set(live)
    for attempt, ref in snapshot.index.attempts.items():
        if attempt not in retired and (receipt := walker.receipt(ref)) is not None:
            remaining.add(receipt.request.id)
    for name, (_, value) in snapshot.refs.items():
        if name.startswith("jobs/") and name.removeprefix("jobs/") not in retired:
            remaining.add(_job_request(snapshot.store, value))
    for key, record in imports.items():
        if not key.startswith("studio-train-plan:"):
            continue
        (target,) = record.targets  # type: ignore[attr-defined]
        listed = set(strict_json_loads(snapshot.store.get_object(target.object)).get("requests", {}).values())
        if listed & requests and not listed & remaining:
            yield key


# Releasing kept outputs


def plan_release(
    store: ImmutableArtifactBlobProvider,
    selection: Selection,
    *,
    observations: tuple[RootObservation, ...] = (),
    observation_errors: tuple[str, ...] = (),
    live_reads: Mapping[str, str] | None = None,
) -> Planned:
    """Plan the release of the kept output of each current result of ``selection.releases``, without the Store lock.

    Each result's receipt is superseded by the same result not kept; the plan removes the output's objects that no
    root holds once it is, as the walk of the Store with the superseding receipts in place finds. ``live_reads`` names,
    by request, a live job that reads that request's output from the Store; its release is refused."""
    with inspect_without_recording():
        snapshot = read_snapshot(store)
        refusals = [Refusal("Store", error) for error in snapshot.errors]
        refusals.extend(Refusal("project", error) for error in observation_errors)
        if RETIRING_REF in snapshot.refs:
            refusals.append(Refusal(f"refs/{RETIRING_REF}", "an earlier retirement is unfinished"))
        walker = _Walker(snapshot)
        index = snapshot.index
        releases: list[Release] = []
        staged: dict[str, bytes] = {}
        for request, label in (selection.releases or {}).items():
            if (reader := (live_reads or {}).get(request)) is not None:
                refusals.append(Refusal(request, f"{reader} is running and reads this output from the Store"))
                continue
            try:
                release, raw = _release(snapshot, walker, index, request, label)
            except ValueError as error:
                refusals.append(Refusal(request, str(error)))
                continue
            releases.append(release)
            staged[release.released.sha256] = raw

        after = _released_snapshot(snapshot, releases)
        released = _Walker(after, staged)
        refused: list[Refusal] = []
        kept = _walk_remaining(
            _remaining_roots(
                after, released, retired=frozenset(), owned_refs=set(), owned_manifests=set(),
                skipped_retention=set(), observations=observations,
            ),
            released, frozenset(), refused, {},
        )
        refusals.extend(refused)
        objects, shared = [], []
        for digest, ref in sorted({ref.sha256: ref for release in releases for ref in release.output}.items()):
            if not store.object_path(ref).exists():
                continue
            (shared if digest in kept else objects).append(ref)
        plan = RetirementPlan(
            releases=tuple(releases), objects=tuple(objects),
            damage=tuple(ref.sha256 for ref in objects if read_damage(store, ref.sha256) is not None),
            shared=tuple(shared),
        )
    return Planned(plan, selection, snapshot, tuple(refusals), frozenset(kept))


def _release(
    snapshot: StoreSnapshot, walker: _Walker, index: SuccessIndex, request: str, label: str | None,
) -> tuple[Release, bytes]:
    """The release of the current result of ``request``, and the bytes of the receipt it publishes."""
    from feedbax.contracts.effective_success import not_kept_form, releasable
    from feedbax.persistence.array_container import open_array_container
    from feedbax.persistence.receipt_content import success_content_objects

    from feedbax.persistence.effective_success import run_ref_name

    store = snapshot.store
    ref = index.authored.get(request)
    if ref is None and (found := snapshot.refs.get(run_ref_name(request))) is not None:
        (root, *rest) = read_store_closure_ref(found[1]).roots
        if not rest and isinstance(root, ReceiptRoot) and root.product is None:
            ref = root.receipt  # An imported result: its run ref names it, and its attempt's entry its custody.
    receipt = None if ref is None else walker.receipt(ref)
    if ref is None or receipt is None:
        raise ValueError("has no current result in the Store")
    if index.attempts.get(receipt.attempt) != ref:
        raise ValueError("its current result is not its attempt's newest receipt")
    outputs = [product for members in receipt.products.values() for product in members if releasable(product)]
    if not outputs:
        raise ValueError("its result keeps no dataset output")
    descriptors: dict[str, ContentObjectRef] = {}
    output: list[ContentObjectRef] = []
    for product in outputs:
        digest = str(product.descriptor["descriptor_sha256"])  # type: ignore[index]
        (content,) = success_content_objects(store, product)
        try:
            with open_array_container(store.object_path(content), expected_descriptor_sha256=digest) as reader:
                header = reader.descriptor_bytes
        except FileNotFoundError:
            raise ValueError("its output is not in the Store") from None
        descriptors[digest] = ContentObjectRef((sha256(header).hexdigest(), len(header)))
        output.append(content)
    released = receipt.model_copy(update={
        "products": not_kept_form(receipt.products, descriptors), "supersedes": ref,
    })
    raw = canonical_json_v2_bytes(released.model_dump(mode="json"))
    released_ref = ContentObjectRef((sha256(raw).hexdigest(), len(raw)))
    entries = [IndexEntry(field="attempts", key=receipt.attempt, before=_ref(ref), after=_ref(released_ref))]
    entries.extend(
        IndexEntry(field="authored", key=key, before=_ref(ref), after=_ref(released_ref))
        for key, value in index.authored.items() if value == ref
    )
    entries.extend(
        IndexEntry(field="effective", key=key, before=_ref(ref), after=_ref(released_ref))
        for key, value in index.effective.items() if value == ref
    )
    refs = []
    if (found := snapshot.refs.get(name := run_ref_name(request))) is not None:
        if read_store_closure_ref(found[1]) == StoreClosureRef(roots=(ReceiptRoot(receipt=ref),)):
            refs.append(RefEntry(
                name=name, before=found[1],
                after=StoreClosureRef(roots=(ReceiptRoot(receipt=released_ref),)).model_dump(mode="json"),
            ))
    return Release(
        attempt=receipt.attempt, request=request, label=label, kept=ref, released=released_ref,
        descriptors=tuple(descriptors.values()), output=tuple(output), index=tuple(entries), refs=tuple(refs),
    ), raw


def _released_snapshot(snapshot: StoreSnapshot, releases: Iterable[Release]) -> StoreSnapshot:
    """``snapshot`` with each release's index entries and refs as the release leaves them."""
    value = snapshot.refs[INDEX_REF][1] if INDEX_REF in snapshot.refs else SuccessIndex().model_dump(mode="json")
    tables = {key: dict(value.get(key, {})) for key in ("attempts", "authored", "effective")}
    refs = dict(snapshot.refs)
    for release in releases:
        for entry in release.index:
            tables[entry.field][entry.key] = entry.after
        for ref in release.refs:
            assert ref.after is not None
            refs[ref.name] = (canonical_json_v2_bytes(ref.after), ref.after)
    index = SuccessIndex.model_validate({**value, **tables}).model_dump(mode="json")
    refs[INDEX_REF] = (canonical_json_v2_bytes(index), index)
    return StoreSnapshot(
        snapshot.store, refs, snapshot.manifest_refs, snapshot.retention, snapshot.retention_bytes, snapshot.errors,
    )


def _write_release(store: ImmutableArtifactBlobProvider, walker: _Walker, release: Release, at: datetime) -> Release:
    """Store the release's descriptor objects and its receipt, read again from the Store, and add the receipt's
    supersession time ``at`` to its index entries. Raises when the Store no longer gives the planned receipt."""
    from feedbax.contracts.effective_success import not_kept_form
    from feedbax.persistence.array_container import open_array_container

    receipt = walker.closures.receipt_at(release.kept)
    by_digest = {ref.sha256: ref for ref in release.descriptors}
    for product in (product for members in receipt.products.values() for product in members):
        digest = product.descriptor.get("descriptor_sha256") if isinstance(product.descriptor, dict) else None
        if digest in by_digest:
            content = ContentObjectRef((product.recorded.sha256, product.recorded.size))
            with open_array_container(store.object_path(content), expected_descriptor_sha256=digest) as reader:
                store.store_object(reader.descriptor_bytes, expected=by_digest[digest])
    released = receipt.model_copy(update={"products": not_kept_form(receipt.products, by_digest), "supersedes": release.kept})
    store.store_object(canonical_json_v2_bytes(released.model_dump(mode="json")), expected=release.released)
    when = SuccessIndex(supersession_times={release.released.sha256: at}).model_dump(mode="json")["supersession_times"]
    return release.model_copy(update={"index": (*release.index, IndexEntry(
        field="supersession_times", key=release.released.sha256, before=None, after=when[release.released.sha256],
    ))})


# The commit


def apply_retirement(
    planned: Planned, plan_id: str, *, reason: str | None = None, command: RetirementCommand | None = None,
    source: str,
) -> RetirementRecord:
    """Commit ``planned`` under the Store lock, after walking only the roots that changed since its scan.

    Raises `PlanChanged` when ``plan_id`` is not the plan's, and `RetirementRefused` when a root that appeared since
    the scan uses a retired result. Apply may remove less than the plan listed, never anything else.

    A retired receipt's products not kept have no bytes in the Store; any the Host holds for a retired request are
    the Host's to drop, from ``record.plan.attempts``."""
    if planned.refusals:
        raise RetirementRefused(planned.refusals)
    if planned.plan.id != plan_id:
        raise PlanChanged(planned)
    store = planned.snapshot.store
    plan = planned.plan
    retired = frozenset(planned.selection.attempts)
    with store._exclusive_lock(create=False), inspect_without_recording():
        current = read_snapshot(store)
        kept: set[str] = set()
        if current.fingerprint != planned.snapshot.fingerprint:
            kept = _changed_roots(planned, current, retired)
        objects = tuple(ref for ref in plan.objects if ref.sha256 not in kept)
        left = {ref.sha256 for ref in objects}
        walker = _Walker(current)
        import_roots = tuple(
            key for key in plan.import_roots
            if (record := next((r for r in current.retention.roots if r.root_id == key), None)) is not None
            and walker.targets(RootObservation(key, record.targets)) <= left
        )
        retired_at = datetime.now(UTC)
        committed = plan.model_copy(update={
            "objects": objects, "import_roots": import_roots,
            "damage": tuple(digest for digest in plan.damage if digest in left),
            "releases": tuple(_write_release(store, walker, release, retired_at) for release in plan.releases),
        })
        record = RetirementRecord(
            retired_at=retired_at, source=source, reason=reason, command=command,
            selectors=planned.selection.selectors,
            plan=committed, shared=(*plan.shared, *(ref for ref in plan.objects if ref.sha256 in kept)),
        )
        ref = store.store_object(canonical_json_v2_bytes(record.model_dump(mode="json")))
        value = StoreClosureRef(roots=(ref,)).model_dump(mode="json")
        for name in (f"{RETIRED_REFS}/{ref.sha256}", RETIRING_REF):
            if not store.compare_and_swap_ref(name, expected=None, replacement=value):
                raise RetirementRefused((Refusal(f"refs/{name}", "is already set"),))
        _remove_roots(store, record)
        _remove_files(store, record, record.plan.objects)
        store.compare_and_swap_ref(RETIRING_REF, expected=value, replacement=None)
    return record


def _changed_roots(planned: Planned, current: StoreSnapshot, retired: frozenset[str]) -> set[str]:
    """Walk the roots that are new or changed since the scan; refuse if one uses a retired result."""
    plan = planned.plan
    owned_refs = {entry.name for item in (*plan.attempts, *plan.releases) for entry in item.refs}
    owned_manifests = {file.path for item in plan.attempts for file in item.files} & current.manifest_refs.keys()
    owned_retention = {key for item in plan.attempts for key in item.retention}
    imports = {record.root_id for record in current.retention.roots if record.root_kind == "import"}

    def roots(snapshot: StoreSnapshot, walker: _Walker) -> Iterator[_Root]:
        return _remaining_roots(
            snapshot, walker, retired=retired, owned_refs=owned_refs, owned_manifests=owned_manifests,
            skipped_retention=owned_retention | imports, observations=(),
        )

    walker = _Walker(current)
    before = {(root.subject, root.identity) for root in roots(planned.snapshot, _Walker(planned.snapshot))}
    changed = [root for root in roots(current, walker) if (root.subject, root.identity) not in before]
    refusals: list[Refusal] = []
    kept = _walk_remaining(changed, walker, retired, refusals, planned.labels)
    context = _Context(current, walker, retired, frozenset())
    for item in plan.attempts:
        now = _owned(context, item.attempt)
        if (tuple(now.index), tuple(now.refs)) != (item.index, item.refs):
            refusals.append(Refusal(item.attempt, "its index entries or refs changed since the plan"))
    for release in plan.releases:
        if current.index.attempts.get(release.attempt) != release.kept:
            refusals.append(Refusal(release.request, "its result changed since the plan"))
    if refusals:
        raise RetirementRefused(tuple(refusals))
    return kept


def _remove_roots(store: ImmutableArtifactBlobProvider, record: RetirementRecord) -> None:
    """Make each retired root and index entry absent, or restore what it superseded, and name each released result's
    receipt; safe to repeat."""
    plan = record.plan
    entries = [entry for item in (*plan.attempts, *plan.releases) for entry in item.index]
    if entries:
        value = read_ref_file(store, INDEX_REF, store._ref_path(INDEX_REF))[1]
        updated = {key: dict(value.get(key, {})) for key in ("attempts", "authored", "effective", "supersession_times")}
        for entry in entries:
            table = updated[entry.field]
            if table.get(entry.key) == entry.before:
                if entry.after is None:
                    del table[entry.key]
                else:
                    table[entry.key] = entry.after
        replacement = SuccessIndex.model_validate({**value, **updated}).model_dump(mode="json")
        if replacement != value and not store.compare_and_swap_ref(INDEX_REF, expected=value, replacement=replacement):
            raise RetirementRefused((Refusal(f"refs/{INDEX_REF}", "moved during the commit"),))
    for item in (*plan.attempts, *plan.releases):
        for entry in item.refs:
            store.compare_and_swap_ref(entry.name, expected=entry.before, replacement=entry.after)
            _prune(store.root / "refs", store._ref_path(entry.name).parent)
    removed = {key for item in plan.attempts for key in item.retention} | set(plan.import_roots)
    if removed:
        index = _read_index(store)
        updated = index.model_copy(update={
            "roots": tuple(r for r in index.roots if r.root_id not in removed),
            "holds": tuple(r for r in index.holds if r.hold_id not in removed),
            "leases": tuple(r for r in index.leases if r.lease_id not in removed),
        })
        if updated != index:
            _write_index(store, updated.model_copy(update={"generation": index.generation + 1}))
    rows = [row for item in plan.attempts for row in item.manifest_rows]
    database = store.root / "index" / "feedbax.sqlite"
    if rows and database.exists():
        from feedbax.persistence.manifest_index import connect_index

        connection = connect_index(database)
        try:
            with connection:
                connection.executemany("DELETE FROM manifests WHERE id = ?", [(row,) for row in rows])
        finally:
            connection.close()


def _prune(boundary: Path, directory: Path) -> None:
    """Remove ``directory`` and its parents up to ``boundary`` while they are empty."""
    while directory != boundary and directory.is_relative_to(boundary):
        try:
            directory.rmdir()
        except OSError:
            return
        sync_directory(directory.parent)
        directory = directory.parent


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _remove_files(
    store: ImmutableArtifactBlobProvider, record: RetirementRecord, objects: tuple[ContentObjectRef, ...],
) -> None:
    root = store.root
    parents: set[Path] = set()
    for item in record.plan.attempts:
        for file in item.files:
            path = root / file.path
            _unlink(path)
            parents.add(path.parent)
    for ref in objects:
        path = store.object_path(ref)
        _unlink(path)
        parents.add(path.parent)
    for digest in record.plan.damage:
        clear_damage(store, digest)
    for parent in sorted(parents, key=lambda path: len(path.parts), reverse=True):
        if parent.exists():
            sync_directory(parent)
    for item in record.plan.attempts:
        for file in item.files:
            if file.path.startswith("checkpoints/"):
                _prune(root / "checkpoints", (root / file.path).parent)


# Listing


def _entry(kind: str, path: str, size: int | None, **detail: JsonValue) -> dict[str, JsonValue]:
    return {"kind": kind, "path": path, "size": size, **detail}


def _object(ref: ContentObjectRef) -> dict[str, JsonValue]:
    return _entry("object", content_object_relative_path(ref.sha256).as_posix(), ref.size_bytes)


def plan_listing(store: ImmutableArtifactBlobProvider, plan: RetirementPlan, shared: tuple[ContentObjectRef, ...]) -> dict:
    """Every Store-relative path the plan removes or changes, with its size and kind, and the shared objects it keeps.

    An index entry, a retention record and a manifest row are parts of one file; their path names the file and the
    part after ``#``, and they have no size of their own. A ref that falls back to a remaining result is listed with
    ``restores``. Objects and damage records belong to the set, since several of its attempts can reach one."""

    def attempt(item: AttemptRetirement) -> dict[str, JsonValue]:
        entries = [
            _entry("index entry", f"refs/{INDEX_REF}#{entry.field}/{entry.key}", None, restores=entry.after is not None)
            for entry in item.index
        ]
        entries += [
            _entry("ref", f"refs/{entry.name}", len(_encode_store_document(entry.before)), restores=entry.after is not None)
            for entry in item.refs
        ]
        entries += [_entry("file", file.path, file.size) for file in item.files]
        entries += [_entry("retention record", f"retention/index.json#{key}", None) for key in item.retention]
        entries += [_entry("manifest row", f"index/feedbax.sqlite#manifests/{row}", None) for row in item.manifest_rows]
        return {"attempt": item.attempt, "request": item.request, "scanned": item.scanned, "removes": entries}

    def damage(digest: str) -> dict[str, JsonValue]:
        relative = Path("integrity", *content_object_relative_path(digest).parts[2:])
        try:
            size: int | None = (store.root / relative).lstat().st_size
        except FileNotFoundError:
            size = None
        return _entry("damage record", relative.as_posix(), size)

    removed = {ref.sha256 for ref in plan.objects}

    def release(item: Release) -> dict[str, JsonValue]:
        return {
            "attempt": item.attempt, "request": item.request, "label": item.label,
            "size": sum(ref.size_bytes for ref in item.output if ref.sha256 in removed),
            "supersedes": item.kept.sha256, "receipt": item.released.sha256,
        }

    attempts = [attempt(item) for item in plan.attempts]
    removes = [
        *(_object(ref) for ref in plan.objects),
        *(_entry("retention record", f"retention/index.json#{key}", None) for key in plan.import_roots),
        *(damage(digest) for digest in plan.damage),
    ]
    every = [*removes, *(entry for item in attempts for entry in item["removes"])]
    totals: dict[str, dict[str, int]] = {}
    for entry in every:
        total = totals.setdefault(entry["kind"], {"count": 0, "bytes": 0})
        total["count"] += 1
        total["bytes"] += entry["size"] or 0
    return {
        "plan": plan.id,
        "totals": totals,
        "attempts": attempts,
        **({"releases": [release(item) for item in plan.releases]} if plan.releases else {}),
        "removes": removes,
        "keeps": [_object(ref) for ref in shared],
    }


# Records


def _records(store: ImmutableArtifactBlobProvider) -> Iterator[tuple[str, RetirementRecord]]:
    directory = store.root / "refs" / RETIRED_REFS
    try:
        names = sorted(os.listdir(directory))
    except FileNotFoundError:
        return
    for name in names:
        if name.startswith("."):
            continue
        value = read_ref_file(store, f"{RETIRED_REFS}/{name}", directory / name)[1]
        (ref,) = read_store_closure_ref(value).roots
        assert isinstance(ref, ContentObjectRef)
        yield name, RetirementRecord.model_validate(strict_json_loads(store.get_object(ref)))


def retirement_records(store: ImmutableArtifactBlobProvider) -> tuple[tuple[str, RetirementRecord], ...]:
    """Every retirement of the Store, by record digest, oldest first."""
    return tuple(sorted(_records(store), key=lambda item: item[1].retired_at))


def retired_attempts(store: ImmutableArtifactBlobProvider) -> frozenset[str]:
    return frozenset(item.attempt for _, record in _records(store) for item in record.plan.attempts)


def retirement_of(store: ImmutableArtifactBlobProvider, attempt: str) -> RetirementRecord | None:
    """The record of the retirement that removed ``attempt``, if one did."""
    return next(
        (record for _, record in _records(store) if any(item.attempt == attempt for item in record.plan.attempts)),
        None,
    )


def unfinished_retirement(store: ImmutableArtifactBlobProvider) -> RetirementRecord | None:
    path = store._ref_path(RETIRING_REF)
    if not os.path.lexists(path):
        return None
    (ref,) = read_store_closure_ref(read_ref_file(store, RETIRING_REF, path)[1]).roots
    assert isinstance(ref, ContentObjectRef)
    return RetirementRecord.model_validate(strict_json_loads(store.get_object(ref)))


def finish_retirement(
    store: ImmutableArtifactBlobProvider, *, observations: tuple[RootObservation, ...] = (),
) -> RetirementRecord | None:
    """Finish a retirement whose commit was interrupted, from its record. Every step makes something absent, so
    repeating one is safe; an object that a root now reaches is kept."""
    with store._exclusive_lock(create=False), inspect_without_recording():
        record = unfinished_retirement(store)
        if record is None:
            return None
        value = read_ref_file(store, RETIRING_REF, store._ref_path(RETIRING_REF))[1]
        _remove_roots(store, record)
        snapshot = read_snapshot(store)
        walker = _Walker(snapshot)
        retired = frozenset(item.attempt for item in record.plan.attempts)
        refusals: list[Refusal] = []
        kept = _walk_remaining(
            _remaining_roots(
                snapshot, walker, retired=retired, owned_refs=set(),
                owned_manifests={file.path for item in record.plan.attempts for file in item.files}
                & snapshot.manifest_refs.keys(),
                skipped_retention=set(), observations=observations,
            ),
            walker, retired, refusals, {},
        )
        if any("cannot be walked" in refusal.detail for refusal in refusals):
            raise RetirementRefused(tuple(refusals))
        _remove_files(store, record, tuple(ref for ref in record.plan.objects if ref.sha256 not in kept))
        store.compare_and_swap_ref(RETIRING_REF, expected=value, replacement=None)
        return record


def no_committed_receipt(store: ImmutableArtifactBlobProvider, attempt: str) -> str:
    """Why ``attempt`` has no committed receipt, naming the retirement that removed it if one did."""
    record = retirement_of(store, attempt)
    if record is None:
        return f"No committed receipt for attempt {attempt!r}"
    return (
        f"No committed receipt for attempt {attempt!r}: it was retired on {record.retired_at.isoformat()} "
        f"({record.why})"
    )
