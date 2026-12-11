"""Measure an immutable Store from a read-only snapshot of its known roots."""

from collections import Counter
from collections.abc import Callable, Container, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
import os
from pathlib import Path
import stat

from feedbax.contracts.artifact_custody import (
    CONTENT_MANIFEST_REF_SCHEMA_ID,
    ContentRetentionIndex,
    ContentManifestRef,
    ContentObjectRef,
    ContentRetentionTarget,
    ContentTreeRef,
)
from feedbax.contracts.effective_success import Success, read_attempt_ref
from feedbax.contracts.dataset import DatasetProductRef
from feedbax.contracts.side_run import SIDE_RUN_REFS, SideRunRecord
from feedbax.contracts.store_closure import (
    STORE_CLOSURE_REF_SCHEMA,
    ReceiptRoot,
    StoreClosureRef,
    read_store_closure_ref,
)
from feedbax.contracts.strict_json import strict_json_loads
from feedbax.persistence.artifact_custody import (
    ImmutableArtifactBlobProvider,
    _manifest_reference_key,
    _read_store_document,
)
from feedbax.persistence.committed import ATTEMPT_REFS, Attempts, run_receipt
from feedbax.persistence.content_retention import (
    ContentRetentionError,
    _inventory_stats,
    _read_index,
    _target_objects,
    staging_attempt,
)
from feedbax.persistence.receipt_closure import ReceiptClosure
from feedbax.persistence.receipt_content import ClosureVisitors
from feedbax.persistence.store_damage import inspect_without_recording
from feedbax.persistence.store_snapshot import read_unlocked


FRESH_OBJECT_GRACE_SECONDS = 24 * 60 * 60
DEFAULT_SUPERSEDED_DAYS = 14


def superseded_days(value: object) -> int:
    if value is None or value == "none":
        return 0
    if type(value) is not int or value < 0:
        raise ValueError("settings.keep_superseded must be a nonnegative day count or 'none'")
    return value


@dataclass(frozen=True)
class RootObservation:
    """A typed root from an existing owner, optionally with exact supersession evidence."""

    name: str
    targets: tuple[ContentRetentionTarget, ...]
    superseded_at: datetime | None = None


@dataclass(frozen=True)
class Size:
    objects: int
    bytes: int


@dataclass(frozen=True)
class RootSize:
    name: str
    closure: Size
    shared: Size
    unshared: Size | None


@dataclass(frozen=True)
class Reachability:
    """Logical byte sizes. Fresh bytes count objects protected only by grace."""

    as_of: str
    keep_superseded_days: int
    fresh_grace_seconds: int
    inventory: Size
    retained: Size
    shared: Size
    fresh: Size
    eligible: Size | None
    eligible_digests: tuple[str, ...] | None
    unclassified: Size
    roots: tuple[RootSize, ...]
    gaps: tuple[str, ...]


def object_target(ref: ContentObjectRef) -> ContentRetentionTarget:
    return ContentRetentionTarget(ref_kind="object", object=ref)


def _success_roots(
    closure: ReceiptClosure,
    attempts: Attempts,
    accepted: dict[str, datetime],
    gaps: list[str],
    *,
    include_history: bool = False,
) -> Iterator[RootObservation]:
    """The receipts of committed attempts as roots: with ``include_history`` every attempt's newest receipt and its
    earlier custody receipts, each with its ancestry; otherwise each receipt a committed result supersedes, kept from
    when the result that supersedes it was accepted. A run ref is the root of a current result."""
    visitors = closure.visitors
    receipts: dict[str, tuple[ContentObjectRef, Success]] = {}
    for attempt, newest in attempts.refs.items():
        try:
            if visitors is not None:
                visitors.object(newest)
            ref, receipt = closure.receipt_for_attempt(attempt)
            receipts[ref.sha256] = ref, receipt
            for earlier in closure.earlier_receipts(ref):
                receipts[earlier.sha256] = earlier, closure.receipt_at(earlier)
        except (ValueError, OSError) as error:
            gaps.append(f"successful attempt {attempt}: {error}")

    def targets(ref: ContentObjectRef) -> tuple[ContentRetentionTarget, ...]:
        selection = StoreClosureRef(roots=(ReceiptRoot(receipt=ref),), include_ancestry=True)
        return tuple(object_target(item) for item in closure.walk(selection))

    if include_history:
        for ref, receipt in receipts.values():
            try:
                name = "success" if attempts.attempt_ref(receipt.attempt) == ref else "custody-success"
                yield RootObservation(f"{name}:{receipt.attempt}", targets(ref))
            except (ValueError, OSError) as error:
                gaps.append(f"success {ref.sha256}: {error}")
        return

    superseded: set[tuple[str, bool]] = set()
    """Each superseded receipt, with the relation of the receipt that supersedes it. ``supersedes`` holds two
    relations: a later custody receipt of the same attempt (True), and a later result of the same request from another
    attempt (False). A receipt may be superseded once in each; twice in one is an error."""
    for ref, successor in receipts.values():
        if (previous := successor.supersedes) is None:
            continue
        try:
            found = receipts.get(previous.sha256)
            if found is None or found[0] != previous:
                raise ContentRetentionError(f"committed receipt is unavailable: {previous.sha256}")
            predecessor = found[1]
            if predecessor.request.id != successor.request.id or previous == ref:
                raise ContentRetentionError("supersession differs from the authored request")
            custody = predecessor.attempt == successor.attempt
            if (previous.sha256, custody) in superseded:
                raise ContentRetentionError(
                    "two later custody receipts of its attempt supersede one receipt" if custody
                    else "two later results of its request from other attempts supersede one receipt"
                )
            superseded.add((previous.sha256, custody))
            yield RootObservation(
                f"superseded-success:{predecessor.attempt}", targets(previous), accepted[successor.attempt],
            )
        except (ValueError, OSError) as error:
            gaps.append(f"success {successor.attempt}: {error}")


def _files(directory: Path) -> Iterator[Path]:
    try:
        mode = directory.lstat().st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(mode):
        raise ContentRetentionError(f"expected a directory at {directory}")
    for path in sorted(directory.iterdir()):
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            yield from _files(path)
        else:
            yield path


def ref_files(store: ImmutableArtifactBlobProvider) -> Iterator[tuple[str, Path]]:
    """Every ref of the Store, by name."""
    root = store.root / "refs"
    for path in _files(root):
        yield path.relative_to(root).as_posix(), path


def read_ref_file(store: ImmutableArtifactBlobProvider, name: str, path: Path) -> tuple[bytes, dict]:
    if path != store._ref_path(name) or (record := _read_store_document(path)) is None:
        raise ContentRetentionError("ref changed while being read")
    return record


@dataclass(frozen=True)
class RefNames:
    """What one ref names, whatever the form of its value: a Store closure selection, or the retention targets of an
    older form. An attempt ref names its receipt and holds nothing."""

    selection: StoreClosureRef | None = None
    targets: tuple[ContentRetentionTarget, ...] = ()
    held: bool = True
    accepted: datetime | None = None
    """When an attempt ref's result was first accepted here."""
    array: DatasetProductRef | None = None
    gaps: tuple[str, ...] = ()
    """What a retention report cannot say about this ref's form."""


def ref_names(name: str, value: dict) -> RefNames:
    """What the ref ``name`` with ``value`` names; raises when its value has no known form. A run ref holds its
    result with its ancestry, unless an import wrote it, which holds the selection it imported."""
    if name.startswith(f"{ATTEMPT_REFS}/"):
        attempt = read_attempt_ref(value)
        return RefNames(StoreClosureRef(roots=(ReceiptRoot(receipt=attempt.receipt),)), held=False, accepted=attempt.accepted)
    if value.get("schema_version") == STORE_CLOSURE_REF_SCHEMA:
        selection = read_store_closure_ref(value)
        if name.startswith("runs/") and not selection.imported:
            selection = selection.model_copy(update={"include_ancestry": True})
        return RefNames(selection)
    gaps = [f"ref {name}: plan or result root contract is unavailable"] if name == "plan" or name.startswith("runs/") else []
    if value.keys() == {"content", "descriptor_sha256"}:
        dataset = DatasetProductRef.model_validate(value)
        return RefNames(targets=(object_target(dataset.object_ref),), array=dataset, gaps=tuple(gaps))
    if value.keys() == {"descriptor"}:
        target = ContentRetentionTarget(ref_kind="tree", tree=ContentTreeRef.model_validate(value))
    elif value.get("schema_id") == CONTENT_MANIFEST_REF_SCHEMA_ID:
        target = ContentRetentionTarget(ref_kind="manifest", manifest=ContentManifestRef.model_validate(value))
        gaps.append(f"ref {name}: typed receipt closure and supersession are unavailable")
    else:
        raise ContentRetentionError("no known typed root contract")
    return RefNames(targets=(target,), gaps=tuple(gaps))


def ref_root(
    store: ImmutableArtifactBlobProvider,
    closures: ReceiptClosure,
    name: str,
    value: dict,
    *,
    retention_gaps: list[str],
    visitors: ClosureVisitors | None = None,
) -> RootObservation:
    """The root one ref names, as `ref_names` says; raises when it cannot be walked."""
    names = ref_names(name, value)
    retention_gaps.extend(names.gaps)
    if names.array is not None and visitors is not None:
        visitors.array(names.array.object_ref, names.array.descriptor_sha256)
    if not names.held:
        return RootObservation(f"ref:{name}", ())
    if names.selection is not None:
        return RootObservation(f"ref:{name}", tuple(object_target(item) for item in closures.walk(names.selection)))
    return RootObservation(f"ref:{name}", names.targets)


def _side_run_root(
    store: ImmutableArtifactBlobProvider, closures: ReceiptClosure, name: str, value: dict, runs: dict[str, dict],
) -> RootObservation:
    """A side run keeps its record and the current result of its request."""
    (record,) = read_store_closure_ref(value).roots
    if not isinstance(record, ContentObjectRef):
        raise ContentRetentionError("a side run's ref names its record object")
    targets = [object_target(record)]
    request = SideRunRecord.model_validate_json(store.get_object(record)).request_id
    run = runs.get(request)
    if run is not None and not (selection := read_store_closure_ref(run)).imported:
        selection = StoreClosureRef(roots=(ReceiptRoot(receipt=run_receipt(selection).receipt),), include_ancestry=True)
        targets.extend(object_target(item) for item in closures.walk(selection))
    return RootObservation(f"side_run:{name.removeprefix(f'{SIDE_RUN_REFS}/')}", tuple(targets))


def manifest_ref_files(store: ImmutableArtifactBlobProvider) -> Iterator[Path]:
    """Every manifest ref of the Store."""
    yield from _files(store.root / "references" / "manifests" / "sha256")


def read_manifest_ref(store: ImmutableArtifactBlobProvider, path: Path) -> tuple[bytes, ContentManifestRef]:
    if path != store._manifest_reference_path(path.name) or len(path.name) != 64:
        raise ContentRetentionError("unexpected manifest ref path")
    raw = store._read_manifest_reference(path.name, required=True)
    assert raw is not None
    ref = ContentManifestRef.model_validate(strict_json_loads(raw))
    if _manifest_reference_key(ref.kind, ref.id) != path.name:
        raise ContentRetentionError("manifest ref does not match its canonical identity")
    return raw, ref


def manifest_root(ref: ContentManifestRef) -> RootObservation:
    return RootObservation(
        f"manifest:{ref.kind}/{ref.id}", (ContentRetentionTarget(ref_kind="manifest", manifest=ref),),
    )


def _misplaced(closures: ReceiptClosure, name: str, value: dict) -> str | None:
    """Why a run ref names a receipt of another request, if it does. An attempt ref that names a receipt of another
    attempt is reported when its attempt's receipts are read."""
    request = name.rsplit("/", 1)[1]
    try:
        selection = read_store_closure_ref(value)
        if selection.imported or closures.receipt_at(run_receipt(selection).receipt).request.id == request:
            return None
    except (ValueError, OSError):
        return None  # Reported when the ref is walked.
    return f"successful authored ref {request}: authored ref points to a different request"


def _store_refs(
    store: ImmutableArtifactBlobProvider,
    gaps: list[str],
    *,
    retention_gaps: list[str],
    include_history: bool = False,
    visitors: ClosureVisitors | None = None,
) -> Iterator[RootObservation]:
    """Every ref's root, then the committed attempts' receipts as `_success_roots` gives them. Attempt refs are read
    in the same listing."""
    committed: dict[str, ContentObjectRef] = {}
    accepted: dict[str, datetime] = {}
    custody = Attempts(committed)
    closures = ReceiptClosure(store, visitors=visitors, custody=custody)
    runs: dict[str, dict] = {}
    side_runs: dict[str, dict] = {}
    checked: list[tuple[str, dict]] = []
    for name, path in ref_files(store):
        try:
            value = read_ref_file(store, name, path)[1]
            if name.startswith(f"{SIDE_RUN_REFS}/"):
                side_runs[name] = value
                continue
            if name.startswith(f"{ATTEMPT_REFS}/"):
                attempt = read_attempt_ref(value)
                committed[name.removeprefix(f"{ATTEMPT_REFS}/")] = attempt.receipt
                accepted[name.removeprefix(f"{ATTEMPT_REFS}/")] = attempt.accepted
            elif name.startswith("runs/"):
                runs[name.rsplit("/", 1)[1]] = value
            checked.append((name, value))
        except (ValueError, OSError) as error:
            gaps.append(f"ref {name}: {error}")
    snapshot = closures.committed(custody)
    for name, value in checked:
        if name.startswith("runs/") and (gap := _misplaced(snapshot, name, value)) is not None:
            gaps.append(gap)
        if name.startswith(f"{ATTEMPT_REFS}/"):
            continue
        try:
            yield ref_root(store, closures, name, value, retention_gaps=retention_gaps, visitors=visitors)
        except (ValueError, OSError) as error:
            gaps.append(f"ref {name}: {error}")
    for name, value in side_runs.items():
        try:
            yield _side_run_root(store, closures, name, value, runs)
        except (ValueError, OSError) as error:
            gaps.append(f"ref {name}: {error}")
    yield from _success_roots(snapshot, custody, accepted, gaps, include_history=include_history)

    for path in manifest_ref_files(store):
        name = path.relative_to(store.root).as_posix()
        try:
            ref = read_manifest_ref(store, path)[1]
            yield manifest_root(ref)
            retention_gaps.append(f"manifest {ref.kind}/{ref.id}: legacy receipt closure is unavailable")
        except (ValueError, OSError) as error:
            gaps.append(f"{name}: {error}")


def retention_roots(
    index: ContentRetentionIndex,
    now: datetime,
    *,
    retention_gaps: list[str],
    committed: Container[str],
) -> Iterator[tuple[str, RootObservation]]:
    """The records of a retention index that protect objects, each with its record id. A staging root whose attempt
    is in ``committed`` (has a committed receipt) protects nothing: the receipt holds what it held."""
    for record in index.roots:
        if not record.released and staging_attempt(record.root_id) not in committed:
            if record.nonterminal or record.restartable or record.root_kind == "migration":
                retention_gaps.append(f"legacy root {record.root_id} is still open")
            yield record.root_id, RootObservation(f"legacy-root:{record.root_id}", record.targets)
    for record in index.holds:
        if not record.released:
            yield record.hold_id, RootObservation(f"legacy-hold:{record.hold_id}", record.targets)
    for record in index.leases:
        if not record.released and (
            record.expiry_disposition != "release" or record.expires_at > now
        ):
            if record.expires_at <= now:
                retention_gaps.append(f"legacy lease {record.lease_id} expired without release")
            yield record.lease_id, RootObservation(f"legacy-lease:{record.lease_id}", record.targets)


def _legacy_roots(
    store: ImmutableArtifactBlobProvider,
    now: datetime,
    *,
    retention_gaps: list[str],
) -> Iterator[RootObservation]:
    try:
        committed = frozenset(os.listdir(store.root / "refs" / ATTEMPT_REFS))
    except FileNotFoundError:
        committed = frozenset()
    for _, root in retention_roots(_read_index(store), now, retention_gaps=retention_gaps, committed=committed):
        yield root


def store_roots(
    store: ImmutableArtifactBlobProvider,
    now: datetime,
    errors: list[str],
    *,
    retention_gaps: list[str],
    include_history: bool = False,
    visitors: ClosureVisitors | None = None,
) -> Iterator[RootObservation]:
    """Observe stored root authorities. Without the Store lock, the caller reads again under it if a retirement ran."""
    if os.path.lexists(store.root / "jobs"):
        errors.append("Store jobs namespace has no supported root contract")
    readers: tuple[Callable[[], Iterator[RootObservation]], ...] = (
        lambda: _store_refs(
            store, errors, retention_gaps=retention_gaps, include_history=include_history, visitors=visitors,
        ),
        lambda: _legacy_roots(store, now, retention_gaps=retention_gaps),
    )
    for read in readers:
        try:
            yield from read()
        except (ValueError, OSError) as error:
            errors.append(str(error))


def measure_store(
    store: ImmutableArtifactBlobProvider,
    *,
    now: datetime,
    keep_superseded_days: int,
    observations: tuple[RootObservation, ...] = (),
    gaps: tuple[str, ...] = (),
) -> Reachability:
    """Count immutable object sizes. Eligibility requires complete root evidence."""
    if now.utcoffset() is None:
        raise ValueError("the observation time must be timezone-aware")
    now = now.astimezone(UTC)
    window = superseded_days(keep_superseded_days) * FRESH_OBJECT_GRACE_SECONDS

    def measure() -> Reachability:
        incomplete = list(gaps)
        named: dict[str, dict[str, ContentObjectRef]] = {}
        for root in (*store_roots(store, now, incomplete, retention_gaps=incomplete), *observations):
            _name(store, named, root, now, window, incomplete)
        # Listed after the roots are read: a publish writes its objects before the ref that names them.
        inventory, errors = _inventory_stats(store)
        incomplete.extend(errors)
        closures: dict[str, set[str]] = {}
        for name, refs in named.items():
            closure = closures.setdefault(name, set())
            for digest, ref in refs.items():
                info = inventory.get(digest)
                if info is None or info.st_size != ref.size_bytes:
                    incomplete.append(f"{name}: missing object or size mismatch: {digest}")
                else:
                    closure.add(digest)

        owners = Counter(digest for closure in closures.values() for digest in closure)
        retained = set(owners)
        shared = {digest for digest, count in owners.items() if count > 1}
        other = inventory.keys() - retained
        grace_cutoff = now.timestamp() - FRESH_OBJECT_GRACE_SECONDS
        fresh = {digest for digest in other if inventory[digest].st_mtime > grace_cutoff}
        possible = other - fresh

        def size(digests) -> Size:
            return Size(len(digests), sum(inventory[digest].st_size for digest in digests))

        return Reachability(
            now.isoformat(),
            keep_superseded_days,
            FRESH_OBJECT_GRACE_SECONDS,
            size(inventory),
            size(retained),
            size(shared),
            size(fresh),
            None if incomplete else size(possible),
            None if incomplete else tuple(sorted(possible)),
            size(possible if incomplete else ()),
            tuple(
                RootSize(
                    name,
                    size(closure),
                    size(closure & shared),
                    None if incomplete else size(closure - shared),
                )
                for name, closure in sorted(closures.items())
            ),
            tuple(sorted(set(incomplete))),
        )

    with inspect_without_recording():
        return read_unlocked(store, measure, lambda measured: measured)


def _name(
    store: ImmutableArtifactBlobProvider,
    named: dict[str, dict[str, ContentObjectRef]],
    root: RootObservation,
    now: datetime,
    window: int,
    gaps: list[str],
) -> None:
    if root.superseded_at is not None:
        if root.superseded_at.utcoffset() is None:
            gaps.append(f"{root.name}: supersession time lacks a timezone")
        elif not window or (now - root.superseded_at).total_seconds() >= window:
            return
    refs = named.setdefault(root.name, {})
    for target in root.targets:
        try:
            for ref in _target_objects(store, target):
                refs[ref.sha256] = ref
        except (ValueError, OSError) as error:
            gaps.append(f"{root.name}: {error}")
