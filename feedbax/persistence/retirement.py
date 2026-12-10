"""Retire chosen attempts from a Store: what only they own leaves it whole, with a record of what and why.

A retirement names a set of attempts, or releases the kept output of results whose nodes are now marked not kept: each
such result's newest receipt is superseded by the same result not kept, and the output's objects that nothing else
holds leave the Store. `OWNERSHIP` declares, per namespace, how to find what an attempt owns; a new attempt-keyed
namespace adds a row there. The plan is computed without the Store lock, and reads what the selection names; whether
anything else holds an object is a lookup by digest in the summaries of receipts (`receipt_summaries`) and in the few
roots that name objects directly. `apply_retirement` computes the plan
again under the Store lock and commits it only if it is the plan that was reviewed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cached_property
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
from stat import S_ISDIR
from typing import Literal

from pydantic import AwareDatetime, Field, JsonValue, ValidationError, model_validator

from feedbax.contracts.artifact_custody import (
    ContentObjectRef, ContentRetentionIndex, ContentRetentionTarget, ContentRootRecord,
)
from feedbax.contracts.base import StrictModel
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.code_validity import CheckpointEvidenceRoot
from feedbax.contracts.jobs import StudioSubmissionActor
from feedbax.contracts.request_refs import Sha256
from feedbax.contracts.effective_success import INDEX_REF, Success, SuccessIndex, decode_success_index
from feedbax.contracts.manifest import canonical_manifest_path, training_run_manifest_id
from feedbax.contracts.side_run import SIDE_RUN_REFS, SideRunRecord
from feedbax.contracts.store_closure import (
    STORE_CLOSURE_REF_SCHEMA, ReceiptRoot, StoreClosureRef, read_store_closure_ref,
)
from feedbax.contracts.strict_json import StrictJsonError, strict_json_loads
from feedbax import phases
from feedbax.persistence._store_metadata import sync_directory
from feedbax.persistence.artifact_custody import (
    ImmutableArtifactBlobProvider, _encode_store_document, content_object_relative_path,
)
from feedbax.persistence.content_retention import _read_index, _target_objects, _write_index
from feedbax.persistence.evidence import execution_evidence_objects
from feedbax.persistence.reachability import (
    RootObservation,
    _files,
    manifest_root,
    read_manifest_ref,
    read_ref_file,
    ref_root,
    retention_roots,
)
from feedbax.persistence.receipt_closure import ReceiptClosure
from feedbax.persistence.receipt_summaries import ReceiptSummaries, ReceiptSummary, RefSummary
from feedbax.persistence.store_damage import clear_damage, inspect_without_recording, read_damage
from feedbax.persistence.store_snapshot import RETIRED_REFS, RETIRING_REF


RECORD_SCHEMA = "feedbax.store.retirement.v1"
_MANIFEST_KINDS = ("TrainingRunManifest", "EvaluationRunManifest")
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
    store: ImmutableArtifactBlobProvider
    refusals: tuple[Refusal, ...]
    labels: Mapping[str, str]
    """The step and node of each attempt the Host knows, as Studio showed them, by attempt."""
    again: Callable[[], Planned] = field(repr=False, compare=False)
    """The plan computed again from the same selection and observations, against the Store as it is then."""


# The Store's root authorities, each read when a plan asks for it


_ATTEMPT_FAMILIES = ("jobs", "checkpoints", "execution")
"""The families of refs an attempt writes. Every plan checks them, through summaries kept by name and file identity."""
_NAMED_FAMILIES = frozenset(("proof", "runs", "jobs", "checkpoints", "execution", "held", RETIRED_REFS, RETIRING_REF))
"""Ref families whose names follow from an attempt or a request: a plan reads only those of its selection, apart from
the attempt families' summaries. Every other ref is read by every plan."""


class _Roots:
    """The Store's root authorities as one plan reads them, without the lock: the proof index, the retention index and
    each ref by name, each read once when first asked for, and the summaries of receipts."""

    def __init__(self, store: ImmutableArtifactBlobProvider, summaries: ReceiptSummaries) -> None:
        self.store = store
        self.summaries = summaries
        self.closures = ReceiptClosure(store)
        self.errors: list[str] = []
        self._refs: dict[str, dict | None] = {}
        self.attempt_ref_names: frozenset[str] = frozenset()
        """The job, checkpoint and execution refs on disk, once ``attempt_refs`` has run."""

    def ref(self, name: str) -> dict | None:
        if name not in self._refs:
            path = self.store._ref_path(name)
            value = None
            if os.path.lexists(path):
                try:
                    value = read_ref_file(self.store, name, path)[1]
                except (ValueError, OSError) as error:
                    self.errors.append(f"ref {name}: {error}")
            self._refs[name] = value
        return self._refs[name]

    def names(self, directory: str) -> list[str]:
        """The names of the refs under ``directory``, listed without reading them."""
        root = self.store.root / "refs"
        return [path.relative_to(root).as_posix() for path in _files(root / directory)]

    def unnamed(self) -> list[str]:
        """Every ref outside the families named by an attempt or a request."""
        try:
            entries = sorted(os.listdir(self.store.root / "refs"))
        except FileNotFoundError:
            return []
        found = []
        for entry in entries:
            if entry.startswith(".") or entry in _NAMED_FAMILIES:
                continue
            found.extend(self.names(entry) if (self.store.root / "refs" / entry).is_dir() else [entry])
        return found

    @cached_property
    def attempt_refs(self) -> str:
        """Bring the summaries of the Store's job, checkpoint and execution refs up to date, reading only refs whose
        file is new or replaced; the key the summaries keep them under."""
        key = str(self.store.root)
        on_disk: dict[str, str] = {}
        for family in _ATTEMPT_FAMILIES:
            _ref_identities(self.store.root / "refs" / family, family, on_disk)
        known = self.summaries.ref_signatures(key)
        made = []
        for name in sorted(name for name, signature in on_disk.items() if known.get(name) != signature):
            phases.count("attempt refs read")
            value = self.ref(name)
            if value is None:
                continue
            try:
                objects, receipts = _ref_parts(self, name, value)
                made.append(RefSummary(name, on_disk[name], objects, receipts))
            except (ValueError, OSError) as error:
                made.append(RefSummary(name, on_disk[name], error=str(error)))
        self.summaries.keep_refs(key, made, known.keys() - on_disk.keys())
        self.attempt_ref_names = frozenset(on_disk)
        return key

    @cached_property
    def index_value(self) -> dict:
        return self.ref(INDEX_REF) or SuccessIndex().model_dump(mode="json")

    @cached_property
    def index(self) -> SuccessIndex:
        return decode_success_index(self.ref(INDEX_REF))

    @cached_property
    def committed(self) -> ReceiptClosure:
        return self.closures.committed(self.index)

    @cached_property
    def retention(self) -> ContentRetentionIndex:
        return _read_index(self.store)

    def summary(self, ref: ContentObjectRef) -> ReceiptSummary:
        return self.summaries.get(self.closures, ref)

    def targets(self, targets: Iterable[ContentRetentionTarget]) -> set[str]:
        found = set()
        for target in targets:
            if target.ref_kind == "tree":
                assert target.tree is not None
                found.update(ref.sha256 for ref in self.summaries.tree(self.store, target.tree))
            else:
                found.update(ref.sha256 for ref in _target_objects(self.store, target))
        return found


class _Holds:
    """What roots other than the committed results hold, for one plan. ``after`` gives the products of attempts the
    plan gives a new newest receipt, in its form."""

    def __init__(self, roots: _Roots, after: Mapping[str, frozenset[str]]) -> None:
        self.roots = roots
        self.after = after
        self._receipts: dict[str, frozenset[str]] = {}

    def receipt(self, ref: ContentObjectRef) -> frozenset[str]:
        """What a root naming the receipt at ``ref`` holds: the receipt and what its custody holds, its attempt's
        products in their newest form, and what its producers' receipts hold."""
        if (found := self._receipts.get(ref.sha256)) is not None:
            return found
        summary = self.roots.summary(ref)
        held = {ref.sha256, *(item.sha256 for item in (*summary.own, *summary.inputs))}
        if not summary.scanned:
            assert summary.attempt is not None
            newest = self.roots.index.attempts.get(summary.attempt)
            if summary.attempt in self.after:
                held |= self.after[summary.attempt]
            elif newest is None or newest == ref:
                held.update(item.sha256 for item in summary.products)
            else:
                held.update(item.sha256 for item in self.roots.summary(newest).products)
            for producer in summary.producers:
                held |= self.receipt(producer)
        found = self._receipts[ref.sha256] = frozenset(held)
        return found

    def ref(self, name: str, value: dict) -> frozenset[str]:
        """What the ref ``name`` holds; raises when it cannot be walked."""
        objects, receipts = _ref_parts(self.roots, name, value)
        return frozenset(objects.union(*(self.receipt(receipt) for receipt in receipts)))

    def side_run(self, value: dict) -> frozenset[str]:
        """A side run keeps its record and the current result of its request."""
        (record,) = read_store_closure_ref(value).roots
        if not isinstance(record, ContentObjectRef):
            raise ValueError("a side run's ref names its record object")
        request = SideRunRecord.model_validate_json(self.roots.store.get_object(record)).request_id
        held = {record.sha256}
        if (current := self.roots.index.authored.get(request)) is not None:
            held |= self.receipt(current)
        return frozenset(held)


def _ref_identities(directory: Path, prefix: str, found: dict[str, str]) -> None:
    """Add each ref file under ``directory`` to ``found``, by name, with its identity on disk (inode, size and
    modification time): one stat of each entry."""
    try:
        entries = list(os.scandir(directory))
    except (FileNotFoundError, NotADirectoryError):
        return
    for entry in entries:
        if entry.name.startswith("."):
            continue
        try:
            stat = entry.stat(follow_symlinks=False)
        except FileNotFoundError:
            continue
        name = f"{prefix}/{entry.name}"
        if S_ISDIR(stat.st_mode):
            _ref_identities(Path(entry.path), name, found)
        else:
            found[name] = f"{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}"


def _ref_parts(roots: _Roots, name: str, value: dict) -> tuple[frozenset[str], tuple[ContentObjectRef, ...]]:
    """What the ref ``name`` holds itself, and the receipts whose holds it holds; raises when it cannot be walked."""
    store = roots.store
    if value.get("schema_version") != STORE_CLOSURE_REF_SCHEMA:
        return frozenset(roots.targets(ref_root(store, roots.committed, name, value, retention_gaps=[]).targets)), ()
    held: set[str] = set()
    receipts: list[ContentObjectRef] = []
    for root in read_store_closure_ref(value).roots:
        if isinstance(root, ReceiptRoot):
            receipts.append(root.receipt)
            held.update(item.sha256 for item in root.validity_records)
        elif isinstance(root, CheckpointEvidenceRoot):
            held.update(item.sha256 for item in execution_evidence_objects(store, root))
        elif isinstance(root, ContentObjectRef):
            held.add(root.sha256)
        else:
            held |= roots.targets((ContentRetentionTarget(ref_kind="tree", tree=root),))
    return frozenset(held), tuple(receipts)


def _remaining_refs(
    roots: _Roots, holds: _Holds, owned: set[str], named: Iterable[str],
) -> Iterator[tuple[str, frozenset[str] | str]]:
    """Each ref that stays after the plan and that a plan reads: every ref outside the named families, and ``named``;
    with what it holds, or why it cannot be walked."""
    for name in (*roots.unnamed(), *named):
        if name in owned or (value := roots.ref(name)) is None:
            continue
        try:
            yield name, holds.side_run(value) if name.startswith(f"{SIDE_RUN_REFS}/") else holds.ref(name, value)
        except (ValueError, OSError) as error:
            yield name, f"cannot be walked: {error}"


@dataclass
class _Held:
    """Of a plan's candidate objects, those a remaining root holds."""

    objects: set[str]
    refusals: list[Refusal]


def _held(
    roots: _Roots, candidates: set[str], *, retired: frozenset[str], retired_receipts: Mapping[str, str],
    labels: Mapping[str, str], remaining: frozenset[str], owned_refs: set[str], named_refs: Iterable[str], skipped_retention: set[str],
    owned_manifest_rows: set[str], observations: tuple[RootObservation, ...], after: Mapping[str, frozenset[str]],
) -> _Held:
    """Which of ``candidates`` a root that stays holds, each found by a lookup by digest: a committed result in
    ``remaining`` (newest receipts) naming it, a receipt of a remaining attempt or a producer receipt a remaining
    result binds, a ref outside the named families or in ``named_refs``, a retention record, a manifest row, or an
    observation. A root that reaches one of ``retired_receipts`` (each with its attempt) is refused."""
    summaries = roots.summaries
    held: set[str] = set()
    refusals: list[Refusal] = []
    for digest, receipts in summaries.holders(candidates).items():
        if receipts & remaining:
            held.add(digest)
    for digest, (attempt, _) in summaries.attempts(candidates).items():
        if attempt is not None and attempt in roots.index.attempts and attempt not in retired:
            held.add(digest)
    for digest, readers in summaries.readers(candidates).items():
        if readers & remaining:
            held.add(digest)
    phases.mark("held by results", candidates=len(candidates), held=len(held))

    holds = _Holds(roots, after)
    key = roots.attempt_refs
    live = roots.attempt_ref_names - owned_refs
    for digest, names in summaries.ref_holders(key, candidates | retired_receipts.keys()).items():
        for name in sorted(names & live):
            held |= {digest} & candidates
            if digest in retired_receipts:
                refusals.append(Refusal(f"ref:{name}", _reaches(roots, f"ref:{name}", (digest,), retired_receipts, labels)))
    for name, receipts in summaries.ref_receipts(key).items():
        if name in live:
            reached = frozenset().union(*(holds.receipt(receipt) for receipt in receipts))
            held |= reached & candidates
            if used := reached & retired_receipts.keys():
                refusals.append(Refusal(f"ref:{name}", _reaches(roots, f"ref:{name}", used, retired_receipts, labels)))
    for name, error in summaries.ref_errors(key).items():
        if name in live:
            refusals.append(Refusal(f"ref:{name}", f"cannot be walked: {error}"))
    phases.mark("held by attempt refs", refs=len(live))
    for name, reached in _remaining_refs(roots, holds, owned_refs, named_refs):
        phases.count("refs")
        if isinstance(reached, str):
            refusals.append(Refusal(f"ref:{name}", reached))
            continue
        held |= reached & candidates
        if used := reached & retired_receipts.keys():
            refusals.append(Refusal(f"ref:{name}", _reaches(roots, f"ref:{name}", used, retired_receipts, labels)))
    for key, root in retention_roots(
        roots.retention, datetime.now(UTC), [], retention_gaps=[], committed=roots.index.attempts,
    ):
        if key not in skipped_retention:
            try:
                held |= roots.targets(root.targets) & candidates
            except (ValueError, OSError) as error:
                refusals.append(Refusal(root.name, f"cannot be walked: {error}"))
    held |= _manifest_rows(roots.store, candidates, owned_manifest_rows)
    for root in observations:
        if root.name.removeprefix("job:") in retired:
            continue
        try:
            reached = frozenset(roots.targets(root.targets))
        except (ValueError, OSError) as error:
            refusals.append(Refusal(root.name, f"cannot be walked: {error}"))
            continue
        held |= reached & candidates
        if used := reached & retired_receipts.keys():
            refusals.append(Refusal(root.name, _reaches(roots, root.name, used, retired_receipts, labels)))
    phases.mark("held by other roots", held=len(held))
    return _Held(held, refusals)


def _manifest_rows(store: ImmutableArtifactBlobProvider, candidates: set[str], owned: set[str]) -> set[str]:
    """Those of ``candidates`` that a manifest row other than ``owned`` names."""
    database = store.root / "index" / "feedbax.sqlite"
    if not candidates or not database.exists():
        return set()
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        return {row[0] for row in connection.execute(
            """SELECT DISTINCT sha256 FROM artifacts WHERE sha256 IN (SELECT value FROM json_each(?))
               AND manifest_id NOT IN (SELECT value FROM json_each(?))""",
            (json.dumps(sorted(candidates)), json.dumps(sorted(owned))),
        )}
    finally:
        connection.close()


def _reaches(
    roots: _Roots, reader: str, used: Iterable[str], retired_receipts: Mapping[str, str], labels: Mapping[str, str],
) -> str:
    attempts = sorted({retired_receipts[receipt] for receipt in used})
    return f"{reader} reaches the retired result of {', '.join(_result(roots, attempt, labels) for attempt in attempts)}"


# What an attempt owns


@dataclass
class _Owned:
    """What one attempt owns."""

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
    roots: _Roots
    retired: frozenset[str]
    retired_receipts: frozenset[str]


type _Finder = Callable[[_Context, _Owned], None]


def _ref(entry: ContentObjectRef | None) -> JsonValue:
    return None if entry is None else entry.model_dump(mode="json")


def _receipt(roots: _Roots, ref: ContentObjectRef) -> Success | None:
    """The committed receipt at ``ref``, or None when it fails the current format."""
    try:
        return roots.committed.receipt_at(ref)
    except (ValidationError, StrictJsonError):
        return None


def _earlier_receipts(roots: _Roots, ref: ContentObjectRef) -> tuple[ContentObjectRef, ...]:
    """The earlier custody receipts of the attempt whose newest receipt is at ``ref``; none when that receipt fails
    the current format."""
    return roots.committed.earlier_receipts(ref) if _receipt(roots, ref) is not None else ()


def _fallback(context: _Context, ref: ContentObjectRef, key: str | None) -> ContentObjectRef | None:
    """The nearest remaining receipt down ``ref``'s supersession chain, with effective key ``key`` if given."""
    roots = context.roots
    committed = {item.sha256 for item in roots.index.attempts.values()}
    committed.update(item.sha256 for item in _earlier_receipts(roots, ref))
    receipt = _receipt(roots, ref)
    while receipt is not None and (previous := receipt.supersedes) is not None:
        if previous.sha256 not in committed:
            return None
        receipt = _receipt(roots, previous)
        if previous.sha256 in context.retired_receipts:
            continue
        if receipt is None or key is None or receipt.effective == key:
            return previous
    return None


def _index_entries(context: _Context, owned: _Owned) -> None:
    roots = context.roots
    index = roots.index
    if (ref := index.attempts.get(owned.attempt)) is None:
        return
    owned.receipt = ref
    receipt = _receipt(roots, ref)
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
    times = roots.index_value.get("supersession_times", {})
    for receipt_ref in (ref, *_earlier_receipts(roots, ref)):
        if (when := times.get(receipt_ref.sha256)) is not None:
            owned.index.append(IndexEntry(field="supersession_times", key=receipt_ref.sha256, before=when))


def _run_refs(context: _Context, owned: _Owned) -> None:
    from feedbax.persistence.effective_success import run_ref_name

    if owned.receipt is None:
        return
    authored = {entry.key: entry.after for entry in owned.index if entry.field == "authored"}
    for request in sorted({*authored, *([owned.request] if owned.request else [])}):
        name = run_ref_name(request)
        if (value := context.roots.ref(name)) is None:
            continue
        try:
            closure = read_store_closure_ref(value)
        except ValueError:
            continue
        if not any(isinstance(root, ReceiptRoot) and root.receipt == owned.receipt for root in closure.roots):
            continue
        previous = authored.get(request)
        after = None if previous is None else StoreClosureRef(
            roots=(ReceiptRoot(receipt=ContentObjectRef.model_validate(previous)),),
        ).model_dump(mode="json")
        owned.refs.append(RefEntry(name=name, before=value, after=after))


def _side_run_refs(context: _Context, owned: _Owned) -> None:
    """A side run whose request keeps no result once the attempt is retired."""
    if owned.request is None or any(
        entry.field == "authored" and entry.key == owned.request and entry.after is not None for entry in owned.index
    ):
        return
    roots = context.roots
    for name in roots.names(SIDE_RUN_REFS):
        if (value := roots.ref(name)) is None:
            continue
        (root,) = read_store_closure_ref(value).roots
        assert isinstance(root, ContentObjectRef)
        if SideRunRecord.model_validate_json(roots.store.get_object(root)).request_id == owned.request:
            owned.refs.append(RefEntry(name=name, before=value))


def _attempt_refs(context: _Context, owned: _Owned) -> None:
    roots, attempt = context.roots, owned.attempt
    names = [f"jobs/{attempt}"]
    names.extend(name for name in roots.names(f"checkpoints/{attempt}") if name.count("/") == 2)
    names.extend(f"execution/{kind}/{attempt}" for kind in _directories(roots.store.root / "refs" / "execution"))
    for name in sorted(names):
        if (value := roots.ref(name)) is not None:
            owned.refs.append(RefEntry(name=name, before=value))


def _directories(directory: Path) -> list[str]:
    try:
        return sorted(entry.name for entry in os.scandir(directory) if entry.is_dir(follow_symlinks=False))
    except FileNotFoundError:
        return []


def _earlier_job_entries(context: _Context, owned: _Owned) -> None:
    """The entries the attempt stored before its current one: each is the current entry with its checkpoints cut to
    a proper prefix, since an advance accepts only an entry that extends the one held."""
    from feedbax.persistence.train_job import TrainJobEntry

    value = context.roots.ref(f"jobs/{owned.attempt}")
    if value is None:
        return
    store = context.roots.store
    (ref, *_) = read_store_closure_ref(value).roots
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
    root = context.roots.store.root
    owned.files.extend(_store_files(root, root / "checkpoints" / owned.attempt))


def _transactions(context: _Context, attempt: str) -> set[str]:
    roots = context.roots
    found = {name.split("/")[2] for name in roots.names(f"checkpoints/{attempt}")}
    try:
        found.update(os.listdir(roots.store.root / "checkpoints" / attempt / "transactions"))
    except FileNotFoundError:
        pass
    return found


def _retention_records(context: _Context, owned: _Owned) -> None:
    from feedbax.persistence.content_retention import light_staging_id
    from feedbax.persistence.canonical_evaluate import evaluation_manifest_id

    keys = {light_staging_id(owned.attempt), evaluation_manifest_id(owned.attempt)}
    for transaction in _transactions(context, owned.attempt):
        keys.update((f"checkpoint-custody:{transaction}", f"checkpoint-model-custody:{transaction}"))
    index = context.roots.retention
    for records, key in ((index.roots, "root_id"), (index.holds, "hold_id"), (index.leases, "lease_id")):
        owned.retention.extend(getattr(record, key) for record in records if getattr(record, key) in keys)


def _manifest_ids(attempt: str) -> set[str]:
    from feedbax.persistence.canonical_evaluate import evaluation_manifest_id

    return {training_run_manifest_id(attempt), evaluation_manifest_id(attempt)}


def _manifests(context: _Context, owned: _Owned) -> None:
    from feedbax.persistence.artifact_custody import _manifest_reference_key

    store = context.roots.store
    ids = _manifest_ids(owned.attempt)
    for kind in _MANIFEST_KINDS:
        for manifest_id in sorted(ids):
            path = store._manifest_reference_path(_manifest_reference_key(kind, manifest_id))
            if os.path.lexists(path):
                name = path.relative_to(store.root).as_posix()
                owned.manifest_refs.append(name)
                owned.files.append(StoreFile(path=name, size=path.lstat().st_size))
    owned.manifest_refs.sort()
    owned.files.sort(key=lambda file: file.path)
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
    summaries: ReceiptSummaries | None = None,
) -> Selection:
    """Resolve selectors to attempt ids, each with its request where the Store or the Host knows it. ``host_jobs``
    holds (job id, request, state) from a Host database."""
    roots = _Roots(store, summaries if summaries is not None else ReceiptSummaries(None))
    chosen: dict[str, None] = {}
    known: dict[str, str] = {}
    live: list[str] = []
    context = _Context(roots, frozenset(), frozenset())
    for attempt in attempts:
        if _ATTEMPT.fullmatch(attempt) is None or (owned := _owned(context, attempt)) == _Owned(attempt):
            raise ValueError(f"No attempt {attempt!r} in the Store")
        chosen[attempt] = None
        if owned.request is not None:
            known[attempt] = owned.request
    requests = tuple(requests)
    if requests:
        index = roots.index
        roots.summaries.ensure(roots.closures, index.attempts.values())
        by_receipt = roots.summaries.attempts({ref.sha256 for ref in index.attempts.values()})
        jobs = {name.removeprefix("jobs/"): _job_request(store, value) for name in roots.names("jobs")
                if (value := roots.ref(name)) is not None}
        for request in requests:
            found = [
                attempt for attempt, ref in index.attempts.items()
                if by_receipt.get(ref.sha256, (None, None))[1] == request
            ]
            found.extend(attempt for attempt, job_request in jobs.items() if job_request == request)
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
    summaries: ReceiptSummaries | None = None,
) -> Planned:
    """Plan the retirement of ``selection`` without the Store lock.

    ``observations`` are the roots the project and the Host name for the selected requests; ``live_jobs`` holds (job
    id, request) of each job the Host has queued or running of those requests; ``labels`` names the step and node of
    each attempt the Host knows. ``summaries`` keeps receipt summaries for later plans."""
    live = tuple(live_jobs)
    summaries = summaries if summaries is not None else ReceiptSummaries(None)

    def plan() -> Planned:
        with inspect_without_recording():
            return _plan(_Roots(store, summaries), selection, observations, observation_errors, live, labels or {}, plan)

    return plan()


def _retired_receipts(roots: _Roots, retired: Iterable[str]) -> dict[str, str]:
    """The receipts of the `retired` attempts, each with its attempt: each one's newest, and its earlier custody
    receipts."""
    found = {}
    for attempt in retired:
        if (ref := roots.index.attempts.get(attempt)) is not None:
            for receipt in (ref, *_earlier_receipts(roots, ref)):
                found[receipt.sha256] = attempt
    return found


def _result(roots: _Roots, attempt: str, labels: Mapping[str, str]) -> str:
    """A result by request id, with its step and node where known."""
    ref = roots.index.attempts.get(attempt)
    summary = roots.summary(ref) if ref is not None else None
    name = summary.request if summary is not None and summary.request is not None else f"attempt {attempt}"
    return f"{name} ({label})" if (label := labels.get(attempt)) else name


def _summarise_committed(roots: _Roots, refusals: list[Refusal]) -> None:
    """Summarise each committed result that has no summary; refuse those that cannot be walked."""
    attempts = {ref.sha256: attempt for attempt, ref in roots.index.attempts.items()}
    for digest, error in sorted(roots.summaries.ensure(roots.closures, roots.index.attempts.values()).items()):
        refusals.append(Refusal(f"success:{attempts[digest]}", f"cannot be walked: {error}"))


def _readers(
    roots: _Roots, retired_receipts: Mapping[str, str], remaining: frozenset[str], labels: Mapping[str, str],
) -> list[Refusal]:
    """A refusal for each remaining result that reads a retired one, directly or through other results, and for each
    that supersedes one. A result reads a receipt its inputs bound or its summary names, as an Evaluate names the
    Train receipt whose checkpoints it read."""
    summaries = roots.summaries
    attempts = {ref.sha256: attempt for attempt, ref in roots.index.attempts.items()}
    reaches: dict[str, set[str]] = {receipt: {attempt} for receipt, attempt in retired_receipts.items()}
    frontier = set(retired_receipts)
    while frontier:
        found: set[str] = set()
        named = summaries.readers(frontier)
        for receipt, holders in summaries.holders(frontier).items():
            named.setdefault(receipt, set()).update(holders - {receipt})
        for producer, readers in named.items():
            for reader in readers & attempts.keys():
                before = len(reaches.setdefault(reader, set()))
                reaches[reader] |= reaches[producer]
                if len(reaches[reader]) > before:
                    found.add(reader)
        frontier = found
    refusals = []
    for receipt in sorted(remaining & reaches.keys(), key=attempts.__getitem__):
        attempt = attempts[receipt]
        refusals.append(Refusal(f"success:{attempt}", (
            f"The result of {_result(roots, attempt, labels)} reaches the retired result of "
            f"{', '.join(_result(roots, item, labels) for item in sorted(reaches[receipt]))}"
        )))
    for superseded, successors in summaries.successors(retired_receipts).items():
        for receipt in sorted(successors & remaining):
            refusals.append(Refusal(f"success:{attempts[receipt]}", "supersedes a retired result"))
    return refusals


def _plan(
    roots: _Roots, selection: Selection, observations: tuple[RootObservation, ...],
    observation_errors: tuple[str, ...], live_jobs: tuple[tuple[str, str], ...], labels: Mapping[str, str],
    again: Callable[[], Planned],
) -> Planned:
    store = roots.store
    refusals = [Refusal("project", error) for error in observation_errors]
    if roots.ref(RETIRING_REF) is not None:
        refusals.append(Refusal(f"refs/{RETIRING_REF}", "an earlier retirement is unfinished"))
    index = roots.index
    phases.mark("retire index", attempts=len(index.attempts))
    _summarise_committed(roots, refusals)
    phases.mark("retire summaries")
    retired = frozenset(selection.attempts)
    retired_receipts = _retired_receipts(roots, retired)
    context = _Context(roots, retired, frozenset(retired_receipts))
    owned = [_owned(context, attempt) for attempt in selection.attempts]
    phases.mark("retire owned", attempts=len(owned))
    requests = {item.request or selection.requests.get(item.attempt) for item in owned} - {None}
    for job, request in live_jobs:
        if job in retired or request in requests:
            refusals.append(Refusal(f"job:{job}", f"the Host has a live job of {request}"))
    for job in selection.live:
        refusals.append(Refusal(f"job:{job}", "the selecting Host still has this job queued or running"))

    owned_refs = {entry.name for item in owned for entry in item.refs}
    owned_retention = {key for item in owned for key in item.retention}
    imports = {
        record.root_id: record for record in roots.retention.roots
        if record.root_kind == "import" and not record.released and record.root_id not in owned_retention
    }

    removed: set[str] = set()
    holds = _Holds(roots, {})

    def walk(subject: str, resolve: Callable[[], Iterable[str]]) -> None:
        try:
            removed.update(resolve())
        except (ValueError, OSError) as error:
            refusals.append(Refusal(subject, f"cannot be walked: {error}"))

    # The retired attempts' own records, committed or not: retiring removes them with what they hold.
    retention = dict(retention_roots(roots.retention, datetime.now(UTC), [], retention_gaps=[], committed=()))
    scanned: set[str] = set()
    for item in owned:
        if item.receipt is not None:
            for ref in (item.receipt, *_earlier_receipts(roots, item.receipt)):
                try:
                    summary = roots.summary(ref)
                except (ValueError, OSError) as error:
                    refusals.append(Refusal(f"success:{item.attempt}", f"cannot be walked: {error}"))
                    continue
                if summary.scanned:
                    scanned.add(ref.sha256)
                removed.update(part.sha256 for part in (*summary.own, *summary.products, *summary.inputs))
        for entry in item.refs:
            if not entry.name.startswith("runs/"):
                walk(f"ref:{entry.name}", lambda e=entry: holds.ref(e.name, e.before))
        for name in item.manifest_refs:
            walk(name, lambda name=name: roots.targets(manifest_root(
                read_manifest_ref(store, store.root / name)[1],
            ).targets))
        for key in item.retention:
            if (root := retention.get(key)) is not None:
                walk(root.name, lambda root=root: roots.targets(root.targets))
        removed.update(ref.sha256 for ref in item.objects)
    for root in observations:
        if root.name.removeprefix("job:") in retired:
            walk(root.name, lambda root=root: roots.targets(root.targets))
    for key in _owned_plans(roots, imports, retired, requests, {request for _, request in live_jobs}):
        removed |= roots.targets(imports[key].targets)
    phases.mark("retire candidates", objects=len(removed))

    remaining = frozenset(ref.sha256 for attempt, ref in index.attempts.items() if attempt not in retired)
    refusals.extend(_readers(roots, retired_receipts, remaining, labels))
    held = _held(
        roots, removed, retired=retired, retired_receipts=retired_receipts, labels=labels, remaining=remaining,
        owned_refs=owned_refs, named_refs=[f"held/{request}" for request in sorted(requests)],
        skipped_retention=owned_retention | imports.keys(),
        owned_manifest_rows={row for item in owned for row in item.manifest_rows},
        observations=observations, after={},
    )
    refusals.extend(held.refusals)
    kept = held.objects

    import_roots = []
    for key, record in sorted(imports.items()):
        protected = roots.targets(record.targets)
        if protected and protected <= removed - kept:
            import_roots.append(key)
        else:
            kept |= protected & removed

    objects, shared = [], []
    for digest in sorted(removed):
        try:
            size = (store.root / content_object_relative_path(digest)).lstat().st_size
        except FileNotFoundError:
            continue
        (shared if digest in kept else objects).append(ContentObjectRef((digest, size)))
    refusals[:0] = [Refusal("Store", error) for error in roots.errors]
    plan = RetirementPlan(
        attempts=tuple(
            AttemptRetirement(
                attempt=item.attempt,
                request=item.request or selection.requests.get(item.attempt),
                receipt=item.receipt,
                scanned=item.receipt is not None and item.receipt.sha256 in scanned,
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
    phases.mark("retire plan", objects=len(objects))
    return Planned(plan, selection, store, tuple(refusals), labels, again)


def _owned_plans(
    roots: _Roots, imports: Mapping[str, ContentRootRecord], retired: frozenset[str], requests: set[str],
    live: set[str],
) -> Iterator[str]:
    """The `studio-train-plan` import roots whose plan lists at least one request of a retired attempt, and no
    request that a remaining attempt or a queued or live job has. A plan admitted with more rows than were run lists
    requests that never ran; they keep it only while work admitted under it remains."""
    listed: dict[str, set[str]] = {}
    for key, record in imports.items():
        if key.startswith("studio-train-plan:"):
            (target,) = record.targets
            assert target.object is not None
            plan = set(strict_json_loads(roots.store.get_object(target.object)).get("requests", {}).values())
            if plan & requests:
                listed[key] = plan
    if not listed:
        return
    remaining = set(live)
    index = roots.index
    newest = {ref.sha256 for attempt, ref in index.attempts.items() if attempt not in retired}
    remaining.update(request for _, request in roots.summaries.attempts(newest).values() if request is not None)
    for name in roots.names("jobs"):
        if name.removeprefix("jobs/") not in retired and (value := roots.ref(name)) is not None:
            remaining.add(_job_request(roots.store, value))
    for key, plan in listed.items():
        if not plan & remaining:
            yield key


# Releasing kept outputs


def plan_release(
    store: ImmutableArtifactBlobProvider,
    selection: Selection,
    *,
    observations: tuple[RootObservation, ...] = (),
    observation_errors: tuple[str, ...] = (),
    live_reads: Mapping[str, tuple[str, str]] | None = None,
    summaries: ReceiptSummaries | None = None,
) -> Planned:
    """Plan the release of the kept output of ``selection.releases``, without the Store lock.

    A release covers each committed attempt of a selected request whose newest receipt keeps its output, found by
    following ``supersedes`` from the request's current result: each such receipt is superseded by the same result
    not kept. The plan removes the output's objects that no root holds once they are. ``live_reads`` names, by
    request, a live job that reads that request's output from the Store, with its state; its release is refused. ``summaries`` keeps
    receipt summaries for later plans."""
    summaries = summaries if summaries is not None else ReceiptSummaries(None)

    def plan() -> Planned:
        with inspect_without_recording():
            return _plan_release(
                _Roots(store, summaries), selection, observations, observation_errors, live_reads or {}, plan,
            )

    return plan()


def _plan_release(
    roots: _Roots, selection: Selection, observations: tuple[RootObservation, ...],
    observation_errors: tuple[str, ...], live_reads: Mapping[str, tuple[str, str]], again: Callable[[], Planned],
) -> Planned:
    store = roots.store
    refusals = [Refusal("project", error) for error in observation_errors]
    if roots.ref(RETIRING_REF) is not None:
        refusals.append(Refusal(f"refs/{RETIRING_REF}", "an earlier retirement is unfinished"))
    index = roots.index
    phases.mark("release index", attempts=len(index.attempts))
    _summarise_committed(roots, refusals)
    phases.mark("release summaries")
    releases: list[Release] = []
    for request, label in (selection.releases or {}).items():
        if (reader := live_reads.get(request)) is not None:
            job, state = reader
            refusals.append(Refusal(request, f"{job} is {state} and reads this output from the Store"))
            continue
        try:
            releases.extend(_releases(roots, request, label))
        except ValueError as error:
            refusals.append(Refusal(request, str(error)))
    phases.mark("release receipts", results=len(releases))

    outputs = {ref.sha256: ref for release in releases for ref in release.output}
    kept = {release.kept.sha256 for release in releases}
    remaining = frozenset(ref.sha256 for ref in index.attempts.values()) - kept
    held = _held(
        roots, set(outputs), retired=frozenset(), retired_receipts={}, labels={}, remaining=remaining,
        owned_refs={entry.name for release in releases for entry in release.refs}, named_refs=(),
        skipped_retention=set(),
        owned_manifest_rows={row for release in releases for row in _manifest_ids(release.attempt)},
        observations=observations, after={release.attempt: frozenset(ref.sha256 for ref in release.descriptors) for release in releases},
    )
    refusals.extend(held.refusals)
    objects, shared = [], []
    for digest, ref in sorted(outputs.items()):
        if not store.object_path(ref).exists():
            continue
        (shared if digest in held.objects else objects).append(ref)
    refusals[:0] = [Refusal("Store", error) for error in roots.errors]
    plan = RetirementPlan(
        releases=tuple(releases), objects=tuple(objects),
        damage=tuple(ref.sha256 for ref in objects if read_damage(store, ref.sha256) is not None),
        shared=tuple(shared),
    )
    phases.mark("release plan", objects=len(objects))
    return Planned(plan, selection, store, tuple(refusals), {}, again)


def _releases(roots: _Roots, request: str, label: str | None) -> list[Release]:
    """The release of the current result of ``request``, then of each earlier attempt its ``supersedes`` reach whose
    newest receipt keeps its output."""
    from feedbax.persistence.effective_success import run_ref_name

    index = roots.index
    ref = index.authored.get(request)
    if ref is None and (found := roots.ref(run_ref_name(request))) is not None:
        (root, *rest) = read_store_closure_ref(found).roots
        if not rest and isinstance(root, ReceiptRoot) and root.product is None:
            ref = root.receipt  # An imported result: its run ref names it, and its attempt's entry its custody.
    receipt = None if ref is None else _receipt(roots, ref)
    if ref is None or receipt is None:
        raise ValueError("has no current result in the Store")
    if index.attempts.get(receipt.attempt) != ref:
        raise ValueError("its current result is not its attempt's newest receipt")
    current = _release(roots, ref, receipt, request, label)
    if current is None:
        raise ValueError("its result keeps no dataset output")
    releases = [current]
    for newest in _earlier_attempts(roots, receipt.attempt, receipt.supersedes):
        if (earlier := _receipt(roots, newest)) is not None and (
            release := _release(roots, newest, earlier, request, label)
        ) is not None:
            releases.append(release)
    return releases


def _earlier_attempts(roots: _Roots, attempt: str, previous: ContentObjectRef | None) -> Iterator[ContentObjectRef]:
    """The newest receipt of each other attempt that ``previous`` and the receipts it supersedes in turn belong to,
    nearest first: the earlier results of the request that a release of ``attempt``'s result also covers."""
    seen = {attempt}
    while previous is not None:
        try:
            summary = roots.summary(previous)
        except (ValueError, OSError):
            return  # An earlier result no longer in the Store.
        if (earlier := summary.attempt) is not None and earlier not in seen:
            seen.add(earlier)
            if (newest := roots.index.attempts.get(earlier)) is not None:
                yield newest
        previous = summary.supersedes


def kept_outputs(
    store: ImmutableArtifactBlobProvider, current: Mapping[str, ContentObjectRef], summaries: ReceiptSummaries,
) -> dict[str, tuple[ContentObjectRef, ...]]:
    """For each request's current receipt in ``current``, the objects a release of the request would drop: the kept
    datasets of that result and of each earlier result the release covers. Read from summaries, so a warm call opens
    no receipt."""
    roots = _Roots(store, summaries)
    found: dict[str, tuple[ContentObjectRef, ...]] = {}
    for request, ref in current.items():
        summary = roots.summary(ref)
        if summary.attempt is None:
            continue
        newest = roots.index.attempts.get(summary.attempt, ref)
        objects = {item.sha256: item for item in roots.summary(newest).releasable}
        for earlier in _earlier_attempts(roots, summary.attempt, summary.supersedes):
            objects.update((item.sha256, item) for item in roots.summary(earlier).releasable)
        found[request] = tuple(objects.values())
    return found


def _release(
    roots: _Roots, ref: ContentObjectRef, receipt: Success, request: str, label: str | None,
) -> Release | None:
    """The release of the newest receipt ``ref`` of an attempt of ``request``; None when it keeps no dataset output."""
    from feedbax.contracts.effective_success import not_kept_form, releasable
    from feedbax.persistence.array_container import open_array_container
    from feedbax.persistence.effective_success import run_ref_name
    from feedbax.persistence.receipt_content import success_content_objects

    store = roots.store
    index = roots.index
    outputs = [product for members in receipt.products.values() for product in members if releasable(product)]
    if not outputs:
        return None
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
    if (found := roots.ref(name := run_ref_name(request))) is not None:
        if read_store_closure_ref(found) == StoreClosureRef(roots=(ReceiptRoot(receipt=ref),)):
            refs.append(RefEntry(
                name=name, before=found,
                after=StoreClosureRef(roots=(ReceiptRoot(receipt=released_ref),)).model_dump(mode="json"),
            ))
    return Release(
        attempt=receipt.attempt, request=request, label=label, kept=ref, released=released_ref,
        descriptors=tuple(descriptors.values()), output=tuple(output), index=tuple(entries), refs=tuple(refs),
    )


def _write_release(store: ImmutableArtifactBlobProvider, closures: ReceiptClosure, release: Release, at: datetime) -> Release:
    """Store the release's descriptor objects and its receipt, read again from the Store, and add the receipt's
    supersession time ``at`` to its index entries. Raises when the Store no longer gives the planned receipt."""
    from feedbax.contracts.effective_success import not_kept_form
    from feedbax.persistence.array_container import open_array_container

    receipt = closures.receipt_at(release.kept)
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
    """Commit ``planned`` under the Store lock, after computing the plan again there from the same selection and
    observations.

    Raises `PlanChanged` when ``plan_id`` is not the plan's, or the plan computed under the lock differs, and
    `RetirementRefused` when the plan is refused.

    A retired receipt's products not kept have no bytes in the Store; any the Host holds for a retired request are
    the Host's to drop, from ``record.plan.attempts``."""
    if planned.refusals:
        raise RetirementRefused(planned.refusals)
    if planned.plan.id != plan_id:
        raise PlanChanged(planned)
    store = planned.store
    with store._exclusive_lock(create=False), inspect_without_recording():
        current = planned.again()
        phases.mark("apply plan", objects=len(current.plan.objects))
        if current.refusals:
            raise RetirementRefused(current.refusals)
        if current.plan.id != plan_id:
            raise PlanChanged(current)
        plan = current.plan
        retired_at = datetime.now(UTC)
        closures = ReceiptClosure(store).committed(decode_success_index(store.read_ref(INDEX_REF)))
        committed = plan.model_copy(update={
            "releases": tuple(_write_release(store, closures, release, retired_at) for release in plan.releases),
        })
        record = RetirementRecord(
            retired_at=retired_at, source=source, reason=reason, command=command,
            selectors=planned.selection.selectors, plan=committed, shared=plan.shared,
        )
        ref = store.store_object(canonical_json_v2_bytes(record.model_dump(mode="json")))
        value = StoreClosureRef(roots=(ref,)).model_dump(mode="json")
        for name in (f"{RETIRED_REFS}/{ref.sha256}", RETIRING_REF):
            if not store.compare_and_swap_ref(name, expected=None, replacement=value):
                raise RetirementRefused((Refusal(f"refs/{name}", "is already set"),))
        phases.mark("apply write", releases=len(committed.releases))
        _remove_roots(store, record)
        _remove_files(store, record, record.plan.objects)
        store.compare_and_swap_ref(RETIRING_REF, expected=value, replacement=None)
        phases.mark("apply remove", objects=len(record.plan.objects))
    return record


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


def retired_attempts(store: ImmutableArtifactBlobProvider, summaries: ReceiptSummaries | None = None) -> frozenset[str]:
    """Every attempt a retirement of the Store retired; with ``summaries``, reading only records it has not read."""
    directory = store.root / "refs" / RETIRED_REFS
    try:
        names = [name for name in os.listdir(directory) if not name.startswith(".")]
    except FileNotFoundError:
        return frozenset()

    def read(name: str) -> Iterable[str]:
        value = read_ref_file(store, f"{RETIRED_REFS}/{name}", directory / name)[1]
        (ref,) = read_store_closure_ref(value).roots
        assert isinstance(ref, ContentObjectRef)
        record = RetirementRecord.model_validate(strict_json_loads(store.get_object(ref)))
        return (item.attempt for item in record.plan.attempts)

    return (summaries if summaries is not None else ReceiptSummaries(None)).retired(names, read)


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
    summaries: ReceiptSummaries | None = None,
) -> RetirementRecord | None:
    """Finish a retirement whose commit was interrupted, from its record. Every step makes something absent, so
    repeating one is safe; an object that a root now holds is kept."""
    with store._exclusive_lock(create=False), inspect_without_recording():
        record = unfinished_retirement(store)
        if record is None:
            return None
        value = read_ref_file(store, RETIRING_REF, store._ref_path(RETIRING_REF))[1]
        _remove_roots(store, record)
        roots = _Roots(store, summaries if summaries is not None else ReceiptSummaries(None))
        refusals: list[Refusal] = []
        _summarise_committed(roots, refusals)
        held = _held(
            roots, {ref.sha256 for ref in record.plan.objects},
            retired=frozenset(item.attempt for item in record.plan.attempts), retired_receipts={}, labels={},
            remaining=frozenset(ref.sha256 for ref in roots.index.attempts.values()), owned_refs=set(),
            named_refs=sorted({f"held/{item.request}" for item in record.plan.attempts if item.request}),
            skipped_retention=set(), owned_manifest_rows=set(), observations=observations, after={},
        )
        refusals.extend(held.refusals)
        if refusals:
            raise RetirementRefused(tuple(refusals))
        _remove_files(store, record, tuple(ref for ref in record.plan.objects if ref.sha256 not in held.objects))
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
