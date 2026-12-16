"""Retire chosen attempts from a Store: what only they own leaves it whole, with a record of what and why.

A retirement names a set of attempts, or releases kept outputs of results that are now marked not kept: each such
result's newest receipt is superseded by the same result with those outputs not kept, and their objects that nothing
else holds leave the Store. A retirement of what a conversion of request ids set aside (`plan_set_aside`) takes every
such result whole. `OWNERSHIP` declares, per namespace, how to find what an attempt owns; a new attempt-keyed
namespace adds a row there. The plan is computed without the Store lock, and reads what the selection names; whether
anything else holds an object is a lookup by digest in the summaries of receipts (`receipt_summaries`) and in the few
roots that name objects directly. `apply_retirement` computes the plan
again under the Store lock and commits it only if it is the plan that was reviewed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cached_property
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Literal

from pydantic import AwareDatetime, Field, JsonValue, ValidationError, model_validator

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.base import StrictModel
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.jobs import StudioSubmissionActor
from feedbax.contracts.request_refs import Sha256
from feedbax.contracts.effective_success import Success, read_attempt_ref
from feedbax.contracts.job_bindings import JobBinding
from feedbax.host.protocol import LIVE_STATES
from feedbax.contracts.project import Project
from feedbax.contracts.side_run import SIDE_RUN_REFS, SideRunRecord
from feedbax.contracts.store_closure import (
    ReceiptRoot, StoreClosureRef, read_store_closure_ref,
)
from feedbax.contracts.stored_regions import StoredRegionResolver
from feedbax.contracts.strict_json import StrictJsonError, strict_json_loads
from feedbax import phases
from feedbax._atomic import sync_directory
from feedbax.persistence.artifact_custody import (
    ImmutableArtifactBlobProvider, _encode_store_document, content_object_relative_path,
)
from feedbax.persistence.committed import (
    ATTEMPT_REFS, CommittedResults, attempt_ref_name, attempt_value, run_ref_name, run_value,
)
from feedbax.persistence.liveness import (
    BindingSource, Days, DocumentRoot, Holds, Refusal, Roots, attempt_files, custody, document_roots, job_bindings,
    manifest_ids, owned_objects,
)
from feedbax.persistence.store_refs import read_manifest_ref, read_ref_file
from feedbax.persistence.receipt_closure import ReceiptClosure
from feedbax.persistence.receipt_content import success_content_objects
from feedbax.persistence.receipt_summaries import ReceiptSummaries
from feedbax.persistence.store_damage import clear_damage, inspect_without_recording, read_damage
from feedbax.persistence.store_snapshot import RETIRED_REFS, RETIRING_REF
from feedbax.persistence.trash import Remover


RECORD_SCHEMA = "feedbax.store.retirement.v1"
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


INDEX_REF = "proof/effective-successes-v1"
"""The success index, which a record made before results were refs lists entries of."""


class IndexEntry(StrictModel):
    """One entry of the success index that a retirement recorded before results were refs. Such a record is shown,
    and never replayed."""

    field: str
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
    index: tuple[IndexEntry, ...] = Field(default=(), exclude_if=lambda entries: not entries)
    refs: tuple[RefEntry, ...] = ()
    files: tuple[StoreFile, ...] = ()
    retention: tuple[str, ...] = Field(default=(), exclude_if=lambda keys: not keys)
    """The retention records a retirement removed before the Store kept none; a record made then lists them."""
    manifest_rows: tuple[str, ...] = ()

    @property
    def wrote_nothing(self) -> bool:
        return not (self.index or self.refs or self.files or self.retention or self.manifest_rows)


class Release(StrictModel):
    """Kept outputs of one result released: its newest receipt ``kept`` is superseded by ``released``, the same
    result with those outputs not kept, which names their descriptor objects ``descriptors``. The producer is not
    retired."""

    attempt: str
    request: str
    label: str | None = None
    """The step and node of the result, as Studio shows them."""
    kept: ContentObjectRef
    released: ContentObjectRef
    descriptors: tuple[ContentObjectRef, ...]
    output: tuple[ContentObjectRef, ...]
    """The released outputs' objects; those no remaining root holds are among the plan's ``objects``."""
    index: tuple[IndexEntry, ...] = Field(default=(), exclude_if=lambda entries: not entries)
    refs: tuple[RefEntry, ...] = ()


class SetAsideRetirement(StrictModel):
    """The results a conversion of request ids set aside (`request_restatement`), removed whole: the ref that holds
    their objects, the refs and attempt files the conversion moved under its folder, and their attempts' manifest
    rows."""

    requests: tuple[str, ...]
    """Each request the conversion recorded as set aside."""
    refs: tuple[RefEntry, ...]
    files: tuple[StoreFile, ...]
    manifest_rows: tuple[str, ...] = ()


class RetirementPlan(StrictModel):
    attempts: tuple[AttemptRetirement, ...] = ()
    releases: tuple[Release, ...] = Field(default=(), exclude_if=lambda releases: not releases)
    set_aside: SetAsideRetirement | None = Field(default=None, exclude_if=lambda value: value is None)
    import_roots: tuple[str, ...] = Field(default=(), exclude_if=lambda keys: not keys)
    """The import roots a retirement removed before the Store kept none; a record made then lists them."""
    objects: tuple[ContentObjectRef, ...] = ()
    damage: tuple[str, ...] = ()
    unreferenced: tuple[ContentObjectRef, ...] = Field(default=(), exclude_if=lambda objects: not objects)
    """Objects a collection found no root to hold, apart from what the attempts it retires own."""
    leftovers: tuple[StoreFile, ...] = Field(default=(), exclude_if=lambda files: not files)
    """Files a crash left in the Store, which a collection removed."""
    shared: tuple[ContentObjectRef, ...] = Field(default=(), exclude=True)
    """Objects a retired attempt reaches that a remaining root also reaches; kept."""

    @property
    def id(self) -> str:
        return sha256(canonical_json_v2_bytes(self.model_dump(mode="json"))).hexdigest()[:16]

    @property
    def subjects(self) -> tuple[AttemptRetirement | Release | SetAsideRetirement, ...]:
        """Everything it removes refs of."""
        return (*self.attempts, *self.releases, *((self.set_aside,) if self.set_aside is not None else ()))


class RetirementCommand(StrictModel):
    """The command that released kept outputs, recorded in place of a reason: Studio's, or `feedbax result
    stop-keeping --remove-kept`."""

    command: Literal["stopKeepingResult", "removeKeptResult"]
    subject: str
    """What it was invoked on: ``/steps/<step>``, an operation as ``/steps/<step>/<operation>``, or an Evaluate output
    as the pointer to its ``keep_outputs`` entry."""
    actor: StudioSubmissionActor
    revision: Sha256
    """The saved revision whose marks it released."""


class RetirementRecord(StrictModel):
    schema_version: Literal["feedbax.store.retirement.v1"] = RECORD_SCHEMA
    retired_at: AwareDatetime
    source: str
    """The digest of the first-party code that made it."""
    act: Literal["retirement", "release", "collection"] = Field(
        default="retirement", exclude_if=lambda value: value == "retirement",
    )
    """What made it: `feedbax store retire`, a release of kept outputs, or a collection."""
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
class Released:
    """The outputs of one request's results that a release drops, by name, and the request's step and node or run as
    Studio shows them."""

    label: str | None
    outputs: frozenset[str]


@dataclass(frozen=True)
class Selection:
    """The attempts a command's selectors name, with what the Host knew of each, or the results whose kept outputs it
    releases."""

    selectors: tuple[str, ...]
    attempts: tuple[str, ...]
    requests: Mapping[str, str] = field(default_factory=dict)
    live: tuple[str, ...] = ()
    """Attempts the selecting Host database still has queued or running."""
    releases: Mapping[str, Released] | None = None
    """For a release, the requests whose current results' kept outputs are released, each with what it drops."""


@dataclass(frozen=True)
class Planned:
    plan: RetirementPlan
    selection: Selection
    store: ImmutableArtifactBlobProvider
    refusals: tuple[Refusal, ...]
    labels: Mapping[str, str]
    """The step and node of each attempt the Host knows, as Studio showed them, by attempt."""
    summaries: ReceiptSummaries = field(repr=False, compare=False)
    again: Callable[[], Planned] = field(repr=False, compare=False)
    """The plan computed again from the same selection and roots, against the Store as it is then."""


# The Store's root authorities, each read when a plan asks for it


_ATTEMPT_FAMILIES = frozenset(("jobs", "checkpoints", "execution"))
"""The families of refs an attempt writes. Every plan checks them, through their summaries in the record."""
_NAMED_FAMILIES = frozenset((
    ATTEMPT_REFS, "runs", "jobs", "checkpoints", "execution", "held", RETIRED_REFS, RETIRING_REF,
))
"""Ref families whose names follow from an attempt or a request: a plan checks only those of its selection, apart from
the attempt families. Every other ref is checked by every plan. A run ref's result is held as a committed result; an
attempt ref is not a root, since its attempt's receipt is held only while a result or a reader holds it."""


class _Roots(Roots):
    """The roots as a retirement reads them."""

    def unnamed(self) -> list[str]:
        """Every ref outside the families named by an attempt or a request."""
        return sorted(name for name in self.ref_names if name.split("/", 1)[0] not in _NAMED_FAMILIES)

    @cached_property
    def attempt_family_refs(self) -> frozenset[str]:
        """The job, checkpoint and execution refs."""
        return frozenset(name for name in self.ref_names if name.split("/", 1)[0] in _ATTEMPT_FAMILIES)


def _remaining_refs(
    roots: _Roots, holds: Holds, owned: set[str], named: Iterable[str],
) -> Iterator[tuple[str, frozenset[str] | str]]:
    """Each ref that stays after the plan and that a plan reads: every ref outside the named families, and ``named``;
    with what it holds, or why it cannot be walked."""
    for name in (*roots.unnamed(), *named):
        if name in owned or name not in roots.ref_names:
            continue
        try:
            if name.startswith(f"{SIDE_RUN_REFS}/"):
                if (value := roots.ref(name)) is not None:
                    yield name, holds.side_run(value)
            else:
                yield name, holds.ref(name)
        except (ValueError, OSError) as error:
            yield name, f"cannot be walked: {error}"


@dataclass
class _Held:
    """Of a plan's candidate objects, those a remaining root holds."""

    objects: set[str]
    refusals: list[Refusal]


def _held(
    roots: _Roots, candidates: set[str], *, retired: frozenset[str], retired_receipts: Mapping[str, str],
    labels: Mapping[str, str], remaining: frozenset[str], owned_refs: set[str], named_refs: Iterable[str],
    owned_manifest_rows: set[str], documents: Sequence[DocumentRoot], bindings: Sequence[JobBinding],
    after: Mapping[str, frozenset[str]],
) -> _Held:
    """Which of ``candidates`` a root that stays holds, each found by a lookup by digest: a committed result in
    ``remaining`` (newest receipts) naming it, a receipt of a remaining attempt or a producer receipt a remaining
    result binds, a ref outside the named families or in ``named_refs``, a manifest row, a
    document, or a job that may still run other than a retired attempt's. A root that reaches one of
    ``retired_receipts`` (each with its attempt) is refused."""
    summaries = roots.summaries
    held: set[str] = set()
    refusals: list[Refusal] = []
    for digest, receipts in summaries.holders(candidates).items():
        if receipts & remaining:
            held.add(digest)
    for digest, (attempt, _) in summaries.attempts(candidates).items():
        if attempt is not None and roots.results.attempt_ref(attempt) is not None and attempt not in retired:
            held.add(digest)
    for digest, readers in summaries.readers(candidates).items():
        if readers & remaining:
            held.add(digest)
    phases.mark("held by results", candidates=len(candidates), held=len(held))

    holds = Holds(roots, after)
    key = roots.key
    live = roots.attempt_family_refs - owned_refs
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
    for name, tips in summaries.ref_publications(key).items():
        if name in live:
            try:
                reached = frozenset().union(*(holds.chain(tip) for tip in tips))
            except (ValueError, OSError) as error:
                refusals.append(Refusal(f"ref:{name}", f"cannot be walked: {error}"))
                continue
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
    held |= _manifest_rows(roots.store, candidates, owned_manifest_rows)
    for root in documents:
        try:
            reached = frozenset(roots.targets(root.targets))
        except (ValueError, OSError) as error:
            refusals.append(Refusal(root.name, f"cannot be walked: {error}"))
            continue
        held |= reached & candidates
        if used := reached & retired_receipts.keys():
            refusals.append(Refusal(root.name, _reaches(roots, root.name, used, retired_receipts, labels)))
    for binding in bindings:
        if binding.job in retired:
            continue
        name = f"job:{binding.job}"
        try:
            reached = holds.binding(binding).held
            removed = sorted({holds.publisher(source) for source in binding.publications} & owned_refs)
        except (ValueError, OSError) as error:
            refusals.append(Refusal(name, f"cannot be walked: {error}"))
            continue
        held |= reached & candidates
        if removed:
            refusals.append(Refusal(name, f"{binding.name} ({binding.state}) reads the checkpoint that {removed[0]} names"))
        if used := reached & retired_receipts.keys():
            refusals.append(Refusal(name, _reaches(roots, f"{binding.name} ({binding.state})", used, retired_receipts, labels)))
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
    refs: list[RefEntry] = field(default_factory=list)
    files: list[StoreFile] = field(default_factory=list)
    manifest_refs: list[str] = field(default_factory=list)
    manifest_rows: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _Context:
    roots: _Roots
    retired: frozenset[str]
    retired_receipts: frozenset[str]


type _Finder = Callable[[_Context, _Owned], None]


def _receipt(roots: _Roots, ref: ContentObjectRef) -> Success | None:
    """The committed receipt at ``ref``, or None when it fails the current format."""
    try:
        return roots.committed.receipt_at(ref)
    except (ValidationError, StrictJsonError):
        return None


def _fallback(context: _Context, ref: ContentObjectRef) -> ContentObjectRef | None:
    """The nearest remaining receipt down ``ref``'s supersession chain."""
    roots = context.roots
    committed = {item.sha256 for item in roots.results.attempt_refs().values()}
    committed.update(item.sha256 for item in custody(roots, ref))
    receipt = _receipt(roots, ref)
    while receipt is not None and (previous := receipt.supersedes) is not None:
        if previous.sha256 not in committed:
            return None
        receipt = _receipt(roots, previous)
        if previous.sha256 not in context.retired_receipts:
            return previous
    return None


def _committed_ref(context: _Context, owned: _Owned) -> None:
    roots = context.roots
    name = attempt_ref_name(owned.attempt)
    if (value := roots.ref(name)) is None:
        return
    owned.receipt = ref = read_attempt_ref(value).receipt
    receipt = _receipt(roots, ref)
    if receipt is not None:
        owned.request = receipt.request.id
    owned.refs.append(RefEntry(name=name, before=value))


def _run_refs(context: _Context, owned: _Owned) -> None:
    """Each run ref that names the attempt's receipt, found by value in the run refs' summaries: it falls back to the
    nearest remaining receipt its result superseded, or is deleted. One an import wrote is deleted."""
    if owned.receipt is None:
        return
    roots = context.roots
    for name, receipts in sorted(roots.summaries.ref_receipts(roots.key).items()):
        if not name.startswith("runs/") or owned.receipt not in receipts or (value := roots.ref(name)) is None:
            continue
        try:
            closure = read_store_closure_ref(value)
        except ValueError:
            continue
        if not any(isinstance(root, ReceiptRoot) and root.receipt == owned.receipt for root in closure.roots):
            continue
        owned.request = owned.request or name.rsplit("/", 1)[1]
        previous = None if closure.imported else _fallback(context, owned.receipt)
        owned.refs.append(RefEntry(name=name, before=value, after=None if previous is None else run_value(previous)))


def _side_run_refs(context: _Context, owned: _Owned) -> None:
    """A side run whose request keeps no result once the attempt is retired."""
    if owned.request is None:
        return
    roots = context.roots
    run = run_ref_name(owned.request)
    removed = next((entry for entry in owned.refs if entry.name == run), None)
    if (removed.after is not None) if removed is not None else roots.ref(run) is not None:
        return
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
    names.extend(name for name in roots.names("execution") if name.count("/") == 2 and name.endswith(f"/{attempt}"))
    for name in sorted(names):
        if (value := roots.ref(name)) is not None:
            owned.refs.append(RefEntry(name=name, before=value))


def _files(context: _Context, owned: _Owned) -> None:
    found = attempt_files(context.roots.store, owned.attempt)
    owned.files.extend(StoreFile(path=path, size=size) for path, size in found.files)
    owned.manifest_refs.extend(found.manifest_refs)


def _owned_manifest_rows(context: _Context, owned: _Owned) -> None:
    owned.manifest_rows.extend(_manifest_rows_of(context.roots.store, (owned.attempt,)))


OWNERSHIP: tuple[tuple[str, _Finder], ...] = (
    ("attempt refs", _committed_ref),
    ("run refs", _run_refs),
    ("side runs", _side_run_refs),
    ("job, checkpoint and execution refs", _attempt_refs),
    ("checkpoint and manifest files", _files),
    ("manifest rows", _owned_manifest_rows),
)
"""Per namespace, how to find what an attempt owns. The attempt ref comes first: the run refs are found by its receipt.
"""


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
        index = roots.results
        by_receipt = roots.summaries.attempts({ref.sha256 for ref in index.attempt_refs().values()})
        jobs = {
            name.removeprefix("jobs/"): _job_request(roots, tips)
            for name, tips in roots.summaries.ref_publications(roots.key).items() if name.startswith("jobs/")
        }
        for request in requests:
            found = [
                attempt for attempt, ref in index.attempt_refs().items()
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


def _job_request(roots: _Roots, tips: tuple[ContentObjectRef, ...]) -> str | None:
    """The request of the Train a job ref's publication publishes, as the record summarises it."""
    try:
        (tip,) = tips
        return roots.summaries.publication(roots.store, tip)[1]
    except (ValueError, OSError):
        return None


# The plan


def plan_retirement(
    store: ImmutableArtifactBlobProvider,
    selection: Selection,
    *,
    documents: Sequence[DocumentRoot] = (),
    refusals: Sequence[Refusal] = (),
    bindings: Sequence[JobBinding] = (),
    labels: Mapping[str, str] | None = None,
    summaries: ReceiptSummaries | None = None,
) -> Planned:
    """Plan the retirement of ``selection`` without the Store lock.

    ``documents`` are what the project's documents name; ``bindings`` are the Host's jobs of the Store that may still
    run, which are roots; ``refusals`` are those of every removal (`removal_roots`); ``labels`` names the step and node of each attempt
    the Host knows. ``summaries`` keeps receipt summaries for later plans."""
    bound = tuple(bindings)
    summaries = summaries if summaries is not None else ReceiptSummaries(None)

    def plan() -> Planned:
        with inspect_without_recording():
            return _plan(_Roots(store, summaries), selection, documents, tuple(refusals), bound, labels or {}, plan)

    return plan()


def _retired_receipts(roots: _Roots, retired: Iterable[str]) -> dict[str, str]:
    """The receipts of the `retired` attempts, each with its attempt: each one's newest, and its earlier custody
    receipts."""
    found = {}
    for attempt in retired:
        if (ref := roots.results.attempt_ref(attempt)) is not None:
            try:
                chain = custody(roots, ref)
            except (ValueError, OSError):
                chain = (ref,)  # Refused as a result that cannot be walked.
            for receipt in chain:
                found[receipt.sha256] = attempt
    return found


def _result(roots: _Roots, attempt: str, labels: Mapping[str, str]) -> str:
    """A result by request id, with its step and node where known."""
    ref = roots.results.attempt_ref(attempt)
    summary = roots.summary(ref) if ref is not None else None
    name = summary.request if summary is not None and summary.request is not None else f"attempt {attempt}"
    return f"{name} ({label})" if (label := labels.get(attempt)) else name


def _summarise_committed(roots: _Roots, refusals: list[Refusal]) -> None:
    """Summarise each committed result the record has no summary of; refuse those that cannot be walked, and each
    attempt ref that cannot be read."""
    missing = roots.summaries.unsummarised(roots.key)
    attempts = {ref.sha256: attempt for attempt, ref in missing.items()}
    for digest, error in sorted(roots.summaries.ensure(roots.closures, missing.values()).items()):
        refusals.append(Refusal(f"success:{attempts[digest]}", f"cannot be walked: {error}"))
    for name, error in sorted(roots.summaries.ref_errors(roots.key).items()):
        if name.startswith(f"{ATTEMPT_REFS}/"):
            refusals.append(Refusal(f"ref:{name}", f"cannot be walked: {error}"))


def _readers(
    roots: _Roots, retired_receipts: Mapping[str, str], remaining: frozenset[str], labels: Mapping[str, str],
) -> list[Refusal]:
    """A refusal for each remaining result that reads a retired one, directly or through other results. A result reads a
    receipt its inputs bound or its summary names, as an Evaluate names the Train receipt whose checkpoints it read."""
    summaries = roots.summaries
    attempts = {ref.sha256: attempt for attempt, ref in roots.results.attempt_refs().items()}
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
    return refusals


def _lineage(roots: _Roots, owned: Sequence[_Owned], remaining: frozenset[str], labels: Mapping[str, str]) -> list[Refusal]:
    """A refusal for each retired Train attempt that a remaining result resumed from, whose entry the result's
    lineage reads."""
    retired = {item.attempt for item in owned if any(entry.name == f"jobs/{item.attempt}" for entry in item.refs)}
    attempts = {ref.sha256: attempt for attempt, ref in roots.results.attempt_refs().items()}
    refusals = []
    for receipt, attempt in sorted(roots.summaries.recoveries(remaining).items()):
        if attempt in retired:
            refusals.append(Refusal(
                f"ref:jobs/{attempt}", f"The result of {_result(roots, attempts[receipt], labels)} resumed from it",
            ))
    return refusals


def _plan(
    roots: _Roots, selection: Selection, documents: Sequence[DocumentRoot],
    refused: tuple[Refusal, ...], bindings: tuple[JobBinding, ...], labels: Mapping[str, str],
    again: Callable[[], Planned],
) -> Planned:
    store = roots.store
    refusals = list(refused)
    if roots.ref(RETIRING_REF) is not None:
        refusals.append(Refusal(f"refs/{RETIRING_REF}", "an earlier retirement is unfinished"))
    index = roots.results
    phases.mark("retire index", attempts=len(index.attempt_refs()))
    _summarise_committed(roots, refusals)
    phases.mark("retire summaries")
    retired = frozenset(selection.attempts)
    retired_receipts = _retired_receipts(roots, retired)
    context = _Context(roots, retired, frozenset(retired_receipts))
    owned = [_owned(context, attempt) for attempt in selection.attempts]
    phases.mark("retire owned", attempts=len(owned))
    requests = {item.request or selection.requests.get(item.attempt) for item in owned} - {None}
    for binding in bindings:
        if binding.state in LIVE_STATES and (binding.job in retired or binding.request in requests):
            refusals.append(Refusal(f"job:{binding.job}", f"the Host has a live job of {binding.request}"))
    for job in selection.live:
        refusals.append(Refusal(f"job:{job}", "the selecting Host still has this job queued or running"))

    owned_refs = {entry.name for item in owned for entry in item.refs}

    removed: set[str] = set()
    holds = Holds(roots, {})

    def walk(subject: str, resolve: Callable[[], Iterable[str]]) -> None:
        try:
            removed.update(resolve())
        except (ValueError, OSError) as error:
            refusals.append(Refusal(subject, f"cannot be walked: {error}"))

    scanned: set[str] = set()
    for item in owned:
        if item.receipt is not None:
            try:
                removed.update(owned_objects(roots, item.receipt))
                if roots.summary(item.receipt).scanned:
                    scanned.add(item.receipt.sha256)
            except (ValueError, OSError) as error:
                refusals.append(Refusal(f"success:{item.attempt}", f"cannot be walked: {error}"))
        for entry in item.refs:
            if not entry.name.startswith(("runs/", f"{ATTEMPT_REFS}/")):
                walk(f"ref:{entry.name}", lambda e=entry: holds.ref(e.name))
        for name in item.manifest_refs:
            walk(name, lambda name=name: (read_manifest_ref(store, store.root / name)[1].object.sha256,))
    phases.mark("retire candidates", objects=len(removed))

    remaining = frozenset(ref.sha256 for attempt, ref in index.attempt_refs().items() if attempt not in retired)
    refusals.extend(_readers(roots, retired_receipts, remaining, labels))
    refusals.extend(_lineage(roots, owned, remaining, labels))
    held = _held(
        roots, removed, retired=retired, retired_receipts=retired_receipts, labels=labels, remaining=remaining,
        owned_refs=owned_refs, named_refs=[f"held/{request}" for request in sorted(requests)],
        owned_manifest_rows={row for item in owned for row in item.manifest_rows},
        documents=documents, bindings=bindings, after={},
    )
    refusals.extend(held.refusals)
    kept = held.objects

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
                refs=tuple(item.refs), files=tuple(item.files),
                manifest_rows=tuple(item.manifest_rows),
            )
            for item in owned
        ),
        objects=tuple(objects),
        damage=tuple(ref.sha256 for ref in objects if read_damage(store, ref.sha256) is not None),
        shared=tuple(shared),
    )
    phases.mark("retire plan", objects=len(objects))
    return Planned(plan, selection, store, tuple(refusals), labels, roots.summaries, again)


# Removing what a conversion set aside


def plan_set_aside(
    store: ImmutableArtifactBlobProvider,
    *,
    documents: Sequence[DocumentRoot] = (),
    refusals: Sequence[Refusal] = (),
    bindings: Sequence[JobBinding] = (),
    summaries: ReceiptSummaries | None = None,
) -> Planned:
    """Plan the removal of every result the Store's conversion of request ids set aside, without the Store lock:
    the ref holding their objects, the files under the conversion's folder and their attempts' manifest rows, and
    each of their objects that no remaining root holds. Raises when the Store holds no such result."""
    bound = tuple(bindings)
    summaries = summaries if summaries is not None else ReceiptSummaries(None)
    selection = Selection(selectors=("--set-aside",), attempts=())

    def plan() -> Planned:
        with inspect_without_recording():
            return _plan_set_aside(_Roots(store, summaries), selection, documents, tuple(refusals), bound, plan)

    return plan()


def _plan_set_aside(
    roots: _Roots, selection: Selection, documents: Sequence[DocumentRoot], refused: tuple[Refusal, ...],
    bindings: tuple[JobBinding, ...], again: Callable[[], Planned],
) -> Planned:
    from feedbax.persistence.request_restatement import ATTEMPT_ID, SET_ASIDE, SET_ASIDE_REF, read_conversion
    from feedbax.persistence.store_refs import store_files

    store = roots.store
    conversion = read_conversion(store)
    value = roots.ref(SET_ASIDE_REF)
    files = tuple(
        StoreFile(path=path.relative_to(store.root).as_posix(), size=path.lstat().st_size)
        for path in store_files(store.root / SET_ASIDE)
    )
    if value is None and not files:
        raise ValueError("The Store holds no result that a conversion set aside")
    refusals = list(refused)
    if roots.ref(RETIRING_REF) is not None:
        refusals.append(Refusal(f"refs/{RETIRING_REF}", "an earlier retirement is unfinished"))
    _summarise_committed(roots, refusals)
    attempts = sorted({
        found for file in files for found in ATTEMPT_ID.findall(file.path)
        if roots.results.attempt_ref(found) is None and roots.ref(f"jobs/{found}") is None
    })
    rows = _manifest_rows_of(store, attempts)
    candidates = {ref.sha256 for ref in conversion.held}
    remaining = frozenset(ref.sha256 for ref in roots.results.attempt_refs().values())
    held = _held(
        roots, candidates, retired=frozenset(attempts), retired_receipts={}, labels={}, remaining=remaining,
        owned_refs={SET_ASIDE_REF}, named_refs=(), owned_manifest_rows=set(rows), documents=documents,
        bindings=bindings, after={},
    )
    refusals.extend(held.refusals)
    objects, shared = [], []
    for digest in sorted(candidates):
        try:
            size = (store.root / content_object_relative_path(digest)).lstat().st_size
        except FileNotFoundError:
            continue
        (shared if digest in held.objects else objects).append(ContentObjectRef((digest, size)))
    refusals[:0] = [Refusal("Store", error) for error in roots.errors]
    plan = RetirementPlan(
        set_aside=SetAsideRetirement(
            requests=tuple(sorted(conversion.left)),
            refs=() if value is None else (RefEntry(name=SET_ASIDE_REF, before=value),),
            files=files, manifest_rows=tuple(rows),
        ),
        objects=tuple(objects),
        damage=tuple(ref.sha256 for ref in objects if read_damage(store, ref.sha256) is not None),
        shared=tuple(shared),
    )
    return Planned(plan, selection, store, tuple(refusals), {}, roots.summaries, again)


def _manifest_rows_of(store: ImmutableArtifactBlobProvider, attempts: Iterable[str]) -> list[str]:
    """The manifest rows the index holds of ``attempts``."""
    database = store.root / "index" / "feedbax.sqlite"
    ids = sorted({manifest for attempt in attempts for manifest in manifest_ids(attempt)})
    if not ids or not database.exists():
        return []
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        return sorted(row[0] for row in connection.execute(
            "SELECT id FROM manifests WHERE id IN (SELECT value FROM json_each(?))", (json.dumps(ids),),
        ))
    finally:
        connection.close()


# Releasing kept outputs


def plan_release(
    store: ImmutableArtifactBlobProvider,
    selection: Selection,
    *,
    documents: Sequence[DocumentRoot] = (),
    refusals: Sequence[Refusal] = (),
    bindings: Sequence[JobBinding] = (),
    summaries: ReceiptSummaries | None = None,
) -> Planned:
    """Plan the release of the kept outputs ``selection.releases`` names, without the Store lock.

    A release covers each committed attempt of a selected request whose newest receipt keeps one of those outputs,
    found by following ``supersedes`` from the request's current result: each such receipt is superseded by the same
    result with them not kept. The plan removes their objects that no root holds once they are. ``bindings`` are the Host's
    jobs of the Store that may still run: the release of an output one of them reads is refused, and what they bind
    is kept. ``summaries`` keeps receipt summaries for later plans."""
    bound = tuple(bindings)
    summaries = summaries if summaries is not None else ReceiptSummaries(None)

    def plan() -> Planned:
        with inspect_without_recording():
            return _plan_release(
                _Roots(store, summaries), selection, documents, tuple(refusals), bound, plan,
            )

    return plan()


def _plan_release(
    roots: _Roots, selection: Selection, documents: Sequence[DocumentRoot],
    refused: tuple[Refusal, ...], bindings: tuple[JobBinding, ...], again: Callable[[], Planned],
) -> Planned:
    store = roots.store
    refusals = list(refused)
    if roots.ref(RETIRING_REF) is not None:
        refusals.append(Refusal(f"refs/{RETIRING_REF}", "an earlier retirement is unfinished"))
    index = roots.results
    phases.mark("release index", attempts=len(index.attempt_refs()))
    _summarise_committed(roots, refusals)
    phases.mark("release summaries")
    readers: dict[str, JobBinding] = {}
    for binding in bindings:
        for request in binding.reads:
            readers.setdefault(request, binding)
    releases: list[Release] = []
    for request, released in (selection.releases or {}).items():
        if (reader := readers.get(request)) is not None:
            refusals.append(Refusal(request, f"{reader.name} is {reader.state} and reads this output from the Store"))
            continue
        try:
            releases.extend(_releases(roots, request, released))
        except ValueError as error:
            refusals.append(Refusal(request, str(error)))
    phases.mark("release receipts", results=len(releases))

    outputs = {ref.sha256: ref for release in releases for ref in release.output}
    kept = {release.kept.sha256 for release in releases}
    remaining = frozenset(ref.sha256 for ref in index.attempt_refs().values()) - kept
    held = _held(
        roots, set(outputs), retired=frozenset(), retired_receipts={}, labels={}, remaining=remaining,
        owned_refs={entry.name for release in releases for entry in release.refs}, named_refs=(),
        owned_manifest_rows={row for release in releases for row in manifest_ids(release.attempt)},
        documents=documents, bindings=bindings,
        after={release.attempt: frozenset(ref.sha256 for ref in release.descriptors) for release in releases},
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
    return Planned(plan, selection, store, tuple(refusals), {}, roots.summaries, again)


def _releases(roots: _Roots, request: str, released: Released) -> list[Release]:
    """The release of ``released``'s outputs from the current result of ``request``, and from each earlier attempt
    its ``supersedes`` reach, each at its newest receipt; refused when none keeps one of them."""
    index = roots.results
    ref = index.authored_ref(request)
    if ref is None and (found := index.run(request)) is not None:
        (root, *rest) = found.roots
        if not rest and isinstance(root, ReceiptRoot) and root.product is None:
            ref = root.receipt  # An imported result: its run ref names it, and its attempt's ref its custody.
    receipt = None if ref is None else _receipt(roots, ref)
    if ref is None or receipt is None:
        raise ValueError("has no current result in the Store")
    if index.attempt_ref(receipt.attempt) != ref:
        raise ValueError("its current result is not its attempt's newest receipt")
    releases = [
        release for newest, held in (
            (ref, receipt),
            *((newest, _receipt(roots, newest)) for newest in _earlier_attempts(roots, receipt.attempt, receipt.supersedes)),
        )
        if held is not None and (release := _release(roots, newest, held, request, released)) is not None
    ]
    if not releases:
        raise ValueError("its result keeps none of these outputs")
    return releases


def _earlier_attempts(roots: _Roots, attempt: str, previous: ContentObjectRef | None) -> Iterator[ContentObjectRef]:
    """The newest receipt of each other attempt that ``previous`` and the receipts it supersedes in turn belong to,
    nearest first: the earlier results of the request that a release of ``attempt``'s result also covers."""
    seen = {attempt}
    while previous is not None:
        if not roots.store.holds(previous):
            return  # An earlier result no longer in the Store.
        try:
            summary = roots.summary(previous)
        except (ValueError, OSError):
            return  # An earlier result the Store holds and cannot summarise.
        if (earlier := summary.attempt) is not None and earlier not in seen:
            seen.add(earlier)
            if (newest := roots.results.attempt_ref(earlier)) is not None:
                yield newest
        previous = summary.supersedes


def kept_outputs(
    store: ImmutableArtifactBlobProvider, current: Mapping[str, ContentObjectRef], summaries: ReceiptSummaries,
) -> dict[str, dict[str, tuple[ContentObjectRef, ...]]]:
    """For each request's current receipt in ``current``, each dataset output its result keeps, by name, with its
    objects: what that result's newest receipt states, whatever the request's earlier results kept. A release of one
    also covers the earlier results (`_releases`). Read from summaries, so a warm call opens no receipt."""
    roots = _Roots(store, summaries)
    found: dict[str, dict[str, tuple[ContentObjectRef, ...]]] = {}
    for request, ref in current.items():
        summary = roots.summary(ref)
        if summary.attempt is None:
            continue
        newest = roots.results.attempt_ref(summary.attempt)
        outputs: dict[str, dict[str, ContentObjectRef]] = {}
        for name, item in (summary if newest in (None, ref) else roots.summary(newest)).releasable:
            outputs.setdefault(name, {})[item.sha256] = item
        found[request] = {name: tuple(objects.values()) for name, objects in outputs.items()}
    return found


def _release(
    roots: _Roots, ref: ContentObjectRef, receipt: Success, request: str, released: Released,
) -> Release | None:
    """The release of ``released``'s outputs from the newest receipt ``ref`` of an attempt of ``request``; None when it
    keeps none of them as a dataset."""
    from feedbax.contracts.effective_success import not_kept_form, releasable
    from feedbax.persistence.array_container import open_array_container

    store = roots.store
    outputs = [
        product for members in receipt.products.values() for product in members
        if releasable(product) and product.name in released.outputs
    ]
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
    released_receipt = receipt.model_copy(update={
        "products": not_kept_form(receipt.products, descriptors), "supersedes": ref,
    })
    raw = canonical_json_v2_bytes(released_receipt.model_dump(mode="json"))
    released_ref = ContentObjectRef((sha256(raw).hexdigest(), len(raw)))
    attempt = roots.ref(attempt_name := attempt_ref_name(receipt.attempt))
    if attempt is None or (held := read_attempt_ref(attempt)).receipt != ref:
        raise ValueError("its result is not its attempt's newest receipt")
    refs = [RefEntry(name=attempt_name, before=attempt, after=attempt_value(released_ref, held.accepted))]
    if (found := roots.ref(name := run_ref_name(request))) is not None:
        if read_store_closure_ref(found) == StoreClosureRef(roots=(ReceiptRoot(receipt=ref),)):
            refs.append(RefEntry(
                name=name, before=found,
                after=StoreClosureRef(roots=(ReceiptRoot(receipt=released_ref),)).model_dump(mode="json"),
            ))
    return Release(
        attempt=receipt.attempt, request=request, label=released.label, kept=ref, released=released_ref,
        descriptors=tuple(descriptors.values()), output=tuple(output), refs=tuple(refs),
    )


def _write_release(store: ImmutableArtifactBlobProvider, closures: ReceiptClosure, release: Release) -> None:
    """Store the release's descriptor objects and its receipt, read again from the Store. Raises when the Store no
    longer gives the planned receipt."""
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


# The commit


def apply_retirement(
    planned: Planned, plan_id: str, *, reason: str | None = None, command: RetirementCommand | None = None,
    source: str, keep_removed: Days,
) -> RetirementRecord:
    """Commit ``planned`` under the Store lock, after computing the plan again there from the same selection and
    roots. What it removes goes to the trash, which holds it for ``keep_removed``; with none, it is deleted at once.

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
        record = commit(
            store, current.plan, source=source, reason=reason, command=command,
            act="retirement" if planned.selection.releases is None else "release",
            selectors=planned.selection.selectors, keep_removed=keep_removed,
        )
    forget_removed(store, record.plan.objects, planned.summaries)
    return record


def forget_removed(
    store: ImmutableArtifactBlobProvider, removed: Iterable[ContentObjectRef], summaries: ReceiptSummaries,
) -> None:
    """After a removal from ``store`` committed, outside the Store lock: bring the record up to date and delete the
    summaries of the receipts among ``removed`` that no ref names any more."""
    summaries.sync(store)
    summaries.forget({ref.sha256 for ref in removed})


def commit(
    store: ImmutableArtifactBlobProvider, plan: RetirementPlan, *, source: str, reason: str | None,
    command: RetirementCommand | None, act: Literal["retirement", "release", "collection"],
    selectors: tuple[str, ...], keep_removed: Days, recorded: Callable[[], None] = lambda: None,
) -> RetirementRecord:
    """Write the record of ``plan`` and remove what it lists, through the trash; the caller holds the Store lock and
    computed ``plan`` under it, and calls `forget_removed` once it is released. ``recorded`` is
    called once the removal is recorded, before any file is removed. The one place Store bytes are removed."""
    closures = ReceiptClosure(store).committed(CommittedResults(store))
    for release in plan.releases:
        _write_release(store, closures, release)
    record = RetirementRecord(
        retired_at=datetime.now(UTC), source=source, act=act, reason=reason, command=command,
        selectors=selectors, plan=plan, shared=plan.shared,
    )
    ref = store.store_object(canonical_json_v2_bytes(record.model_dump(mode="json")))
    remover = Remover(store.root, ref.sha256, keep=keep_removed.days > 0)
    remover.open()
    value = StoreClosureRef(roots=(ref,)).model_dump(mode="json")
    for name in (f"{RETIRED_REFS}/{ref.sha256}", RETIRING_REF):
        if not store.compare_and_swap_ref(name, expected=None, replacement=value):
            raise RetirementRefused((Refusal(f"refs/{name}", "is already set"),))
    recorded()
    phases.mark("apply write", releases=len(plan.releases))
    _remove_roots(store, record)
    _remove_files(store, record, remover, (*record.plan.objects, *record.plan.unreferenced))
    store.compare_and_swap_ref(RETIRING_REF, expected=value, replacement=None)
    phases.mark("apply remove", objects=len(record.plan.objects) + len(record.plan.unreferenced))
    return record


def _remove_roots(store: ImmutableArtifactBlobProvider, record: RetirementRecord) -> None:
    """Make each retired ref absent, or restore what it superseded, and drop the retired attempts' manifest rows; safe
    to repeat."""
    plan = record.plan
    for item in plan.subjects:
        for entry in item.refs:
            store.compare_and_swap_ref(entry.name, expected=entry.before, replacement=entry.after)
            _prune(store.root / "refs", store._ref_path(entry.name).parent)
    rows = [row for item in plan.subjects if not isinstance(item, Release) for row in item.manifest_rows]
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


def _remove_files(
    store: ImmutableArtifactBlobProvider, record: RetirementRecord, remover: Remover,
    objects: Sequence[ContentObjectRef],
) -> None:
    """Remove ``objects``, the files of the retired attempts and the leftovers the record lists."""
    root = store.root
    aside = () if record.plan.set_aside is None else record.plan.set_aside.files
    store.journal(*(f"objects/{ref.sha256}" for ref in objects))
    for path in (
        *(file.path for item in record.plan.attempts for file in item.files),
        *(file.path for file in aside),
        *(content_object_relative_path(ref.sha256).as_posix() for ref in objects),
        *(file.path for file in record.plan.leftovers),
    ):
        remover.remove(path)
    for digest in record.plan.damage:
        clear_damage(store, digest)
    remover.close()
    for item in record.plan.attempts:
        for file in item.files:
            if file.path.startswith("checkpoints/"):
                _prune(root / "checkpoints", (root / file.path).parent)
    for file in sorted(aside, key=lambda file: -file.path.count("/")):
        _prune(root, (root / file.path).parent)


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
    aside = None if plan.set_aside is None else {
        "requests": list(plan.set_aside.requests),
        "removes": [
            *(_entry("ref", f"refs/{entry.name}", len(_encode_store_document(entry.before))) for entry in plan.set_aside.refs),
            *(_entry("file", file.path, file.size) for file in plan.set_aside.files),
            *(_entry("manifest row", f"index/feedbax.sqlite#manifests/{row}", None) for row in plan.set_aside.manifest_rows),
        ],
    }
    removes = [
        *(_object(ref) for ref in (*plan.objects, *plan.unreferenced)),
        *(_entry("file", file.path, file.size) for file in plan.leftovers),
        *(_entry("retention record", f"retention/index.json#{key}", None) for key in plan.import_roots),
        *(damage(digest) for digest in plan.damage),
    ]
    every = [
        *removes, *(entry for item in attempts for entry in item["removes"]), *(aside["removes"] if aside else ()),
    ]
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
        **({"set_aside": aside} if aside else {}),
        "removes": removes,
        "keeps": [_object(ref) for ref in shared],
    }


# Records


def retirement_record(store: ImmutableArtifactBlobProvider, name: str) -> RetirementRecord | None:
    """The retirement record at ``refs/retired/<name>``, or None when there is none."""
    path = store._ref_path(f"{RETIRED_REFS}/{name}")
    try:
        value = read_ref_file(store, f"{RETIRED_REFS}/{name}", path)[1]
    except FileNotFoundError:
        return None
    (ref,) = read_store_closure_ref(value).roots
    assert isinstance(ref, ContentObjectRef)
    return RetirementRecord.model_validate(strict_json_loads(store.get_object(ref)))


def _records(store: ImmutableArtifactBlobProvider) -> Iterator[tuple[str, RetirementRecord]]:
    directory = store.root / "refs" / RETIRED_REFS
    try:
        names = sorted(os.listdir(directory))
    except FileNotFoundError:
        return
    for name in names:
        if not name.startswith(".") and (record := retirement_record(store, name)) is not None:
            yield name, record


def retirement_records(store: ImmutableArtifactBlobProvider) -> tuple[tuple[str, RetirementRecord], ...]:
    """Every retirement of the Store, by record digest, oldest first."""
    return tuple(sorted(_records(store), key=lambda item: item[1].retired_at))


def retirement_of(store: ImmutableArtifactBlobProvider, attempt: str) -> RetirementRecord | None:
    """The record of the retirement that removed ``attempt``, if one did."""
    summaries = ReceiptSummaries.studio()
    if (found := summaries.removal(summaries.sync(store), attempt)) is None:
        return None
    return retirement_record(store, found[0].removeprefix(f"{RETIRED_REFS}/"))


def unfinished_retirement(store: ImmutableArtifactBlobProvider) -> RetirementRecord | None:
    path = store._ref_path(RETIRING_REF)
    if not os.path.lexists(path):
        return None
    (ref,) = read_store_closure_ref(read_ref_file(store, RETIRING_REF, path)[1]).roots
    assert isinstance(ref, ContentObjectRef)
    return RetirementRecord.model_validate(strict_json_loads(store.get_object(ref)))


def finish_retirement(
    store: ImmutableArtifactBlobProvider, *, documents: Sequence[DocumentRoot] = (),
    bindings: Sequence[JobBinding] = (), summaries: ReceiptSummaries | None = None,
) -> RetirementRecord | None:
    """Finish a retirement whose commit was interrupted, from its record. Every step makes something absent, so
    repeating one is safe; an object that a root now holds is kept."""
    summaries = summaries if summaries is not None else ReceiptSummaries(None)
    with store._exclusive_lock(create=False), inspect_without_recording():
        record = unfinished_retirement(store)
        if record is None:
            return None
        value = read_ref_file(store, RETIRING_REF, store._ref_path(RETIRING_REF))[1]
        (ref,) = read_store_closure_ref(value).roots
        assert isinstance(ref, ContentObjectRef)
        _remove_roots(store, record)
        roots = _Roots(store, summaries)
        refusals: list[Refusal] = []
        _summarise_committed(roots, refusals)
        listed = (*record.plan.objects, *record.plan.unreferenced)
        held = _held(
            roots, {ref.sha256 for ref in listed},
            retired=frozenset(item.attempt for item in record.plan.attempts), retired_receipts={}, labels={},
            remaining=frozenset(ref.sha256 for ref in roots.results.attempt_refs().values()), owned_refs=set(),
            named_refs=sorted({f"held/{item.request}" for item in record.plan.attempts if item.request}),
            owned_manifest_rows=set(), documents=documents, bindings=bindings,
            after={},
        )
        refusals.extend(held.refusals)
        if refusals:
            raise RetirementRefused(tuple(refusals))
        since = record.retired_at.timestamp()
        removed = [item for item in listed if item.sha256 not in held.objects and not _written_since(store, item, since)]
        _remove_files(store, record, Remover.resumed(store.root, ref.sha256), removed)
        store.compare_and_swap_ref(RETIRING_REF, expected=value, replacement=None)
    forget_removed(store, removed, summaries)
    return record


@dataclass(frozen=True)
class RemovalRoots:
    """What a removal of Store bytes holds beside the Store's own roots, and what refuses it. Every removal reads them
    here: `feedbax store retire`, a release of kept outputs and a collection."""

    documents: tuple[DocumentRoot, ...]
    bindings: tuple[JobBinding, ...]
    host: tuple[str, ...]
    """Why the Host could not say which of its jobs may still run."""
    refusals: tuple[Refusal, ...]
    """Why no removal can be made now."""
    finished: RetirementRecord | None
    """The unfinished retirement it finished."""


def removal_roots(
    store: ImmutableArtifactBlobProvider, project: Project, regions: StoredRegionResolver, host: BindingSource,
    summaries: ReceiptSummaries,
) -> RemovalRoots:
    """The roots of a removal from ``store`` that its project's documents and the Host's jobs name, and the refusals of
    `ready_for_removal`."""
    bindings, host_errors = job_bindings(host, store)
    documents, document_errors = document_roots(project, regions)
    refusals, finished = ready_for_removal(
        store, documents=documents, bindings=bindings, errors=(*document_errors, *host_errors), summaries=summaries,
    )
    return RemovalRoots(documents, bindings, host_errors, refusals, finished)


def ready_for_removal(
    store: ImmutableArtifactBlobProvider, *, documents: Sequence[DocumentRoot], bindings: Sequence[JobBinding],
    errors: Sequence[str], summaries: ReceiptSummaries,
) -> tuple[tuple[Refusal, ...], RetirementRecord | None]:
    """What refuses every removal from ``store``, and the unfinished retirement it finished. Each of ``errors``, why
    something that holds the Store's bytes (a document, the Host's jobs) could not be read, refuses. Without those, an
    unfinished retirement is finished first, and refuses only when finishing it is refused."""
    if errors:
        return tuple(Refusal("project", error) for error in errors), None
    if unfinished_retirement(store) is None:
        return (), None
    try:
        return (), finish_retirement(store, documents=documents, bindings=bindings, summaries=summaries)
    except RetirementRefused as refused:
        return refused.refusals, None


def _written_since(store: ImmutableArtifactBlobProvider, ref: ContentObjectRef, since: float) -> bool:
    """Whether the object at ``ref`` was written, or written again, after ``since``: a writer may have stored it
    again between an interrupted removal and its finish."""
    try:
        return store.object_path(ref).lstat().st_mtime > since
    except FileNotFoundError:
        return False


def no_committed_receipt(store: ImmutableArtifactBlobProvider, attempt: str) -> str:
    """Why ``attempt`` has no committed receipt, naming the retirement that removed it if one did."""
    record = retirement_of(store, attempt)
    if record is None:
        return f"No committed receipt for attempt {attempt!r}"
    return (
        f"No committed receipt for attempt {attempt!r}: it was retired on {record.retired_at.isoformat()} "
        f"({record.why})"
    )
