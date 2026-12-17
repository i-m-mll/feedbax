"""Store custody for recorded execution evidence and its immutable inputs, and for what an execution stages before
its receipt exists."""

from __future__ import annotations

import os
from collections.abc import Callable, Hashable, Iterator, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from functools import cached_property, partial
from typing import TYPE_CHECKING, Any

from pydantic import TypeAdapter

from feedbax.contracts.artifact_custody import ContentObjectRef, ContentTreeRef
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.code_validity import (
    AttemptProvenance, CodeTrace, ReceiptEvidence, SourcePath, SourceSnapshot, StoredCodeTrace, StoredReceiptEvidence,
)
from feedbax.contracts.computation_validity import ComputationTrace
from feedbax.contracts.live_evaluate import live_point_scope
from feedbax.contracts.store_closure import StoreClosureRef, read_store_closure_ref

if TYPE_CHECKING:
    from feedbax.contracts.effective_success import Success
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider


class StagedEvidenceMissing(ValueError):
    """An exact execution scope no longer has provisional Store custody."""


_SOURCES = TypeAdapter(tuple[SourceSnapshot, ...])


def store_source_roster(
    store: ImmutableArtifactBlobProvider, sources: tuple[SourceSnapshot, ...],
) -> ContentObjectRef | None:
    if not sources:
        return None
    ordered = sorted(sources, key=lambda item: (item.path.scope, item.path.path))
    return store.store_object(canonical_json_v2_bytes([source.model_dump(mode="json") for source in ordered]))


def read_sources(
    store: ImmutableArtifactBlobProvider, roster: ContentObjectRef | None,
) -> tuple[SourceSnapshot, ...]:
    if roster is None:
        return ()
    sources = _SOURCES.validate_json(store.get_object(roster))
    paths = tuple((source.path.scope, source.path.path) for source in sources)
    if paths != tuple(sorted(set(paths))):
        raise ValueError("A source roster must state each path once in order.")
    return sources


def _stored_evidence(store: ImmutableArtifactBlobProvider, ref: ContentObjectRef) -> StoredReceiptEvidence:
    return StoredReceiptEvidence.model_validate_json(store.get_object(ref))


def _materialize_evidence(store: ImmutableArtifactBlobProvider, record: StoredReceiptEvidence) -> ReceiptEvidence:
    return ReceiptEvidence(
        attempt=record.attempt, provenance=record.provenance,
        trace=CodeTrace(**(dict(record.trace) | {"sources": read_sources(store, record.trace.sources)})),
    )


def _result_record(store: ImmutableArtifactBlobProvider, receipt: Success) -> StoredReceiptEvidence | None:
    if receipt.evidence is None:
        return None
    evidence = _stored_evidence(store, receipt.evidence)
    if evidence.attempt != receipt.attempt:
        raise ValueError("Receipt evidence belongs to a different attempt.")
    return evidence


def read_result_evidence(store: ImmutableArtifactBlobProvider, receipt: Success) -> ReceiptEvidence | None:
    record = _result_record(store, receipt)
    return None if record is None else _materialize_evidence(store, record)


type RecordedFile = tuple[SourcePath, str | None, bool]
"""A file a trace recorded: its path, the sha256 recorded for it (None when none was), and whether its read was
recorded as indeterminate. A file can be recorded with a digest and as indeterminate."""


def recorded_files(store: ImmutableArtifactBlobProvider, receipt: Success) -> frozenset[RecordedFile]:
    """Each file outside the ``feedbax`` scope that the receipt's evidence, and the evidence it continues, recorded."""
    record = _result_record(store, receipt)
    if record is None:
        return frozenset()
    assert receipt.evidence is not None

    def read(ref: ContentObjectRef) -> StoredReceiptEvidence:
        return record if ref == receipt.evidence else _stored_evidence(store, ref)

    found: set[RecordedFile] = set()
    for item in walk_evidence((receipt.evidence,), read, lambda item: item.trace.prefixes):
        found |= trace_files(item.trace)
    return frozenset(item for item in found if item[0].scope != "feedbax")


def trace_files(trace: CodeTrace | StoredCodeTrace) -> frozenset[RecordedFile]:
    """Each file one trace recorded, in any scope."""
    indeterminate = set(trace.indeterminate_files)
    paths = {file.path for file in trace.files}
    return frozenset({
        *((file.path, file.sha256, file.path in indeterminate) for file in trace.files),
        *((path, None, True) for path in indeterminate - paths),
    })


def read_result_provenance(store: ImmutableArtifactBlobProvider, receipt: Success) -> AttemptProvenance | None:
    record = _result_record(store, receipt)
    return record.provenance if record is not None else None


@dataclass(frozen=True)
class EvidenceSegment:
    """One execution's decoded evidence, without the executions it continues from."""

    attempt: str
    provenance: AttemptProvenance
    record: tuple[ContentObjectRef, ...]
    """The stored evidence, and its source list when it has one."""
    trace: Mapping[str, Any]
    """The fields of its CodeTrace."""

    def __getstate__(self) -> dict[str, Any]:
        """The fields, which a pickle holds without `code`, made from them again."""
        return {name: value for name, value in self.__dict__.items() if name != "code"}

    @property
    def objects(self) -> tuple[ContentObjectRef, ...]:
        """The evidence, its source list and the sources that names."""
        return (*self.record, *(source.content for source in self.trace["sources"]))

    @property
    def prefixes(self) -> tuple[ContentObjectRef, ...]:
        return self.trace["prefixes"]

    @cached_property
    def code(self) -> Hashable:
        """What the execution ran: its registry bindings, the files and sources it read with their contents, and its
        environment. Two executions that ran the same code in the same environment have equal values."""
        trace = self.trace
        return (
            trace["registry"], trace["files"], tuple(sorted(trace["environment"].items())),
            trace["indeterminate"], trace.get("indeterminate_files", ()),
            tuple((source.path, source.content) for source in trace["sources"]),
        )

    def evidence(self) -> ReceiptEvidence:
        return ReceiptEvidence(attempt=self.attempt, provenance=self.provenance, trace=CodeTrace(**self.trace))


type SourceReader = Callable[[ContentObjectRef | None], tuple[SourceSnapshot, ...]]
"""Decodes a source list; a reader that reads many executions passes one that decodes each list once."""


def read_evidence_segment(
    store: ImmutableArtifactBlobProvider, ref: ContentObjectRef, *, sources: SourceReader | None = None,
) -> EvidenceSegment:
    return _record_segment(store, ref, _stored_evidence(store, ref), sources or partial(read_sources, store))


def _record_segment(
    store: ImmutableArtifactBlobProvider, ref: ContentObjectRef, record: StoredReceiptEvidence,
    sources_of: SourceReader | None = None,
) -> EvidenceSegment:
    roster = record.trace.sources
    sources = (sources_of or partial(read_sources, store))(roster)
    return EvidenceSegment(
        record.attempt, record.provenance,
        (ref, *((roster,) if roster is not None else ())),
        dict(record.trace) | {"sources": sources},
    )


def read_execution_evidence(store: ImmutableArtifactBlobProvider, ref: ContentObjectRef) -> ReceiptEvidence:
    return read_evidence_segment(store, ref).evidence()


def execution_evidence_objects(
    store: ImmutableArtifactBlobProvider, root: ContentObjectRef,
) -> Iterator[ContentObjectRef]:
    yield from _prefix_objects(store, (root,))


def receipt_evidence_objects(store: ImmutableArtifactBlobProvider, receipt: Success) -> Iterator[ContentObjectRef]:
    if receipt.evidence is not None:
        record = _result_record(store, receipt)
        yield from _prefix_objects(store, (receipt.evidence,), record=record)


def _computation_objects(
    store: ImmutableArtifactBlobProvider, computation: ComputationTrace | None,
) -> Iterator[ContentObjectRef]:
    from feedbax.persistence.receipt_content import tree_objects

    if computation is not None:
        for reference in computation.content_references():
            if isinstance(reference, ContentTreeRef):
                yield from tree_objects(store, reference)
            else:
                yield reference


def segment_objects(store: ImmutableArtifactBlobProvider, segment: EvidenceSegment) -> Iterator[ContentObjectRef]:
    """The objects one execution's evidence needs, apart from its prefixes."""
    yield from segment.objects
    yield from _computation_objects(store, segment.trace["computation"])


def walk_evidence[T](
    refs: tuple[ContentObjectRef, ...], read: Callable[[ContentObjectRef], T],
    prefixes: Callable[[T], tuple[ContentObjectRef, ...]],
) -> Iterator[T]:
    """Read each distinct execution reachable from ``refs`` once."""
    pending = list(refs)
    visited = set()
    while pending:
        ref = pending.pop()
        if ref.sha256 in visited:
            continue
        visited.add(ref.sha256)
        item = read(ref)
        yield item
        pending.extend(prefixes(item))


def _prefix_objects(
    store: ImmutableArtifactBlobProvider, prefixes: tuple[ContentObjectRef, ...],
    *, record: StoredReceiptEvidence | None = None,
) -> Iterator[ContentObjectRef]:
    def read(ref: ContentObjectRef) -> EvidenceSegment:
        nonlocal record
        if record is None:
            return read_evidence_segment(store, ref)
        assert isinstance(ref, ContentObjectRef)
        held, record = record, None
        return _record_segment(store, ref, held)

    for segment in walk_evidence(prefixes, read, lambda segment: segment.prefixes):
        yield from segment_objects(store, segment)


def _staged_ref(scope: str) -> str:
    return f"execution/staged/{scope}"


def _references(
    store: ImmutableArtifactBlobProvider, ref: ContentObjectRef, evidence: StoredReceiptEvidence,
) -> tuple[ContentObjectRef, ...]:
    unique: dict[str, ContentObjectRef] = {}
    for item in _prefix_objects(store, (ref,), record=evidence):
        if unique.setdefault(item.sha256, item) != item:
            raise ValueError("Conflicting execution evidence content identities")
    return tuple(unique.values())


def store_execution_evidence(store: ImmutableArtifactBlobProvider, evidence: ReceiptEvidence) -> ContentObjectRef:
    roster = store_source_roster(store, evidence.trace.sources)
    record = StoredReceiptEvidence(
        attempt=evidence.attempt, provenance=evidence.provenance,
        trace=StoredCodeTrace(**(dict(evidence.trace) | {"sources": roster})),
    )
    return store.store_object(canonical_json_v2_bytes(record.model_dump(mode="json")))


def _add_roots(
    store: ImmutableArtifactBlobProvider, name: str, roots: tuple[ContentObjectRef | ContentTreeRef, ...],
) -> None:
    with store._exclusive_lock():
        expected = store.read_ref(name)
        retained = list(read_store_closure_ref(expected).roots) if expected is not None else []
        for root in roots:
            if root not in retained:
                retained.append(root)
        replacement = StoreClosureRef(roots=tuple(retained)).model_dump(mode="json")
        if not store.compare_and_swap_ref(name, expected=expected, replacement=replacement):
            raise ValueError("Staged execution output moved while it was being named")


def stage_outputs(
    store: ImmutableArtifactBlobProvider, scope: str, *outputs: ContentObjectRef | ContentTreeRef,
) -> None:
    """Name what an execution stored before its receipt exists under the execution's staged ref, which holds it until
    publication or the job's end. Call it in the locked section that stores the outputs."""
    _add_roots(store, _staged_ref(scope), outputs)


def staged_outputs(store: ImmutableArtifactBlobProvider, scope: str) -> tuple[object, ...]:
    """What the execution's staged ref names, outputs and evidence alike; the caller holds the Store lock."""
    staged = store.read_ref(_staged_ref(scope))
    if staged is None:
        raise StagedEvidenceMissing("The execution has nothing staged")
    return read_store_closure_ref(staged).roots


def stage_evidence(
    store: ImmutableArtifactBlobProvider, evidence: ReceiptEvidence | Callable[[], ReceiptEvidence],
    *, scope: str | None = None,
) -> ContentObjectRef:
    with store._exclusive_lock():
        if callable(evidence):
            evidence = evidence()
        ref = store_execution_evidence(store, evidence)
        _add_roots(store, _staged_ref(scope or evidence.attempt), _references(store, ref, _stored_evidence(store, ref)))
    return ref


def require_attempt_evidence(store: ImmutableArtifactBlobProvider, attempt: str, ref: ContentObjectRef) -> None:
    """Require the execution evidence ``ref`` to be ``attempt``'s."""
    if _stored_evidence(store, ref).attempt != attempt:
        raise ValueError("Execution evidence belongs to a different attempt.")


def read_staged_evidence(
    store: ImmutableArtifactBlobProvider, attempt: str, ref: ContentObjectRef, *, scope: str | None = None,
) -> ReceiptEvidence:
    with store._exclusive_lock():
        staged = staged_outputs(store, scope or attempt)
        evidence = _stored_evidence(store, ref)
        if evidence.attempt != attempt or any(item not in staged for item in _references(store, ref, evidence)):
            raise ValueError("Execution evidence differs from the recorded attempt and what it staged")
    return _materialize_evidence(store, evidence)


def release_staged(store: ImmutableArtifactBlobProvider, scope: str) -> None:
    """Release the execution's staged ref, at its publication or when what it staged is not wanted."""
    _release_ref(store, _staged_ref(scope))


def release_job_staging(store: ImmutableArtifactBlobProvider, job: str) -> None:
    """Release every staged ref of the job: its own, its live Evaluate points' and its checkpoints' evidence. What
    only they named is left for a collection to remove."""
    points = live_point_scope(job, "")
    with ExitStack() as locked:
        try:
            locked.enter_context(store._exclusive_lock(create=False))
        except FileNotFoundError:
            return  # A Store with no lock has never been written, so nothing is staged in it.
        try:
            entries = os.listdir(store.root / "refs" / "execution" / "staged")
        except FileNotFoundError:
            entries = []
        for name in (
            _staged_ref(job), _checkpoint_ref(job),
            *(_staged_ref(entry) for entry in entries if entry.startswith(points)),
        ):
            _release_ref(store, name)


def _checkpoint_ref(attempt: str) -> str:
    return f"execution/checkpoints/{attempt}"


def stage_checkpoint_evidence(
    store: ImmutableArtifactBlobProvider, attempt: str, *roots: ContentObjectRef | ContentTreeRef,
) -> None:
    """Retain checkpoint evidence until an authenticated durable owner takes custody."""
    _add_roots(store, _checkpoint_ref(attempt), roots)


def release_checkpoint_evidence(store: ImmutableArtifactBlobProvider, attempt: str) -> None:
    _release_ref(store, _checkpoint_ref(attempt))


def _release_ref(store: ImmutableArtifactBlobProvider, name: str) -> None:
    with store._exclusive_lock():
        expected = store.read_ref(name)
        if expected is not None and not store.compare_and_swap_ref(name, expected=expected, replacement=None):
            raise ValueError("Staged execution evidence moved before release")


def verify_execution_replay(receipt: Success, expected: ContentObjectRef | None) -> None:
    if receipt.evidence != expected:
        raise ValueError("Published attempt has different execution evidence")
