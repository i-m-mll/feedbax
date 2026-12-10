"""Store custody for recorded execution evidence and its immutable inputs."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator, Mapping
from dataclasses import dataclass
from functools import cached_property, partial
from typing import TYPE_CHECKING, Any

from pydantic import TypeAdapter

from feedbax.contracts.artifact_custody import ContentObjectRef, ContentTreeRef
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.code_validity import (
    AttemptProvenance, CheckpointComputation, CheckpointEvidence, CheckpointEvidenceRoot, CodeTrace, ComputationUnavailable,
    ExecutionEvidenceRef, ObservationGeneration, ReceiptEvidence, SourceSnapshot, StoredCodeTrace, StoredReceiptEvidence,
)
from feedbax.contracts.computation_validity import ComputationPrograms, ComputationTrace
from feedbax.contracts.store_closure import StoreClosureRef, read_store_closure_ref

if TYPE_CHECKING:
    from feedbax.contracts.effective_success import Success
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider


class StagedEvidenceMissing(ValueError):
    """An exact execution scope no longer has provisional Store custody."""


_OBSERVED_FIELDS = ("registry", "files", "environment", "indeterminate", "indeterminate_files")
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


def read_result_provenance(store: ImmutableArtifactBlobProvider, receipt: Success) -> AttemptProvenance | None:
    record = _result_record(store, receipt)
    return record.provenance if record is not None else None


def execution_evidence_identity(ref: ExecutionEvidenceRef) -> tuple:
    if isinstance(ref, CheckpointEvidenceRoot):
        return ref.evidence.sha256, ref.attempt, ref.completed_updates
    return (ref.sha256,)


def _resolve_checkpoint(
    store: ImmutableArtifactBlobProvider, root: CheckpointEvidenceRoot,
) -> tuple[CheckpointEvidence, list[tuple[ContentObjectRef, ObservationGeneration]], ComputationTrace | None]:
    endpoint = CheckpointEvidence.model_validate_json(store.get_object(root.evidence))
    if (endpoint.attempt, endpoint.completed_updates) != (root.attempt, root.completed_updates):
        raise ValueError("Checkpoint evidence differs from the exact attempt or coordinate")
    generations = []
    index = None
    ref = endpoint.generation
    while ref is not None:
        generation = ObservationGeneration.model_validate_json(store.get_object(ref))
        if generation.attempt != root.attempt or (index is not None and generation.index != index):
            raise ValueError("Observation generation differs from its checkpoint ancestry")
        generations.append((ref, generation))
        index = generation.index - 1
        ref = generation.previous

    computation = None
    if isinstance(proof := endpoint.computation, CheckpointComputation):
        programs = ComputationPrograms.model_validate_json(store.get_object(proof.programs))
        computation = ComputationTrace(
            **dict(programs), completed_steps=proof.completed_steps, prefix=proof.prefix,
        )
    return endpoint, generations, computation


@dataclass(frozen=True)
class EvidenceSegment:
    """One execution's decoded evidence, without the executions it continues from."""

    attempt: str
    provenance: AttemptProvenance
    objects: tuple[ContentObjectRef, ...]
    trace: Mapping[str, Any]
    """The fields of its CodeTrace."""

    @property
    def prefixes(self) -> tuple[ExecutionEvidenceRef, ...]:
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
    store: ImmutableArtifactBlobProvider, ref: ExecutionEvidenceRef, *, sources: SourceReader | None = None,
) -> EvidenceSegment:
    sources_of = sources or partial(read_sources, store)
    if isinstance(ref, ContentObjectRef):
        return _record_segment(store, ref, _stored_evidence(store, ref), sources_of)
    endpoint, generations, computation = _resolve_checkpoint(store, ref)
    objects = [ref.evidence]
    rosters = []
    observations = {}
    for generation_ref, generation in generations:
        roster = sources_of(generation.sources)
        rosters.append(roster)
        objects.extend((
            generation_ref, *((generation.sources,) if generation.sources is not None else ()),
            *(source.content for source in roster),
        ))
    sources = {item.path: item for roster in reversed(rosters) for item in roster}
    for _, generation in reversed(generations):
        observations.update((key, value) for key in _OBSERVED_FIELDS if (value := getattr(generation, key)) is not None)
    if isinstance(endpoint.computation, CheckpointComputation):
        objects.append(endpoint.computation.programs)
    return EvidenceSegment(endpoint.attempt, endpoint.provenance, tuple(objects), {
        "sources": tuple(sorted(sources.values(), key=lambda item: (item.path.scope, item.path.path))),
        **observations,
        "computation": computation,
        "computation_unavailable": (
            endpoint.computation if isinstance(endpoint.computation, ComputationUnavailable) else None
        ),
        "prefixes": endpoint.prefixes,
    })


def _record_segment(
    store: ImmutableArtifactBlobProvider, ref: ContentObjectRef, record: StoredReceiptEvidence,
    sources_of: SourceReader | None = None,
) -> EvidenceSegment:
    roster = record.trace.sources
    sources = (sources_of or partial(read_sources, store))(roster)
    return EvidenceSegment(
        record.attempt, record.provenance,
        (ref, *((roster,) if roster is not None else ()), *(source.content for source in sources)),
        dict(record.trace) | {"sources": sources},
    )


def read_execution_evidence(store: ImmutableArtifactBlobProvider, ref: ExecutionEvidenceRef) -> ReceiptEvidence:
    return read_evidence_segment(store, ref).evidence()


def execution_evidence_objects(
    store: ImmutableArtifactBlobProvider, root: ExecutionEvidenceRef,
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
    refs: tuple[ExecutionEvidenceRef, ...], read: Callable[[ExecutionEvidenceRef], T],
    prefixes: Callable[[T], tuple[ExecutionEvidenceRef, ...]],
) -> Iterator[T]:
    """Read each distinct execution reachable from ``refs`` once."""
    pending = list(refs)
    visited = set()
    while pending:
        ref = pending.pop()
        identity = execution_evidence_identity(ref)
        if identity in visited:
            continue
        visited.add(identity)
        item = read(ref)
        yield item
        pending.extend(prefixes(item))


def _prefix_objects(
    store: ImmutableArtifactBlobProvider, prefixes: tuple[ExecutionEvidenceRef, ...],
    *, record: StoredReceiptEvidence | None = None,
) -> Iterator[ContentObjectRef]:
    def read(ref: ExecutionEvidenceRef) -> EvidenceSegment:
        nonlocal record
        if record is None:
            return read_evidence_segment(store, ref)
        assert isinstance(ref, ContentObjectRef)
        held, record = record, None
        return _record_segment(store, ref, held)

    for segment in walk_evidence(prefixes, read, lambda segment: segment.prefixes):
        yield from segment_objects(store, segment)


def _staged_ref(attempt: str) -> str:
    return f"execution/staged/{attempt}"


def _references(
    store: ImmutableArtifactBlobProvider, ref: ContentObjectRef, evidence: StoredReceiptEvidence,
) -> tuple[ContentObjectRef, ...]:
    unique: dict[str, ContentObjectRef] = {}
    for item in _prefix_objects(store, (ref,), record=evidence):
        if unique.setdefault(item.sha256, item) != item:
            raise ValueError("Conflicting execution evidence content identities")
    return tuple(unique.values())


def _staged_value(store: ImmutableArtifactBlobProvider, ref: ContentObjectRef, evidence: StoredReceiptEvidence) -> dict:
    return StoreClosureRef(roots=_references(store, ref, evidence)).model_dump(mode="json")


def store_execution_evidence(store: ImmutableArtifactBlobProvider, evidence: ReceiptEvidence) -> ContentObjectRef:
    roster = store_source_roster(store, evidence.trace.sources)
    record = StoredReceiptEvidence(
        attempt=evidence.attempt, provenance=evidence.provenance,
        trace=StoredCodeTrace(**(dict(evidence.trace) | {"sources": roster})),
    )
    return store.store_object(canonical_json_v2_bytes(record.model_dump(mode="json")))


def stage_evidence(
    store: ImmutableArtifactBlobProvider, evidence: ReceiptEvidence | Callable[[], ReceiptEvidence],
    *, scope: str | None = None,
) -> ContentObjectRef:
    with store._exclusive_lock():
        if callable(evidence):
            evidence = evidence()
        ref = store_execution_evidence(store, evidence)
        record = _stored_evidence(store, ref)
        if not store.compare_and_swap_ref(_staged_ref(scope or evidence.attempt), expected=None,
                                          replacement=_staged_value(store, ref, record)):
            raise ValueError("This execution already has staged evidence")
    return ref


def read_staged_evidence(
    store: ImmutableArtifactBlobProvider, attempt: str, ref: ContentObjectRef, *, scope: str | None = None,
) -> ReceiptEvidence:
    with store._exclusive_lock():
        staged = store.read_ref(_staged_ref(scope or attempt))
        if staged is None:
            raise StagedEvidenceMissing("The execution has no staged evidence")
        evidence = _stored_evidence(store, ref)
        if evidence.attempt != attempt or staged != _staged_value(store, ref, evidence):
            raise ValueError("Execution evidence differs from the recorded attempt and its Store root")
    return _materialize_evidence(store, evidence)


def release_staged_evidence(
    store: ImmutableArtifactBlobProvider, attempt: str, *, scope: str | None = None,
) -> None:
    _release_ref(store, _staged_ref(scope or attempt))


def stage_checkpoint_evidence(
    store: ImmutableArtifactBlobProvider, attempt: str, *roots: ContentObjectRef | ContentTreeRef,
) -> None:
    """Retain checkpoint evidence until an authenticated durable owner takes custody."""
    name = f"execution/checkpoints/{attempt}"
    with store._exclusive_lock():
        expected = store.read_ref(name)
        retained = list(read_store_closure_ref(expected).roots) if expected is not None else []
        for root in roots:
            if root not in retained:
                retained.append(root)
        replacement = StoreClosureRef(roots=tuple(retained)).model_dump(mode="json")
        if not store.compare_and_swap_ref(name, expected=expected, replacement=replacement):
            raise ValueError("Staged checkpoint evidence moved during publication")


def release_checkpoint_evidence(store: ImmutableArtifactBlobProvider, attempt: str) -> None:
    _release_ref(store, f"execution/checkpoints/{attempt}")


def _release_ref(store: ImmutableArtifactBlobProvider, name: str) -> None:
    with store._exclusive_lock():
        expected = store.read_ref(name)
        if expected is not None and not store.compare_and_swap_ref(name, expected=expected, replacement=None):
            raise ValueError("Staged execution evidence moved before release")


def verify_execution_replay(receipt: Success, expected: ContentObjectRef | None) -> None:
    if receipt.evidence != expected:
        raise ValueError("Published attempt has different execution evidence")
