"""Resolve a read of a step's output to its bytes, a job that will make them, or a refusal.

One function, ``resolve``, for every kind. It looks, in order, in the producer's receipts (newest first, while they bind
the current receipt's inputs), in a Train's publications, in Host scratch for an item a receipt marks not kept, and
in what the Host says it is running. It imports no project package, so the backend and the Host both call it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import JsonValue

from feedbax.contracts.artifact_custody import ContentObjectRef, ContentTreeRef
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.effective_success import (
    CHECKPOINT_SERIES_MEDIA_TYPE, BoundMember, CheckpointModelSourceEvidence, CheckpointPublicationSource,
    CheckpointSeriesSourceEvidence, CheckpointSeriesValue, EvaluationClosure, EvaluationGap, EvaluationSubjectValue,
    NotKeptProduct, Selection, Success, success_content_ref,
)
from feedbax.contracts.outputs import declared_output
from feedbax.contracts.refusal import (
    NoSuchOutput, OutputNotKept, OutputUnreadable, ProducerChanged, ProducerHasNoResult, Refusal, UpdateNotSaved,
)
from feedbax.contracts.request_refs import ContentRef, Name, RequestId
from feedbax.contracts.rollout import ResolvedRolloutMember
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.train_job import TrainJobCheckpoint, TrainJobEntry, held_train_attempt, read_named_train_job

if TYPE_CHECKING:
    from feedbax.contracts.method_checkpoint import MethodCheckpointManifest


@dataclass(frozen=True)
class Names:
    names: tuple[Name, ...]


@dataclass(frozen=True)
class Updates:
    updates: tuple[int, ...]


@dataclass(frozen=True)
class Last:
    pass


type Items = Names | Updates | Last
"""Which items a read asks for, always stated: never "whatever is there"."""


@dataclass(frozen=True)
class Read:
    producer: RequestId
    role: Name
    items: Items


@dataclass(frozen=True)
class InStore:
    pass


@dataclass(frozen=True)
class InScratch:
    pass


type Evidence = Selection | CheckpointModelSourceEvidence
"""What a consumer's receipt records of a bound item: the receipt and member it was selected from, or the Train
publication that holds it."""


@dataclass(frozen=True)
class Bound:
    name: Name
    content: ContentRef
    descriptor: JsonValue
    where: InStore | InScratch
    evidence: Evidence
    update: int | None = None
    """The update, for an item of an output named by update."""


@dataclass(frozen=True)
class Pending:
    job: str
    """The job that is running or admitted and will publish the item."""


type Resolved = Bound | Pending | Refusal


@dataclass(frozen=True)
class HostJob:
    id: str
    produces: tuple[int, ...] | None
    """The updates a Train job will save; None for a job of another kind, which publishes all its outputs."""


@dataclass(frozen=True)
class HostFacts:
    """What the Host says, as plain data: its live or admitted job of each producer, its newest attempt of each Train
    (live or ended), and the digests of not-kept outputs its scratch holds."""

    jobs: Mapping[RequestId, HostJob] = field(default_factory=dict)
    attempts: Mapping[RequestId, str] = field(default_factory=dict)
    scratch: frozenset[str] = frozenset()

    @staticmethod
    def merged(facts: Iterable[HostFacts]) -> HostFacts:
        jobs: dict[RequestId, HostJob] = {}
        attempts: dict[RequestId, str] = {}
        scratch: set[str] = set()
        for each in facts:
            jobs.update(each.jobs)
            attempts.update(each.attempts)
            scratch.update(each.scratch)
        return HostFacts(jobs, attempts, frozenset(scratch))

    def json(self) -> dict[str, Any]:
        return {
            "jobs": {
                request: {"id": job.id, "produces": list(job.produces) if job.produces is not None else None}
                for request, job in self.jobs.items()
            },
            "attempts": dict(self.attempts),
            "scratch": sorted(self.scratch),
        }

    @staticmethod
    def from_json(value: Mapping[str, Any]) -> HostFacts:
        return HostFacts(
            jobs={
                request: HostJob(job["id"], tuple(job["produces"]) if job["produces"] is not None else None)
                for request, job in value["jobs"].items()
            },
            attempts=dict(value["attempts"]),
            scratch=frozenset(value["scratch"]),
        )


@dataclass(frozen=True)
class Publications:
    """What a Train's lineage published: its attempts' entries, newest first, and each update's checkpoint with the
    entry that published it."""

    attempts: tuple[TrainJobEntry, ...]
    updates: Mapping[int, tuple[TrainJobCheckpoint, TrainJobEntry]]


def resolve(
    read: Read, store: SuccessView, host: HostFacts | None = None, *,
    at: Mapping[RequestId, ContentObjectRef] = {},
) -> tuple[Resolved, ...]:
    """One result per item ``read`` asks for, in order. ``at`` pins a producer to the receipt a reviewed submission
    saw."""
    count = len(read.items.names) if isinstance(read.items, Names) else (
        len(read.items.updates) if isinstance(read.items, Updates) else 1
    )
    output = declared_output(read.producer, read.role)
    if output is None:
        return (NoSuchOutput(producer=read.producer, output=read.role),) * count
    current = store.authored_ref(read.producer)
    if read.producer in at and at[read.producer] != current:
        return (ProducerChanged(producer=read.producer),) * count
    job = host.jobs.get(read.producer) if host is not None else None
    receipt = store.read_receipt(current) if current is not None else None
    if isinstance(read.items, Updates):
        if output.items != "by_update":
            raise ValueError(f"Output {read.role!r} is not named by update")
        newest = host.attempts.get(read.producer, job.id if job is not None else None) if host is not None else None
        return _updates(read, store, current, receipt, job, newest)
    if receipt is None or current is None:
        return (Pending(job.id) if job is not None else ProducerHasNoResult(producer=read.producer),) * count
    if isinstance(read.items, Names):
        names = read.items.names
    elif members := receipt.products.get(read.role, ()):
        names = (members[-1].name,)
    else:
        return (Pending(job.id) if job is not None else NoSuchOutput(producer=read.producer, output=read.role),)
    return tuple(_named(read.role, name, store, current, receipt, host) for name in names)


def _named(
    role: Name, name: Name, store: SuccessView, ref: ContentObjectRef, receipt: Success, host: HostFacts | None,
) -> Resolved:
    while True:
        product = next((item for item in receipt.products.get(role, ()) if item.name == name), None)
        if product is not None:
            break
        older = receipt.supersedes
        if older is None:
            return NoSuchOutput(producer=receipt.request.id, output=f"{role}/{name}")
        previous = store.read_receipt(older)
        if previous.effective != receipt.effective:
            return NoSuchOutput(producer=receipt.request.id, output=f"{role}/{name}")
        ref, receipt = older, previous
    evidence = Selection(receipt=ref, member=name)
    if isinstance(product, NotKeptProduct):
        if host is not None and product.recorded.sha256 in host.scratch:
            return Bound(name, product.recorded, product.descriptor, InScratch(), evidence)
        return OutputNotKept(producer=receipt.request.id, outputs=(f"{role}/{name}",))
    return Bound(name, product.content, product.descriptor, InStore(), evidence)


def _updates(
    read: Read, store: SuccessView, ref: ContentObjectRef | None, receipt: Success | None, job: HostJob | None,
    newest: str | None,
) -> tuple[Resolved, ...]:
    from feedbax.persistence.checkpoint_publication import model_product

    assert isinstance(read.items, Updates)
    published = train_publications(store, read.producer, newest, receipt=receipt)
    terminal = (
        (receipt.continuation.clock.completed_updates, receipt.products["checkpoint"][-1])
        if receipt is not None and receipt.continuation is not None else None
    )
    saved = sorted({*published.updates, *((terminal[0],) if terminal is not None else ())})
    results: list[Resolved] = []
    for update in read.items.updates:
        if (found := published.updates.get(update)) is not None:
            checkpoint, entry = found
            try:
                manifest, source = _publication(store.store, checkpoint, entry)
            except (OSError, ValueError):
                results.append(OutputUnreadable(producer=read.producer, output=f"{read.role}/{update}"))
                continue
            product = model_product(manifest)
            results.append(Bound(
                product.name, product.content, product.descriptor, InStore(),
                CheckpointModelSourceEvidence(producer=entry.request, publication=source), update,
            ))
        elif terminal is not None and terminal[0] == update and ref is not None:
            product = terminal[1]
            results.append(Bound(
                product.name, product.recorded, product.descriptor, InStore(),
                Selection(receipt=ref, member=product.name), update,
            ))
        elif job is not None and job.produces is not None and update in job.produces:
            results.append(Pending(job.id))
        elif saved:
            results.append(UpdateNotSaved(
                producer=read.producer, updates=(update,), nearest=min(saved, key=lambda candidate: (abs(candidate - update), candidate)),
            ))
        else:
            results.append(Pending(job.id) if job is not None else ProducerHasNoResult(producer=read.producer))
    return tuple(results)


def _publication(
    store: ImmutableArtifactBlobProvider, checkpoint: TrainJobCheckpoint, entry: TrainJobEntry,
) -> tuple[MethodCheckpointManifest, CheckpointPublicationSource]:
    """A published checkpoint's verified manifest and the evidence a reader records of it."""
    from feedbax.persistence.method_checkpoint import verify_method_checkpoint_content

    manifest = verify_method_checkpoint_content(store, checkpoint.pointer, checkpoint.content)
    files = {file.relative_path: file.object for file in store.get_tree(checkpoint.content.tree).files}
    return manifest, CheckpointPublicationSource(
        pointer=checkpoint.pointer, transaction=files[checkpoint.pointer.manifest_relative_path],
        train_binding=entry.binding,
    )


def train_publications(
    store: SuccessView, request: RequestId, attempt: str | None, *, receipt: Success | None = None,
) -> Publications:
    """Every update a Train's lineage published, whichever attempt published it and wherever that attempt ran.

    The lineage starts from the newest of: the attempt the Host names (its live or latest), the attempt of the
    request's receipt, and the attempt whose entry the Store holds for the request; each entry's binding names the
    attempt it continues. ``receipt`` is the request's current receipt, when the caller has read it.
    """
    if receipt is None and (ref := store.authored_ref(request)) is not None:
        receipt = store.read_receipt(ref)
    lineages: list[tuple[TrainJobEntry, ...]] = []
    for start in (attempt, receipt.attempt if receipt is not None else None, held_train_attempt(store.store, request)):
        if start is not None and not any(start == entry.attempt for lineage in lineages for entry in lineage):
            if lineage := _lineage(store.store, request, start):
                lineages.append(lineage)
    attempts = {entry.attempt for lineage in lineages for entry in lineage}
    newest = next(
        (lineage for lineage in lineages if {entry.attempt for entry in lineage} == attempts),
        lineages[0] if lineages else (),
    )
    updates = {
        checkpoint.pointer.completed_updates: (checkpoint, entry)
        for entry in reversed(newest) for checkpoint in entry.checkpoints
    }
    return Publications(newest, updates)


def _lineage(store: ImmutableArtifactBlobProvider, request: RequestId, attempt: str | None) -> tuple[TrainJobEntry, ...]:
    """The entries of ``attempt`` and of each attempt it continues, newest first, as far as the Store holds them."""
    from feedbax.persistence.canonical_train import StoredTrainBinding

    lineage = []
    while attempt is not None:
        try:
            entry = read_named_train_job(store, attempt)
        except FileNotFoundError:
            break
        if entry.request.id != request:
            raise ValueError("A Train attempt's entry names a different request")
        binding = StoredTrainBinding.model_validate_json(store.get_object(entry.binding))
        if binding.request_id != request:
            raise ValueError("A Train attempt's binding names a different request")
        lineage.append(entry)
        attempt = binding.collected_resume or (binding.resume.run_id if binding.resume is not None else None)
    return tuple(lineage)


def bound_member(key: Name, bound: Bound) -> BoundMember:
    """The input member a consumer's receipt records for one bound item, with its evidence."""
    evidence = bound.evidence
    if isinstance(evidence, Selection):
        return BoundMember(
            key=key, content=bound.content, descriptor=bound.descriptor, selection=evidence,
            kept=isinstance(bound.where, InStore),
        )
    return BoundMember(key=key, content=bound.content, descriptor=bound.descriptor, checkpoint_model=evidence)


def series_member(
    store: ImmutableArtifactBlobProvider, key: Name, requested: tuple[int, ...], items: Sequence[BoundMember],
    closure: EvaluationClosure | None,
) -> BoundMember:
    """The input member a consumer's receipt records for a series of checkpoints: ``items`` are the saved updates of
    ``requested`` in order, each one checkpoint's member; the others are gaps, which ``closure`` accounts for."""
    from feedbax.persistence.checkpoint_publication import model_product, read_retained_checkpoint

    sources = [item.checkpoint_model for item in items]
    saved = tuple(source.publication.pointer.completed_updates for source in sources if source is not None)
    if not sources or not all(sources) or not set(saved) <= set(requested) or saved != tuple(
        update for update in requested if update in saved
    ):
        raise ValueError("A checkpoint series names checkpoints other than its saved updates in order")
    gaps = tuple(EvaluationGap(update=update, reason="checkpoint_unavailable") for update in requested if update not in saved)
    if gaps and closure is None:
        raise ValueError("A checkpoint series with gaps needs the closure of its Train's lineage")
    producer = sources[0].producer  # type: ignore[union-attr]
    models = []
    for item, source in zip(items, sources, strict=True):
        assert source is not None
        if source.producer != producer:
            raise ValueError("A checkpoint series names more than one Train")
        manifest, _ = read_retained_checkpoint(store, source.publication, producer)
        model = model_product(manifest)
        if (model.content, model.descriptor) != (item.content, item.descriptor):
            raise ValueError("A checkpoint differs from its retained model")
        models.append(model)
    value = CheckpointSeriesValue(requested=requested, gaps=gaps, models=tuple(models))
    ref = store.store_object(canonical_json_v2_bytes(value.model_dump(mode="json")))
    return BoundMember(
        key=key, content=ContentRef(sha256=ref.sha256, size=ref.size_bytes, media_type=CHECKPOINT_SERIES_MEDIA_TYPE),
        checkpoint_series=CheckpointSeriesSourceEvidence(
            producer=producer, checkpoints=tuple(source.publication for source in sources if source is not None),
            closure=closure if gaps else None,
        ),
    )


def gap_closure(
    store: SuccessView, producer: RequestId, gaps: Sequence[int], host: HostFacts | None = None,
) -> EvaluationClosure | None:
    """The evidence that a Train's lineage will not publish ``gaps``; None when the Store does not show it.

    A Train with a receipt closes with its terminal checkpoint and its run manifest. One without closes with the
    newest update its lineage published, which closes only gaps below it.
    """
    from feedbax.contracts.manifest import canonical_manifest_path, training_run_manifest_id
    from feedbax.persistence.evaluation_subject import terminal_train_subject_at, verify_train_terminal

    receipt_ref = store.authored_ref(producer)
    receipt = store.read_receipt(receipt_ref) if receipt_ref is not None else None
    newest = host.attempts.get(producer) if host is not None else None
    published = train_publications(store, producer, newest, receipt=receipt)
    try:
        if receipt_ref is not None and receipt is not None:
            terminal = receipt.continuation
            if terminal is None:
                return None
            terminal_train_subject_at(store.store, receipt_ref, producer)
            found = published.updates.get(terminal.clock.completed_updates)
            if found is None:
                return None
            _, source = _publication(store.store, *found)
            if source.occurrence != terminal.provenance:
                return None
            path = canonical_manifest_path(
                "TrainingRunManifest", training_run_manifest_id(receipt.attempt), root=store.store.root,
            )
            if not path.is_file():
                return None
            manifest = store.store.store_object(path.read_bytes())
            verify_train_terminal(store.store, manifest, source, terminal.clock.completed_updates)
            return EvaluationClosure(kind="completion", checkpoint=source, receipt=manifest)
        if not published.updates or max(gaps) > (last := max(published.updates)):
            return None
        _, source = _publication(store.store, *published.updates[last])
        return EvaluationClosure(kind="recovery", checkpoint=source)
    except (OSError, ValueError):
        return None


def bound_updates(store: ImmutableArtifactBlobProvider, member: BoundMember) -> tuple[RequestId, tuple[tuple[int, str], ...]] | None:
    """The Train and its updates a consumer's input bound, each with its Model's digest, in requested order; None for
    an input that bound no Train checkpoint."""
    if (single := member.checkpoint_model) is not None:
        return single.producer.id, ((single.publication.pointer.completed_updates, member.content.sha256),)
    if (series := member.checkpoint_series) is not None:
        ref = success_content_ref(member.content)
        assert isinstance(ref, ContentObjectRef)
        value = CheckpointSeriesValue.model_validate_json(store.get_object(ref))
        return series.producer.id, tuple(
            (update, model.content.sha256) for update, model in zip(value.updates, value.models, strict=True)
        )
    if (subject := member.evaluation_subject) is not None:
        resolved = EvaluationSubjectValue.model_validate(member.descriptor).resolved
        return subject.producer.id, tuple(
            (item.coordinate, item.model_tree) for item in (resolved.members if resolved is not None else ())
            if isinstance(item, ResolvedRolloutMember)
        )
    return None


def open_bound(
    bound: Bound, store: ImmutableArtifactBlobProvider, scratch: ImmutableArtifactBlobProvider | None,
) -> tuple[ImmutableArtifactBlobProvider, ContentObjectRef | ContentTreeRef]:
    """The provider that holds a bound item's bytes, and its reference there."""
    provider = store if isinstance(bound.where, InStore) else scratch
    if provider is None:
        raise ValueError("A bound item in Host scratch needs the scratch provider")
    return provider, success_content_ref(bound.content)
