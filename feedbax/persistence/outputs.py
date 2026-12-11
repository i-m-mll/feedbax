"""Resolve a read of a step's output to its bytes, a job that will make them, or a refusal.

One function, ``resolve``, for every kind. It looks, in order, in the producer's receipts (newest first, while they bind
the current receipt's inputs), in a Train's publications, in Host scratch for an item a receipt marks not kept, and
in what the Host says it is running. It imports no project package, so the backend and the Host both call it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from pydantic import JsonValue

from feedbax.contracts.artifact_custody import ContentObjectRef, ContentTreeRef
from feedbax.contracts.effective_success import (
    BoundMember, CheckpointModelSourceEvidence, CheckpointPublicationSource, CheckpointSeriesValue,
    EvaluationSubjectValue, HeldTrainSubject, NotKeptProduct, Selection, Success, TerminalTrainSubject,
    success_content_ref,
)
from feedbax.contracts.outputs import declared_output
from feedbax.contracts.refusal import (
    NoSuchOutput, OutputNotKept, OutputUnreadable, ProducerChanged, ProducerHasNoResult, Refusal, UpdateNotSaved,
)
from feedbax.contracts.request_refs import (
    ContentRef, LastMember, Name, ProductRef, RequestId, UpdateSeriesMember, is_synthesized_model_product,
)
from feedbax.contracts.rollout import ResolvedRolloutMember
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.train_job import TrainJobCheckpoint, TrainJobEntry, held_train_attempt, read_named_train_job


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
    from feedbax.persistence.method_checkpoint import verify_method_checkpoint_content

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
                manifest = verify_method_checkpoint_content(store.store, checkpoint.pointer, checkpoint.content)
                files = {file.relative_path: file.object for file in store.store.get_tree(checkpoint.content.tree).files}
            except (OSError, ValueError):
                results.append(OutputUnreadable(producer=read.producer, output=f"{read.role}/{update}"))
                continue
            product = model_product(manifest)
            results.append(Bound(
                product.name, product.content, product.descriptor, InStore(), CheckpointModelSourceEvidence(
                    producer=entry.request, publication=CheckpointPublicationSource(
                        pointer=checkpoint.pointer, transaction=files[checkpoint.pointer.manifest_relative_path],
                        train_binding=entry.binding,
                    ),
                ), update,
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


def can_still_publish(
    read: Read, results: tuple[Resolved, ...], store: SuccessView, host: HostFacts, *, resumable: bool,
) -> bool:
    """Whether a Train's lineage can still publish every item ``read`` did not bind: a job of it is live, or its
    newest attempt can resume (``resumable``), and each such update is past the newest it published; its last Model
    is always still to come."""
    if read.producer not in host.jobs and not resumable:
        return False
    if not isinstance(read.items, Updates):
        return True
    reached = max(train_publications(store, read.producer, host.attempts.get(read.producer)).updates, default=-1)
    return all(
        update > reached for update, result in zip(read.items.updates, results, strict=True)
        if not isinstance(result, Bound)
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


def checkpoint_read(reference: object) -> Read | None:
    """The read of a reference that names a Train's checkpoints: its updates, or its last; None for any other."""
    from feedbax.contracts.rollout_request import evaluation_checkpoint_coordinates

    if not isinstance(reference, ProductRef) or is_synthesized_model_product(reference):
        return None
    if (coordinates := evaluation_checkpoint_coordinates(reference)) is not None:
        return Read(reference.request_id, "checkpoint", Updates(coordinates))
    if isinstance(reference.select, LastMember):
        return Read(reference.request_id, "checkpoint", Last())
    return None


def series_gaps(reference: object) -> bool:
    """Whether a reference's updates allow gaps: a series records an update not saved as a gap."""
    return isinstance(reference, ProductRef) and isinstance(reference.select, UpdateSeriesMember)


def checkpoint_pin(
    read: Read, results: tuple[Resolved, ...], store: SuccessView, *, gaps: bool = False,
) -> HeldTrainSubject | TerminalTrainSubject | Pending | Refusal:
    """What a consumer of a Train's checkpoints binds from ``resolve(read)``: the publications of the updates it
    names, or the terminal Model of the receipt for ``Last``; the job to wait on while one is pending; else the first
    refusal. With ``gaps``, an update not saved is left out, as a series records it."""
    if (pending := next((result for result in results if isinstance(result, Pending)), None)) is not None:
        return pending
    refusals = [
        result for result in results
        if isinstance(result, Refusal) and not (gaps and isinstance(result, UpdateNotSaved))
    ]
    bound = [result for result in results if isinstance(result, Bound)]
    if refusals or not bound:
        return (refusals or [result for result in results if isinstance(result, Refusal)])[0]
    if isinstance(read.items, Last):
        (only,) = bound
        assert isinstance(only.evidence, Selection)
        return store.terminal_train_subject_at(only.evidence.receipt, read.producer)
    sources = []
    for item in bound:
        if not isinstance(item.evidence, CheckpointModelSourceEvidence):
            raise ValueError(f"Update {item.update} of {read.producer} is held only by its receipt")
        sources.append(item.evidence)
    return HeldTrainSubject(
        producer=sources[0].producer, checkpoints=tuple(source.publication for source in sources),
    )


def bound_member(key: Name, bound: Bound) -> BoundMember:
    """The input member a consumer's receipt records for one bound item, with its evidence."""
    evidence = bound.evidence
    if isinstance(evidence, Selection):
        return BoundMember(
            key=key, content=bound.content, descriptor=bound.descriptor, selection=evidence,
            kept=isinstance(bound.where, InStore),
        )
    return BoundMember(key=key, content=bound.content, descriptor=bound.descriptor, checkpoint_model=evidence)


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
