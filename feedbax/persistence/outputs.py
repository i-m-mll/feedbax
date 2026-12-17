"""Resolve a read of a step's output to its bytes, a job that will make them, or a refusal.

One function, ``resolve``, for every kind. It looks, in order, in the producer's current receipt, which states its
whole result, in a Train's publications, in Host scratch for an item a receipt marks not kept, and
in what the Host says it is running. It imports no project package, so the backend and the Host both call it.
"""

from __future__ import annotations

import hashlib

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal, assert_never

from pydantic import JsonValue

from feedbax.contracts.artifact_custody import ContentObjectRef, ContentTreeRef
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.effective_success import (
    CHECKPOINT_SERIES_MEDIA_TYPE, BoundMember, CheckpointModelSourceEvidence, CheckpointPublicationSource,
    CheckpointSeriesValue, EvaluationClosure, EvaluationGap, EvaluationSubjectValue,
    HeldTrainSubject, Product, ReceiptProduct, RequestObject, Selection, Success,
    TerminalTrainSubject, custody_chain, last_checkpoint, success_content_ref,
)
from feedbax.contracts.dataset import OutputNotKept
from feedbax.contracts.outputs import SUMMARY, Custody, Produces, custody, declared_output
from feedbax.contracts.refusal import (
    NoSuchOutput, OutputUnreadable, ProducerChanged, ProducerHasNoResult, Refusal, UpdateNotSaved,
)
from feedbax.contracts.request_refs import (
    BestRank, ContentRef, LastMember, Name, ProductRef, RequestId, UpdateSeriesMember, is_synthesized_model_product,
)
from feedbax.contracts.rollout import ResolvedRolloutMember
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.train_job import TrainJob, held_train_job_ref, held_train_tip, read_publication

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

    @property
    def named(self) -> tuple[Name, ...] | None:
        """The items the read names, by name: its names, or the one item of an output that has one; None when only
        the result says which items it reads."""
        if isinstance(self.items, Names):
            return self.items.names
        output = declared_output(self.producer, self.role)
        if isinstance(self.items, Last) and output is not None and output.items == "one":
            return (output.item or self.role,)
        return None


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
    (live or ended), the Trains whose newest attempt can resume, the digests of not-kept outputs its scratch holds,
    and the run manifest digest each succeeded Train attempt's job receipt recorded."""

    jobs: Mapping[RequestId, HostJob] = field(default_factory=dict)
    attempts: Mapping[RequestId, str] = field(default_factory=dict)
    scratch: frozenset[str] = frozenset()
    resumable: frozenset[RequestId] = frozenset()
    receipts: Mapping[str, str] = field(default_factory=dict)

    @staticmethod
    def merged(facts: Iterable[HostFacts]) -> HostFacts:
        jobs: dict[RequestId, HostJob] = {}
        attempts: dict[RequestId, str] = {}
        scratch: set[str] = set()
        resumable: set[RequestId] = set()
        receipts: dict[str, str] = {}
        for each in facts:
            jobs.update(each.jobs)
            attempts.update(each.attempts)
            scratch.update(each.scratch)
            resumable.update(each.resumable)
            receipts.update(each.receipts)
        return HostFacts(jobs, attempts, frozenset(scratch), frozenset(resumable), receipts)

    def json(self) -> dict[str, Any]:
        return {
            "jobs": {
                request: {"id": job.id, "produces": list(job.produces) if job.produces is not None else None}
                for request, job in self.jobs.items()
            },
            "attempts": dict(self.attempts),
            "scratch": sorted(self.scratch),
            "resumable": sorted(self.resumable),
            "receipts": dict(self.receipts),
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
            resumable=frozenset(value["resumable"]),
            receipts=dict(value["receipts"]),
        )


@dataclass(frozen=True)
class Publications:
    """What a Train's lineage published, as the summaries record indexes its chain: each update's publication (the
    newer, for an update a continuation published again), read from the Store only when asked for."""

    store: ImmutableArtifactBlobProvider = field(repr=False, compare=False)
    lineage: tuple[tuple[ContentObjectRef, int], ...]
    """Each publication, newest first, with the update it saved."""

    @cached_property
    def last(self) -> TrainJob | None:
        """The newest publication of the lineage: its last checkpoint."""
        return read_publication(self.store, self.lineage[0][0]) if self.lineage else None

    @cached_property
    def updates(self) -> frozenset[int]:
        """Every update the lineage saved."""
        return frozenset(update for _, update in self.lineage)

    def at(self, update: int) -> TrainJob | None:
        """The publication that saved ``update``, verified to name it; None when the lineage saved none."""
        ref = next((ref for ref, saved in self.lineage if saved == update), None)
        if ref is None:
            return None
        job = read_publication(self.store, ref)
        if job.recovery.pointer.completed_updates != update:
            raise ValueError("A Train publication names an update other than the one its summary records")
        return job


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
    reading = read_result(store, current, host)
    return tuple(_named(read.role, name, reading) for name in names)


type ItemState = Literal["kept", "held", "not_kept"]
"""Whether the Store keeps an output, or the Store does not and the Host holds it or does not."""


@dataclass(frozen=True)
class Item:
    """One output of a result, as readers read it."""

    role: Name
    product: ReceiptProduct
    """The output in its attempt's newest form."""
    state: ItemState


def _state(product: ReceiptProduct, host: HostFacts | None) -> ItemState:
    if isinstance(product, Product):
        return "kept"
    return "held" if host is not None and product.recorded.sha256 in host.scratch else "not_kept"


class ResultReading:
    """What a result is, as readers read it: its newest receipt, which states every output the result has, made by
    its attempt or restated from the result it added to, and where each one's bytes are."""

    def __init__(self, view: SuccessView, ref: ContentObjectRef, receipt: Success, host: HostFacts | None) -> None:
        self.view = view
        self.ref = ref
        """The newest receipt of the result's attempt: the receipt that states each item."""
        self.receipt = receipt
        self._items = {
            (role, product.name): Item(role, product, _state(product, host))
            for role, products in receipt.products.items() for product in products
        }

    def item(self, role: Name, name: Name) -> Item | None:
        """Item ``name`` of output ``role``; None when the result has none."""
        return self._items.get((role, name))

    def items(self, role: Name | None = None) -> Iterator[Item]:
        """Every item of the result, of output ``role`` when given, in the order its receipt lists them."""
        return (item for item in self._items.values() if role is None or item.role == role)

    def named(self, role: Name, names: Sequence[Name]) -> tuple[Item, ...]:
        """Each of ``names`` of output ``role``; raises ValueError for a name the result does not have."""
        found = []
        for name in names:
            if (item := self.item(role, name)) is None:
                raise ValueError(f"Product role {role!r} has no member {name!r}")
            found.append(item)
        return tuple(found)

    def kept_bytes(self) -> int:
        """The bytes the Store keeps of the result: the sizes of its kept items, whatever their role."""
        return sum(item.product.recorded.size for item in self._items.values() if item.state == "kept")

    @cached_property
    def custody(self) -> tuple[ContentObjectRef, ...]:
        """The newest receipt's earlier custody receipts, newest first: the same attempt in other forms."""
        return tuple(ref for ref, _ in custody_chain(self.ref, self.receipt, self.view.held_receipt))[1:]


def read_result(view: SuccessView, ref: ContentObjectRef, host: HostFacts | None = None) -> ResultReading:
    """The reading of the result whose receipt is ``ref``, or one of its attempt's custody receipts; ``host`` says what
    the Host's scratch holds of the outputs the Store does not keep. The one reader of an output's state."""
    receipt = view.read_receipt(ref)
    if (newest := view.attempt_ref(receipt.attempt)) not in (None, ref):
        assert newest is not None
        ref, receipt = newest, view.read_receipt(newest)
    return ResultReading(view, ref, receipt, host)


def unmade(
    produces: Produces, reading: ResultReading, settles: Callable[[Name], bool] = lambda name: False,
) -> dict[str, bool | None] | None:
    """What a later attempt of ``reading``'s result makes, of ``produces`` (what the result's step keeps and what its
    readers name); None when the result has each. The one question to the reading for each such output: kept, held,
    or neither (stated not kept and not held, or not stated). The result lacks an output that is neither; one stated
    not kept for which ``settles`` is true counts as had, since a reservation settles whether the Host still holds it.
    A result that lacks one is made again for every output it does not keep, and its receipt restates the rest. A name
    in ``produces`` is had when the reading has it, a prefix when it has an output under it; an output not made stays
    only below a prefix still to be made. An Evaluate's ``summary`` is made by every attempt."""
    if not produces:
        return None
    states = {item.product.name: item.state for item in reading.items()}
    if all(_not_made(produces, name) for name in _left(produces, {
        name for name, state in states.items() if state != "not_kept" or settles(name)
    })):
        return None
    return {SUMMARY: Custody.KEPT.stored, **_left(produces, {name for name, state in states.items() if state == "kept"})}


def _not_made(produces: Produces, name: str) -> bool:
    return custody(produces, name) is Custody.NOT_MADE


def _left(produces: Produces, had: Collection[str]) -> dict[str, bool | None]:
    """``produces`` less the outputs ``had`` names, and the entries not made that no prefix left still covers."""
    left = {
        name: value for name, value in produces.items()
        if _not_made(produces, name)
        or not (any(item.startswith(name) for item in had) if name.endswith("/") else name in had)
    }
    return {
        name: value for name, value in left.items()
        if not _not_made(produces, name) or any(
            prefix.endswith("/") and name.startswith(prefix) and not _not_made(produces, prefix) for prefix in left
        )
    }


def _named(role: Name, name: Name, reading: ResultReading) -> Resolved:
    producer = reading.receipt.request.id
    if (item := reading.item(role, name)) is None:
        return NoSuchOutput(producer=producer, output=f"{role}/{name}")
    evidence = Selection(receipt=reading.ref, member=name)
    product = item.product
    match item.state:
        case "kept":
            return Bound(name, product.recorded, product.descriptor, InStore(), evidence)
        case "held":
            return Bound(name, product.recorded, product.descriptor, InScratch(), evidence)
        case "not_kept":
            return OutputNotKept(producer=producer, outputs=(f"{role}/{name}",))
        case unreachable:
            assert_never(unreachable)


def _updates(
    read: Read, store: SuccessView, ref: ContentObjectRef | None, receipt: Success | None, job: HostJob | None,
    newest: str | None,
) -> tuple[Resolved, ...]:
    from feedbax.persistence.checkpoint_publication import model_product

    assert isinstance(read.items, Updates)
    published = train_publications(store, read.producer, newest, receipt=receipt)
    terminal = last_checkpoint(receipt) if receipt is not None else None
    saved = sorted({*published.updates, *((terminal.update,) if terminal is not None else ())})
    results: list[Resolved] = []
    for update in read.items.updates:
        if (found := published.at(update)) is not None:
            try:
                manifest, source = _publication(store.store, found)
            except (OSError, ValueError):
                results.append(OutputUnreadable(producer=read.producer, output=f"{read.role}/{update}"))
                continue
            product = model_product(manifest)
            results.append(Bound(
                product.name, product.content, product.descriptor, InStore(),
                CheckpointModelSourceEvidence(producer=found.request, publication=source), update,
            ))
        elif terminal is not None and terminal.update == update and ref is not None:
            product = terminal.model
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
    read: Read, results: tuple[Resolved, ...], store: SuccessView, host: HostFacts, *, gaps: bool = False,
) -> bool:
    """Whether a Train's lineage can still publish what ``read`` waits on: it has no receipt (a request with one is
    complete, once the Host has recorded the job that wrote it), a job of it is live or its newest attempt can resume,
    and each update it did not bind is past the newest the lineage published; its last Model is always still to come.
    With ``gaps``, an unbound update at or below the newest published is a gap closed by the newest attempt once it has
    ended, so it waits while a job of the lineage is live or any unbound update is past the newest published."""
    live = read.producer in host.jobs
    if store.authored_ref(read.producer) is not None:
        return live
    if not live and read.producer not in host.resumable:
        return False
    if not isinstance(read.items, Updates):
        return True
    last = train_publications(store, read.producer, host.attempts.get(read.producer)).last
    reached = last.recovery.pointer.completed_updates if last is not None else -1
    unbound = [
        update for update, result in zip(read.items.updates, results, strict=True) if not isinstance(result, Bound)
    ]
    if gaps:
        return read.producer in host.jobs or any(update > reached for update in unbound)
    return all(update > reached for update in unbound)


def _publication(
    store: ImmutableArtifactBlobProvider, job: TrainJob,
) -> tuple[MethodCheckpointManifest, CheckpointPublicationSource]:
    """A published checkpoint's verified manifest and the evidence a reader records of it."""
    from feedbax.persistence.method_checkpoint import verify_method_checkpoint_content

    checkpoint = job.recovery
    manifest = verify_method_checkpoint_content(store, checkpoint.pointer, checkpoint.content)
    files = {file.relative_path: file.object for file in store.get_tree(checkpoint.content.tree).files}
    return manifest, CheckpointPublicationSource(
        pointer=checkpoint.pointer, transaction=files[checkpoint.pointer.manifest_relative_path],
        train_binding=job.binding,
    )


def train_publications(
    store: SuccessView, request: RequestId, attempt: str | None, *, receipt: Success | None = None,
) -> Publications:
    """Every update a Train's lineage published, whichever attempt published it and wherever that attempt ran: a
    walk of one chain of publications.

    The chain starts from the newest of: the newest publication of the attempt the Host names (its live or latest),
    of the attempt of the request's receipt, and the publication the Store holds for the request. ``receipt`` is the
    request's current receipt, when the caller has read it.
    """
    if receipt is None and (ref := store.authored_ref(request)) is not None:
        receipt = store.read_receipt(ref)
    tips = [
        tip for tip in (
            *(held_train_job_ref(store.store, start) for start in (attempt, receipt.attempt if receipt else None)
              if start is not None),
            held_train_tip(store.store, request),
        ) if tip is not None
    ]
    from feedbax.persistence.receipt_summaries import ReceiptSummaries

    summaries = ReceiptSummaries.studio()
    named = {tip.sha256 for tip in tips}
    chains: list[tuple[tuple[tuple[ContentObjectRef, int], ...], frozenset[str]]] = []
    for tip in tips:
        if not any(tip.sha256 in refs for _, refs in chains):
            lineage = summaries.lineage(store.store, tip)
            if summaries.publication(store.store, tip)[1] != request:
                raise ValueError("A Train attempt's publication names a different request")
            chains.append((lineage, frozenset(ref.sha256 for ref, _ in lineage)))
    newest = next(
        (chain for chain, refs in chains if refs >= named), chains[0][0] if chains else (),
    )
    return Publications(store.store, newest)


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


def operation_of(payload: Mapping, request: str) -> Mapping:
    """The operation of the light launch ``payload`` (`feedbax.host.light_jobs.LightDelivery`, as stored) that answers
    ``request``."""
    for operation in payload["operations"]:
        if operation["request"]["id"] == request:
            return operation
    raise ValueError(f"The light job does not answer {request}.")


def launch_checkpoint(request: RequestId, payload: Mapping[str, Any]) -> tuple[Name, ProductRef | BestRank] | None:
    """The input role and reference by which a reader's launch names a Train's checkpoints: an Evaluate's subject from
    its typed binding, of whatever type, an Analyze's exact checkpoint input from its stored request; None for any
    other."""
    if request.startswith("evaluate:") and payload.get("canonical_request") is not None:
        from feedbax.persistence.canonical_evaluate import EvaluationRequestBinding

        reference = EvaluationRequestBinding.model_validate(payload["canonical_request"]).checkpoint
        return ("subject", reference) if reference is not None else None
    if request.startswith("analyze:") and "operations" in payload:
        from feedbax.contracts.effective_success import exact_model_checkpoint_input
        from feedbax.persistence.stored_request import read_stored_request

        stored = RequestObject.model_validate(operation_of(payload, request)["request"])
        if stored.id != request:
            raise ValueError("Analyze checkpoint request differs from its admitted request")
        exact = exact_model_checkpoint_input(
            read_stored_request(ImmutableArtifactBlobProvider(payload["manifest_root"]), stored),
        )
        return (exact[0], exact[2]) if exact is not None else None
    return None


def series_gaps(reference: object) -> bool:
    """Whether a reference's updates allow gaps: a series records an update not saved as a gap."""
    return isinstance(reference, ProductRef) and isinstance(reference.select, UpdateSeriesMember)


def checkpoint_pin(
    read: Read, results: tuple[Resolved, ...], store: SuccessView, *, gaps: bool = False, host: HostFacts | None = None,
) -> HeldTrainSubject | TerminalTrainSubject | Pending | Refusal:
    """What a consumer of a Train's checkpoints binds from ``resolve(read)``: the publications of the updates it
    names, or the terminal Model of the receipt for ``Last``; the job to wait on while one is pending; else the first
    refusal. With ``gaps``, an update not saved is a gap: the publications bind with the closure that shows the
    lineage will not publish the gaps, and without one the read is refused as the update not saved."""
    if (pending := next((result for result in results if isinstance(result, Pending)), None)) is not None:
        return pending
    unsaved = [result for result in results if gaps and isinstance(result, UpdateNotSaved)]
    refusals = [result for result in results if isinstance(result, Refusal) and result not in unsaved]
    bound = [result for result in results if isinstance(result, Bound)]
    if refusals or (not bound and not unsaved):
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
    closure = None
    if unsaved:
        assert isinstance(read.items, Updates)
        missing = tuple(
            update for update, result in zip(read.items.updates, results, strict=True) if isinstance(result, UpdateNotSaved)
        )
        closure = gap_closure(store, read.producer, missing, host)
        if isinstance(closure, Refusal):
            return closure
        if closure is None:
            return unsaved[0]
    return HeldTrainSubject(
        producer=sources[0].producer if sources else _train_request(store, read.producer, host),
        checkpoints=tuple(source.publication for source in sources), closure=closure,
    )


def result_pin(read: Read, results: tuple[Resolved, ...], store: SuccessView) -> ContentObjectRef | Pending | Refusal:
    """What a consumer of a producer's result binds from ``resolve(read)``: the receipt that states the result; the job
    to wait on while the producer has none; else the first refusal. A Synthesize's Model, a Train's dataset and the
    results a light run reads bind this way. An item ``read`` names that the Store does not keep, or that the result
    does not list, still binds the receipt: whether the run can read it is decided where it reads it."""
    if (pending := next((result for result in results if isinstance(result, Pending)), None)) is not None:
        return pending
    ref = store.authored_ref(read.producer)
    readable = (OutputNotKept, NoSuchOutput) if isinstance(read.items, Names) else (OutputNotKept,)
    refused = next((
        result for result in results
        if isinstance(result, Refusal) and (ref is None or not isinstance(result, readable))
    ), None)
    if refused is not None:
        return refused
    assert ref is not None
    return ref


def _train_request(store: SuccessView, producer: RequestId, host: HostFacts | None) -> RequestObject:
    """The request object of the Train ``producer``: its receipt's, or that of the newest entry of its lineage."""
    if (ref := store.authored_ref(producer)) is not None:
        return store.read_receipt(ref).request
    newest = host.attempts.get(producer) if host is not None else None
    last = train_publications(store, producer, newest).last
    if last is None:
        raise ValueError(f"Train {producer} has no publication")
    return last.request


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
    ``requested`` in order, each one checkpoint's member; the others are gaps, which ``closure`` accounts for. The
    checkpoints were read where they were bound, at admission and at assignment."""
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
        models.append(Product(name="model", content=item.content, descriptor=item.descriptor))
    value = CheckpointSeriesValue(requested=requested, gaps=gaps, models=tuple(models))
    ref = store.store_object(canonical_json_v2_bytes(value.model_dump(mode="json")))
    return BoundMember(
        key=key, content=ContentRef(sha256=ref.sha256, size=ref.size_bytes, media_type=CHECKPOINT_SERIES_MEDIA_TYPE),
        checkpoint_series=HeldTrainSubject(
            producer=producer, checkpoints=tuple(source.publication for source in sources if source is not None),
            closure=closure if gaps else None,
        ),
    )


def checkpoint_members(
    read: Read, results: tuple[Resolved, ...], key: Name, store: SuccessView, host: HostFacts | None, *, series: bool,
) -> tuple[tuple[BoundMember, ...], EvaluationClosure | None] | Pending | Refusal:
    """The input members of an exact checkpoint read with its ``results``: one per saved update in order, with the
    closure of a series' gaps (an update not saved is a gap of a series and a refusal of one update); or what it
    waits on; or the first refusal."""
    assert isinstance(read.items, Updates)
    gaps = tuple(
        update for update, result in zip(read.items.updates, results, strict=True)
        if series and isinstance(result, UpdateNotSaved)
    )
    refused = next((
        result for update, result in zip(read.items.updates, results, strict=True)
        if isinstance(result, Refusal) and update not in gaps
    ), None)
    if refused is not None:
        return refused
    if (pending := next((result for result in results if isinstance(result, Pending)), None)) is not None:
        return pending
    closure = gap_closure(store, read.producer, gaps, host) if gaps else None
    if isinstance(closure, Refusal):
        return closure
    if gaps and (closure is None or len(gaps) == len(read.items.updates)):
        return next(result for result in results if isinstance(result, UpdateNotSaved))
    return tuple(bound_member(key, result) for result in results if isinstance(result, Bound)), closure


def gap_closure(
    store: SuccessView, producer: RequestId, gaps: Sequence[int], host: HostFacts | None = None,
) -> EvaluationClosure | OutputUnreadable | None:
    """The evidence that a Train's lineage will not publish ``gaps``; None when the Store does not show it.

    A Train with a receipt closes with its terminal checkpoint and its run manifest, which enters the Store only when
    the Host's job receipt for that attempt recorded its digest and the file matches it; a file that differs is
    unreadable. One without a receipt closes, once its newest attempt has ended, with the newest update its lineage
    published, which closes only gaps below it; while a job of it is live there is no closure yet.
    """
    from feedbax.contracts.manifest import canonical_manifest_path, training_run_manifest_id
    from feedbax.persistence.evaluation_subject import terminal_train_subject_at, verify_train_terminal

    receipt_ref = store.authored_ref(producer)
    receipt = store.read_receipt(receipt_ref) if receipt_ref is not None else None
    newest = host.attempts.get(producer) if host is not None else None
    published = train_publications(store, producer, newest, receipt=receipt)
    try:
        if receipt_ref is not None and receipt is not None:
            stated = last_checkpoint(receipt)
            if stated is None:
                return None
            terminal = stated.occurrence
            terminal_train_subject_at(store.store, receipt_ref, producer)
            found = published.at(stated.update)
            if found is None:
                return None
            _, source = _publication(store.store, found)
            if source.occurrence != terminal.provenance:
                return None
            path = canonical_manifest_path(
                "TrainingRunManifest", training_run_manifest_id(receipt.attempt), root=store.store.root,
            )
            recorded = host.receipts.get(receipt.attempt) if host is not None else None
            if recorded is None or not path.is_file():
                return None
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != recorded:
                return OutputUnreadable(producer=producer, output="receipt")
            manifest = store.store.store_object(raw)
            verify_train_terminal(store.store, manifest, source, stated.update)
            return EvaluationClosure(kind="completion", checkpoint=source, receipt=manifest)
        last = published.last
        if (host is not None and producer in host.jobs) or last is None or max(gaps) > (
            last.recovery.pointer.completed_updates
        ):
            return None
        _, source = _publication(store.store, last)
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
