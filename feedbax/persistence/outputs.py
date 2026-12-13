"""Resolve a read of a step's output to its bytes, a job that will make them, or a refusal.

One function, ``resolve``, for every kind. It looks, in order, in the producer's receipts (newest first, while they bind
the current receipt's inputs), in a Train's publications, in Host scratch for an item a receipt marks not kept, and
in what the Host says it is running. It imports no project package, so the backend and the Host both call it.
"""

from __future__ import annotations

import hashlib

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal, assert_never

from pydantic import JsonValue

from feedbax.contracts.artifact_custody import ContentObjectRef, ContentTreeRef
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.effective_success import (
    CHECKPOINT_SERIES_MEDIA_TYPE, BoundMember, CheckpointModelSourceEvidence, CheckpointPublicationSource,
    CheckpointSeriesValue, EvaluationClosure, EvaluationGap, EvaluationSubjectValue,
    AttemptLink, HeldTrainSubject, Product, ReceiptProduct, RequestObject, Selection, Succession, Success,
    TerminalTrainSubject, custody_chain, success_content_ref, successor,
)
from feedbax.contracts.dataset import OutputNotKept
from feedbax.contracts.outputs import declared_output
from feedbax.contracts.refusal import (
    NoSuchOutput, OutputUnreadable, ProducerChanged, ProducerHasNoResult, Refusal, UpdateNotSaved,
)
from feedbax.contracts.request_refs import (
    BestRank, ContentRef, LastMember, Name, ProductRef, RequestId, UpdateSeriesMember, is_synthesized_model_product,
)
from feedbax.contracts.rollout import ResolvedRolloutMember
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.train_job import TrainJobCheckpoint, TrainJobEntry, held_train_attempt, train_lineage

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
    reading = read_result(store, current, host)
    return tuple(_named(read.role, name, reading) for name in names)


def result_chain[L: AttemptLink](
    ref: ContentObjectRef, link: L, read: Callable[[ContentObjectRef], L | None],
    newest: Callable[[str], tuple[ContentObjectRef, L] | None],
) -> Iterator[tuple[ContentObjectRef, L]]:
    """``link``, an attempt's newest receipt at ``ref``, and then the newest receipt of each earlier attempt of its
    result (the same request on the same inputs) in turn: the attempts that made its outputs, newest first. An attempt
    leaves its result through its first receipt, whose ``supersedes`` names the receipt it replaced; a later receipt of
    the same attempt (a release or Keep Result) supersedes the attempt's own (`successor`). ``read`` gives a receipt's
    link, None when the Store does not hold it; ``newest`` an attempt's newest receipt with its link, None when the
    Store commits none."""
    while True:
        yield ref, link
        while True:
            if (older := link.supersedes) is None or (found := read(older)) is None:
                return
            match successor(link, found):
                case Succession.CUSTODY:
                    link = found
                case Succession.SAME_RESULT:
                    assert found.attempt is not None
                    if (latest := newest(found.attempt)) is None:
                        return
                    ref, link = latest
                    break
                case Succession.PAST:
                    return
                case unreachable:
                    assert_never(unreachable)


type ItemState = Literal["kept", "held", "not_kept"]
"""Whether the Store keeps an output, or the Store does not and the Host holds it or does not."""


@dataclass(frozen=True)
class Item:
    """One output of a result, as readers read it."""

    role: Name
    holder: ContentObjectRef
    """The receipt that states it: the newest receipt of the attempt that made it."""
    attempt: str
    product: ReceiptProduct
    """The output in its attempt's newest form."""
    state: ItemState


def _state(product: ReceiptProduct, host: HostFacts | None) -> ItemState:
    if isinstance(product, Product):
        return "kept"
    return "held" if host is not None and product.recorded.sha256 in host.scratch else "not_kept"


class ResultReading:
    """What a result is, as readers read it: which outputs it has, the receipt that states each, and where each one's
    bytes are. Its attempts are read newest first and only as far as a question needs: asking for one item reads the
    attempts down to the one that made it."""

    def __init__(self, view: SuccessView, ref: ContentObjectRef, receipt: Success, host: HostFacts | None) -> None:
        self.view = view
        self.ref = ref
        """The newest receipt of the result's newest attempt."""
        self.receipt = receipt
        self._host = host

        def newest(attempt: str) -> tuple[ContentObjectRef, Success] | None:
            return None if (at := view.attempt_ref(attempt)) is None else (at, view.read_receipt(at))

        self._attempts = result_chain(ref, receipt, view.held_receipt, newest)
        self._items: dict[tuple[Name, Name], Item] = {}
        self._order: list[Item] = []

    def _more(self) -> bool:
        """Read the next attempt; False when there is none."""
        if (found := next(self._attempts, None)) is None:
            return False
        holder, receipt = found
        for role, products in receipt.products.items():
            for product in products:
                if (role, product.name) not in self._items:
                    item = self._items[role, product.name] = Item(
                        role, holder, receipt.attempt, product, _state(product, self._host),
                    )
                    self._order.append(item)
        return True

    def item(self, role: Name, name: Name) -> Item | None:
        """Item ``name`` of output ``role``, from the newest attempt that made it; None when none did."""
        while (role, name) not in self._items and self._more():
            pass
        return self._items.get((role, name))

    def items(self, role: Name | None = None) -> Iterator[Item]:
        """Every item of the result, of output ``role`` when given: the newest attempt's in the order its receipt lists
        them, then each earlier attempt's that no later one made. Reads attempts as the iteration reaches them."""
        index = 0
        while True:
            while index < len(self._order):
                item = self._order[index]
                index += 1
                if role is None or item.role == role:
                    yield item
            if not self._more():
                return

    def named(self, role: Name, names: Sequence[Name]) -> tuple[Item, ...]:
        """Each of ``names`` of output ``role``; raises ValueError for a name no attempt made."""
        found = []
        for name in names:
            if (item := self.item(role, name)) is None:
                raise ValueError(f"Product role {role!r} has no member {name!r}")
            found.append(item)
        return tuple(found)

    def not_kept(self) -> bool:
        """Whether the newest receipt states an output the Store does not keep. It reads no earlier attempt, so that
        its cost does not grow with the result's history: an output only an earlier attempt made counts once a
        receipt states its whole result ([issue:60d2fcc])."""
        return any(not isinstance(product, Product) for products in self.receipt.products.values() for product in products)

    @cached_property
    def custody(self) -> tuple[ContentObjectRef, ...]:
        """The newest receipt's earlier custody receipts, newest first: the same attempt in other forms."""
        return tuple(ref for ref, _ in custody_chain(self.ref, self.receipt, self.view.held_receipt))[1:]


def read_result(view: SuccessView, ref: ContentObjectRef, host: HostFacts | None = None) -> ResultReading:
    """The reading of the result whose receipt is ``ref``, or one of its attempt's custody receipts; ``host`` says what
    the Host's scratch holds of the outputs the Store does not keep. The one reader of an output's state and of
    ``supersedes`` between attempts."""
    receipt = view.read_receipt(ref)
    if (newest := view.attempt_ref(receipt.attempt)) not in (None, ref):
        assert newest is not None
        ref, receipt = newest, view.read_receipt(newest)
    return ResultReading(view, ref, receipt, host)


def named_item(
    store: SuccessView, ref: ContentObjectRef, receipt: Success, role: Name, name: Name,
) -> tuple[ContentObjectRef, ReceiptProduct] | None:
    """Item ``name`` of output ``role`` of the result at ``ref`` with the receipt that states it (`read_result`)."""
    item = read_result(store, ref).item(role, name)
    return None if item is None else (item.holder, item.product)


def _named(role: Name, name: Name, reading: ResultReading) -> Resolved:
    producer = reading.receipt.request.id
    if (item := reading.item(role, name)) is None:
        return NoSuchOutput(producer=producer, output=f"{role}/{name}")
    evidence = Selection(receipt=item.holder, member=name)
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


def can_still_publish(
    read: Read, results: tuple[Resolved, ...], store: SuccessView, host: HostFacts, *, gaps: bool = False,
) -> bool:
    """Whether a Train's lineage can still publish what ``read`` waits on: it has no receipt (a request with one is
    complete), a job of it is live or its newest attempt can resume, and each update it did not bind is past the
    newest the lineage published; its last Model is always still to come. With ``gaps``, an unbound update at or
    below the newest published is a gap closed by the newest attempt once it has ended, so it waits while a job of the
    lineage is live or any unbound update is past the newest published."""
    if store.authored_ref(read.producer) is not None or (
        read.producer not in host.jobs and read.producer not in host.resumable
    ):
        return False
    if not isinstance(read.items, Updates):
        return True
    reached = max(train_publications(store, read.producer, host.attempts.get(read.producer)).updates, default=-1)
    unbound = [
        update for update, result in zip(read.items.updates, results, strict=True) if not isinstance(result, Bound)
    ]
    if gaps:
        return read.producer in host.jobs or any(update > reached for update in unbound)
    return all(update > reached for update in unbound)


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
            if lineage := train_lineage(store.store, request, start):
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


def launch_checkpoint(request: RequestId, payload: Mapping[str, Any]) -> tuple[Name, ProductRef | BestRank] | None:
    """The input role and reference by which a reader's launch names a Train's checkpoints: an Evaluate's subject from
    its typed binding, of whatever type, an Analyze's exact checkpoint input from its stored request; None for any
    other."""
    if request.startswith("evaluate:") and payload.get("canonical_request") is not None:
        from feedbax.persistence.canonical_evaluate import EvaluationRequestBinding

        reference = EvaluationRequestBinding.model_validate(payload["canonical_request"]).checkpoint
        return ("subject", reference) if reference is not None else None
    if request.startswith("analyze:") and "request" in payload:
        from feedbax.contracts.effective_success import exact_model_checkpoint_input
        from feedbax.persistence.stored_request import read_stored_request

        stored = RequestObject.model_validate(payload["request"])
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
    (entry, *_) = train_publications(store, producer, newest).attempts
    return entry.request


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
            recorded = host.receipts.get(receipt.attempt) if host is not None else None
            if recorded is None or not path.is_file():
                return None
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != recorded:
                return OutputUnreadable(producer=producer, output="receipt")
            manifest = store.store.store_object(raw)
            verify_train_terminal(store.store, manifest, source, terminal.clock.completed_updates)
            return EvaluationClosure(kind="completion", checkpoint=source, receipt=manifest)
        if (host is not None and producer in host.jobs) or not published.updates or max(gaps) > (
            last := max(published.updates)
        ):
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
