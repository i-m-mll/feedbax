"""A Host job's inputs: where each input of a job comes from.

The launch spells a job's inputs in per-kind fields (a Train's ``start``, ``model_receipt`` and ``dataset_receipts``;
an Evaluate's ``terminal``, ``held``, ``synthesized`` and ``initial_model``; a light job's ``retained``, ``excluded``,
``checkpoints`` and ``closure``) beside its Host edges. Those fields are the stored encoding: a Train's binding is
copied into the Store. `decode` is their only reader and `encode` their only writer; every other reader matches on
`Input`.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, assert_never

from pydantic import BaseModel, TypeAdapter

from feedbax.contracts.artifact_custody import ContentBinding, ContentObjectRef
from feedbax.contracts.base import ParentRef, Provenance, StrictModel
from feedbax.contracts.effective_success import (
    BoundMember,
    CheckpointPublicationSource,
    EvaluationClosure,
    ExcludedProduct,
    HeldTrainSubject,
    MetricExclusion,
    RequestObject,
    TerminalTrainSubject,
)
from feedbax.contracts.method_checkpoint import CheckpointLatestPointer
from feedbax.contracts.model_origin import ModelProductKey, SynthesizedModelOrigin
from feedbax.contracts.request_refs import ContentRef, RequestId


class StoreTrainStart(StrictModel):
    """A predecessor Train's committed receipt and its terminal checkpoint content, read with no producer job."""

    receipt: ContentObjectRef
    pointer: CheckpointLatestPointer
    content: ContentBinding


class SynthesizedSubjectBinding(StrictModel):
    """A Synthesize's receipt and the key of the Model it made that a reader reads."""

    receipt: ContentObjectRef
    key: ModelProductKey

    def provenance(self, origin: SynthesizedModelOrigin) -> Provenance:
        return Provenance(parents=[ParentRef(
            kind="Success", id=origin.job_id, role="subject",
            metadata={"manifest_sha256": self.receipt.sha256, "request_id": origin.request_id},
        )])


type JobKind = Literal["train", "evaluate", "light"]
"""The kinds of job whose launch states its inputs. A launch of no kind (an unmanaged command) reads its edges."""


@dataclass(frozen=True)
class Whole:
    """A producer's whole result, as its receipt states it."""

    receipt: ContentObjectRef


@dataclass(frozen=True)
class Terminal:
    """A Train's terminal Model, with the receipt that states it. ``ranking`` is the Host's evidence for the best of
    several Trains: each candidate's terminal Model and score."""

    subject: TerminalTrainSubject
    ranking: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class Held:
    """Checkpoints of a Train lineage in the Store, with the closure that covers the updates it will not publish.
    ``live_points`` are the points a live Evaluate scored while the Train ran."""

    subject: HeldTrainSubject
    live_points: tuple[Mapping[str, Any], ...] | None = None


@dataclass(frozen=True)
class Members:
    """A light job's exact checkpoint input: its members bound to checkpoint publications, with their closure."""

    members: tuple[BoundMember, ...]
    closure: EvaluationClosure | None = None


@dataclass(frozen=True)
class Start:
    """The terminal checkpoint of a predecessor Train that a Train starts from."""

    start: StoreTrainStart


@dataclass(frozen=True)
class Synthesized:
    """The Model a Synthesize made. An Evaluate names the Model by its key; a Train reads the only one."""

    receipt: ContentObjectRef
    key: ModelProductKey | None = None


type Selection = Whole | Terminal | Held | Members | Start | Synthesized


@dataclass(frozen=True)
class Edge:
    """A job on this Host that will publish the input. ``completion`` marks a wait for checkpoints, which the Host
    binds on the edge once they exist: ``bound`` is that binding."""

    producer: RequestId
    job: str
    completion: bool = False
    bound: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class Pinned:
    """A receipt in the Store, or a Train's publications, and what is read of it."""

    producer: RequestId
    selection: Selection


@dataclass(frozen=True)
class Excluded:
    """The producer's stated absence."""

    producer: RequestId
    product: ExcludedProduct


@dataclass(frozen=True)
class Content:
    """Content with no producer: a Loaded or initial Model."""

    ref: ContentRef


type Input = Edge | Pinned | Excluded | Content


@dataclass(frozen=True)
class Ranked:
    """An Evaluate of the best of several Trains: an edge to each candidate still running. The Host ranks the
    candidates and binds the winner on one edge, or on an edge to the Evaluate itself when none is running."""

    edges: tuple[Edge, ...]


type Origin = ContentObjectRef | ExcludedProduct


@dataclass(frozen=True)
class EdgeRow:
    """One Host edge of a job as `decode` reads it and `encode` writes it: the producer job, its request, whether it
    waits for checkpoints, and the binding the Host wrote on it once satisfied."""

    parent: str
    producer: RequestId
    completion: bool = False
    binding: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class InputFields:
    """A job's inputs as its launch spells them: the members of a Train's or an Evaluate's ``canonical_request``, or
    of a light job's payload, and its Host edges."""

    fields: dict[str, Any]
    edges: tuple[EdgeRow, ...]


@dataclass
class Holds:
    """What a job's inputs name in its Store, that a retirement or a collection keeps while the job may run: request
    objects, other content objects, receipts, and checkpoint publications, each by digest."""

    requests: dict[str, RequestObject] = field(default_factory=dict)
    objects: dict[str, ContentObjectRef] = field(default_factory=dict)
    receipts: dict[str, ContentObjectRef] = field(default_factory=dict)
    publications: dict[str, CheckpointPublicationSource] = field(default_factory=dict)

    def receipt(self, ref: ContentObjectRef) -> None:
        self.receipts[ref.sha256] = ref

    def request(self, request: RequestObject) -> None:
        self.requests[request.object.sha256] = request

    def binding(self, binding: Mapping[str, Any]) -> None:
        """What a subject binding names, as the Host bound it on an edge (`model_selection`)."""
        self.selection(model_selection(binding))

    def selection(self, selection: Selection) -> None:
        match selection:
            case Whole(receipt) | Synthesized(receipt):
                self.receipt(receipt)
            case Terminal(subject, ranking):
                self.receipt(subject.receipt)
                for candidate in (ranking or {}).get("candidates", ()):
                    self.receipt(TerminalTrainSubject.model_validate(candidate["terminal"]).receipt)
            case Start(start):
                self.receipt(start.receipt)
            case Held(subject):
                self.held(subject)
            case Members(members, closure):
                for member in members:
                    self.member(member)
                if closure is not None:
                    self.closure(closure)
            case _:
                assert_never(selection)

    def member(self, member: BoundMember) -> None:
        if member.selection is not None:
            self.receipt(member.selection.receipt)
        if (subject := member.evaluation_subject) is not None:
            self.request(subject.producer)
            for source in subject.checkpoints:
                self.publication(source)
            if subject.closure is not None:
                self.closure(subject.closure)
            if subject.terminal_receipt is not None:
                self.receipt(subject.terminal_receipt)
            for candidate in subject.ranked_candidates:
                self.receipt(candidate.receipt)
        if (model := member.checkpoint_model) is not None:
            self.request(model.producer)
            self.publication(model.publication)
        if member.checkpoint_series is not None:
            self.held(member.checkpoint_series)

    def held(self, held: HeldTrainSubject) -> None:
        self.request(held.producer)
        for source in held.checkpoints:
            self.publication(source)
        if held.closure is not None:
            self.closure(held.closure)

    def closure(self, closure: EvaluationClosure) -> None:
        self.publication(closure.checkpoint)
        if closure.receipt is not None:
            self.receipt(closure.receipt)

    def publication(self, source: CheckpointPublicationSource) -> None:
        for ref in (source.transaction, source.train_binding):
            self.objects[ref.sha256] = ref
        self.publications[source.transaction.sha256] = source

    def excluded(self, excluded: ExcludedProduct) -> None:
        self.request(excluded.request)
        if isinstance(excluded.cause, MetricExclusion):
            self.receipt(excluded.cause.train)
        else:
            for member in excluded.cause.members.values():
                self.excluded(member)


def receipt_of(selection: Selection) -> ContentObjectRef | None:
    """The receipt a selection reads, when it reads one: a held checkpoint or a checkpoint member is a publication."""
    match selection:
        case Whole(receipt) | Synthesized(receipt):
            return receipt
        case Terminal(subject):
            return subject.receipt
        case Start(start):
            return start.receipt
        case Held() | Members():
            return None
        case _:
            assert_never(selection)


def pinned_origin(item: Input) -> Origin | None:
    """What an input states of its producer's result without asking the Host: a pin's receipt or an exclusion."""
    match item:
        case Pinned(_, selection):
            return receipt_of(selection)
        case Excluded(_, product):
            return product
        case Edge() | Content():
            return None
        case _:
            assert_never(item)


@dataclass(frozen=True)
class JobInputs:
    """A job's inputs. ``model`` is the Model or checkpoints the job reads (an Evaluate's subject, a Train's start, a
    light job's exact checkpoint input); ``inputs`` are its other inputs, by producer request."""

    kind: JobKind | None
    model: Input | Ranked | None = None
    inputs: Mapping[RequestId, Input] = field(default_factory=dict)

    def all(self) -> Iterator[Input]:
        """Every input, the model's first."""
        match self.model:
            case Ranked(edges):
                yield from edges
            case None:
                pass
            case model:
                yield model
        yield from self.inputs.values()

    @property
    def edges(self) -> tuple[Edge, ...]:
        return tuple(item for item in self.all() if isinstance(item, Edge))

    @property
    def pins(self) -> tuple[Pinned, ...]:
        return tuple(item for item in self.all() if isinstance(item, Pinned))

    @property
    def bindings(self) -> list[Mapping[str, Any]]:
        """The binding the Host wrote on each completion edge it has satisfied."""
        return [edge.bound for edge in self.edges if edge.completion and edge.bound is not None]

    @property
    def reads(self) -> frozenset[RequestId]:
        """The producers whose outputs the job reads: each edge's and each pin's. An exclusion reads nothing."""
        return frozenset(item.producer for item in self.all() if isinstance(item, Edge | Pinned))

    @property
    def named(self) -> frozenset[RequestId]:
        """The producers whose results the inputs name: each one the job reads, and each one whose stated absence it
        reads (an exclusion), whose objects a later run of the job reads again."""
        return self.reads | {item.producer for item in self.all() if isinstance(item, Excluded)}

    @property
    def origins(self) -> dict[RequestId, Origin]:
        """What the inputs other than the model state of their producers' results without asking the Host."""
        return {
            producer: origin for producer, item in self.inputs.items() if (origin := pinned_origin(item)) is not None
        }

    @property
    def holds(self) -> Holds:
        """What the inputs name in the Store: every pin's selection, every exclusion, and every binding the Host wrote
        on an edge."""
        holds = Holds()
        for item in self.all():
            match item:
                case Pinned(_, selection):
                    holds.selection(selection)
                case Excluded(_, product):
                    holds.excluded(product)
                case Edge(bound=bound) if bound is not None:
                    holds.binding(bound)
                case Edge() | Content():
                    pass
                case _:
                    assert_never(item)
        return holds


def kind_of(request: RequestId, entrypoint: str | None, payload: Mapping[str, Any], light: str) -> JobKind | None:
    """The kind of a Host launch: its warm entrypoint ``light`` makes a light job; a Train's or an Evaluate's
    canonical request makes one of those; any other launch has none."""
    if entrypoint == light:
        return "light"
    if payload.get("canonical_request") is None:
        return None
    if request.startswith("train:"):
        return "train"
    if request.startswith("evaluate:"):
        return "evaluate"
    return None


def decode(kind: JobKind | None, payload: Mapping[str, Any], edges: Sequence[EdgeRow]) -> JobInputs:
    """A job's inputs from its launch ``payload`` and its Host ``edges``. Raises ValueError for a launch whose fields
    do not state one input per source."""
    match kind:
        case "train":
            return _train(payload["canonical_request"], edges)
        case "evaluate":
            return _evaluate(payload, edges)
        case "light":
            return _light(payload, edges)
        case None:
            return JobInputs(None, None, _by_producer(_edge(row) for row in edges))
        case _:
            assert_never(kind)


def encode(kind: JobKind | None, inputs: JobInputs) -> InputFields:
    """The launch fields and Host edges that state ``inputs``: the inverse of `decode`."""
    fields: dict[str, Any] = {}
    edges: list[EdgeRow] = []

    def edge(item: Edge) -> None:
        edges.append(EdgeRow(item.job, item.producer, item.completion, item.bound))

    match inputs.model:
        case None:
            pass
        case Ranked(ranked):
            for item in ranked:
                edge(item)
        case Edge() as item:
            edge(item)
        case Content(ref):
            fields["imported_model" if kind == "train" else "initial_model"] = _json(ref)
        case Pinned(_, selection):
            fields |= model_fields(selection)
        case Excluded():
            raise ValueError("A job's model is not an exclusion.")
        case _:
            assert_never(inputs.model)
    for producer, item in inputs.inputs.items():
        match item:
            case Edge():
                edge(item)
            case Pinned(_, Whole(receipt)):
                fields.setdefault("dataset_receipts" if kind == "train" else "retained", {})[producer] = _json(receipt)
            case Excluded(_, product):
                fields.setdefault("excluded", {})[producer] = _json(product)
            case Pinned() | Content():
                raise ValueError("An input other than the model is a whole result, an exclusion or an edge.")
            case _:
                assert_never(item)
    return InputFields(fields, tuple(edges))


def model_fields(selection: Selection) -> dict[str, Any]:
    """The fields that state a model's pin: in a launch, in the Host's binding of an edge, and in a delivery."""
    match selection:
        case Start(start):
            return {"start": _json(start)}
        case Synthesized(receipt, None):
            return {"model_receipt": _json(receipt)}
        case Synthesized(receipt, key):
            assert key is not None
            return {"synthesized": _json(SynthesizedSubjectBinding(receipt=receipt, key=key))}
        case Terminal(subject, ranking):
            return {"terminal": _json(subject)} | ({"best_rank": ranking} if ranking is not None else {})
        case Held(subject, live_points):
            return {"held": _json(subject)} | (
                {"live_evaluation_points": list(live_points)} if live_points is not None else {}
            )
        case Members(members, closure):
            return {"checkpoints": [_json(member) for member in members]} | (
                {"closure": _json(closure)} if closure is not None else {}
            )
        case Whole():
            raise ValueError("A job's model is not a whole result.")
        case _:
            assert_never(selection)


def model_selection(fields: Mapping[str, Any]) -> Selection:
    """The pin ``fields`` state: the inverse of `model_fields`."""
    if (start := fields.get("start")) is not None:
        return Start(StoreTrainStart.model_validate(start))
    if (receipt := fields.get("model_receipt")) is not None:
        return Synthesized(ContentObjectRef.model_validate(receipt))
    if (synthesized := fields.get("synthesized")) is not None:
        bound = SynthesizedSubjectBinding.model_validate(synthesized)
        return Synthesized(bound.receipt, bound.key)
    if (terminal := fields.get("terminal")) is not None:
        return Terminal(TerminalTrainSubject.model_validate(terminal), fields.get("best_rank"))
    if (held := fields.get("held")) is not None:
        points = fields.get("live_evaluation_points")
        return Held(HeldTrainSubject.model_validate(held), tuple(points) if points is not None else None)
    if "checkpoints" in fields:
        closure = fields.get("closure")
        return Members(
            tuple(BoundMember.model_validate(member) for member in fields["checkpoints"]),
            EvaluationClosure.model_validate(closure) if closure is not None else None,
        )
    raise ValueError("The binding names no Model or checkpoints.")


def subject_binding(inputs: JobInputs) -> dict[str, Any]:
    """The fields of a job's pinned model, the form its readers verify; empty for a loaded Model or none."""
    return model_fields(inputs.model.selection) if isinstance(inputs.model, Pinned) else {}


_ORIGINS: TypeAdapter[dict[RequestId, Origin]] = TypeAdapter(dict[RequestId, ContentObjectRef | ExcludedProduct])


def delivery(inputs: JobInputs) -> dict[str, Any]:
    """The JSON form of a job's inputs as the Host delivers them to its worker: each edge read as the pin it became,
    so that the model is pinned or loaded and every other input is a whole result or an exclusion."""
    if any(not isinstance(item, Excluded) and not (isinstance(item, Pinned) and isinstance(item.selection, Whole))
           for item in inputs.inputs.values()):
        raise ValueError("A delivered input is a whole result or an exclusion.")
    model: dict[str, Any] | None
    match inputs.model:
        case None:
            model = None
        case Content(ref):
            model = {"content": _json(ref)}
        case Pinned(producer, selection):
            model = {"producer": producer} | model_fields(selection)
        case Edge() | Ranked() | Excluded():
            raise ValueError("A delivered model is pinned or loaded.")
        case _:
            assert_never(inputs.model)
    return {"kind": inputs.kind, "model": model, "origins": _ORIGINS.dump_python(inputs.origins, mode="json")}


def delivered(raw: Mapping[str, Any]) -> JobInputs:
    """A job's inputs from their delivery (`delivery`)."""
    model: Input | None = None
    if (fields := raw["model"]) is not None:
        model = (
            Content(ContentRef.model_validate(fields["content"])) if "content" in fields
            else Pinned(fields["producer"], model_selection(fields))
        )
    return JobInputs(raw["kind"], model, {
        producer: Pinned(producer, Whole(origin)) if isinstance(origin, ContentObjectRef) else Excluded(producer, origin)
        for producer, origin in _ORIGINS.validate_python(raw["origins"]).items()
    })


def _json(value: BaseModel) -> Any:
    return value.model_dump(mode="json")


def _edge(row: EdgeRow) -> Edge:
    return Edge(row.producer, row.parent, row.completion, row.binding)


def _by_producer(items: Iterator[Input] | Sequence[Input]) -> dict[RequestId, Input]:
    found: dict[RequestId, Input] = {}
    for item in items:
        if isinstance(item, Content):
            raise ValueError("Content has no producer.")
        if item.producer in found:
            raise ValueError(f"Two inputs name the producer {item.producer}.")
        found[item.producer] = item
    return found


def _completion(edges: Sequence[EdgeRow]) -> Edge | None:
    completion = [row for row in edges if row.completion]
    if len(completion) > 1:
        raise ValueError("A job waits for one producer's checkpoints.")
    return _edge(completion[0]) if completion else None


def _one(edges: Sequence[EdgeRow]) -> Edge:
    if len(edges) != 1:
        raise ValueError("An Evaluate's subject waits for one job.")
    return _edge(edges[0])


def _train(request: Mapping[str, Any], edges: Sequence[EdgeRow]) -> JobInputs:
    model_producer = (request.get("model") or {}).get("request_id")
    others = [row for row in edges if not row.completion and row.producer != model_producer]
    starts: list[Input] = [
        *([Pinned(request["checkpoint"]["request_id"], Start(StoreTrainStart.model_validate(request["start"])))]
          if request.get("start") is not None else []),
        *([Pinned(request["model"]["request_id"], Synthesized(ContentObjectRef.model_validate(request["model_receipt"])))]
          if request.get("model_receipt") is not None else []),
        *([Content(ContentRef.model_validate(request["imported_model"]))]
          if request.get("imported_model") is not None else []),
        *([edge] if (edge := _completion(edges)) is not None else []),
        *(_edge(row) for row in edges if not row.completion and row.producer == model_producer),
    ]
    if len(starts) > 1:
        raise ValueError("A Train starts from one Model.")
    pinned = [
        Pinned(producer, Whole(ContentObjectRef.model_validate(ref)))
        for producer, ref in request.get("dataset_receipts", {}).items()
    ]
    return JobInputs("train", starts[0] if starts else None, _by_producer([*pinned, *map(_edge, others)]))


def _evaluate(payload: Mapping[str, Any], edges: Sequence[EdgeRow]) -> JobInputs:
    request = payload["canonical_request"]
    checkpoint = request.get("checkpoint") or {}
    model: Input | Ranked
    if request.get("initial_model") is not None:
        model = Content(ContentRef.model_validate(request["initial_model"]))
    elif request.get("model") is not None:
        producer = request["model"]["request_id"]
        if (pin := request.get("synthesized")) is not None:
            bound = SynthesizedSubjectBinding.model_validate(pin)
            model = Pinned(producer, Synthesized(bound.receipt, bound.key))
        else:
            model = _one(edges)
    elif (terminal := request.get("terminal")) is not None:
        model = Pinned(checkpoint["request_id"], Terminal(TerminalTrainSubject.model_validate(terminal)))
    elif (held := request.get("held")) is not None:
        subject = HeldTrainSubject.model_validate(held)
        model = Pinned(subject.producer.id, Held(subject))
    elif checkpoint.get("kind") == "best_rank":
        model = Ranked(tuple(_edge(row) for row in edges))
    else:
        model = _one(edges)
    if not isinstance(model, Ranked | Edge) and edges:
        raise ValueError("An Evaluate with a pinned or loaded subject waits for no job.")
    return JobInputs("evaluate", model)


def _light(payload: Mapping[str, Any], edges: Sequence[EdgeRow]) -> JobInputs:
    model: Input | None = _completion(edges)
    if members := tuple(BoundMember.model_validate(member) for member in payload.get("checkpoints", ())):
        if model is not None:
            raise ValueError("A light job's exact checkpoint input is pinned and waited for.")
        producers = {member.checkpoint_model.producer.id for member in members if member.checkpoint_model is not None}
        if len(producers) != 1 or any(member.checkpoint_model is None for member in members):
            raise ValueError("Admitted Train checkpoints name no single Train.")
        closure = payload.get("closure")
        model = Pinned(
            producers.pop(), Members(members, EvaluationClosure.model_validate(closure) if closure is not None else None),
        )
    elif payload.get("closure") is not None:
        raise ValueError("A closure covers pinned checkpoints.")
    return JobInputs("light", model, _by_producer([
        *(Pinned(producer, Whole(ContentObjectRef.model_validate(ref)))
          for producer, ref in payload.get("retained", {}).items()),
        *(Excluded(producer, ExcludedProduct.model_validate(product))
          for producer, product in payload.get("excluded", {}).items()),
        *(_edge(row) for row in edges if not row.completion),
    ]))

