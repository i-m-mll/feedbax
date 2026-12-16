"""Location-free kernel references, shared by requests and receipts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from hashlib import sha256
from math import isfinite
import re
from typing import Annotated, ClassVar, Literal, Protocol, TypeGuard, get_args

from pydantic import ConfigDict, Field, JsonValue, StringConstraints, field_validator, model_validator

from feedbax.contracts.base import SharedModel
from feedbax.checkpoint_coordinates import (
    MAX_CHECKPOINT_COORDINATE, MAX_CHECKPOINT_MEMBERS, cadence_coordinates, finite_coordinates,
)
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.expression_values import Expression
from feedbax.contracts.request_identity_guard import IdentityUntaggedFamily
from feedbax.contracts.step_numbers import STEP_LABELS, StepNumber

RequestKind = Literal["train", "synthesize", "evaluate", "analyze", "render", "report"]
RequestId = Annotated[
    str, StringConstraints(pattern=rf"^({'|'.join(get_args(RequestKind))}):[0-9a-f]{{64}}$")
]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Name = Annotated[str, StringConstraints(min_length=1)]

_PLAIN_VALUE_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]*")


def axis_values_id(values: Mapping[str, str]) -> str:
    """Axis value IDs as a row ID writes them: ``axis=value`` in axis order, joined by ``--``.

    A value ID that is not plain, such as a member key with ``/``, is written as its digest, so the ID stays a file
    stem and bounded in length however deep the pipeline.
    """
    return "--".join(
        f"{axis}={value if _PLAIN_VALUE_ID.fullmatch(value) else '=' + sha256(canonical_json_v2_bytes(value)).hexdigest()}"
        for axis, value in sorted(values.items())
    )


class ReferenceValue(SharedModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BatchMember(ReferenceValue):
    kind: Literal["batch"] = "batch"
    batch: int = Field(ge=0, strict=True)


BatchCoordinate = Annotated[int, Field(ge=0, le=MAX_CHECKPOINT_COORDINATE, strict=True)]
"""A completed-update count; 0 is a fresh Train's starting state."""
UpdateInterval = Annotated[int, Field(gt=0, le=MAX_CHECKPOINT_COORDINATE, strict=True)]


class CheckpointCadence(ReferenceValue):
    every_k: UpdateInterval
    through: BatchCoordinate

    def coordinates(self) -> tuple[int, ...]:
        return cadence_coordinates(self.every_k, self.through)

    @model_validator(mode="after")
    def _bounded(self):
        self.coordinates()
        return self


class CheckpointBatches(ReferenceValue):
    batches: tuple[BatchCoordinate, ...] = Field(min_length=1, max_length=MAX_CHECKPOINT_MEMBERS)

    @field_validator("batches")
    @classmethod
    def _ordered_distinct(cls, value):
        return finite_coordinates(value)


class BatchSetMember(CheckpointBatches):
    """Fixed batches at the standard Train after-batch barrier, in authored order."""

    kind: Literal["batch_set"] = "batch_set"
    cadence: CheckpointCadence | None = None

    @model_validator(mode="after")
    def _compiled_coordinates(self):
        if self.cadence is not None and self.batches != self.cadence.coordinates():
            raise ValueError("checkpoint batches differ from the bounded cadence")
        return self


class UpdateCheckpoint(ReferenceValue):
    at: BatchCoordinate

    def coordinates(self, first: int, horizon: int) -> range:
        return range(self.at, self.at + 1) if first <= self.at <= horizon else range(0)


class UpdateCadence(ReferenceValue):
    """Every ``every``-th update on the run's absolute update clock, optionally bounded. Update 0 only with
    ``from: 0``."""

    every: UpdateInterval
    from_: BatchCoordinate | None = Field(default=None, alias="from", exclude_if=lambda value: value is None)
    through: BatchCoordinate | None = Field(default=None, exclude_if=lambda value: value is None)

    def coordinates(self, first: int, horizon: int) -> range:
        start = max(first, 1 if self.from_ is None else self.from_)
        end = horizon if self.through is None else min(self.through, horizon)
        return range(-(-start // self.every) * self.every, end + 1, self.every)


type UpdateRule = Annotated[tuple[UpdateCheckpoint | UpdateCadence, ...], Field(min_length=1)]
"""Updates stated as a union of single updates and cadences, as a Train saves them or a reader requests them."""


def first_update(origin: int) -> int:
    """The first update a run from ``origin`` saves: a fresh Train's starting state, or a continuation's first
    update, its origin being its source's."""
    return origin + 1 if origin else 0


def update_coordinates(rule: UpdateRule, *, first: int, horizon: int) -> tuple[int, ...]:
    """The updates ``rule`` states from ``first`` through ``horizon``, in order."""
    return tuple(sorted({update for clause in rule for update in clause.coordinates(first, horizon)}))


def series_updates(rule: UpdateRule, *, first: int = 0, horizon: int | None) -> tuple[int, ...]:
    """The updates a reader of ``rule`` requests from a run of the updates ``first`` through ``horizon``: one to
    64. A rule of single updates alone needs no horizon.
    """
    if horizon is None:
        if any(isinstance(clause, UpdateCadence) and clause.through is None for clause in rule):
            raise ValueError("an update cadence requires a planned Train definition")
        horizon = MAX_CHECKPOINT_COORDINATE
    updates = update_coordinates(rule, first=first, horizon=horizon)
    if not 1 <= len(updates) <= MAX_CHECKPOINT_MEMBERS:
        raise ValueError("an update series must select one to 64 completed updates")
    return updates


class UpdateSeriesMember(ReferenceValue):
    """Requested updates of one Train row, with explicit gaps at execution."""

    kind: Literal["update_series"] = "update_series"
    rule: Annotated[UpdateRule, IdentityUntaggedFamily(UpdateCheckpoint)]
    updates: tuple[BatchCoordinate, ...] = Field(min_length=1, max_length=MAX_CHECKPOINT_MEMBERS)

    @model_validator(mode="after")
    def _compiled_coordinates(self):
        updates = finite_coordinates(self.updates)
        if updates != update_coordinates(self.rule, first=updates[0], horizon=updates[-1]):
            raise ValueError("requested updates differ from the update-series rule")
        return self


class SlotMember(ReferenceValue):
    kind: Literal["slot"] = "slot"
    slot: Name


class NamedMember(ReferenceValue):
    kind: Literal["member"] = "member"
    member: Name


class BarrierMember(ReferenceValue):
    kind: Literal["barrier"] = "barrier"
    name: Name


class LastMember(ReferenceValue):
    kind: Literal["last"] = "last"


class BestMember(ReferenceValue):
    kind: Literal["best_by"] = "best_by"
    metric: Name


ProductSelector = Annotated[
    BatchMember | BatchSetMember | UpdateSeriesMember | SlotMember | NamedMember | BarrierMember | LastMember | BestMember,
    Field(discriminator="kind"),
]


class ProductRef(ReferenceValue):
    """An unresolved product of the named request."""

    identity_family: ClassVar[str] = "product"

    request_id: RequestId
    role: Name
    select: ProductSelector | None = None


def is_synthesized_model_product(reference: object) -> TypeGuard[ProductRef]:
    return (
        isinstance(reference, ProductRef) and reference.request_id.startswith("synthesize:")
        and reference.role == "model" and reference.select is None
    )


class ConditionalProduct(ProductRef):
    """A Train checkpoint read only if its final metrics satisfy these conditions."""

    identity_family: ClassVar[str] = "conditional"

    kind: Literal["conditional"] = "conditional"
    conditions: tuple[Expression, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _train_product(self):
        if not self.request_id.startswith("train:") or self.role != "checkpoint":
            raise ValueError("A metric condition requires a Train checkpoint")
        return self


class ContentRef(ReferenceValue):
    """Resolved immutable content, or a digest-bound input."""

    identity_family: ClassVar[str] = "content"

    sha256: Sha256
    size: int = Field(ge=0, strict=True)
    media_type: Name | None = None
    tree: bool = Field(default=False, strict=True)


class BestRank(ReferenceValue):
    """Select one rank over ordered candidates, each a Train's terminal checkpoint, when their results settle. A
    candidate is its reference: one Train request may be listed twice, and an exact tie goes to the earlier."""

    kind: Literal["best_rank"] = "best_rank"
    metric: Name
    order: Literal["min", "max"]
    count: int = Field(gt=0, strict=True)
    rank: int = Field(gt=0, strict=True)
    candidates: tuple[ProductRef, ...]

    @model_validator(mode="after")
    def _slots(self):
        if not self.rank <= self.count <= len(self.candidates):
            raise ValueError("Best rank exceeds the candidate count")
        if any(
            not candidate.request_id.startswith("train:")
            or candidate.role != "checkpoint"
            or not isinstance(candidate.select, LastMember)
            for candidate in self.candidates
        ):
            raise ValueError("Best candidates require terminal Train checkpoints")
        return self

    def winner(self, scores: Sequence[float]) -> int:
        if len(scores) != len(self.candidates) or any(not isfinite(score) for score in scores):
            raise ValueError("Best rank requires a finite score for every candidate")
        return sorted(range(len(scores)), key=scores.__getitem__, reverse=self.order == "max")[self.rank - 1]


class MemberLabel(ReferenceValue):
    """One label of a gathered member: a value ID and the value it stands for, or a step label's number in the request
    (`step_numbers`)."""

    value_id: Name | Annotated[StepNumber, Field(ge=1, strict=True)]
    value: JsonValue = Field(default=None, exclude_if=lambda value: value is None)


ALONE_KEY = "default"
"""The key of a member its reader reads alone, which names no producer row."""


class InputMember(ReferenceValue):
    """A member of an input role. A member read in a stack has a key, its producer's row, and labels, which the
    stacked dataset holds as coordinates; a member read alone is its reference (`given`)."""

    key: Name = Field(default=ALONE_KEY, exclude_if=lambda key: key == ALONE_KEY)
    reference: ProductRef | ContentRef | BestRank | ConditionalProduct
    labels: dict[Name, MemberLabel] = Field(default_factory=dict, exclude_if=lambda labels: not labels)
    numbers: tuple[Annotated[StepNumber, Field(ge=1, strict=True)], ...] = Field(
        default=(), exclude_if=lambda numbers: not numbers,
    )
    """This request's number for each of 1, 2, … in the step labels of the member's dataset, when they differ."""

    @field_validator("labels")
    @classmethod
    def _numbers_step_labels(cls, labels: dict[str, MemberLabel]) -> dict[str, MemberLabel]:
        for name, label in labels.items():
            if isinstance(label.value_id, int) != (name in STEP_LABELS):
                raise ValueError(f"Label {name!r} states {label.value_id!r}; a step label states a number, any other an ID")
        return labels


RequestInputs = dict[Name, tuple[InputMember, ...]]

_READS_ALONE: frozenset[RequestKind] = frozenset({"train", "evaluate"})
"""The kinds whose worker reads each member of a role alone: a Train's datasets and start, an Evaluate's subject and
documents."""


class Labelled(Protocol):
    @property
    def labels(self) -> Mapping[str, object]: ...


def reads_alone(kind: RequestKind, members: Sequence[Labelled]) -> bool:
    """Whether a role's reader reads its one member alone: every role of a Train or an Evaluate, and a role of one
    unlabelled member, which an Analyze, a Synthesize, a Render or a Report reads as it is."""
    return kind in _READS_ALONE or (len(members) == 1 and not members[0].labels)


def given(kind: RequestKind, members: Sequence[InputMember]) -> tuple[InputMember, ...]:
    """What a role's reader is given of its members, which is what its request states: a member read alone is its
    reference; the members of a stack are their references, keys and labels."""
    if not reads_alone(kind, members):
        return tuple(members)
    (member,) = members
    if member.key == ALONE_KEY and not member.labels:
        return (member,)
    return (InputMember(reference=member.reference, numbers=member.numbers),)

EffectiveBindingId = Annotated[str, StringConstraints(pattern=r"^effective:[0-9a-f]{64}$")]


class EffectiveInputMember(ReferenceValue):
    """The exact input content and semantic descriptor presented to a computation."""

    key: Name
    content: ContentRef
    descriptor: JsonValue = None


EffectiveInputs = Mapping[Name, tuple[EffectiveInputMember, ...]]
"""Each role's bound items in authored member order: one per member, or for a member that reads an output joined, one
per item of it, consecutive under the member's key."""


ReadItems = Mapping[Name, Mapping[Name, tuple[Name, ...]]]
"""The items each input member reads of an output whose items its reader names (an Evaluate's ``states``), by role and
member key. The plan derives them from what the reader reads; a launch carries them, and the request does not."""


def by_member[M: EffectiveInputMember](items: Sequence[M]) -> dict[Name, tuple[M, ...]]:
    """A role's bound items grouped under their member's key, in authored order."""
    grouped: dict[Name, list[M]] = {}
    for item in items:
        if item.key in grouped and next(reversed(grouped)) != item.key:
            raise ValueError(f"The items of input member {item.key!r} are not consecutive")
        grouped.setdefault(item.key, []).append(item)
    return {key: tuple(members) for key, members in grouped.items()}
