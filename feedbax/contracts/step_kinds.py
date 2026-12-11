"""The kinds of pipeline step: one record per kind, from which every per-kind question is answered.

What a kind's runs make (a Model, checkpoints by update) is read from the outputs table, not restated here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, get_args

from feedbax.contracts import outputs
from feedbax.contracts.base import StrictModel
from feedbax.contracts.project import StepKind
from feedbax.contracts.window_arrangement import ProjectWindowView


class InputProducer(StrictModel):
    """The step whose rows an input's selections read, and the product they read of each row."""

    kind: StepKind
    product: str
    operation_outputs: bool
    """Whether a selection may instead name an Analyze operation's dataset product, read from the card that holds it."""


type RoleDocument = Literal["model", "task", "objective", "loaded_model"]


class InputRole(StrictModel):
    """A step input as the planner resolves it: whether it is required, whether it takes a list of selections, the
    producer its selections read, the documents it may read instead, and whether its checkpoint may be a finite set."""

    required: bool
    gathers: bool
    producers: list[InputProducer]
    documents: list[RoleDocument]
    checkpoint_sets: bool


DEFINITION = "definition"
"""What a role read only for its definition takes of a producer row in place of a product."""


@dataclass(frozen=True)
class Role:
    """A step input as declared: the producer kind and product its selections read, or none for a role that reads
    only documents."""

    name: str
    required: bool
    producer_kind: StepKind | None
    product_role: str = ""
    gathers: bool = False
    """Whether the role takes a list of selections."""
    operation_outputs: bool = False
    """Whether a selection may instead name an Analyze operation's dataset product, read from the card that holds it."""
    documents: tuple[RoleDocument, ...] = ()
    """The documents the role may read instead of a step's rows."""
    checkpoint_sets: bool = False
    """Whether a selection's checkpoint may name a series of updates, read as one member with an ``update``
    dimension."""
    definition: bool = False
    """Whether the role reads a step's rows only for their definitions: any step's, with no product."""

    @property
    def producers(self) -> tuple[InputProducer, ...]:
        if self.definition:
            return tuple(
                InputProducer(kind=kind, product=DEFINITION, operation_outputs=False)
                for kind in get_args(StepKind.__value__)
            )
        if self.producer_kind is None:
            return ()
        primary = InputProducer(
            kind=self.producer_kind, product=self.product_role, operation_outputs=self.operation_outputs,
        )
        if self.producer_kind == "train" and self.product_role == "checkpoint":
            return primary, InputProducer(kind="synthesize", product="model", operation_outputs=False)
        if self.producer_kind == "evaluate" and self.operation_outputs:
            return primary, InputProducer(kind="train", product="metrics", operation_outputs=False)
        return (primary,)

    @property
    def entry(self) -> InputRole:
        return InputRole(
            required=self.required, gathers=self.gathers, producers=list(self.producers),
            documents=list(self.documents), checkpoint_sets=self.checkpoint_sets,
        )


OBJECTIVE = Role("objective", False, None, documents=("objective",))


@dataclass(frozen=True)
class StepKindRecord:
    """One kind of pipeline step.

    ``roles`` are the inputs every step of the kind has; an Analyze's other inputs are those its document declares.
    ``trial_documents``: it has Task, Model and Objective documents.
    ``sets_in_trials``: a Set's entries can be given to the trials of each of its runs.
    ``side_runs``: a run can be launched beside the step's rows with stated changes.
    ``sets_across_runs``: a Set can give the step one run per entry. ``views``: the window views offered."""

    name: StepKind
    roles: tuple[Role, ...]
    trial_documents: bool
    sets_in_trials: bool
    side_runs: bool
    sets_across_runs: bool
    views: tuple[ProjectWindowView, ...]

    @property
    def role(self) -> Role | None:
        """The role whose selections are the step's rows' producers, if any."""
        return next((role for role in self.roles if role.producer_kind is not None), None)

    @property
    def inputs(self) -> dict[str, InputRole]:
        return {role.name: role.entry for role in self.roles}

    @property
    def produces_model(self) -> bool:
        return outputs.produces_model(self.name)

    @property
    def checkpoints(self) -> bool:
        return outputs.saves_updates(self.name)


_TRIAL_VIEWS: tuple[ProjectWindowView, ...] = ("runs", "model", "task", "objective", "set")

STEP_KINDS: Mapping[StepKind, StepKindRecord] = MappingProxyType({
    "train": StepKindRecord(
        "train", (Role("checkpoint", False, "train", "checkpoint", documents=("loaded_model",)),),
        trial_documents=True, sets_in_trials=True, sets_across_runs=True, side_runs=True,
        views=(*_TRIAL_VIEWS, "training", "scene", "results"),
    ),
    "synthesize": StepKindRecord(
        "synthesize", (), trial_documents=True, sets_in_trials=False, sets_across_runs=True, side_runs=False,
        views=(*_TRIAL_VIEWS, "results"),
    ),
    "evaluate": StepKindRecord(
        "evaluate", (
            Role(
                "subject", True, "train", "checkpoint", gathers=True, documents=("model", "loaded_model"),
                checkpoint_sets=True,
            ),
            OBJECTIVE,
        ),
        trial_documents=True, sets_in_trials=True, sets_across_runs=True, side_runs=True,
        views=(*_TRIAL_VIEWS, "scene", "results"),
    ),
    "analyze": StepKindRecord(
        "analyze", (OBJECTIVE,), trial_documents=False, sets_in_trials=False, sets_across_runs=False, side_runs=False,
        views=("runs", "analysis", "figures", "results"),
    ),
    "report": StepKindRecord(
        "report", (), trial_documents=False, sets_in_trials=False, sets_across_runs=False, side_runs=False,
        views=("runs", "document"),
    ),
})
assert STEP_KINDS.keys() == set(get_args(StepKind.__value__))

