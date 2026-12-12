"""Trial records shared by preview and recorded playback."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, JsonValue

from feedbax.contracts.expression_values import Problem
from feedbax.contracts.jobs import JobReceipt
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.studio_scene import ScenePoint
from feedbax.contracts.task_document import EpochEnd
from feedbax.contracts.trial_clock import TrialMean, TrialMeanOptions


class TaskTimelineCue(BaseModel):
    epoch: str
    start: int
    end: int
    outcome: EpochEnd


class TrialAnchorPlace(BaseModel):
    kind: Literal["anchor"]
    address: ModelAddress


class TrialVariablePlace(BaseModel):
    kind: Literal["variable"]
    id: str


class TrialSignalPlace(BaseModel):
    kind: Literal["signal"]
    id: str


class TrialComputedPlace(BaseModel):
    kind: Literal["computed"]
    samples: list[ScenePoint | None]
    """World point at each trial step, or null where the expression is undefined."""


type TrialPlace = Annotated[
    TrialAnchorPlace | TrialVariablePlace | TrialSignalPlace | TrialComputedPlace, Field(discriminator="kind")
]


class TrialRelation(BaseModel):
    first: TrialPlace
    second: TrialPlace


class TrialTerm(BaseModel):
    problems: list[Problem] = Field(default_factory=list)
    """Problems with this term in the Objective used to draw the trial."""
    steps: list[bool]
    """Whether the term applies at each step."""
    weights: list[float | None] | None = None
    """At each step, the authored weight within its window, or null where it is undefined."""
    covered: bool
    values: list[float] | None = None
    """The weighted measure at each step, when recorded."""
    value: float | None = None
    """The reduced value for the entire recorded trial, when covered."""
    relations: list[TrialRelation] = Field(default_factory=list)
    places: list[TrialPlace] = Field(default_factory=list)


class TrialStateTrack(BaseModel):
    samples: list[list[float]]
    units: str | None
    frame: str


class TrialSetEntry(BaseModel):
    """A Set entry one trial got, or a member of a family: the step's use of the Set by its axis, and the entry's label."""

    axis: str
    set: str
    entry: str
    member: str | None = None
    label: str


class TrialRecord(BaseModel):
    id: str
    inits: dict[str, JsonValue]
    inputs: dict[str, JsonValue]
    present: dict[str, JsonValue]
    variables: dict[str, JsonValue]
    variable_defined: dict[str, JsonValue]
    timeline: list[TaskTimelineCue]
    terms: dict[str, TrialTerm] = Field(default_factory=dict)
    intervention_windows: dict[str, list[bool]] = Field(default_factory=dict, exclude_if=lambda value: not value)
    """Active samples for each intervention, keyed by its Model address."""
    states: dict[str, TrialStateTrack] = Field(default_factory=dict)
    """Recorded world-frame state tracks, keyed by state Model address."""
    configurations: dict[str, JsonValue] = Field(default_factory=dict)
    """Recorded configuration state histories, keyed by state Model address."""
    set_entries: list[TrialSetEntry] | None = Field(default=None, exclude_if=lambda value: value is None)
    """The entries the trial got of each Set its step uses in trials, when the record was drawn for that step."""


class TrialRecords(BaseModel):
    """Each record is the disjoint union of its own leaves and the shared leaves."""

    kind: Literal["trials"]
    shared: dict[str, JsonValue]
    trials: list[dict[str, JsonValue]]


class TaskEpochShare(BaseModel):
    """Per step, the share of trials that are in the epoch."""

    epoch: str
    share: list[float]


class TaskSignalAggregate(BaseModel):
    presence: list[float]
    """Per step, the share of trials in which the signal is present."""
    percentiles: list[list[list[float]] | None] | None
    """Per step and numeric component, percentiles over the trials in which the signal is present."""


class TaskVariableRange(BaseModel):
    """The least and greatest drawn value of each component, in the value's own shape."""

    least: JsonValue
    greatest: JsonValue


class TrialTermAggregate(BaseModel):
    problems: list[Problem] = Field(default_factory=list)
    """Problems with this term in the Objective used to draw the trials."""
    steps: list[float]
    """At each step, the share of trials on which the term applies."""
    covered: float
    """The share of trials the term covers."""
    value: float | None = None
    """The mean reduced value across covered recorded trials."""
    percentiles: list[list[float] | None] | None = None
    """At each covered step, the 5th, 25th, 50th, 75th and 95th percentiles."""


class TrialAggregate(BaseModel):
    kind: Literal["aggregate"]
    epochs: list[TaskEpochShare]
    signals: dict[str, TaskSignalAggregate]
    variables: dict[str, TaskVariableRange]
    terms: dict[str, TrialTermAggregate] = Field(default_factory=dict)
    interventions: dict[str, list[float]] = Field(default_factory=dict, exclude_if=lambda value: not value)
    """Per step, the share of trials in which each intervention is active, keyed by its Model address."""


class TrialUnavailable(BaseModel):
    kind: Literal["problems"]
    problems: list[Problem]


type TrialDisplay = Annotated[TrialRecords | TrialAggregate | TrialUnavailable, Field(discriminator="kind")]


class TrialReplayMean(BaseModel):
    kind: Literal["mean"]
    mean: TrialMean


class StudioTrialReplayResponse(BaseModel):
    n_steps: int
    state_time: list[float]
    """Recorded state times in seconds, including the reset state at time zero."""
    position: str | None
    """Model address of the declared primary position, if available."""
    receipt: JobReceipt
    drawn: Annotated[TrialRecords | TrialAggregate | TrialReplayMean, Field(discriminator="kind")]
    mean_options: TrialMeanOptions
    held: bool = False
    """Whether the replay read an output the Store does not keep, which the Host holds while a window shows it."""
