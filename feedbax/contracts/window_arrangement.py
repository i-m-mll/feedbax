"""A Studio project window's arrangement, which the window saves and reopens on."""

from typing import Annotated, Literal, get_args

from pydantic import Field, FiniteFloat, StringConstraints

from feedbax.contracts.base import StrictModel
from feedbax.contracts.model_address import ModelElementId
from feedbax.contracts.project_inputs import ProjectName

type ProjectWindowView = Literal[
    "runs", "model", "task", "objective", "set", "training", "scene", "results", "analysis", "figures", "document",
]
type ProjectWindowSlot = Literal["primary", "secondary"]
type ProjectWindowSection = Annotated[
    str, StringConstraints(pattern=rf"^({'|'.join(get_args(ProjectWindowView.__value__))})\..+$")
]
"""A drawer section, named by its view."""

type _Size = Annotated[FiniteFloat, Field(gt=0)]


class ProjectWindowModelPath(StrictModel):
    document: ProjectName
    path: list[ModelElementId]


class SlotPin(StrictModel):
    """A pinned slot's step, which it keeps while another is selected, and the run of it the slot shows."""

    stepId: str
    runId: str | None = None


class ProjectWindowRun(StrictModel):
    stepId: str
    runId: str


class TrialShowing(StrictModel):
    """How the clock shows its trials; `index` is the trial picked: the one shown, or the one drawn heavier among all."""

    kind: Literal["one", "all", "mean"]
    index: int = Field(ge=0)


class TrialPick(StrictModel):
    trials: Literal["nominal", "samples", "recorded"]
    showing: TrialShowing


class TrialClockMean(StrictModel):
    """Under Mean, the discrete task variables that make a condition (null: all) and the epoch whose start is zero (null: the trial's)."""

    by: list[str] | None
    align: str | None


class TrialClock(StrictModel):
    """The clock's window state: the pick, the replicate by position, the seed and count samples are drawn with, by view
    whether the shelf is open there, whether drawn paths end at the playhead, and Mean's By and Align."""

    picked: TrialPick | None = None
    replicate: Annotated[int, Field(ge=0)] | None = None
    seed: int
    count: int = Field(ge=1)
    shelf: dict[str, bool]
    trails: bool
    mean: TrialClockMean


class WindowArrangement(StrictModel):
    mode: Literal["map", "both", "details"]
    primaryView: ProjectWindowView
    secondaryView: ProjectWindowView | None
    mapDrawerOpen: bool
    detailsDrawerOpen: bool
    inspectorOpen: bool
    mapHeight: _Size
    mapDrawerWidth: _Size
    detailsDrawerWidth: _Size
    inspectorWidth: _Size
    secondaryWidth: _Size
    modelPaths: dict[ProjectWindowSlot, ProjectWindowModelPath] = Field(default_factory=dict)
    sections: dict[ProjectWindowSection, bool] = Field(default_factory=dict)
    sectionShares: dict[ProjectWindowSection, Annotated[FiniteFloat, Field(gt=0, le=1)]] = Field(default_factory=dict)
    """The share of its drawer's height each section keeps once a boundary in that drawer has been dragged."""
    pins: dict[ProjectWindowSlot, SlotPin] = Field(default_factory=dict)
    stepId: str | None = None
    """The selected step, which the window opens on when no run is in focus."""
    focus: ProjectWindowRun | None = None
    """The run in focus, which the Results show."""
    clock: TrialClock | None = None
    sceneAxes: Literal[False] | None = None
    """Present when the Scene's axes are hidden; they are drawn by default."""
    timeUnit: Literal["steps"] | None = None
    """Present when read-only times are shown in steps; they are shown in seconds by default."""
    groups: dict[str, bool] = Field(default_factory=dict)
    """Each map group whose open state differs from the default, by its path as a JSON array: true for an open group
    inside another, false for a closed outer group."""
