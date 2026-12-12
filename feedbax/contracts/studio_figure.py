"""A rendered figure and the declarations that bind it to the Studio clock."""

from pydantic import ConfigDict, Field, JsonValue, StrictStr

from feedbax.contracts.base import StrictModel
from feedbax.contracts.dataset import CoordinateScalar, TrialFigureTime
from feedbax.contracts.request_refs import RequestId


class FigureTraceMeta(StrictModel):
    layer: str
    group: dict[str, CoordinateScalar]


class FigureNames(StrictModel):
    axes: dict[str, str] = Field(default_factory=dict, exclude_if=lambda value: not value)
    coordinates: dict[str, dict[str, str]] = Field(default_factory=dict, exclude_if=lambda value: not value)


class FigureTaskNames(FigureNames):
    variables: dict[str, str]


class FigurePanelMeta(StrictModel):
    x_axis: str
    y_axis: str
    z_axis: str | None = Field(default=None, exclude_if=lambda value: value is None)
    time: TrialFigureTime | None = None
    time_title: StrictStr | None = Field(default=None, exclude_if=lambda value: value is None)
    """The time axis's inferred title without its unit, which the Interface completes with the unit it shows."""


class FigureRun(StrictModel):
    job_id: str
    request_id: str


class FigureLayoutMeta(StrictModel):
    panels: dict[str, FigurePanelMeta]
    runs: dict[str, tuple[FigureRun, ...]]


class PlotlyTrace(StrictModel):
    model_config = ConfigDict(extra="allow")

    __pydantic_extra__: dict[str, JsonValue] = Field(init=False)
    meta: FigureTraceMeta


class PlotlyLayout(StrictModel):
    model_config = ConfigDict(extra="allow")

    __pydantic_extra__: dict[str, JsonValue] = Field(init=False)
    meta: FigureLayoutMeta


class FigureProduct(StrictModel):
    """Plotly's figure JSON with typed metadata for Studio's clock."""

    data: list[PlotlyTrace]
    layout: PlotlyLayout
    frames: list[dict[str, JsonValue]] | None = None


class StudioFigureMean(StrictModel):
    """A figure drawn as each condition's mean, and the requests whose outputs it read, which the window holds while it
    shows it."""

    figure: FigureProduct
    holds: list[RequestId]
