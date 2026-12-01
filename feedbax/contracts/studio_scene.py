"""Read-only Scene geometry projected from a named authored Model."""

from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, JsonValue, model_validator

from feedbax.contracts.base import StrictModel
from feedbax.contracts.jobs import StudioSavedTrainKey
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.project_inputs import ProjectName
from feedbax.contracts.request_refs import Sha256
from feedbax.contracts.studio_refinements import validate_cross_field_refinements


type ScenePoint = tuple[FiniteFloat, FiniteFloat]
type ScenePose = dict[str, JsonValue]


class SceneAnchorGeometry(StrictModel):
    address: ModelAddress
    signal: ModelAddress | None
    position: ScenePoint


class SceneLinkGeometry(StrictModel):
    body: ModelAddress
    body_name: str
    joint: ModelAddress
    joint_name: str
    start: ScenePoint
    end: ScenePoint
    pivot: ScenePoint


class SceneMuscleGeometry(StrictModel):
    address: ModelAddress
    name: str
    points: Annotated[list[ScenePoint], Field(min_length=2)]


class ScenePointGeometry(StrictModel):
    kind: Literal["point"]
    point: ModelAddress
    position: ScenePoint


class ScenePlanarGeometry(StrictModel):
    kind: Literal["planar"]
    links: Annotated[list[SceneLinkGeometry], Field(min_length=1)]
    muscles: list[SceneMuscleGeometry]


type SceneMechanismGeometry = Annotated[
    ScenePointGeometry | ScenePlanarGeometry, Field(discriminator="kind")
]


class StudioSceneModelSource(StrictModel):
    revision: Sha256
    document_id: ProjectName


class SceneRestRequest(StrictModel):
    kind: Literal["rest"]


class ScenePlannedRequest(StrictModel):
    kind: Literal["planned"]
    run: StudioSavedTrainKey
    trial: str
    selection: Literal["nominal", "sampled", "evaluate"]
    seed: int = Field(default=0, ge=0, lt=2**32)


class SceneRecordedRequest(StrictModel):
    kind: Literal["recorded"]
    result: str = Field(min_length=1)
    poses: Annotated[list[ScenePose], Field(min_length=1)]
    """Recorded sample values by Model address for each frame in this window.

    A mean carries only means of recorded poses of the shown conditions.
    A planar mechanism uses its skeleton/qpos state in compiled joint order.
    """
    initial_pose: ScenePose | None = None
    """A recorded initial pose, or its mean, sent only in the first window of a result."""


class StudioSceneGeometryRequest(StudioSceneModelSource):
    draw: Annotated[SceneRestRequest | ScenePlannedRequest | SceneRecordedRequest, Field(discriminator="kind")]


class SceneModelProblemCause(StrictModel):
    kind: Literal["model_problem"]
    address: ModelAddress
    code: str | None = Field(default=None, exclude_if=lambda value: value is None)


class SceneGeometryMessage(StrictModel):
    kind: Literal["message"]
    message: str


type SceneCause = Annotated[SceneModelProblemCause | SceneGeometryMessage, Field(discriminator="kind")]


class SceneGeometryCannotBeBuilt(StrictModel):
    kind: Literal["geometry_cannot_be_built"]
    cause: SceneCause


class SceneStateNotRetained(StrictModel):
    kind: Literal["state_not_retained"]
    message: str


class SceneGeometryElement(StrictModel):
    address: ModelAddress
    name: str
    diagnostic: SceneGeometryCannotBeBuilt | None = Field(default=None, exclude_if=lambda value: value is None)


class SceneRecordedElement(SceneGeometryElement):
    diagnostic: Annotated[SceneGeometryCannotBeBuilt | SceneStateNotRetained, Field(discriminator="kind")] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )


class StudioSceneGeometryFrame(StrictModel):
    geometry: dict[str, SceneMechanismGeometry]
    """Geometry keyed by full Model address. Missing elements have no geometry."""
    anchors: list[SceneAnchorGeometry] = Field(default_factory=list)


class SceneRest(StrictModel):
    kind: Literal["rest"]
    elements: list[SceneGeometryElement]
    frame: StudioSceneGeometryFrame

    @model_validator(mode="after")
    def _validate_element_coverage(self):
        validate_cross_field_refinements("SceneRest", self)
        return self


class ScenePlanned(StrictModel):
    kind: Literal["planned"]
    elements: list[SceneGeometryElement]
    frame: StudioSceneGeometryFrame

    @model_validator(mode="after")
    def _validate_element_coverage(self):
        validate_cross_field_refinements("ScenePlanned", self)
        return self


class SceneUnposed(StrictModel):
    """The Model at rest, for a planned trial whose reset cannot be built."""

    kind: Literal["unposed"]
    elements: list[SceneGeometryElement]
    frame: StudioSceneGeometryFrame
    cause: SceneCause
    """Why the reset cannot be built."""

    @model_validator(mode="after")
    def _validate_element_coverage(self):
        validate_cross_field_refinements("SceneUnposed", self)
        return self


class SceneRecorded(StrictModel):
    kind: Literal["recorded"]
    elements: list[SceneRecordedElement]
    frames: Annotated[list[StudioSceneGeometryFrame], Field(min_length=1)]
    initial: StudioSceneGeometryFrame | None = Field(default=None, exclude_if=lambda value: value is None)
    """Geometry of the requested recorded initial pose, confined to the first window."""

    @model_validator(mode="after")
    def _validate_element_coverage(self):
        validate_cross_field_refinements("SceneRecorded", self)
        return self


type StudioSceneDrawn = Annotated[SceneRest | ScenePlanned | SceneUnposed | SceneRecorded, Field(discriminator="kind")]


class StudioSceneGeometryResponse(StudioSceneModelSource):
    project_id: ProjectName
    drawn: StudioSceneDrawn
