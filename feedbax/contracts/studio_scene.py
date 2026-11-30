"""Read-only Scene geometry projected from a named authored Model."""

from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, JsonValue

from feedbax.contracts.base import StrictModel
from feedbax.contracts.domain import DomainDiagnostic
from feedbax.contracts.jobs import StudioSavedTrainKey
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.project_inputs import ProjectName
from feedbax.contracts.request_refs import Sha256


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


class SceneGeometryElement(StrictModel):
    address: ModelAddress
    name: str


class SceneRecordedElement(SceneGeometryElement):
    diagnostic: DomainDiagnostic | None = Field(default=None, exclude_if=lambda value: value is None)


class StudioSceneGeometryFrame(StrictModel):
    geometry: dict[str, SceneMechanismGeometry]
    """Geometry keyed by full Model address. Missing elements have no geometry."""
    anchors: list[SceneAnchorGeometry] = Field(default_factory=list)


class SceneRest(StrictModel):
    kind: Literal["rest"]
    elements: list[SceneGeometryElement]
    frame: StudioSceneGeometryFrame


class ScenePlanned(StrictModel):
    kind: Literal["planned"]
    elements: list[SceneGeometryElement]
    frame: StudioSceneGeometryFrame


class SceneRecorded(StrictModel):
    kind: Literal["recorded"]
    elements: list[SceneRecordedElement]
    frames: Annotated[list[StudioSceneGeometryFrame], Field(min_length=1)]
    initial: StudioSceneGeometryFrame | None = Field(default=None, exclude_if=lambda value: value is None)
    """Geometry of the requested recorded initial pose, confined to the first window."""


type StudioSceneDrawn = Annotated[SceneRest | ScenePlanned | SceneRecorded, Field(discriminator="kind")]


class StudioSceneGeometryResponse(StudioSceneModelSource):
    project_id: ProjectName
    drawn: StudioSceneDrawn
