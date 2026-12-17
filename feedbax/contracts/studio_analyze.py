"""Managed Analyze authoring projections and the edits of a step's analysis document."""

from typing import Annotated, Literal

from pydantic import Field, JsonValue

from feedbax.contracts.analysis_document import DatasetSource, ElementPath
from feedbax.contracts.base import StrictModel
from feedbax.contracts.dataset import DimensionSize, FieldDType, Name, StackCoordinateKind, TrialFigureTime
from feedbax.contracts.figure_document import ContinuousPalette, OrdinalPalette, StoredFigureDocument, StoredFigureLayer
from feedbax.contracts.refusal import AnyRefusal
from feedbax.contracts.jobs import StudioSavedTrainKey
from feedbax.contracts.operation import OperationDefinition, SelectorSetting
from feedbax.contracts.project import DocumentEdit, Pointer, Sha256
from feedbax.contracts.project_inputs import DocumentInputReference, NonemptyText, ProjectName, StepReference
from feedbax.contracts.stored_members import StoredMemberKey
from feedbax.contracts.studio_trials import StudioMemberRange
from feedbax.contracts.studio_project import CreateNamedDocument, StudioProjectFilePatch, StudioProjectMembers
from feedbax.contracts.table_document import NumberFormat


class StudioAnalyzeWire(StrictModel):
    """Bind ``role`` of the operation or figure ``element`` to ``source``, reviewed against the plan's ports. Inside a
    composite, ``source`` names an input or an element of the composite."""

    kind: Literal["wire"]
    element: ElementPath
    role: ProjectName
    source: DatasetSource


class StudioAnalyzeDeclare(StrictModel):
    """Wire ``role`` of the operation ``element`` to an input of the document that the chosen steps bind to
    ``binding``, declaring the input when none of the role's kind is bound to it. Inside a composite, each composite
    on the way passes the input in, by an input of its own of that kind that it already wires to it, or a new one."""

    kind: Literal["declare"]
    element: ElementPath
    role: ProjectName
    binding: StepReference | DocumentInputReference


class StudioAnalyzeEdit(StrictModel):
    """Set or remove values of the composed analysis document: an element added, a parameter, a caption. A path
    reaches inside a composite as ``/operations/<composite>/base/inline/...``, whether it is inline or names a
    document."""

    kind: Literal["edit"]
    edits: list[DocumentEdit] = Field(min_length=1)


class StudioAnalyzeRemove(StrictModel):
    """Remove the operation or figure ``element`` and every input bound to it, and a composite's output it gives with
    every input bound to that."""

    kind: Literal["remove"]
    element: ElementPath


class StudioAnalyzeReset(StrictModel):
    """Give each of ``paths`` the value the document's base has there."""

    kind: Literal["reset"]
    paths: list[Pointer] = Field(min_length=1)


class StudioAnalyzeAddFigureLayer(StrictModel):
    """Add a layer to the view's inline Figure under a Service-allocated key."""

    kind: Literal["add_figure_layer"]
    view: ProjectName
    layer: StoredFigureLayer


class StudioAnalyzeGroup(StrictModel):
    """Move the operations ``elements``, all held by the card or all by one composite, into one composite under a
    generated key; no request changes."""

    kind: Literal["group"]
    elements: Annotated[list[ElementPath], Field(min_length=1)]
    label: NonemptyText | None = None


class StudioAnalyzeUngroup(StrictModel):
    """Replace the composite ``element`` by the operations it holds; no request changes."""

    kind: Literal["ungroup"]
    element: ElementPath


class StudioAnalyzeSaveAsDocument(StrictModel):
    """Write the inline composite ``element``'s content as a new Analysis document, which it is then based on; no
    request changes."""

    kind: Literal["save_as_document"]
    element: ElementPath
    label: NonemptyText | None = None


class StudioAnalyzeRegrouped(StrictModel):
    """What `feedbax analysis` saved: the composite it made, saved or dissolved, and the document Save As Document
    made."""

    element: ElementPath
    document: ProjectName | None = None
    members: StudioProjectMembers


type StudioAnalyzeRegroup = StudioAnalyzeGroup | StudioAnalyzeUngroup | StudioAnalyzeSaveAsDocument


type StudioAnalyzeChange = Annotated[
    StudioAnalyzeWire | StudioAnalyzeDeclare | StudioAnalyzeEdit | StudioAnalyzeRemove | StudioAnalyzeReset
    | StudioAnalyzeAddFigureLayer | StudioAnalyzeGroup | StudioAnalyzeUngroup | StudioAnalyzeSaveAsDocument,
    Field(discriminator="kind"),
]


class StudioAnalyzeRequest(StrictModel):
    """Read the step's authoring catalog, and store ``change`` for the ``chosen_steps`` (the step alone when none)."""

    revision: Sha256
    key: StudioSavedTrainKey
    change: StudioAnalyzeChange | None = None
    chosen_steps: list[ProjectName] = Field(default_factory=list)


class StudioCoordinateAddress(StrictModel):
    """A coordinate of a planned dataset: the step input or the operation output it is of, and its name."""

    source: DatasetSource
    coordinate: Name


class StudioChoice(StrictModel):
    value: JsonValue
    label: NonemptyText


class StudioAnalyzeValuesRequest(StrictModel):
    """The choices of the coordinate at ``address``, as the run ``key`` reads it, that lie in ``range``."""

    revision: Sha256
    key: StudioSavedTrainKey
    address: StudioCoordinateAddress
    range: StudioMemberRange = Field(default_factory=StudioMemberRange)


class StudioAnalyzeValues(StrictModel):
    count: int
    """The choices the whole coordinate has."""
    choices: list[StudioChoice]


class StudioFigureLayerValues(StrictModel):
    name: NonemptyText
    fill_alpha: float | None = Field(default=None, exclude_if=lambda value: value is None)


class StudioFigureColorScaleValues(StrictModel):
    name: NonemptyText
    legend: bool
    palette: ContinuousPalette | OrdinalPalette


class StudioFigurePanelValues(StrictModel):
    name: NonemptyText


class StudioAnalyzeFigureValues(StrictModel):
    layers: dict[StoredMemberKey, StudioFigureLayerValues]
    color_scales: dict[Name, StudioFigureColorScaleValues]
    panels: dict[StoredMemberKey, StudioFigurePanelValues]


class StudioAnalyzeTableColumnValues(StrictModel):
    header: str | None
    format: NumberFormat | None


class StudioAnalyzeTableValues(StrictModel):
    columns: list[StudioAnalyzeTableColumnValues]


class StudioNameChoices(StrictModel):
    """The variables, dimensions, coordinates, fields or Task variables of the bound dataset, or the states of the bound Model, a setting may
    name."""

    kind: Literal[
        "variable", "dimension", "dimensions", "coordinate", "coordinates", "field", "task_variable", "task_variables",
        "model_states", "model_signals", "model_wires",
    ]
    choices: list[StudioChoice]


class StudioPortField(StrictModel):
    """A field of a planned dataset, as the page reads it."""

    dims: tuple[Name, ...]
    dtype: FieldDType | None = Field(default=None, exclude_if=lambda value: value is None)
    label: str | None = None
    trial_time: TrialFigureTime | None = Field(default=None, exclude_if=lambda value: value is None)
    stack_kind: StackCoordinateKind | None = Field(default=None, exclude_if=lambda value: value is None)


class StudioDatasetPort(StrictModel):
    """The fields of one planned dataset."""

    variables: dict[Name, StudioPortField]
    selected_variables: dict[Name, StudioPortField] = Field(default_factory=dict, exclude_if=lambda value: not value)
    coordinates: dict[Name, StudioPortField]


STATED_CHOICES = 64
"""The longest list of choices a reply states whole."""


class StudioListedValues(StrictModel):
    """Values the plan knows, each a choice by its label. ``authoring/analyze-values`` reads at ``address`` a list of
    which not all are ``stated``."""

    kind: Literal["listed"]
    address: StudioCoordinateAddress
    count: int = Field(ge=0)
    stated: list[StudioChoice]
    """Every choice of a list of at most ``STATED_CHOICES``; of a longer one, those of the values the document stores here."""


class StudioRunValues(StrictModel):
    """Values whose membership can be checked only after the request runs."""

    kind: Literal["at_run"]
    dtype: Literal["integer", "real", "boolean", "id"]
    units: str | None = Field(default=None, exclude_if=lambda unit: unit is None)


class StudioCoordinateChoice(StrictModel):
    value: Name
    label: NonemptyText
    values: Annotated[StudioListedValues | StudioRunValues, Field(discriminator="kind")]


class StudioFigurePort(StrictModel):
    """The fields and binding choices a figure can author on one planned dataset source."""

    fields: dict[Name, StudioPortField]
    dimensions: dict[Name, Name]
    """The coordinate that names each selectable dimension."""
    position: list[StudioChoice]
    continuous_color: list[StudioChoice]
    ordinal_color: list[StudioChoice]
    line_dash: list[StudioChoice]
    group: list[StudioChoice]
    selection: list[StudioCoordinateChoice]
    index_selection: list[StudioChoice]
    """Coordinates that can also be selected by a zero-based position."""


class StudioFigureCoordinateName(StrictModel):
    kind: Literal["named"]
    label: NonemptyText


class StudioFigureCoordinateProblem(StrictModel):
    kind: Literal["problem"]
    detail: NonemptyText


type StudioFigureSelectionCoordinate = Annotated[
    StudioFigureCoordinateName | StudioFigureCoordinateProblem, Field(discriminator="kind"),
]


class _StudioFigureBinding(StrictModel):
    coordinate: StudioFigureSelectionCoordinate | None = Field(default=None, exclude_if=lambda value: value is None)
    """The coordinate's own status when this binding stores a selection of one of its values."""


class StudioFigureBindingName(_StudioFigureBinding):
    kind: Literal["named"]
    label: NonemptyText


class StudioFigureBindingAtRun(_StudioFigureBinding):
    kind: Literal["at_run"]


class StudioFigureBindingProblem(_StudioFigureBinding):
    kind: Literal["problem"]
    detail: NonemptyText


type StudioFigureBinding = Annotated[
    StudioFigureBindingName | StudioFigureBindingAtRun | StudioFigureBindingProblem, Field(discriminator="kind"),
]


class StudioValueChoices(StrictModel):
    """The coordinates of the bound dataset a setting may take a value of, with each one's values."""

    kind: Literal["coordinate_value"]
    coordinates: list[StudioCoordinateChoice]


class StudioMemberChoices(StrictModel):
    """The values of the one coordinate a setting takes several of."""

    kind: Literal["coordinate_values"]
    values: Annotated[StudioListedValues | StudioRunValues, Field(discriminator="kind")]


type StudioDirectSettingChoices = Annotated[
    StudioNameChoices | StudioValueChoices | StudioMemberChoices, Field(discriminator="kind"),
]


class StudioDependentChoices(StrictModel):
    """The choices available for each name accepted by another setting."""

    kind: Literal["by_setting"]
    setting: SelectorSetting
    by_value: dict[Name, StudioDirectSettingChoices]


type StudioSettingChoices = Annotated[
    StudioNameChoices | StudioValueChoices | StudioMemberChoices | StudioDependentChoices, Field(discriminator="kind"),
]


class SourceVerdict(StrictModel):
    """An input or output a role could read, and why it does not fit when it does not."""

    source: DatasetSource
    refused: NonemptyText | None = Field(default=None, exclude_if=lambda reason: reason is None)


class StudioInputSource(StrictModel):
    """One thing a declared input is bound to, named outside its group's frame."""

    group: list[NonemptyText] = Field(default_factory=list, exclude_if=lambda value: not value)
    """The path of the step's group, outermost first."""
    name: NonemptyText
    """The step's or document's label."""
    output: list[NonemptyText] = Field(default_factory=list, exclude_if=lambda value: not value)
    """The card output read: its element's label, then the output's."""


class StudioAnalyzeAuthoring(StrictModel):
    revision: Sha256
    document: ProjectName
    operations: list[OperationDefinition]
    states: StudioDatasetPort | None
    """The port of the step's ``states`` input, including the coordinates of its member stack."""
    operation_outputs: dict[ProjectName, dict[ProjectName, StudioDatasetPort]] = Field(default_factory=dict)
    """The ports of the run's operation outputs, by element and product, including carried or mapped stack coordinates."""
    sources: dict[ProjectName, dict[ProjectName, list[SourceVerdict]]]
    """Every input and output each role of a plannable element could read, with the reason for each that does not fit,
    by receiving element and role."""
    input_names: dict[ProjectName, list[StudioInputSource]] = Field(default_factory=dict)
    """Each declared input's name: what the step binds it to, or one source named by its kind while it is unbound."""
    choices: dict[ProjectName, dict[SelectorSetting, StudioSettingChoices]] = Field(default_factory=dict)
    """Each operation element's choices for the settings its dataset inputs declare, from its planned input ports."""
    figure: StoredFigureDocument
    figure_values: dict[ProjectName, StudioAnalyzeFigureValues]
    """Layer names, span styles, and color scales of the Analysis document's inline views."""
    table_values: dict[ProjectName, StudioAnalyzeTableValues]
    """Each table's default column headings and formats, in authored column order."""
    figure_roles: dict[ProjectName, dict[Name, NonemptyText]] = Field(default_factory=dict)
    """Each view's data roles, in the figure's order, with the name Studio shows for each."""
    figure_inputs: dict[ProjectName, StudioFigurePort] = Field(default_factory=dict)
    """Figure authoring projections of the Analyze step's bound dataset inputs."""
    figure_outputs: dict[ProjectName, dict[ProjectName, StudioFigurePort]] = Field(default_factory=dict)
    """Figure authoring projections of the Analyze step's operation outputs, by element and product."""
    figure_bindings: dict[ProjectName, dict[Pointer, StudioFigureBinding]] = Field(default_factory=dict)
    """The status of each stored binding, by figure and pointer relative to its figure document."""
    created_layer: StoredMemberKey | None = Field(default=None, exclude_if=lambda key: key is None)
    changed: list[Pointer] = Field(default_factory=list)
    """The pointers at which the document's composed content differs from its base's."""
    files: list[StudioProjectFilePatch] = Field(default_factory=list)
    created: list[CreateNamedDocument] = Field(default_factory=list)
    problems: list[AnyRefusal] = Field(default_factory=list)
    """Problems in this run's authoring catalog, with field pointers relative to their analysis elements."""


MAX_OPERATION_DATASET_PAGE = 256


class StudioRemovedName(StrictModel):
    """A step label's value in a result whose step or operation the project no longer holds, in place of its name. The
    page gives it a word of its own."""

    removed: Literal["step", "operation"]
    number: int = Field(ge=1)
    """Which of the result's removed steps or operations it is, in the order its labels state them."""


class StudioOperationDatasetPage(StrictModel):
    """A bounded page of one field, flattened in the descriptor's dimension order."""

    field: Name
    offset: DimensionSize
    total: DimensionSize
    values: list[JsonValue] = Field(max_length=MAX_OPERATION_DATASET_PAGE)
    """Nonfinite numbers and wide integers use strings; complex numbers give real and imaginary parts."""
