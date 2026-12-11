"""Revision-bound Task, Objective and Model pairing projections for Studio."""

from typing import Annotated, Literal

from pydantic import Field, JsonValue, RootModel, field_serializer, model_validator

from feedbax.contracts.project_sweep import SetTrialSampling
from feedbax.contracts.base import StrictModel
from feedbax.contracts.expression_storage import AuthoredExpressionValue
from feedbax.contracts.expression_values import (
    Expression, Level, NodePath, Problem, ScopedValue, ScopedValueBase, SetVariableOrigin, ValueType, WeightPart,
)
from feedbax.contracts.jobs import StudioSavedTrainKey
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.model_edit import (
    AxisValueRuns, ListedRuns, StudioEvaluateValueSource,
)
from feedbax.contracts.objective_document import ObjectiveTermValue, Reduction, StoredObjectiveDocument
from feedbax.contracts.project import Pointer, ProjectValueEdit, Sha256
from feedbax.contracts.project_inputs import ProjectName
from feedbax.contracts.studio_field import FieldKindEdit, FieldNameEdit, FieldTextEdit, StudioFieldSiteTables, StudioFieldView
from feedbax.contracts.studio_project import CreateNamedDocument, StudioProjectFilePatch
from feedbax.contracts.studio_refinements import validate_cross_field_refinements
from feedbax.contracts.studio_scene import ScenePoint
from feedbax.contracts.studio_scope import StudioStoreChoice
from feedbax.contracts.member_family import IndexName, StoredFamilyMember
from feedbax.contracts.task_document import (
    EpochSteps, PythonTaskSelection, StoredTaskDocument, StoredValidationTrial, StoredVariable, TaskDocument,
)
from feedbax.contracts.task_structure import TaskStructureChange
from feedbax.contracts.trial_record import TrialAnchorPlace, TrialSignalPlace, TrialVariablePlace


class StudioTrialField(StudioFieldView):
    """A field of the pairing at ``path``; a number the step can sweep carries the step's sweep of it."""

    path: str
    problems: list[Problem] = Field(default_factory=list)
    """The stored value's problems; one about a term of the text carries the term's ``span`` in ``text``."""


class StudioTaskType(StrictModel):
    type: str
    label: str
    parameter_schema: dict[str, JsonValue]


class StudioTrialInput(StrictModel):
    id: str
    address: ModelAddress
    name: str
    type: ValueType | None
    required: bool
    signal_id: str | None
    explicit: bool


class StudioTrialOutput(StrictModel):
    address: ModelAddress
    value: ScopedValue


class StudioTrialReset(StrictModel):
    """A value of the paired Model that a variable of the Task may initialize at the start of each trial."""

    address: ModelAddress
    address_text: str
    """The compact key for this address in a stored Task's links."""
    path: tuple[str, ...]
    """Display segments for enclosing composites, the component, and the state or parameter."""
    type: ValueType
    finest: Level
    required: bool


class StudioTrialUnresolvedLink(StrictModel):
    """A stored link whose address does not name a reset in the paired Model."""

    key: str
    path: tuple[str, ...]
    """Display segments in the same form as a reset's path."""


class StudioTrialDocumentEdit(StrictModel):
    kind: Literal["task", "objective"]
    edits: list[ProjectValueEdit] = Field(min_length=1)


class StudioObjectiveTerm(ObjectiveTermValue):
    """The typed editor value of a new Objective term."""

    label: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)


class StudioTrialObjectiveTermAdd(StrictModel):
    """Add an Objective term under a key allocated by the Service."""

    kind: Literal["add_objective_term"]
    term: StudioObjectiveTerm


class StudioTrialDocumentReset(StrictModel):
    """Give each of ``paths`` in the step's ``document`` the value of that document's base."""

    kind: Literal["reset"]
    document: Literal["task", "objective"]
    paths: list[Pointer] = Field(min_length=1)


class StudioTrialBindingEdit(StrictModel):
    kind: Literal["binding"]
    input_id: str
    signal_id: str | None


class StudioTrialExpressionEdit(StrictModel):
    """An edit of the field at ``path``, one of the view's fields."""

    kind: Literal["expression"]
    path: Pointer
    edit: Annotated[FieldTextEdit | FieldKindEdit | FieldNameEdit, Field(discriminator="kind")]


class StudioTrialStructureEdit(StrictModel):
    """Changes to the structure of the step's task document, made in order as one edit: all of them, or none when one
    is refused."""

    kind: Literal["structure"]
    changes: list[TaskStructureChange] = Field(min_length=1)


class StudioRelatePort(StrictModel):
    kind: Literal["port"]
    address: ModelAddress


class StudioRelatePoint(StrictModel):
    kind: Literal["point"]
    position: ScenePoint


class StudioTrialRelate(StrictModel):
    kind: Literal["relate"]
    first: Annotated[
        TrialAnchorPlace | TrialVariablePlace | TrialSignalPlace | StudioRelatePort, Field(discriminator="kind")
    ]
    second: Annotated[
        TrialAnchorPlace | TrialVariablePlace | TrialSignalPlace | StudioRelatePort | StudioRelatePoint,
        Field(discriminator="kind"),
    ] | None = None


class StudioTrialStepScope(StrictModel):
    kind: Literal["step"]
    chosen_steps: list[ProjectName] = Field(default_factory=list)


class StudioTrialAuthoringRequest(StrictModel):
    revision: Sha256
    run: StudioSavedTrainKey
    change: Annotated[
        StudioTrialDocumentEdit | StudioTrialDocumentReset | StudioTrialBindingEdit
        | StudioTrialExpressionEdit | StudioTrialStructureEdit | StudioTrialRelate | StudioTrialObjectiveTermAdd,
        Field(discriminator="kind"),
    ] | None = None
    store_choice: Sha256 | None = Field(default=None, exclude_if=lambda value: value is None)
    scope: Annotated[
        StudioTrialStepScope | AxisValueRuns | ListedRuns,
        Field(discriminator="kind"),
    ] | None = None


class StudioDocumentChoiceRequest(StrictModel):
    """Point the step of ``run`` at ``document`` in ``role``, for the runs ``scope`` selects (the whole step if none)."""

    revision: Sha256
    run: StudioSavedTrainKey
    role: Literal["model", "task", "objective", "training"]
    document: ProjectName
    scope: Annotated[
        StudioTrialStepScope | AxisValueRuns | ListedRuns,
        Field(discriminator="kind"),
    ] | None = None


class StudioDocumentChoice(StrictModel):
    """The files that store a document choice, against ``revision``."""

    revision: Sha256
    files: list[StudioProjectFilePatch]


class StudioTrialExpressionMenuRequest(StrictModel):
    """One opened expression part from a projected trial authoring view."""

    revision: Sha256
    run: StudioSavedTrainKey
    view: str
    """The token trial authoring answered with for this view."""
    field: Pointer
    """The path of the StudioTrialField that owns the expression."""
    part: NodePath
    """The relative path of the part in the expression. The root path is empty."""


class StudioTrialTaskStructure(StrictModel):
    """What a structure draw of an authoring read's task starts from, sent back by the Interface as the read gave it."""

    task: TaskDocument
    stored: StoredTaskDocument
    """The stored form of ``task``, before scoped Set variables show their entries' values."""
    spellings: dict[str, str] = Field(default_factory=dict, exclude_if=lambda value: not value)
    """How each Set entry's variable is written in the stored task."""
    scoped: dict[str, StoredVariable] = Field(default_factory=dict, exclude_if=lambda value: not value)
    """The value each scoped Set variable shows."""


class StudioTrialStructureRequest(StrictModel):
    """Structure changes, in order, to the task an authoring read drew."""

    structure: StudioTrialTaskStructure
    changes: list[TaskStructureChange] = Field(min_length=1)


class StudioTrialStructureDrawn(StrictModel):
    """The task as the view's authoring read shows it once the changes are stored."""

    kind: Literal["drawn"]
    task: StoredTaskDocument


class StudioTrialStructureRefused(StrictModel):
    kind: Literal["refused"]
    problems: list[Problem] = Field(min_length=1)


class StudioTrialStructureDraw(RootModel[Annotated[
    StudioTrialStructureDrawn | StudioTrialStructureRefused, Field(discriminator="kind"),
]]):
    pass


class StudioMemberRange(StrictModel):
    """The members of a family from position ``first`` on, ``count`` of them, or every one that remains."""

    first: int = Field(default=0, ge=0)
    count: int | None = Field(default=None, ge=0)


class StudioValidationMembersRequest(StrictModel):
    """The members of the validation trial family stored at ``key`` that lie in ``range``."""

    key: str
    trial: StoredValidationTrial
    range: StudioMemberRange = Field(default_factory=StudioMemberRange)


class StudioValidationMember(StrictModel):
    """One member of a validation trial family: its position, its name, and the values it gives with its index values
    bound."""

    ordinal: int
    label: str
    variables: dict[str, AuthoredExpressionValue]
    epoch_steps: dict[str, AuthoredExpressionValue]


class StudioValidationMembersListed(StrictModel):
    kind: Literal["listed"]
    count: int
    """The members the whole family has."""
    members: list[StudioValidationMember]


class StudioValidationMembersRefused(StrictModel):
    kind: Literal["refused"]
    reason: str


class StudioValidationMembers(RootModel[Annotated[
    StudioValidationMembersListed | StudioValidationMembersRefused, Field(discriminator="kind"),
]]):
    pass


class StudioTrialEpoch(StrictModel):
    """An epoch of the paired task; ``steps`` once the Task pairs with the Model."""

    id: str
    name: str
    steps: EpochSteps | None


class StudioTrialEpochInstance(StudioTrialEpoch):
    """One compiled occurrence of an authored epoch in trial order."""

    occurrence: int = Field(ge=0)
    """Zero-based slot in the trial, unique within this list."""
    steps: EpochSteps


class StudioTaskChoice(StrictModel):
    document: ProjectName
    problem_indices: list[Annotated[int, Field(ge=0)]]
    """The choice's problems, as positions in the response's Task problem list."""


class StudioTrialObjectiveSource(StrictModel):
    kind: Literal["train", "synthesize", "own"]
    step: ProjectName


class StudioSetEntryParts(StrictModel):
    """The effective on and off parts of a cooccurring entry."""

    on: WeightPart
    off: WeightPart


class StudioSetFieldEntry(StoredFamilyMember):
    entry: ProjectName | None
    label: str | None
    weight: WeightPart | StudioSetEntryParts | None
    member_count: int | None = None
    chance: float | None = None
    """The chance a trial gets the entry, or one member of a family, worked out from the parts: a part over the sum of
    the parts, each member of a family counting its family's part; On over On and Off for a co-occurring entry.
    None under Listed sampling."""

    @model_validator(mode="after")
    def _entry_label(self):
        validate_cross_field_refinements("StudioSetFieldEntry", self)
        return self


class StudioSetVariableOrigin(SetVariableOrigin):
    label: str
    member_count: int | None


class StudioTrialVariable(ScopedValueBase):
    set_entry: StudioSetVariableOrigin | None = Field(default=None, exclude_if=lambda value: value is None)


class StudioSetField(StrictModel):
    axis: ProjectName
    set: ProjectName
    sampling: SetTrialSampling
    condition: Expression | None = None
    entries: list[StudioSetFieldEntry]


class StudioFamilyValue(StrictModel):
    key: IndexName
    name: str


class StudioFamilyIndex(StrictModel):
    count: int | None
    values: list[StudioFamilyValue] | None = Field(default=None, exclude_if=lambda value: value is None)


class StudioFamily(StrictModel):
    member_count: int | None
    indices: dict[IndexName, StudioFamilyIndex]


class StudioObjectiveTermValues(StrictModel):
    enabled: bool
    reduction: Reduction


class StudioTrialAuthoring(StudioFieldSiteTables):
    revision: Sha256
    run: StudioSavedTrainKey
    view: str
    """Identifies the prepared view for subsequent expression menu requests."""
    model: ProjectName | None
    task_document: ProjectName | None
    objective_document: ProjectName | None
    task: StoredTaskDocument | PythonTaskSelection
    structure: StudioTrialTaskStructure | None = Field(default=None, exclude_if=lambda value: value is None)
    """What a structure draw of ``task`` starts from; None for a Python task."""
    task_source: StudioEvaluateValueSource | None = None
    task_field_sources: dict[str, StudioEvaluateValueSource] = Field(default_factory=dict)
    task_changed: list[Pointer] = Field(default_factory=list)
    """Pointers, at every depth, whose value in the Task document the step reads differs from its base's."""
    objective_changed: list[Pointer] = Field(default_factory=list)
    """The same, in the Objective document."""
    objective: StoredObjectiveDocument | None
    objective_term_values: dict[str, StudioObjectiveTermValues]
    """The parsed values of defaultable term controls, separate from authored field presence."""
    objective_source: StudioTrialObjectiveSource | None = None
    set_fields: list[StudioSetField] = Field(default_factory=list)
    task_types: list[StudioTaskType]
    tasks: list[StudioTaskChoice]
    task_problems: list[Problem]
    """Distinct problems referenced by the Task choices."""
    variables: list[StudioTrialVariable]
    signals: list[ScopedValue]
    epochs: list[StudioTrialEpoch]
    """Authored epochs in editor column order."""
    epoch_instances: list[StudioTrialEpochInstance] = Field(default_factory=list)
    """Compiled epoch occurrences in trial order, with each repeat already expanded."""
    period_seconds: float | None
    n_steps: int | None
    batch_size: int | None
    """How many trials the step runs at once (a Train's batch size, an Evaluate's sampled Trials), which bounds how many
    the clock samples; null for an Evaluate of a fixed cohort's conditions."""
    reads_model: bool
    """Whether the paired task reads the model's outputs, so that no trial can be drawn from it without a model."""
    input_bindings: dict[str, str | None]
    inputs: list[StudioTrialInput]
    outputs: list[StudioTrialOutput]
    resets: list[StudioTrialReset]
    unresolved_links: list[StudioTrialUnresolvedLink]
    fields: list[StudioTrialField]
    """Expression parts are returned by the menu route on request."""
    families: dict[str, StudioFamily] | None = Field(default=None, exclude_if=lambda value: value is None)
    problems: list[Problem]
    created_term: str | None = Field(default=None, exclude_if=lambda value: value is None)
    files: list[StudioProjectFilePatch]
    created: list[CreateNamedDocument] = Field(default_factory=list)
    """Documents the edit creates, written before ``files``, which may name them."""
    store_choices: list[StudioStoreChoice] | None = Field(
        default=None, min_length=1, exclude_if=lambda value: value is None,
    )
    """An unanswered edit. No files or documents are proposed until the caller chooses a store."""

    @field_serializer("task", "objective")
    def _authored_document(self, document: StoredTaskDocument | PythonTaskSelection | StoredObjectiveDocument | None):
        from feedbax.contracts.project_storage import stored_project_value

        # The editor uses field presence to choose between add and replace.
        return stored_project_value(document, keep_explicit=True) if document is not None else None
