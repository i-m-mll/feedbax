"""Revision-bound edits of Sets and of how a step uses them, and the projection of one Set on a step's Model."""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from feedbax.contracts.base import StrictModel
from feedbax.contracts.expression_storage import AuthoredExpressionText, AuthoredExpressionValue
from feedbax.contracts.expression_values import ValueType, WeightPart
from feedbax.contracts.member_family import IndexName
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.refusal import AnyRefusal
from feedbax.contracts.jobs import StudioSavedTrainKey
from feedbax.contracts.project_inputs import ProjectName
from feedbax.contracts.studio_refinements import validate_cross_field_refinements
from feedbax.contracts.request_refs import Sha256
from feedbax.contracts.studio_authoring import StudioRunSelection
from feedbax.contracts.studio_project import CreateNamedDocument, StudioProjectFilePatch
from feedbax.contracts.studio_scope import StudioSetEntryRef, StudioStoreChoice
from feedbax.contracts.stored_members import StoredAddressedMembers, StoredMemberKey, StoredMembers
from feedbax.contracts.studio_trials import StudioMemberRange
from feedbax.contracts.task_document import StoredVariable

type SetUse = Literal["across_runs", "in_trials"]
"""How a step uses a Set: one run per entry, or its entries given to the trials of each run."""


class DuplicateRun(StudioRunSelection):
    """Give each selected run a copy with its differences.

    The runs of one value of a named axis give that axis, or the set it reads, a value; any other selection gives the
    step an axis of the run and its copy over the selected runs, every run of the step when no rows are given.
    """

    kind: Literal["duplicate_run"]


class SaveSet(StrictModel):
    """Make the step's inline axis a new Set document the axis reads."""

    kind: Literal["save_set"]
    step: ProjectName
    axis: ProjectName


class InlineSet(StrictModel):
    """Give the step's axis the values of the set it reads."""

    kind: Literal["inline_set"]
    step: ProjectName
    axis: ProjectName


class ApplySet(StrictModel):
    """Use a Set on the step: across runs, as an axis of its sweep, or in trials, with Weighted sampling."""

    kind: Literal["apply_set"]
    step: ProjectName
    set: ProjectName
    use: SetUse = "across_runs"


class NewSet(StrictModel):
    """Make an empty Set, and use it on the step when ``use`` is given."""

    kind: Literal["new_set"]
    step: ProjectName
    use: SetUse | None = None


class SetToField(StrictModel):
    kind: Literal["set_to_field"]
    step: ProjectName
    axis: ProjectName


class SetToSweep(StrictModel):
    kind: Literal["set_to_sweep"]
    step: ProjectName
    axis: ProjectName


class SetFieldSampling(StrictModel):
    """Set how a step's trials get entries of a Set it uses in trials. Each entry's chance is kept where the new
    sampling can hold it."""

    kind: Literal["set_field_sampling"]
    step: ProjectName
    axis: ProjectName
    sampling: Literal["listed", "weighted", "cooccurring"]


class RemoveSetField(StrictModel):
    """Stop using a Set in a step's trials, with its sampling, weights and condition."""

    kind: Literal["remove_set_field"]
    step: ProjectName
    axis: ProjectName


class SetFieldWeight(StrictModel):
    """Set one weight in a trial Set. Use a null entry for None and a part for a co-occurring entry."""

    kind: Literal["set_field_weight"]
    step: ProjectName
    axis: ProjectName
    entry: ProjectName | None
    part: Literal["on", "off"] | None = None
    weight: WeightPart


class RemoveAxisValue(StrictModel):
    """Remove a value of a named axis or an entry of the set it reads; an inline axis left with one value that makes
    no difference is removed."""

    kind: Literal["remove_value"]
    step: ProjectName
    axis: ProjectName
    value: ProjectName


class AddSetEntry(StrictModel):
    """Add an entry with no differences to a Set: the one ``axis`` of the step reads, or ``set``.

    The entry's key is made from ``label``, or from a run's numbered name when there is none, and never changes.
    """

    kind: Literal["add_set_entry"]
    step: ProjectName
    axis: ProjectName | None = None
    set: ProjectName | None = None
    label: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _one_set(self) -> "AddSetEntry":
        validate_cross_field_refinements("AddSetEntry", self)
        return self


class _EntryEdit(StrictModel):
    step: ProjectName
    """The step the Set is shown on: the edit is stored for the steps that use the Set, asking first when that
    reaches past this step."""
    set: ProjectName
    entry: ProjectName


class RenameSetEntry(_EntryEdit):
    kind: Literal["rename_set_entry"]
    label: str = Field(min_length=1)


class DuplicateSetEntry(_EntryEdit):
    """Add a copy of the entry after it, under the next numbered label."""

    kind: Literal["duplicate_set_entry"]


class MoveSetEntry(_EntryEdit):
    kind: Literal["move_set_entry"]
    index: int = Field(ge=0)


class RemoveSetEntry(_EntryEdit):
    """Remove the entry, and the weights the steps that use the Set give it."""

    kind: Literal["remove_set_entry"]


class SetEntryVariable(_EntryEdit):
    """Give the entry's variable with ``label`` the value ``value``, adding it when the entry has none.

    An added variable takes ``type``, or the type of a constant ``value``, or a real number.
    """

    kind: Literal["set_entry_variable"]
    label: str = Field(min_length=1)
    value: AuthoredExpressionText
    type: ValueType | None = None


class RemoveSetEntryVariable(_EntryEdit):
    """Remove the entry's variable with ``label``; refused while a change of the entry reads it."""

    kind: Literal["remove_set_entry_variable"]
    label: str = Field(min_length=1)


class RenameSetVariable(StrictModel):
    """Give every entry's variable labelled ``label`` the label ``name``; keys do not change."""

    kind: Literal["rename_set_variable"]
    step: ProjectName
    set: ProjectName
    label: str = Field(min_length=1)
    name: str = Field(min_length=1)


class SetEntryIndex(_EntryEdit):
    """Give the entry's family index ``index`` the text rule ``rule`` (``0..3``), adding the index when it has none.

    An entry with an index is a family.
    """

    kind: Literal["set_entry_index"]
    index: IndexName
    rule: AuthoredExpressionText


class RenameSetEntryIndex(_EntryEdit):
    kind: Literal["rename_set_entry_index"]
    index: IndexName
    name: IndexName


class RemoveSetEntryIndex(_EntryEdit):
    """Remove the index; an entry left with none is a plain entry."""

    kind: Literal["remove_set_entry_index"]
    index: IndexName


class AddIndexValue(_EntryEdit):
    """Add a named value to the index, adding the index when the entry has none. The value's key is made from
    ``label`` and never changes."""

    kind: Literal["add_index_value"]
    index: IndexName
    label: str = Field(min_length=1)
    value: AuthoredExpressionText


class _IndexValueEdit(_EntryEdit):
    index: IndexName
    value_key: IndexName


class RenameIndexValue(_IndexValueEdit):
    kind: Literal["rename_index_value"]
    label: str = Field(min_length=1)


class SetIndexValue(_IndexValueEdit):
    kind: Literal["set_index_value"]
    value: AuthoredExpressionText


class RemoveIndexValue(_IndexValueEdit):
    """Remove the named value; an index left with none is removed."""

    kind: Literal["remove_index_value"]


class SetEntryCombination(_EntryEdit):
    kind: Literal["set_entry_combination"]
    combination: Literal["cross", "zip"]


class SetEntryMemberNames(_EntryEdit):
    """The template the family's members are named by, ``{index}`` standing for an index's value; none names them
    by the label and their index values."""

    kind: Literal["set_entry_member_names"]
    template: str | None = Field(min_length=1)


class SetEntryTask(StrictModel):
    """Write the Task variables or links held by one entry of the Set ``axis`` of the step reads, or of ``set``."""

    kind: Literal["set_entry_task"]
    step: ProjectName
    axis: ProjectName | None = None
    set: ProjectName | None = None
    entry: ProjectName
    task_variables: StoredMembers[StoredVariable] | None = None
    task_links: StoredAddressedMembers[StoredMemberKey] | None = None

    @model_validator(mode="after")
    def _one_set(self) -> "SetEntryTask":
        validate_cross_field_refinements("SetEntryTask", self)
        return self


class StudioSetEditRequest(StrictModel):
    revision: Sha256
    selection: StudioRunSelection | None = None
    store_choice: Sha256 | None = None
    command: Annotated[
        DuplicateRun | SaveSet | InlineSet | ApplySet | NewSet | SetToField | SetToSweep | SetFieldWeight
        | SetFieldSampling | RemoveSetField
        | RemoveAxisValue | AddSetEntry | SetEntryTask
        | RenameSetEntry | DuplicateSetEntry | MoveSetEntry | RemoveSetEntry
        | SetEntryVariable | RemoveSetEntryVariable | RenameSetVariable
        | SetEntryIndex | RenameSetEntryIndex | RemoveSetEntryIndex
        | AddIndexValue | RenameIndexValue | SetIndexValue | RemoveIndexValue
        | SetEntryCombination | SetEntryMemberNames,
        Field(discriminator="kind"),
    ]


class StudioAxisValue(StrictModel):
    axis: ProjectName
    value: ProjectName


class StudioSetEdit(StrictModel):
    """The files that store the edit, after the documents it creates; ``selected`` is the value Duplicate Run made,
    ``entry`` the entry an edit added."""

    revision: Sha256
    files: list[StudioProjectFilePatch]
    created: list[CreateNamedDocument] = Field(default_factory=list)
    selected: StudioAxisValue | None = None
    entry: StudioSetEntryRef | None = None
    problems: list[AnyRefusal] = Field(default_factory=list)
    store_choices: list[StudioStoreChoice] | None = None


class StudioSetsOfferedRequest(StrictModel):
    revision: Sha256
    step: ProjectName


class StudioSetsOffered(StrictModel):
    sets: list[ProjectName]


class StudioEntryRange(StrictModel):
    """The entries of a Set from position ``first`` on, ``count`` of them, or every one that remains."""

    first: int = Field(default=0, ge=0)
    count: int | None = Field(default=None, ge=0)


class StudioEntryKeys(StrictModel):
    """The entries of a Set with these keys; a key the Set no longer has is left out."""

    keys: list[ProjectName]


class StudioSetViewRequest(StrictModel):
    """Read the ``entries`` of the Set ``set`` on ``step``; with ``run``, the first of the selected runs, as those runs
    use it in trials."""

    revision: Sha256
    step: ProjectName
    set: ProjectName
    run: StudioSavedTrainKey | None = None
    entries: StudioEntryRange | StudioEntryKeys = Field(default_factory=StudioEntryRange)


class StudioSetTrialFitRequest(StrictModel):
    """Count the entries of the Set ``set`` that can be used in the trials of ``step``."""

    revision: Sha256
    step: ProjectName
    set: ProjectName


class StudioSetTrialFit(StrictModel):
    entries: int
    fitting: int
    """The entries with no change that applies only between runs, on any Model the step reads."""


type SetChangeMark = Literal["added", "changed", "removed"]


class StudioSetChange(StrictModel):
    """One change an entry makes to the step's Model, or to a Train step's training.

    ``name`` names the changed element with labels, a composite's path before it (``Sensory noise › Noise.output →
    Sum.in_1``); an attachment's ``name`` is its owner's, and ``attachment`` the vocabulary id of its operation or kind
    (``add``, ``delay``); a changed field of a component is ``field``, its path under the component.

    A change of training has no ``address``: its ``name`` is the setting's labels (``Channels › Position unit``) and
    ``value`` the label of the class or the number it is given, where it is one.
    """

    address: ModelAddress | None = None
    mark: SetChangeMark
    name: str
    value: str | None = None
    attachment: str | None = None
    field: list[str] = Field(default_factory=list)
    between_runs: bool
    """The change cannot be switched within one run, so the entry can be used across runs and not in trials."""
    problem: str | None = None


class StudioSetVariable(StrictModel):
    key: ProjectName
    variable: StoredVariable
    initializes: list[str] = Field(default_factory=list)
    """The address texts of the Model fields the entry links to the variable."""
    problem: str | None = None


class StudioSetMemberValue(StrictModel):
    label: str
    value: AuthoredExpressionValue
    """The variable's value with the member's index values bound."""


class StudioSetMember(StrictModel):
    key: ProjectName
    """The member's run value across runs, and its Set choice in trials."""
    label: str
    indices: dict[IndexName, str]
    """Each index's value, by name, as the member's name shows it."""
    variables: list[StudioSetMemberValue]


class StudioSetPlacedMember(StudioSetMember):
    ordinal: int
    """The member's position in its entry's family."""


class StudioMemberKey(StrictModel):
    key: ProjectName


class StudioSetMembersRequest(StrictModel):
    """The members of the family entry ``entry`` of the Set ``set``: those in a range, or the one with a key."""

    revision: Sha256
    set: ProjectName
    entry: ProjectName
    members: StudioMemberRange | StudioMemberKey = Field(default_factory=StudioMemberRange)


class StudioSetMembers(StrictModel):
    count: int
    """The members the whole family has."""
    members: list[StudioSetPlacedMember]


class StudioSetIndexValue(StrictModel):
    key: IndexName
    label: str
    value: AuthoredExpressionValue


class StudioSetIndex(StrictModel):
    """A family index: a text ``rule`` (``0..3``), or named ``values``."""

    name: IndexName
    rule: AuthoredExpressionText | None = None
    values: list[StudioSetIndexValue] = Field(default_factory=list)
    problem: str | None = None


class StudioSetViewEntry(StrictModel):
    """An entry as stored, at position ``ordinal`` of its Set, with its family fields, and its changes and Problems on
    the step's Model.

    A family has ``over``, its indices in order, and ``member_count``; ``member_names`` is its members' name template.
    Its members are read by range.
    """

    ordinal: int
    key: ProjectName
    label: str
    over: list[StudioSetIndex] = Field(default_factory=list)
    combination: Literal["cross", "zip"] = "cross"
    member_names: str | None = None
    member_count: int | None = None
    variables: list[StudioSetVariable] = Field(default_factory=list)
    changes: list[StudioSetChange] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)


class StudioSetViewModel(StrictModel):
    """The Set's entries drawn on one Model the step's runs read: ``document`` is the Model's document, ``label`` names
    it when the runs read several."""

    document: str | None = None
    label: str | None = None
    entries: list[StudioSetViewEntry]


class StudioSetView(StrictModel):
    """The entries asked for of one Set, drawn once on each Model a step's runs read, or once with no Model when they
    read none. ``count`` is the entries the Set has; ``variable_labels`` are all its entries' variable labels in the
    order they first occur."""

    set: ProjectName
    label: str
    count: int
    variable_labels: list[str]
    models: list[StudioSetViewModel]
