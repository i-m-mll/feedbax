"""Changes to a task document's structure: its members, their types, its cells' spans and its links."""

from typing import Annotated, Literal

from pydantic import Field

from feedbax.contracts.base import StrictModel
from feedbax.contracts.expression_storage import AuthoredExpressionText
from feedbax.contracts.expression_values import Expression, LiteralValue, ValueType
from feedbax.contracts.member_family import IndexName
from feedbax.contracts.task_document import Marker

type Member = Literal["variable", "epoch", "signal"]


class AddMember(StrictModel):
    """A new member named ``name`` at ``index`` (the end when None); a variable or signal has ``type``, and a variable
    initializes the Model fields of ``initializes``."""

    op: Literal["add"]
    member: Member
    name: str = Field(min_length=1)
    index: int | None = Field(default=None, ge=0)
    type: ValueType | None = None
    initializes: tuple[str, ...] = ()


class RemoveMember(StrictModel):
    op: Literal["remove"]
    member: Member
    id: str


class RenameMember(StrictModel):
    op: Literal["rename"]
    member: Member
    id: str
    name: str = Field(min_length=1)


class MoveMember(StrictModel):
    op: Literal["move"]
    member: Member
    id: str
    index: int = Field(ge=0)


class SetType(StrictModel):
    """The member takes ``type``, and its values become that type's zero."""

    op: Literal["set_type"]
    member: Literal["variable", "signal"]
    id: str
    type: ValueType


class SetSpan(StrictModel):
    """The cell spans ``first_epoch`` through ``last_epoch``; the signal's other cells give up the epochs it takes."""

    op: Literal["set_span"]
    signal: str
    cell: str
    first_epoch: str
    last_epoch: str


class MakeAbsent(StrictModel):
    """The cell is removed: the epochs it spanned read the signal's absent value."""

    op: Literal["absent"]
    signal: str
    cell: str


class MakePresent(StrictModel):
    """A cell over ``epoch``, which no cell of the signal spans."""

    op: Literal["present"]
    signal: str
    epoch: str
    text: str | None = None


class SetLink(StrictModel):
    """The Model field at compact ``address_text`` takes ``variable``'s value, or no variable's when None."""

    op: Literal["link"]
    address_text: str
    variable: str | None


class RepeatEpochs(StrictModel):
    op: Literal["repeat"]
    first_epoch: str
    last_epoch: str
    count: Expression = LiteralValue(value=2)


class SetRepeatCount(StrictModel):
    op: Literal["set_repeat_count"]
    id: str
    count: Expression


class RemoveRepeat(StrictModel):
    op: Literal["remove_repeat"]
    id: str


class SetVariableCount(StrictModel):
    op: Literal["set_variable_count"]
    id: str
    count: Expression | None


class SetVariableMarker(StrictModel):
    op: Literal["set_variable_marker"]
    id: str
    marker: Marker | None


class AddValidationTrial(StrictModel):
    """A validation trial named ``name`` at ``index`` (the end when None). Its key is made from the name and never
    changes; it starts with the variables and epoch steps of the trial before it, or, when that trial is a family, of
    its first member, whose index values are bound. A family whose members cannot be listed gives its cells as written."""

    op: Literal["add_validation_trial"]
    name: str = Field(min_length=1)
    index: int | None = Field(default=None, ge=0)


class AddValidationColumn(StrictModel):
    """Every validation trial gives the Task's variable or epoch ``id``: the variable's value, or the epoch's length
    in steps."""

    op: Literal["add_validation_column"]
    member: Literal["variable", "epoch"]
    id: str


class SetValidationIndex(StrictModel):
    """The validation trial ``trial`` ranges over the family index ``index`` by the text rule ``rule``; the trial
    becomes a family when it was not one."""

    op: Literal["set_validation_index"]
    trial: str
    index: IndexName
    rule: AuthoredExpressionText


class AddValidationIndexValue(StrictModel):
    """The family index ``index`` of the validation trial ``trial`` gains a value named ``label``; its key is made from
    the label and never changes. The index is added when the trial has none of that name."""

    op: Literal["add_validation_index_value"]
    trial: str
    index: IndexName
    label: str = Field(min_length=1)
    value: AuthoredExpressionText


type TaskStructureChange = Annotated[
    AddMember | RemoveMember | RenameMember | MoveMember | SetType | SetSpan | MakeAbsent | MakePresent | SetLink
    | RepeatEpochs | SetRepeatCount | RemoveRepeat | SetVariableCount | SetVariableMarker
    | AddValidationTrial | AddValidationColumn | SetValidationIndex | AddValidationIndexValue,
    Field(discriminator="op"),
]
