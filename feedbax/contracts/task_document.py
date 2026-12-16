"""Authored Task documents and their lowering for execution."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import IntEnum
from functools import partial
from itertools import product
from typing import Annotated, Literal

from pydantic import Field, JsonValue, model_validator

from feedbax.contracts.identity import derived_once
from feedbax.contracts.base import StrictModel
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.expression_sequence import structural_integer
from feedbax.contracts.expression_storage import (
    EXPRESSION_MEMBER_RESERVED_KEYS, StoredExpression, StoredTime, lower_expression, store_expression,
)
from feedbax.contracts.expression_units import UNITS
from feedbax.contracts.expression_values import (
    ANGLE, LENGTH, TIME, Expression, LiteralValue, Problem, SequenceValue, UnresolvedValue, ValueBase, ValueRecord, ValueType,
)
from feedbax.contracts.member_family import (
    ExpandedFamilyMember, FamilyProblem, FamilySelection, IndexName, IndexRule, NamedIndexValue, StoredFamilyMember,
    StoredNamedFamilyMember, expand_members, member_selections,
)
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.request_refs import axis_values_id

from feedbax.contracts.stored_members import (
    StoredAddressedMembers,
    StoredMemberKey,
    StoredMembers,
    StoredModelAddressKey,
    keyed_members,
    project_member,
)
from feedbax.contracts.time_units import TimeValue, length_steps, literal_time
from feedbax.contracts.window import StoredWindow, Window

TASK_DOCUMENT_SCHEMA_ID = "feedbax.spec.task_document"
STORED_TASK_DOCUMENT_SCHEMA_ID = "feedbax.spec.task_document.v2"


class SetEntryRef(ValueRecord):
    """A Set entry a step's trials read: the axis that places its Set, and the entry's authored key."""

    axis: str
    entry: str


class SetInterventionKey(StrictModel):
    """A Set entry's intervention as a trial record names it: where it acts, and the entry by its axis and authored key."""

    address: ModelAddress
    axis: str
    entry: str

    def to_text(self) -> str:
        return canonical_json_v2_bytes(self.model_dump(mode="json")).decode("utf-8")


class SetMemberCoordinates(ValueRecord):
    """Stable entry and index values of a generated listed member."""

    entry: str
    family: dict[str, str | LiteralValue]


class SetVariableChoices(ValueRecord):
    """Entry identities indexed by the variable's recorded integer or Boolean value."""

    set: str
    entries: tuple[str | None, ...]
    members: dict[str, SetMemberCoordinates] = Field(default_factory=dict, exclude_if=lambda value: not value)


class Marker(ValueRecord):
    """The Scene mark for a Task point."""

    shape: Literal["circle", "square", "triangle"]
    filled: bool


class _TaskMember(ValueRecord):
    id: str


class _NamedTaskMember(_TaskMember):
    name: str


class _LabelledTaskMember(ValueRecord):
    label: str = Field(min_length=1)


def _lower_optional(value: StoredExpression | None) -> Expression | None:
    return lower_expression(value) if value is not None else None


def _store_optional(value: Expression | None, scopes: Mapping[str, str] | None = None) -> StoredExpression | None:
    return store_expression(value, scopes=scopes) if value is not None else None


def _check_expression_keys(keys: Iterable[str]) -> None:
    if reserved := EXPRESSION_MEMBER_RESERVED_KEYS.intersection(keys):
        raise ValueError(f"These Task keys are reserved in expressions: {', '.join(sorted(reserved))}.")


class _VariableFields[ExpressionT](ValueRecord):
    type: ValueType
    value: ExpressionT
    count: ExpressionT | None = Field(default=None, exclude_if=lambda value: value is None)
    set_choices: SetVariableChoices | None = Field(default=None, exclude_if=lambda value: value is None)
    marker: Marker | None = Field(default=None, exclude_if=lambda value: value is None)


class Variable(_VariableFields[Expression], _NamedTaskMember):
    pass


class StoredVariable(_VariableFields[StoredExpression], _LabelledTaskMember):
    def lower(self, key: str) -> Variable:
        return project_member(self, Variable, {"value": lower_expression, "count": _lower_optional},
                              id=key, name=self.label)

    @classmethod
    def from_lowered(cls, variable: Variable, *, scopes: Mapping[str, str] | None = None) -> "StoredVariable":
        return project_member(variable, cls, {
            "value": partial(store_expression, scopes=scopes), "count": partial(_store_optional, scopes=scopes),
        }, label=variable.name)


class _LengthFields[ExpressionT](ValueRecord):
    """The epoch lasts its ``length``; a length that varies is bounded by ``max_steps``."""

    kind: Literal["length"] = "length"
    length: ExpressionT
    max_steps: int | None = Field(default=None, ge=0)


class Length(_LengthFields[Expression]):
    pass


class StoredLength(_LengthFields[StoredExpression]):
    pass


class Rest(ValueRecord):
    """The epoch lasts what the trial's fixed length leaves."""

    kind: Literal["rest"] = "rest"


class _UntilFields[ExpressionT, TimeT](ValueRecord):
    """Test a Boolean condition on entry and each step, up to a required time limit."""

    kind: Literal["until"] = "until"
    condition: ExpressionT
    limit: TimeT


class Until(_UntilFields[Expression, TimeValue]):
    pass


class StoredUntil(_UntilFields[StoredExpression, StoredTime]):
    pass


type End = Annotated[Length | Rest | Until, Field(discriminator="kind")]
type StoredEnd = Annotated[StoredLength | Rest | StoredUntil, Field(discriminator="kind")]


def _paired_epoch_end(end: End, step_seconds: float) -> End:
    match end:
        case Length(length=LiteralValue(unit=unit, value=value) as length) if (
            unit in UNITS and unit != "st" and UNITS[unit].dimensions == TIME and type(value) is not bool
        ):
            time, field = literal_time(length), "length"
        case Until(limit=TimeValue(unit="s") as limit):
            time, field = limit, "limit"
        case _:
            return end
    try:
        steps = length_steps(time, step_seconds)
    except ValueError:
        # The compiler reports the invalid length against the authored field.
        return end
    value = LiteralValue(value=steps, unit="st") if field == "length" else TimeValue(value=steps, unit="st")
    return end.model_copy(update={field: value})


class StoredTaskDraftError(ValueError):
    """A saved Task field whose draft value has no executable representation."""

    def __init__(self, path: tuple[str, ...], text: str, detail: str) -> None:
        super().__init__(detail)
        self.path = path
        self.text = text


def _lower_end(epoch: str, end: StoredEnd) -> End:
    if isinstance(end, StoredLength):
        return project_member(end, Length, {"length": lower_expression})
    if isinstance(end, StoredUntil):
        if isinstance(end.limit, UnresolvedValue):
            raise StoredTaskDraftError(
                ("epochs", epoch, "end", "limit"), end.limit.text, "An Until limit needs a literal time in seconds or steps.",
            )
        return project_member(end, Until, {"condition": lower_expression})
    return end


def _stored_end(end: End, scopes: Mapping[str, str] | None) -> StoredEnd:
    if isinstance(end, Length):
        return project_member(end, StoredLength, {"length": partial(store_expression, scopes=scopes)})
    if isinstance(end, Until):
        return project_member(end, StoredUntil, {"condition": partial(store_expression, scopes=scopes)})
    return end


class EpochEnd(IntEnum):
    UNREACHED = 0
    LENGTH = 1
    CONDITION = 2
    LIMIT = 3


class _EpochFields[EndT](ValueRecord):
    end: EndT


class Epoch(_EpochFields[End], _NamedTaskMember):
    pass


class StoredEpoch(_EpochFields[StoredEnd], _LabelledTaskMember):
    pass


class _RepeatFields[ExpressionT](ValueRecord):
    """Repeat the inclusive span of authored epochs a fixed total number of times."""

    first_epoch: str
    last_epoch: str
    count: ExpressionT


class Repeat(_RepeatFields[Expression], _TaskMember):
    pass


class StoredRepeat(_RepeatFields[StoredExpression]):
    pass


class EpochSteps(ValueRecord):
    """The fewest, the nominal and the most steps an epoch of a compiled task lasts."""

    least: int = Field(ge=0)
    nominal: int = Field(ge=0)
    greatest: int = Field(ge=0)


class _CellFields[ExpressionT](ValueRecord):
    first_epoch: str
    last_epoch: str
    value: ExpressionT


class Cell(_CellFields[Expression], _TaskMember):
    pass


class StoredCell(_CellFields[StoredExpression]):
    pass


class _SignalFields[CellsT, ExpressionT, WindowT, AddressT](ValueRecord):
    type: ValueType
    cells: CellsT
    absent: ExpressionT | None = None
    window: WindowT | None = Field(default=None, exclude_if=lambda value: value is None)
    intervention: AddressT | None = Field(default=None, exclude_if=lambda value: value is None)
    """The canonical Model address of the intervention this generated signal gates."""
    set_entry: SetEntryRef | None = Field(default=None, exclude_if=lambda value: value is None)
    """The Set entry whose intervention this generated signal gates, where a Set entry's does."""


class Signal(_SignalFields[tuple[Cell, ...], Expression, Window, str], _NamedTaskMember):
    pass


class StoredSignal(_SignalFields[StoredMembers[StoredCell], StoredExpression, StoredWindow, StoredModelAddressKey],
                   _LabelledTaskMember):
    pass


class Link(ValueRecord):
    model_field: str
    variable: str


class TaskAdditions(StrictModel):
    """Task variables and links that are in effect with a Set entry."""

    task_variables: tuple[Variable, ...] = Field(default=(), exclude_if=lambda value: not value)
    task_links: tuple[Link, ...] = Field(default=(), exclude_if=lambda value: not value)


def _lower_variables(variables: dict[str, StoredVariable]) -> tuple[Variable, ...]:
    return tuple(variable.lower(key) for key, variable in variables.items())


def _stored_variables(
    variables: tuple[Variable, ...], scopes: Mapping[str, str] | None = None,
) -> dict[str, StoredVariable]:
    return keyed_members((variable.id, StoredVariable.from_lowered(variable, scopes=scopes)) for variable in variables)


def _lower_links(links: dict[str, str]) -> tuple[Link, ...]:
    return tuple(Link(model_field=ModelAddress.from_authored_text(address).to_text(), variable=key)
                 for address, key in links.items())


def _stored_links(links: tuple[Link, ...]) -> dict[str, str]:
    return keyed_members((ModelAddress.from_text(link.model_field).to_authored_text(), link.variable) for link in links)


class StoredTaskAdditions(StrictModel):
    """Variables and Model-address links contributed by a stored Set entry or sweep value."""

    task_variables: StoredMembers[StoredVariable] = Field(default_factory=dict, exclude_if=lambda value: not value)
    task_links: StoredAddressedMembers[StoredMemberKey] = Field(
        default_factory=dict, exclude_if=lambda value: not value,
    )

    @model_validator(mode="after")
    def _valid_keys(self) -> "StoredTaskAdditions":
        _check_expression_keys(self.task_variables)
        return self

    def lower(self) -> TaskAdditions:
        return project_member(self, TaskAdditions, {
            "task_variables": _lower_variables,
            "task_links": _lower_links,
        })

    @classmethod
    def from_lowered(cls, additions: TaskAdditions) -> "StoredTaskAdditions":
        return project_member(additions, cls, {
            "task_variables": _stored_variables,
            "task_links": _stored_links,
        })


type ValidationIndex = SequenceValue | Annotated[tuple[tuple[IndexName, Expression], ...], Field(min_length=1)]


def _lower_validation_index(index: IndexRule) -> ValidationIndex:
    if not isinstance(index, dict):
        return index
    return tuple(
        (key, lower_expression(value.value if isinstance(value, NamedIndexValue) else value))
        for key, value in index.items()
    )


class ValidationTrialV2(ValueRecord):
    id: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)
    variables: dict[str, Expression] = Field(default_factory=dict)
    epoch_steps: dict[str, Annotated[int, Field(strict=True, ge=0)]] = Field(default_factory=dict)
    epoch_rules: dict[str, Expression] = Field(default_factory=dict, exclude_if=lambda value: not value)
    over: tuple[tuple[IndexName, ValidationIndex], ...] = Field(default=(), exclude_if=lambda value: not value)
    combination: Literal["cross", "zip"] = Field(default="cross", exclude_if=lambda value: value == "cross")

    @model_validator(mode="after")
    def _rule_shape(self) -> "ValidationTrialV2":
        if self.over:
            if self.epoch_steps or len({name for name, _ in self.over}) != len(self.over):
                raise ValueError("A trial family needs distinct indices and states its epoch steps as rules.")
            if any(isinstance(index, tuple) and len({key for key, _ in index}) != len(index)
                   for _, index in self.over):
                raise ValueError("A trial family index needs distinct value IDs.")
        elif self.epoch_rules or self.combination != "cross":
            raise ValueError("A combination and epoch rules need family indices.")
        return self


ValidationTrial = ValidationTrialV2


@dataclass(frozen=True, slots=True)
class ValidationTrialMember:
    id: str | None
    base_id: str | None
    rule: ValidationTrial
    coordinates: Mapping[str, str]
    indices: Mapping[str, Expression]
    set_entries: Mapping[str, str]


class ValidationTrialProblem(Problem):
    """A lowered rule's failure with presentation-neutral coordinates for authoring."""

    coordinates: dict[str, str] = Field(exclude=True)
    expression_reason: str = Field(exclude=True)


class StoredValidationTrial(StoredNamedFamilyMember):
    variables: dict[StoredMemberKey, StoredExpression] = Field(default_factory=dict)
    epoch_steps: dict[StoredMemberKey, StoredExpression] = Field(default_factory=dict)

    @classmethod
    def from_lowered(cls, trial: ValidationTrial, *, label: str) -> "StoredValidationTrial":
        values = {"label": label}
        if trial.variables or "variables" in trial.model_fields_set:
            values["variables"] = {name: store_expression(value) for name, value in trial.variables.items()}
        if trial.epoch_steps or trial.epoch_rules or "epoch_steps" in trial.model_fields_set:
            values["epoch_steps"] = {
                **{name: LiteralValue(value=count) for name, count in trial.epoch_steps.items()},
                **{name: store_expression(value) for name, value in trial.epoch_rules.items()},
            }
        if trial.over:
            values["over"] = {
                name: index if isinstance(index, SequenceValue) else {key: store_expression(value) for key, value in index}
                for name, index in trial.over
            }
            if trial.combination != "cross":
                values["combination"] = trial.combination
        return cls.model_validate(values)


def _validation_rule_error(
    source: str, path: tuple[str, ...], reason: str, coordinates: Mapping[str, str],
) -> StoredTaskDraftError:
    if coordinates:
        indices = ", ".join(f"{name}={value}" for name, value in coordinates.items())
        reason = f"{reason} (validation trial {source}: {indices})"
    return StoredTaskDraftError(("validation_trials", source, *path), "", reason)


def _validation_selections(
    trials: Mapping[str, StoredValidationTrial], *, first: bool = False,
) -> Iterator[FamilySelection]:
    names = set()
    try:
        for selection in member_selections(trials, first=first):
            label = selection.label
            if label in names:
                raise FamilyProblem(selection.source_key, ("label",),
                                    f"Several validation trials have the label {label!r}.", selection.coordinates)
            names.add(label)
            yield selection
    except FamilyProblem as error:
        raise _validation_rule_error(error.source_key, error.path, str(error), error.coordinates) from error


def _first_validation_trials(trials: Mapping[str, StoredValidationTrial]) -> tuple[ValidationTrial, ...]:
    try:
        names = set()
        lowered = []
        for member in expand_members(trials, first=True):
            if member.value.label in names:
                raise FamilyProblem(member.source_key, ("label",),
                                    f"Several validation trials have the label {member.value.label!r}.", member.coordinates)
            names.add(member.value.label)
            lowered.append(_lower_validation_trial(member))
        return tuple(lowered)
    except FamilyProblem as error:
        raise _validation_rule_error(error.source_key, error.path, str(error), error.coordinates) from error


def _lower_validation_rules(trials: Mapping[str, StoredValidationTrial]) -> tuple[ValidationTrial, ...]:
    for _ in _validation_selections(trials):
        pass
    return tuple(
        _lower_validation_trial(ExpandedFamilyMember(key, key, trial, {})) if trial.over is None else
        project_member(trial, ValidationTrial, {
            "variables": lambda values: {name: lower_expression(value) for name, value in values.items()},
            "over": lambda axes: tuple((name, _lower_validation_index(index)) for name, index in axes.items()),
        }, id=key, epoch_steps={}, epoch_rules={
            name: lower_expression(value) for name, value in trial.epoch_steps.items()
        })
        for key, trial in trials.items()
    )


def _lower_validation_trial(member: ExpandedFamilyMember[StoredValidationTrial]) -> ValidationTrial:
    def epoch_steps(values):
        checked = {}
        for epoch, expression in values.items():
            try:
                count = structural_integer(expression)
                if count < 0:
                    raise ValueError("Validation epoch step count must be non-negative.")
            except ValueError as error:
                raise _validation_rule_error(
                    member.source_key, ("epoch_steps", epoch), str(error), member.coordinates,
                ) from error
            checked[epoch] = count
        return checked

    return project_member(member.value, ValidationTrial, {
        "variables": lambda values: {name: lower_expression(value) for name, value in values.items()},
        "epoch_steps": epoch_steps,
    }, id=member.key, over=())


class ValidationTrialKeys(ValueRecord):
    identity: Literal["base_id"]
    entry_variables: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    """Set entry variables still use the full trial ID."""


class TaskDocument(ValueRecord):
    id: str
    variables: tuple[Variable, ...]
    epochs: tuple[Epoch, ...] = Field(min_length=1)
    signals: tuple[Signal, ...]
    repeats: tuple[Repeat, ...] = Field(default=(), exclude_if=lambda value: not value)
    links: tuple[Link, ...] = ()
    fixed_steps: int | None = Field(default=None, ge=0)
    validation_trials: tuple[ValidationTrial, ...] = Field(
        default=(ValidationTrial(),), min_length=1
    )
    validation_set_axes: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    validation_trial_keys: ValidationTrialKeys | None = Field(default=None, exclude_if=lambda value: value is None)
    """A lowered Evaluate override. By default trial keys derive from the full trial ID."""

    @model_validator(mode="after")
    def _validation_trial_ids(self) -> "TaskDocument":
        if len(set(self.validation_set_axes)) != len(self.validation_set_axes):
            raise ValueError("A listed Set axis may occur once in the validation rule.")
        if self.validation_trial_keys is not None:
            if not self.validation_set_axes:
                raise ValueError("Pairing listed trials needs a listed Set axis.")
            if set(self.validation_trial_keys.entry_variables).difference(variable.id for variable in self.variables):
                raise ValueError("A paired listed Set names an unknown entry variable.")
        if self.validation_trials == (ValidationTrial(),):
            return self
        ids = tuple(rule.id for rule in self.validation_trials if rule.id is not None)
        if len(ids) != len(self.validation_trials):
            raise ValueError("Only the default empty validation trial may be anonymous.")
        if len(set(ids)) != len(ids):
            raise ValueError("Validation trial IDs must be unique.")
        return self

    def without_markers(self) -> "TaskDocument":
        """The computational Task, with its Scene-only metadata removed."""
        if not any(variable.marker is not None for variable in self.variables):
            return self
        return self.model_copy(update={"variables": tuple(
            variable if variable.marker is None else variable.model_copy(update={"marker": None})
            for variable in self.variables
        )})

    def with_member_keys_as_names(self) -> "TaskDocument":
        """Use stable Task variable, epoch, and signal keys in scientific requests."""
        if all(member.name == member.id for group in (self.variables, self.epochs, self.signals) for member in group):
            return self
        return self._named_by_key()

    @derived_once
    def _named_by_key(self) -> "TaskDocument":
        return self.model_copy(update={
            field: tuple(member if member.name == member.id else member.model_copy(update={"name": member.id})
                         for member in group)
            for field, group in (("variables", self.variables), ("epochs", self.epochs), ("signals", self.signals))
        })

    def with_paired_epoch_steps(self, step_seconds: float | UnresolvedValue | None) -> "TaskDocument":
        """Write fixed epoch ends on the paired Model's sampled clock."""
        if step_seconds is None or isinstance(step_seconds, UnresolvedValue):
            return self
        epochs = tuple(
            epoch if (end := _paired_epoch_end(epoch.end, step_seconds)) is epoch.end
            else epoch.model_copy(update={"end": end})
            for epoch in self.epochs
        )
        if all(new is old for new, old in zip(epochs, self.epochs, strict=True)):
            return self
        return self.model_copy(update={"epochs": epochs})

    def for_execution(self, *, step_seconds: float | UnresolvedValue | None = None) -> "TaskDocument":
        """Project a Task onto the fields and stable names used in scientific requests."""
        return self.without_markers().with_member_keys_as_names().with_paired_epoch_steps(step_seconds)


    def validation_set_choices(self) -> dict[str, tuple[str, ...]]:
        """The listed axes, in placement order, refer to the existing Task selectors."""
        if not self.validation_set_axes:
            return {}
        selectors = {variable.id: variable.set_choices for variable in self.variables if variable.set_choices is not None}
        if missing := set(self.validation_set_axes).difference(selectors):
            raise ValueError(f"Unknown listed Set selectors: {', '.join(sorted(missing))}.")
        return {axis: tuple(entry for entry in selectors[axis].entries if entry is not None)
                for axis in self.validation_set_axes}

    def validation_members(self) -> Iterator[ValidationTrialMember]:
        """Enumerate the cohort without substituting variable and epoch expressions."""
        from feedbax.contracts.project_sweep import DEFAULT_SWEEP_ROW

        indexed = {rule.id or DEFAULT_SWEEP_ROW: rule for rule in self.validation_trials}
        families = {
            key: StoredFamilyMember.model_construct(over={
                name: index if isinstance(index, SequenceValue) else dict(index) for name, index in rule.over
            } or None, combination=rule.combination)
            for key, rule in indexed.items()
        }
        axes = self.validation_set_choices()
        crossings = []
        for entries in product(*axes.values()):
            selected = dict(zip(axes, entries, strict=True))
            crossings.append((axis_values_id(selected), selected))
        for selection in member_selections(families):
            rule = indexed[selection.source_key]
            base = selection.key if rule.id is not None else None
            for suffix, entries in crossings:
                trial_id = f"{base or DEFAULT_SWEEP_ROW}--{suffix}" if suffix else base
                yield ValidationTrialMember(trial_id, base, rule, selection.coordinates, selection.indices, entries)

    @property
    def condition_ids(self) -> tuple[str, ...]:
        """List the explicit validation trial IDs in execution order."""
        if not self.validation_set_axes and not any(trial.over for trial in self.validation_trials):
            return tuple(row.id for row in self.validation_trials if row.id is not None)
        return tuple(member.id for member in self.validation_members() if member.id is not None)

    def validation_trial_families(self) -> dict[str, tuple[str, ...]]:
        """Map the family key to all of its members, including listed Set coordinates."""
        if not any(trial.over for trial in self.validation_trials):
            return {}
        families: dict[str, list[str]] = {}
        for member in self.validation_members():
            if member.rule.over:
                assert member.rule.id is not None and member.id is not None
                families.setdefault(member.rule.id, []).append(member.id)
        return {key: tuple(ids) for key, ids in families.items()}


def _lower_signal(key: str, signal: StoredSignal) -> Signal:
    cells = tuple(project_member(cell, Cell, {"value": lower_expression}, id=cell_key)
                  for cell_key, cell in signal.cells.items())
    return project_member(signal, Signal, {
        "absent": _lower_optional,
        "window": lambda window: window.lower() if window is not None else None,
        "intervention": lambda address: ModelAddress.from_authored_text(address).to_text() if address is not None else None,
    }, id=key, name=signal.label, cells=cells)


def _stored_signal(signal: Signal, scopes: Mapping[str, str] | None) -> StoredSignal:
    cells = keyed_members((cell.id, project_member(cell, StoredCell, {"value": partial(store_expression, scopes=scopes)}))
                          for cell in signal.cells)
    return project_member(signal, StoredSignal, {
        "absent": partial(_store_optional, scopes=scopes),
        "window": lambda window: StoredWindow.from_lowered(window, scopes=scopes) if window is not None else None,
        "intervention": lambda address: ModelAddress.from_text(address).to_authored_text() if address is not None else None,
    }, label=signal.name, cells=cells)


def _stored_validation_trials(trials: tuple[ValidationTrial, ...]) -> dict[str, StoredValidationTrial]:
    if trials == (ValidationTrial(),):
        return {}
    projected = []
    for number, trial in enumerate(trials, 1):
        if trial.id is None:
            raise ValueError("Authored validation trials require member keys.")
        projected.append((trial.id, StoredValidationTrial.from_lowered(trial, label=f"Trial {number}")))
    return keyed_members(projected)


class StoredTaskDocument(ValueRecord):
    """Task payload in authored order, with keys separate from presentation labels."""

    id: str
    variables: StoredMembers[StoredVariable]
    epochs: StoredMembers[StoredEpoch] = Field(min_length=1)
    signals: StoredMembers[StoredSignal]
    repeats: StoredMembers[StoredRepeat] = Field(default_factory=dict, exclude_if=lambda value: not value)
    links: StoredAddressedMembers[StoredMemberKey] = Field(default_factory=dict)
    fixed_steps: int | None = Field(default=None, ge=0)
    validation_trials: StoredMembers[StoredValidationTrial] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _unique_expression_keys(self) -> "StoredTaskDocument":
        overlap = self.variables.keys() & self.signals.keys()
        if overlap:
            raise ValueError(f"Task variable and signal keys must be disjoint: {', '.join(sorted(overlap))}.")
        _check_expression_keys((*self.variables, *self.signals))
        return self

    def validation_trial_labels(self) -> dict[str, str]:
        labels = {}
        for selection in _validation_selections(self.validation_trials):
            assert selection.label is not None
            labels[selection.key] = selection.label
        return labels

    def validation_trial_families(self) -> dict[str, tuple[str, ...]]:
        """Map each authored family key to its generated trial IDs in execution order."""
        families: dict[str, list[str]] = {}
        for member in _validation_selections(self.validation_trials):
            if member.coordinates:
                families.setdefault(member.source_key, []).append(member.key)
        return {key: tuple(ids) for key, ids in families.items()}

    @derived_once
    def lower(self, *, first: bool = False) -> TaskDocument:
        return project_member(self, TaskDocument, {
            "variables": _lower_variables,
            "epochs": lambda epochs: tuple(
                project_member(epoch, Epoch, id=key, name=epoch.label, end=_lower_end(key, epoch.end))
                for key, epoch in epochs.items()
            ),
            "signals": lambda signals: tuple(_lower_signal(key, signal) for key, signal in signals.items()),
            "repeats": lambda repeats: tuple(
                project_member(repeat, Repeat, {"count": lower_expression}, id=key) for key, repeat in repeats.items()
            ),
            "links": _lower_links,
            "validation_trials": lambda trials: (
                _first_validation_trials(trials) if first else _lower_validation_rules(trials)
            ) or (ValidationTrial(),),
        })

    @classmethod
    def from_lowered(
        cls, task: TaskDocument, *, validation_trials: Mapping[str, StoredValidationTrial] | None = None,
        scopes: Mapping[str, str] | None = None,
    ) -> "StoredTaskDocument":
        """Project a Task, retaining supplied authored rules for an expanded cohort."""
        overrides = {"validation_trials": validation_trials} if validation_trials is not None else {}
        return project_member(task, cls, {
            "variables": partial(_stored_variables, scopes=scopes),
            "epochs": lambda epochs: keyed_members(
                (epoch.id, project_member(epoch, StoredEpoch, {"end": partial(_stored_end, scopes=scopes)},
                                          label=epoch.name))
                for epoch in epochs
            ),
            "signals": lambda signals: keyed_members((signal.id, _stored_signal(signal, scopes)) for signal in signals),
            "repeats": lambda repeats: keyed_members(
                (repeat.id, project_member(repeat, StoredRepeat, {"count": partial(store_expression, scopes=scopes)}))
                for repeat in repeats
            ),
            "links": _stored_links,
            "validation_trials": _stored_validation_trials,
        }, **overrides)


def add_to_task(task: TaskDocument, additions: Iterable[TaskAdditions]) -> TaskDocument:
    """Add selected entry variables and links once, rejecting competing definitions."""
    variables = {variable.id: variable for variable in task.variables}
    names = {variable.name: variable.id for variable in task.variables}
    links = {link.model_field: link for link in task.links}
    for entry in additions:
        for variable in entry.task_variables:
            if (
                variable.id in variables and variables[variable.id] != variable
                or variable.name in names and names[variable.name] != variable.id
            ):
                raise ValueError(f"Set Task variable {variable.name!r} has a competing definition.")
            variables[variable.id] = variable
            names[variable.name] = variable.id
        for link in entry.task_links:
            if link.model_field in links and links[link.model_field] != link:
                raise ValueError(f"Set links compete for Model field {link.model_field}.")
            links[link.model_field] = link
    return task.model_copy(update={"variables": tuple(variables.values()), "links": tuple(links.values())})


BLANK_TASK = TaskDocument(
    id="task", variables=(), signals=(),
    epochs=(Epoch(id="epoch", name="epoch", end=Length(length=LiteralValue(value=1, unit="s"))),),
)
"""What New makes of a task: one epoch, and nothing else."""

BLANK_STORED_TASK = StoredTaskDocument.from_lowered(BLANK_TASK)


VALUE_TYPES: tuple[tuple[str, ValueType], ...] = (
    ("Number", ValueType(base=ValueBase.REAL)),
    ("Integer", ValueType(base=ValueBase.INTEGER)),
    ("Boolean", ValueType(base=ValueBase.BOOLEAN)),
    ("Duration", ValueType(base=ValueBase.REAL, dimensions=TIME)),
    ("Distance", ValueType(base=ValueBase.REAL, dimensions=LENGTH)),
    ("Angle", ValueType(base=ValueBase.REAL, dimensions=ANGLE)),
    ("Point", ValueType(base=ValueBase.REAL, shape=(2,), dimensions=LENGTH, space="point")),
    ("Displacement", ValueType(base=ValueBase.REAL, shape=(2,), dimensions=LENGTH, space="free")),
    ("Velocity", ValueType(base=ValueBase.REAL, shape=(2,), dimensions=LENGTH.combine(TIME, -1), space="free")),
    ("Vector", ValueType(base=ValueBase.REAL, shape=(2,))),
)
"""The types a variable or a signal can have, each by its name."""


PYTHON_TASK_SCHEMA_ID = "feedbax.spec.python_task"


class PythonTaskSelection(ValueRecord):
    type: str
    params: dict[str, JsonValue] = Field(default_factory=dict)


type TaskSource = TaskDocument | PythonTaskSelection
"""A Task given as a document or as a Python Task with its parameters."""
