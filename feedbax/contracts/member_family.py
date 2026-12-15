"""Shared expansion of authored Objective, Set, and validation-trial families."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import islice, product
from math import prod
from string import Formatter
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, Field, PlainSerializer, StringConstraints

from feedbax.contracts.combinations import (
    DEFAULT_COMBINATION_LIMIT, zip_length,
)
from feedbax.contracts.expression_storage import AuthoredExpressionText, EXPRESSION_MEMBER_RESERVED_KEYS, StoredExpression
from feedbax.contracts.expression_text import parse_sequence_rule, print_stored_expression
from feedbax.contracts.expression_sequence import sequence_definition
from feedbax.contracts.expression_values import (
    DrawValue, Expression, LiteralValue, NameValue, SequenceValue, UnresolvedValue, ValueRecord, children,
)
from feedbax.contracts.identity import derived_once


type IndexName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z_0-9]*$")]


class NamedIndexValue(ValueRecord):
    value: StoredExpression
    label: str | None = Field(default=None, min_length=1)


def _read_index_sequence(value: object) -> SequenceValue | UnresolvedValue:
    if isinstance(value, (SequenceValue, UnresolvedValue)):
        return value
    if not isinstance(value, str):
        raise ValueError("A sequence index requires rule text.")
    parsed = parse_sequence_rule(value)
    return UnresolvedValue(text=value) if isinstance(parsed, tuple) else parsed.value


def _write_index_sequence(value: SequenceValue | UnresolvedValue) -> str:
    printed = print_stored_expression(value)
    assert isinstance(printed, str)
    return printed


type StoredIndexSequence = Annotated[
    SequenceValue | UnresolvedValue,
    BeforeValidator(_read_index_sequence, json_schema_input_type=AuthoredExpressionText),
    PlainSerializer(_write_index_sequence, return_type=AuthoredExpressionText),
]

type IndexRule = (
    StoredIndexSequence | Annotated[dict[IndexName, StoredExpression | NamedIndexValue], Field(min_length=1)]
)


class StoredFamilyMember(ValueRecord):
    over: Annotated[dict[IndexName, IndexRule], Field(min_length=1)] | None = None
    combination: Literal["cross", "zip"] = "cross"


class StoredNamedFamilyMember(StoredFamilyMember):
    label: str = Field(min_length=1)
    member_label: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)
    """Optional template for the generated members' names."""


@dataclass(frozen=True, slots=True)
class FamilySelection:
    key: str
    source_key: str
    coordinates: Mapping[str, str]
    indices: Mapping[str, Expression]
    coordinate_names: Mapping[str, str]
    label: str | None


@dataclass(frozen=True)
class ExpandedFamilyMember[Member: StoredFamilyMember]:
    key: str
    source_key: str
    value: Member
    coordinates: Mapping[str, str]
    indices: Mapping[str, Expression] = field(default_factory=dict)
    coordinate_names: Mapping[str, str] = field(default_factory=dict)


class FamilyProblem(ValueError):
    def __init__(
        self, source_key: str, path: tuple[str, ...], detail: str, coordinates: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(detail)
        self.source_key = source_key
        self.path = path
        self.coordinates = {} if coordinates is None else dict(coordinates)


@dataclass(frozen=True)
class _IndexValue:
    key: str
    value: Expression
    label: str


def _constant(value: Expression) -> bool:
    return not isinstance(value, (NameValue, DrawValue, UnresolvedValue)) and all(
        _constant(child) for _, child in children(value)
    )


def family_reason(reason: str, coordinates: Mapping[str, str]) -> str:
    if not coordinates:
        return reason
    values = ", ".join(f"{name}={value}" for name, value in coordinates.items())
    return f"{reason} (family {values})"


def named_index_name(key: str, value: Expression | NamedIndexValue) -> str:
    return value.label or key if isinstance(value, NamedIndexValue) else key


def named_index_literals(rule: Mapping[str, Expression | NamedIndexValue]) -> bool:
    """Whether every named value is a written scalar, so the index reaches data as its values rather than its keys."""
    return all(
        isinstance(item.value if isinstance(item, NamedIndexValue) else item, LiteralValue) for item in rule.values()
    )


def index_rule_count(rule: IndexRule) -> int:
    """Number of index values, without materializing the sequence."""
    return _index_values(rule)[0]


@derived_once
def _sequence_values(rule: SequenceValue) -> tuple[_IndexValue, ...]:
    values = []
    for position, member in enumerate(sequence_definition(rule).members()):
        number = int(member.value) if rule.rule == "span" else position
        key = str(number) if number >= 0 else f"m{-number}"
        values.append(_IndexValue(key, member, str(print_stored_expression(member))))
    return tuple(values)


def _index_values(rule: IndexRule) -> tuple[int, Iterator[_IndexValue]]:
    if isinstance(rule, UnresolvedValue):
        parsed = parse_sequence_rule(rule.text)
        assert isinstance(parsed, tuple)
        raise ValueError(parsed[0].reason)
    if isinstance(rule, SequenceValue):
        def sequence_values():
            yield from _sequence_values(rule)

        return sequence_definition(rule).count, sequence_values()

    def named_values():
        for key, item in rule.items():
            value = item.value if isinstance(item, NamedIndexValue) else item
            if not _constant(value):
                raise ValueError(f"Index value {key!r} must be a constant expression.")
            yield _IndexValue(key, value, named_index_name(key, item))

    return len(rule), named_values()


def family_coordinate_names(member: StoredFamilyMember, coordinates: Mapping[str, str]) -> dict[str, str]:
    """Read the authored names of known member coordinates for diagnostics."""
    assert member.over is not None
    names = {}
    for axis, key in coordinates.items():
        _, values = _index_values(member.over[axis])
        names[axis] = next(value.label for value in values if value.key == key)
    return names


def _bind(value, bindings: Mapping[str, Expression]):
    if isinstance(value, NameValue):
        return bindings.get(value.reference, value)
    if isinstance(value, BaseModel):
        updates = {}
        for name in type(value).model_fields:
            old = getattr(value, name)
            new = _bind(old, bindings)
            if old is not new:
                updates[name] = new
        return value.model_copy(update=updates) if updates else value
    if isinstance(value, dict):
        changed = {key: _bind(item, bindings) for key, item in value.items()}
        return value if all(value[key] is item for key, item in changed.items()) else changed
    if isinstance(value, tuple):
        changed = tuple(_bind(item, bindings) for item in value)
        return value if all(old is new for old, new in zip(value, changed, strict=True)) else changed
    return value


def bind_family_expression(value: Expression, bindings: Mapping[str, Expression]) -> Expression:
    return _bind(value, bindings)


def _member_name(template: str, names: Mapping[str, str]) -> str:
    parts = []
    for text, name, spec, conversion in Formatter().parse(template):
        parts.append(text)
        if name is not None:
            if name not in names or spec or conversion:
                raise ValueError(f"No family index {name!r} for the label.")
            parts.append(names[name])
    label = "".join(parts)
    if not label.strip():
        raise ValueError("A family member needs a name.")
    return label


def _family_rules(
    key: str, member: StoredFamilyMember,
) -> tuple[dict[str, tuple[int, Iterator[_IndexValue]]], int]:
    if member.over is None:
        if member.combination != "cross":
            raise FamilyProblem(key, ("combination",), "A combination needs an index rule.")
        if isinstance(member, StoredNamedFamilyMember) and member.member_label is not None:
            raise FamilyProblem(key, ("member_label",), "A member name template needs an index rule.")
        return {}, 1

    rules = {}
    definitions = getattr(member, "task_variables", {})
    for name, rule in member.over.items():
        if name in EXPRESSION_MEMBER_RESERVED_KEYS or name in definitions:
            raise FamilyProblem(key, ("over", name), f"{name!r} is reserved or defined by this member.")
        try:
            rules[name] = _index_values(rule)
        except ValueError as error:
            raise FamilyProblem(key, ("over", name), str(error)) from error
    sizes = {name: size for name, (size, _) in rules.items()}
    zipped = member.combination == "zip"
    try:
        count = zip_length(sizes) if zipped else prod(sizes.values())
    except ValueError as error:
        raise FamilyProblem(key, ("combination",), str(error)) from error
    if count > DEFAULT_COMBINATION_LIMIT:
        raise FamilyProblem(key, ("over",), f"A family may generate at most {DEFAULT_COMBINATION_LIMIT:,} members.")
    return rules, count


def family_member_count(key: str, member: StoredFamilyMember) -> int:
    return _family_rules(key, member)[1]


def _index_choices(
    key: str, rules: Mapping[str, tuple[int, Iterator[_IndexValue]]], *, first: bool = False,
) -> dict[str, tuple[_IndexValue, ...]]:
    choices = {}
    for name, (_, values) in rules.items():
        try:
            choices[name] = tuple(islice(values, 1) if first else values)
        except ValueError as error:
            raise FamilyProblem(key, ("over", name), str(error)) from error
    return choices


def _selection(
    key: str, member: StoredFamilyMember, names: Sequence[str], picked: Sequence[_IndexValue], labels: set[str] | None,
) -> FamilySelection:
    """The member that takes ``picked`` of each index, naming it, and refusing a name already in ``labels``."""
    keys = tuple(value.key for value in picked)
    coordinates = dict(zip(names, keys, strict=True))
    indices = {name: value.value for name, value in zip(names, picked, strict=True)}
    coordinate_names = {name: value.label for name, value in zip(names, picked, strict=True)}
    label = None
    if isinstance(member, StoredNamedFamilyMember):
        template = member.member_label
        try:
            label = (
                " ".join((member.label, *coordinate_names.values()))
                if template is None else _member_name(template, coordinate_names)
            )
            if labels is not None:
                if label in labels:
                    raise ValueError(f"Several family members have the label {label!r}.")
                labels.add(label)
        except ValueError as error:
            field_name = "label" if template is None else "member_label"
            raise FamilyProblem(key, (field_name,), str(error), coordinate_names) from error
    return FamilySelection("-".join((key, *keys)), key, coordinates, indices, coordinate_names, label)


def _plain_selection(key: str, member: StoredFamilyMember) -> FamilySelection:
    return FamilySelection(key, key, {}, {}, {}, member.label if isinstance(member, StoredNamedFamilyMember) else None)


def family_selections(
    key: str, member: StoredFamilyMember, *, first: bool = False, unique_labels: bool = False,
) -> Iterator[FamilySelection]:
    """Enumerate a family's addressing and presentation without substituting member bodies."""
    rules, _ = _family_rules(key, member)
    if not rules:
        yield _plain_selection(key, member)
        return

    choices = _index_choices(key, rules, first=first)
    selections = zip(*choices.values(), strict=True) if member.combination == "zip" else product(*choices.values())
    labels = set() if unique_labels else None
    for picked in selections:
        yield _selection(key, member, tuple(choices), picked, labels)


class FamilyPositions:
    """A family's members by position: member ``ordinal`` is the ``ordinal``-th of :func:`expand_family`, and a member
    key names one position. Building it reads each index's values and no member body; binding a member reads no other.
    """

    def __init__(self, key: str, member: StoredFamilyMember) -> None:
        rules, self.count = _family_rules(key, member)
        self.key = key
        self.member = member
        self._choices = _index_choices(key, rules)
        self._positions: dict[str, dict[str, int]] = {}

    def selection(self, ordinal: int) -> FamilySelection:
        if not 0 <= ordinal < self.count:
            raise IndexError(f"Family {self.key!r} has no member {ordinal}; it has {self.count}.")
        if not self._choices:
            return _plain_selection(self.key, self.member)
        names = tuple(self._choices)
        if self.member.combination == "zip":
            picked = [self._choices[name][ordinal] for name in names]
        else:
            picked = []
            for name in reversed(names):
                ordinal, position = divmod(ordinal, len(self._choices[name]))
                picked.append(self._choices[name][position])
            picked.reverse()
        return _selection(self.key, self.member, names, picked, None)

    def member_key(self, ordinal: int) -> str:
        return self.selection(ordinal).key

    def at(self, ordinal: int) -> ExpandedFamilyMember:
        return _expand_selection(self.member, self.selection(ordinal))

    def ordinal(self, member_key: str) -> int | None:
        """The position of the member named ``member_key``, or none where the family has no such member. A member's
        key is the family's, then the key of each index's value, joined by dashes; an index value's key has none."""
        if not self._choices:
            return 0 if member_key == self.key else None
        prefix = f"{self.key}-"
        if not member_key.startswith(prefix):
            return None
        names = tuple(self._choices)
        keys = member_key[len(prefix):].split("-")
        if len(keys) != len(names):
            return None
        positions = []
        for name, index_key in zip(names, keys, strict=True):
            if (position := self._index_positions(name).get(index_key)) is None:
                return None
            positions.append(position)
        if self.member.combination == "zip":
            return positions[0] if len(set(positions)) == 1 else None
        ordinal = 0
        for name, position in zip(names, positions, strict=True):
            ordinal = ordinal * len(self._choices[name]) + position
        return ordinal

    def _index_positions(self, name: str) -> dict[str, int]:
        if name not in self._positions:
            self._positions[name] = {value.key: position for position, value in enumerate(self._choices[name])}
        return self._positions[name]


def member_at[Member: StoredFamilyMember](key: str, member: Member, ordinal: int) -> ExpandedFamilyMember[Member]:
    """The ``ordinal``-th member of the family, bound as :func:`expand_family` binds it, and no other."""
    return FamilyPositions(key, member).at(ordinal)


def member_selections(
    members: Mapping[str, StoredFamilyMember], *, first: bool = False, unique_labels: bool = False,
) -> Iterator[FamilySelection]:
    keys = set(members)
    for key, member in members.items():
        for selection in family_selections(key, member, first=first, unique_labels=unique_labels):
            if selection.coordinates:
                if selection.key in keys:
                    raise FamilyProblem(
                        key, ("over",), f"Generated member key {selection.key!r} already exists.",
                        selection.coordinate_names,
                    )
                keys.add(selection.key)
            yield selection


def _expand_selection[Member: StoredFamilyMember](member: Member, selection: FamilySelection) -> ExpandedFamilyMember[Member]:
    bound = member
    if selection.coordinates:
        bound = _bind(member.model_copy(update={"over": None, "combination": "cross"}), selection.indices)
        if selection.label is not None:
            bound = bound.model_copy(update={"label": selection.label, "member_label": None})
    return ExpandedFamilyMember(
        selection.key, selection.source_key, bound, selection.coordinates, selection.indices, selection.coordinate_names,
    )


def expand_family[Member: StoredFamilyMember](
    key: str, member: Member, *, first: bool = False, unique_labels: bool = False,
) -> Iterator[ExpandedFamilyMember[Member]]:
    """Substitute one ordered family, retaining its authored key and selection in every generated member."""
    for selection in family_selections(key, member, first=first, unique_labels=unique_labels):
        yield _expand_selection(member, selection)


def expand_members[Member: StoredFamilyMember](
    members: Mapping[str, Member], *, first: bool = False, unique_labels: bool = False,
) -> Iterator[ExpandedFamilyMember[Member]]:
    for selection in member_selections(members, first=first, unique_labels=unique_labels):
        yield _expand_selection(members[selection.source_key], selection)
