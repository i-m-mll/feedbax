"""The layout of gathered members stacked along their labels, decided without reading any dataset."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import product
from math import prod

from pydantic import JsonValue

from feedbax.contracts.dataset import FieldDescriptor, FieldDType
from feedbax.contracts.identity import content_key
from feedbax.contracts.operation import DatasetPort, common_coordinate_value_labels, with_coordinate_value_labels
from feedbax.contracts.project_sweep import (
    SweepCoordinate, SweepInputMember, sweep_axis_name, sweep_value_identity_bytes,
)
from feedbax.contracts.request_refs import InputMember
from feedbax.contracts.step_numbers import STEP_LABELS

MEMBER = "member"
COMPARED_MEMBERS = ("dims", "dtype", "units", "quantity", "space", "frame", "trial_time", "step", "counts")
"""The descriptor members that, with a field's name, kind and shape, make members' fields alike."""
PRESENTATION_MEMBERS = ("label", "inline_values", "stack_kind", "levels")
"""The descriptor members a stack does not compare."""


def _axis_value_dtype(values: Sequence[JsonValue]) -> FieldDType:
    kinds = {type(value) for value in values}
    if kinds == {int}:
        return "int"
    if kinds == {bool}:
        return "bool"
    return "float" if kinds <= {int, float} else "text"


@dataclass(frozen=True)
class MemberFields:
    variables: Mapping[str, FieldDescriptor]
    coordinates: Mapping[str, FieldDescriptor]
    sizes: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class OmittedField:
    label: str | None
    missing: tuple[int, ...]
    groups: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class SharedFields:
    variables: dict[str, FieldDescriptor]
    coordinates: dict[str, FieldDescriptor]
    omitted: dict[str, OmittedField]


def joined_label(labels: Iterable[str | None]) -> str | None:
    """The label Plan shows for a field its members may label differently, in member order.

    It changes when any member is relabelled, so stacked data never holds it.
    """
    return " / ".join(dict.fromkeys(label for label in labels if label)) or None


def shared_member_fields(members: Sequence[MemberFields]) -> SharedFields:
    """Match fields on scientific metadata and dimensions whose sizes are available.

    A field keeps a label, or any other presentation member, only where every member that holds it agrees.
    """
    variables: dict[str, FieldDescriptor] = {}
    coordinates: dict[str, FieldDescriptor] = {}
    omitted = {}
    names = dict.fromkeys(name for member in members for name in (*member.variables, *member.coordinates))
    for name in names:
        groups: dict[tuple[object, ...], list[int]] = {}
        held = []
        missing = []
        for index, member in enumerate(members):
            is_coordinate = name in member.coordinates
            fields = member.coordinates if is_coordinate else member.variables
            if (descriptor := fields.get(name)) is None:
                missing.append(index)
                continue
            held.append(descriptor)
            description = tuple(getattr(descriptor, attribute) for attribute in COMPARED_MEMBERS)
            shape = tuple(member.sizes.get(dim) for dim in descriptor.dims)
            groups.setdefault((is_coordinate, description, shape), []).append(index)
        differing = {
            attribute: None for attribute in PRESENTATION_MEMBERS
            if any(getattr(field, attribute) != getattr(held[0], attribute) for field in held[1:])
        }
        if missing or len(groups) != 1:
            label = None if "label" in differing else held[0].label
            omitted[name] = OmittedField(label, tuple(missing), tuple(tuple(group) for group in groups.values()))
            continue
        destination = coordinates if name in members[0].coordinates else variables
        destination[name] = held[0].model_copy(update=differing)
    return SharedFields(variables, coordinates, omitted)


def stated_labels(labels: Collection[str], members: Sequence[MemberFields]) -> frozenset[str]:
    """The coordinates a stack adds from its members' labels that the members' datasets state again: each is a scalar
    coordinate of every dataset that holds its name. The stack takes it from the labels."""
    def restated(name: str) -> bool:
        held = [member for member in members if name in member.coordinates or name in member.variables]
        return bool(held) and all(
            name in member.coordinates and not member.coordinates[name].dims for member in held
        )

    return frozenset(name for name in labels if name != MEMBER and restated(name))


def shared_dataset_port(ports: Sequence[DatasetPort]) -> tuple[DatasetPort, dict[str, OmittedField]]:
    """The published fields Plan knows across the selected ports, with the labels it shows for them."""
    if len(ports) == 1:
        return ports[0], {}
    common = shared_member_fields([MemberFields(port.variables, port.coordinates) for port in ports])

    def shown(name: str) -> str | None:
        fields = (port.variables.get(name) or port.coordinates.get(name) for port in ports)
        return joined_label(field.label for field in fields if field is not None)

    def labelled(fields: Mapping[str, FieldDescriptor]) -> dict[str, FieldDescriptor]:
        return {name: field.model_copy(update={"label": shown(name)}) for name, field in fields.items()}

    port = DatasetPort(
        schema_ids=tuple(dict.fromkeys(schema for port in ports for schema in port.schema_ids)),
        variables=labelled(common.variables),
        coordinates=labelled(common.coordinates),
    )
    port = port.model_copy(update={
        "singleton_dimensions": tuple(
            dim for dim in ports[0].singleton_dimensions
            if dim in port.dimensions and all(dim in other.singleton_dimensions for other in ports[1:])
        ),
        "element_sizes": {
            dim: size for dim, size in ports[0].element_sizes.items()
            if dim in port.dimensions and all(other.element_sizes.get(dim) == size for other in ports[1:])
        },
    })
    labels = common_coordinate_value_labels(source.value_labels for source in ports)
    omitted = {name: replace(absence, label=shown(name)) for name, absence in common.omitted.items()}
    return with_coordinate_value_labels(port, labels), omitted


def same_label_value(left: JsonValue, right: JsonValue) -> bool:
    """Equal content is the same value, and values that differ in content compare as the axis identifies them."""
    return content_key(left) == content_key(right) or (
        sweep_value_identity_bytes(left) == sweep_value_identity_bytes(right)
    )


def _same(left: SweepCoordinate, right: SweepCoordinate) -> bool:
    return left is right or left.value_id == right.value_id and same_label_value(left.value, right.value)


@dataclass(frozen=True)
class StackLayout:
    """Labels that vary are leading dimensions, one per label when the members are their complete
    product in order and otherwise one ``member`` dimension; labels equal in every member are scalars."""

    members: tuple[SweepInputMember, ...]
    dimensions: Mapping[str, int]
    values: Mapping[str, tuple[SweepCoordinate, ...]]
    """Each varying label's values in order along its own dimension, when the members are a product."""
    constant: Mapping[str, SweepCoordinate]

    @property
    def varying(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(
            name for member in self.members for name in member.coordinates if name not in self.constant
        ))

    def dims(self, label: str) -> tuple[str, ...]:
        if label == MEMBER:
            return tuple(self.dimensions)
        if label in self.constant:
            return ()
        return (label,) if self.values else (MEMBER,)

    def fields(self) -> dict[str, FieldDescriptor]:
        """The coordinates the stack adds, including its known ordered member IDs."""
        fields = {MEMBER: FieldDescriptor(
            dims=self.dims(MEMBER), dtype="text", label="Member", stack_kind="member",
            inline_values=tuple(member.key for member in self.members),
        )}
        for name in (*self.varying, *self.constant):
            dims = self.dims(name)
            axis = (
                (self.constant[name],) if name in self.constant else self.values[name] if self.values else
                tuple(member.coordinates.get(name) for member in self.members)
            )
            if name in STEP_LABELS:
                fields[name] = FieldDescriptor(dims=dims, dtype="int", stack_kind="step_identity", step=name)
                continue
            known = [coordinate for coordinate in axis if coordinate is not None]
            label = sweep_axis_name(known) if any(coordinate.axis_label for coordinate in known) else (
                name.replace("_", " ").replace("-", " ").capitalize()
            )
            fields[name] = FieldDescriptor(
                dims=dims, dtype="text", label=label, stack_kind="axis",
                inline_values=tuple(coordinate.value_id if coordinate is not None else None for coordinate in axis),
            )
            values = tuple(coordinate.value if coordinate is not None else None for coordinate in axis)
            if any(value is not None for value in values):
                units = {coordinate.unit for coordinate in known if coordinate.value is not None}
                fields[f"{name}.value"] = FieldDescriptor(
                    dims=dims, dtype=_axis_value_dtype(values), label=label, stack_kind="axis_value",
                    units=units.pop() if len(units) == 1 else None, inline_values=values,
                )
        return fields


def stack_layout(members: Sequence[SweepInputMember]) -> StackLayout:
    if not members:
        raise ValueError("A dataset stack needs at least one member")
    if len({member.key for member in members}) != len(members):
        raise ValueError("A dataset stack cannot bind the same member key twice")
    by_label: dict[str, dict[str, SweepCoordinate]] = {}
    for member in members:
        for name, coordinate in member.coordinates.items():
            if name == MEMBER:
                raise ValueError("Label 'member' is reserved for the member dimension")
            prior = by_label.setdefault(name, {}).setdefault(coordinate.value_id, coordinate)
            if not _same(prior, coordinate):
                raise ValueError(f"Label {name!r} gives {coordinate.value_id!r} conflicting values")
    first = members[0].coordinates
    constant = {
        name: coordinate for name, coordinate in first.items()
        if all(name in member.coordinates and _same(member.coordinates[name], coordinate) for member in members[1:])
    }
    if len(members) == 1:
        return StackLayout(tuple(members), {}, {}, constant)
    varying = {name: values for name, values in by_label.items() if name not in constant}
    rows = [tuple(member.coordinates.get(name) for name in varying) for member in members]
    if (
        varying
        and all(None not in row for row in rows)
        and len(rows) == prod(len(values) for values in varying.values())
        and all(
            tuple(coordinate.value_id for coordinate in row) == ids
            for row, ids in zip(rows, product(*varying.values()), strict=True)
        )
    ):
        return StackLayout(
            tuple(members), {name: len(values) for name, values in varying.items()},
            {name: tuple(values.values()) for name, values in varying.items()}, constant,
        )
    return StackLayout(tuple(members), {MEMBER: len(members)}, {}, constant)


def labelled_members(members: Sequence[InputMember]) -> tuple[SweepInputMember, ...]:
    """A request's members by their labels, each step label by its number as text, which a stack writes as a number."""
    return tuple(
        SweepInputMember(member.key, {
            name: SweepCoordinate(str(label.value_id), value=label.value) for name, label in member.labels.items()
        })
        for member in members
    )
