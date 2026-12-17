"""Stack gathered dataset members along their labels."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import cast

import numpy as np
from pydantic import JsonValue

from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.dataset import DatasetDescriptor, FieldDescriptor
from feedbax.contracts.dataset_readers import DatasetInputNames, DatasetReader, omitted_field_errors
from feedbax.contracts.member_stack import (
    MEMBER, MemberFields, OmittedField, SharedFields, StackLayout, same_label_value, shared_member_fields, stack_layout,
    stated_labels,
)
from feedbax.contracts.refusal import CannotRunRequest, Refused
from feedbax.contracts.project_sweep import SweepCoordinate, SweepInputMember, differing_labels, entry_coordinates
from feedbax.contracts.rollout_dataset import UPDATE, UPDATE_COORDINATE
from feedbax.contracts.step_numbers import STEP_LABELS, StepNumber
from feedbax.dataset import Dataset, Variable


def _host_values(values: Sequence[JsonValue], shape: tuple[int, ...] | None = None) -> np.ndarray:
    array = np.empty(len(values), dtype=object)
    for index, value in enumerate(values):
        array[index] = value
    return array if shape is None else array.reshape(shape)


def _scalar(value: JsonValue) -> np.ndarray:
    array = np.empty((), dtype=object)
    array[()] = value
    return array


def _label_value(name: str, coordinate: SweepCoordinate) -> JsonValue:
    """What a stack writes for a label: its value ID, or a step label's number."""
    return int(coordinate.value_id) if name in STEP_LABELS else coordinate.value_id


def _axis_fields(
    name: str, dim: str, coordinates: Sequence[SweepCoordinate | None]
) -> dict[str, Variable]:
    ids = [_label_value(name, coordinate) if coordinate is not None else None for coordinate in coordinates]
    labels = [coordinate.label if coordinate is not None else None for coordinate in coordinates]
    values = [coordinate.value if coordinate is not None else None for coordinate in coordinates]
    axis_labels = {coordinate.axis_label for coordinate in coordinates if coordinate is not None}
    axis = axis_labels.pop() if len(axis_labels) == 1 else None
    dtype = "int" if name in STEP_LABELS else None
    fields = {name: Variable(_host_values(ids), (dim,), dtype=dtype, label=axis)}
    if any(label is not None for label in labels):
        fields[f"{name}.label"] = Variable(_host_values(labels), (dim,))
    if any(value is not None for value in values):
        types = {type(value) for value in values}
        numeric = None
        if types == {int} and all(0 <= value < 2**64 for value in values):
            if any(value >= 2**63 for value in values):
                numeric = np.asarray(values, dtype=np.uint64)
        if numeric is None and (types == {bool} or types <= {int, float}):
            numeric = np.asarray(values)
        if numeric is None or numeric.dtype.kind not in "biuf" or numeric.tolist() != values:
            numeric = _host_values(values)
        fields[f"{name}.value"] = Variable(numeric, (dim,), label=axis)
    return fields


def _label_coords(layout: StackLayout) -> dict[str, Variable]:
    keys = [member.key for member in layout.members]
    if not layout.dimensions:
        coords = {MEMBER: Variable(_scalar(keys[0]), ())}
    else:
        coords = {MEMBER: Variable(np.asarray(keys).reshape(tuple(layout.dimensions.values())), layout.dims(MEMBER))}
    for name in layout.varying:
        if layout.values:
            coords.update(_axis_fields(name, name, layout.values[name]))
        else:
            coords.update(_axis_fields(name, MEMBER, [member.coordinates.get(name) for member in layout.members]))
    for name, coordinate in layout.constant.items():
        dtype = "int" if name in STEP_LABELS else None
        coords[name] = Variable(_scalar(_label_value(name, coordinate)), (), dtype=dtype, label=coordinate.axis_label)
        if coordinate.label is not None:
            coords[f"{name}.label"] = Variable(_scalar(coordinate.label), ())
        if coordinate.value is not None:
            coords[f"{name}.value"] = Variable(_scalar(coordinate.value), (), label=coordinate.axis_label)
    return coords


def _spanning(values: np.ndarray, axes: tuple[str, ...]) -> tuple[np.ndarray, tuple[str, ...]]:
    """Values stacked on ``axes``, keeping only the stacking axes along which they vary."""
    kept = []
    for axis, name in reversed(tuple(enumerate(axes))):
        first = np.take(values, [0], axis=axis)
        if np.all(values == first):
            values = np.take(values, 0, axis=axis)
        else:
            kept.append(name)
    return values, tuple(reversed(kept))


def _member_coordinate(
    name: str, field: FieldDescriptor, datasets: Sequence[Dataset], shape: tuple[int, ...], axes: tuple[str, ...],
) -> Variable | None:
    """A dataset coordinate stacked on the stacking axes it varies along, or None when every member shares it."""
    arrays = [np.asarray(dataset.data(name)) for dataset in datasets]
    if all(array.dtype == arrays[0].dtype and np.array_equal(array, arrays[0]) for array in arrays[1:]):
        return None
    values, kept = _spanning(np.stack(arrays).reshape((*shape, *arrays[0].shape)), axes)
    return Variable.from_field(values, field, (*kept, *field.dims))


def _stacked(field: FieldDescriptor, members: Sequence[FieldDescriptor], axes: tuple[str, ...]) -> FieldDescriptor:
    return field.model_copy(update={
        "dims": (*axes, *field.dims),
        "inline_values": (
            tuple(value for member in members for value in member.inline_values or ())
            if all(member.inline_values is not None for member in members)
            else None
        ),
    })


def _member_fields(descriptors: Sequence[DatasetDescriptor]) -> list[MemberFields]:
    return [MemberFields(descriptor.variables, descriptor.coords, descriptor.dimensions) for descriptor in descriptors]


def _without_stated_labels(
    members: Sequence[SweepInputMember], datasets: Sequence[Dataset], labels: Mapping[str, Variable],
) -> list[DatasetDescriptor]:
    """The members' descriptors without the scalar coordinates that state their labels again. One the stack would
    keep, because the members hold it alike, is refused where its value differs from the member's label."""
    descriptors = [dataset.descriptor for dataset in datasets]
    fields = _member_fields(descriptors)
    dropped = set()
    for name in sorted(stated_labels(labels.keys(), fields)):
        held = [
            (member, np.asarray(dataset.data(name)).tolist())
            for member, dataset, descriptor in zip(members, datasets, descriptors, strict=True)
            if name in descriptor.coords
        ]
        differing = next((
            (member, value, label) for member, value in held
            if not same_label_value(value, label := _label_values(member).get(name))
        ), None)
        if differing is None:
            dropped.add(name)
        elif name in shared_member_fields(fields).coordinates:
            member, value, label = differing
            raise ValueError(
                f"Member {member.key!r} carries the label {name!r} with the value {label!r}, "
                f"but its dataset holds {value!r} under that name"
            )
    if not dropped:
        return descriptors
    return [
        descriptor.model_copy(update={
            "coords": {name: field for name, field in descriptor.coords.items() if name not in dropped},
        })
        for descriptor in descriptors
    ]


def _label_values(member: SweepInputMember) -> dict[str, JsonValue]:
    """A member's value of each coordinate a stack adds from its labels."""
    return {
        field: value for name, coordinate in member.coordinates.items() for field, value in (
            (name, _label_value(name, coordinate)), (f"{name}.label", coordinate.label), (f"{name}.value", coordinate.value),
        )
    }


def stack_dataset_members(
    inputs: Sequence[tuple[SweepInputMember, Dataset]],
    *, read: tuple[DatasetReader, str, DatasetInputNames] | None = None,
) -> Dataset:
    """Stack the fields held alike by every member along their labels, without reading variables.

    Labels that vary over the members are the leading dimensions: one per label when
    the members are their complete product in order, else one ``member`` dimension.
    Labels equal in every member are scalar coordinates. Dataset coordinates equal in
    every member are kept once; the others, and the attributes that differ, are stacked
    on only the stacking dimensions along which they vary. A scalar coordinate that states
    a label again is taken from the labels; any other field or dimension the members share
    under a label's name is refused.
    """
    if not inputs:
        raise ValueError("A dataset stack needs at least one member")
    members, datasets = zip(*inputs, strict=True)
    layout = stack_layout(members)
    omitted = _keep_shared
    if read is not None:
        reader, role, names = read
        keys = [member.key for member in members]

        def omitted(
            kept: set[str], variables: Mapping[str, FieldDescriptor], fields: Mapping[str, OmittedField],
        ) -> None:
            for error in omitted_field_errors(reader, role, kept, fields, keys, names):
                raise error

    labels = _label_coords(layout)
    return _stack(datasets, _without_stated_labels(members, datasets, labels), dict(layout.dimensions), labels, omitted)


def _keep_shared(_: set[str], __: Mapping[str, FieldDescriptor], ___: Mapping[str, OmittedField]) -> None:
    pass


def stack_updates(outputs: Sequence[tuple[int, Dataset]]) -> Dataset:
    """Stack one dataset per update along a leading ``update`` dimension, as an Evaluate over a series of
    checkpoints publishes its rollouts."""
    if not outputs:
        raise ValueError("A dataset stack needs at least one member")
    updates, datasets = zip(*outputs, strict=True)
    coordinate = Variable.from_field(np.asarray(updates, dtype=np.int64), UPDATE_COORDINATE, (UPDATE,))
    descriptors = [dataset.descriptor for dataset in datasets]
    return _stack(datasets, descriptors, {UPDATE: len(datasets)}, {UPDATE: coordinate}, _differing_fields)


def _differing_fields(_: set[str], __: Mapping[str, FieldDescriptor], omitted: Mapping[str, OmittedField]) -> None:
    raise ValueError(f"The operation returned different fields for different updates: {sorted(omitted)}")


def _held_as(name: str, common: SharedFields, dims: Collection[str]) -> str:
    if name in dims:
        return f"{name!r} is a dimension of the members' datasets"
    if name in common.variables:
        return f"{name!r} is a variable of the members' datasets"
    along = " along " + ", ".join(map(repr, common.coordinates[name].dims)) if common.coordinates[name].dims else ""
    return f"{name!r} is a coordinate{along} of the members' datasets"


def _stack(
    datasets: Sequence[Dataset], descriptors: Sequence[DatasetDescriptor], dimensions: dict[str, int],
    added: dict[str, Variable],
    omitted: Callable[[set[str], Mapping[str, FieldDescriptor], Mapping[str, OmittedField]], None],
) -> Dataset:
    axes = tuple(dimensions)
    shape = tuple(dimensions.values())
    base = descriptors[0]
    if any(descriptor.schema_id != base.schema_id for descriptor in descriptors[1:]):
        raise ValueError("Dataset members must use the same dataset schema.")
    common = shared_member_fields(_member_fields(descriptors))
    kept_dims = {dim for field in (*common.variables.values(), *common.coordinates.values()) for dim in field.dims}
    dataset_dims = {name: size for name, size in base.dimensions.items() if name in kept_dims}
    if common.omitted:
        omitted(kept_dims | dimensions.keys(), common.variables, common.omitted)

    attrs = {}
    for name in dict.fromkeys(name for descriptor in descriptors for name in descriptor.attrs):
        values = [descriptor.attrs.get(name) for descriptor in descriptors]
        if all(canonical_json_v2_bytes(value) == canonical_json_v2_bytes(values[0]) for value in values[1:]):
            attrs[name] = values[0]
        else:
            added[name] = Variable(*_spanning(_host_values(values, shape), axes))
    collisions = (set(dimensions) | added.keys()) & (
        dataset_dims.keys() | common.variables.keys() | common.coordinates.keys()
    )
    if collisions:
        held = "; ".join(_held_as(name, common, dataset_dims) for name in sorted(collisions))
        raise ValueError(f"Member labels collide with dataset names: {held}")
    for name, field in common.coordinates.items():
        if (stacked := _member_coordinate(name, field, datasets, shape, axes)) is not None:
            added[name] = stacked
    label_data = Dataset.from_arrays({}, coords=added)
    shared = common.coordinates.keys() - added.keys()

    descriptor = DatasetDescriptor(
        dimensions={**dimensions, **dataset_dims},
        variables={
            name: _stacked(field, [item.variables[name] for item in descriptors], axes)
            for name, field in common.variables.items()
        },
        coords={
            **label_data.descriptor.coords,
            **{name: common.coordinates[name] for name in shared},
        },
        schema_id=base.schema_id,
        attrs=attrs,
    )
    positions = np.arange(len(datasets)).reshape(shape)

    def load(name: str, index: tuple[int | slice, ...]) -> np.ndarray:
        if name in added:
            return np.asarray(label_data.data(name, index))
        if name in shared:
            return np.asarray(datasets[0].data(name, index))
        selected = positions[index[: len(axes)]]
        inner_index = index[len(axes) :]
        if np.ndim(selected) == 0:
            return np.asarray(datasets[int(selected)].data(name, inner_index))
        if selected.size == 0:
            example = np.asarray(datasets[0].data(name, inner_index))
            return np.empty((*selected.shape, *example.shape), dtype=example.dtype)
        arrays = [
            np.asarray(datasets[int(position)].data(name, inner_index))
            for position in selected.flat
        ]
        if any(array.dtype != arrays[0].dtype for array in arrays[1:]):
            raise ValueError(f"Dataset members have different dtypes for {name!r}")
        return np.stack(arrays).reshape((*selected.shape, *arrays[0].shape))

    return Dataset.bind(
        descriptor,
        tensor_shapes={name: descriptor.shape(name) for name in descriptor.tensor_names},
        load_tensor=load,
    )


def _is_label(name: str, field: FieldDescriptor, axes: tuple[str, ...]) -> bool:
    return "." not in name and set(field.dims) <= set(axes) and field.inline_values is not None and all(
        value is None or isinstance(value, int if name in STEP_LABELS else str) for value in field.inline_values
    )


def dataset_entries(
    member: SweepInputMember, dataset: Dataset,
) -> list[tuple[SweepInputMember, Dataset]]:
    """The labelled entries of a stacked dataset, each keyed by its inner key qualified by ``member`` and carrying
    its inner labels and ``member``'s; a dataset that is no stack is the one entry ``member``."""
    descriptor = dataset.descriptor
    if MEMBER not in descriptor.coords:
        return [(member, dataset)]
    axes = descriptor.coords[MEMBER].dims
    labels = {MEMBER} | {
        name for name, field in descriptor.coords.items() if _is_label(name, field, axes)
    }
    labels |= {f"{label}.{part}" for label in labels for part in ("label", "value")} & descriptor.coords.keys()
    fields = {**descriptor.variables, **descriptor.coords}

    def leading(name: str) -> tuple[str, ...]:
        stacked = tuple(dim for dim in fields[name].dims if dim in axes)
        if fields[name].dims[: len(stacked)] != stacked:
            raise ValueError(f"Field {name!r} does not lead with its stacking dimensions")
        return stacked

    entries = []
    for position in np.ndindex(*(descriptor.dimensions[axis] for axis in axes)):
        at = dict(zip(axes, position, strict=True))

        def prefix(name: str, at: dict[str, int] = at) -> tuple[int, ...]:
            return tuple(at[dim] for dim in leading(name))

        def value(name: str) -> JsonValue:
            return np.asarray(dataset.data(name, prefix(name))).tolist()

        inner = {
            name: SweepCoordinate(
                str(value(name)),
                cast(str | None, value(f"{name}.label")) if f"{name}.label" in labels else None,
                value(f"{name}.value") if f"{name}.value" in labels else None,
                axis_label=fields[name].label,
            )
            for name in labels if name != MEMBER and "." not in name and value(name) is not None
        }
        if differing := differing_labels(member.coordinates, inner):
            raise ValueError(f"Member {member.key!r} carries the labels {differing!r} with values its entries differ from")
        kept = {}
        for name, field in fields.items():
            if name in labels:
                continue
            inline = field.inline_values
            if inline is not None and leading(name):
                inline = tuple(np.asarray(dataset.data(name, prefix(name))).ravel().tolist())
            kept[name] = field.model_copy(update={"dims": field.dims[len(leading(name)):], "inline_values": inline})
        view = DatasetDescriptor(
            dimensions={dim: size for dim, size in descriptor.dimensions.items() if dim not in axes},
            variables={name: kept[name] for name in descriptor.variables},
            coords={name: kept[name] for name in descriptor.coords if name in kept},
            schema_id=descriptor.schema_id,
            attrs=descriptor.attrs,
        )

        def load(name: str, index: tuple[int | slice, ...], prefix=prefix) -> np.ndarray:
            return np.asarray(dataset.data(name, (*prefix(name), *index)))

        entries.append((
            SweepInputMember(f"{member.key}/{value(MEMBER)}", entry_coordinates(member.coordinates, inner)),
            Dataset.bind(view, tensor_shapes={name: view.shape(name) for name in view.tensor_names}, load_tensor=load),
        ))
    return entries


def _step_values(dataset: Dataset, name: str) -> list[JsonValue]:
    return np.asarray(dataset.data(name)).ravel().tolist()


def renumbered(dataset: Dataset, numbers: Sequence[StepNumber]) -> Dataset:
    """``dataset`` with its step fields in its reader's numbers: ``numbers`` lists the reader's number for the
    dataset's 1, 2, …, and is empty when they agree. Its step labels are read here, as a stack reads them; the array of
    any other step field is mapped as it is read. No other field is read."""
    descriptor = dataset.descriptor

    def mapped(values: Iterable[JsonValue]) -> tuple[JsonValue, ...]:
        return tuple(numbers[value - 1] if numbers and isinstance(value, int) else value for value in values)

    inlined = {}
    lazy = set()
    for name in descriptor.steps:
        field = descriptor.field(name)
        if field.inline_values is not None:
            if numbers:
                inlined[name] = field.model_copy(update={"inline_values": mapped(field.inline_values)})
        elif name in STEP_LABELS and name in descriptor.coords:
            inlined[name] = field.model_copy(update={"inline_values": mapped(_step_values(dataset, name))})
        elif numbers:
            lazy.add(name)
    if not inlined and not lazy:
        return dataset
    descriptor = descriptor.model_copy(update={
        "variables": descriptor.variables | {name: inlined[name] for name in inlined.keys() & descriptor.variables.keys()},
        "coords": descriptor.coords | {name: inlined[name] for name in inlined.keys() & descriptor.coords.keys()},
    })
    own = np.asarray(numbers)

    def load(name: str, index: tuple[int | slice, ...]) -> np.ndarray:
        values = dataset.data(name, index)
        return own[np.asarray(values) - 1] if name in lazy else values

    return Dataset.bind(
        descriptor, tensor_shapes={name: descriptor.shape(name) for name in descriptor.tensor_names}, load_tensor=load,
    )


def numbered_output(output: Dataset, inputs: Iterable[Dataset]) -> Dataset:
    """An operation's ``output``, each integer coordinate named by a step label stating its dtype and so its step.
    Refused when a step field holds a value none of its request's datasets holds: its request gives that value no
    number, so nothing says what it names."""
    descriptor = output.descriptor
    undeclared = {
        name: field.model_copy(update={"dtype": "int"}) for name in STEP_LABELS
        if (field := descriptor.coords.get(name)) is not None and field.dtype is None and output.field_dtype(name) == "int"
    }
    if undeclared:
        output = Dataset.bind(
            descriptor.model_copy(update={"coords": descriptor.coords | undeclared}),
            tensor_shapes={name: descriptor.shape(name) for name in descriptor.tensor_names}, load_tensor=output.data,
        )
    stated = {name: _step_values(output, name) for name in output.descriptor.steps}
    if not stated:
        return output
    known = {
        value for dataset in inputs for name in dataset.descriptor.steps
        for value in _step_values(dataset, name) if type(value) is int
    }
    for name, values in sorted(stated.items()):
        if (unknown := next((value for value in values if value is not None and not (
            type(value) is int and value in known
        )), None)) is not None:
            raise Refused(CannotRunRequest(
                detail=f"The output's field {name!r} holds {unknown!r}, which its request does not number.",
            ))
    return output
