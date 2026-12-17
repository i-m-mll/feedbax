"""Restrict a labelled dataset to selected members of one dimension."""

from collections.abc import Mapping
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from feedbax.analysis.operation_inputs import OperationParametersInvalid, dataset_port
from feedbax.analysis.operations import DatasetOutput, Restriction, operation
from feedbax.contracts.base import StrictModel, ValidationFailure
from feedbax.contracts.dataset import CoordinateScalar, FieldDescriptor, Name
from feedbax.contracts.operation import DatasetInputPort, DatasetPort, DependentDatasetSelector, ReadsAcross, with_coordinate_value_labels
from feedbax.dataset import Dataset, Variable


class PositionSelection(StrictModel):
    model_config = ConfigDict(title="Position", serialize_by_alias=True)
    kind: Literal["position"]
    start: int | None = Field(
        default=None, alias="from", exclude_if=lambda value: value is None, strict=True, ge=0,
        description="First position, counted from zero.",
    )
    stop: int | None = Field(
        default=None, alias="to", exclude_if=lambda value: value is None, strict=True, ge=0,
        description="First position after the selection.",
    )


class RangeSelection(StrictModel):
    model_config = ConfigDict(title="Range")
    kind: Literal["range"]
    coordinate: Name
    minimum: float | None = Field(
        default=None, exclude_if=lambda value: value is None, strict=True, allow_inf_nan=False,
        description="Inclusive minimum.",
    )
    maximum: float | None = Field(
        default=None, exclude_if=lambda value: value is None, strict=True, allow_inf_nan=False,
        description="Inclusive maximum.",
    )


class ValueSelection(StrictModel):
    model_config = ConfigDict(title="Values")
    kind: Literal["values"]
    coordinate: Name
    values: tuple[CoordinateScalar, ...] = Field(min_length=1)


class SelectParameters(StrictModel):
    dimension: Name = Field(description="Dimension to restrict.")
    selection: Annotated[PositionSelection | RangeSelection | ValueSelection, Field(discriminator="kind")]


_INPUT = DatasetInputPort(
    kind="dataset",
    label="Dataset", schema_ids="any", reads_across=ReadsAcross(settings=("dimension",)),
    selectors={
        "dimension": "dimension",
        "selection.range.coordinate": DependentDatasetSelector(kind="by_setting", setting="dimension", selector="coordinate"),
        "selection.values.coordinate": DependentDatasetSelector(kind="by_setting", setting="dimension", selector="coordinate_value"),
    },
)


def _values_coordinate(dimension: str, field: FieldDescriptor) -> bool:
    return field.dims == (dimension,)


def _range_coordinate(dimension: str, field: FieldDescriptor) -> bool:
    return _values_coordinate(dimension, field) and field.dtype in ("int", "float") and field.step is None


def _positions(
    port: DatasetPort, params: SelectParameters, size: int | None,
    values: tuple[JsonValue, ...] | None = None,
) -> np.ndarray | None:
    dimension, selection = params.dimension, params.selection
    if dimension not in port.dimensions:
        raise OperationParametersInvalid((ValidationFailure(("dimension",), "Choose a dimension of the input.", "value_error"),))
    if isinstance(selection, PositionSelection):
        start, stop = selection.start or 0, selection.stop
        if stop is not None and stop <= start:
            positions = np.empty(0, dtype=np.intp)
        elif size is None:
            return None
        else:
            start, stop, stride = slice(start, stop).indices(size)
            positions = np.arange(start, stop, stride, dtype=np.intp)
    else:
        coordinate = port.coordinates.get(selection.coordinate)
        matches = _range_coordinate if isinstance(selection, RangeSelection) else _values_coordinate
        if coordinate is None or not matches(dimension, coordinate):
            required = "a numeric coordinate" if isinstance(selection, RangeSelection) else "a coordinate"
            raise OperationParametersInvalid((ValidationFailure(
                ("selection", selection.kind, "coordinate"), f"Choose {required} of this dimension alone.", "value_error",
            ),))
        values = coordinate.inline_values if values is None else values
        if isinstance(selection, RangeSelection):
            lower = -np.inf if selection.minimum is None else selection.minimum
            upper = np.inf if selection.maximum is None else selection.maximum
            if lower > upper:
                positions = np.empty(0, dtype=np.intp)
            elif values is None:
                return None
            else:
                numbers = np.asarray(values)
                positions = np.flatnonzero((lower <= numbers) & (numbers <= upper))
        elif values is None:
            return None
        else:
            wanted = {(type(value) is bool, value) for value in selection.values}
            found = set()
            matched = []
            for index, value in enumerate(values):
                if type(value) in (int, float, bool, str, type(None)) and (key := (type(value) is bool, value)) in wanted:
                    matched.append(index)
                    found.add(key)
            if found and found != wanted:
                raise OperationParametersInvalid((ValidationFailure(
                    ("selection", "values", "values"), "Choose only values of this coordinate.", "value_error",
                ),))
            positions = np.asarray(matched, dtype=np.intp)
    if not positions.size:
        raise OperationParametersInvalid((ValidationFailure(("selection",), "The selection has no members.", "value_error"),))
    return positions


def _known_sizes(port: DatasetPort) -> dict[str, int]:
    sizes = dict.fromkeys(port.singleton_dimensions, 1)
    for field in (*port.coordinates.values(), *port.variables.values()):
        if len(field.dims) == 1 and field.inline_values is not None:
            sizes[field.dims[0]] = len(field.inline_values)
    return sizes


def _reduce_known_values(
    field: FieldDescriptor, dimension: str, sizes: Mapping[str, int], positions: np.ndarray | None,
) -> FieldDescriptor:
    if field.inline_values is None or dimension not in field.dims:
        return field
    shape = tuple(sizes.get(dim, -1) for dim in field.dims)
    if positions is None or shape.count(-1) > 1:
        return field.model_copy(update={"inline_values": None})
    values = np.empty(len(field.inline_values), dtype=object)
    values[:] = field.inline_values
    values = np.take(values.reshape(shape), positions, axis=field.dims.index(dimension))
    return field.model_copy(update={"inline_values": tuple(values.ravel().tolist())})


def _select_port(inputs: Mapping[str, DatasetPort], parameters: BaseModel) -> DatasetPort | tuple[ValidationFailure, ...]:
    assert isinstance(parameters, SelectParameters)
    source = inputs["dataset"]
    dimension = parameters.dimension
    sizes = _known_sizes(source)
    try:
        positions = _positions(source, parameters, sizes.get(dimension))
    except OperationParametersInvalid as error:
        return error.failures
    selection = parameters.selection
    if positions is None and isinstance(selection, PositionSelection) and not selection.start and selection.stop is None:
        return source
    singleton = source.singleton_dimensions
    if positions is not None and len(positions) == 1 and dimension not in singleton:
        singleton = (*singleton, dimension)
    narrowed = source.model_copy(update={
        "variables": {name: _reduce_known_values(field, dimension, sizes, positions) for name, field in source.variables.items()},
        "coordinates": {
            name: _reduce_known_values(field, dimension, sizes, positions) for name, field in source.coordinates.items()
        },
        "singleton_dimensions": singleton,
        "element_sizes": {dim: size for dim, size in source.element_sizes.items() if dim != dimension} | (
            {} if positions is None else {dimension: len(positions)}
        ),
    })
    return with_coordinate_value_labels(narrowed, {})


@operation(settings=SelectParameters, label="Select", choice_predicates={
    "selection.range.coordinate": _range_coordinate,
    "selection.values.coordinate": _values_coordinate,
})
def select(
    dataset: Annotated[Dataset, _INPUT],
    params: SelectParameters,
) -> Annotated[Dataset, DatasetOutput("dataset", Restriction(), label="Selected dataset", carries="dataset", resolve=_select_port)]:
    """Keep the matching members in input order, with every field of the dataset."""
    descriptor = dataset.descriptor
    dimension, selection = params.dimension, params.selection
    values = None
    if not isinstance(selection, PositionSelection) and (
        (field := descriptor.coords.get(selection.coordinate)) is not None and field.dims == (dimension,)
    ):
        values = tuple(np.asarray(dataset.data(selection.coordinate)).tolist())
    selected = (selection.coordinate,) if isinstance(selection, RangeSelection) else ()
    positions = _positions(
        dataset_port(dataset, selected_coordinates=selected), params, descriptor.dimensions.get(dimension), values,
    )
    assert positions is not None
    first, last = int(positions[0]), int(positions[-1])
    contiguous = last - first + 1 == len(positions)

    def restrict(fields: Mapping[str, FieldDescriptor]) -> dict[str, Variable]:
        selected = {}
        for name, field in fields.items():
            if dimension not in field.dims:
                data = dataset.data(name)
            else:
                axis = field.dims.index(dimension)
                data = (
                    dataset.data(name, (*((slice(None),) * axis), slice(first, last + 1)))
                    if contiguous else np.take(dataset.data(name), positions, axis=axis)
                )
            selected[name] = Variable.from_field(data, field, field.dims)
        return selected

    return Dataset.from_arrays(
        restrict(descriptor.variables), coords=restrict(descriptor.coords),
        schema_id=descriptor.schema_id, attrs=descriptor.attrs,
    )
