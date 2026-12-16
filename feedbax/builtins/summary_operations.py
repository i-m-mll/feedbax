"""Reductions and paired differences over named dataset dimensions."""

from collections.abc import Mapping
from math import prod
from typing import Annotated

import numpy as np
from pydantic import BaseModel, Field

from feedbax.analysis.operation_inputs import OperationParametersInvalid, dataset_port, selected_variable_failures
from feedbax.analysis.operations import DatasetOutput, OutputResolver, operation
from feedbax.contracts.base import StrictModel, ValidationFailure
from feedbax.contracts.dataset import CoordinateScalar, FieldDescriptor, Name
from feedbax.contracts.operation import DatasetInputPort, DatasetPort, ReadsAcross, carried_coordinates
from feedbax.contracts.rollout_dataset import is_listed_set_family_key
from feedbax.dataset import Dataset, Variable


_STATIC = {"feedbax": {"static": True}}
_STATISTICS = {
    "mean": "Mean", "standard_deviation": "Standard deviation", "standard_error": "Standard error",
    "lower": "Lower bound", "upper": "Upper bound", "maximum": "Maximum",
}
_SUMMARY = DatasetPort(
    schema_ids=("feedbax.analysis.summary.v1",),
    variables={
        **{name: FieldDescriptor(dims=(), dtype="float", label=label) for name, label in _STATISTICS.items()},
        "count": FieldDescriptor(dims=(), dtype="int", units="1", label="Count"),
    },
)
_PEAK = DatasetPort(
    schema_ids=("feedbax.analysis.peak.v1",),
    variables={
        "peak": FieldDescriptor(dims=(), dtype="float", label="Peak"),
        "peak_at": FieldDescriptor(dims=(), label="Peak location"),
    },
)
_DIFFERENCE = DatasetPort(
    schema_ids=("feedbax.analysis.difference.v1",),
    variables={"difference": FieldDescriptor(dims=(), dtype="float", label="Difference")},
)
_VARIABLE = {"variable": FieldDescriptor(dims=(), dtype="float")}
_DATASET = DatasetInputPort(label="Dataset", schema_ids="any", selected_variables=_VARIABLE)
_SUMMARY_INPUT = DatasetInputPort(
    label="Dataset", schema_ids="any", selected_variables=_VARIABLE,
    selectors={"over": "dimensions", "by": "coordinates"}, reads_across=ReadsAcross(settings=("over",)),
)
_PEAK_INPUT = DatasetInputPort(
    label="Dataset", schema_ids="any", selected_variables=_VARIABLE,
    selectors={"over": "dimension"}, reads_across=ReadsAcross(settings=("over",)),
)
_DIFFERENCE_INPUT = DatasetInputPort(
    label="Dataset", schema_ids="any", selected_variables=_VARIABLE,
    selectors={"baseline": "coordinate_value", "pair_by": "coordinates"},
    reads_across=ReadsAcross(settings=("baseline", "pair_by")),
)


class VariableParameters(StrictModel):
    variable: Name = Field(description="Variable to read.", json_schema_extra=_STATIC)


class SummaryParameters(VariableParameters):
    over: tuple[Name, ...] = Field(min_length=1, description="Dimensions to reduce.", json_schema_extra=_STATIC)
    by: tuple[Name, ...] = Field(default=(), description="Coordinates to keep as groups.", json_schema_extra=_STATIC)
    ddof: int = Field(strict=True, ge=0, description="Degrees of freedom deducted from the observation count.")
    bounds_scale: float = Field(
        default=1.0, strict=True, ge=0, allow_inf_nan=False,
        description="Number of standard deviations from the mean to each bound.",
    )


class PeakParameters(VariableParameters):
    over: Name = Field(description="Dimension over which to find the peak.", json_schema_extra=_STATIC)


class BaselineMember(StrictModel):
    coordinate: Name
    value: CoordinateScalar


class DifferenceParameters(VariableParameters):
    baseline: BaselineMember = Field(description="Coordinate and value that identify baseline members.", json_schema_extra=_STATIC)
    pair_by: tuple[Name, ...] = Field(
        default=(), description="Coordinates shared by a member and its baseline.", json_schema_extra=_STATIC,
    )


def _problem(setting: str, message: str) -> tuple[ValidationFailure, ...]:
    return (ValidationFailure((setting,), message, "value_error"),)


def _quantity(field: FieldDescriptor, dims: tuple[str, ...], label: str) -> FieldDescriptor:
    return FieldDescriptor(
        dims=dims, dtype="float", units=field.units, frame=field.frame, quantity=field.quantity,
        trial_time=field.trial_time, label=label,
    )


def _carried(source: DatasetPort, dimensions: tuple[str, ...]) -> dict:
    return {
        "coordinates": carried_coordinates(source.coordinates, frozenset(dimensions)),
        "singleton_dimensions": tuple(dim for dim in source.singleton_dimensions if dim in dimensions),
    }


def _summary_port(inputs: Mapping[str, DatasetPort], parameters: BaseModel) -> DatasetPort | tuple[ValidationFailure, ...]:
    assert isinstance(parameters, SummaryParameters)
    source = inputs["dataset"]
    field = source.variables[parameters.variable]
    over, by = parameters.over, parameters.by
    if len(set(over)) != len(over) or set(over) - set(field.dims):
        return _problem("over", "Choose distinct dimensions of the variable.")
    remaining = tuple(dim for dim in field.dims if dim not in over)
    if len(set(by)) != len(by) or set(by).intersection(remaining):
        return _problem("by", "Choose distinct grouping coordinates with names outside the remaining dimensions.")
    groups = {}
    for name in by:
        coordinate = source.coordinates.get(name)
        if coordinate is None or set(coordinate.dims) - set(field.dims) or coordinate.dtype == "complex":
            return _problem("by", "Choose scalar coordinates along dimensions of the variable.")
        if coordinate.inline_values is not None and any(
            type(value) not in (str, int, float, bool, type(None)) for value in coordinate.inline_values
        ):
            return _problem("by", f"{coordinate.label or name} must have scalar labels.")
        known = coordinate.inline_values
        if known is not None:
            if is_listed_set_family_key(name) and None in known:
                return _problem("by", _missing(field=coordinate, name=name))
            values = np.asarray(known, dtype={"float": np.float64, "int": None, "bool": np.bool_}.get(coordinate.dtype, object))
            distinct, _ = _distinct_labels(values)
            known = tuple(distinct.tolist())
        groups[name] = coordinate.model_copy(update={"dims": (name,), "inline_values": known})
    dims = (*remaining, *by)
    carry = _carried(source, remaining)
    return _SUMMARY.model_copy(update={
        **carry,
        "variables": {
            **{name: _quantity(field, dims, label) for name, label in _STATISTICS.items()},
            "count": _SUMMARY.variables["count"].model_copy(update={"dims": dims}),
        },
        "coordinates": carry["coordinates"] | groups,
    })


def _peak_port(inputs: Mapping[str, DatasetPort], parameters: BaseModel) -> DatasetPort | tuple[ValidationFailure, ...]:
    assert isinstance(parameters, PeakParameters)
    source = inputs["dataset"]
    field = source.variables[parameters.variable]
    dim = parameters.over
    coordinate = source.coordinates.get(dim)
    if dim not in field.dims:
        return _problem("over", "Choose a dimension of the variable.")
    if coordinate is None or dim not in coordinate.dims or set(coordinate.dims) - set(field.dims):
        return _problem("over", f"{dim} has no coordinate that labels its samples.")
    dims = tuple(name for name in field.dims if name != dim)
    return _PEAK.model_copy(update={**_carried(source, dims), "variables": {
        "peak": _quantity(field, dims, "Peak"),
        "peak_at": coordinate.model_copy(update={
            "dims": dims, "inline_values": None, "label": "Peak location", "stack_kind": None,
        }),
    }})


def _difference_port(inputs: Mapping[str, DatasetPort], parameters: BaseModel) -> DatasetPort | tuple[ValidationFailure, ...]:
    assert isinstance(parameters, DifferenceParameters)
    source = inputs["dataset"]
    field = source.variables[parameters.variable]
    coordinate = source.coordinates.get(parameters.baseline.coordinate)
    if coordinate is None or set(coordinate.dims) - set(field.dims) or coordinate.dtype == "complex":
        return _problem("baseline", "Choose a scalar coordinate of the variable and a member of that coordinate.")
    if len(set(parameters.pair_by)) != len(parameters.pair_by) or parameters.baseline.coordinate in parameters.pair_by:
        return _problem("pair_by", "Choose distinct pairing coordinates other than the baseline coordinate.")
    for name in parameters.pair_by:
        other = source.coordinates.get(name)
        if other is None or other.dims != coordinate.dims or other.dtype == "complex":
            return _problem("pair_by", "Choose scalar coordinates with the same dimensions as the baseline coordinate.")
    return _DIFFERENCE.model_copy(update={
        **_carried(source, field.dims), "variables": {"difference": _quantity(field, field.dims, "Difference")},
    })


def _resolve(
    resolve: OutputResolver, dataset: Dataset, parameters: VariableParameters, *, selected_coordinates: tuple[str, ...] = (),
) -> DatasetPort:
    source = dataset_port(dataset, selected=(parameters.variable,), selected_coordinates=selected_coordinates)
    if failures := selected_variable_failures(_DATASET, source, parameters):
        raise OperationParametersInvalid(failures)
    output = resolve({"dataset": source}, parameters)
    if isinstance(output, tuple):
        raise OperationParametersInvalid(output)
    return output


def _result(
    dataset: Dataset, port: DatasetPort, arrays: Mapping[str, np.ndarray], groups: Mapping[str, np.ndarray],
) -> Dataset:
    def fields(values, descriptors):
        return {name: Variable.from_field(array, descriptors[name], descriptors[name].dims) for name, array in values.items()}

    return Dataset.from_arrays(
        fields(arrays, port.variables),
        coords=fields({name: groups[name] if name in groups else dataset.data(name) for name in port.coordinates},
                      port.coordinates),
        schema_id=port.schema_ids[0],
    )


def _along(array: np.ndarray, source: tuple[str, ...], target: tuple[str, ...]) -> np.ndarray:
    axes = tuple(source.index(name) for name in target if name in source)
    shape = tuple(array.shape[source.index(name)] if name in source else 1 for name in target)
    return array.transpose(axes).reshape(shape)


def _varies(coordinate: str, dimension: str) -> str:
    return f"{coordinate} varies along unreduced dimension {dimension}. Include it in Over."


def _labels(dataset: Dataset, name: str, setting: str) -> np.ndarray:
    field = dataset.descriptor.coords[name]
    labels = np.asarray(dataset.data(name))
    if labels.dtype.kind in ("b", "i", "u", "f", "U"):
        return labels
    if labels.dtype.kind == "O" and all(type(value) in (str, int, float, bool, type(None)) for value in labels.flat):
        return labels
    raise OperationParametersInvalid(_problem(setting, f"{field.label or name} must have scalar labels."))


def _missing(field: FieldDescriptor, name: str) -> str:
    return f"Some members have no value for {field.label or name}."


def _group_labels(
    dataset: Dataset, name: str, over: tuple[str, ...], shape: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    field = dataset.descriptor.coords[name]
    labels = _labels(dataset, name, "by")
    if is_listed_set_family_key(name) and any(value is None for value in labels.flat):
        raise OperationParametersInvalid(_problem("by", _missing(field, name)))
    dims = list(field.dims)
    for axis, dim in reversed(tuple(enumerate(field.dims))):
        if dim not in over:
            first = np.take(labels, [0], axis=axis)
            if not np.all(labels == first):
                raise OperationParametersInvalid(_problem("by", _varies(field.label or name, dim)))
            labels = first.squeeze(axis)
            dims.pop(axis)
    flat = np.broadcast_to(_along(labels, tuple(dims), over), shape).reshape(-1)
    return _distinct_labels(flat)


def _distinct_labels(flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if flat.dtype.kind == "O":
        known = {(type(value), value): value for value in flat}
        distinct = sorted(known.values(), key=lambda value: (value is None, type(value).__name__, value))
        indices = {(type(value), value): index for index, value in enumerate(distinct)}
        inverse = np.fromiter((indices[(type(value), value)] for value in flat), dtype=np.intp)
        return np.asarray(distinct, dtype=object), inverse
    return np.unique(flat, return_inverse=True)


def _divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator > 0)


def _moments(values: np.ndarray, *, ddof: int, scale: float) -> dict[str, np.ndarray]:
    valid = ~np.isnan(values)
    count = valid.sum(axis=-1)
    mean = _divide(np.sum(values, axis=-1, where=valid, dtype=np.float64), count)
    deviations = np.subtract(values, mean[..., None], where=valid, out=np.zeros(values.shape))
    np.square(deviations, out=deviations)
    sd = np.sqrt(_divide(deviations.sum(axis=-1), count - ddof))
    maximum = np.max(values, axis=-1, where=valid, initial=-np.inf)
    return {
        "mean": mean, "standard_deviation": sd, "standard_error": _divide(sd, np.sqrt(count)),
        "lower": mean - scale * sd, "upper": mean + scale * sd,
        "maximum": np.where(count > 0, maximum, np.nan), "count": count,
    }


@operation(settings=SummaryParameters, label="Summarize")
def summarize(
    dataset: Annotated[Dataset, _SUMMARY_INPUT],
    params: SummaryParameters,
) -> Annotated[Dataset, DatasetOutput("summary", _SUMMARY, label="Summary", carries="dataset", resolve=_summary_port)]:
    """Summarize a float variable over named dimensions, excluding NaN samples from each group."""
    port = _resolve(_summary_port, dataset, params)
    dims = dataset.descriptor.variables[params.variable].dims
    remaining = tuple(dim for dim in dims if dim not in params.over)
    shape = dataset.descriptor.dimensions
    reduced = tuple(shape[dim] for dim in params.over)
    retained = tuple(shape[dim] for dim in remaining)
    values = np.asarray(dataset.data(params.variable))
    data = _along(values, dims, (*remaining, *params.over)).reshape((*retained, prod(reduced)))
    if not params.by:
        return _result(dataset, port, _moments(data, ddof=params.ddof, scale=params.bounds_scale), {})

    groups, inverse = {}, []
    for name in params.by:
        groups[name], indices = _group_labels(dataset, name, params.over, reduced)
        inverse.append(indices)
    group_shape = tuple(len(labels) for labels in groups.values())
    result_shape = (*retained, *group_shape)
    statistics = {name: np.full(result_shape, np.nan) for name in _STATISTICS}
    statistics["count"] = np.zeros(result_shape, dtype=np.int64)
    if not prod(reduced):
        return _result(dataset, port, statistics, groups)
    cells = np.ravel_multi_index(tuple(inverse), group_shape)
    order = np.argsort(cells, kind="stable")
    present, starts = np.unique(cells[order], return_index=True)
    for cell, start, stop in zip(present, starts, (*starts[1:], len(order)), strict=True):
        index = (Ellipsis, *np.unravel_index(cell, group_shape))
        for name, array in _moments(data[..., order[start:stop]], ddof=params.ddof, scale=params.bounds_scale).items():
            statistics[name][index] = array
    return _result(dataset, port, statistics, groups)


@operation(settings=PeakParameters, label="Peak")
def peak(
    dataset: Annotated[Dataset, _PEAK_INPUT],
    params: PeakParameters,
) -> Annotated[Dataset, DatasetOutput(
    "peak", _PEAK, label="Peak", carries="dataset", resolve=_peak_port, resolved_dtypes=frozenset({"peak_at"}),
)]:
    """Take each maximum and the coordinate of its first occurrence along a dimension."""
    port = _resolve(_peak_port, dataset, params, selected_coordinates=(params.over,))
    dims = dataset.descriptor.variables[params.variable].dims
    axis = dims.index(params.over)
    values = np.asarray(dataset.data(params.variable))
    valid = ~np.isnan(values)
    if values.shape[axis] == 0 or not valid.any(axis=axis).all():
        raise OperationParametersInvalid(_problem("over", "Every peak needs at least one observation."))
    maxima = np.max(values, axis=axis, where=valid, initial=-np.inf, keepdims=True)
    positions = np.argmax(valid & (values == maxima), axis=axis, keepdims=True)
    coordinate = dataset.descriptor.coords[params.over]
    labels = _along(np.asarray(dataset.data(params.over)), coordinate.dims, dims)
    at = np.take_along_axis(np.broadcast_to(labels, values.shape), positions, axis=axis).squeeze(axis)
    return _result(dataset, port, {"peak": maxima.squeeze(axis), "peak_at": at}, {})


def _pair_positions(dataset: Dataset, params: DifferenceParameters) -> np.ndarray:
    baseline = _labels(dataset, params.baseline.coordinate, "baseline")
    coordinates = [_labels(dataset, name, "pair_by").reshape(-1).tolist() for name in params.pair_by]
    keys = [tuple(zip(map(type, values), values, strict=True)) for values in zip(*coordinates, strict=True)] if coordinates else [()] * baseline.size
    baselines: dict[tuple, list[int]] = {}
    wanted = params.baseline.value
    for index, value in enumerate(baseline.reshape(-1).tolist()):
        if value == wanted and isinstance(value, bool) == isinstance(wanted, bool):
            baselines.setdefault(keys[index], []).append(index)
    positions = np.empty(baseline.size, dtype=np.intp)
    for index, key in enumerate(keys):
        matched = baselines.get(key, ())
        if len(matched) != 1:
            labels = (
                dataset.descriptor.coords[name].label or name for name in params.pair_by
            )
            pair = ", ".join(f"{name}={value}" for name, (_, value) in zip(labels, key, strict=True))
            pair = pair or "the dataset"
            raise OperationParametersInvalid(_problem("pair_by", f"{pair} has {len(matched)} baseline members. Choose exactly one per pair."))
        positions[index] = matched[0]
    return positions


@operation(settings=DifferenceParameters, label="Difference")
def difference(
    dataset: Annotated[Dataset, _DIFFERENCE_INPUT],
    params: DifferenceParameters,
) -> Annotated[Dataset, DatasetOutput("difference", _DIFFERENCE, label="Difference", carries="dataset", resolve=_difference_port)]:
    """Subtract the matching baseline from each member, pairing other dimensions with themselves."""
    port = _resolve(_difference_port, dataset, params)
    dims = dataset.descriptor.variables[params.variable].dims
    paired = dataset.descriptor.coords[params.baseline.coordinate].dims
    remaining = tuple(dim for dim in dims if dim not in paired)
    values = np.asarray(dataset.data(params.variable))
    shape = tuple(dataset.descriptor.dimensions[dim] for dim in paired)
    moved = _along(values, dims, (*remaining, *paired))
    flat = moved.reshape((*moved.shape[:len(remaining)], prod(shape)))
    differences = (flat - np.take(flat, _pair_positions(dataset, params), axis=-1)).reshape(moved.shape)
    return _result(dataset, port, {"difference": _along(differences, (*remaining, *paired), dims)}, {})
