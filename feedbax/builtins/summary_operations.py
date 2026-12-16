"""Reductions and paired differences over named dataset dimensions."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from math import prod
from typing import Annotated

import numpy as np
from pydantic import BaseModel, Field

from feedbax.analysis.operation_inputs import (
    OperationParametersInvalid, candidate_variables, dataset_port, selected_variable_failures,
)
from feedbax.analysis.operations import DatasetOutput, OutputResolver, Resolved, operation
from feedbax.contracts.base import StrictModel, ValidationFailure
from feedbax.contracts.dataset import CoordinateScalar, Counts, FieldDescriptor, Name, counted
from feedbax.contracts.operation import DatasetInputPort, DatasetPort, ReadsAcross, carried_coordinates
from feedbax.contracts.rollout_dataset import is_listed_set_family_key
from feedbax.dataset import Dataset, Variable


VARIABLE_DIM = "variable"
"""The leading dimension of a summary of several variables, whose coordinate names them."""
_VARIABLE_COORDINATE = FieldDescriptor(dims=(VARIABLE_DIM,), dtype="text", label="Variable")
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
_INPUT = DatasetInputPort(label="Dataset", schema_ids="any", selected_variables=_VARIABLE, every_variable=("variable",))
_SUMMARY_INPUT = DatasetInputPort(
    label="Dataset", schema_ids="any", selected_variables=_VARIABLE, every_variable=("variable",),
    selectors={"over": "dimensions", "by": "coordinates"},
    reads_across=ReadsAcross(settings=("over",), accepts_counts=True),
)
_PEAK_INPUT = DatasetInputPort(
    label="Dataset", schema_ids="any", selected_variables=_VARIABLE,
    selectors={"over": "dimension"}, reads_across=ReadsAcross(settings=("over",)),
)
_DIFFERENCE_INPUT = DatasetInputPort(
    label="Dataset", schema_ids="any", selected_variables=_VARIABLE, every_variable=("variable",),
    selectors={"baseline": "coordinate_value", "pair_by": "coordinates"},
    reads_across=ReadsAcross(settings=("baseline", "pair_by")),
)


class VariableParameters(StrictModel):
    variable: Name = Field(description="Variable to read.", json_schema_extra=_STATIC)


class EveryVariableParameters(StrictModel):
    variable: Name | None = Field(
        default=None, description="Variable to read. Without one, every float variable of the dataset.",
        json_schema_extra=_STATIC,
    )


class SummaryParameters(EveryVariableParameters):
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


class DifferenceParameters(EveryVariableParameters):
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


def _shared(fields: tuple[FieldDescriptor, ...]) -> FieldDescriptor:
    """The units, frame, quantity and time that every one of ``fields`` states alike."""
    first = fields[0]
    return first.model_copy(update={
        attr: None for attr in ("units", "frame", "quantity", "trial_time")
        if any(getattr(field, attr) != getattr(first, attr) for field in fields)
    })


def _union(fields: tuple[FieldDescriptor, ...]) -> tuple[str, ...]:
    """Each dimension of ``fields`` once, in order of first appearance."""
    return tuple(dict.fromkeys(dim for field in fields for dim in field.dims))


def _chosen(
    source: DatasetPort, parameters: EveryVariableParameters, fits: Callable[[FieldDescriptor], bool],
) -> tuple[str, ...]:
    """The variable a request names, or, without one, each float variable of the input that ``fits``."""
    if parameters.variable is not None:
        return (parameters.variable,)
    return tuple(
        name for name in _INPUT.chosen_names("variable", None, source.variables) if fits(source.variables[name])
    )


def _carried(source: DatasetPort, dimensions: tuple[str, ...]) -> dict:
    return {
        "coordinates": carried_coordinates(source.coordinates, frozenset(dimensions)),
        "singleton_dimensions": tuple(dim for dim in source.singleton_dimensions if dim in dimensions),
    }


def _summary_port(inputs: Mapping[str, DatasetPort], parameters: BaseModel) -> DatasetPort | tuple[ValidationFailure, ...]:
    assert isinstance(parameters, SummaryParameters)
    source = inputs["dataset"]
    over, by = parameters.over, parameters.by
    names = _chosen(source, parameters, lambda field: set(over) <= set(field.dims))
    if not names:
        return _problem("over", "Choose dimensions of a float variable.")
    fields = tuple(source.variables[name] for name in names)
    several = parameters.variable is None and len(names) > 1
    if several and VARIABLE_DIM in {*source.variables, *source.coordinates, *source.dimensions}:
        return _problem("variable", f"The input already has a field or dimension named {VARIABLE_DIM}. Choose a variable.")
    field = _shared(fields)
    if len(set(over)) != len(over) or any(set(over) - set(each.dims) for each in fields):
        return _problem("over", "Choose distinct dimensions of the variable.")
    dims_of = _union(fields)
    remaining = tuple(dim for dim in dims_of if dim not in over)
    if len(set(by)) != len(by) or set(by).intersection(remaining):
        return _problem("by", "Choose distinct grouping coordinates with names outside the remaining dimensions.")
    groups = {}
    for name in by:
        coordinate = source.coordinates.get(name)
        if coordinate is None or set(coordinate.dims) - set(dims_of) or coordinate.dtype == "complex":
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
            distinct, _ = _distinct_labels(values, coordinate.levels)
            known = tuple(distinct.tolist())
        groups[name] = grouped_field(coordinate, name, known)
    draws = tuple(
        counts.draws for counts in sorted(counted(source.coordinates, over).values(), key=lambda counts: over.index(counts.counted))
    )
    if clash := set(draws) & {*remaining, *by, *((VARIABLE_DIM,) if several else ())}:
        return _problem("over", f"The data already vary along the draws of their counts, {', '.join(sorted(clash))}.")
    dims = (*draws, *((VARIABLE_DIM,) if several else ()), *remaining, *by)
    carry = _carried(source, remaining)
    named = {VARIABLE_DIM: _VARIABLE_COORDINATE.model_copy(update={"inline_values": names})} if several else {}
    return _SUMMARY.model_copy(update={
        **carry,
        "variables": {
            **{name: _quantity(field, dims, label) for name, label in _STATISTICS.items()},
            "count": _SUMMARY.variables["count"].model_copy(update={"dims": dims}),
        },
        "coordinates": carry["coordinates"] | named | groups,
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
    coordinate = source.coordinates.get(parameters.baseline.coordinate)
    if coordinate is None or coordinate.dtype == "complex":
        return _problem("baseline", "Choose a scalar coordinate of the variable and a member of that coordinate.")
    names = _chosen(source, parameters, lambda field: set(coordinate.dims) <= set(field.dims))
    if not names or any(set(coordinate.dims) - set(source.variables[name].dims) for name in names):
        return _problem("baseline", "Choose a scalar coordinate of the variable and a member of that coordinate.")
    fields = tuple(source.variables[name] for name in names)
    if len(set(parameters.pair_by)) != len(parameters.pair_by) or parameters.baseline.coordinate in parameters.pair_by:
        return _problem("pair_by", "Choose distinct pairing coordinates other than the baseline coordinate.")
    for name in parameters.pair_by:
        other = source.coordinates.get(name)
        if other is None or other.dims != coordinate.dims or other.dtype == "complex":
            return _problem("pair_by", "Choose scalar coordinates with the same dimensions as the baseline coordinate.")
    variables = (
        {"difference": _quantity(fields[0], fields[0].dims, "Difference")} if parameters.variable is not None
        else {name: _quantity(field, field.dims, field.label or name) for name, field in zip(names, fields, strict=True)}
    )
    dims = _union(fields)
    sizes = {dim: size for dim, size in source.element_sizes.items() if dim in dims}
    return _DIFFERENCE.model_copy(update={**_carried(source, dims), "variables": variables, "element_sizes": sizes})


def _resolve(
    resolve: OutputResolver, dataset: Dataset, parameters: BaseModel, port: DatasetInputPort,
    *, selected_coordinates: tuple[str, ...] = (),
) -> tuple[DatasetPort, DatasetPort]:
    """The input's port as this dataset has it, and the output's port under ``parameters``."""
    source = dataset_port(
        dataset, selected=candidate_variables(port, parameters, dataset.descriptor.variables),
        selected_coordinates=selected_coordinates,
    )
    if failures := selected_variable_failures(port, source, parameters):
        raise OperationParametersInvalid(failures)
    output = resolve({"dataset": source}, parameters)
    if isinstance(output, tuple):
        raise OperationParametersInvalid(output)
    return source, output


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
    return _distinct_labels(flat, field.levels)


def grouped_field(
    coordinate: FieldDescriptor, name: str, members: tuple | None,
) -> FieldDescriptor:
    """The coordinate of the groups of ``coordinate``'s values: along ``name`` alone, listing ``members`` where known,
    and stating those of its levels that are present."""
    levels = coordinate.levels if members is None or coordinate.levels is None else tuple(
        level for level in coordinate.levels if level in members
    )
    return coordinate.model_copy(update={"dims": (name,), "inline_values": members, "levels": levels})


def _distinct_labels(flat: np.ndarray, levels: tuple[str, ...] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The distinct values of ``flat`` in order, and each one's position in them: in the order of ``levels`` where
    stated, otherwise sorted."""
    if levels is not None:
        position = {level: index for index, level in enumerate(levels)}
        unknown = {value for value in flat.tolist() if value is not None and value not in position}
        if unknown:
            raise ValueError(f"Values outside the levels: {sorted(map(str, unknown))}")
        rank = np.fromiter((len(levels) if value is None else position[value] for value in flat.tolist()), dtype=np.intp, count=flat.size)
        present, inverse = np.unique(rank, return_inverse=True)
        names = [None if index == len(levels) else levels[index] for index in present.tolist()]
        return np.asarray(names, dtype=object if None in names or flat.dtype.kind == "O" else None), inverse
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


def _statistics(
    data: np.ndarray, params: SummaryParameters, inverse: tuple[np.ndarray, ...], group_shape: tuple[int, ...],
) -> dict[str, np.ndarray]:
    """One variable's statistics, from its members along the last axis, by group when the request has any."""
    moments = partial(_moments, ddof=params.ddof, scale=params.bounds_scale)
    if not params.by:
        return moments(data)
    result_shape = (*data.shape[:-1], *group_shape)
    statistics = {name: np.full(result_shape, np.nan) for name in _STATISTICS}
    statistics["count"] = np.zeros(result_shape, dtype=np.int64)
    if not data.shape[-1]:
        return statistics
    cells = np.ravel_multi_index(inverse, group_shape)
    order = np.argsort(cells, kind="stable")
    present, starts = np.unique(cells[order], return_index=True)
    for cell, start, stop in zip(present, starts, (*starts[1:], len(order)), strict=True):
        index = (Ellipsis, *np.unravel_index(cell, group_shape))
        for name, array in moments(data[..., order[start:stop]]).items():
            statistics[name][index] = array
    return statistics


@dataclass(frozen=True)
class _MemberSums:
    """One variable's values reduced once per counted member and group, for statistics weighted by counts."""

    centre: np.ndarray
    """The mean of each remaining cell and group, which the sums are taken about."""
    sums: Mapping[str, np.ndarray]
    """By name, each over (remaining cells, *counted members, groups): the number of values, their offset from the
    centre, its square, their spread about their own mean, whether there are any, and their maximum."""
    shape: tuple[int, ...]
    """The remaining dimensions' and the groups' sizes."""


_NEEDS = {
    "count": ("n",), "mean": ("n", "first"), "maximum": ("n", "maximum"),
    **dict.fromkeys(
        ("standard_deviation", "standard_error", "lower", "upper"), ("n", "first", "second", "spread", "occupied"),
    ),
}
"""The member sums each statistic reads."""


def _member_sums(
    values: np.ndarray, params: SummaryParameters, inverse: tuple[np.ndarray, ...], group_shape: tuple[int, ...],
    reduced: tuple[int, ...], counted_dims: tuple[str, ...],
) -> _MemberSums:
    """One variable's values, the remaining dimensions then ``params.over`` in order, reduced once per member of each
    of ``counted_dims`` and group: to their number, mean, spread about that mean and maximum."""
    over = params.over
    axes = tuple(over.index(dim) for dim in (*counted_dims, *(dim for dim in over if dim not in counted_dims)))
    rest_shape = values.shape[:values.ndim - len(over)]
    units = tuple(reduced[over.index(dim)] for dim in counted_dims)
    x = values.transpose((*range(len(rest_shape)), *(len(rest_shape) + axis for axis in axes)))
    x = x.reshape((prod(rest_shape), prod(reduced)))
    groups = prod(group_shape)
    cells = np.ravel_multi_index(inverse, group_shape) if params.by else np.zeros(prod(reduced), dtype=np.intp)
    cells = cells.reshape(reduced).transpose(axes).reshape(-1)
    bins = np.arange(x.shape[1]) // max(x.shape[1] // max(prod(units), 1), 1) * groups + cells
    binned = (x.shape[0], prod(units) * groups)
    n, total, spread = np.zeros(binned, dtype=np.int64), np.zeros(binned), np.zeros(binned)
    maximum = np.full(binned, -np.inf)
    if x.size:
        order = np.argsort(bins, kind="stable")
        starts = np.flatnonzero(np.r_[True, np.diff(bins[order]) != 0])
        targets, sorted_bins = bins[order][starts], bins[order]
        kept = ~np.isnan(x[:, order])
        zeroed = np.where(kept, x[:, order], 0.0)
        n[:, targets] = np.add.reduceat(kept, starts, axis=1)
        total[:, targets] = np.add.reduceat(zeroed, starts, axis=1)
        deviations = np.where(kept, zeroed - np.nan_to_num(_divide(total, n))[:, sorted_bins], 0.0)
        spread[:, targets] = np.add.reduceat(np.square(deviations), starts, axis=1)
        maximum[:, targets] = np.maximum.reduceat(np.where(kept, x[:, order], -np.inf), starts, axis=1)

    def by_group(array: np.ndarray) -> np.ndarray:
        return array.reshape((-1, prod(units), groups)).sum(axis=1)

    centre = np.nan_to_num(_divide(by_group(total), by_group(n)))
    offset = np.where(n > 0, _divide(total, n) - np.tile(centre, prod(units)), 0.0)
    sums = {
        "n": n, "occupied": n > 0, "first": n * offset, "second": n * np.square(offset), "spread": spread,
        "maximum": maximum,
    }
    return _MemberSums(
        centre, {name: array.astype(np.float64).reshape((x.shape[0], *units, groups)) for name, array in sums.items()},
        (*rest_shape, *group_shape),
    )


def _weighted(
    member: _MemberSums, statistic: str, params: SummaryParameters, weights: tuple[np.ndarray, ...],
) -> np.ndarray:
    """One statistic of a variable for the draws of ``weights``, one array of counts per counted dimension with the
    draws first, as if each member were gathered as many times as a draw counts it; the draws lead its dimensions.
    The sums of the members are weighted, so no draw gathers the data. The spread between members is left out where a
    draw holds one member, which makes the variance of a draw of one member exactly its own."""
    drawn = {}
    axis = len(weights)
    for name in _NEEDS[statistic]:
        array = member.sums[name]
        for counts in reversed(weights):
            positive = counts > 0
            if name == "maximum":
                patterns, which = np.unique(positive, axis=0, return_inverse=True)
                members = np.moveaxis(array, axis, 0)
                largest = np.full((len(patterns), *members.shape[1:]), -np.inf)
                for index, along in enumerate(members):
                    np.maximum(largest, along, out=largest, where=patterns[:, index].reshape((-1, *(1,) * along.ndim)))
                array = largest[which.reshape(-1)]
            else:
                by = positive if name == "occupied" else counts
                array = np.tensordot(by.astype(np.float64), array, axes=([1], [axis]))
        drawn[name] = array
    total = drawn["n"]
    if statistic == "count":
        result = np.rint(total).astype(np.int64)
    elif statistic == "maximum":
        result = np.where(total > 0, drawn["maximum"], np.nan)
    else:
        shift = _divide(drawn["first"], total)
        result = shift + member.centre
        if statistic != "mean":
            between = drawn["second"] - drawn["first"] * shift
            np.maximum(between, 0.0, out=between)
            between[drawn["occupied"] < 1.5] = 0.0
            between += drawn["spread"]
            sd = np.sqrt(_divide(between, total - params.ddof))
            result = (
                sd if statistic == "standard_deviation" else _divide(sd, np.sqrt(total))
                if statistic == "standard_error" else result + (1 if statistic == "upper" else -1) * params.bounds_scale * sd
            )
    return result.reshape((*(counts.shape[0] for counts in weights), *member.shape))


def _counted_summary(
    dataset: Dataset, port: DatasetPort, params: SummaryParameters, names: tuple[str, ...],
    members: list[_MemberSums], remaining: list[tuple[str, ...]], weighted: list[tuple[str, Counts]],
    groups: Mapping[str, np.ndarray],
) -> Dataset:
    """The summary of ``names`` weighted by the counts of ``weighted``, each statistic made when it is read, for the
    draws it is read for, from the member sums the statistics share."""
    shape = dataset.descriptor.dimensions
    weights = tuple(
        _along(np.asarray(dataset.data(name)), each.dims, (each.draws, each.counted)) for name, each in weighted
    )
    draws = tuple(each.draws for _, each in weighted)
    several = VARIABLE_DIM in port.coordinates
    union = tuple(dict.fromkeys(dim for dims in remaining for dim in dims))
    coordinates = Dataset.from_arrays({}, coords={
        name: Variable.from_field(
            groups[name] if name in groups else np.asarray(names) if name == VARIABLE_DIM else dataset.data(name),
            field, field.dims,
        ) for name, field in port.coordinates.items()
    }, schema_id=port.schema_ids[0])
    sizes = {
        **{dim: shape[dim] for dim in (*draws, *union)}, **{name: len(labels) for name, labels in groups.items()},
        **({VARIABLE_DIM: len(names)} if several else {}),
    }
    descriptor = coordinates.descriptor.model_copy(update={
        "dimensions": coordinates.descriptor.dimensions | sizes, "variables": dict(port.variables),
    })

    def load(name: str, index: tuple) -> np.ndarray:
        if name not in port.variables:
            return coordinates.data(name, index)
        chosen = (*index, *(slice(None),) * max(0, len(draws) - len(index)))[:len(draws)]
        selected = tuple(
            counts[each:each + 1] if isinstance(each, int) else counts[each] for counts, each in zip(weights, chosen, strict=True)
        )
        made = [_weighted(member, name, params, selected) for member in members]
        if several:
            sizes_of = tuple(counts.shape[0] for counts in selected)
            whole = np.stack([
                np.broadcast_to(
                    _along(array, (*draws, *dims, *params.by), (*draws, *union, *params.by)),
                    (*sizes_of, *(shape[dim] for dim in union), *(len(labels) for labels in groups.values())),
                ) for array, dims in zip(made, remaining, strict=True)
            ], axis=len(draws))
        else:
            (whole,) = made
        return whole[(*(0 if isinstance(each, int) else slice(None) for each in chosen), *index[len(draws):])]

    return Dataset.bind(
        descriptor, tensor_shapes={name: descriptor.shape(name) for name in descriptor.tensor_names}, load_tensor=load,
    )


@operation(settings=SummaryParameters, label="Summarize")
def summarize(
    dataset: Annotated[Dataset, _SUMMARY_INPUT],
    params: SummaryParameters,
) -> Annotated[Dataset, DatasetOutput("summary", _SUMMARY, label="Summary", carries="dataset", resolve=_summary_port)]:
    """Summarize each float variable, or the one named, over named dimensions, excluding NaN samples from each group.
    Several variables are stacked along a ``variable`` dimension. A counts coordinate of a dimension in ``over``
    weights each member by its counts, once per draw, with the draws first; each statistic is then made when it is
    read."""
    source, port = _resolve(_summary_port, dataset, params, _SUMMARY_INPUT)
    names = _chosen(source, params, lambda field: set(params.over) <= set(field.dims))
    shape = dataset.descriptor.dimensions
    reduced = tuple(shape[dim] for dim in params.over)
    weighted = sorted(
        counted(dataset.descriptor.coords, params.over).items(), key=lambda item: params.over.index(item[1].counted),
    )
    groups, inverse = {}, []
    for name in params.by:
        groups[name], indices = _group_labels(dataset, name, params.over, reduced)
        inverse.append(indices)
    group_shape = tuple(len(labels) for labels in groups.values())
    results, members, remaining = [], [], []
    for name in names:
        dims = dataset.descriptor.variables[name].dims
        remaining.append(tuple(dim for dim in dims if dim not in params.over))
        values = _along(np.asarray(dataset.data(name)), dims, (*remaining[-1], *params.over))
        if weighted:
            members.append(_member_sums(
                values, params, tuple(inverse), group_shape, reduced, tuple(each.counted for _, each in weighted),
            ))
            continue
        data = values.reshape((*(shape[dim] for dim in remaining[-1]), prod(reduced)))
        results.append(_statistics(data, params, tuple(inverse), group_shape))
    if weighted:
        return _counted_summary(dataset, port, params, names, members, remaining, weighted, groups)
    if VARIABLE_DIM not in port.coordinates:
        return _result(dataset, port, results[0], groups)
    union = tuple(dict.fromkeys(dim for dims in remaining for dim in dims))
    return _result(dataset, port, {
        stat: np.stack([
            np.broadcast_to(
                _along(result[stat], (*dims, *params.by), (*union, *params.by)),
                (*(shape[dim] for dim in union), *group_shape),
            )
            for result, dims in zip(results, remaining, strict=True)
        ])
        for stat in results[0]
    }, {**groups, VARIABLE_DIM: np.asarray(names)})


@operation(settings=PeakParameters, label="Peak")
def peak(
    dataset: Annotated[Dataset, _PEAK_INPUT],
    params: PeakParameters,
) -> Annotated[Dataset, DatasetOutput(
    "peak", _PEAK, label="Peak", carries="dataset", resolve=_peak_port, resolved_dtypes=frozenset({"peak_at"}),
)]:
    """Take each maximum and the coordinate of its first occurrence along a dimension."""
    _, port = _resolve(_peak_port, dataset, params, _PEAK_INPUT, selected_coordinates=(params.over,))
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
) -> Annotated[Dataset, DatasetOutput(
    "difference", Resolved(_DIFFERENCE.schema_ids[0]), label="Difference", carries="dataset", resolve=_difference_port,
)]:
    """Subtract the matching baseline from each member of each float variable, or of the one named, pairing other
    dimensions with themselves."""
    source, port = _resolve(_difference_port, dataset, params, _DIFFERENCE_INPUT)
    paired = dataset.descriptor.coords[params.baseline.coordinate].dims
    names = _chosen(source, params, lambda field: set(paired) <= set(field.dims))
    positions = _pair_positions(dataset, params)
    shape = tuple(dataset.descriptor.dimensions[dim] for dim in paired)
    arrays = {}
    for name in names:
        dims = dataset.descriptor.variables[name].dims
        remaining = tuple(dim for dim in dims if dim not in paired)
        moved = _along(np.asarray(dataset.data(name)), dims, (*remaining, *paired))
        flat = moved.reshape((*moved.shape[:len(remaining)], prod(shape)))
        differences = (flat - np.take(flat, positions, axis=-1)).reshape(moved.shape)
        arrays["difference" if params.variable is not None else name] = _along(differences, (*remaining, *paired), dims)
    return _result(dataset, port, arrays, {})
