"""Resampling as a dimension of a dataset: Resample and Split add counts, and Interval reads across their draws."""

from collections.abc import Mapping
from math import prod
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import BaseModel, Field, model_validator

from feedbax.analysis.operation_inputs import OperationParametersInvalid, dataset_port
from feedbax.analysis.operations import DatasetOutput, Resolved, operation
from feedbax.builtins.passed_variables import VARIABLES_DESCRIPTION, passed_variables
from feedbax.builtins.summary_operations import (
    VARIABLE_DIM, _VARIABLE_COORDINATE, _along, _carried, _chosen, _shared, _distinct_labels, _labels, _problem, _quantity,
)
from feedbax.contracts.base import StrictModel, ValidationFailure
from feedbax.contracts.dataset import FieldDescriptor, Name, counted
from feedbax.contracts.operation import DatasetInputPort, DatasetPort, ReadsAcross
from feedbax.dataset import Dataset, Variable

RESAMPLE_DIM = "resample"
"""The draws of a Resample. Its first member is the data as observed."""
RESAMPLE_COUNTS = "resample_counts"
FOLD_DIM = "fold"
"""The folds of a Split."""
FITTING_COUNTS = "fitting_counts"
HELD_OUT_COUNTS = "held_out_counts"
INTERVAL_SCHEMA = "feedbax.analysis.interval.v1"
DRAW_ROLE = "draw"
"""The input of a Resample or Split that takes its draw from another one's output."""
_STATIC = {"feedbax": {"static": True}}
_DRAWN = {"over": "dimension"}


def _input(label: str, **extra) -> DatasetInputPort:
    return DatasetInputPort(
        kind="dataset",
        label=label, schema_ids="any", selectors=_DRAWN | extra, reads_across=ReadsAcross(settings=("over", *extra)),
    )


_DATASET = _input("Dataset")
_SPLIT_DATASET = _input("Dataset", strata="coordinate")
_DRAW = DatasetInputPort(
    kind="dataset",
    label="Draw", schema_ids="any", family=True, selectors=_DRAWN,
    reads_across=ReadsAcross(settings=("over",), accepts_counts=True),
)
"""Read for its counts alone, which it passes on whole."""


def _counts_field(draws: str, over: str, label: str) -> FieldDescriptor:
    return FieldDescriptor(dims=(draws, over), dtype="int", label=label, counts=over)


class ResampleParameters(StrictModel):
    """Without a count and a seed, the draw is taken from the Resample wired to ``draw``."""

    over: Name = Field(description="Dimension whose members are drawn.", json_schema_extra=_STATIC)
    method: Literal["bootstrap"] = Field(
        default="bootstrap", description="How members are drawn: with replacement, as many as there are.",
        json_schema_extra=_STATIC,
    )
    count: int | None = Field(
        default=None, strict=True, ge=1, exclude_if=lambda value: value is None, json_schema_extra=_STATIC,
        description="Number of draws, after the data as observed.",
    )
    seed: int | None = Field(
        default=None, strict=True, exclude_if=lambda value: value is None, json_schema_extra=_STATIC,
        description="Seed of the draws. Equal settings give equal draws; independent draws need different seeds.",
    )
    variables: tuple[Name, ...] | None = Field(
        default=None, exclude_if=lambda value: value is None, description=VARIABLES_DESCRIPTION, json_schema_extra=_STATIC,
    )

    @model_validator(mode="after")
    def _count_with_seed(self) -> Self:
        if (self.count is None) != (self.seed is None):
            raise ValueError("A Resample states a count and a seed, or takes its draw from another Resample.")
        return self


class SplitParameters(StrictModel):
    """Without folds, the folds are taken from the Split wired to ``draw``."""

    over: Name = Field(description="Dimension whose members are split into folds.", json_schema_extra=_STATIC)
    folds: int | Literal["each"] | None = Field(
        default=None, exclude_if=lambda value: value is None, json_schema_extra=_STATIC,
        description="Number of folds, or one fold per member.",
    )
    strata: Name | None = Field(
        default=None, exclude_if=lambda value: value is None, json_schema_extra=_STATIC,
        description="Coordinate along the dimension whose every value is dealt across the folds in turn.",
    )
    variables: tuple[Name, ...] | None = Field(
        default=None, exclude_if=lambda value: value is None, description=VARIABLES_DESCRIPTION, json_schema_extra=_STATIC,
    )

    @model_validator(mode="after")
    def _strata_with_folds(self) -> Self:
        if isinstance(self.folds, int) and (isinstance(self.folds, bool) or self.folds < 2):
            raise ValueError("A Split has at least two folds.")
        if self.strata is not None and not isinstance(self.folds, int):
            raise ValueError("Strata are dealt across a number of folds.")
        return self


class Percentile(StrictModel):
    kind: Literal["percentile"] = "percentile"
    confidence: float = Field(
        default=0.95, strict=True, gt=0, lt=1, description="Share of the draws between the bounds.",
    )


class StandardError(StrictModel):
    kind: Literal["standard_error"]


class IntervalParameters(StrictModel):
    variable: Name | None = Field(
        default=None, description="Variable to read. Without one, every float variable of the dataset.",
        json_schema_extra=_STATIC,
    )
    over: Name = Field(default=RESAMPLE_DIM, description="Dimension of the draws.", json_schema_extra=_STATIC)
    interval: Annotated[Percentile | StandardError, Field(discriminator="kind")] = Field(
        default_factory=Percentile, description="Percentile bounds, or the standard error of the draws.",
    )


def _drawn_roles(params: BaseModel) -> tuple[str, ...]:
    assert isinstance(params, ResampleParameters | SplitParameters)
    return (DRAW_ROLE,) if (params.count if isinstance(params, ResampleParameters) else params.folds) is None else ()


def _draw_problem(message: str) -> tuple[ValidationFailure, ...]:
    return (ValidationFailure(("inputs", DRAW_ROLE), message, "value_error"),)


def _drawn_port(
    inputs: Mapping[str, DatasetPort], over: str, variables: tuple[str, ...] | None, draws: str, size: int | None,
    counts: Mapping[str, str], names: tuple[str, ...], kind: str,
) -> DatasetPort | tuple[ValidationFailure, ...]:
    """The input with the coordinates ``counts``, by name and label, which count ``over`` in each of ``size`` members
    of ``draws``; where ``draw`` is wired, as many as the counts named one of ``names`` that it holds."""
    source = inputs["dataset"]
    if over not in source.dimensions:
        return _problem("over", "Choose a dimension of the input.")
    taken = {*source.dimensions, *source.variables, *source.coordinates}
    if clash := sorted(taken & {draws, *counts, *names}):
        return _problem("over", f"The input already has {clash[0]}.")
    if counted(source.coordinates, (over,)):
        return _problem("over", f"The input already counts {over}.")
    passed = passed_variables(source.variables, variables)
    if isinstance(passed, tuple):
        return passed
    sizes = dict(source.element_sizes)
    if (draw := inputs.get(DRAW_ROLE)) is not None:
        found = [name for name in names if (field := draw.coordinates.get(name)) is not None and field.counts == over]
        if not found:
            return _draw_problem(f"Wire the output of a {kind} over {over}.")
        if (mine := sizes.get(over)) is not None and (theirs := draw.element_sizes.get(over)) not in (None, mine):
            return _draw_problem(f"The {kind} wired to draw has {theirs} members of {over}, not {mine}.")
        if (size := draw.element_sizes.get(draws)) is not None:
            sizes[draws] = size
    elif size is not None:
        sizes[draws] = size
    fields = {name: _counts_field(draws, over, label) for name, label in counts.items()}
    return source.model_copy(update={
        "variables": passed, "coordinates": source.coordinates | fields, "element_sizes": sizes,
    })


def resample_port(inputs: Mapping[str, DatasetPort], parameters: BaseModel) -> DatasetPort | tuple[ValidationFailure, ...]:
    """The input's port with the counts of each draw over ``over``."""
    assert isinstance(parameters, ResampleParameters)
    size = None if parameters.count is None else parameters.count + 1
    return _drawn_port(
        inputs, parameters.over, parameters.variables, RESAMPLE_DIM, size, {RESAMPLE_COUNTS: "Resample counts"},
        (RESAMPLE_COUNTS,), "Resample",
    )


def _split_port(
    inputs: Mapping[str, DatasetPort], parameters: BaseModel, name: str, label: str,
) -> DatasetPort | tuple[ValidationFailure, ...]:
    assert isinstance(parameters, SplitParameters)
    source = inputs["dataset"]
    if parameters.strata is not None:
        field = source.coordinates.get(parameters.strata)
        if field is None or field.dims != (parameters.over,) or field.dtype == "complex":
            return _problem("strata", f"Choose a scalar coordinate along {parameters.over} alone.")
    folds = parameters.folds
    size = folds if isinstance(folds, int) else source.element_sizes.get(parameters.over) if folds == "each" else None
    return _drawn_port(
        inputs, parameters.over, parameters.variables, FOLD_DIM, size, {name: label},
        (FITTING_COUNTS, HELD_OUT_COUNTS), "Split",
    )


def fitting_port(inputs: Mapping[str, DatasetPort], parameters: BaseModel) -> DatasetPort | tuple[ValidationFailure, ...]:
    """The input's port with, for each fold, a count of one for each member outside it."""
    return _split_port(inputs, parameters, FITTING_COUNTS, "Fitting counts")


def held_out_port(inputs: Mapping[str, DatasetPort], parameters: BaseModel) -> DatasetPort | tuple[ValidationFailure, ...]:
    """The input's port with, for each fold, a count of one for each member in it."""
    return _split_port(inputs, parameters, HELD_OUT_COUNTS, "Held-out counts")


def bootstrap_counts(members: int, count: int, seed: int) -> np.ndarray:
    """Counts (draw, member) of ``count`` draws with replacement after the data as observed, which counts each member
    once: draw ``i`` takes the members ``numpy.random.default_rng(seed).integers(0, members, (count, members))[i - 1]``."""
    drawn = np.random.default_rng(seed).integers(0, members, (count, members))
    offsets = drawn + members * np.arange(count)[:, None]
    counts = np.ones((count + 1, members), dtype=np.int64)
    counts[1:] = np.bincount(offsets.ravel(), minlength=count * members).reshape((count, members))
    return counts


def held_out_folds(members: int, folds: int | Literal["each"], strata: np.ndarray | None) -> np.ndarray:
    """The fold of each member: one each, or every ``folds``-th member in order, within each value of ``strata``."""
    if folds == "each":
        return np.arange(members)
    if strata is None:
        return np.arange(members) % folds
    fold = np.empty(members, dtype=np.int64)
    _, inverse = _distinct_labels(strata)
    for value in np.unique(inverse):
        within = np.flatnonzero(inverse == value)
        fold[within] = np.arange(within.size) % folds
    return fold


def _drawn_counts(
    dataset: Dataset, draw: Dataset, over: str, draws: str, names: tuple[str, ...], kind: str,
) -> tuple[str, np.ndarray]:
    """The counts of the input wired to ``draw``, (draw, member), by the first of ``names`` it holds, refused when its
    members along ``over`` are not those of ``dataset``."""
    name = next(name for name in names if name in draw.descriptor.coords)
    size, theirs = dataset.descriptor.dimensions[over], draw.descriptor.dimensions[over]
    if size != theirs:
        raise OperationParametersInvalid(_draw_problem(f"The {kind} wired to draw has {theirs} members of {over}, not {size}."))
    if over in dataset.descriptor.coords and over in draw.descriptor.coords and not np.array_equal(
        np.asarray(dataset.data(over)), np.asarray(draw.data(over)),
    ):
        raise OperationParametersInvalid(_draw_problem(f"The {kind} wired to draw has other members of {over}."))
    return name, _along(np.asarray(draw.data(name)), draw.descriptor.coords[name].dims, (draws, over))


def _with_counts(dataset: Dataset, port: DatasetPort, arrays: Mapping[str, np.ndarray], draws: str) -> Dataset:
    """``dataset``'s fields that ``port`` passes on, read lazily, and the counts ``arrays``."""
    source = dataset.descriptor
    descriptor = source.model_copy(update={
        "dimensions": source.dimensions | {draws: next(iter(arrays.values())).shape[0]},
        "variables": {name: source.variables[name] for name in port.variables},
        "coords": source.coords | {name: port.coordinates[name] for name in arrays},
    })
    return Dataset.bind(
        descriptor, tensor_shapes={name: descriptor.shape(name) for name in descriptor.tensor_names},
        load_tensor=lambda name, index: arrays[name][index] if name in arrays else dataset.data(name, index),
    )


def _whole_port(dataset: Dataset) -> DatasetPort:
    descriptor = dataset.descriptor
    return dataset_port(dataset, selected=tuple(descriptor.variables), selected_coordinates=tuple(descriptor.coords))


def _resolved(resolve, inputs: Mapping[str, Dataset], params: BaseModel) -> DatasetPort:
    port = resolve({role: _whole_port(dataset) for role, dataset in inputs.items()}, params)
    if isinstance(port, tuple):
        raise OperationParametersInvalid(port)
    return port


def _drawn_reads(params: BaseModel) -> Mapping[str, tuple[str, ...] | None]:
    assert isinstance(params, ResampleParameters | SplitParameters)
    return {"dataset": params.variables, DRAW_ROLE: None}


@operation(settings=ResampleParameters, label="Resample", input_roles={"drawn_with": _drawn_roles}, reads=_drawn_reads)
def resample(
    dataset: Annotated[Dataset, _DATASET],
    drawn_with: Annotated[Mapping[str, Dataset], _DRAW],
    params: ResampleParameters,
) -> Annotated[Dataset, DatasetOutput(
    "resampled", Resolved("input"), label="Resampled dataset", carries="dataset", resolve=resample_port,
)]:
    """The dataset unchanged, with the counts of each member of ``over`` in each draw: the first draw is the data as
    observed, and each other draws as many members as there are, with replacement. A reduction over ``over`` weights by
    the counts, or runs once per draw on the members gathered.

    The draws are a function of the count, the seed and the number of members alone: two Resamples with equal
    settings over as many members draw alike, and independent draws need different seeds. To draw several datasets
    together, wire this Resample's output to the ``draw`` of each other Resample, which then states only ``over``."""
    inputs = {"dataset": dataset, **drawn_with}
    port = _resolved(resample_port, inputs, params)
    if (draw := drawn_with.get(DRAW_ROLE)) is not None:
        _, counts = _drawn_counts(dataset, draw, params.over, RESAMPLE_DIM, (RESAMPLE_COUNTS,), "Resample")
    else:
        assert params.count is not None and params.seed is not None
        counts = bootstrap_counts(dataset.descriptor.dimensions[params.over], params.count, params.seed)
    return _with_counts(dataset, port, {RESAMPLE_COUNTS: counts}, RESAMPLE_DIM)


@operation(settings=SplitParameters, label="Split", input_roles={"drawn_with": _drawn_roles}, reads=_drawn_reads)
def split(
    dataset: Annotated[Dataset, _SPLIT_DATASET],
    drawn_with: Annotated[Mapping[str, Dataset], _DRAW],
    params: SplitParameters,
) -> Annotated[Mapping[str, Dataset], DatasetOutput(
    "fitting", Resolved("input"), label="Fitting part", carries="dataset", resolve=fitting_port,
), DatasetOutput(
    "held_out", Resolved("input"), label="Held-out part", carries="dataset", resolve=held_out_port,
)]:
    """The dataset unchanged, twice, with counts along a ``fold`` dimension: in the held-out part, one for each member
    of ``over`` in that fold, and in the fitting part one for each member outside it. Every member is held out in
    exactly one fold. Folds take every ``folds``-th member in order, within each value of ``strata``; or each member
    is a fold. To split several datasets alike, wire either part to the ``draw`` of each other Split, which then states
    only ``over``."""
    inputs = {"dataset": dataset, **drawn_with}
    ports = {name: _resolved(resolve, inputs, params) for name, resolve in (("fitting", fitting_port), ("held_out", held_out_port))}
    members = dataset.descriptor.dimensions[params.over]
    if (draw := drawn_with.get(DRAW_ROLE)) is not None:
        name, counts = _drawn_counts(dataset, draw, params.over, FOLD_DIM, (HELD_OUT_COUNTS, FITTING_COUNTS), "Split")
        held = counts if name == HELD_OUT_COUNTS else 1 - counts
    else:
        assert params.folds is not None
        if isinstance(params.folds, int) and params.folds > members:
            raise OperationParametersInvalid(_problem("folds", f"{params.over} has {members} members, fewer than the folds."))
        strata = None if params.strata is None else _labels(dataset, params.strata, "strata")
        fold = held_out_folds(members, params.folds, strata)
        held = (fold[None] == np.arange(params.folds if isinstance(params.folds, int) else members)[:, None]).astype(np.int64)
    return {
        "fitting": _with_counts(dataset, ports["fitting"], {FITTING_COUNTS: 1 - held}, FOLD_DIM),
        "held_out": _with_counts(dataset, ports["held_out"], {HELD_OUT_COUNTS: held}, FOLD_DIM),
    }


_INTERVAL_INPUT = DatasetInputPort(
    kind="dataset",
    label="Dataset", schema_ids="any", selected_variables={"variable": FieldDescriptor(dims=(), dtype="float")},
    every_variable=("variable",), selectors={"over": "dimension"}, reads_across=ReadsAcross(settings=("over",)),
)
_BOUNDS = {"value": "Observed value", "lower": "Lower bound", "upper": "Upper bound"}
_ERROR = {"value": "Observed value", "standard_error": "Standard error"}


def interval_port(inputs: Mapping[str, DatasetPort], parameters: BaseModel) -> DatasetPort | tuple[ValidationFailure, ...]:
    """The observed value and the interval of each chosen variable, without the draws."""
    assert isinstance(parameters, IntervalParameters)
    source, over = inputs["dataset"], parameters.over
    names = _chosen(source, parameters, lambda field: over in field.dims)
    if not names or over not in source.variables[names[0]].dims:
        return _problem("over", "Choose the draws of a float variable.")
    if pending := sorted(each.counted for each in counted(source.coordinates).values() if each.draws == over):
        return _problem("over", f"The draws still count {pending[0]}. Reduce over {pending[0]} before the Interval.")
    several = parameters.variable is None and len(names) > 1
    if several and VARIABLE_DIM in {*source.variables, *source.coordinates, *source.dimensions}:
        return _problem("variable", f"The input already has a field or dimension named {VARIABLE_DIM}. Choose a variable.")
    fields = tuple(source.variables[name] for name in names)
    remaining = tuple(dict.fromkeys(dim for field in fields for dim in field.dims if dim != over))
    dims = (*((VARIABLE_DIM,) if several else ()), *remaining)
    carry = _carried(source, remaining)
    statistics = _BOUNDS if isinstance(parameters.interval, Percentile) else _ERROR
    shared = _shared(fields)
    return DatasetPort(
        schema_ids=(INTERVAL_SCHEMA,),
        variables={name: _quantity(shared, dims, label) for name, label in statistics.items()},
        coordinates=carry["coordinates"] | (
            {VARIABLE_DIM: _VARIABLE_COORDINATE.model_copy(update={"inline_values": names})} if several else {}
        ),
        singleton_dimensions=carry["singleton_dimensions"],
        element_sizes={dim: size for dim, size in source.element_sizes.items() if dim in remaining} | (
            {VARIABLE_DIM: len(names)} if several else {}
        ),
    )


def _bounds(draws: np.ndarray, interval: Percentile | StandardError) -> dict[str, np.ndarray]:
    """The observed value, the first draw, and the interval of the others, along the first axis."""
    rest = draws[1:]
    missing = np.isnan(rest).any()
    if isinstance(interval, StandardError):
        spread = np.nanstd if missing else np.std
        return {"value": draws[0], "standard_error": spread(rest, axis=0, ddof=1)}
    tail = 50 * (1 - interval.confidence)
    lower, upper = (np.nanpercentile if missing else np.percentile)(rest, [tail, 100 - tail], axis=0)
    return {"value": draws[0], "lower": lower, "upper": upper}


@operation(settings=IntervalParameters, label="Interval")
def interval(
    dataset: Annotated[Dataset, _INTERVAL_INPUT],
    params: IntervalParameters,
) -> Annotated[Dataset, DatasetOutput(
    "interval", Resolved(INTERVAL_SCHEMA), label="Interval", carries="dataset", resolve=interval_port,
)]:
    """Each float variable, or the one named, as observed in the first of the draws ``over``, with the percentile
    bounds of the other draws or their standard deviation, the standard error of the estimate. Several variables are
    stacked along a ``variable`` dimension; NaN draws are left out."""
    port = interval_port({"dataset": dataset_port(dataset, selected=tuple(dataset.descriptor.variables))}, params)
    if isinstance(port, tuple):
        raise OperationParametersInvalid(port)
    over = params.over
    if dataset.descriptor.dimensions[over] < 3:
        raise OperationParametersInvalid(_problem("over", "An interval needs at least two draws after the observed value."))
    names = _chosen(_whole_port(dataset), params, lambda field: over in field.dims)
    several = params.variable is None and len(names) > 1
    remaining = port.variables["value"].dims[1 if several else 0:]
    shape = tuple(dataset.descriptor.dimensions[dim] for dim in remaining)
    parts = []
    for name in names:
        dims = dataset.descriptor.variables[name].dims
        kept = tuple(dim for dim in dims if dim != over)
        bounds = _bounds(_along(np.asarray(dataset.data(name), dtype=np.float64), dims, (over, *kept)), params.interval)
        parts.append({stat: np.broadcast_to(_along(array, kept, remaining), shape) for stat, array in bounds.items()})
    arrays = {stat: np.stack([part[stat] for part in parts]) if several else parts[0][stat] for stat in port.variables}
    coordinates = {
        name: Variable.from_field(np.asarray(names) if several and name == VARIABLE_DIM else dataset.data(name), field, field.dims)
        for name, field in port.coordinates.items()
    }
    return Dataset.from_arrays(
        {name: Variable.from_field(np.ascontiguousarray(array), port.variables[name], port.variables[name].dims)
         for name, array in arrays.items()},
        coords=coordinates, schema_id=INTERVAL_SCHEMA,
    )
