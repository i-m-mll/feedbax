"""Least-squares lines, and ridge maps from several features, of one variable on another along a dimension of points."""

from collections.abc import Mapping
from math import prod
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, Field

from feedbax.analysis.operation_inputs import OperationParametersInvalid, dataset_port, selected_variable_failures
from feedbax.analysis.operations import DatasetOutput, Resolved, operation
from feedbax.builtins.summary_operations import _along, _carried, _problem, _result
from feedbax.contracts.base import StrictModel, ValidationFailure
from feedbax.contracts.dataset import FieldDescriptor, Name, counted
from feedbax.contracts.expression_units import combined_unit
from feedbax.contracts.operation import DatasetInputPort, DatasetPort, DependentDatasetSelector, ReadsAcross
from feedbax.dataset import Dataset

SCHEMA = "feedbax.analysis.fit.v1"
_STATIC = {"feedbax": {"static": True}}
_FLOAT = FieldDescriptor(dims=(), dtype="float")
_INPUT = DatasetInputPort(
    kind="dataset",
    label="Dataset", schema_ids="any", selected_variables={"y": _FLOAT},
    selectors={
        "over": "dimension", "x": DependentDatasetSelector(kind="by_setting", setting="over", selector="field"), "features": "dimension",
    },
    reads_across=ReadsAcross(settings=("over", "features"), accepts_counts=True),
)
_SMALLEST_SCALE = 1e-12
"""The least features' variance a ridge penalty is scaled by, so that features without spread are still penalised."""


def _shares_over(over: str, field: FieldDescriptor) -> bool:
    return over in field.dims and field.dtype in ("float", "int", None)


class FitParameters(StrictModel):
    y: Name = Field(description="Variable to explain.", json_schema_extra=_STATIC)
    x: Name = Field(description="Variable or coordinate that explains it.", json_schema_extra=_STATIC)
    over: Name = Field(description="Dimension of the points to fit through.", json_schema_extra=_STATIC)
    method: Literal["line", "ridge"] = Field(
        default="line", exclude_if=lambda value: value == "line", json_schema_extra=_STATIC,
        description="A line in one x, or a ridge map from the features of x.",
    )
    features: Name | None = Field(
        default=None, exclude_if=lambda value: value is None, json_schema_extra=_STATIC,
        description="For a ridge map, the dimension of x whose members are its features.",
    )
    penalty: float | None = Field(
        default=None, exclude_if=lambda value: value is None, gt=0, allow_inf_nan=False,
        description="For a ridge map, the penalty on the coefficients, in units of the features' mean variance.",
    )


def _x_field(port: DatasetPort, name: str) -> FieldDescriptor | None:
    return port.variables.get(name) or port.coordinates.get(name)


def _fit_port(inputs: Mapping[str, DatasetPort], parameters: BaseModel) -> DatasetPort | tuple[ValidationFailure, ...]:
    assert isinstance(parameters, FitParameters)
    source = inputs["dataset"]
    y, x = source.variables[parameters.y], _x_field(source, parameters.x)
    over, features = parameters.over, parameters.features
    ridge = parameters.method == "ridge"
    if x is None or x.dtype not in ("float", "int", None):
        return _problem("x", "Choose a numeric variable or coordinate of the input.")
    if over not in y.dims or over not in x.dims:
        return _problem("over", "Choose a dimension that both variables have.")
    if not ridge and (features is not None or parameters.penalty is not None):
        return _problem("method", "Features and a penalty are settings of a ridge map.")
    if ridge and parameters.penalty is None:
        return _problem("penalty", "A ridge map needs a penalty.")
    if ridge and (features is None or features == over or features not in x.dims or features in y.dims):
        return _problem("features", f"Choose a dimension of {parameters.x} that {parameters.y} does not have.")
    dims = tuple(dict.fromkeys(dim for dim in (*y.dims, *x.dims) if dim not in (over, features)))
    draws = tuple(each.draws for each in counted(source.coordinates, (over,)).values())
    if clash := set(draws) & set(dims):
        return _problem("over", f"The data already vary along the draws of their counts, {', '.join(sorted(clash))}.")
    dims = (*draws, *dims)
    slope = FieldDescriptor(
        dims=(*dims, features) if ridge else dims, dtype="float", units=combined_unit(y.units, x.units, divide=True),
        frame=y.frame, label="Coefficients" if ridge else "Slope",
    )
    kept = (*dims, *((features,) if ridge else ()))
    carry = _carried(source, kept)
    return DatasetPort(
        schema_ids=(SCHEMA,),
        variables={
            "coefficients" if ridge else "slope": slope,
            "intercept": FieldDescriptor(
                dims=dims, dtype="float", units=y.units, frame=y.frame, quantity=y.quantity, label="Intercept",
            ),
            "count": FieldDescriptor(dims=dims, dtype="int", units="1", label="Count"),
        },
        coordinates=carry["coordinates"],
        singleton_dimensions=carry["singleton_dimensions"],
        element_sizes={dim: size for dim, size in source.element_sizes.items() if dim in kept},
    )


def _weighted_moments(
    y: np.ndarray, x: np.ndarray, weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For ``y`` (cell, point) and ``x`` (cell, point, feature), and ``weights`` (draw, point): the weighted number of
    points where every value is present, the means of ``x`` and ``y``, the centred cross products of ``x`` with
    itself and with ``y``, each with the draws then the cells first. Each point's terms are formed once and the
    weights contract them, as if each point were gathered as many times as a draw weighs it."""
    present = ~(np.isnan(y) | np.isnan(x).any(axis=-1))
    first = np.argmax(present, axis=-1)
    cells = np.arange(len(y))
    shifted_x = np.where(present[..., None], x - x[cells, first][:, None], 0.0)
    shifted_y = np.where(present, y - y[cells, first][:, None], 0.0)
    count = np.einsum("dp,cp->dc", weights, present.astype(np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        x_mean = np.einsum("dp,cpf->dcf", weights, shifted_x) / count[..., None]
        y_mean = np.einsum("dp,cp->dc", weights, shifted_y) / count
        xx = np.einsum("dp,cpf,cpg->dcfg", weights, shifted_x, shifted_x, optimize=True)
        xy = np.einsum("dp,cpf,cp->dcf", weights, shifted_x, shifted_y, optimize=True)
        xx = xx - count[..., None, None] * x_mean[..., :, None] * x_mean[..., None, :]
        xy = xy - count[..., None] * x_mean * y_mean[..., None]
    return (
        count, x_mean + x[cells, first][None], y_mean + y[cells, first][None], xx, xy,
    )


def _distinct(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Whether the points a draw weighs, where both are present, hold two distinct values of ``x`` (cell, point)."""
    present = ~(np.isnan(x) | np.isnan(y))
    largest = np.full((len(weights), len(x)), -np.inf)
    smallest = np.full((len(weights), len(x)), np.inf)
    for point in range(x.shape[1]):
        chosen = (weights[:, point] > 0)[:, None] & present[None, :, point]
        np.maximum(largest, x[None, :, point], out=largest, where=chosen)
        np.minimum(smallest, x[None, :, point], out=smallest, where=chosen)
    return largest > smallest


def fit_line(
    y: np.ndarray, x: np.ndarray, weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted least-squares slope and intercept of ``y`` on ``x`` (cell, point), and the weighted number of points
    used, among the points where both are present, for each draw of ``weights`` (draw, point). A line through fewer
    than two distinct ``x`` is NaN."""
    count, x_mean, y_mean, xx, xy = _weighted_moments(y, x[..., None], weights)
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = xy[..., 0] / xx[..., 0, 0]
    slope = np.where(_distinct(x, y, weights) & np.isfinite(slope), slope, np.nan)
    return slope, y_mean - slope * x_mean[..., 0], count


def fit_ridge(
    y: np.ndarray, x: np.ndarray, weights: np.ndarray, penalty: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A ridge map from ``x`` (cell, point, feature) to ``y`` (cell, point) for each draw of ``weights`` (draw,
    point), among the points where every value is present: coefficients, intercept and the weighted number of points.
    The intercept is not penalised (the data are centred on their weighted means), and the penalty is in units of the
    features' mean centred sum of squares, at least ``_SMALLEST_SCALE``."""
    count, x_mean, y_mean, xx, xy = _weighted_moments(y, x, weights)
    features = x.shape[-1]
    scale = np.maximum(np.trace(xx, axis1=-2, axis2=-1) / features, _SMALLEST_SCALE)
    system = xx + penalty * scale[..., None, None] * np.eye(features)
    empty = ~(count > 0)
    system[empty] = np.eye(features)
    coefficients = np.linalg.solve(system, np.where(empty[..., None], 0.0, xy)[..., None])[..., 0]
    coefficients[empty] = np.nan
    return coefficients, y_mean - np.einsum("...f,...f->...", coefficients, x_mean), count


@operation(settings=FitParameters, label="Fit", choice_predicates={"x": _shares_over})
def fit(
    dataset: Annotated[Dataset, _INPUT],
    params: FitParameters,
) -> Annotated[Dataset, DatasetOutput("fit", Resolved(SCHEMA), label="Fit", carries="dataset", resolve=_fit_port)]:
    """Fit ``y`` as a line in ``x``, or as a ridge map from the features of ``x``, along a dimension, for each member
    of every other dimension. A counts coordinate of that dimension weights each point by its counts, once per draw,
    with the draws first."""
    source = dataset_port(dataset, selected=(params.y,), selected_coordinates=(params.x,))
    if failures := selected_variable_failures(_INPUT, source, params):
        raise OperationParametersInvalid(failures)
    port = _fit_port({"dataset": source}, params)
    if isinstance(port, tuple):
        raise OperationParametersInvalid(port)
    descriptor = dataset.descriptor
    weighted = counted(descriptor.coords, (params.over,))
    draws = tuple(each.draws for each in weighted.values())
    dims = port.variables["intercept"].dims[len(draws):]
    features = () if params.features is None else (params.features,)
    sizes = descriptor.dimensions
    cells = (prod(sizes[dim] for dim in dims), sizes[params.over])

    def values(name: str, target: tuple[str, ...]) -> np.ndarray:
        field = descriptor.variables.get(name) or descriptor.coords[name]
        array = _along(np.asarray(dataset.data(name), dtype=np.float64), field.dims, target)
        return np.broadcast_to(array, tuple(sizes[dim] for dim in target))

    if weighted:
        ((name, counts),) = weighted.items()
        weights = _along(np.asarray(dataset.data(name), dtype=np.float64), counts.dims, (counts.draws, counts.counted))
    else:
        weights = np.ones((1, sizes[params.over]))
    y = values(params.y, (*dims, params.over)).reshape(cells)
    x = values(params.x, (*dims, params.over, *features)).reshape((*cells, -1))
    if params.method == "ridge":
        assert params.penalty is not None
        slope, intercept, count = fit_ridge(y, x, weights, params.penalty)
        made = {"coefficients": slope}
    else:
        slope, intercept, count = fit_line(y, x[..., 0], weights)
        made = {"slope": slope}
    lead = tuple(sizes[dim] for dim in (*draws, *dims))
    arrays = {
        name: array.reshape((*lead, *array.shape[2:]))
        for name, array in {**made, "intercept": intercept, "count": np.rint(count).astype(np.int64)}.items()
    }
    return _result(dataset, port, arrays, {})
