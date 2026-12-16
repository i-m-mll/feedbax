"""Least-squares lines of one variable on another along a dimension of points."""

from collections.abc import Mapping
from typing import Annotated

import numpy as np
from pydantic import BaseModel, Field

from feedbax.analysis.operation_inputs import OperationParametersInvalid, dataset_port, selected_variable_failures
from feedbax.analysis.operations import DatasetOutput, operation
from feedbax.builtins.summary_operations import _along, _carried, _problem, _result
from feedbax.contracts.base import StrictModel, ValidationFailure
from feedbax.contracts.dataset import FieldDescriptor, Name
from feedbax.contracts.expression_units import combined_unit
from feedbax.contracts.operation import DatasetInputPort, DatasetPort, DependentDatasetSelector, ReadsAcross
from feedbax.dataset import Dataset

_STATIC = {"feedbax": {"static": True}}
_FIT = DatasetPort(
    schema_ids=("feedbax.analysis.fit.v1",),
    variables={
        "slope": FieldDescriptor(dims=(), dtype="float", label="Slope"),
        "intercept": FieldDescriptor(dims=(), dtype="float", label="Intercept"),
        "count": FieldDescriptor(dims=(), dtype="int", units="1", label="Count"),
    },
)
_FLOAT = FieldDescriptor(dims=(), dtype="float")
_INPUT = DatasetInputPort(
    label="Dataset", schema_ids="any", selected_variables={"y": _FLOAT},
    selectors={"over": "dimension", "x": DependentDatasetSelector(setting="over", selector="field")},
    reads_across=ReadsAcross(settings=("over",)),
)


def _shares_over(over: str, field: FieldDescriptor) -> bool:
    return over in field.dims and field.dtype in ("float", "int", None)


class FitParameters(StrictModel):
    y: Name = Field(description="Variable to explain.", json_schema_extra=_STATIC)
    x: Name = Field(description="Variable or coordinate that explains it.", json_schema_extra=_STATIC)
    over: Name = Field(description="Dimension of the points to fit through.", json_schema_extra=_STATIC)


def _x_field(port: DatasetPort, name: str) -> FieldDescriptor | None:
    return port.variables.get(name) or port.coordinates.get(name)


def _fit_port(inputs: Mapping[str, DatasetPort], parameters: BaseModel) -> DatasetPort | tuple[ValidationFailure, ...]:
    assert isinstance(parameters, FitParameters)
    source = inputs["dataset"]
    y, x = source.variables[parameters.y], _x_field(source, parameters.x)
    if x is None or x.dtype not in ("float", "int", None):
        return _problem("x", "Choose a numeric variable or coordinate of the input.")
    if parameters.over not in y.dims or parameters.over not in x.dims:
        return _problem("over", "Choose a dimension that both variables have.")
    dims = tuple(dict.fromkeys(dim for dim in (*y.dims, *x.dims) if dim != parameters.over))
    carry = _carried(source, dims)
    return _FIT.model_copy(update={
        **carry,
        "variables": {
            "slope": FieldDescriptor(dims=dims, dtype="float", units=combined_unit(y.units, x.units, divide=True), frame=y.frame, label="Slope"),
            "intercept": FieldDescriptor(
                dims=dims, dtype="float", units=y.units, frame=y.frame, quantity=y.quantity, label="Intercept",
            ),
            "count": FieldDescriptor(dims=dims, dtype="int", units="1", label="Count"),
        },
        "coordinates": carry["coordinates"],
    })


def fit_line(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least-squares slope and intercept of ``y`` on ``x`` along the last axis, and the number of points used, among
    the points where both are present. A line through fewer than two distinct ``x`` is NaN."""
    present = ~(np.isnan(x) | np.isnan(y))
    count = present.sum(axis=-1)
    distinct = np.max(x, axis=-1, where=present, initial=-np.inf) > np.min(x, axis=-1, where=present, initial=np.inf)
    with np.errstate(invalid="ignore", divide="ignore"):
        x_mean = np.sum(x, axis=-1, where=present) / count
        y_mean = np.sum(y, axis=-1, where=present) / count
        x_centred = np.where(present, x - x_mean[..., None], 0.0)
        y_centred = np.where(present, y - y_mean[..., None], 0.0)
        slope = np.sum(x_centred * y_centred, axis=-1) / np.sum(x_centred * x_centred, axis=-1)
        slope = np.where(distinct & np.isfinite(slope), slope, np.nan)
        return slope, y_mean - slope * x_mean, count


@operation(settings=FitParameters, label="Fit", choice_predicates={"x": _shares_over})
def fit(
    dataset: Annotated[Dataset, _INPUT],
    params: FitParameters,
) -> Annotated[Dataset, DatasetOutput("fit", _FIT, label="Fit", carries="dataset", resolve=_fit_port)]:
    """Fit ``y`` as a line in ``x`` along a dimension, for each member of every other dimension."""
    source = dataset_port(dataset, selected=(params.y,), selected_coordinates=(params.x,))
    if failures := selected_variable_failures(_INPUT, source, params):
        raise OperationParametersInvalid(failures)
    port = _fit_port({"dataset": source}, params)
    if isinstance(port, tuple):
        raise OperationParametersInvalid(port)
    descriptor = dataset.descriptor
    dims = port.variables["slope"].dims
    target = (*dims, params.over)
    shape = tuple(descriptor.dimensions[dim] for dim in target)
    y, x = (
        np.broadcast_to(
            _along(np.asarray(dataset.data(name), dtype=np.float64), (descriptor.variables.get(name) or descriptor.coords[name]).dims, target),
            shape,
        )
        for name in (params.y, params.x)
    )
    slope, intercept, count = fit_line(y, x)
    return _result(dataset, port, {"slope": slope, "intercept": intercept, "count": count}, {})
