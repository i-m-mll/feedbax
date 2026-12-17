"""Samples along time, from an event of each member, on a dimension of offsets."""

from collections.abc import Mapping
from typing import Annotated

import numpy as np
from pydantic import BaseModel, Field

from feedbax.analysis.operation_inputs import OperationParametersInvalid, dataset_port
from feedbax.analysis.operations import DatasetOutput, Resolved, operation
from feedbax.builtins.passed_variables import VARIABLES_DESCRIPTION, passed_variables
from feedbax.builtins.summary_operations import _along, _problem
from feedbax.contracts.base import StrictModel, ValidationFailure
from feedbax.contracts.dataset import FieldDescriptor, Name
from feedbax.contracts.operation import DatasetInputPort, DatasetPort, DependentDatasetSelector, ReadsAcross
from feedbax.dataset import Dataset, Variable

SCHEMA = "feedbax.analysis.window.v1"
_STATIC = {"feedbax": {"static": True}}


_INPUT = DatasetInputPort(
    kind="dataset",
    label="Dataset", schema_ids="any", reads_across=ReadsAcross(settings=("time",)),
    selectors={
        "time": "dimension",
        "event": DependentDatasetSelector(kind="by_setting", setting="time", selector="field"),
        "measured_in": DependentDatasetSelector(kind="by_setting", setting="time", selector="coordinate"),
    },
)


def _event_choice(time: str, field: FieldDescriptor) -> bool:
    return time not in field.dims and field.dtype in ("float", "int", None)


def _clock_choice(time: str, field: FieldDescriptor) -> bool:
    return time in field.dims and field.dtype in ("float", "int", None)


class WindowParameters(StrictModel):
    time: Name = Field(description="Dimension of the samples.", json_schema_extra=_STATIC)
    event: Name = Field(
        description="Variable or coordinate, without the time dimension, giving each member's event.",
        json_schema_extra=_STATIC,
    )
    measured_in: Name | None = Field(
        default=None, exclude_if=lambda value: value is None, json_schema_extra=_STATIC,
        description="Coordinate of the time dimension that the event is stated in. Absent, the event is a sample position.",
    )
    first: int = Field(
        default=0, strict=True, exclude_if=lambda value: value == 0, json_schema_extra=_STATIC,
        description="Offset in samples of the first sample from the event.",
    )
    samples: int = Field(strict=True, ge=1, description="Number of samples.", json_schema_extra=_STATIC)
    name: Name = Field(
        default="offset", exclude_if=lambda value: value == "offset", json_schema_extra=_STATIC,
        description="New dimension of offsets from the event.",
    )
    variables: tuple[Name, ...] | None = Field(
        default=None, exclude_if=lambda value: value is None, description=VARIABLES_DESCRIPTION, json_schema_extra=_STATIC,
    )


def _field(port: DatasetPort, name: str) -> FieldDescriptor | None:
    return port.variables.get(name) or port.coordinates.get(name)


def _numeric(field: FieldDescriptor) -> bool:
    return field.dtype in ("float", "int", None)


def event_dimensions(event: tuple[str, ...], clock: tuple[str, ...], time: str) -> tuple[str, ...]:
    """The dimensions along which each event is found: the event's own, and those of the clock that states its time."""
    return tuple(dict.fromkeys((*event, *(dim for dim in clock if dim != time))))


def window_port(inputs: Mapping[str, DatasetPort], parameters: BaseModel) -> DatasetPort | tuple[ValidationFailure, ...]:
    assert isinstance(parameters, WindowParameters)
    port, time, name = inputs["dataset"], parameters.time, parameters.name
    if time not in port.dimensions:
        return _problem("time", "Choose a dimension of the input.")
    if name in port.dimensions or name in port.variables or name in port.coordinates:
        return _problem("name", f"The input already has {name}.")
    event = _field(port, parameters.event)
    if event is None or time in event.dims or not _numeric(event):
        return _problem("event", "Choose a numeric variable or coordinate without the time dimension.")
    events = event.dims
    if parameters.measured_in is not None:
        measured = port.coordinates.get(parameters.measured_in)
        if measured is None or time not in measured.dims or not _numeric(measured):
            return _problem("measured_in", f"Choose a numeric coordinate along {time}.")
        events = event_dimensions(event.dims, measured.dims, time)
    passed = passed_variables(port.variables, parameters.variables)
    if isinstance(passed, tuple):
        return passed

    def moved(field: FieldDescriptor) -> FieldDescriptor:
        if time not in field.dims:
            return field
        added = tuple(dim for dim in events if dim not in field.dims)
        dims = (*added, *(name if dim == time else dim for dim in field.dims))
        return field.model_copy(update={"dims": dims, "inline_values": None})

    offsets = FieldDescriptor(
        dims=(name,), dtype="int", label="Offset",
        inline_values=tuple(range(parameters.first, parameters.first + parameters.samples)),
    )
    return port.model_copy(update={
        "schema_ids": (SCHEMA,),
        "variables": {variable: moved(field) for variable, field in passed.items()},
        "coordinates": {coordinate: moved(field) for coordinate, field in port.coordinates.items()} | {name: offsets},
        "singleton_dimensions": tuple(
            dim for dim in (*port.singleton_dimensions, *((name,) if parameters.samples == 1 else ())) if dim != time
        ),
        "element_sizes": {dim: size for dim, size in port.element_sizes.items() if dim != time} | {name: parameters.samples},
    })


def _positions(dataset: Dataset, params: WindowParameters) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    """The dimensions of the events, each event's sample position, and whether the event is a number."""
    descriptor = dataset.descriptor
    event_field = descriptor.variables.get(params.event) or descriptor.coords[params.event]
    event = np.asarray(dataset.data(params.event), dtype=np.float64)
    known = ~np.isnan(event)
    if params.measured_in is None:
        if (event[known] != np.rint(event[known])).any():
            raise OperationParametersInvalid(_problem("event", "Without measured_in, the event is a whole sample position."))
        return event_field.dims, np.where(known, event, 0).astype(np.intp), known
    clock = descriptor.coords[params.measured_in]
    frame = event_dimensions(event_field.dims, clock.dims, params.time)
    times = _along(np.asarray(dataset.data(params.measured_in), dtype=np.float64), clock.dims, (*frame, params.time))
    stated = _along(event, event_field.dims, frame)
    away = np.where(np.isnan(stated)[..., None], 0.0, np.abs(times - stated[..., None]))
    nearest = np.argmin(np.where(np.isnan(away), np.inf, away), axis=-1)
    distance = np.take_along_axis(away, nearest[..., None], axis=-1)[..., 0]
    steps = np.abs(np.diff(times, axis=-1))
    steps = steps[np.isfinite(steps) & (steps > 0)]
    known = np.broadcast_to(_along(known, event_field.dims, frame), nearest.shape)
    if steps.size and (known & (distance > steps.min() / 2)).any():
        raise OperationParametersInvalid(_problem(
            "event", f"Some events are more than half a step from a sample of {params.measured_in}.",
        ))
    return frame, nearest, known


def _gathered(
    values: np.ndarray, dims: tuple[str, ...], positions: tuple[tuple[str, ...], np.ndarray, np.ndarray],
    params: WindowParameters, setting: str,
) -> tuple[np.ndarray, tuple[str, ...]]:
    event_dims, at, known = positions
    others = tuple(dim for dim in dims if dim != params.time)
    frame = (*(dim for dim in event_dims if dim not in others), *others)
    indices = _along(at, event_dims, frame)[..., None] + params.first + np.arange(params.samples)
    inside = _along(known, event_dims, frame)[..., None] & (indices >= 0) & (indices < values.shape[dims.index(params.time)])
    moved = _along(values, dims, (*frame, params.time))
    gathered = np.take_along_axis(moved, np.clip(indices, 0, moved.shape[-1] - 1), axis=-1)
    if not inside.all():
        if gathered.dtype.kind != "f":
            raise OperationParametersInvalid(_problem(setting, "A window leaves the range of samples, and this field holds no NaN."))
        gathered = np.where(inside, gathered, np.nan)
    result_dims = (*(dim for dim in event_dims if dim not in others), *(params.name if dim == params.time else dim for dim in dims))
    current = (*frame, params.name)
    order = tuple(current.index(dim) for dim in result_dims)
    return gathered.transpose(order), result_dims


def _reads(params: BaseModel) -> Mapping[str, tuple[str, ...] | None]:
    assert isinstance(params, WindowParameters)
    return {"dataset": params.variables}


@operation(
    settings=WindowParameters, label="Window at an event", reads=_reads,
    choice_predicates={"event": _event_choice, "measured_in": _clock_choice},
)
def window_at_event(
    dataset: Annotated[Dataset, _INPUT],
    params: WindowParameters,
) -> Annotated[Dataset, DatasetOutput(
    "windowed", Resolved(SCHEMA), label="Windowed dataset", carries="dataset", resolve=window_port,
)]:
    """Each variable with the time dimension replaced by ``samples`` samples from ``first`` offset of each member's
    event, as offsets on the ``name`` dimension: NaN where a sample is outside the time dimension or the event is NaN,
    and coordinates of the time dimension gathered the same way."""
    descriptor = dataset.descriptor
    selected = tuple(descriptor.variables if params.variables is None else params.variables)
    port = window_port({"dataset": dataset_port(dataset, selected=selected, selected_coordinates=tuple(descriptor.coords))}, params)
    if isinstance(port, tuple):
        raise OperationParametersInvalid(port)
    positions = _positions(dataset, params)

    def placed(name: str, field: FieldDescriptor, setting: str) -> Variable:
        data = np.asarray(dataset.data(name))
        if params.time not in field.dims:
            return Variable.from_field(data, field, field.dims)
        gathered, dims = _gathered(data, field.dims, positions, params, setting)
        moved = port.variables.get(name) or port.coordinates[name]
        assert moved.dims == dims
        return Variable.from_field(gathered, moved, dims)

    variables = {name: placed(name, descriptor.variables[name], "variables") for name in port.variables}
    coordinates = {name: placed(name, field, "time") for name, field in descriptor.coords.items()}
    coordinates[params.name] = Variable.from_field(
        np.arange(params.first, params.first + params.samples), port.coordinates[params.name], (params.name,),
    )
    return Dataset.from_arrays(variables, coords=coordinates, attrs=descriptor.attrs, schema_id=SCHEMA)
