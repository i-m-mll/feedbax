"""Dataset representation of the linearized transition and its nominal samples."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.operation import DatasetPort
from feedbax.contracts.retained_state import STATE_FIELD, state_field_descriptor
from feedbax.dataset import Dataset, Variable
from feedbax.runtime.raw_state import step_state_components

if TYPE_CHECKING:
    from feedbax.linear import Linearization


ROOT_AXES = ("condition", "candidate")
TRAJECTORY_AXES = ("member", "step")
LINEARIZATION_AXES = ROOT_AXES + TRAJECTORY_AXES
_MATRICES = {
    "A": FieldDescriptor(dims=("next_state", "state"), dtype="float", label="State transition"),
    "B": FieldDescriptor(dims=("next_state", "input"), dtype="float", label="State response to input"),
    "C": FieldDescriptor(dims=("output", "state"), dtype="float", label="Output response to state"),
    "D": FieldDescriptor(dims=("output", "input"), dtype="float", label="Direct feedthrough"),
    "nominal_state": FieldDescriptor(dims=("state",), dtype="float", label="Nominal state"),
    "nominal_output": FieldDescriptor(dims=("output",), dtype="float", label="Nominal output"),
}
STEP = FieldDescriptor(dims=("step",), dtype="int", label="Step")
INPUT = FieldDescriptor(dims=("input",), dtype="text", label="Input signal")
_OUTPUT = FieldDescriptor(dims=("output",), dtype="text", label="Output signal")


def _port(axes: tuple[str, ...], *, optional: bool = False) -> DatasetPort:
    return DatasetPort(
        schema_ids=("feedbax.analysis.linearization.v1",),
        optional_dimensions=axes if optional else (),
        variables={key: field.model_copy(update={"dims": (*axes, *field.dims)}) for key, field in _MATRICES.items()},
        coordinates={"input": INPUT, "output": _OUTPUT, STATE_FIELD: state_field_descriptor("state")} | ({"step": STEP} if "step" in axes else {}),
    )


LINEARIZATION = _port(LINEARIZATION_AXES, optional=True)
TRAJECTORY_LINEARIZATION = _port(TRAJECTORY_AXES)
ROOT_LINEARIZATION = _port(ROOT_AXES)


def _dataset(result: Linearization, port: DatasetPort, values, coordinates) -> Dataset:
    coords = {
        "input": Variable.from_field(np.asarray(result.input_coordinates, dtype=str), INPUT, ("input",)),
        "output": Variable.from_field(np.asarray(result.output_coordinates, dtype=str), _OUTPUT, ("output",)),
        STATE_FIELD: Variable.from_field(
            np.asarray(step_state_components(result.layout), dtype=str), state_field_descriptor("state"), ("state",),
        ),
        **coordinates,
    }
    return Dataset.from_arrays(
        {name: Variable.from_field(values[name], field, field.dims) for name, field in port.variables.items()},
        coords=coords,
        attrs={"step_seconds": result.dt},
        schema_id=port.schema_ids[0],
    )


def _arrays(result: Linearization, *, trajectory: bool):
    matrices = result.trajectory_matrices() if trajectory else (result.A, result.B, result.C, result.D)
    return dict(zip(("A", "B", "C", "D", "nominal_state", "nominal_output"),
                    (*matrices, result.states, result.outputs), strict=True))


def trajectory_linearization_dataset(results: Sequence[Linearization]) -> Dataset:
    first = results[0]
    if any(
        (item.steps, item.input_coordinates, item.output_coordinates, item.layout)
        != (first.steps, first.input_coordinates, first.output_coordinates, first.layout)
        for item in results[1:]
    ):
        raise ValueError("Task members have different linearization layouts.")
    rows = [_arrays(result, trajectory=True) for result in results]
    return _dataset(first, TRAJECTORY_LINEARIZATION, {
        name: np.stack([row[name] for row in rows]) for name in _MATRICES
    }, {"step": Variable.from_field(np.asarray(first.steps), STEP, ("step",))})


def equilibrium_linearization_dataset(result: Linearization) -> Dataset:
    return _dataset(result, ROOT_LINEARIZATION, _arrays(result, trajectory=False), {})


def linearization_dataset(result: Linearization) -> Dataset:
    """Write an individual trajectory on its transition steps."""
    return _dataset(result, _port(("step",)), _arrays(result, trajectory=True), {
        "step": Variable.from_field(np.asarray(result.steps), STEP, ("step",)),
    })
