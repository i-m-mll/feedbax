"""Dataset representation of the linearized transition and its nominal samples."""

from dataclasses import asdict
from typing import TYPE_CHECKING

import numpy as np

from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.operation import DatasetPort
from feedbax.dataset import Dataset, Variable

if TYPE_CHECKING:
    from feedbax.linear import Linearization


LINEARIZATION = DatasetPort(
    schema_ids=("feedbax.analysis.linearization.v1",),
    variables={
        "A": FieldDescriptor(dims=("step", "next_state", "state"), label="State transition"),
        "B": FieldDescriptor(dims=("step", "next_state", "input"), label="State response to input"),
        "C": FieldDescriptor(dims=("step", "output", "state"), label="Output response to state"),
        "D": FieldDescriptor(dims=("step", "output", "input"), label="Direct feedthrough"),
        "nominal_state": FieldDescriptor(dims=("step", "state"), label="Nominal state"),
        "nominal_output": FieldDescriptor(dims=("step", "output"), label="Nominal output"),
        "stationary": FieldDescriptor(dims=(), label="Time invariant"),
    },
    coordinates={"step": FieldDescriptor(dims=("step",), label="Step")},
)


def linearization_dataset(result: Linearization, *, inputs: list[str], outputs: list[str]) -> Dataset:
    """State and output use the transition's pre-step and within-step conventions."""
    values = {
        name: np.broadcast_to(matrix, (len(result.steps), *matrix.shape[-2:]))
        for name, matrix in zip(("A", "B", "C", "D"), (result.A, result.B, result.C, result.D), strict=True)
    }
    values.update(
        nominal_state=np.asarray(result.states),
        nominal_output=np.asarray(result.outputs),
        stationary=np.asarray(all(matrix.ndim == 2 for matrix in (result.A, result.B, result.C, result.D))),
    )
    step = LINEARIZATION.coordinates["step"]
    return Dataset.from_arrays(
        {name: Variable.from_field(values[name], field, field.dims) for name, field in LINEARIZATION.variables.items()},
        coords={"step": Variable.from_field(np.asarray(result.steps), step, step.dims)},
        attrs={
            "step_seconds": result.dt,
            "state_layout": [{**asdict(slot), "shape": list(slot.shape)} for slot in result.layout],
            "inputs": inputs,
            "outputs": outputs,
        },
        schema_id=LINEARIZATION.schema_ids[0],
    )
