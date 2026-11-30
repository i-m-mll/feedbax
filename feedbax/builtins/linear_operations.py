"""Analyze a saved Model through the common discrete transition."""

from __future__ import annotations

from typing import Annotated

import numpy as np
from pydantic import Field

from feedbax.analysis.induced_gain import stationary_gain, trajectory_gain
from feedbax.analysis.linear_dataset import LINEARIZATION, linearization_dataset
from feedbax.analysis.operation_inputs import verify_dataset
from feedbax.analysis.operations import DatasetOutput, operation
from feedbax.contracts.base import StrictModel
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.operation import DatasetInputPort, DatasetPort, JaxOperation, ModelPort, ObjectiveWhen, TaskPort
from feedbax.dataset import Dataset, Variable
from feedbax.execution.trial_resolution import PreparedTrialExecution
from feedbax.linear import LinearOutput, linearize as linearize_model
from feedbax.runtime.graph import Graph


_CPU = JaxOperation(backend="cpu", floating_point_bits=64)
_LINEARIZATION_INPUT = DatasetInputPort(label="Linearization", takes="one", **LINEARIZATION.model_dump())
_GAIN = DatasetPort(
    schema_ids=("feedbax.analysis.induced_gain.v1",),
    variables={
        "gamma": FieldDescriptor(dims=(), label="Gain"),
        "worst_input": FieldDescriptor(dims=("step", "input"), label="Worst-case input"),
        "iterations": FieldDescriptor(dims=(), label="Iterations"),
        "residual": FieldDescriptor(dims=(), label="Relative residual"),
        "converged": FieldDescriptor(dims=(), label="Converged"),
    },
    coordinates={name: LINEARIZATION.coordinates[name] for name in ("step", "input")},
)
_PEAK = DatasetPort(
    schema_ids=("feedbax.analysis.peak_gain.v1",),
    variables={
        "gamma": FieldDescriptor(dims=(), label="Gain"),
        "upper": FieldDescriptor(dims=(), label="Upper bound"),
        "frequency": FieldDescriptor(dims=(), units="rad/step", label="Peak frequency"),
        "worst_input": FieldDescriptor(dims=("input", "part"), label="Worst-case input phasor"),
        "spectral_radius": FieldDescriptor(dims=(), label="Spectral radius"),
        "iterations": FieldDescriptor(dims=(), label="Iterations"),
    },
    coordinates={
        "input": LINEARIZATION.coordinates["input"],
        "part": FieldDescriptor(dims=("part",), label="Complex part"),
    },
)


class LinearizeParameters(StrictModel):
    inputs: tuple[ModelAddress, ...] = Field(min_length=1, description="Model signals to perturb.")
    outputs: tuple[LinearOutput, ...] = Field(min_length=1, description="Model signals or the Objective to observe.")
    openings: tuple[ModelAddress, ...] = Field(default=(), description="Model wires whose driving value is set to zero.")
    about: int | None = Field(default=None, strict=True, ge=0, description="Zero-based step to freeze. Omit for the entire trajectory.")


class InducedGainParameters(StrictModel):
    tolerance: float = Field(default=1e-8, strict=True, gt=0., lt=1., description="Relative normal-operator residual.")
    max_iterations: int = Field(default=10_000, strict=True, ge=1)


class PeakGainParameters(StrictModel):
    tolerance: float = Field(default=1e-8, strict=True, gt=0., lt=1., description="Relative width of the gain bracket.")
    max_iterations: int = Field(default=100, strict=True, ge=1)


@operation(settings=LinearizeParameters, label="Linearize", numerical=_CPU)
def linearize(
    model: Annotated[Graph, ModelPort(label="Model")],
    task: Annotated[PreparedTrialExecution, TaskPort(label="Task", objective=ObjectiveWhen(parameter="outputs", value="objective"))],
    params: LinearizeParameters,
) -> Annotated[Dataset, DatasetOutput("linearisation", LINEARIZATION, label="Linearization")]:
    """Linearize the Model along a nominal trial. The Objective output measures its quadratic loss change."""
    assert task.executable.graph is model
    result = linearize_model(
        task, inputs=params.inputs, outputs=params.outputs, openings=params.openings, about=params.about,
    )
    if isinstance(result, tuple):
        raise ValueError(result[0].reason)
    return linearization_dataset(result)


def _matrices(data: Dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if verify_dataset(data, LINEARIZATION):
        raise ValueError("Gain requires one linearization.")
    a, b, c, d = (np.asarray(data.data(name)) for name in ("A", "B", "C", "D"))
    if not a.shape[0] or not b.shape[-1] or a.shape[1] != a.shape[2]:
        raise ValueError("Gain requires a nonempty sequence, input channels, and a square state transition.")
    if any(not np.issubdtype(matrix.dtype, np.floating) or not np.isfinite(matrix).all() for matrix in (a, b, c, d)):
        raise ValueError("Gain requires finite real linearization matrices.")
    return (
        a.astype(np.float64, copy=False), b.astype(np.float64, copy=False),
        c.astype(np.float64, copy=False), d.astype(np.float64, copy=False),
    )


def _product(port: DatasetPort, data: Dataset, values, *, part=()) -> Dataset:
    return Dataset.from_arrays(
        {
            name: Variable.from_field(np.asarray(values[name]), field, field.dims)
            for name, field in port.variables.items()
        },
        coords={
            name: Variable.from_field(np.asarray(part) if name == "part" else data.data(name), field, field.dims)
            for name, field in port.coordinates.items()
        },
        schema_id=port.schema_ids[0],
    )


@operation(settings=InducedGainParameters, label="Induced gain", numerical=_CPU)
def induced_gain(
    linearisation: Annotated[Dataset, _LINEARIZATION_INPUT], params: InducedGainParameters,
) -> Annotated[Dataset, DatasetOutput("gain", _GAIN, label="Induced gain")]:
    """Find the input that maximizes output energy over the selected trial steps from zero initial state."""
    gain = trajectory_gain(*_matrices(linearisation), rtol=params.tolerance, max_iterations=params.max_iterations)
    return _product(_GAIN, linearisation, {
        "gamma": gain.gamma,
        "worst_input": gain.worst_input,
        "iterations": gain.iterations,
        "residual": gain.residual,
        "converged": gain.residual <= params.tolerance,
    })


@operation(settings=PeakGainParameters, label="Peak gain", numerical=_CPU)
def peak_gain(
    linearisation: Annotated[Dataset, _LINEARIZATION_INPUT], params: PeakGainParameters,
) -> Annotated[Dataset, DatasetOutput("gain", _PEAK, label="Peak gain")]:
    """Find the gain and input phasor at the peak frequency of a frozen or time-invariant Model."""
    matrices = _matrices(linearisation)
    varying = np.logical_or.reduce([np.any(matrix != matrix[0], axis=(1, 2)) for matrix in matrices])
    if (steps := np.flatnonzero(varying)).size:
        step = np.asarray(linearisation.data("step"))[steps[0]]
        raise ValueError(f"Peak gain requires a time-invariant linearization. The matrices first differ at step {step}.")
    gain = stationary_gain(
        *(matrix[0] for matrix in matrices), rtol=params.tolerance, max_iterations=params.max_iterations,
    )
    return _product(_PEAK, linearisation, {
        "gamma": gain.gamma,
        "upper": gain.upper,
        "frequency": gain.frequency,
        "worst_input": np.column_stack((gain.worst_input.real, gain.worst_input.imag)),
        "spectral_radius": gain.spectral_radius,
        "iterations": gain.iterations,
    }, part=("real", "imaginary"))
