"""Analyze a saved Model through the common discrete transition."""

from __future__ import annotations

from collections.abc import Iterator
from math import prod
from operator import itemgetter
from typing import Annotated

import jax
import jax.numpy as jnp
import numpy as np
from pydantic import Field

from feedbax.analysis.eig import eig
from feedbax.analysis.induced_gain import stationary_gain, trajectory_gain
from feedbax.analysis.linear_dataset import (
    INPUT, LINEARIZATION, LINEARIZATION_AXES, ROOT_LINEARIZATION, STEP, TRAJECTORY_AXES, TRAJECTORY_LINEARIZATION,
    equilibrium_linearization_dataset, trajectory_linearization_dataset,
)
from feedbax.analysis.operation_inputs import SampledTask, verify_dataset
from feedbax.analysis.operations import DatasetCall, DatasetOutput, operation
from feedbax.builtins.dynamics_operations import FIXED_POINTS
from feedbax.compiler.model_signals import ResolvedSignalLeaf
from feedbax.contracts.base import StrictModel
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.expression_values import ValueBase
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.operation import (
    CoordinateValues, DatasetInputPort, DatasetPort, JaxOperation, ModelLiteralChoice, ModelPort, ObjectiveWhen, TaskPort,
)
from feedbax.contracts.retained_state import STATE_FIELD, state_component_indices
from feedbax.dataset import Dataset, Variable
from feedbax.execution.trial_execution import trial_model_key
from feedbax.execution.trial_resolution import PreparedTrialExecution
from feedbax.progress import track
from feedbax.linear import (
    Linearization, LinearNoise, LinearOutput, Trajectories, equilibrium_samples, linearize_equilibria,
    linearize_trajectories,
)
from feedbax.runtime.graph import Graph
from feedbax.tasks.document import PendingTrial


_CPU = JaxOperation(backend="cpu", floating_point_bits=64)
_LINEARIZATION_INPUT = DatasetInputPort(kind="dataset", label="Linearization", takes="one", **LINEARIZATION.model_dump())
_SPECTRUM_INPUT = _LINEARIZATION_INPUT.model_copy(update={
    "selectors": {"states": CoordinateValues(kind="coordinate_value", coordinate=STATE_FIELD)},
})
_ROOTS_INPUT = DatasetInputPort(
    kind="dataset",
    label="Fixed points", takes="one", **FIXED_POINTS.model_dump(),
)
_BATCH_AXES = tuple(axis for axis in LINEARIZATION_AXES if axis != "step")
_SPECTRUM = DatasetPort(
    schema_ids=("feedbax.analysis.spectrum.v1",),
    optional_dimensions=LINEARIZATION_AXES,
    variables={
        "eigenvalue_real": FieldDescriptor(dims=(*LINEARIZATION_AXES, "eigenvalue"), units="1", dtype="float", label="Eigenvalue real part"),
        "eigenvalue_imag": FieldDescriptor(dims=(*LINEARIZATION_AXES, "eigenvalue"), units="1", dtype="float", label="Eigenvalue imaginary part"),
        "spectral_radius": FieldDescriptor(dims=LINEARIZATION_AXES, units="1", dtype="float", label="Spectral radius"),
        "outside_count": FieldDescriptor(dims=LINEARIZATION_AXES, units="1", dtype="int", label="Eigenvalues outside the unit circle"),
    },
    coordinates={
        "step": STEP,
        "eigenvalue": FieldDescriptor(dims=("eigenvalue",), dtype="int", label="Eigenvalue"),
    },
)
_GAIN = DatasetPort(
    schema_ids=("feedbax.analysis.induced_gain.v1",),
    optional_dimensions=LINEARIZATION_AXES,
    variables={
        "gamma": FieldDescriptor(dims=_BATCH_AXES, dtype="float", label="Gain"),
        "worst_input": FieldDescriptor(dims=(*LINEARIZATION_AXES, "input"), dtype="float", label="Worst-case input"),
        "iterations": FieldDescriptor(dims=_BATCH_AXES, dtype="int", label="Iterations"),
        "residual": FieldDescriptor(dims=_BATCH_AXES, dtype="float", label="Relative residual"),
        "converged": FieldDescriptor(dims=_BATCH_AXES, dtype="bool", label="Converged"),
    },
    coordinates={"step": STEP, "input": INPUT},
)
_TRIAL_GAIN = _GAIN.for_dimensions(TRAJECTORY_AXES).model_copy(update={"optional_dimensions": ()})
_TRAJECTORY_TASK = TaskPort(
    kind="task",
    label="Task", objective=ObjectiveWhen(parameter="outputs", value="objective"), seed_parameter="seed",
)
_LINEARIZATION_MODEL = ModelPort(kind="model", label="Model", selectors={
    "inputs": "model_signals", "outputs": "model_signals", "openings": "model_wires",
})
_TRAJECTORY_MODEL = ModelPort(
    kind="model",
    label="Model", selectors={**_LINEARIZATION_MODEL.selectors, "hold": "model_signals"},
    literal_choices={"outputs": (ModelLiteralChoice(value="objective", label="Objective"),)},
)
_PEAK = DatasetPort(
    schema_ids=("feedbax.analysis.peak_gain.v1",),
    optional_dimensions=_BATCH_AXES,
    variables={
        "gamma": FieldDescriptor(dims=_BATCH_AXES, dtype="float", label="Gain"),
        "upper": FieldDescriptor(dims=_BATCH_AXES, dtype="float", label="Upper bound"),
        "frequency": FieldDescriptor(dims=_BATCH_AXES, units="rad/step", dtype="float", label="Peak frequency"),
        "worst_input": FieldDescriptor(dims=(*_BATCH_AXES, "input", "part"), dtype="float", label="Worst-case input phasor"),
        "spectral_radius": FieldDescriptor(dims=_BATCH_AXES, dtype="float", label="Spectral radius"),
        "iterations": FieldDescriptor(dims=_BATCH_AXES, dtype="int", label="Iterations"),
    },
    coordinates={
        "input": INPUT,
        "part": FieldDescriptor(dims=("part",), dtype="text", label="Complex part"),
    },
)


class _SignalParameters(StrictModel):
    inputs: tuple[ModelAddress, ...] = Field(min_length=1, description="Model signals to perturb.")
    openings: tuple[ModelAddress, ...] = Field(default=(), description="Model wires whose driving value is set to zero.")


class _TrialLinearizationParameters(_SignalParameters):
    outputs: tuple[LinearOutput, ...] = Field(min_length=1, description="Model signals or the Objective to observe.")
    noise: LinearNoise = Field(
        default="off", exclude_if=lambda value: value == "off", description="Whether to realise the Model's trial noise.",
    )
    hold: tuple[ModelAddress, ...] = Field(
        default=(), exclude_if=lambda value: not value, description="Model signals held at their realised value in the derivative.",
    )
    seed: int = Field(
        default=0, exclude_if=lambda value: value == 0, strict=True, ge=0, lt=2**32,
        description="Seed for the Task and Model trials.",
    )


class LinearizeParameters(_TrialLinearizationParameters):
    about: int | None = Field(default=None, strict=True, ge=0, description="Zero-based step to freeze. Omit for the entire trajectory.")


class LinearizeFixedPointsParameters(_SignalParameters):
    outputs: tuple[ModelAddress, ...] = Field(min_length=1, description="Model signals to observe.")


class SpectrumParameters(StrictModel):
    states: tuple[str, ...] = Field(default=(), description="Model state fields whose transition block is analyzed. Omit for all.")


class InducedGainParameters(StrictModel):
    tolerance: float = Field(default=1e-8, strict=True, gt=0., lt=1., description="Relative normal-operator residual.")
    max_iterations: int = Field(default=10_000, strict=True, ge=1)


class TrialGainParameters(_TrialLinearizationParameters, InducedGainParameters):
    pass


class PeakGainParameters(StrictModel):
    tolerance: float = Field(default=1e-8, strict=True, gt=0., lt=1., description="Relative width of the gain bracket.")
    max_iterations: int = Field(default=100, strict=True, ge=1)


def _trajectories(
    task: SampledTask[PreparedTrialExecution], params: _TrialLinearizationParameters, *, about: int | None = None,
) -> Trajectories:
    if isinstance(task.trials, PendingTrial):
        raise ValueError("Linearization needs materialized, model-independent Task members.")
    trials = (jax.tree.map(itemgetter(index), task.trials) for index in range(len(task.ids)))
    return linearize_trajectories(
        task.prepared, trials, map(trial_model_key, task.keys),
        inputs=params.inputs, outputs=params.outputs, openings=params.openings, about=about,
        noise=params.noise, hold=params.hold,
    )


def _accepted(task: SampledTask, members: range, results: Iterator) -> Iterator[Linearization]:
    for member, result in zip(members, results, strict=True):
        if isinstance(result, tuple):
            raise ValueError(f"Task member {task.ids[member]!r} was refused. {result[0].reason}")
        yield result


def _real_signal(leaf: ResolvedSignalLeaf) -> bool:
    return leaf.prototype_base == ValueBase.REAL


_LINEAR_SIGNALS = {"inputs": _real_signal, "outputs": _real_signal}
_TRAJECTORY_SIGNALS = {**_LINEAR_SIGNALS, "hold": _real_signal}


@operation(settings=LinearizeParameters, label="Linearize", numerical=_CPU, signal_predicates=_TRAJECTORY_SIGNALS)
def linearize(
    model: Annotated[Graph, _TRAJECTORY_MODEL],
    task: Annotated[SampledTask[PreparedTrialExecution], _TRAJECTORY_TASK],
    params: LinearizeParameters,
) -> Annotated[DatasetCall, DatasetOutput(
    "linearisation", TRAJECTORY_LINEARIZATION, label="Linearization", carries="task",
    member_dimension="member", model_state_dimension="state",
)]:
    """Linearize the Model along each Task member. The Objective output measures its quadratic loss change."""
    assert task.prepared.executable.graph is model
    trajectories = _trajectories(task, params, about=params.about)
    members = range(len(task.ids))
    return DatasetCall(trajectories.call(), lambda outputs, _: trajectory_linearization_dataset(
        tuple(_accepted(task, members, trajectories.results(outputs, members))),
    ))


@operation(settings=LinearizeFixedPointsParameters, label="Linearize at fixed points", numerical=_CPU, signal_predicates=_LINEAR_SIGNALS)
def linearize_fixed_points(
    model: Annotated[Graph, _LINEARIZATION_MODEL],
    task: Annotated[SampledTask[PreparedTrialExecution], TaskPort(kind="task", label="Task", seed_input="roots")],
    roots: Annotated[Dataset, _ROOTS_INPUT],
    params: LinearizeFixedPointsParameters,
) -> Annotated[Dataset, DatasetOutput(
    "linearisation", ROOT_LINEARIZATION, label="Linearization", carries="roots", model_state_dimension="state",
)]:
    """Linearize each candidate on the same noiseless map and inputs as Fixed points."""
    prepared = task.prepared
    assert prepared.executable.graph is model
    transition = roots.descriptor.attrs.get("transition")
    if type(transition) is not int:
        raise ValueError("Fixed points need their recorded transition.")
    graph, samples = equilibrium_samples(prepared, transition, task.ids, task.trials, task.keys)
    result = linearize_equilibria(
        prepared, graph, samples, transition, jnp.asarray(roots.data("fixed_points")), jnp.asarray(roots.data("finite")),
        tuple(roots.data(STATE_FIELD).tolist()), inputs=params.inputs, outputs=params.outputs, openings=params.openings,
    )
    return equilibrium_linearization_dataset(result)


def _product(port: DatasetPort, values, *, new_coordinates=None) -> Dataset:
    return Dataset.from_arrays(
        {name: Variable.from_field(np.asarray(values[name]), field, field.dims) for name, field in port.variables.items()},
        coords={
            name: Variable.from_field(coordinate, port.coordinates[name], port.coordinates[name].dims)
            for name, coordinate in (new_coordinates or {}).items()
        },
        schema_id=port.schema_ids[0],
    )


@operation(settings=SpectrumParameters, label="Spectrum", numerical=_CPU)
def spectrum(
    linearisation: Annotated[Dataset, _SPECTRUM_INPUT], params: SpectrumParameters,
) -> Annotated[Dataset, DatasetOutput("spectrum", _SPECTRUM, label="Spectrum", carries="linearisation")]:
    """Find the discrete transition's eigenvalues in order of decreasing modulus."""
    matrix = np.asarray(linearisation.data("A"))
    if not matrix.shape[-1] or matrix.shape[-2] != matrix.shape[-1]:
        raise ValueError("Spectrum requires a nonempty square state transition.")
    if not np.issubdtype(matrix.dtype, np.floating):
        raise ValueError("Spectrum requires real state transitions.")
    finite = np.isfinite(matrix).all(axis=(-2, -1))
    if params.states:
        indices = list(state_component_indices(linearisation.data(STATE_FIELD).tolist(), params.states))
        matrix = matrix[..., indices, :][..., indices]
    eigenvalues = np.asarray(eig(
        jnp.asarray(np.where(finite[..., None, None], matrix, 0), dtype=jnp.float64),
        compute_left_eigenvectors=False, compute_right_eigenvectors=False,
    ).vals)
    magnitude = np.abs(eigenvalues)
    order = np.argsort(-magnitude, axis=-1, stable=True)
    eigenvalues = np.take_along_axis(eigenvalues, order, axis=-1)
    return _product(_SPECTRUM.for_dimensions(linearisation.descriptor.dimensions), {
        "eigenvalue_real": np.where(finite[..., None], eigenvalues.real, np.nan),
        "eigenvalue_imag": np.where(finite[..., None], eigenvalues.imag, np.nan),
        "spectral_radius": np.where(finite, magnitude.max(axis=-1), np.nan),
        "outside_count": (magnitude > 1).sum(axis=-1),
    }, new_coordinates={"eigenvalue": np.arange(1, matrix.shape[-1] + 1)})


def _gain_rows(data: Dataset):
    if verify_dataset(data, LINEARIZATION):
        raise ValueError("Gain requires one linearization.")
    has_steps = "step" in data.descriptor.dimensions
    matrices = tuple(np.asarray(data.data(name)) for name in ("A", "B", "C", "D"))
    if not has_steps:
        matrices = tuple(value[..., None, :, :] for value in matrices)
    a, b, *_ = matrices
    if not a.shape[-3] or not b.shape[-1] or a.shape[-2] != a.shape[-1]:
        raise ValueError("Gain requires a nonempty sequence, input channels, and a square state transition.")
    if any(not np.issubdtype(matrix.dtype, np.floating) for matrix in matrices):
        raise ValueError("Gain requires real linearization matrices.")
    shape = a.shape[:-3]
    rows = (
        tuple(matrix[index].astype(np.float64, copy=False) for matrix in matrices) for index in np.ndindex(shape)
    )
    return shape, rows


def _stack_gain(shape, records):
    return {
        field: np.asarray([values[field] for values in records]).reshape((*shape, *np.shape(value)))
        for field, value in records[0].items()
    }


def _induced_record(matrices, params: InducedGainParameters, *, has_steps: bool = True):
    if all(np.isfinite(matrix).all() for matrix in matrices):
        gain = trajectory_gain(*matrices, rtol=params.tolerance, max_iterations=params.max_iterations)
        gamma, input_, iterations, residual = gain.gamma, gain.worst_input, gain.iterations, gain.residual
        converged = iterations == 0 or residual <= params.tolerance
    else:
        gamma, input_, iterations, residual = np.nan, np.full(matrices[1].shape[::2], np.nan), 0, np.nan
        converged = False
    return {
        "gamma": gamma,
        "worst_input": input_ if has_steps else input_[0],
        "iterations": iterations,
        "residual": residual,
        "converged": converged,
    }


@operation(settings=InducedGainParameters, label="Induced gain", numerical=_CPU)
def induced_gain(
    linearisation: Annotated[Dataset, _LINEARIZATION_INPUT], params: InducedGainParameters,
) -> Annotated[Dataset, DatasetOutput("gain", _GAIN, label="Induced gain", carries="linearisation")]:
    """Find the input that maximizes output energy over the selected trial steps from zero initial state."""
    shape, rows = _gain_rows(linearisation)
    has_steps = "step" in linearisation.descriptor.dimensions
    records = [_induced_record(matrices, params, has_steps=has_steps) for matrices in track(rows, prod(shape))]
    return _product(_GAIN.for_dimensions(linearisation.descriptor.dimensions), _stack_gain(shape, records))


def _trial_gain_record(result: Linearization, params: InducedGainParameters):
    return _induced_record(result.trajectory_matrices(), params)


@operation(
    settings=TrialGainParameters, label="Induced gain of trials", numerical=_CPU,
    signal_predicates=_TRAJECTORY_SIGNALS,
)
def trial_gain(
    model: Annotated[Graph, _TRAJECTORY_MODEL],
    task: Annotated[SampledTask[PreparedTrialExecution], _TRAJECTORY_TASK],
    params: TrialGainParameters,
) -> Annotated[DatasetCall, DatasetOutput(
    "gain", _TRIAL_GAIN, label="Induced gain", carries="task", member_dimension="member",
)]:
    """Find the induced gain on each Task member as its block of members finishes, without keeping its matrices."""
    assert task.prepared.executable.graph is model
    records: dict[int, dict] = {}
    coordinates: dict[str, np.ndarray] = {}

    def receive(members: range, results: Iterator) -> None:
        for member, result in zip(members, _accepted(task, members, results), strict=True):
            coordinates.setdefault("step", np.asarray(result.steps))
            coordinates.setdefault("input", np.asarray(result.input_coordinates, dtype=str))
            records[member] = _trial_gain_record(result, params)

    def finish(_outputs, _reductions) -> Dataset:
        ordered = [records[member] for member in range(len(task.ids))]
        return _product(_TRIAL_GAIN, _stack_gain((len(task.ids),), ordered), new_coordinates=coordinates)

    return DatasetCall(_trajectories(task, params).call(stream=receive), finish)


@operation(settings=PeakGainParameters, label="Peak gain", numerical=_CPU)
def peak_gain(
    linearisation: Annotated[Dataset, _LINEARIZATION_INPUT], params: PeakGainParameters,
) -> Annotated[Dataset, DatasetOutput("gain", _PEAK, label="Peak gain", carries="linearisation")]:
    """Find the gain and input phasor at the peak frequency of a frozen or time-invariant Model."""
    shape, rows = _gain_rows(linearisation)
    records = []
    for matrices in track(rows, prod(shape)):
        if not all(np.isfinite(matrix).all() for matrix in matrices):
            records.append({
                "gamma": np.nan, "upper": np.nan, "frequency": np.nan,
                "worst_input": np.full((matrices[1].shape[-1], 2), np.nan), "spectral_radius": np.nan, "iterations": 0,
            })
            continue
        varying = np.logical_or.reduce([np.any(matrix != matrix[0], axis=(1, 2)) for matrix in matrices])
        if (steps := np.flatnonzero(varying)).size:
            step = np.asarray(linearisation.data("step"))[steps[0]]
            raise ValueError(f"Peak gain requires a time-invariant linearization. The matrices first differ at step {step}.")
        gain = stationary_gain(
            *(matrix[0] for matrix in matrices), rtol=params.tolerance, max_iterations=params.max_iterations,
        )
        records.append({
            "gamma": gain.gamma,
            "upper": gain.upper,
            "frequency": gain.frequency,
            "worst_input": np.column_stack((gain.worst_input.real, gain.worst_input.imag)),
            "spectral_radius": gain.spectral_radius,
            "iterations": gain.iterations,
        })
    return _product(
        _PEAK.for_dimensions(linearisation.descriptor.dimensions), _stack_gain(shape, records),
        new_coordinates={"part": np.asarray(("real", "imaginary"))},
    )
