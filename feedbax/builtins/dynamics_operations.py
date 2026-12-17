"""Analyze retained activity and the exact step dynamics of a saved Model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from pydantic import BaseModel, Field

from feedbax.analysis.fp_finder import FixedPointFinder, fp_adam_optimizer
from feedbax.analysis.operation_inputs import OperationParametersInvalid, SampledTask, dataset_port
from feedbax.analysis.operations import DatasetCall, DatasetOutput, operation
from feedbax.contracts.base import StrictModel, ValidationFailure
from feedbax.contracts.dataset import FieldDescriptor, REPLICATE_DIM, replica_coordinate
from feedbax.contracts.operation import DatasetInputPort, DatasetPort, JaxOperation, ModelPort, TaskPort, carried_coordinates
from feedbax.contracts.retained_state import STATE_FIELD, state_component_indices, state_field_descriptor
from feedbax.contracts.rollout import STATES_SCHEMA
from feedbax.contracts.rollout_dataset import rollout_coordinates
from feedbax.contracts.semantic_values import model_state_key_parts
from feedbax.dataset import Dataset, Variable
from feedbax.execution.trial_resolution import PreparedTrialExecution
from feedbax.pca import PCACentering, PCANormalization, fit_pca_samples
from feedbax.linear import equilibrium_samples
from feedbax.mapped_call import Along, MappedCall
from feedbax.runtime.graph import Graph
from feedbax.runtime.raw_state import flatten_step_state, step_state_components


_CPU = JaxOperation(backend="cpu", floating_point_bits=32)
CONDITION = "condition"
_ROLLOUT_AXES = ("checkpoint", "update", "condition", "trial", "state_time")
_PCA_INPUT = DatasetInputPort(
    kind="dataset",
    label="States", schema_ids=(STATES_SCHEMA,), takes="one", selected_variables={"state": FieldDescriptor(dims=())},
)
_PCA = DatasetPort(
    schema_ids=("feedbax.analysis.hidden_state_pca.v1",),
    optional_dimensions=("replicate", "checkpoint", "update"),
    variables={
        "basis": FieldDescriptor(dims=("component", "hidden_unit"), units="1", dtype="float", label="Basis"),
        "mean": FieldDescriptor(dims=("hidden_unit",), units="1", dtype="float", label="Mean"),
        "scale": FieldDescriptor(dims=("hidden_unit",), units="1", dtype="float", label="Scale"),
        "explained_variance": FieldDescriptor(dims=("component",), units="1", dtype="float", label="Explained variance"),
        "explained_variance_ratio": FieldDescriptor(dims=("component",), units="1", dtype="float", label="Explained variance ratio"),
        "scores": FieldDescriptor(dims=(*_ROLLOUT_AXES, "component"), units="1", dtype="float", label="Scores"),
    },
    coordinates={
        name: field
        for name, field in rollout_coordinates(None).items()
        if name in ("condition", "trial", "state_time")
    } | {
        "replicate": replica_coordinate(),
        **{axis: rollout_coordinates(axis)[axis] for axis in ("checkpoint", "update")},
        "component": FieldDescriptor(dims=("component",), dtype="int", label="Component"),
        "hidden_unit": FieldDescriptor(dims=("hidden_unit",), label="Hidden unit"),
    },
)
FIXED_POINTS = DatasetPort(
    schema_ids=("feedbax.analysis.fixed_points.v1",),
    variables={
        "fixed_points": FieldDescriptor(dims=("condition", "candidate", "state_component"), dtype="float", label="Candidate state"),
        "residual": FieldDescriptor(dims=("condition", "candidate"), dtype="float", label="Mean-square step residual"),
        "finite": FieldDescriptor(dims=("condition", "candidate"), dtype="bool", label="Finite"),
        "accepted": FieldDescriptor(dims=("condition", "candidate"), dtype="bool", label="Accepted"),
        "accepted_count": FieldDescriptor(dims=("condition",), units="1", dtype="int", label="Accepted count"),
    },
    coordinates={
        "condition": FieldDescriptor(dims=("condition",), dtype="text", label="Condition"),
        "candidate": FieldDescriptor(dims=("candidate",), dtype="int", label="Candidate"),
        "state_component": FieldDescriptor(dims=("state_component",), dtype="int", label="Component"),
        STATE_FIELD: state_field_descriptor("state_component"),
    },
)


class HiddenStatePCAParameters(StrictModel):
    state: str = Field(min_length=1, description="Address of the vector state field retained by Evaluate.")
    n_components: int = Field(default=3, ge=1, description="Number of principal components to retain.")
    centering: PCACentering = "mean"
    normalization: PCANormalization = "none"


def _pca_state_problem(name: str, field: FieldDescriptor | None) -> str | None:
    if field is not None and model_state_key_parts(name) and field.units == "1" and field.dtype in (None, "float"):
        dims = tuple(dim for dim in field.dims if dim != REPLICATE_DIM)
        samples = tuple(axis for axis in _ROLLOUT_AXES if axis in dims)
        if samples[-1:] == ("state_time",) and dims[:-1] == samples:
            return None
    return "Choose a dimensionless vector Model state over recorded trial time."


def _pca_port(
    inputs: Mapping[str, DatasetPort], params: BaseModel,
) -> DatasetPort | tuple[ValidationFailure, ...]:
    assert isinstance(params, HiddenStatePCAParameters)
    source = inputs["states"]
    field = source.variables.get(params.state)
    if (problem := _pca_state_problem(params.state, field)) is not None:
        return (ValidationFailure(("state",), problem, "value_error"),)
    assert field is not None
    *axes, unit = field.dims
    coordinate = source.coordinates.get(unit)
    if coordinate is None or coordinate.dims != (unit,) or coordinate.dtype is None:
        return (ValidationFailure(("state",), "Choose a state with a typed unit coordinate.", "value_error"),)
    return _PCA.for_dimensions(axes).model_copy(update={
        "coordinates": carried_coordinates(source.coordinates, axes) | {
            "component": _PCA.coordinates["component"],
            "hidden_unit": coordinate.model_copy(update={"dims": ("hidden_unit",), "label": coordinate.label or "Hidden unit"}),
        },
        "singleton_dimensions": tuple(dim for dim in source.singleton_dimensions if dim in axes),
        "element_sizes": {dim: size for dim, size in source.element_sizes.items() if dim in axes} | (
            {"hidden_unit": size} if (size := source.element_sizes.get(unit)) is not None else {}
        ) | {"component": params.n_components},
    })


@operation(
    settings=HiddenStatePCAParameters, label="Hidden-state PCA", numerical=_CPU,
    variable_refusals={"state": _pca_state_problem},
)
def hidden_state_pca(
    states: Annotated[Dataset, _PCA_INPUT],
    params: HiddenStatePCAParameters,
) -> Annotated[Dataset, DatasetOutput(
    "pca", _PCA, label="Hidden-state PCA", carries="states", resolve=_pca_port, resolved_dtypes=frozenset({"hidden_unit"}),
)]:
    """Fit one basis on a saved rollout and project every retained trial into the same axes."""
    field = states.descriptor.variables.get(params.state)
    source = dataset_port(states, selected=(params.state,))
    port = _pca_port({"states": source}, params)
    if isinstance(port, tuple):
        raise OperationParametersInvalid(port)
    assert field is not None
    unit = field.dims[-1]
    values = jnp.asarray(states.data(params.state))
    fitted = fit_pca_samples(
        values.reshape((-1, values.shape[-1])),
        n_components=params.n_components,
        centering=params.centering,
        normalization=params.normalization,
    )
    arrays = {
        "basis": fitted.basis,
        "mean": fitted.mean,
        "scale": fitted.scale,
        "explained_variance": fitted.explained_variance,
        "explained_variance_ratio": fitted.explained_variance_ratio,
        "scores": fitted.transform(values),
    }
    coordinates = {
        name: Variable.from_field(states.data(name), coordinate, coordinate.dims)
        for name, coordinate in port.coordinates.items() if name not in ("component", "hidden_unit")
    }
    coordinates["component"] = Variable.from_field(
        np.arange(1, params.n_components + 1), port.coordinates["component"], ("component",),
    )
    coordinates["hidden_unit"] = Variable.from_field(states.data(unit), port.coordinates["hidden_unit"], ("hidden_unit",))
    return Dataset.from_arrays(
        {name: Variable.from_field(arrays[name], out, out.dims) for name, out in port.variables.items()},
        coords=coordinates,
        attrs={"source_state": params.state, "sample_count": fitted.sample_count},
        schema_id=port.schema_ids[0],
    )


class FixedPointParameters(StrictModel):
    transition: int = Field(default=0, ge=0, description="Zero-based Task transition whose inputs are held fixed.")
    seed: int = Field(default=0, ge=0, lt=2**32, description="Random seed for the Task conditions.")
    max_updates: int = Field(default=1000, ge=1, le=10_000, description="Maximum optimizer updates per condition.")
    loss_tolerance: float = Field(default=1e-6, gt=0, allow_inf_nan=False, description="Maximum mean-square step residual.")
    held_states: tuple[str, ...] = Field(default=(), description="Model state fields held at their candidate values.")
    merge_tolerance: float = Field(default=0.025, ge=0, allow_inf_nan=False, description="Distance for merging duplicate roots.")


@operation(settings=FixedPointParameters, label="Fixed points", numerical=JaxOperation(backend="cpu", floating_point_bits=64))
def fixed_points(
    model: Annotated[Graph, ModelPort(kind="model", label="Model", selectors={"held_states": "model_states"})],
    task: Annotated[SampledTask[PreparedTrialExecution], TaskPort(kind="task", label="Task", seed_parameter="seed")],
    params: FixedPointParameters,
) -> Annotated[DatasetCall, DatasetOutput(
    "roots", FIXED_POINTS, label="Fixed points", carries="task",
    member_dimension="condition", model_state_dimension="state_component",
)]:
    """Find equilibria of the noiseless Model Step with Task inputs held at one transition, as one mapped call over
    the conditions."""
    prepared = task.prepared
    assert prepared.executable.graph is model
    graph, samples = equilibrium_samples(prepared, params.transition, task.ids, task.trials, task.keys)
    authored = prepared.executable.resolved.graph
    layout, capture, _, _ = flatten_step_state(graph, authored, samples[0].state, samples[0].carry)
    candidates = jnp.stack([capture(sample.state, sample.carry) for sample in samples])
    if not candidates.shape[-1]:
        raise ValueError("Fixed points require a nonempty floating-point Model Step state.")
    components = step_state_components(layout)
    free = state_component_indices(components, params.held_states, excluding=True)
    if not free:
        raise ValueError("At least one Model state must be free.")
    free_coordinates = np.asarray(free) if params.held_states else None
    dynamic, static = eqx.partition(graph, eqx.is_array)

    def solve(element):
        graph = eqx.combine(element["graph"], static)
        state, carry, inputs, key = element["condition"]
        _, capture, restore, _ = flatten_step_state(graph, authored, state, carry)

        def advance(vector):
            current, recurrent = restore(state, carry, vector)
            _, after, recurrent = graph.step(inputs, current, recurrent, key=key, t=params.transition)
            return capture(after, recurrent)

        fit = FixedPointFinder(fp_adam_optimizer(), enable_log=False).find_and_filter(
            advance, element["candidates"], n_batches=params.max_updates,
            loss_tol=jnp.asarray(params.loss_tolerance, dtype=candidates.dtype),
            unique_tol=params.merge_tolerance, key=key,
            free_coordinates=None if free_coordinates is None else jnp.asarray(free_coordinates),
        )
        return {"points": fit.fps, "losses": fit.losses, "accepted": fit.masks["meets_all_criteria"]}

    conditions = jax.tree.map(
        lambda *values: Along(jnp.stack(values), (CONDITION,)),
        *((sample.state, sample.carry, sample.inputs, sample.key) for sample in samples),
    )
    call = MappedCall(
        fn=solve, inputs={"graph": dynamic, "condition": conditions, "candidates": candidates},
        dimensions=(CONDITION,), blocking=(CONDITION,),
    )
    return DatasetCall(call, lambda outputs, _: _fixed_point_dataset(outputs, len(samples), components, params))


def _fixed_point_dataset(outputs, count: int, components, params: FixedPointParameters) -> Dataset:
    points, losses, accepted = (jnp.asarray(outputs[name]) for name in ("points", "losses", "accepted"))
    finite = jnp.isfinite(losses) & jnp.all(jnp.isfinite(points), axis=-1)
    arrays = {
        "fixed_points": jnp.where(finite[..., None], points, 0),
        "residual": jnp.where(finite, losses, 0),
        "finite": finite,
        "accepted": accepted,
        "accepted_count": jnp.sum(accepted, axis=-1),
    }
    return Dataset.from_arrays(
        {name: Variable.from_field(arrays[name], out, out.dims) for name, out in FIXED_POINTS.variables.items()},
        coords={
            "candidate": Variable.from_field(np.arange(count), FIXED_POINTS.coordinates["candidate"], ("candidate",)),
            "state_component": Variable.from_field(
                np.arange(len(components)), FIXED_POINTS.coordinates["state_component"], ("state_component",),
            ),
            STATE_FIELD: Variable.from_field(
                np.asarray(components, dtype=str), FIXED_POINTS.coordinates[STATE_FIELD], ("state_component",),
            ),
        },
        attrs={"transition": params.transition, "state_kind": "model_and_delay"},
        schema_id=FIXED_POINTS.schema_ids[0],
    )
