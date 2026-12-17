"""Built-in operations over saved reaching evaluations."""

from __future__ import annotations

from typing import Annotated

import numpy as np
from pydantic import Field

from feedbax.analysis.aligned import project_onto_direction
from feedbax.analysis.operations import DatasetOutput, operation
from feedbax.contracts.base import StrictModel
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.analysis.operation_inputs import verify_dataset
from feedbax.contracts.operation import DatasetInputPort, DatasetPort, carried_coordinates
from feedbax.dataset import Dataset, Variable
from feedbax.contracts.rollout import STATES_SCHEMA
from feedbax.contracts.rollout_dataset import rollout_coordinates


_MEMBER_AXES = ("checkpoint", "condition", "trial")
_STATE_AXES = (*_MEMBER_AXES, "state_time")
_OPTIONAL_AXES = ("checkpoint",)
_REACH_FRAME = "reach-aligned"
_VELOCITY_SCHEMA = "feedbax.analysis.aligned_velocity.v1"
_SPEED_SCHEMA = "feedbax.analysis.trial_speed.v1"
_VELOCITY_FIELDS = ("parallel_velocity", "lateral_velocity")


_ROLLOUT_COORDS = rollout_coordinates("checkpoint")
_STATE_COORDS = {name: _ROLLOUT_COORDS[name] for name in (*_MEMBER_AXES, "state_time")}
_RECORDED_VELOCITY = FieldDescriptor(dims=(*_STATE_AXES, "xy"), dtype="float", units="m/s", frame="world")
_STATES = DatasetInputPort(
    kind="dataset",
    label="States",
    schema_ids=(STATES_SCHEMA,),
    optional_dimensions=_OPTIONAL_AXES,
    selected_variables={
        "position": FieldDescriptor(dims=(*_STATE_AXES, "xy"), dtype="float", units="m", frame="world"),
        "velocity": _RECORDED_VELOCITY,
        "target": FieldDescriptor(dims=(*_MEMBER_AXES, "transition", "xy"), dtype="float", units="m", frame="world"),
    },
    coordinates={
        **_STATE_COORDS,
        "transition_start": _ROLLOUT_COORDS["transition_start"],
        "transition_end": _ROLLOUT_COORDS["transition_end"],
    },
)
_VELOCITY = DatasetPort(
    schema_ids=(_VELOCITY_SCHEMA,),
    optional_dimensions=_OPTIONAL_AXES,
    variables={
        name: FieldDescriptor(
            dims=_STATE_AXES, dtype="float", units="m/s", frame=_REACH_FRAME, label=name.replace("_", " ").capitalize(),
        )
        for name in _VELOCITY_FIELDS
    },
    coordinates=_STATE_COORDS,
)
_SPEED_STATES = DatasetInputPort(
    kind="dataset",
    label="States",
    schema_ids=_STATES.schema_ids,
    optional_dimensions=_OPTIONAL_AXES,
    selected_variables={"velocity": _RECORDED_VELOCITY},
    coordinates=_STATE_COORDS,
)
_SPEED = DatasetPort(
    schema_ids=(_SPEED_SCHEMA,),
    optional_dimensions=_OPTIONAL_AXES,
    variables={"speed": FieldDescriptor(dims=_STATE_AXES, dtype="float", units="m/s", frame="world", label="Speed")},
    coordinates=_STATE_COORDS,
)


class AlignedVelocityParameters(StrictModel):
    position: str = Field(
        strict=True, min_length=1,
        description="Retained reset-inclusive world position variable.",
        json_schema_extra={"feedbax": {"static": True}},
    )
    velocity: str = Field(
        strict=True, min_length=1,
        description="Retained reset-inclusive world velocity variable.",
        json_schema_extra={"feedbax": {"static": True}},
    )
    target: str = Field(
        strict=True, min_length=1,
        description="World target variable on the transition axis.",
        json_schema_extra={"feedbax": {"static": True}},
    )
    target_transition: int = Field(
        default=-1, strict=True, ge=-1,
        description="Reference target transition, zero-based. Use -1 for the final target.",
        json_schema_extra={"feedbax": {"static": True}},
    )


class TrialSpeedParameters(StrictModel):
    velocity: str = Field(
        strict=True, min_length=1,
        description="Retained reset-inclusive world velocity variable.",
        json_schema_extra={"feedbax": {"static": True}},
    )


def _product(port: DatasetPort, source: Dataset, stacking: tuple[str, ...], arrays) -> Dataset:
    """The declared variables after the source's stacking dimensions, with every source coordinate they span."""
    descriptor = source.descriptor
    port = port.for_dimensions(descriptor.dimensions)
    dims = {*stacking, *(dim for field in port.variables.values() for dim in field.dims)}
    coords = {
        name: Variable.from_field(source.data(name), field, field.dims)
        for name, field in carried_coordinates(descriptor.coords, dims).items()
    }
    return Dataset.from_arrays(
        {
            name: Variable.from_field(arrays[name], field, (*stacking, *field.dims))
            for name, field in port.variables.items()
        },
        coords=coords,
        schema_id=port.schema_ids[0],
    )


@operation(settings=AlignedVelocityParameters, label="Aligned velocity")
def aligned_velocity(
    states: Annotated[Dataset, _STATES],
    params: AlignedVelocityParameters,
) -> Annotated[Dataset, DatasetOutput("velocity", _VELOCITY, label="Aligned velocity", carries="states")]:
    """Project world velocity along and across the direction from reset to the selected target."""
    stacking = verify_dataset(states, _STATES, params)
    if any(states.descriptor.coords[name].dims != (dim,) for name, dim in (
        ("state_time", "state_time"), ("transition_start", "transition"), ("transition_end", "transition"),
    )):
        raise ValueError("Stacked members must share their state and transition times.")
    state_time = np.asarray(states.data("state_time"))
    if (
        len(state_time) < 2
        or not np.isfinite(state_time).all()
        or not np.all(np.diff(state_time) > 0)
        or not np.array_equal(states.data("transition_start"), state_time[:-1])
        or not np.array_equal(states.data("transition_end"), state_time[1:])
    ):
        raise ValueError("Transition times must span successive reset-inclusive state samples.")
    if params.target_transition >= len(state_time) - 1:
        raise ValueError("target_transition is outside the retained transitions.")
    members = (slice(None),) * (
        len(stacking) + sum(dim in states.descriptor.dimensions for dim in _MEMBER_AXES)
    )
    reset = np.asarray(states.data(params.position, (*members, 0)))
    goal = np.asarray(states.data(params.target, (*members, params.target_transition)))
    velocity = np.asarray(states.data(params.velocity))
    if reset.shape[-1] != 2:
        raise ValueError("Reach alignment requires two world coordinates.")
    direction = goal - reset
    length = np.linalg.norm(direction, axis=-1)
    if not np.all(np.isfinite(length) & (length > 0)) or not np.isfinite(velocity).all():
        raise ValueError("Reach direction must have finite nonzero length and velocity must be finite.")
    projected = project_onto_direction(velocity, direction)
    return _product(
        _VELOCITY, states, stacking,
        {"parallel_velocity": projected[..., 0], "lateral_velocity": projected[..., 1]},
    )


@operation(settings=TrialSpeedParameters, label="Trial speed")
def trial_speed(
    states: Annotated[Dataset, _SPEED_STATES],
    params: TrialSpeedParameters,
) -> Annotated[Dataset, DatasetOutput("speed", _SPEED, label="Trial speed", carries="states")]:
    """Take the magnitude of each trial's recorded world velocity at each state sample."""
    stacking = verify_dataset(states, _SPEED_STATES, params)
    speed = np.linalg.norm(np.asarray(states.data(params.velocity)), axis=-1)
    if not np.isfinite(speed).all():
        raise ValueError("Trial speed requires finite velocity magnitudes.")
    return _product(_SPEED, states, stacking, {"speed": speed})
