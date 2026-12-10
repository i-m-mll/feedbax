"""Builders shared by the tests of builtin operations."""

import numpy as np

from feedbax.builtins.operations import AlignedVelocityParameters
from feedbax.dataset import Dataset, Variable
from feedbax.persistence.canonical_evaluate import RAW_STATES_SCHEMA, state_key

POSITION = state_key("plant", "effector/position")


VELOCITY = state_key("plant", "effector/velocity")


TARGET = "/v1/task/output/reach_target"


PARAMETERS = AlignedVelocityParameters(position=POSITION, velocity=VELOCITY, target=TARGET)


def _states(*, changing_target=False, conditions=("control", "perturbed")):
    members = ("checkpoint", "condition", "trial")
    state_axes = (*members, "state_time", "xy")
    transition_axes = (*members, "transition", "xy")
    position = np.full((2, 2, 3, 3, 2), 0.5, dtype=np.float32)
    position[..., 1:, :] += 1.0
    velocities = np.arange(position.size, dtype=np.float32).reshape(position.shape) / 4
    directions = np.broadcast_to(np.array([[1, 0], [0, -1], [-1, 0]], np.float32), (2, 2, 3, 2))
    target = np.repeat((position[..., 0, :] + directions)[..., None, :], 2, axis=-2)
    if changing_target:
        target[..., 0, :] = position[..., 0, :]
    time = np.array([0, 0.01, 0.02], dtype=np.float64)
    dataset = Dataset.from_arrays(
        {
            POSITION: Variable(position, state_axes, units="m", frame="world"),
            VELOCITY: Variable(velocities, state_axes, units="m/s", frame="world"),
            TARGET: Variable(target, transition_axes, units="m", frame="world"),
        },
        coords={
            "checkpoint": Variable(np.array([10, 20]), ("checkpoint",)),
            "condition": Variable(np.array(conditions), ("condition",)),
            "trial": Variable(np.array(["alpha", "beta", "gamma"]), ("trial",)),
            "state_time": Variable(time, ("state_time",), units="s"),
            "transition_start": Variable(time[:-1], ("transition",), units="s"),
            "transition_end": Variable(time[1:], ("transition",), units="s"),
        },
        schema_id=RAW_STATES_SCHEMA,
    )
    parallel = np.einsum("...ti,...i->...t", velocities, directions)
    lateral = directions[..., 0, None] * velocities[..., 1] - directions[..., 1, None] * velocities[..., 0]
    return dataset, parallel, lateral
