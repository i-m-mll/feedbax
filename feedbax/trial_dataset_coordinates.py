"""Publish scalar trial Task variables on the dimensions that index their samples."""

from collections.abc import Mapping

import numpy as np

from feedbax.contracts.rollout_dataset import trial_variable_fields, trial_variable_key
from feedbax.contracts.task_document import TaskDocument
from feedbax.dataset import Array, Variable
from feedbax.tasks.document import TaskInterface


def trial_variable_coordinates(
    interface: TaskInterface, values: Mapping[str, Array], *, dimension: str,
    leading: tuple[str, ...] = (), task: TaskDocument | None = None,
) -> dict[str, Variable]:
    """Use the values from the sampled Task, including stable IDs of listed Set members."""
    fields = trial_variable_fields(interface.variables, (*leading, dimension), task=task)
    listed = task.validation_set_choices() if task is not None else {}
    coordinates = {}
    for name, field in fields.items():
        array = np.asarray(values[name])
        if name in listed:
            array = np.asarray(listed[name])[array - 1]
        array = array.reshape((1,) * len(leading) + array.shape)
        coordinates[trial_variable_key(name)] = Variable.from_field(array, field, field.dims)
    return coordinates
