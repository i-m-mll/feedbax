"""Publish scalar trial Task variables on the dimensions that index their samples."""

from collections.abc import Mapping

import numpy as np

from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.rollout import trial_indices
from feedbax.contracts.rollout_dataset import trial_variable_fields, trial_variable_key
from feedbax.contracts.task_document import TaskDocument
from feedbax.dataset import Array, Variable
from feedbax.tasks.document import DocumentTask, TaskInterface, TrialSource


def _dataset_trial_values(values: Array, listed_entries: tuple[str, ...] | None) -> np.ndarray:
    array = np.asarray(values)
    return np.asarray(listed_entries)[array - 1] if listed_entries is not None else array


def planned_trial_variable_fields(
    source: TrialSource, dims: tuple[str, ...], *, task: TaskDocument | None, trials: tuple[str, ...],
    labels: Mapping[str, str],
) -> dict[str, FieldDescriptor]:
    """Read the compiler's exact validation columns without sampling drawn variables."""
    fields = trial_variable_fields(source.interface.variables, dims, task=task, labels=labels)
    if not fields or not isinstance(source, DocumentTask) or not source.validation_rows.variables:
        return fields
    indices = np.asarray(trial_indices(trials, source.condition_ids), dtype=np.intp)
    listed = task.validation_set_choices() if task is not None else {}
    for name in fields.keys() & source.validation_rows.variables.keys():
        values = _dataset_trial_values(source.validation_rows.variables[name][indices], listed.get(name))
        fields[name] = fields[name].model_copy(update={"inline_values": tuple(values.tolist())})
    return fields


def trial_variable_coordinates(
    interface: TaskInterface, values: Mapping[str, Array], *, dimension: str,
    leading: tuple[str, ...] = (), task: TaskDocument | None = None,
) -> dict[str, Variable]:
    """Use the values from the sampled Task, including stable IDs of listed Set members."""
    fields = trial_variable_fields(interface.variables, (*leading, dimension), task=task)
    listed = task.validation_set_choices() if task is not None else {}
    coordinates = {}
    for name, field in fields.items():
        array = _dataset_trial_values(values[name], listed.get(name))
        array = array.reshape((1,) * len(leading) + array.shape)
        coordinates[trial_variable_key(name)] = Variable.from_field(array, field, field.dims)
    return coordinates
