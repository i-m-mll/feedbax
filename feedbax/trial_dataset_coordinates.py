"""Publish scalar trial Task variables on the dimensions that index their samples."""

from collections.abc import Mapping

import numpy as np

from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.rollout import trial_indices
from feedbax.contracts.rollout_dataset import (
    listed_family_columns, listed_set_entry_key, listed_set_family_key, trial_variable_fields, trial_variable_key,
)
from feedbax.contracts.task_document import TaskDocument
from feedbax.dataset import Array, Variable
from feedbax.tasks.document import DocumentTask, TaskInterface, TrialSource


def _dataset_trial_values(values: Array, listed_entries: tuple[str, ...] | None) -> np.ndarray:
    array = np.asarray(values)
    return np.asarray(listed_entries)[array - 1] if listed_entries is not None else array


def _set_coordinates(
    values: Mapping[str, Array], dims: tuple[str, ...], task: TaskDocument | None,
    *, labels: Mapping[str, str] | None = None,
) -> dict[str, tuple[FieldDescriptor, np.ndarray]]:
    if task is None:
        return {}
    selectors = task.validation_set_choices()
    fields = {}
    for variable in task.variables:
        axis = variable.id
        if axis not in selectors or axis not in values or variable.set_choices is None:
            continue
        choose = np.asarray(values[axis]) - 1
        members = variable.set_choices.members
        ordered = selectors[axis]
        entry = [members[key].entry if key in members else key for key in ordered]
        axis_label = labels.get(axis, variable.name) if labels is not None else None
        fields[listed_set_entry_key(axis)] = (
            FieldDescriptor(dims=dims, dtype="text", label=f"{axis_label} entry" if axis_label else None),
            np.asarray(entry)[choose],
        )
        for name, column in listed_family_columns(variable.set_choices, ordered).items():
            field = FieldDescriptor(
                dims=dims, dtype=column.dtype, units=column.units,
                label=name.replace("-", " ").capitalize() if labels is not None else None,
            )
            # Null is a missing family coordinate, not a member of that coordinate's domain.
            exact = None not in column.values and column.dtype is not None
            fields[listed_set_family_key(axis, name)] = (
                field, np.asarray(column.values, dtype=None if exact else object)[choose],
            )
    return fields


def planned_trial_variable_fields(
    source: TrialSource, dims: tuple[str, ...], *, task: TaskDocument | None, trials: tuple[str, ...],
    labels: Mapping[str, str],
) -> dict[str, FieldDescriptor]:
    """Read the compiler's exact validation columns without sampling drawn variables."""
    fields = trial_variable_fields(source.interface.variables, dims, task=task, labels=labels)
    if not fields or not isinstance(source, DocumentTask) or not source.validation_rows.variables:
        return {trial_variable_key(name): field for name, field in fields.items()}
    indices = np.asarray(trial_indices(trials, source.condition_ids), dtype=np.intp)
    values = {name: source.validation_rows.variables[name][indices] for name in fields.keys() & source.validation_rows.variables}
    listed = task.validation_set_choices() if task is not None else {}
    for name, column in values.items():
        data = _dataset_trial_values(column, listed.get(name))
        fields[name] = fields[name].model_copy(update={"inline_values": tuple(data.tolist())})
    return {trial_variable_key(name): field for name, field in fields.items()} | {
        name: field.model_copy(update={"inline_values": tuple(data.tolist())})
        for name, (field, data) in _set_coordinates(values, dims, task, labels=labels).items()
    }


def trial_variable_coordinates(
    interface: TaskInterface, values: Mapping[str, Array], *, dimension: str,
    leading: tuple[str, ...] = (), task: TaskDocument | None = None,
) -> dict[str, Variable]:
    """Use the values from the sampled Task, including stable IDs of listed Set members."""
    dims = (*leading, dimension)
    fields = trial_variable_fields(interface.variables, dims, task=task)
    listed = task.validation_set_choices() if task is not None else {}
    coordinates = {
        trial_variable_key(name): (field, _dataset_trial_values(values[name], listed.get(name)))
        for name, field in fields.items()
    } | _set_coordinates(values, dims, task)
    return {
        name: Variable.from_field(data.reshape((1,) * len(leading) + data.shape), field, dims)
        for name, (field, data) in coordinates.items()
    }
