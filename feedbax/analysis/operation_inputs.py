"""Check an operation's inputs against its declared ports."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax

from feedbax.contracts.base import ValidationFailure
from feedbax.contracts.model_input import DocumentInput
from feedbax.contracts.task_document import TaskSource
from feedbax.contracts.dataset import FieldDType, FieldDescriptor
from feedbax.contracts.operation import DatasetInputPort, DatasetPort, stacking_dimensions
from feedbax.contracts.task_document import PythonTaskSelection, TaskDocument
from feedbax.dataset import Dataset

if TYPE_CHECKING:
    from pydantic import BaseModel
    from feedbax.execution.trial_execution import TrialExecution
    from feedbax.execution.trial_resolution import PreparedTrialExecution
    from feedbax.tasks.document import PendingTrial, Trial


@dataclass(frozen=True)
class SampledTask[Prepared: (TrialExecution, PreparedTrialExecution)]:
    """The paired Task and the exact members supplied to a numerical operation."""

    prepared: Prepared
    ids: tuple[str, ...]
    trials: Trial | PendingTrial
    keys: jax.Array


def sample_operation_task[Prepared: (TrialExecution, PreparedTrialExecution)](
    prepared: Prepared, *, seed: int | None = None,
) -> SampledTask[Prepared]:
    from feedbax.execution.trial_execution import TrialExecution, sample_evaluation_trials
    from feedbax.tasks.document import TaskParameters

    execution = prepared if isinstance(prepared, TrialExecution) else prepared.execution
    ids = execution.task.condition_ids or ("0",)
    key = jax.random.key(seed if seed is not None else 0)
    trials, keys = sample_evaluation_trials(execution.task, TaskParameters(), key=key, trial_ids=ids)
    return SampledTask(prepared, ids, trials, keys)


class OperationParametersInvalid(ValueError):
    """A dataset or its coordinates refused the operation's validated settings."""

    def __init__(self, failures: tuple[ValidationFailure, ...]):
        self.failures = failures
        super().__init__("\n".join(f"{failure.path('params')}: {failure.message}" for failure in failures))


def dataset_port(
    dataset: Dataset, *, selected: Iterable[str] = (), selected_coordinates: Iterable[str] = (),
) -> DatasetPort:
    descriptor = dataset.descriptor
    names = tuple(selected)
    axes = {
        dim for name in names if name in descriptor.variables
        for dim in descriptor.variables[name].dims
    }

    def concrete(fields: Mapping[str, FieldDescriptor], names: Iterable[str]) -> dict[str, FieldDescriptor]:
        result = dict(fields)
        for name in names:
            field = fields.get(name)
            if field is not None:
                result[name] = field.model_copy(update={"dtype": dataset.field_dtype(name)})
        return result

    return DatasetPort(
        schema_ids=(descriptor.schema_id or descriptor.schema_version,),
        variables=concrete(descriptor.variables, names),
        coordinates=concrete(descriptor.coords, axes | set(selected_coordinates)),
        singleton_dimensions=tuple(name for name, size in descriptor.dimensions.items() if size == 1),
        element_sizes=dict(descriptor.dimensions),
    )


def candidate_variables(
    port: DatasetInputPort, parameters: BaseModel, available: Iterable[str], settings: Iterable[str] | None = None,
) -> tuple[str, ...]:
    """The variables of a dataset a run reads for ``settings`` of ``port`` (by default each of its selected
    variables): those they name, and every one of ``available`` for a setting that is absent and chooses every
    variable."""
    names = tuple(available)
    chosen = []
    for setting in port.selected_variables if settings is None else settings:
        if (value := getattr(parameters, setting)) is not None:
            chosen.append(value)
        elif setting in port.every_variable:
            chosen.extend(names)
    return tuple(dict.fromkeys(chosen))


type VariableRefusal =Callable[[str, FieldDescriptor | None], str | None]


def selected_variable_failures(
    port: DatasetInputPort, actual: DatasetPort, parameters: BaseModel, refusals: Mapping[str, VariableRefusal] | None = None,
) -> tuple[ValidationFailure, ...]:
    failures = []
    for parameter, required in port.selected_variables.items():
        name = getattr(parameters, parameter)
        if name is None and parameter in port.every_variable:
            if port.schema_ids == "any" and not port.chosen_names(parameter, None, actual.variables):
                kind = f"{required.dtype} " if required.dtype else ""
                failures.append(ValidationFailure((parameter,), f"The input dataset has no {kind}variable.", "value_error"))
            continue
        field = actual.variables.get(name)
        if port.schema_ids == "any" and (field is None or (
            field.dtype is not None and required.dtype is not None and field.dtype != required.dtype
        ) or any(
            getattr(required, attr) is not None and getattr(field, attr) != getattr(required, attr)
            for attr in ("units", "frame")
        )):
            kind = f"{required.dtype} " if required.dtype else ""
            failures.append(ValidationFailure((parameter,), f"Choose a {kind}variable of the input dataset.", "value_error"))
        elif refusals is not None and (refuse := refusals.get(parameter)) is not None and (message := refuse(name, field)) is not None:
            failures.append(ValidationFailure((parameter,), message, "value_error"))
    return tuple(failures)


def require_dtype(dataset: Dataset, name: str, expected: FieldDType | None) -> None:
    if expected is not None:
        actual = dataset.field_dtype(name)
        if actual is not None and actual != expected:
            raise ValueError(f"Dataset field {name!r} requires dtype {expected!r}, got {actual!r}.")


def verify_dataset(
    dataset: Dataset, port: DatasetPort, parameters: BaseModel | None = None, *, check_dtypes: bool = False,
) -> tuple[str, ...]:
    """Check a dataset against a port and return the stacking dimensions in front of its declared fields.

    Every declared variable has the same stacking dimensions; a declared coordinate has some of them.
    """
    descriptor = dataset.descriptor
    if isinstance(port, DatasetInputPort) and port.schema_ids == "any":
        return ()
    if (descriptor.schema_id or descriptor.schema_version) not in port.schema_ids:
        raise ValueError(f"Operation dataset requires one of {port.schema_ids}, got {descriptor.schema_id!r}")
    port = port.for_dimensions(descriptor.dimensions)
    variables = dict(port.variables)
    if parameters is not None:
        variables.update(port.chosen_variables(parameters))
    leading = {stacking_dimensions(name, descriptor.variables.get(name), field) for name, field in variables.items()}
    if len(leading) > 1:
        raise ValueError(f"Dataset variables have different stacking dimensions: {sorted(leading)}")
    stacking = leading.pop() if leading else ()
    for name, field in port.coordinates.items():
        dims = stacking_dimensions(name, descriptor.coords.get(name), field)
        if [dim for dim in stacking if dim in dims] != list(dims):
            raise ValueError(f"Dataset coordinate {name!r} is stacked on {dims}, outside {stacking}.")
    if check_dtypes:
        for name, field in (variables | port.coordinates).items():
            require_dtype(dataset, name, field.dtype)
    return stacking


def require_task_source(role: str, task: DocumentInput, key: str | None) -> TaskSource:
    if isinstance(task, TaskDocument) and key is None:
        return task
    if isinstance(task, PythonTaskSelection) and task.type == key:
        return task
    raise ValueError(f"Operation input {role!r} requires {key or 'a Task document'}")
