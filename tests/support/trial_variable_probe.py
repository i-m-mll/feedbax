"""Operations that read one Task variable of an Evaluate's trials, named by its id in a setting, as a test bank's
analysis reads when each disturbance starts: one declares the setting a Task variable selector, one does not."""

from collections.abc import Mapping
from typing import Annotated

import numpy as np
from pydantic import BaseModel

from feedbax.analysis.operations import DatasetOutput, operation
from feedbax.contracts.base import StrictModel, ValidationFailure
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.operation import DatasetInputPort, DatasetPort
from feedbax.contracts.rollout import STATES_SCHEMA
from feedbax.contracts.rollout_dataset import rollout_coordinates, trial_variable_key
from feedbax.dataset import Dataset, Variable

_MEMBERS = ("checkpoint", "condition", "trial")
_COORDINATES = {name: rollout_coordinates("checkpoint")[name] for name in _MEMBERS}
_OPTIONAL = ("checkpoint",)
_VALUES = DatasetPort(
    schema_ids=("test.trial-variable.v1",), optional_dimensions=_OPTIONAL,
    variables={"value": FieldDescriptor(dims=_MEMBERS, dtype="float", label="Value")}, coordinates=_COORDINATES,
)


class TrialVariableSettings(StrictModel):
    variable: str


def _port(inputs: Mapping[str, DatasetPort], params: BaseModel) -> DatasetPort | tuple[ValidationFailure, ...]:
    assert isinstance(params, TrialVariableSettings)
    source = inputs["states"]
    if (key := trial_variable_key(params.variable)) not in source.coordinates and key not in source.variables:
        return (ValidationFailure(("variable",), f"The trials carry no {key!r}.", "value_error"),)
    port = _VALUES.for_dimensions(source.dimensions)
    return port.model_copy(update={"element_sizes": {
        dim: size for dim, size in source.element_sizes.items() if dim in port.dimensions
    }})


def _values(states: Dataset, params: TrialVariableSettings) -> Dataset:
    port = _VALUES.for_dimensions(states.descriptor.dimensions)
    (field,) = port.variables.values()
    values = np.asarray(states.data(trial_variable_key(params.variable)), dtype=np.float32)
    shape = tuple(states.descriptor.dimensions[dim] for dim in field.dims)
    return Dataset.from_arrays(
        {"value": Variable.from_field(np.broadcast_to(values, shape), field, field.dims)},
        coords={name: Variable.from_field(states.data(name), port.coordinates[name], port.coordinates[name].dims)
                for name in field.dims},
        schema_id=port.schema_ids[0],
    )


def _states(selectors: dict) -> DatasetInputPort:
    return DatasetInputPort(
        kind="dataset",
        label="States", schema_ids=(STATES_SCHEMA,), optional_dimensions=_OPTIONAL, coordinates=_COORDINATES,
        selectors=selectors,
    )


@operation(settings=TrialVariableSettings, label="Declared trial variable")
def declared(
    states: Annotated[Dataset, _states({"variable": "task_variable"})], params: TrialVariableSettings,
) -> Annotated[Dataset, DatasetOutput("values", _VALUES, label="Values", resolve=_port)]:
    return _values(states, params)


@operation(settings=TrialVariableSettings, label="Undeclared trial variable")
def undeclared(
    states: Annotated[Dataset, _states({})], params: TrialVariableSettings,
) -> Annotated[Dataset, DatasetOutput("values", _VALUES, label="Values", resolve=_port)]:
    return _values(states, params)
