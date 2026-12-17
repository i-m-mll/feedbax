"""Name the range that each value of a coordinate falls in."""

from collections.abc import Mapping
from typing import Annotated, Self

import numpy as np
from pydantic import BaseModel, Field, model_validator

from feedbax.analysis.operation_inputs import OperationParametersInvalid, dataset_port
from feedbax.analysis.operations import DatasetOutput, Resolved, operation
from feedbax.builtins.passed_variables import VARIABLES_DESCRIPTION, passed_variables
from feedbax.builtins.summary_operations import _problem
from feedbax.contracts.base import StrictModel, ValidationFailure
from feedbax.contracts.dataset import FieldDescriptor, Name
from feedbax.contracts.operation import DatasetInputPort, DatasetPort, ReadsAcross
from feedbax.dataset import Dataset, Variable

_STATIC = {"feedbax": {"static": True}}


_INPUT = DatasetInputPort(kind="dataset", label="Dataset", schema_ids="any", selectors={"coordinate": "coordinate"}, reads_across=ReadsAcross())


class BinRange(StrictModel):
    name: str = Field(min_length=1, description="Name of the range.")
    first: float = Field(strict=True, allow_inf_nan=False, description="Smallest value in the range.")
    last: float = Field(strict=True, allow_inf_nan=False, description="Largest value in the range.")

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.first > self.last:
            raise ValueError("A range starts at or below where it ends.")
        return self


class BinParameters(StrictModel):
    coordinate: Name = Field(description="Numeric coordinate to bin.", json_schema_extra=_STATIC)
    name: Name = Field(description="New coordinate holding each member's range.", json_schema_extra=_STATIC)
    ranges: tuple[BinRange, ...] = Field(min_length=1, description="Named ranges, both ends included.", json_schema_extra=_STATIC)
    other: str | None = Field(
        default=None, exclude_if=lambda value: value is None, min_length=1, json_schema_extra=_STATIC,
        description="Name for the values in no range. Absent, a value in no range is refused.",
    )
    variables: tuple[Name, ...] | None = Field(
        default=None, exclude_if=lambda value: value is None, description=VARIABLES_DESCRIPTION, json_schema_extra=_STATIC,
    )

    @model_validator(mode="after")
    def _distinct_names(self) -> Self:
        names = [item.name for item in self.ranges] + ([self.other] if self.other is not None else [])
        if len(set(names)) != len(names):
            raise ValueError("Range names, and the name of the rest, are distinct.")
        return self


def range_names(params: BinParameters) -> tuple[str, ...]:
    """The ranges' names in the order written, and then the name of the rest."""
    return (*(item.name for item in params.ranges), *(() if params.other is None else (params.other,)))


def binned(values: np.ndarray, params: BinParameters) -> np.ndarray:
    """Each value's range name. A value in several ranges, or in none when ``other`` is absent, is refused, and a NaN
    is in none."""
    numbers = np.asarray(values, dtype=np.float64)
    inside = np.stack([(numbers >= item.first) & (numbers <= item.last) for item in params.ranges], axis=-1)
    if (inside.sum(axis=-1) > 1).any():
        raise OperationParametersInvalid(_problem("ranges", "Some values are in more than one range."))
    names = np.asarray(range_names(params))
    if params.other is None and not inside.any(axis=-1).all():
        raise OperationParametersInvalid(_problem("ranges", "Some values are in no range. Name the rest in other."))
    return names[np.where(inside.any(axis=-1), inside.argmax(axis=-1), len(params.ranges))]


def bin_port(inputs: Mapping[str, DatasetPort], parameters: BaseModel) -> DatasetPort | tuple[ValidationFailure, ...]:
    """The input's port with the new coordinate, whose values are listed where the binned coordinate's are."""
    assert isinstance(parameters, BinParameters)
    port = inputs["dataset"]
    field = port.coordinates.get(parameters.coordinate)
    if field is None or field.dtype not in ("float", "int", None):
        return _problem("coordinate", "Choose a numeric coordinate of the input.")
    if parameters.name in port.dimensions or parameters.name in port.variables or parameters.name in port.coordinates:
        return _problem("name", f"The input already has {parameters.name}.")
    passed = passed_variables(port.variables, parameters.variables)
    if isinstance(passed, tuple):
        return passed
    members = None
    if field.inline_values is not None:
        try:
            members = tuple(binned(np.asarray(field.inline_values, dtype=np.float64), parameters).tolist())
        except OperationParametersInvalid as refused:
            return refused.failures
    named = FieldDescriptor(
        dims=field.dims, dtype="text", label=parameters.name, inline_values=members, levels=range_names(parameters),
    )
    return port.model_copy(update={"variables": passed, "coordinates": {**port.coordinates, parameters.name: named}})


def _reads(params: BaseModel) -> Mapping[str, tuple[str, ...] | None]:
    assert isinstance(params, BinParameters)
    return {"dataset": params.variables}


@operation(settings=BinParameters, label="Bin", reads=_reads)
def bin_coordinate(
    dataset: Annotated[Dataset, _INPUT],
    params: BinParameters,
) -> Annotated[Dataset, DatasetOutput(
    "binned", Resolved("input"), label="Binned dataset", carries="dataset", resolve=bin_port,
)]:
    """The dataset's fields, and a text coordinate naming the range of each value of ``coordinate``."""
    descriptor = dataset.descriptor
    selected = tuple(descriptor.variables if params.variables is None else params.variables)
    port = bin_port({"dataset": dataset_port(dataset, selected=selected, selected_coordinates=(params.coordinate,))}, params)
    if isinstance(port, tuple):
        raise OperationParametersInvalid(port)
    labels = binned(np.asarray(dataset.data(params.coordinate)), params)
    variables = {
        name: Variable.from_field(np.asarray(dataset.data(name)), descriptor.variables[name], descriptor.variables[name].dims)
        for name in port.variables
    }
    coordinates = {
        name: Variable.from_field(np.asarray(dataset.data(name)), field, field.dims) for name, field in descriptor.coords.items()
    }
    coordinates[params.name] = Variable.from_field(labels, port.coordinates[params.name], port.coordinates[params.name].dims)
    return Dataset.from_arrays(variables, coords=coordinates, attrs=descriptor.attrs, schema_id=descriptor.schema_id)
