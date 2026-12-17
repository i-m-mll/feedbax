"""Turn the coordinates of one dimension into dimensions of their own."""

from collections.abc import Mapping
from typing import Annotated

import numpy as np
from pydantic import BaseModel, Field

from feedbax.analysis.operation_inputs import OperationParametersInvalid, dataset_port
from feedbax.analysis.operations import DatasetOutput, Resolved, operation
from feedbax.builtins.passed_variables import VARIABLES_DESCRIPTION, passed_variables
from feedbax.builtins.summary_operations import _distinct_labels, _group_labels, _problem, grouped_field
from feedbax.contracts.base import StrictModel, ValidationFailure
from feedbax.contracts.dataset import FieldDescriptor, Name
from feedbax.contracts.operation import DatasetInputPort, DatasetPort, ReadsAcross
from feedbax.dataset import Dataset, Variable

SCHEMA = "feedbax.analysis.arranged.v1"
COUNT = "count"
_STATIC = {"feedbax": {"static": True}}
_EMPTY = {"f": np.nan, "c": np.nan, "i": 0, "u": 0, "b": False, "U": None, "O": None}


_INPUT = DatasetInputPort(
    kind="dataset",
    label="Dataset", schema_ids="any", selectors={"dimension": "dimension", "by": "coordinates"},
    reads_across=ReadsAcross(settings=("dimension",)),
)


class ArrangeParameters(StrictModel):
    by: tuple[Name, ...] = Field(min_length=1, description="Coordinates that become dimensions.", json_schema_extra=_STATIC)
    dimension: Name = Field(
        default="trial", description="Dimension whose members the coordinates label.", json_schema_extra=_STATIC,
    )
    variables: tuple[Name, ...] | None = Field(
        default=None, exclude_if=lambda value: value is None, description=VARIABLES_DESCRIPTION, json_schema_extra=_STATIC,
    )


def _renamed(field: FieldDescriptor, params: ArrangeParameters) -> FieldDescriptor:
    if params.dimension not in field.dims:
        return field
    at = field.dims.index(params.dimension)
    return field.model_copy(update={"dims": (*field.dims[:at], *params.by, *field.dims[at + 1:]), "inline_values": None})


def _members(field: FieldDescriptor) -> tuple:
    kind = {"float": np.float64, "int": None, "bool": np.bool_}.get(field.dtype, object)
    assert field.inline_values is not None
    return tuple(_distinct_labels(np.asarray(field.inline_values, dtype=kind), field.levels)[0].tolist())


def arrange_port(inputs: Mapping[str, DatasetPort], parameters: BaseModel) -> DatasetPort | tuple[ValidationFailure, ...]:
    """The arranged port. A coordinate's members are listed where the input lists its values, and then two members
    sharing a cell are refused."""
    assert isinstance(parameters, ArrangeParameters)
    port, dimension = inputs["dataset"], parameters.dimension
    if len(set(parameters.by)) != len(parameters.by) or COUNT in port.variables:
        return _problem("by", f"Choose distinct coordinates, and a dataset without a variable named {COUNT}.")
    passed = passed_variables(port.variables, parameters.variables)
    if isinstance(passed, tuple):
        return passed
    if dimension not in port.dimensions:
        return _problem("dimension", "Choose a dimension of the input.")
    labels = {}
    for name in parameters.by:
        field = port.coordinates.get(name)
        if field is None or dimension not in field.dims or name in port.dimensions or field.dtype == "complex":
            return _problem("by", f"Choose scalar coordinates along {dimension} that are not dimensions.")
        if set(field.dims) - {dimension} - set(port.singleton_dimensions):
            return _problem("by", f"{field.label or name} also varies along another dimension.")
        known = field.inline_values
        labels[name] = grouped_field(field, name, _members(field) if known is not None else None)
    known = [port.coordinates[name].inline_values for name in parameters.by]
    if all(values is not None for values in known):
        shared = len(known[0]) - len(set(zip(*known, strict=True)))
        if shared:
            return _problem("by", f"{shared} of {len(known[0])} members of {dimension} share a cell. Add a coordinate that tells them apart.")
    return port.model_copy(update={
        "schema_ids": (SCHEMA,),
        "variables": {name: _renamed(field, parameters) for name, field in passed.items()} | {
            COUNT: FieldDescriptor(dims=parameters.by, dtype="int", units="1", label="Count"),
        },
        "coordinates": {
            name: _renamed(field, parameters) for name, field in port.coordinates.items() if name not in parameters.by
        } | labels,
        "singleton_dimensions": tuple(dim for dim in port.singleton_dimensions if dim != dimension),
        "element_sizes": {dim: size for dim, size in port.element_sizes.items() if dim != dimension} | {
            name: len(field.inline_values) for name, field in labels.items() if field.inline_values is not None
        },
    })


def _reads(params: BaseModel) -> Mapping[str, tuple[str, ...] | None]:
    assert isinstance(params, ArrangeParameters)
    return {"dataset": params.variables}


@operation(settings=ArrangeParameters, label="Arrange by", reads=_reads)
def arrange_by(
    dataset: Annotated[Dataset, _INPUT],
    params: ArrangeParameters,
) -> Annotated[Dataset, DatasetOutput(
    "arranged", Resolved(SCHEMA), label="Arranged dataset", carries="dataset", resolve=arrange_port,
)]:
    """Each variable with the ``by`` coordinates as dimensions in place of ``dimension``: NaN (0 for integers, empty
    for text) and a ``count`` of 0 in a cell no member fills, and a refusal where two members fill one."""
    descriptor = dataset.descriptor
    selected = dataset_port(dataset, selected_coordinates=params.by)
    port = arrange_port({"dataset": selected}, params)
    if isinstance(port, tuple):
        raise OperationParametersInvalid(port)
    size = descriptor.dimensions[params.dimension]
    labels, positions = {}, []
    for name in params.by:
        labels[name], at = _group_labels(dataset, name, (params.dimension,), (size,))
        positions.append(at)
    grid = tuple(len(values) for values in labels.values())
    cell = np.ravel_multi_index(tuple(positions), grid) if size else np.empty(0, dtype=np.intp)
    count = np.bincount(cell, minlength=int(np.prod(grid)))
    if count.size and count.max() > 1:
        raise OperationParametersInvalid(_problem(
            "by", f"{int((count > 1).sum())} cells have more than one member of {params.dimension}. "
                  "Add a coordinate that tells them apart.",
        ))

    def placed(name: str, field: FieldDescriptor) -> Variable:
        data = np.asarray(dataset.data(name))
        if params.dimension not in field.dims:
            return Variable.from_field(data, field, field.dims)
        axis = field.dims.index(params.dimension)
        kind = data.dtype.kind
        out = np.full((*data.shape[:axis], count.size, *data.shape[axis + 1:]), _EMPTY[kind], dtype=object if kind in "UO" else data.dtype)
        out[(slice(None),) * axis + (cell,)] = data
        moved = _renamed(field, params)
        return Variable.from_field(out.reshape((*data.shape[:axis], *grid, *data.shape[axis + 1:])), moved, moved.dims)

    variables = {name: placed(name, descriptor.variables[name]) for name in port.variables if name != COUNT}
    variables[COUNT] = Variable.from_field(count.reshape(grid), port.variables[COUNT], params.by)
    coordinates = {name: placed(name, field) for name, field in descriptor.coords.items() if name not in params.by}
    coordinates |= {name: Variable.from_field(labels[name], port.coordinates[name], (name,)) for name in params.by}
    return Dataset.from_arrays(variables, coords=coordinates, attrs=descriptor.attrs, schema_id=SCHEMA)
