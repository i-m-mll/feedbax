"""Compute: named formulas over a dataset's fields, each evaluated for every member of the other dimensions."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated

import numpy as np
from pydantic import BaseModel, Field

from feedbax.analysis.operation_inputs import OperationParametersInvalid, dataset_port
from feedbax.analysis.operations import DatasetOutput, Resolved, operation
from feedbax.contracts.base import StrictModel, ValidationFailure
from feedbax.contracts.dataset import FieldDescriptor, Name, element_axes, is_element_dimension
from feedbax.contracts.expression_check import Checked, check, references
from feedbax.contracts.expression_registry import FunctionRegistry
from feedbax.contracts.expression_text import parse_stored_expression
from feedbax.contracts.expression_units import canonical_unit, unit_of
from feedbax.contracts.expression_values import (
    RESERVED_NAMES, CallValue, DrawValue, Expression, Level, NameValue, ScopedValue, Site, ValueBase, ValueType, walk,
)
from feedbax.contracts.operation import DatasetInputPort, DatasetPort, ReadsAcross, carried_coordinates
from feedbax.contracts.retained_state import sampled_quantity
from feedbax.contracts.rollout_dataset import value_dtype
from feedbax.dataset import Dataset, Variable
from feedbax.expression_arrays import ArrayFormula, array_formula
from feedbax.expression_builtins import builtin_functions


_STATIC = {"feedbax": {"static": True}}
_SCHEMA = "feedbax.analysis.compute.v1"
_DATASET = "dataset"
_BASES = {"float": ValueBase.REAL, "int": ValueBase.INTEGER, "bool": ValueBase.BOOLEAN, "text": ValueBase.TEXT}
_SHAPE = {"shape": "dimensions"}
"""A dimension that is part of each value is read across."""
_DTYPES = {ValueBase.REAL: np.float64, ValueBase.INTEGER: np.int64, ValueBase.BOOLEAN: np.bool_}


class NameSource(StrictModel):
    input: Name | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Input that holds the variable; the Dataset when absent.",
    )
    variable: Name = Field(description="Variable or coordinate the name reads.")


class ComputeParameters(StrictModel):
    values: dict[Name, str] = Field(
        min_length=1, json_schema_extra=_STATIC,
        description="Each result's formula, by the result's name. A formula may read the results named before it.",
    )
    names: dict[Name, NameSource] = Field(
        default_factory=dict, exclude_if=lambda value: not value, json_schema_extra=_STATIC,
        description="Names a formula uses for a variable of another input, or under another name.",
    )
    shape: tuple[Name, ...] = Field(
        default=(), exclude_if=lambda value: not value, json_schema_extra=_STATIC,
        description="Dimensions that are part of each value, beside xy and a field's own axes.",
    )


@dataclass(frozen=True)
class _Read:
    """A name one formula reads: a field of an input, or an earlier result when ``role`` is None."""

    role: str | None
    field: str
    dims: tuple[str, ...]
    member: tuple[str, ...]
    """The dimensions of ``dims`` that are one value's shape; every other is mapped over."""
    base: ValueBase
    scale: float


@dataclass(frozen=True)
class _Formula:
    name: str
    evaluate: ArrayFormula
    reads: Mapping[str, _Read]
    batch: tuple[str, ...]
    """The dimensions the result is mapped over, in its field's order."""
    field: FieldDescriptor
    base: ValueBase
    sizes: Mapping[str, int]
    """The size of each dimension of the result's shape."""

    @property
    def member(self) -> tuple[str, ...]:
        return self.field.dims[len(self.batch):]


def _functions() -> FunctionRegistry:
    return builtin_functions()


def _failure(name: str, message: str) -> ValidationFailure:
    return ValidationFailure(("values", name), message, "value_error")


def _unsupported(tree, functions: FunctionRegistry) -> str | None:
    """Why a Compute's formula cannot use a part of ``tree``: a draw, or a value that changes along a trial."""
    for _, node in walk(tree):
        if isinstance(node, DrawValue):
            return "A Compute's formula takes no random draws."
        if isinstance(node, CallValue) and (function := functions.resolve(node.function)) is not None:
            info = function.info
            if info.random:
                return "A Compute's formula takes no random draws."
            if info.stateful or info.level > Level.RUN:
                return f"{info.label} follows a value along a trial, which a Compute's formula does not."
    return None


def _size(dim: str, port: DatasetPort) -> int | None:
    if (size := port.element_sizes.get(dim)) is not None:
        return size
    coordinate = port.coordinates.get(dim)
    if coordinate is not None and coordinate.dims == (dim,) and coordinate.inline_values is not None:
        return len(coordinate.inline_values)
    return None


def _compared(tree: Expression) -> frozenset[str]:
    """The names a formula compares with ``==`` or ``!=``."""
    return frozenset(
        arg.reference for _, node in walk(tree)
        if isinstance(node, CallValue) and node.function in ("eq", "ne")
        for arg in node.args if isinstance(arg, NameValue)
    )


def _formula_reads(text: str) -> frozenset[str] | None:
    parsed = parse_stored_expression(text)
    return None if isinstance(parsed, tuple) else references(parsed.value) - RESERVED_NAMES


def _reads(params: BaseModel) -> dict[str, frozenset[str]]:
    """The fields the formulas read, by input role."""
    assert isinstance(params, ComputeParameters)
    read: dict[str, set[str]] = {}
    for text in params.values.values():
        for ref in (_formula_reads(text) or frozenset()) - params.values.keys():
            source = params.names.get(ref)
            role = source.input or _DATASET if source is not None else _DATASET
            read.setdefault(role, set()).add(source.variable if source is not None else ref)
    return {role: frozenset(fields) for role, fields in read.items()}


def _roles(params: BaseModel) -> tuple[str, ...]:
    assert isinstance(params, ComputeParameters)
    return tuple(dict.fromkeys(source.input for source in params.names.values() if source.input is not None))


def _formulas(
    ports: Mapping[str, DatasetPort], params: ComputeParameters,
) -> tuple[_Formula, ...] | tuple[ValidationFailure, ...]:
    """Each formula typed against the fields it reads, in order, or the Problems of the first that fails."""
    functions = _functions()
    if clashes := sorted(params.names.keys() & params.values.keys()):
        return tuple(
            ValidationFailure(("names", name), f"{name} is also the name of a result.", "value_error")
            for name in clashes
        )
    formulas: dict[str, _Formula] = {}
    for name, text in params.values.items():
        parsed = parse_stored_expression(text)
        if isinstance(parsed, tuple):
            return tuple(_failure(name, problem.reason) for problem in parsed)
        tree = parsed.value
        if (reason := _unsupported(tree, functions)) is not None:
            return (_failure(name, reason),)
        reads: dict[str, _Read] = {}
        sizes: dict[str, int] = {}
        types: dict[str, ValueType] = {}
        frames: set[str | None] = set()
        for ref in sorted(references(tree) - RESERVED_NAMES):
            if (earlier := formulas.get(ref)) is not None:
                reads[ref] = _Read(None, ref, earlier.field.dims, earlier.member, earlier.base, 1.0)
                sizes |= earlier.sizes
                types[ref] = ValueType(
                    base=earlier.base, shape=tuple(earlier.sizes[dim] for dim in earlier.member),
                    dimensions=unit_of(earlier.field.units).dimensions if earlier.field.units else ValueType(
                        base=earlier.base).dimensions,
                    space=earlier.field.space,
                )
                frames.add(earlier.field.frame if earlier.member else None)
                continue
            if ref in params.values:
                return (_failure(name, f"{ref} is computed after this formula. Move it before."),)
            source = params.names.get(ref)
            role = (source.input or _DATASET) if source is not None else _DATASET
            key = source.variable if source is not None else ref
            port = ports[role]
            field = port.variables.get(key) or port.coordinates.get(key)
            if field is None:
                if ref in _compared(tree):
                    return (_failure(name, f'The input has no field {key}. Text is written in double quotes: "{key}".'),)
                return (_failure(name, f"The input has no field {key}."),)
            label = field.label or ref
            base = _BASES.get(field.dtype) if field.dtype is not None else None
            if base is None:
                return (_failure(name, f"{label} is not a number."),)
            unit = unit_of(field.units) if field.units is not None else unit_of("1")
            if unit is None:
                return (_failure(name, f"{label} is in {field.units}, which a formula cannot read."),)
            member = tuple(dim for dim in field.dims if is_element_dimension(dim) or dim in params.shape)
            for dim in member:
                if (size := sizes.get(dim, _size(dim, port))) is None:
                    return (_failure(name, f"The size of {dim} of {label} is not known."),)
                sizes[dim] = size
            reads[ref] = _Read(role, key, field.dims, member, base, unit.scale)
            types[ref] = ValueType(
                base=base, shape=tuple(sizes[dim] for dim in member), dimensions=unit.dimensions, space=field.space,
            )
            if member:
                frames.add(field.frame)
        site = Site(
            finest=Level.RUN, structural=True, analysis=True,
            names=tuple(ScopedValue(id=ref, name=ref, type=kind, level=Level.RUN) for ref, kind in types.items()),
        )
        checked = check(tree, site, functions)
        if not isinstance(checked, Checked):
            return tuple(_failure(name, problem.reason) for problem in checked)
        evaluate = array_formula(checked, functions)
        if isinstance(evaluate, tuple):
            return tuple(_failure(name, problem.reason) for problem in evaluate)
        kind = checked.root.type
        if kind.base is ValueBase.TEXT:
            return (_failure(name, "A formula gives a number or a boolean, not text."),)
        widest = sorted(reads.values(), key=lambda read: len(read.dims) - len(read.member), reverse=True)
        batch = tuple(dict.fromkeys(dim for read in widest for dim in read.dims if dim not in read.member))
        member = next(
            (read.member for read in reads.values()
             if read.member and tuple(sizes[dim] for dim in read.member) == kind.shape),
            element_axes(name, kind.shape),
        )
        own = {dim: size for dim, size in zip(member, kind.shape, strict=True)}
        units = canonical_unit(kind.dimensions) if kind.base is not ValueBase.BOOLEAN else None
        formulas[name] = _Formula(name, evaluate, reads, batch, FieldDescriptor(
            dims=(*batch, *member), dtype=value_dtype(kind), units=units, space=kind.space,
            quantity=sampled_quantity(units, kind.space) if kind.space is not None else None,
            frame=next(iter(frames)) if member and len(frames) == 1 else None, label=name,
        ), kind.base, own)
    return tuple(formulas.values())


def _port(
    ports: Mapping[str, DatasetPort], formulas: tuple[_Formula, ...],
) -> DatasetPort:
    source = ports[_DATASET]
    dims = frozenset(dim for formula in formulas for dim in formula.field.dims)
    coordinates = carried_coordinates(source.coordinates, dims)
    present = dims | {dim for field in coordinates.values() for dim in field.dims}
    sizes = {dim: size for port in ports.values() for dim, size in port.element_sizes.items() if dim in present}
    for formula in formulas:
        sizes |= formula.sizes
    return DatasetPort(
        schema_ids=(_SCHEMA,),
        variables={formula.name: formula.field for formula in formulas},
        coordinates=coordinates,
        singleton_dimensions=tuple(dim for dim in source.singleton_dimensions if dim in dims),
        element_sizes=sizes,
    )


def _compute_port(inputs: Mapping[str, DatasetPort], params: BaseModel) -> DatasetPort | tuple[ValidationFailure, ...]:
    assert isinstance(params, ComputeParameters)
    formulas = _formulas(inputs, params)
    if formulas and isinstance(formulas[0], ValidationFailure):
        return formulas  # type: ignore[return-value]
    return _port(inputs, formulas)  # type: ignore[arg-type]


def _sizes(datasets: Mapping[str, Dataset], formulas: tuple[_Formula, ...]) -> dict[str, int]:
    """Each dimension's size, which every input that has it must agree on."""
    sizes: dict[str, tuple[int, str]] = {}
    for formula in formulas:
        for read in formula.reads.values():
            if read.role is None:
                continue
            for dim in read.dims:
                size = datasets[read.role].descriptor.dimensions[dim]
                known = sizes.setdefault(dim, (size, read.role))
                if known[0] != size:
                    raise OperationParametersInvalid((_failure(
                        formula.name, f"{dim} has {known[0]} members in {known[1]} and {size} in {read.role}.",
                    ),))
    return {dim: size for dim, (size, _) in sizes.items()}


def _arranged(array: np.ndarray, dims: tuple[str, ...], member: tuple[str, ...], batch: tuple[str, ...]) -> np.ndarray:
    """``array`` over ``dims`` as one value's shape, then ``batch``, of size 1 where it does not vary."""
    own = tuple(dim for dim in batch if dim in dims)
    moved = array.transpose(tuple(dims.index(dim) for dim in (*member, *own)))
    return moved.reshape((*moved.shape[:len(member)], *(
        array.shape[dims.index(dim)] if dim in dims else 1 for dim in batch
    )))


def _evaluated(datasets: Mapping[str, Dataset], formulas: tuple[_Formula, ...]) -> dict[str, np.ndarray]:
    sizes = _sizes(datasets, formulas)
    results: dict[str, np.ndarray] = {}
    for formula in formulas:
        values = {}
        for ref, read in formula.reads.items():
            if read.role is None:
                array = results[read.field]
            else:
                array = np.asarray(datasets[read.role].data(read.field))
                if read.base is ValueBase.REAL:
                    array = array.astype(np.float64)
                if read.scale != 1:
                    array = array * read.scale
            values[ref] = _arranged(array, read.dims, read.member, formula.batch)
        with np.errstate(all="ignore"):
            value = formula.evaluate(values, xp=np, batch=len(formula.batch))
        shape = tuple(formula.sizes[dim] for dim in formula.member)
        full = np.broadcast_to(value, (*shape, *(sizes[dim] for dim in formula.batch)))
        moved = np.moveaxis(full, tuple(range(len(shape))), tuple(range(full.ndim - len(shape), full.ndim)))
        results[formula.name] = np.ascontiguousarray(moved, dtype=_DTYPES[formula.base])
        sizes |= formula.sizes
    return results


@operation(settings=ComputeParameters, label="Compute", input_roles={"inputs": _roles}, reads=_reads)
def compute(
    dataset: Annotated[Dataset, DatasetInputPort(
        kind="dataset",
        label="Dataset", schema_ids="any", selectors=_SHAPE, reads_across=ReadsAcross(settings=("shape",)),
    )],
    inputs: Annotated[Mapping[str, Dataset], DatasetInputPort(
        kind="dataset",
        label="Input", schema_ids="any", family=True, selectors=_SHAPE, reads_across=ReadsAcross(settings=("shape",)),
    )],
    params: ComputeParameters,
) -> Annotated[Dataset, DatasetOutput(
    "values", Resolved(_SCHEMA), label="Values", carries="dataset", resolve=_compute_port,
)]:
    """Evaluate named formulas over the fields they read, in double precision, for every member of the dimensions
    that are not part of a value."""
    datasets = {_DATASET: dataset, **inputs}
    read = _reads(params)
    ports = {
        role: dataset_port(value, selected=read.get(role, ()), selected_coordinates=(
            *read.get(role, ()), *value.descriptor.coords,
        )) for role, value in datasets.items()
    }
    formulas = _formulas(ports, params)
    if formulas and isinstance(formulas[0], ValidationFailure):
        raise OperationParametersInvalid(formulas)  # type: ignore[arg-type]
    formulas = tuple(formula for formula in formulas if isinstance(formula, _Formula))
    port = _port(ports, formulas)
    results = _evaluated(datasets, formulas)
    return Dataset.from_arrays(
        {name: Variable.from_field(results[name], field, field.dims) for name, field in port.variables.items()},
        coords={name: Variable.from_field(dataset.data(name), field, field.dims) for name, field in port.coordinates.items()},
        schema_id=_SCHEMA,
    )
