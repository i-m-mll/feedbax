"""Cross-validated estimates over pairs of different units: each unit pair's variance without the pair, and the mean
inner product of vectors over pairs of different units, which accepts counts."""

from collections.abc import Mapping
from math import prod
from typing import Annotated

import numpy as np
from pydantic import BaseModel, Field

from feedbax.analysis.operation_inputs import OperationParametersInvalid, dataset_port
from feedbax.analysis.operations import DatasetOutput, Resolved, operation
from feedbax.builtins.summary_operations import (
    VARIABLE_DIM, EveryVariableParameters, _INPUT, _along, _chosen, _divide, _problem, _shared, _union,
)
from feedbax.contracts.base import StrictModel, ValidationFailure
from feedbax.contracts.dataset import FieldDescriptor, Name, counted
from feedbax.contracts.expression_units import combined_unit
from feedbax.contracts.operation import DatasetInputPort, DatasetPort, ReadsAcross, carried_coordinates
from feedbax.dataset import Dataset, Variable

VARIANCE_SCHEMA = "feedbax.analysis.pair_variance.v1"
PRODUCT_SCHEMA = "feedbax.analysis.cross_validated_product.v1"
_STATIC = {"feedbax": {"static": True}}
_TWIN = "_b"
"""The suffix of the second of a crossed dimension, and of each coordinate it carries."""
_SCALE = "scale"
_VARIABLE_COORDINATE = FieldDescriptor(dims=(VARIABLE_DIM,), dtype="text", label="Variable")
_VARIANCE_INPUT = _INPUT.model_copy(update={
    "selectors": {"over": "dimension"}, "reads_across": ReadsAcross(settings=("over",)),
})
_PRODUCT_INPUT = DatasetInputPort(
    kind="dataset",
    label="Vectors", schema_ids="any", selectors={"unit": "dimension", "over": "dimension", "between": "dimensions"},
    reads_across=ReadsAcross(settings=("unit", "over", "between"), accepts_counts=True),
)
_SCALE_INPUT = DatasetInputPort(
    kind="dataset",
    label="Scale", schema_ids="any", family=True,
    selectors={"unit": "dimension", "over": "dimension", "pair": "dimension"},
    reads_across=ReadsAcross(settings=("unit", "over", "pair")),
)


class PairVarianceParameters(EveryVariableParameters):
    over: Name = Field(description="Dimension of the units.", json_schema_extra=_STATIC)
    pair: Name = Field(description="New dimension of the second unit of each pair.", json_schema_extra=_STATIC)
    ddof: int = Field(strict=True, ge=0, description="Degrees of freedom deducted from the observation count.")


class ProductParameters(StrictModel):
    unit: Name = Field(description="Dimension whose different members are paired.", json_schema_extra=_STATIC)
    over: Name = Field(description="Dimension summed in each product.", json_schema_extra=_STATIC)
    variables: tuple[Name, ...] | None = Field(
        default=None, exclude_if=lambda value: value is None, json_schema_extra=_STATIC,
        description="Vectors to pair. Without them, every float variable with both dimensions.",
    )
    between: tuple[Name, ...] = Field(
        default=(), exclude_if=lambda value: not value, json_schema_extra=_STATIC,
        description="Further dimensions whose members are paired with each other.",
    )
    pair: Name | None = Field(
        default=None, exclude_if=lambda value: value is None, json_schema_extra=_STATIC,
        description="The scale's dimension of the second unit of each pair. Stated with a scale.",
    )


def _taken(port: DatasetPort) -> set[str]:
    return {*port.dimensions, *port.variables, *port.coordinates}


def _twins(coordinates: Mapping[str, FieldDescriptor], twins: Mapping[str, str]) -> dict[str, FieldDescriptor]:
    """Each coordinate along a crossed dimension again, along the dimension's twin of ``twins``: named as the twin
    where it is named as its dimension, and otherwise with ``_TWIN`` after its name."""
    return {
        twins.get(name, f"{name}{_TWIN}"): field.model_copy(update={"dims": tuple(twins.get(dim, dim) for dim in field.dims)})
        for name, field in coordinates.items() if set(field.dims) & twins.keys() and field.counts is None
    }


def _crossed(crossed: tuple[str, ...]) -> dict[str, str]:
    return {dim: f"{dim}{_TWIN}" for dim in crossed}


def _variance_port(
    inputs: Mapping[str, DatasetPort], parameters: BaseModel,
) -> DatasetPort | tuple[ValidationFailure, ...]:
    assert isinstance(parameters, PairVarianceParameters)
    source = inputs["dataset"]
    over, pair = parameters.over, parameters.pair
    names = _chosen(source, parameters, lambda field: over in field.dims)
    if not names or any(over not in source.variables[name].dims for name in names):
        return _problem("over", "Choose a dimension of a float variable.")
    several = parameters.variable is None and len(names) > 1
    if pair in _taken(source) or (several and pair == VARIABLE_DIM):
        return _problem("pair", f"The input already has {pair}. Choose another name.")
    if several and VARIABLE_DIM in _taken(source):
        return _problem("variable", f"The input already has a field or dimension named {VARIABLE_DIM}. Choose a variable.")
    fields = tuple(source.variables[name] for name in names)
    field = _shared(fields)
    rest = tuple(dim for dim in _union(fields) if dim != over)
    dims = (*((VARIABLE_DIM,) if several else ()), over, pair, *rest)
    coordinates = carried_coordinates(source.coordinates, frozenset((over, *rest)))
    if clash := sorted(_twins(coordinates, {over: pair}).keys() & _taken(source)):
        return _problem("pair", f"The input already has {', '.join(clash)}.")
    named = {VARIABLE_DIM: _VARIABLE_COORDINATE.model_copy(update={"inline_values": names})} if several else {}
    return DatasetPort(
        schema_ids=(VARIANCE_SCHEMA,),
        variables={"variance": FieldDescriptor(
            dims=dims, dtype="float", units=combined_unit(field.units, field.units), label="Variance without the pair",
        )},
        coordinates=coordinates | _twins(coordinates, {over: pair}) | named,
        singleton_dimensions=tuple(dim for dim in source.singleton_dimensions if dim in rest),
        element_sizes={dim: size for dim, size in source.element_sizes.items() if dim in (over, *rest)} | (
            {pair: size} if (size := source.element_sizes.get(over)) is not None else {}
        ) | ({VARIABLE_DIM: len(names)} if several else {}),
    )


def pair_variances(values: np.ndarray, ddof: int) -> np.ndarray:
    """Each column's variance over the units of ``values`` (unit, ...) without the two units of each pair, (unit,
    unit, ...); NaN for a unit with itself."""
    units = values.shape[0]
    centred = values - values.mean(axis=0)
    total, squares = centred.sum(axis=0), np.square(centred).sum(axis=0)
    rest = total - centred[:, None] - centred[None, :]
    left_out = squares - np.square(centred)[:, None] - np.square(centred)[None, :]
    count = units - 2
    variances = _divide(left_out - np.square(rest) / max(count, 1), np.full(rest.shape, float(count - ddof)))
    variances[np.arange(units), np.arange(units)] = np.nan
    return variances


@operation(settings=PairVarianceParameters, label="Variance without the pair")
def variance_without_pair(
    dataset: Annotated[Dataset, _VARIANCE_INPUT],
    params: PairVarianceParameters,
) -> Annotated[Dataset, DatasetOutput(
    "variance", Resolved(VARIANCE_SCHEMA), label="Variance", carries="dataset", resolve=_variance_port,
)]:
    """For each pair of units along ``over``, each float variable's variance over the other units, or the one named's.
    The second unit of each pair is along ``pair``. Several variables are stacked along a ``variable`` dimension."""
    descriptor = dataset.descriptor
    source = dataset_port(dataset, selected=tuple(descriptor.variables))
    port = _variance_port({"dataset": source}, params)
    if isinstance(port, tuple):
        raise OperationParametersInvalid(port)
    names = _chosen(source, params, lambda field: params.over in field.dims)
    dims = port.variables["variance"].dims
    rest = dims[dims.index(params.pair) + 1:]
    shape = tuple(descriptor.dimensions[dim] for dim in (params.over, *rest))
    made = [
        pair_variances(np.broadcast_to(_along(
            np.asarray(dataset.data(name), dtype=np.float64), descriptor.variables[name].dims, (params.over, *rest),
        ), shape), params.ddof)
        for name in names
    ]
    several = params.variable is None and len(names) > 1
    variance = np.stack(made) if several else made[0]
    coordinates = {
        name: Variable.from_field(
            np.asarray(names) if several and name == VARIABLE_DIM else dataset.data(
                name if name in descriptor.coords else params.over if name == params.pair else name.removesuffix(_TWIN),
            ),
            field, field.dims,
        )
        for name, field in port.coordinates.items()
    }
    return Dataset.from_arrays(
        {"variance": Variable.from_field(variance, port.variables["variance"], dims)},
        coords=coordinates, schema_id=VARIANCE_SCHEMA,
    )


def _vector_names(source: DatasetPort, parameters: ProductParameters) -> tuple[str, ...]:
    if parameters.variables is not None:
        return parameters.variables
    return tuple(
        name for name, field in source.variables.items()
        if field.dtype == "float" and {parameters.unit, parameters.over} <= set(field.dims)
    )


def _scale_roles(params: BaseModel) -> tuple[str, ...]:
    assert isinstance(params, ProductParameters)
    return () if params.pair is None else (_SCALE,)


def _product_port(
    inputs: Mapping[str, DatasetPort], parameters: BaseModel,
) -> DatasetPort | tuple[ValidationFailure, ...]:
    assert isinstance(parameters, ProductParameters)
    source = inputs["dataset"]
    unit, over, between = parameters.unit, parameters.over, parameters.between
    names = _vector_names(source, parameters)
    if not names:
        return _problem("variables", "Choose float variables with both the unit dimension and the summed one.")
    if len(set(names)) != len(names) or any(name not in source.variables for name in names):
        return _problem("variables", "Choose distinct variables of the input.")
    fields = tuple(source.variables[name] for name in names)
    if any(field.dtype not in ("float", "int", None) or not {unit, over} <= set(field.dims) for field in fields):
        return _problem("variables", "Choose numeric variables with both the unit dimension and the summed one.")
    if unit == over:
        return _problem("over", "Choose a dimension other than the unit dimension.")
    dims = _union(fields)
    if len(set(between)) != len(between) or any(dim not in dims or dim in (unit, over) for dim in between):
        return _problem("between", "Choose distinct dimensions of the vectors other than the unit and summed ones.")
    several = len(names) > 1
    crossed = (*((VARIABLE_DIM,) if several else ()), *between)
    taken = _taken(source)
    if several and VARIABLE_DIM in taken:
        return _problem("variables", f"The input already has a field or dimension named {VARIABLE_DIM}.")
    if clash := sorted(f"{dim}{_TWIN}" for dim in crossed if f"{dim}{_TWIN}" in taken):
        return _problem("between", f"The input already has {', '.join(clash)}.")
    mapped = tuple(dim for dim in dims if dim not in (unit, over, *between))
    draws = tuple(each.draws for each in counted(source.coordinates, (unit,)).values())
    if overlap := set(draws) & set(dims):
        return _problem("unit", f"The vectors already vary along the draws of their counts, {', '.join(sorted(overlap))}.")
    units = fields[0].units if all(field.units == fields[0].units for field in fields) else None
    product_units = combined_unit(units, units)
    scale = inputs.get(_SCALE)
    if (scale is None) != (parameters.pair is None):
        return _problem("pair", "State the scale's second unit dimension when a scale is wired, and only then.")
    if scale is not None:
        assert parameters.pair is not None
        if counted(scale.coordinates):
            return (ValidationFailure(("inputs", _SCALE), (
                "The scale is resampled. Wire it from before the Resample."
            ), "value_error"),)
        scaled = [field for field in scale.variables.values() if field.dtype in ("float", None)]
        expected = {unit, parameters.pair, over}
        if len(scaled) != 1 or not expected <= set(scaled[0].dims) or set(scaled[0].dims) - expected - set(mapped):
            return (ValidationFailure(("inputs", _SCALE), (
                f"The scale needs one float variable along {unit}, {parameters.pair} and {over}, "
                "and otherwise only along dimensions the vectors are mapped over."
            ), "value_error"),)
        product_units = combined_unit(product_units, scaled[0].units, divide=True)
    coordinates = carried_coordinates(source.coordinates, frozenset((*draws, *crossed, *mapped)))
    named = {VARIABLE_DIM: _VARIABLE_COORDINATE.model_copy(update={"inline_values": names})} if several else {}
    coordinates = coordinates | named
    if clash := sorted(_twins(coordinates, _crossed(crossed)).keys() & taken):
        return _problem("between", f"The input already has {', '.join(clash)}.")
    order = (*draws, *(name for dim in crossed for name in (dim, f"{dim}{_TWIN}")), *mapped)
    sizes = {dim: size for dim, size in source.element_sizes.items() if dim in order} | {
        f"{dim}{_TWIN}": size for dim in crossed if (size := source.element_sizes.get(dim)) is not None
    } | ({VARIABLE_DIM: len(names), f"{VARIABLE_DIM}{_TWIN}": len(names)} if several else {}) | {
        dim: size for dim in (unit, over) if (size := source.element_sizes.get(dim)) is not None
    }
    gram = (*crossed, unit, *(f"{dim}{_TWIN}" for dim in crossed), unit, *mapped)
    working = (gram,) if scale is None else (gram, (unit, unit, over, *mapped))
    return DatasetPort(
        schema_ids=(PRODUCT_SCHEMA,),
        variables={"product": FieldDescriptor(
            dims=order, dtype="float", units=product_units, label="Cross-validated product",
        )},
        coordinates=coordinates | _twins(coordinates, _crossed(crossed)),
        singleton_dimensions=tuple(dim for dim in source.singleton_dimensions if dim in mapped),
        element_sizes=sizes,
        working=working,
    )


_BLOCK = 2 ** 22
"""The most elements of the draws' pair weights, or of their products, formed at once."""


def cross_validated_products(
    vectors: np.ndarray, counts: np.ndarray, scale: np.ndarray | None = None,
) -> np.ndarray:
    """The mean over pairs of different units of the sum over ``c`` of ``a[i] b[j] / scale[i, j]``, for every pair of
    ``vectors`` (vector, unit, c, cell), for each draw of ``counts`` (draw, unit): (draw, vector, vector, cell). A
    unit drawn twice is still one unit, so its products with itself are left out. Each pair of units' products are
    formed once; a draw only reweighs them."""
    if scale is None:
        gram = np.einsum("kicm,ljcm->ijklm", vectors, vectors, optimize=True)
    else:
        gram = np.einsum("kicm,ljcm,ijcm->ijklm", vectors, vectors, 1 / scale, optimize=True)
    units = vectors.shape[1]
    gram[np.arange(units), np.arange(units)] = 0.0
    flat = gram.reshape((units * units, -1))
    counts = counts.astype(np.float64)
    pairs = np.square(counts.sum(axis=1)) - np.square(counts).sum(axis=1)
    block = max(1, _BLOCK // max(flat.shape))
    found = np.concatenate([
        (chosen[:, :, None] * chosen[:, None, :]).reshape((len(chosen), -1)) @ flat
        for chosen in (counts[start:start + block] for start in range(0, len(counts), block))
    ]).reshape((len(counts), *gram.shape[2:]))
    return _divide(found, np.broadcast_to(pairs.reshape(-1, 1, 1, 1), found.shape))


@operation(settings=ProductParameters, label="Cross-validated product", input_roles={"scales": _scale_roles})
def cross_validated_product(
    dataset: Annotated[Dataset, _PRODUCT_INPUT],
    scales: Annotated[Mapping[str, Dataset], _SCALE_INPUT],
    params: ProductParameters,
) -> Annotated[Dataset, DatasetOutput(
    "product", Resolved(PRODUCT_SCHEMA), label="Product", carries="dataset", resolve=_product_port,
)]:
    """For every pair of the vectors named, and of the members of each dimension in ``between``, the mean over pairs
    of different units of their inner product over ``over``, each term divided by the wired scale of its pair of
    units. A counts coordinate of the unit dimension weights each pair of units by the product of their counts, once
    per draw, with the draws first."""
    descriptor = dataset.descriptor
    ports = {"dataset": dataset_port(dataset, selected=tuple(descriptor.variables))}
    if (scale_data := scales.get(_SCALE)) is not None:
        ports[_SCALE] = dataset_port(scale_data, selected=tuple(scale_data.descriptor.variables))
    port = _product_port(ports, params)
    if isinstance(port, tuple):
        raise OperationParametersInvalid(port)
    names = _vector_names(ports["dataset"], params)
    dims = port.variables["product"].dims
    weighted = counted(descriptor.coords, (params.unit,))
    draws = tuple(each.draws for each in weighted.values())
    crossed = params.between
    mapped = dims[len(draws) + 2 * (len(crossed) + (len(names) > 1)):]
    sizes = descriptor.dimensions
    target = (*crossed, params.unit, params.over, *mapped)
    shape = tuple(sizes[dim] for dim in target)
    stacked = np.stack([
        np.broadcast_to(_along(
            np.asarray(dataset.data(name), dtype=np.float64), descriptor.variables[name].dims, target,
        ), shape)
        for name in names
    ])
    cells = prod(sizes[dim] for dim in mapped)
    vectors = stacked.reshape((-1, sizes[params.unit], sizes[params.over], cells))
    if weighted:
        ((name, each),) = weighted.items()
        counts = _along(np.asarray(dataset.data(name)), each.dims, (each.draws, each.counted))
    else:
        counts = np.ones((1, sizes[params.unit]))
    scale = None
    if scale_data is not None:
        assert params.pair is not None
        (scale_name,) = (name for name, field in scale_data.descriptor.variables.items() if field.dtype in ("float", None))
        scale_field = scale_data.descriptor.variables[scale_name]
        scale_target = (params.unit, params.pair, params.over, *mapped)
        scale = np.broadcast_to(_along(
            np.asarray(scale_data.data(scale_name), dtype=np.float64), scale_field.dims, scale_target,
        ), (sizes[params.unit], sizes[params.unit], sizes[params.over], *(sizes[dim] for dim in mapped)))
        scale = scale.reshape((*scale.shape[:3], cells))
    found = cross_validated_products(vectors, counts, scale)
    members = (*((len(names),) if len(names) > 1 else ()), *(sizes[dim] for dim in crossed))
    found = found.reshape((len(counts), *members, *members, *(sizes[dim] for dim in mapped)))
    count = len(members)
    order = (0, *(axis for index in range(count) for axis in (1 + index, 1 + count + index)),
             *range(1 + 2 * count, found.ndim))
    product = found.transpose(order)
    if not draws:
        product = product[0]
    coordinates = {
        name: Variable.from_field(
            np.asarray(names) if name.removesuffix(_TWIN) == VARIABLE_DIM else dataset.data(
                name if name in descriptor.coords else name.removesuffix(_TWIN),
            ),
            field, field.dims,
        )
        for name, field in port.coordinates.items()
    }
    return Dataset.from_arrays(
        {"product": Variable.from_field(product, port.variables["product"], dims)},
        coords=coordinates, schema_id=PRODUCT_SCHEMA,
    )
