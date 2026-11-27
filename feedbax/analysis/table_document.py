"""Render a dataset table into the formatted text shared by all readers."""

from collections.abc import Mapping
from itertools import product
from math import isnan

import numpy as np

from feedbax.analysis.dataset_selection import DatasetViewSource, replicate_names, select_positions
from feedbax.contracts.figure_document import VariableBinding, coordinate_dimension
from feedbax.contracts.table_document import (
    TableBindingError, TableContent, TableContentColumn, TableDocument,
    table_default_format, table_field_dtype, table_header, validate_table_bindings,
)
from feedbax.dataset import Dataset


def _format_cell(value: object, specifier: str | None) -> str:
    if value is None or type(value) is float and isnan(value):
        return "—"
    if type(value) is float and specifier is not None:
        return format(value, specifier)
    return str(value)


def render_table(
    table: TableDocument, dataset: Dataset, *, names: Mapping[str, Mapping[str, str]],
) -> TableContent:
    descriptor = dataset.descriptor
    validate_table_bindings(table, descriptor)
    source = DatasetViewSource(dataset, descriptor, replicate_names(dataset) | dict(names))
    common = select_positions(source, table.select, {}, {})
    row_positions = [common.get(dim, range(descriptor.dimensions[dim])) for dim in table.rows]
    headers = []
    output = []
    for index, column in enumerate(table.columns):
        encoding = column.value
        name = encoding.variable if isinstance(encoding, VariableBinding) else encoding
        field = descriptor.field(name)
        array = source.read(name)
        dtype = (
            "float" if array.dtype.kind == "f" else "int" if array.dtype.kind in "iu"
            else table_field_dtype(field)
        )
        default_format = table_default_format(dtype)
        if column.format is not None and default_format is None:
            raise TableBindingError(f"columns.{index}.format", "Number format requires a floating-point field.")
        own = encoding.select if isinstance(encoding, VariableBinding) else {}
        selected = select_positions(source, own, common, {})
        local_dimensions = {coordinate_dimension(descriptor.coords[name], descriptor.dimensions) for name in own}
        fixed = {}
        for dim in field.dims:
            if dim in table.rows and dim not in local_dimensions:
                continue
            indices = selected[dim]
            if len(indices) != 1:
                raise TableBindingError(f"columns.{index}.value", f"Select exactly one value of {dim!r}.")
            fixed[dim] = indices[0]
        headers.append(TableContentColumn(
            header=column.header or table_header(name, field), numeric=dtype in ("float", "int"),
        ))
        output.append((name, field.dims, array, column.format or default_format, fixed))

    rows = []
    for indices in product(*row_positions):
        positions = dict(zip(table.rows, indices, strict=True))
        cells = []
        for name, dims, array, specifier, fixed in output:
            location = positions | fixed
            value = array[tuple(location[dim] for dim in dims)]
            if isinstance(value, np.generic):
                value = value.item()
            cells.append(_format_cell(source.printed(name, value), specifier))
        rows.append(tuple(cells))
    return TableContent(columns=tuple(headers), rows=tuple(rows))
