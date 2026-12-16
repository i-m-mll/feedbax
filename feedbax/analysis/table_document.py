"""Select table values and project them for Studio and Reports."""

from collections.abc import Mapping
from itertools import product
from math import isnan

import numpy as np

from feedbax.analysis.dataset_selection import DatasetViewSource, replicate_names, select_positions
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.studio_figure import FigureNames
from feedbax.contracts.figure_document import VariableBinding, coordinate_dimension
from feedbax.contracts.table_document import (
    StoredTableContent, StoredTableContentColumn, TableBindingError, TableContent, TableContentColumn, TableDocument,
    table_default_format, table_field_dtype, table_header, validate_table_bindings,
)
from feedbax.dataset import Dataset


def _format_cell(value: object, specifier: str | None) -> str:
    if value is None or type(value) is float and isnan(value):
        return "—"
    if type(value) is float and specifier is not None:
        return format(value, specifier)
    return str(value)


def evaluate_table(
    table: TableDocument, dataset: Dataset, *, names: Mapping[str, Mapping[str, str]],
) -> StoredTableContent:
    descriptor = dataset.descriptor
    validate_table_bindings(table, descriptor)
    source = DatasetViewSource(dataset, descriptor, replicate_names(dataset) | dict(names))
    common = select_positions(source, table.select, {}, {})
    row_positions = [common.get(dim, range(descriptor.dimensions[dim])) for dim in table.rows]
    columns = []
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
        columns.append(StoredTableContentColumn(
            field=name, dtype=dtype, units=field.units, step=field.step if field.step != name else None,
        ))
        output.append((field.dims, array, fixed))

    rows = []
    for indices in product(*row_positions):
        positions = dict(zip(table.rows, indices, strict=True))
        cells = []
        for dims, array, fixed in output:
            location = positions | fixed
            value = array[tuple(location[dim] for dim in dims)]
            if isinstance(value, np.generic):
                value = value.item()
            if type(value) is float:
                if isnan(value):
                    value = None
                elif np.isinf(value):
                    value = str(value)
            cells.append(value)
        rows.append(tuple(cells))
    return StoredTableContent(columns=tuple(columns), rows=tuple(rows))


def project_table(
    stored: StoredTableContent, table: TableDocument, names: FigureNames, *, own_names: Mapping[str, Mapping[str, str]],
) -> TableContent:
    """Apply the producer's formats and the names supplied by the current reader. A step field's values are named by
    ``own_names``, the names the table's own request states."""
    columns = []
    formats = []
    labels = []
    for column, authored in zip(stored.columns, table.columns, strict=True):
        field = column.field
        expected = authored.value.variable if isinstance(authored.value, VariableBinding) else authored.value
        if field != expected:
            raise ValueError("The stored table columns do not match the Table request.")
        step = column.step_label
        member_names = own_names[step] if step is not None else names.coordinates.get(field, {})
        columns.append(TableContentColumn(
            header=(authored.header or names.axes.get(field)
                    or table_header(field, FieldDescriptor(dims=(), units=column.units))),
            numeric=column.dtype in ("float", "int") and not member_names,
        ))
        formats.append(authored.format or table_default_format(column.dtype))
        labels.append(member_names)

    rows = []
    for row in stored.rows:
        cells = []
        for value, column, specifier, member_names in zip(row, stored.columns, formats, labels, strict=True):
            if column.dtype == "float" and value is not None:
                value = float(value)
            if value is not None and (column.step_label is not None or str(value) in member_names):
                value = member_names[str(value)]
            cells.append(_format_cell(value, specifier))
        rows.append(tuple(cells))
    return TableContent(columns=tuple(columns), rows=tuple(rows))
