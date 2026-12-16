"""Authored tabular views and their formatted contents."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, StringConstraints, model_validator

from feedbax.contracts.base import SharedModel, StrictModel
from feedbax.contracts.dataset import CoordinateScalar, DatasetDescriptor, FieldDType, FieldDescriptor, Name
from feedbax.contracts.figure_document import (
    STEP_VALUE_STATED, Encoding, IndexSelection, Selection, VariableBinding, coordinate_dimension,
)
from feedbax.contracts.operation import DatasetPort
from feedbax.contracts.project_inputs import NonemptyText
from feedbax.contracts.request_refs import ContentRef
from feedbax.contracts.step_numbers import STEP_LABELS, StepLabel


TABLE_ROLE = "table"
TABLE_MEDIA_TYPE = "application/vnd.feedbax.table+json"
DEFAULT_TABLE_NUMBER_FORMAT = ".3g"
NumberFormat = Annotated[str, StringConstraints(pattern=r"^\.(\d|1\d)[efg%]$")]


class TableColumn(StrictModel):
    value: Encoding
    header: NonemptyText | None = None
    format: NumberFormat | None = None


class StoredTable(StrictModel):
    rows: tuple[Name, ...] = Field(min_length=1)
    columns: tuple[TableColumn, ...] = Field(min_length=1)
    select: dict[Name, Selection] = Field(default_factory=dict)


class TableDocument(StoredTable):
    dataset: Name


class TablePort(SharedModel):
    kind: Literal["table"] = "table"


class StoredTableContentColumn(StrictModel):
    field: Name
    dtype: FieldDType | None = Field(default=None, exclude_if=lambda value: value is None)
    units: str | None = Field(default=None, exclude_if=lambda value: value is None)
    step: StepLabel | None = Field(default=None, exclude_if=lambda value: value is None)
    """The step label whose numbers the column holds, where the column is not named by it."""

    @property
    def step_label(self) -> StepLabel | None:
        if self.step is not None or self.dtype != "int" or self.units is not None:
            return self.step
        return next((label for label in STEP_LABELS if label == self.field), None)


class StoredTableContent(StrictModel):
    """The values selected by a Table request, before applying display names or formats."""

    columns: tuple[StoredTableContentColumn, ...]
    rows: tuple[tuple[CoordinateScalar, ...], ...]

    @model_validator(mode="after")
    def _column_count(self) -> StoredTableContent:
        if any(len(row) != len(self.columns) for row in self.rows):
            raise ValueError("Every row requires one cell per table column.")
        return self


class TableContentColumn(StrictModel):
    header: str
    numeric: bool


class TableContent(StrictModel):
    columns: tuple[TableContentColumn, ...]
    rows: tuple[tuple[str, ...], ...]

    @model_validator(mode="after")
    def _column_count(self) -> TableContent:
        if any(len(row) != len(self.columns) for row in self.rows):
            raise ValueError("Every row requires one cell per table column.")
        return self


class TableProduct(StrictModel):
    content: ContentRef

    @model_validator(mode="after")
    def _check_product(self) -> TableProduct:
        if self.content.tree or self.content.size == 0 or self.content.media_type != TABLE_MEDIA_TYPE:
            raise ValueError("A table requires a nonempty table JSON content object.")
        return self


class TableBindingError(ValueError):
    def __init__(self, path: str, detail: str):
        super().__init__(detail)
        self.path = path


def table_header(name: str, field: FieldDescriptor) -> str:
    heading = field.label or name.replace("_", " ").capitalize()
    return f"{heading} ({field.units})" if field.units and field.units != "1" else heading


def table_field_dtype(field: FieldDescriptor) -> FieldDType | None:
    if field.dtype is not None or field.inline_values is None:
        return field.dtype
    types = {type(value) for value in field.inline_values if value is not None}
    kinds: dict[type, FieldDType] = {bool: "bool", int: "int", float: "float", str: "text"}
    return kinds.get(types.pop()) if len(types) == 1 else None


def table_default_format(dtype: FieldDType | None) -> NumberFormat | None:
    return DEFAULT_TABLE_NUMBER_FORMAT if dtype == "float" else None


def _selected_dimensions(
    select: dict[str, Selection], coordinates: dict[str, FieldDescriptor], sizes: dict[str, int], path: str,
) -> set[str]:
    dimensions = set()
    for name in select:
        field = coordinates.get(name)
        if field is None or (dimension := coordinate_dimension(field, sizes)) is None:
            raise TableBindingError(f"{path}.{name}", f"Choose a one-dimensional coordinate for {name!r}.")
        if field.step is not None and not isinstance(select[name], IndexSelection):
            raise TableBindingError(f"{path}.{name}", STEP_VALUE_STATED)
        dimensions.add(dimension)
    return dimensions


def validate_table_bindings(
    table: StoredTable, schema: DatasetPort | DatasetDescriptor, *, stacked: tuple[str, ...] = (),
) -> None:
    """Check the shape of the row rule and each scalar column from the dataset's declaration."""
    coordinates = schema.coords if isinstance(schema, DatasetDescriptor) else schema.coordinates
    sizes = schema.dimensions if isinstance(schema, DatasetDescriptor) else {}
    fields = schema.variables | coordinates
    rows = set()
    for index, dimension in enumerate(table.rows):
        path = f"rows.{index}"
        if dimension not in schema.dimensions:
            raise TableBindingError(path, f"No dataset dimension {dimension!r}.")
        if dimension in rows:
            raise TableBindingError(path, f"Rows already include {dimension!r}.")
        rows.add(dimension)
    selected = _selected_dimensions(table.select, coordinates, sizes, "select")
    for index, column in enumerate(table.columns):
        path = f"columns.{index}"
        encoding = column.value
        name = encoding if isinstance(encoding, str) else encoding.variable
        if (field := fields.get(name)) is None:
            raise TableBindingError(f"{path}.value", f"No dataset field {name!r}.")
        own = (
            _selected_dimensions(encoding.select, coordinates, sizes, f"{path}.value.select")
            if isinstance(encoding, VariableBinding) else set()
        )
        dimensions = dict.fromkeys((*stacked, *field.dims)) if name in schema.variables else field.dims
        if missing := tuple(dim for dim in dimensions if dim not in rows | selected | own):
            labels = ", ".join(
                (coordinate.label or dim) if (coordinate := coordinates.get(dim)) is not None else dim
                for dim in missing
            )
            raise TableBindingError(
                f"{path}.value", f"{table_header(name, field)} varies over {labels}. Add to Rows or select one.",
            )
        if column.format is not None and table_field_dtype(field) not in (None, "float"):
            raise TableBindingError(f"{path}.format", "Number format requires a floating-point field.")
