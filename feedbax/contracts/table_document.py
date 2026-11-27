"""Authored tabular views and their formatted contents."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, StringConstraints, model_validator

from feedbax.contracts.base import StrictModel
from feedbax.contracts.dataset import Name
from feedbax.contracts.figure_document import Encoding, Selection
from feedbax.contracts.project_inputs import NonemptyText
from feedbax.contracts.request_refs import ContentRef


TABLE_ROLE = "table"
TABLE_MEDIA_TYPE = "application/vnd.feedbax.table+json"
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


class TablePort(StrictModel):
    kind: Literal["table"] = "table"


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
