"""Ordered authored blocks for a report composed from saved products."""

from __future__ import annotations

from typing import Literal

from pydantic import StrictStr, ValidationError, field_validator
from pydantic_core import PydanticCustomError

from feedbax.contracts.base import StrictModel
from feedbax.contracts.project_inputs import NonemptyText, ProjectName


REPORT_DOCUMENT_SCHEMA_ID = "feedbax.report_document.v1"
ReportCompleteness = Literal["complete", "allow_omissions"]


class ReportText(StrictModel):
    markdown: StrictStr

    @field_validator("markdown")
    @classmethod
    def _nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Report Markdown must contain text.")
        return value


class ReportFigure(StrictModel):
    figure: ProjectName
    caption: NonemptyText | None = None


class ReportTable(StrictModel):
    table: ProjectName
    caption: NonemptyText | None = None


type ReportBlock = ReportText | ReportFigure | ReportTable
type ReportProductKind = Literal["figure", "table"]


def _product_roles(blocks: tuple[ReportBlock, ...]) -> dict[ProjectName, ReportProductKind]:
    roles: dict[ProjectName, ReportProductKind] = {}
    for index, block in enumerate(blocks):
        if isinstance(block, ReportFigure):
            role, kind = block.figure, "figure"
        elif isinstance(block, ReportTable):
            role, kind = block.table, "table"
        else:
            continue
        if roles.setdefault(role, kind) != kind:
            raise ValidationError.from_exception_data("Report blocks", [{
                "type": PydanticCustomError(
                    "conflicting_report_role", "A Report role cannot supply both a figure and a table.",
                ),
                "loc": (index, kind),
                "input": role,
            }])
    return roles


class ReportDocument(StrictModel):
    """A report's order and captions, independent of product custody."""

    schema_version: Literal["feedbax.report_document.v1"] = REPORT_DOCUMENT_SCHEMA_ID
    title: NonemptyText
    blocks: tuple[ReportBlock, ...]
    completeness: ReportCompleteness = "complete"

    @field_validator("blocks")
    @classmethod
    def _unique_role_kinds(cls, blocks: tuple[ReportBlock, ...]) -> tuple[ReportBlock, ...]:
        _product_roles(blocks)
        return blocks

    @property
    def product_roles(self) -> dict[ProjectName, ReportProductKind]:
        return _product_roles(self.blocks)
