"""Ordered authored blocks for a report composed from saved products."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, StrictStr, ValidationError, field_validator
from pydantic_core import PydanticCustomError

from feedbax.contracts.base import StrictModel
from feedbax.contracts.project_inputs import NonemptyText, ProjectName


REPORT_DOCUMENT_SCHEMA_ID = "feedbax.report_document.v1"
ReportCompleteness = Literal["complete", "allow_omissions"]
ReportRepeatLayout = Literal["stacked", "side_by_side"]


class ReportText(StrictModel):
    markdown: StrictStr

    @field_validator("markdown")
    @classmethod
    def _nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Report Markdown must contain text.")
        return value


class ReportRepeat(StrictModel):
    """One view per run of the block's role, each named by its value on ``axis``."""

    axis: NonemptyText
    layout: ReportRepeatLayout = "stacked"


class ReportFigure(StrictModel):
    figure: ProjectName
    caption: NonemptyText | None = None
    repeat: ReportRepeat | None = Field(default=None, exclude_if=lambda value: value is None)


class ReportTable(StrictModel):
    table: ProjectName
    caption: NonemptyText | None = None
    repeat: ReportRepeat | None = Field(default=None, exclude_if=lambda value: value is None)


type ReportBlock = ReportText | ReportFigure | ReportTable
type ReportProductKind = Literal["figure", "table"]


def _refusal(kind: str, message: str, loc: tuple[int | str, ...], value: object) -> ValidationError:
    return ValidationError.from_exception_data("Report blocks", [{
        "type": PydanticCustomError(kind, message), "loc": loc, "input": value,
    }])


def _product_roles(blocks: tuple[ReportBlock, ...]) -> dict[ProjectName, ReportProductKind]:
    roles: dict[ProjectName, ReportProductKind] = {}
    repeats: dict[ProjectName, str | None] = {}
    for index, block in enumerate(blocks):
        if isinstance(block, ReportFigure):
            role, kind = block.figure, "figure"
        elif isinstance(block, ReportTable):
            role, kind = block.table, "table"
        else:
            continue
        if roles.setdefault(role, kind) != kind:
            raise _refusal(
                "conflicting_report_role", "A Report role cannot supply both a figure and a table.", (index, kind), role,
            )
        axis = block.repeat.axis if block.repeat is not None else None
        if repeats.setdefault(role, axis) != axis:
            raise _refusal(
                "conflicting_report_repeat", "Every block that places a view repeats it over the same axis.",
                (index, "repeat", "axis") if axis is not None else (index, kind), role,
            )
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

    @property
    def repeats(self) -> dict[ProjectName, str]:
        """The axis each repeated role draws one view per run of."""
        return {
            block.figure if isinstance(block, ReportFigure) else block.table: block.repeat.axis
            for block in self.blocks
            if isinstance(block, ReportFigure | ReportTable) and block.repeat is not None
        }
