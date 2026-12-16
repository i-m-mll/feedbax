"""What `feedbax compare` reports of two outputs."""

from __future__ import annotations

from typing import Literal

from feedbax.contracts.base import StrictModel

DEFAULT_TOLERANCE = 1e-9
"""The relative difference at or below which two outputs agree: both sides computed in float64 from the same float32
values."""


class DimensionMatch(StrictModel):
    """How the members of a dimension both outputs have were matched."""

    name: str
    by: Literal["coordinates", "position"]
    coordinates: list[str]
    """The text, integer and boolean coordinates whose values identify a member; none when matched by position."""
    members: int
    """The members compared."""


class DroppedDimension(StrictModel):
    """A dimension of size one that only one output has."""

    name: str
    side: Literal["first", "second"]


class FieldComparison(StrictModel):
    """One variable or coordinate, compared where both outputs have it."""

    name: str
    """The name the two outputs share after the map."""
    label: str
    kind: Literal["numeric", "exact"] | None = None
    """Numeric when either side is floating point, exact otherwise; none when the field could not be compared."""
    cells: int = 0
    max_absolute: float | None = None
    """The largest absolute difference over the cells finite on both sides."""
    scale: float | None = None
    """The largest absolute value over those cells, of either output."""
    relative: float | None = None
    """``max_absolute`` over ``scale``; zero when both are zero."""
    cell: dict[str, int] = {}
    """The position in the first output, along each dimension, of the cell of the largest difference; for an exact
    field, of its first difference."""
    members: dict[str, str] = {}
    """The values of the coordinates that identify that cell's member of each dimension matched by coordinates."""
    problems: list[str] = []
    passed: bool


class Comparison(StrictModel):
    tolerance: float
    passed: bool
    dimensions: list[DimensionMatch]
    dropped: list[DroppedDimension]
    fields: list[FieldComparison]
    problems: list[str]
    """What stops the outputs from lining up, apart from any one field."""
