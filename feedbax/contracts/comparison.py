"""What `feedbax compare` reports of two outputs."""

from __future__ import annotations

from typing import Literal

from feedbax.contracts.base import StrictModel

DEFAULT_TOLERANCE = 1e-9
"""The relative difference at or below which two outputs agree: both sides computed in float64 from the same float32
values."""

BOUNDS_K = 6.0
"""How many times `1 / sqrt(draws)` a bound of a resampled interval may differ between two outputs, in widths of the
interval. For a percentile interval from ``B`` independent draws of a roughly normal spread, the standard deviation of
one bound is the standard error of a quantile, ``sqrt(p (1 - p) / B) / f(q)``, which is between 1.0 and 1.4 widths over
``sqrt(B)`` for confidences from 0.68 to 0.99. The difference of two independent runs has root-two times that, at most
2.0 widths over ``sqrt(B)``; 6 is three of those standard deviations. At 20,000 draws it is 4.2% of the width.
Provisional: set from the largest difference seen in the composed equalities."""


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
    """``max_absolute`` over ``scale``; zero when both are zero. For a bound or spread, the largest over the cells of the
    absolute difference over that cell's width or value, and ``scale`` is the width or value at that cell."""
    tolerance: float | None = None
    """The largest ``relative`` at which the field passes: the comparison's tolerance, or for a bound or spread, the
    limit from its draws."""
    scaled_by: str | None = None
    """What the difference was divided by: the largest value of either output, the width of an interval between two
    named fields, or a spread's own value."""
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
