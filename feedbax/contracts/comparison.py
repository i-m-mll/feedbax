"""What `feedbax compare` reports of two outputs."""

from __future__ import annotations

from typing import Literal

from feedbax.contracts.base import StrictModel

DEFAULT_TOLERANCE = 1e-9
"""The relative difference at or below which two outputs agree: both sides computed in float64 from the same float32
values."""

BOUNDS_K = 36.0
"""How many times `1 / sqrt(draws)` a bound of a resampled interval may differ between two outputs, in widths of the
interval: twice the largest difference measured between rlrmp3's bootstraps and their compositions in
`tests/test_resampled_analyses.py`, drawn with independent seeds. Over 10 pairs of seeds at 2,000 draws and 6 at
20,000, that was 17.6 (``training_along_share`` of ``axis_split``, at 20,000), 8.7 for the other share, 4.0 for every
other statistic and 3.2 for ``relative_change``. For a roughly normal spread the difference of two runs is at most 2.0
widths over ``sqrt(draws)``; a share near zero is far from normal, and its difference shrank more slowly than
``1 / sqrt(draws)`` (12.1 at 2,000 draws). At 20,000 draws the limit is 25% of the width."""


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
