"""Unit spellings and canonical magnitudes for authored expressions."""

from dataclasses import dataclass
from math import pi
from types import MappingProxyType

from feedbax.contracts.expression_values import ANGLE, DIMENSIONLESS, LENGTH, TIME, Dimensions


@dataclass(frozen=True)
class Unit:
    dimensions: Dimensions
    scale: float = 1.0


UNITS = MappingProxyType(
    {
        "s": Unit(TIME),
        "ms": Unit(TIME, 0.001),
        "st": Unit(TIME),
        "m": Unit(LENGTH),
        "m/s": Unit(LENGTH.combine(TIME, -1)),
        "cm": Unit(LENGTH, 0.01),
        "mm": Unit(LENGTH, 0.001),
        "rad": Unit(ANGLE),
        "rad/s": Unit(ANGLE.combine(TIME, -1)),
        "°": Unit(ANGLE, pi / 180),
        "kg": Unit(Dimensions(mass=1)),
        "N": Unit(Dimensions(length=1, mass=1, time=-2)),
        "N*m": Unit(Dimensions(length=2, mass=1, time=-2)),
        "Hz": Unit(Dimensions(time=-1)),
        "1": Unit(DIMENSIONLESS),
        "": Unit(DIMENSIONLESS),
    }
)

UNIT_SPELLINGS = MappingProxyType({name: name for name in UNITS if name} | {"deg": "°"})
"""Each text that a number's unit can be typed as, and the unit it is stored and shown as."""


def canonical_unit(dimensions: Dimensions) -> str | None:
    """The registered spelling for a value already expressed in canonical magnitudes."""
    return next((
        name for name, unit in UNITS.items()
        if name and name != "st" and unit.scale == 1 and unit.dimensions == dimensions
    ), None)
