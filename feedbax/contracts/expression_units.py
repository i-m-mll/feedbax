"""Unit spellings and canonical magnitudes for authored expressions."""

from dataclasses import dataclass
from math import isclose, pi
import re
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
"""The units a number can be written in."""

UNIT_SPELLINGS = MappingProxyType({name: name for name in UNITS if name} | {"deg": "°"})
"""Each text that a number's unit can be typed as, and the unit it is stored and shown as."""

_BASES = MappingProxyType({
    "length": "m", "mass": "kg", "time": "s", "current": "A", "temperature": "K", "amount": "mol",
    "luminosity": "cd", "angle": "rad",
})
"""The symbol of each base dimension, in the order a composed spelling writes them."""

_SYMBOLS = MappingProxyType(
    {
        spelling: UNITS[name] for spelling, name in UNIT_SPELLINGS.items()
        if name not in ("1", "st") and not set(name) & {"*", "/"}
    }
    | {symbol: Unit(Dimensions(**{dimension: 1})) for dimension, symbol in _BASES.items()}
)
"""The single symbols a composed spelling is made of."""

_FACTOR = re.compile(r"([^*/^]+)(?:\^(-?\d+))?")


def canonical_unit(dimensions: Dimensions) -> str:
    """The spelling of a value already expressed in canonical magnitudes: a registered unit where one has these
    dimensions, else the base symbols, such as ``m^2`` or ``kg/m/s^2``."""
    registered = next((
        name for name, unit in UNITS.items()
        if name and name != "st" and unit.scale == 1 and unit.dimensions == dimensions
    ), None)
    if registered is not None:
        return registered
    powers = [(symbol, getattr(dimensions, name)) for name, symbol in _BASES.items()]
    above = "*".join(symbol + (f"^{power}" if power != 1 else "") for symbol, power in powers if power > 0)
    below = "".join(f"/{symbol}" + (f"^{-power}" if power != -1 else "") for symbol, power in powers if power < 0)
    return (above or "1") + below


def unit_of(text: str) -> Unit | None:
    """The unit a field's ``units`` names: any spelling a number's unit can be typed as, or symbols joined by ``*``
    and ``/`` with whole powers, as ``canonical_unit`` writes them. None for any other text."""
    if (unit := UNITS.get(UNIT_SPELLINGS.get(text, text))) is not None:
        return unit
    parts = re.split(r"([*/])", text)
    dimensions, scale = DIMENSIONLESS, 1.0
    for index in range(0, len(parts), 2):
        sign = -1 if index and parts[index - 1] == "/" else 1
        if index == 0 and parts[0] == "1" and len(parts) > 1:
            continue
        match = _FACTOR.fullmatch(parts[index])
        if match is None or (symbol := _SYMBOLS.get(match[1])) is None:
            return None
        power = sign * int(match[2] or 1)
        dimensions, scale = dimensions.combine(symbol.dimensions, power), scale * symbol.scale**power
    return Unit(dimensions, scale)


def combined_unit(first: str | None, second: str | None, *, divide: bool = False) -> str | None:
    """The unit of the product, or with ``divide`` the quotient, of two fields' units, as the numbers are stored; None
    when it cannot be stated truly, which is never dimensionless. Both read at scale 1, it is ``canonical_unit`` of
    the combined dimensions. Otherwise it is the two spellings joined, when ``unit_of`` reads that text back with the
    dimensions and scale of the combination. A unit that is not read gives None."""
    if first is None or second is None or (left := unit_of(first)) is None or (right := unit_of(second)) is None:
        return None
    sign = -1 if divide else 1
    dimensions = left.dimensions.combine(right.dimensions, sign)
    scale = left.scale * right.scale**sign
    if left.scale == 1 and right.scale == 1:
        return canonical_unit(dimensions)
    text = f"{first}{'/' if divide else '*'}{second}"
    joined = unit_of(text)
    if joined is None or joined.dimensions != dimensions or not isclose(joined.scale, scale, rel_tol=1e-12):
        return None
    return text
