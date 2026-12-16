"""The unit of a quotient or product of two fields' units, which must be true of the numbers as stored."""

import pytest

from feedbax.contracts.expression_units import combined_unit


@pytest.mark.parametrize(("first", "second", "divide", "expected"), [
    ("m", "s", True, "m/s"),
    ("m", "m/s", True, "s"),
    ("m/s", "s", False, "m"),
    ("m", "m", True, "1"),
    ("N", "m", False, "N*m"),
    ("m", "1", True, "m"),
    ("m", "ms", True, "m/ms"),
    ("°", "s", True, "°/s"),
    ("m/s", "ms", False, "m/s*ms"),
    ("ms", "m/s", True, None),
    ("m", None, True, None),
    (None, "s", False, None),
    ("m", "furlong", True, None),
])
def test_a_combined_unit_is_stated_only_when_it_reads_back_as_the_combination(first, second, divide, expected):
    assert combined_unit(first, second, divide=divide) == expected
