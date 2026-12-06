from __future__ import annotations

import math

import pytest

from feedbax.contracts.spec_storage import training_spec_canonical_bytes


def test_canonical_bytes_normalize_numbers_and_refuse_ambiguous_values() -> None:
    left = {"x": 1e-5, "nested": {"value": 2}, "zero": -0.0}
    right = {"nested": {"value": 2}, "x": 0.00001, "zero": 0.0}

    assert training_spec_canonical_bytes(left) == training_spec_canonical_bytes(right)
    assert training_spec_canonical_bytes({"large": 2**80}) == f'{{"large":{2**80}}}'.encode()
    assert b"e-" in training_spec_canonical_bytes({"small": 1e-100})
    assert training_spec_canonical_bytes({"integer": 2}) != training_spec_canonical_bytes(
        {"integer": 2.0}
    )
    with pytest.raises(TypeError, match="keys must all be strings"):
        training_spec_canonical_bytes({1: "integer", "1": "string"})
    for value in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            training_spec_canonical_bytes({"value": value})
