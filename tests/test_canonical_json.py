"""Cross-language canonical JSON contract and migration checks."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import rfc8785
from hypothesis import given, settings, strategies as st

from feedbax.contracts.canonical_json import (
    CANONICAL_JSON_V2,
    CanonicalJsonError,
    canonical_json_v1_bytes,
    canonical_json_v2_bytes,
)
from feedbax.contracts.manifest import canonical_json_bytes


VECTOR_PATH = Path(__file__).resolve().parents[1] / "tests/fixtures/canonical_json_v2.json"


class _UnsupportedLeaf:
    pass


def _special_value(name: str) -> object:
    if name == "nan":
        return math.nan
    if name == "positive_infinity":
        return math.inf
    if name == "negative_infinity":
        return -math.inf
    if name == "non_string_key":
        return {1: "value"}
    if name == "unsupported_leaf":
        return {"leaf": _UnsupportedLeaf()}
    if name == "array_cycle":
        value: list[object] = []
        value.append(value)
        return value
    raise AssertionError(f"unknown canonical JSON conformance special value: {name}")


def _vector_value(case: dict[str, Any]) -> object:
    input_spec = case["input"]
    if input_spec["form"] == "json":
        return input_spec["value"]
    return _special_value(input_spec["name"])


def test_canonical_json_v2_language_neutral_conformance_vector() -> None:
    vector = json.loads(VECTOR_PATH.read_text(encoding="utf-8"))
    assert vector["schema_id"] == "feedbax.conformance.canonical_json_v2"
    assert vector["schema_version"] == "feedbax.conformance.canonical_json_v2.v1"
    assert vector["algorithm"] == CANONICAL_JSON_V2
    observed_case_ids: set[str] = set()
    for case in vector["cases"]:
        case_id = case["case_id"]
        assert case_id not in observed_case_ids
        observed_case_ids.add(case_id)
        value = _vector_value(case)
        if "expected_utf8_hex" in case:
            assert canonical_json_v2_bytes(value).hex() == case["expected_utf8_hex"], case_id
            continue
        with pytest.raises(CanonicalJsonError) as exc_info:
            canonical_json_v2_bytes(value)
        assert exc_info.value.code.value == case["expected_error"], case_id


def test_canonical_json_v1_bytes_are_permanently_unchanged() -> None:
    value = {
        "é": "é",
        "float": 1.0,
        "negative_zero": -0.0,
        "non_finite": math.nan,
    }
    expected = (
        b'{"float":1.0,"negative_zero":-0.0,"non_finite":NaN,'
        b'"\\u00e9":"\\u00e9"}'
    )
    assert canonical_json_v1_bytes(value) == expected
    assert canonical_json_bytes(value) == expected


_FLOAT_EDGES = (
    1e-7, 1e-6, 9.999999999999999e-7, 1e21, 9.999999999999999e20, 1e20, 123456789012345680000.0, 1.0, 2.0**53, -0.0,
    5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, 0.1, 1 / 3,
)
_KEYS = st.text(st.characters(exclude_categories=("Cs",)), max_size=4) | st.sampled_from(
    ("a", "b", "\x00", "\x1f", "\u007f", "é", "", "\U0001f600", "\U00010000", "￿"),
)
_SCALARS = (
    st.none() | st.booleans() | st.integers(-(2**53 - 1), 2**53 - 1)
    | st.floats(allow_nan=False, allow_infinity=False) | st.integers(-(2**70), 2**70).map(float)
    | st.sampled_from(_FLOAT_EDGES + tuple(-number for number in _FLOAT_EDGES))
    | st.text(st.characters(exclude_categories=("Cs",)))
)
_VALUES = st.recursive(
    _SCALARS, lambda children: st.lists(children, max_size=5) | st.dictionaries(_KEYS, children, max_size=5),
    max_leaves=40,
)


@settings(max_examples=2000, deadline=None)
@given(_VALUES)
def test_canonical_json_v2_spells_rfc8785(value: object) -> None:
    assert canonical_json_v2_bytes(value) == rfc8785.dumps(value)
