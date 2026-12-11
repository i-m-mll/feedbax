"""The strict JSON readers agree with the standard ones, except that a repeated member name refuses.

``json.loads`` and Pydantic keep the last value of a repeated object member and say nothing. Where Feedbax
reads an authority document, a repeated member states two values for one fact, so the strict readers refuse
it and name where it is.
"""

from __future__ import annotations

import json
import math

import pytest
from pydantic import BaseModel, ValidationError

from feedbax.contracts.base import Provenance
from feedbax.contracts.manifest import TrainingRunManifest, load_manifest_bytes
from feedbax.contracts.strict_json import DuplicateJsonKeyError, strict_json_loads, strict_model_validate_json


def _outcome(load, document):
    try:
        value = load(document)
    except json.JSONDecodeError as error:
        return type(error)
    # Equality misses a reordered mapping (Feedbax hashes re-serializations of parsed documents) and is false for NaN.
    return json.dumps(value), repr(value)


@pytest.mark.parametrize(
    "document",
    [
        "null",
        "1e3",
        '{"a": [1, 2, {"b": null}], "c": {"d": {"e": []}}}',
        '{"outer": {"same": 1}, "other": {"same": 2}, "list": [{"same": 3}, {"same": 4}]}',
        '{"unicode": "\\u00e9\\u4e2d", "esc": "a\\"b", "": {"": 1}}',
        '{"a": 1e400, "b": -0.0, "c": 12345678901234567890}',
        '{"loss": NaN, "high": Infinity, "low": -Infinity}',
        '  \n\t{"a": 1}\n  ',
        b'{"a": {"b": [1, 2, 3]}}',
        bytearray(b'{"a": 1}'),
        '{"a": 1} trailing',
        "{'a': 1}",
        '{"a": 1,}',
        "",
    ],
)
def test_strict_loads_agrees_with_json_loads_without_a_repeated_member(document):
    """Caught: a strict reader that changes a value, its order, or what it refuses."""
    assert _outcome(strict_json_loads, document) == _outcome(json.loads, document)


@pytest.mark.parametrize(
    ("document", "json_path", "key"),
    [
        ('{"a": 1, "b": 2, "a": 3}', "$.a", "a"),
        ('{"rows": [{"ok": 1}, {"id": "a", "id": "b"}]}', "$.rows[1].id", "id"),
        ('{"n": {"m": [0, {"p": [{"q": 1, "q": 2}]}]}}', "$.n.m[1].p[0].q", "q"),
        ('{"a b": 1, "a b": 2}', '$["a b"]', "a b"),
        ('{"": 1, "": 2}', '$[""]', ""),
        ('{"first": {"a": 1, "a": 2}, "second": {"b": 1, "b": 2}}', "$.first.a", "a"),
    ],
)
def test_a_repeated_member_refuses_at_its_path(document, json_path, key):
    """Caught: a duplicate missed at some depth, or reported at the wrong place; a caller catching ValueError misses it."""
    with pytest.raises(DuplicateJsonKeyError) as refused:
        strict_json_loads(document, ref="some-manifest.json")
    assert isinstance(refused.value, ValueError)
    assert (refused.value.json_path, refused.value.key, refused.value.ref) == (json_path, key, "some-manifest.json")


def test_load_manifest_bytes_refuses_a_manifest_that_states_its_id_twice():
    """Caught: a real reader that parses authority documents permissively."""
    raw = TrainingRunManifest(id="train:strict-json", status="completed", provenance=Provenance(parents=[])).model_dump_json(
        exclude_none=True
    ).encode()
    assert load_manifest_bytes(raw).id == "train:strict-json"
    duplicated = b'{"id": "train:decoy",' + raw[1:]
    assert json.loads(duplicated)["id"] == "train:strict-json"
    with pytest.raises(DuplicateJsonKeyError) as refused:
        load_manifest_bytes(duplicated)
    assert refused.value.json_path == "$.id"


class _Text(BaseModel):
    value: str


class _Number(BaseModel):
    value: float


@pytest.mark.parametrize(
    ("model", "document"),
    [
        (_Text, '{"value":"\\ud800"}'),
        (_Text, '{"value":"ok"} trailing'),
        (_Number, '{"value":NaN}'),
        (_Number, '{"value":-Infinity}'),
    ],
)
def test_strict_model_reader_agrees_with_pydantic_without_a_repeated_member(model, document):
    """Caught: a strict model reader that changes Pydantic's errors or its non-finite numbers."""

    def outcome(read):
        try:
            value = read(document).value
        except ValidationError as error:
            return error.errors()
        return "nan" if math.isnan(value) else value

    assert outcome(lambda raw: strict_model_validate_json(model, raw)) == outcome(model.model_validate_json)


def test_strict_model_reader_refuses_a_repeated_member():
    with pytest.raises(DuplicateJsonKeyError):
        strict_model_validate_json(_Text, '{"value":"first","value":"second"}')
