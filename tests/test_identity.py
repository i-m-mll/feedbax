"""Content keys stay the same while identity lookups are dropped; a payload read again is not walked for its text,
and a non-string key is refused on every read."""

import pytest
from pydantic import BaseModel, ConfigDict

from feedbax.contracts import identity
from feedbax.contracts.canonical_json import CanonicalJsonError
from feedbax.contracts.identity import content_key, read_payload
from feedbax.planner.compile_counts import counting


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)

    value: int


def test_values_held_for_identity_lookup_overflowing_keep_every_content_its_key(monkeypatch):
    """Caught: dropping the objects held for lookup by identity also drops contents, so a cache keyed earlier misses."""
    monkeypatch.setattr(identity, "_HELD_LIMIT", 8)
    before = content_key({"document": [1, 2]})
    for value in range(64):
        content_key(_Frozen(value=value))
    assert content_key({"document": [1, 2]}) == before


def test_a_payload_read_again_is_not_walked_for_its_text_and_unspellable_text_is_refused():
    """Caught: every read of an already read payload walks it again, or a lone surrogate or non-string key is read."""

    class _Read(BaseModel):
        model_config = ConfigDict(frozen=True)

        names: dict[str, str]

    payload = {"names": {"a": "b"}}
    first = read_payload(_Read, payload)
    with counting("feedbax.contracts.canonical_json:refuse_unspellable_text") as counts:
        again = read_payload(_Read, {"names": {"a": "b"}})
    assert again is first and counts["refuse_unspellable_text"].calls == 0
    for unspellable in ({"names": {"a": "\ud800"}}, {"names": {1: "b"}}):
        with pytest.raises(CanonicalJsonError):
            read_payload(_Read, unspellable)


def test_a_non_string_key_is_refused_whether_or_not_its_spelling_was_read():
    """Caught: a payload with the key ``1`` is read as the value already read for the key ``"1"``."""

    class _Read(BaseModel):
        model_config = ConfigDict(frozen=True)

        names: dict[str, str]

    with pytest.raises(CanonicalJsonError):
        read_payload(_Read, {"names": {1: "x"}})
    read_payload(_Read, {"names": {"1": "x"}})
    with pytest.raises(CanonicalJsonError):
        read_payload(_Read, {"names": {1: "x"}})
