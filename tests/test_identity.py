"""A content keeps its key whichever values are alive; a payload is checked when first read, and a refusal
names its place; equal shared values are one object."""

from dataclasses import dataclass
import gc
import os
import pickle
import subprocess
import sys
import weakref

import pytest
from pydantic import BaseModel, ConfigDict, JsonValue

from feedbax.contracts.base import SharedModel
from feedbax.contracts.canonical_json import CanonicalJsonError, CanonicalJsonErrorCode
from feedbax.contracts.identity import NoContent, content_digest, content_key, freeze_json, read_payload
from feedbax.planner.compile_counts import counting
from tests.support.hang import HANG_SECONDS


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)

    value: int


def test_a_content_keeps_its_key_when_the_values_that_had_it_have_ended():
    """Caught: a key that depends on which values are alive, so a cache keyed earlier misses."""
    before = content_key(_Frozen(value=1)), content_key({"document": [1, 2]})
    gc.collect()
    for value in range(2, 64):
        content_key(_Frozen(value=value))
    assert (content_key(_Frozen(value=1)), content_key({"document": [1, 2]})) == before


def test_a_value_ends_though_its_encoded_form_is_the_payload_it_was_read_from():
    """Caught: what is derived from a value is held outside it, so a payload and the value read from it keep each other
    alive, and a backend keeps every edit it ever read."""

    class _Read(SharedModel):
        names: dict[str, str]

    payload = freeze_json({"names": {"a": "b"}})
    value = read_payload(_Read, payload)
    assert value.encoded() is payload
    ended = weakref.ref(value)
    del payload, value
    gc.collect()
    assert ended() is None


def test_a_payload_read_again_is_not_checked_again():
    """Caught: every read of an already read payload checks it again, or a read-only payload and the plain one it
    equals are read as two values."""

    class _Read(SharedModel):
        names: dict[str, str]

    first = read_payload(_Read, {"names": {"a": "b"}})
    with counting("feedbax.contracts.identity:_refuse_payload") as counts:
        again = read_payload(_Read, {"names": {"".join(("a",)): "b"}})
    assert again is first and counts["_refuse_payload"].calls == 0
    assert read_payload(_Read, freeze_json({"names": {"a": "b"}})) is first


@pytest.mark.parametrize("shared", (False, True), ids=("plain", "read-only"))
@pytest.mark.parametrize(("item", "code", "path"), (
    ({"b/c": {1: "x"}}, CanonicalJsonErrorCode.NON_STRING_KEY, "/names/1/b~1c"),
    ({"b/c": "\ud800"}, CanonicalJsonErrorCode.LONE_SURROGATE, "/names/1/b~1c"),
    ({"\ud800": "x"}, CanonicalJsonErrorCode.LONE_SURROGATE, "/names/1"),
))
def test_a_payload_first_read_is_refused_at_the_place_of_its_key_or_text(shared, item, code, path):
    """Caught: a non-string key or a lone surrogate is read, or its refusal names another place."""

    class _Read(BaseModel):
        model_config = ConfigDict(frozen=True)

        names: list[JsonValue]

    payload = {"names": [{}, item]}
    with pytest.raises(CanonicalJsonError) as refused:
        read_payload(_Read, freeze_json(payload) if shared else payload)
    assert (refused.value.code, refused.value.path) == (code, path)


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


class _Value(SharedModel):
    value: bool | int | float | list[JsonValue] | dict[str, JsonValue] | tuple[JsonValue, ...] = 0
    inner: "_Value | None" = None


def test_equal_shared_values_are_one_object_and_values_that_spell_differently_are_not():
    """Caught: a copy of a compiler value is kept beside it, or a value takes the place of one that is written, stated
    or ordered differently."""
    for content in (1, 0.5, [1, {"a": [2]}], {"a": 1, "b": [0.0]}):
        kept = _Value(inner=_Value(value=content))
        assert _Value.model_validate({"inner": {"value": content}}) is kept
        assert _Value().model_copy(update={"inner": _Value(value=content)}) is kept
        assert pickle.loads(pickle.dumps(kept)) is kept
    for first, second in (
        (1, True), (1, 1.0), (0.0, -0.0), ([1], [True]), ([0.0], [-0.0]), ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
    ):
        one, other = _Value(value=first), _Value(value=second)
        assert one is not other and repr(one) != repr(other)
    assert _Value().model_fields_set == set() and _Value(value=0).model_fields_set == {"value"}


def test_a_compiled_port_and_its_input_names_cannot_change():
    """Caught: a port shared by every run that names it, or kept for a later process, changes in one of them."""
    from feedbax.contracts.dataset import FieldDescriptor
    from feedbax.contracts.dataset_readers import DatasetInputNames
    from feedbax.contracts.operation import DatasetOutputPort

    def port(**fields):
        return DatasetOutputPort(
            schema_ids=("states",), label="States", value_labels={"trial": {"0": "First"}},
            variables={"x": FieldDescriptor(dims=("trial",), dtype="float")}, **fields,
        )

    made, names = port(), DatasetInputNames(fields={"x": "Position"})
    for change in (
        lambda: made.variables.update(y=made.variables["x"]), lambda: made.value_labels["trial"].update({"1": "Second"}),
        lambda: names.fields.clear(), lambda: setattr(made, "label", "Other"),
    ):
        with pytest.raises((TypeError, ValueError)):
            change()
    assert port() is made and port(carries="states") is not made


_KEYED = """
from dataclasses import dataclass
from types import MappingProxyType
from feedbax.contracts.identity import content_digest

@dataclass(frozen=True)
class Row:
    number: float
    parts: object

@dataclass(frozen=True)
class Other:
    number: float
    parts: object

VALUES = [
    Row(1.0, b"a"), Row(1.0, "a"), Row(1, b"a"), Other(1.0, b"a"), Row(0.0, b"a"), Row(-0.0, b"a"), Row(1.0, Row),
    Row(1.0, Other), Row(1.0, frozenset(("a", "b", "c", "d"))), Row(1.0, {"a", "b", "c", "d"}),
    Row(1.0, ("a", "b", "c", "d")), Row(1.0, MappingProxyType({("a", 1): 2})), Row(1.0, MappingProxyType({("a", True): 2})),
]
"""


@pytest.mark.real_process("A fresh interpreter must order its sets and import its classes itself.")
def test_a_dataclass_is_named_by_its_class_and_its_members_types_and_values_in_every_process():
    """Caught: two rows that differ are kept as one, or a row's name follows its process's order of a set."""
    here: dict = {"__name__": "keyed"}
    exec(_KEYED, here)
    names = [here["content_digest"](value) for value in here["VALUES"]]
    assert len(set(names)) == len(names)
    for seed in "12":
        told = subprocess.run(
            [sys.executable, "-c", "__name__ = 'keyed'\n" + _KEYED + "print(*map(content_digest, VALUES))"],
            env=os.environ | {"PYTHONHASHSEED": seed}, capture_output=True, text=True, check=True, timeout=HANG_SECONDS,
        )
        assert told.stdout.split() == names


def test_what_holds_something_that_can_change_is_walked_again():
    """Caught: a frozen dataclass keeps the name of what a mapping in it held earlier."""
    @dataclass(frozen=True)
    class Holder:
        names: dict[str, str]

    value = Holder({"a": "b"})
    first = content_digest(value)
    value.names["a"] = "c"
    assert content_digest(value) != first
    assert content_digest(value) == content_digest(Holder({"a": "c"}))
    with pytest.raises(NoContent):
        content_digest(Holder({"a": len}))  # type: ignore[dict-item]
