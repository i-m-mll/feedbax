"""Versioned JSON byte contracts for durable identity.

``canonical_json_v1`` is the historical Python ``json`` spelling. Its quirks
are permanent because existing digests were computed from those exact bytes.
``canonical_json_v2`` is strict RFC 8785 / JCS JSON with the additional rule
that Python integers must fit the JavaScript safe-integer range.

Callers own any semantic projection into JSON. These encoders accept a JSON
value; they do not convert models, arrays, paths, or other application types.
"""

from __future__ import annotations

from enum import StrEnum
import json
import math
import re
from typing import Any, Literal, TypeAlias, cast

from pydantic_core import SchemaValidator, core_schema

from feedbax._frozen_json import FrozenArray, FrozenObject


CANONICAL_JSON_V1 = "canonical_json_v1"
CANONICAL_JSON_V2 = "canonical_json_v2"
CanonicalJsonAlgorithm: TypeAlias = Literal["canonical_json_v1", "canonical_json_v2"]

_MAX_SAFE_INTEGER = 2**53 - 1
_SURROGATE = re.compile(r"[\ud800-\udfff]")
_OBJECTS = frozenset((dict, FrozenObject))
_ARRAYS = frozenset((list, FrozenArray))
"""JSON objects and arrays: plain, or read-only because they are shared."""


class CanonicalJsonErrorCode(StrEnum):
    """Stable failure categories for canonical JSON dispatch and v2 input."""

    CYCLE = "cycle"
    ENCODING_FAILURE = "encoding_failure"
    LONE_SURROGATE = "lone_surrogate"
    NON_FINITE_NUMBER = "non_finite_number"
    NON_STRING_KEY = "non_string_key"
    UNSAFE_INTEGER = "unsafe_integer"
    UNSUPPORTED_TYPE = "unsupported_type"


class CanonicalJsonError(ValueError):
    """Typed, path-aware canonical JSON failure."""

    def __init__(
        self,
        code: CanonicalJsonErrorCode,
        *,
        path: str,
        detail: str,
        value_type: str | None = None,
    ) -> None:
        self.code = code
        self.path = path
        self.detail = detail
        self.value_type = value_type
        location = path or "<root>"
        type_detail = f"; value_type={value_type}" if value_type is not None else ""
        super().__init__(f"canonical JSON {code.value} at {location}: {detail}{type_detail}")


def canonical_json_v1_bytes(value: object) -> bytes:
    """Return the permanent legacy ``canonical_json_v1`` byte spelling."""

    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def validate_canonical_json_v2(value: object) -> None:
    """Require a value in the canonical JSON v2 input domain."""

    _spelling_plan(value)


class _SpellingPlan:
    """What a validation walk learned about how to spell each container of one value.

    ``python`` holds the ids of containers with a non-ASCII key or a float that Python's ``repr`` and ECMAScript spell
    differently beneath them, and ``utf16`` the objects among them with a non-ASCII key. Every other container is
    spelled by the standard library's C encoder, whose output is then JCS: its string escapes are JCS's, code-point
    order is UTF-16 order for ASCII keys, and ``repr`` spells a float as ECMAScript does when it is not integral and
    its magnitude is in [1e-4, 1e16), where neither uses an exponent.
    """

    __slots__ = ("python", "utf16")

    def __init__(self) -> None:
        self.python: set[int] = set()
        self.utf16: set[int] = set()


def _spelling_plan(value: object) -> _SpellingPlan:
    plan = _SpellingPlan()
    if _plan_value(value, set(), plan) is None:
        _validate_v2_value(value, path="", active_containers=set())
    return plan


def _plan_value(value: object, active: set[int], plan: _SpellingPlan) -> bool | None:
    """Whether the C encoder spells ``value`` (None outside the v2 domain; `_validate_v2_value` says where)."""
    value_type = type(value)
    simple = True
    if value_type in _OBJECTS:
        items = value.values()  # type: ignore[union-attr]
        for key in value:  # type: ignore[union-attr]
            if type(key) is not str:
                return None
            if not key.isascii():
                if _SURROGATE.search(key):
                    return None
                simple = False
        if not simple:
            plan.utf16.add(id(value))
    elif value_type in _ARRAYS:
        items = value
    else:
        return _plan_scalar(value, value_type)
    identity = id(value)
    if identity in active:
        return None
    active.add(identity)
    for item in items:  # type: ignore[union-attr]
        item_type = type(item)
        if item_type in _OBJECTS or item_type in _ARRAYS:
            spelled = _plan_value(item, active, plan)
        else:
            spelled = _plan_scalar(item, item_type)
        if spelled is None:
            return None
        simple = simple and spelled
    active.discard(identity)
    if not simple:
        plan.python.add(identity)
    return simple


def _plan_scalar(value: Any, value_type: type) -> bool | None:
    if value_type is str:
        return True if value.isascii() or not _SURROGATE.search(value) else None
    if value_type is int:
        return True if -_MAX_SAFE_INTEGER <= value <= _MAX_SAFE_INTEGER else None
    if value_type is float:
        if 1e-4 <= value < 1e16 or -1e16 < value <= -1e-4:
            return not value.is_integer()
        return False if math.isfinite(value) else None
    return True if value is None or value_type is bool else None


def canonical_json_v2_bytes(value: object) -> bytes:
    """Return strict cross-language canonical JSON bytes.

    V2 emits UTF-8 with no whitespace, sorts object keys by UTF-16 code units,
    uses ECMAScript-compatible finite-number spelling, preserves non-ASCII text
    without Unicode normalization, and rejects values outside the strict JSON
    contract with :class:`CanonicalJsonError`.
    """

    plan = _spelling_plan(value)
    value_type = type(value)
    if value_type is float:
        return _ecmascript_number(cast(float, value)).encode()
    if (value_type in _OBJECTS or value_type in _ARRAYS) and id(value) in plan.python:
        parts: list[str] = []
        _spell(value, plan, parts)
        return "".join(parts).encode()
    return _c_spelling(value).encode()


_c_spelling = json.JSONEncoder(
    ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False, check_circular=False,
).encode
_c_string = json.encoder.encode_basestring


def _spell(value: object, plan: _SpellingPlan, parts: list[str]) -> None:
    if type(value) in _OBJECTS:
        mapping = cast(dict[str, object], value)
        keys = sorted(mapping, key=_utf16) if id(mapping) in plan.utf16 else sorted(mapping)
        parts.append("{")
        for index, key in enumerate(keys):
            if index:
                parts.append(",")
            parts.append(_c_string(key))
            parts.append(":")
            _spell_item(mapping[key], plan, parts)
        parts.append("}")
    else:
        parts.append("[")
        for index, item in enumerate(cast(list[object], value)):
            if index:
                parts.append(",")
            _spell_item(item, plan, parts)
        parts.append("]")


def _spell_item(item: object, plan: _SpellingPlan, parts: list[str]) -> None:
    item_type = type(item)
    if item_type is float:
        parts.append(_ecmascript_number(cast(float, item)))
    elif item_type is str:
        parts.append(_c_string(item))
    elif item_type is int:
        parts.append(int.__repr__(cast(int, item)))
    elif item_type is bool or item is None:
        parts.append(_LITERALS[cast(bool | None, item)])
    elif id(item) in plan.python:
        _spell(item, plan, parts)
    else:
        parts.append(_c_spelling(item))


_LITERALS = {None: "null", True: "true", False: "false"}


def _utf16(key: str) -> bytes:
    return key.encode("utf-16-be")


def _ecmascript_number(number: float) -> str:
    """Spell a finite float as ECMA-262 Number::toString does, which RFC 8785 section 3.2.2.3 adopts."""
    if (1e-4 <= number < 1e16 or -1e16 < number <= -1e-4) and not number.is_integer():
        return repr(number)
    if number == 0:
        return "0"
    if number < 0:
        return "-" + _ecmascript_number(-number)
    mantissa, _, exponent_text = repr(number).partition("e")
    exponent = int(exponent_text) if exponent_text else 0
    whole, _, fraction = mantissa.partition(".")
    if fraction == "0":
        fraction = ""
    if 0 < exponent < 21:
        digits = whole + fraction
        return digits + "0" * (exponent + 1 - len(digits))
    if -7 < exponent < 0:
        return "0." + "0" * (-exponent - 1) + whole + fraction
    decimal = f"{whole}.{fraction}" if fraction else whole
    if exponent:
        return f"{decimal}e{'+' if exponent > 0 else '-'}{abs(exponent)}"
    return decimal


def _validate_v2_value(value: object, *, path: str, active_containers: set[int]) -> None:
    value_type = type(value)
    if value is None or value_type is bool:
        return
    if value_type is int:
        integer = cast(int, value)
        if not -_MAX_SAFE_INTEGER <= integer <= _MAX_SAFE_INTEGER:
            raise CanonicalJsonError(
                CanonicalJsonErrorCode.UNSAFE_INTEGER,
                path=path,
                detail=(
                    f"integer must be between {-_MAX_SAFE_INTEGER} and {_MAX_SAFE_INTEGER}"
                ),
                value_type="int",
            )
        return
    if value_type is float:
        number = cast(float, value)
        if not math.isfinite(number):
            raise CanonicalJsonError(
                CanonicalJsonErrorCode.NON_FINITE_NUMBER,
                path=path,
                detail="number must be finite",
                value_type="float",
            )
        return
    if value_type is str:
        _validate_v2_string(cast(str, value), path=path)
        return
    if value_type in _ARRAYS:
        array = cast(list[object], value)
        _validate_container_entry(array, path=path, active_containers=active_containers)
        try:
            for index, item in enumerate(array):
                _validate_v2_value(
                    item,
                    path=f"{path}/{index}",
                    active_containers=active_containers,
                )
        finally:
            active_containers.remove(id(array))
        return
    if value_type in _OBJECTS:
        mapping = cast(dict[object, object], value)
        _validate_container_entry(mapping, path=path, active_containers=active_containers)
        try:
            for key, item in mapping.items():
                if type(key) is not str:
                    raise CanonicalJsonError(
                        CanonicalJsonErrorCode.NON_STRING_KEY,
                        path=path,
                        detail="object keys must be strings",
                        value_type=type(key).__name__,
                    )
                _validate_v2_string(key, path=path)
                _validate_v2_value(
                    item,
                    path=f"{path}/{_json_pointer_token(key)}",
                    active_containers=active_containers,
                )
        finally:
            active_containers.remove(id(mapping))
        return
    raise CanonicalJsonError(
        CanonicalJsonErrorCode.UNSUPPORTED_TYPE,
        path=path,
        detail="value must be null, a boolean, string, finite number, array, or object",
        value_type=value_type.__name__,
    )


def _validate_container_entry(
    value: list[object] | dict[object, object],
    *,
    path: str,
    active_containers: set[int],
) -> None:
    identity = id(value)
    if identity in active_containers:
        raise CanonicalJsonError(
            CanonicalJsonErrorCode.CYCLE,
            path=path,
            detail="arrays and objects must not contain cycles",
            value_type=type(value).__name__,
        )
    active_containers.add(identity)


def _validate_v2_string(value: str, *, path: str) -> None:
    if not value.isascii() and _SURROGATE.search(value):
        raise CanonicalJsonError(
            CanonicalJsonErrorCode.LONE_SURROGATE,
            path=path,
            detail="strings must not contain UTF-16 surrogate code points",
            value_type="str",
        )


def refuse_unspellable_text(value: object, *, path: str = "") -> None:
    """Raise canonical JSON's error at the first non-string key or lone surrogate in ``value``.

    These are what a JSON spelling of ``value`` would merge with another value (the key ``1`` and ``"1"``) or could not
    write. Other values outside the canonical domain, such as a non-finite number, are left to whoever spells them.
    """
    if isinstance(value, str):
        _validate_v2_string(value, path=path)
    elif isinstance(value, dict):
        for key, item in value.items():
            if type(key) is not str:
                raise CanonicalJsonError(
                    CanonicalJsonErrorCode.NON_STRING_KEY, path=path, detail="object keys must be strings",
                    value_type=type(key).__name__,
                )
            _validate_v2_string(key, path=path)
            refuse_unspellable_text(item, path=f"{path}/{_json_pointer_token(key)}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            refuse_unspellable_text(item, path=f"{path}/{index}")


def _string_keyed() -> SchemaValidator:
    item = core_schema.union_schema(
        [
            core_schema.is_instance_schema((str, int, float, type(None))),
            *map(core_schema.definition_reference_schema, ("object", "array", "tuple")),
        ],
        mode="left_to_right",
    )
    return SchemaValidator(core_schema.definitions_schema(item, [
        core_schema.dict_schema(core_schema.str_schema(strict=True), item, strict=True, ref="object"),
        core_schema.list_schema(item, strict=True, ref="array"),
        core_schema.tuple_variable_schema(item, strict=True, ref="tuple"),
    ]))


_STRING_KEYED = _string_keyed()
"""Accepts JSON whose every key is a string, without a Python step per node. It also rejects some values that have no
non-string key, such as one nested deeper than it follows."""


def refuse_non_string_keys(value: object) -> None:
    """Raise canonical JSON's error at the first non-string key in ``value``, which its spelling would merge with a
    string key (the key ``1`` and ``"1"``); text is not inspected."""
    if not _STRING_KEYED.isinstance_python(value):
        _find_non_string_key(value, path="")


def _find_non_string_key(value: object, *, path: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if type(key) is not str:
                raise CanonicalJsonError(
                    CanonicalJsonErrorCode.NON_STRING_KEY, path=path, detail="object keys must be strings",
                    value_type=type(key).__name__,
                )
            _find_non_string_key(item, path=f"{path}/{_json_pointer_token(key)}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _find_non_string_key(item, path=f"{path}/{index}")


def _json_pointer_token(value: str) -> str:
    return value.replace("~", "~0").replace("/", "~1")


__all__ = [
    "CANONICAL_JSON_V1",
    "CANONICAL_JSON_V2",
    "CanonicalJsonAlgorithm",
    "CanonicalJsonError",
    "CanonicalJsonErrorCode",
    "canonical_json_v1_bytes",
    "canonical_json_v2_bytes",
    "validate_canonical_json_v2",
]
