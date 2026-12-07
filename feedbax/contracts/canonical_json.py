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

import rfc8785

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

    if not _in_v2_domain(value, set()):
        _validate_v2_value(value, path="", active_containers=set())


def _in_v2_domain(value: object, active: set[int]) -> bool:
    """Whether ``value`` is in the v2 input domain; `_validate_v2_value` says where it is not."""
    value_type = type(value)
    if value_type in _OBJECTS:
        items = value.values()  # type: ignore[union-attr]
        for key in value:  # type: ignore[union-attr]
            if type(key) is not str or not key.isascii() and _SURROGATE.search(key):
                return False
    elif value_type in _ARRAYS:
        items = value
    else:
        return _scalar_in_v2_domain(value, value_type)
    identity = id(value)
    if identity in active:
        return False
    active.add(identity)
    for item in items:  # type: ignore[union-attr]
        item_type = type(item)
        if item_type in _OBJECTS or item_type in _ARRAYS:
            if not _in_v2_domain(item, active):
                return False
        elif not _scalar_in_v2_domain(item, item_type):
            return False
    active.discard(identity)
    return True


def _scalar_in_v2_domain(value: Any, value_type: type) -> bool:
    if value_type is str:
        return value.isascii() or not _SURROGATE.search(value)
    if value_type is int:
        return -_MAX_SAFE_INTEGER <= value <= _MAX_SAFE_INTEGER
    if value_type is float:
        return math.isfinite(value)
    return value is None or value_type is bool


def canonical_json_v2_bytes(value: object) -> bytes:
    """Return strict cross-language canonical JSON bytes.

    V2 emits UTF-8 with no whitespace, sorts object keys by UTF-16 code units,
    uses ECMAScript-compatible finite-number spelling, preserves non-ASCII text
    without Unicode normalization, and rejects values outside the strict JSON
    contract with :class:`CanonicalJsonError`.
    """

    validate_canonical_json_v2(value)
    return _dump_canonical_json_v2(value)


def _dump_canonical_json_v2(value: object) -> bytes:
    try:
        return rfc8785.dumps(cast(Any, value))
    except rfc8785.CanonicalizationError as exc:
        raise CanonicalJsonError(
            CanonicalJsonErrorCode.ENCODING_FAILURE,
            path="",
            detail=str(exc),
            value_type=type(value).__name__,
        ) from exc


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


def refuse_non_string_keys(value: object, *, path: str = "") -> None:
    """Raise canonical JSON's error at the first non-string key in ``value``, which its spelling would merge with a
    string key (the key ``1`` and ``"1"``); text is not inspected."""
    if isinstance(value, dict):
        for key, item in value.items():
            if type(key) is not str:
                raise CanonicalJsonError(
                    CanonicalJsonErrorCode.NON_STRING_KEY, path=path, detail="object keys must be strings",
                    value_type=type(key).__name__,
                )
            if isinstance(item, (dict, list, tuple)):
                refuse_non_string_keys(item, path=f"{path}/{_json_pointer_token(key)}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            if isinstance(item, (dict, list, tuple)):
                refuse_non_string_keys(item, path=f"{path}/{index}")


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
