"""The content digest of an immutable compiler value, computed once per value.

A compiler value (a document, an address, a resolved Model, a request spec) is never changed after it is built: a
function that would change one returns a new value. Its digest is therefore a property of the object, kept beside it
for as long as the object lives, and memo keys, work stamps and document stamps use it instead of encoding the value
again.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from enum import Enum
from functools import wraps
from hashlib import sha256
from typing import Any, Concatenate, cast
from weakref import finalize

from pydantic import BaseModel, JsonValue
from pydantic_core import to_json

from feedbax._recent import Recent
from feedbax.contracts.canonical_json import refuse_unspellable_text

_DIGESTS: dict[int, str] = {}


type Identified = object
"""A compiler value: a model, a tuple, list or mapping of compiler values, or a JSON scalar."""


def content_digest(value: Identified) -> str:
    """The SHA-256 of a value's structure, the same in every process.

    A model enters as its class's qualified name, the names of the fields set, and each field's name with its member's
    digest; a tuple, list or mapping as its members in order (a mapping's with their keys); a scalar as its type and
    exact value, so ``True``, ``1``, ``1.0`` and ``-0.0`` differ. A frozen model's digest is kept for the object's life;
    nothing else is kept. A non-string key or a lone surrogate is refused as canonical JSON refuses it.
    """
    if isinstance(value, BaseModel) and value.model_config.get("frozen", False):
        key = id(value)
        if (digest := _DIGESTS.get(key)) is not None:
            return digest
        digest = _digest(value)
        _DIGESTS[key] = digest
        finalize(value, _DIGESTS.pop, key, None)
        return digest
    return _digest(value)


class _Unspellable(Exception):
    pass


def _digest(value: object) -> str:
    hasher = sha256()
    try:
        if isinstance(value, BaseModel):
            _feed_model(hasher.update, value)
        else:
            _feed(hasher.update, value)
    except _Unspellable:
        refuse_unspellable_text(_spelled(value))
        raise
    return hasher.hexdigest()


def _spelled(value: object) -> object:
    if isinstance(value, BaseModel):
        return value.model_dump(round_trip=True)
    if isinstance(value, Mapping):
        return {key: _spelled(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_spelled(item) for item in value]
    return value


def _text(update: Callable[[bytes], object], text: str) -> None:
    try:
        data = text.encode()
    except UnicodeEncodeError:
        raise _Unspellable from None
    update(b"%d:" % len(data))
    update(data)


def _feed_model(update: Callable[[bytes], object], value: BaseModel) -> None:
    cls = type(value)
    update(b"M")
    _text(update, f"{cls.__module__}.{cls.__qualname__}")
    fields = sorted(value.model_fields_set)
    update(b"%d;" % len(fields))
    for name in fields:
        _text(update, name)
    members = value.__dict__
    update(b"%d;" % len(members))
    for name, member in members.items():
        _text(update, name)
        _feed(update, member)


def _feed(update: Callable[[bytes], object], value: object) -> None:
    cls = type(value)
    if cls is str:
        update(b"s")
        _text(update, cast(str, value))
    elif cls is int:
        update(b"i%d;" % cast(int, value))
    elif cls is float:
        update(b"f")
        update(cast(float, value).hex().encode())
        update(b";")
    elif value is None:
        update(b"n")
    elif value is True:
        update(b"t")
    elif value is False:
        update(b"F")
    elif isinstance(value, BaseModel):
        if value.model_config.get("frozen", False):
            update(b"m")
            update(content_digest(value).encode())
        else:
            _feed_model(update, value)
    elif isinstance(value, Mapping):
        update(b"d%d;" % len(value))
        for name, member in value.items():
            if type(name) is not str:
                raise _Unspellable
            _text(update, name)
            _feed(update, member)
    elif isinstance(value, tuple):
        update(b"u%d;" % len(value))
        for member in value:
            _feed(update, member)
    elif isinstance(value, list):
        update(b"l%d;" % len(value))
        for member in value:
            _feed(update, member)
    elif isinstance(value, Enum):
        update(b"e")
        _text(update, f"{cls.__module__}.{cls.__qualname__}")
        _feed(update, value.value)
    elif isinstance(value, (str, int, float)):
        update(b"x")
        _text(update, f"{cls.__module__}.{cls.__qualname__}")
        base = str if isinstance(value, str) else float if isinstance(value, float) else int
        _feed(update, base(value))
    else:
        raise TypeError(f"{cls.__qualname__} has no content digest")


def optional_digest(value: Identified | None) -> str | None:
    return None if value is None else content_digest(value)


_READS: Recent[tuple[type[BaseModel], bytes], BaseModel] = Recent(2048)


def read_payload[ModelT: BaseModel](model: type[ModelT], payload: JsonValue) -> ModelT:
    """``model`` validated from ``payload``, once for each distinct payload; equal payloads share the value read."""
    _require_frozen(model)
    refuse_unspellable_text(payload)
    key = model, sha256(to_json(payload, inf_nan_mode="constants")).digest()
    if (value := _READS.get(key)) is None:
        value = model.model_validate(payload)
        _READS.put(key, value)
    return cast(ModelT, value)


_DERIVED: dict[int, dict[tuple, object]] = {}


def _require_frozen(model: type[BaseModel]) -> None:
    """Refuse to share a value of ``model`` unless it cannot change."""
    if not model.model_config.get("frozen", False):
        raise TypeError(f"{model.__qualname__} is shared once read, so it must be frozen")


def derived_once[**P, T](method: Callable[Concatenate[Any, P], T]) -> Callable[Concatenate[Any, P], T]:
    """Compute a method of an immutable value once per object and argument list; arguments compare by equality."""

    @wraps(method)
    def derived(self: Any, *args: P.args, **kwargs: P.kwargs) -> T:
        _require_frozen(type(self))
        owner = id(self)
        results = _DERIVED.get(owner)
        if results is None:
            results = _DERIVED[owner] = {}
            finalize(self, _DERIVED.pop, owner, None)
        key = (method, args, tuple(sorted(kwargs.items())))
        if key not in results:
            results[key] = method(self, *args, **kwargs)
        return cast(T, results[key])

    return derived
