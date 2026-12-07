"""The content digest of an immutable compiler value, computed once per value.

A compiler value (a document, an address, a resolved Model, a request spec) is never changed after it is built: a
function that would change one returns a new value. Its digest is therefore a property of the object, kept beside it
for as long as the object lives, and memo keys, work stamps and document stamps use it instead of encoding the value
again.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import wraps
from hashlib import sha256
from typing import Any, Concatenate, cast
from weakref import finalize

from pydantic import BaseModel, JsonValue
from pydantic_core import PydanticSerializationError, to_json

from feedbax._recent import Recent
from feedbax.contracts.canonical_json import refuse_lone_surrogates

_DIGESTS: dict[int, str] = {}


type Identified = BaseModel | tuple[Identified, ...] | Mapping[str, Identified]
"""A compiler value, or a tuple or string-keyed mapping of them. Plain JSON has no identity cheaper than its encoding."""


def content_digest(value: Identified) -> str:
    """The SHA-256 of a value's full dump and of its dump without unset fields, computed once per object.

    Both parts enter: a collection that started as a default and is equal to it is not written, but the two values
    differ when one of them was set. A string holding a lone surrogate is refused as canonical JSON refuses it. A tuple's digest is that of its members' digests in order, a mapping's that of its
    keys and its members' digests in key order; nothing is kept for the container itself.
    """
    if isinstance(value, tuple):
        return sha256("\0".join(("tuple", *map(content_digest, value))).encode()).hexdigest()
    if isinstance(value, Mapping):
        return sha256("\0".join(("mapping", *(
            f"{name}\0{content_digest(member)}" for name, member in sorted(value.items())
        ))).encode()).hexdigest()
    key = id(value)
    digest = _DIGESTS.get(key)
    if digest is None:
        dumps = [value.model_dump(round_trip=True, exclude_unset=unset) for unset in (False, True)]
        try:
            encoded = to_json(dumps, inf_nan_mode="constants")
        except PydanticSerializationError:
            refuse_lone_surrogates(dumps[0])
            raise
        digest = sha256(encoded).hexdigest()
        _DIGESTS[key] = digest
        finalize(value, _DIGESTS.pop, key, None)
    return digest


def optional_digest(value: Identified | None) -> str | None:
    return None if value is None else content_digest(value)


_READS: Recent[tuple[type[BaseModel], bytes], BaseModel] = Recent(2048)


def read_payload[ModelT: BaseModel](model: type[ModelT], payload: JsonValue) -> ModelT:
    """``model`` validated from ``payload``, once for each distinct payload; equal payloads share the value read."""
    try:
        encoded = to_json(payload, inf_nan_mode="constants")
    except PydanticSerializationError:
        refuse_lone_surrogates(payload)
        raise
    key = model, sha256(encoded).digest()
    if (value := _READS.get(key)) is None:
        value = model.model_validate(payload)
        _READS.put(key, value)
    return cast(ModelT, value)


_DERIVED: dict[int, dict[tuple, object]] = {}


def derived_once[**P, T](method: Callable[Concatenate[Any, P], T]) -> Callable[Concatenate[Any, P], T]:
    """Compute a method of an immutable value once per object and argument list; arguments compare by equality."""

    @wraps(method)
    def derived(self: Any, *args: P.args, **kwargs: P.kwargs) -> T:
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
