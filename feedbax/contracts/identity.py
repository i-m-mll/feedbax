"""The content digest of an immutable compiler value, computed once per value.

A compiler value (a document, an address, a resolved Model, a request spec) is never changed after it is built: a
function that would change one returns a new value. Its digest is therefore a property of the object, kept beside it
for as long as the object lives, and memo keys, work stamps and document stamps use it instead of encoding the value
again.
"""

from __future__ import annotations

from hashlib import sha256
from weakref import finalize

from pydantic import BaseModel
from pydantic_core import to_json

_DIGESTS: dict[int, str] = {}


def content_digest(value: BaseModel) -> str:
    """The SHA-256 of ``value``'s full dump and of its dump without unset fields, computed once per object.

    Both parts enter: a collection that started as a default and is equal to it is not written, but the two values
    differ when one of them was set.
    """
    key = id(value)
    digest = _DIGESTS.get(key)
    if digest is None:
        digest = sha256(to_json(
            [value.model_dump(round_trip=True, exclude_unset=unset) for unset in (False, True)],
            inf_nan_mode="constants",
        )).hexdigest()
        _DIGESTS[key] = digest
        finalize(value, _DIGESTS.pop, key, None)
    return digest


def optional_digest(value: BaseModel | None) -> str | None:
    return None if value is None else content_digest(value)
