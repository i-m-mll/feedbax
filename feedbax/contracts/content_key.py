"""Keys that tell values apart exactly by their content, interned so that a value already keyed costs a lookup."""

from __future__ import annotations

from collections.abc import Hashable
from itertools import count

from pydantic import BaseModel

_LIMIT = 1 << 18
"""Kept identities and contents, past which all are dropped. Interned keys are never reused, so a value keyed again
after a drop gets a new key: a later lookup misses, and none is wrong."""

_NUMBERS = count()
_CONTENTS: dict[Hashable, int] = {}
_MODELS: dict[int, tuple[BaseModel, int]] = {}
"""By ``id`` of a frozen model, the model, which keeps that ``id`` its own, and its key."""
_SEQUENCES: dict[tuple, tuple[tuple | list, int]] = {}
"""By the ``id`` of each item of a tuple, a tuple of those items, which keeps those ``id`` theirs, and its key: any tuple
of the same items has that key."""


def content_key(value: object) -> Hashable:
    """A small hashable key equal for two values exactly when their content is equal, types included.

    Unlike equality, it tells ``True`` from ``1``, ``1`` from ``1.0`` and ``0.0`` from ``-0.0``, and keeps mapping order.
    A frozen model, and a tuple, already keyed is found by identity; a frozen model must not be changed in place.
    """
    cls = type(value)
    if isinstance(value, BaseModel):
        if not value.model_config.get("frozen"):
            return _intern((cls, *map(content_key, value.__dict__.values())))
        if (kept := _MODELS.get(id(value))) is not None and kept[0] is value:
            return kept[1]
        key = _intern((cls, *map(content_key, value.__dict__.values())))
        _MODELS[id(value)] = value, key
        return key
    if cls is tuple:
        identities = tuple(map(id, value))  # type: ignore[call-overload]
        if (kept := _SEQUENCES.get(identities)) is not None:
            return kept[1]
        key = _intern((cls, *map(content_key, value)))  # type: ignore[call-overload]
        _SEQUENCES[identities] = value, key  # type: ignore[assignment]
        return key
    if cls is list:
        return _intern((cls, *map(content_key, value)))  # type: ignore[call-overload]
    if cls is dict:
        return _intern((cls, *((key, content_key(item)) for key, item in value.items())))  # type: ignore[union-attr]
    if cls is float:
        return cls, value.hex()  # type: ignore[union-attr]
    return cls, value


def _intern(content: tuple) -> int:
    if (key := _CONTENTS.get(content)) is None:
        if len(_CONTENTS) + len(_MODELS) + len(_SEQUENCES) > _LIMIT:
            _CONTENTS.clear()
            _MODELS.clear()
            _SEQUENCES.clear()
        key = _CONTENTS.setdefault(content, next(_NUMBERS))
    return key
