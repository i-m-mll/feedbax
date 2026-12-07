"""Keys that tell values apart exactly by their content."""

from __future__ import annotations

from collections.abc import Hashable

from pydantic import BaseModel


def content_key(value: object) -> Hashable:
    """A hashable key equal for two values exactly when their content is equal, types included.

    Unlike equality, it tells ``True`` from ``1``, ``1`` from ``1.0`` and ``0.0`` from ``-0.0``, and keeps mapping order.
    """
    cls = type(value)
    if isinstance(value, BaseModel):
        return cls, tuple(content_key(item) for item in value.__dict__.values())
    if cls is tuple or cls is list:
        return cls, tuple(content_key(item) for item in value)  # type: ignore[union-attr]
    if cls is dict:
        return cls, tuple((key, content_key(item)) for key, item in value.items())  # type: ignore[union-attr]
    if cls is float:
        return cls, value.hex()  # type: ignore[union-attr]
    return cls, value
