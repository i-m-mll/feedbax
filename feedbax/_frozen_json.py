"""Read-only JSON objects and arrays, for values that are shared instead of copied.

They are ``dict`` and ``list`` to every reader, serializer and comparison; a write raises ``TypeError``. A copy is
made to be edited, so a shallow copy is a plain ``dict`` or ``list`` and a deep copy is plain throughout.
"""

from __future__ import annotations

from typing import Any, NoReturn


def _refuse(self: object, *_args: Any, **_kwargs: Any) -> NoReturn:
    raise TypeError(f"A {type(self).__name__} is shared and cannot change; build a new value instead.")


class FrozenObject(dict[str, Any]):
    # `__derived__` holds what `identity.derived_once` computed from the object.
    __slots__ = ("__derived__", "__weakref__")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _refuse

    def __copy__(self) -> dict[str, Any]:
        return dict(self)

    def __deepcopy__(self, _memo: dict[int, Any]) -> dict[str, Any]:
        return thaw_json(self)


class FrozenArray(list[Any]):
    __slots__ = ("__weakref__",)

    __setitem__ = __delitem__ = append = clear = extend = insert = pop = remove = reverse = sort = _refuse
    __iadd__ = __imul__ = _refuse

    def __copy__(self) -> list[Any]:
        return list(self)

    def __deepcopy__(self, _memo: dict[int, Any]) -> list[Any]:
        return thaw_json(self)


def thaw_json(value: Any) -> Any:
    """A plain copy of the JSON ``value``, every object and array in it new and writable."""
    if isinstance(value, dict):
        return {key: thaw_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [thaw_json(item) for item in value]
    return value
