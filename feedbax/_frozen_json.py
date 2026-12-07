"""Read-only JSON objects and arrays, for values that are shared instead of copied.

They are ``dict`` and ``list`` to every reader, serializer and comparison; a write raises ``TypeError``. A copy of one is
itself, and pickling restores the same read-only value.
"""

from __future__ import annotations

from typing import Any, NoReturn


def _refuse(self: object, *_args: Any, **_kwargs: Any) -> NoReturn:
    raise TypeError(f"A {type(self).__name__} is shared and cannot change; build a new value instead.")


class FrozenObject(dict[str, Any]):
    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _refuse

    def __copy__(self) -> FrozenObject:
        return self

    def __deepcopy__(self, _memo: dict[int, Any]) -> FrozenObject:
        return self

    def __reduce__(self) -> tuple[type[FrozenObject], tuple[dict[str, Any]]]:
        return FrozenObject, (dict(self),)


class FrozenArray(list[Any]):
    __setitem__ = __delitem__ = append = clear = extend = insert = pop = remove = reverse = sort = _refuse
    __iadd__ = __imul__ = _refuse

    def __copy__(self) -> FrozenArray:
        return self

    def __deepcopy__(self, _memo: dict[int, Any]) -> FrozenArray:
        return self

    def __reduce__(self) -> tuple[type[FrozenArray], tuple[list[Any]]]:
        return FrozenArray, (list(self),)


def freeze_json(value: Any) -> Any:
    """``value`` with every object and array in it read-only."""
    if isinstance(value, dict) and type(value) is not FrozenObject:
        return FrozenObject((key, freeze_json(item)) for key, item in value.items())
    if isinstance(value, list) and type(value) is not FrozenArray:
        return FrozenArray(freeze_json(item) for item in value)
    return value
