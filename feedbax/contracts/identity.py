"""The identity of a compiler value by its content: one walk, interned, and a digest made from it on request.

A compiler value (a document, an address, a resolved Model, a request spec) is never changed after it is built: a
function that would change one returns a new value. Its content is therefore interned once: a frozen model, a tuple, a
list or a mapping becomes a tuple of its class, the fields it sets and its members' keys, and equal tuples get one
number. Memo tables key on that number (`content_key`); stamps that outlive the process use the SHA-256 made from it
(`content_digest`), computed the first time it is asked for and kept per number.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Container, Hashable, Iterable, Mapping
import copyreg
from enum import Enum
from functools import wraps
from hashlib import sha256
from itertools import count
import marshal
from typing import Any, Concatenate, cast
from weakref import finalize, ref

from pydantic import BaseModel, JsonValue, TypeAdapter
from pydantic_core import PydanticSerializationError, to_json, to_jsonable_python

from feedbax._frozen_json import FrozenArray, FrozenObject
from feedbax._recent import Latest, Recent
from feedbax.contracts.canonical_json import refuse_non_string_keys, refuse_unspellable_text

type Identified = object
"""A compiler value: a model, a tuple, list or mapping of compiler values, or a scalar."""

_HELD_LIMIT = 1 << 18
"""Tuples held for lookup by identity, past which they are dropped. Dropping them changes no number: a value keyed again
is walked again and finds its content's number."""
_CONTENT_LIMIT = 1 << 20
"""Interned contents, past which all are dropped. Numbers are never reused, so content keyed again after a drop gets a
new number: a later lookup misses, and none is wrong."""

_NUMBERS = count()
_CONTENTS: dict[tuple, int] = {}
_CONTENT_OF: dict[int, tuple] = {}
_DIGESTS: dict[int, str] = {}


class _Held(ref):
    """A weak reference to a compiler value, with its ``id``, its key in `_SHARED` and, once asked for, its number."""

    __slots__ = ("key", "number", "owner")
    key: tuple | None
    number: int | None
    owner: int


_MODELS: dict[int, _Held] = {}
"""By ``id``, each shared value alive, and each other frozen model keyed. The entry ends with the value, before its
``id`` can be reused."""
KEYED: Container[int] = _MODELS
_SHARED: dict[tuple, _Held] = {}
"""The one value alive of each content, by its class and its members: a scalar as itself, any other member by its
``id``, which stays that member's while the value holds it."""
_RECENT = Latest(1 << 14)
"""The values made last, kept alive. One that nothing keeps, such as each number of a sequence that is expanded again
and again, is then found instead of made, held and dropped each time. It must outlast the longest such sequence."""
_FIELDS: dict[frozenset[str], frozenset[str]] = {}
"""Each distinct set of stated fields, held once."""
_SEQUENCES: dict[tuple[int, ...], tuple[tuple, int]] = {}
"""By the ``id`` of each item of a tuple, a tuple of those items, which keeps those ``id`` theirs, and its number."""


def _ended(held: _Held, models: dict[int, _Held] = _MODELS, shared: dict[tuple, _Held] = _SHARED) -> None:
    # The tables are arguments because a process that ends clears this module's names before the last values.
    if models.get(held.owner) is held:
        del models[held.owner]
    if held.key is not None and shared.get(held.key) is held:
        del shared[held.key]


def _hold(value: object, key: tuple | None) -> _Held:
    held = _Held(value, _ended)
    held.key = key
    held.number = None
    held.owner = owner = id(value)
    _MODELS[owner] = held
    return held


_ATOMS = frozenset((str, int, bool, float, type(None)))
_TEXT = frozenset((str,))
_PLAIN = frozenset((dict, list))
_JSON = frozenset((dict, list, FrozenObject, FrozenArray))


def _entries(kinds: list[type], members: Collection[object]) -> Iterable[object]:
    """What tells each of ``members``, of these ``kinds``, from every other member of its class, in a key of `_SHARED`."""
    if _ATOMS.issuperset(kinds) and not (float in kinds and 0.0 in members):
        return members
    # 0.0 equals -0.0. A NaN equals only itself, so a value that holds one is shared with copies alone.
    return [
        (member or member.hex()) if kind is float else member if kind in _ATOMS
        else _tuple_entry(member) if kind is tuple else id(member)
        for kind, member in zip(kinds, members)
    ]


def _tuple_entry(members: tuple) -> tuple:
    kinds = [type(member) for member in members]
    return *kinds, *_entries(kinds, members)


def shared_model[ModelT: BaseModel](
    cls: type[ModelT], members: dict[str, Any], stated: set[str], made: ModelT | None = None,
) -> ModelT:
    """The one value of the frozen ``cls`` with ``members``, of which ``stated`` were stated.

    It is an equal one that is alive, else ``made``, whose own ``members`` these are, else a new one.
    """
    kinds = [type(member) for member in members.values()]
    if not _PLAIN.isdisjoint(kinds):
        for name, member in members.items():
            if type(member) is dict or type(member) is list:
                members[name] = freeze_json(member)
        kinds = [type(member) for member in members.values()]
    key = (cls, frozenset(stated), *kinds, *_entries(kinds, members.values()))
    if (held := _SHARED.get(key)) is not None and (kept := held()) is not None:
        return kept
    if made is None:
        made = cls.__new__(cls)
        object.__setattr__(made, "__dict__", members)
        object.__setattr__(made, "__pydantic_fields_set__", stated)
        object.__setattr__(made, "__pydantic_extra__", None)
        object.__setattr__(made, "__pydantic_private__", None)
    _SHARED[key] = _hold(made, key)
    _RECENT.add(made)
    return made


def freeze_json(value: Any) -> Any:
    """``value`` with every object and array in it read-only, and the one value with that content."""
    cls = type(value)
    if cls not in _JSON:
        if isinstance(value, dict):
            return freeze_json(dict(value))
        return freeze_json(list(value)) if isinstance(value, list) else value
    if id(value) in _MODELS:
        return value
    keyed = cls is dict or cls is FrozenObject
    items = value.values() if keyed else value
    kinds = [type(item) for item in items]
    if not _ATOMS.issuperset(kinds):
        items = [item if kind in _ATOMS else freeze_json(item) for kind, item in zip(kinds, items)]
        kinds = [type(item) for item in items]
    entries = _entries(kinds, items)
    key = (tuple(value), *kinds, *entries) if keyed else (*kinds, *entries)
    if (held := _SHARED.get(key)) is not None and (kept := held()) is not None:
        return kept
    made = FrozenObject(zip(value, items)) if keyed else FrozenArray(items)
    if not keyed or _TEXT.issuperset(map(type, value)):
        _SHARED[key] = _hold(made, key)
    _RECENT.add(made)
    return made


copyreg.pickle(FrozenObject, lambda value: (freeze_json, (dict(value),)))
copyreg.pickle(FrozenArray, lambda value: (freeze_json, (list(value),)))


class _Unspellable(Exception):
    """A non-string mapping key or a lone surrogate, which canonical JSON refuses with a path."""


def content_key(value: Identified) -> Hashable:
    """A small key equal for two values exactly when their content is equal, types included.

    Unlike equality, it tells ``True`` from ``1``, ``1`` from ``1.0`` and ``0.0`` from ``-0.0``, and keeps mapping order.
    A frozen model or a tuple already keyed is found by identity. A container's key is an interned number; a scalar's is
    its type and value.
    """
    # Only between walks, so that every number a kept content holds still has its own content.
    if len(_SEQUENCES) > _HELD_LIMIT:
        _SEQUENCES.clear()
    if len(_CONTENTS) > _CONTENT_LIMIT:
        for kept in (_CONTENTS, _CONTENT_OF, _DIGESTS, _SEQUENCES):
            kept.clear()
        for held in tuple(_MODELS.values()):
            held.number = None
    try:
        return _key(value)
    except _Unspellable:
        refuse_unspellable_text(_spelled(value))
        raise


def content_digest(value: Identified) -> str:
    """The SHA-256 of ``value``'s content, the same in every process: made from its interned content once per process."""
    key = content_key(value)
    try:
        return _number_digest(key) if type(key) is int else _scalar_digest(cast(tuple, key))
    except _Unspellable:
        refuse_unspellable_text(_spelled(value))
        raise


def _key(value: object) -> Hashable:
    cls = type(value)
    if cls is str or cls is int or cls is bool or value is None:
        return cls, value
    if cls is float:
        return cls, cast(float, value).hex()
    if cls is dict:
        return _mapping_key(cast(dict, value))
    if cls is tuple:
        identities = tuple(map(id, cast(tuple, value)))
        if (kept_tuple := _SEQUENCES.get(identities)) is not None:
            return kept_tuple[1]
        key = _intern((tuple, *map(_key, cast(tuple, value))))
        _SEQUENCES[identities] = cast(tuple, value), key
        return key
    if cls is list:
        return _intern((list, *map(_key, cast(list, value))))
    if cls is FrozenObject or cls is FrozenArray:
        if (held := _MODELS.get(id(value))) is not None and held() is value:
            if (number := held.number) is None:
                held.number = number = _mapping_key(value) if cls is FrozenObject else _intern((list, *map(_key, value)))
            return number
    if isinstance(value, BaseModel):
        if not value.model_config.get("frozen", False):
            return _intern((cls, frozenset(value.model_fields_set), *map(_key, value.__dict__.values())))
        if (held := _MODELS.get(id(value))) is None or held() is not value:
            held = _hold(value, None)
        if (number := held.number) is None:
            fields = frozenset(value.model_fields_set)
            held.number = number = _intern(
                (cls, _FIELDS.setdefault(fields, fields), *map(_key, value.__dict__.values()))
            )
        return number
    if isinstance(value, list):
        return _intern((list, *map(_key, value)))
    if isinstance(value, Mapping):
        return _mapping_key(value)
    if isinstance(value, Enum):
        return cls, value.value
    if isinstance(value, (str, int, float)):
        return cls, value
    raise TypeError(f"{cls.__qualname__} has no content key")


def _mapping_key(value: Mapping) -> int:
    items: list[Hashable] = [dict]
    for name, member in value.items():
        if type(name) is not str:
            raise _Unspellable
        items.append(name)
        items.append(_key(member))
    return _intern(tuple(items))


def _intern(content: tuple) -> int:
    if (key := _CONTENTS.get(content)) is None:
        key = _CONTENTS.setdefault(content, next(_NUMBERS))
        _CONTENT_OF[key] = content
    return key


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


def _number_digest(number: int) -> str:
    if (digest := _DIGESTS.get(number)) is not None:
        return digest
    content = _CONTENT_OF[number]
    hasher = sha256()
    update = hasher.update
    kind = content[0]
    if kind is tuple or kind is list:
        update(b"u" if kind is tuple else b"l")
        update(b"%d;" % (len(content) - 1))
        for member in content[1:]:
            _feed_key(update, member)
    elif kind is dict:
        update(b"d%d;" % ((len(content) - 1) // 2))
        for index in range(1, len(content), 2):
            _text(update, content[index])
            _feed_key(update, content[index + 1])
    else:
        model = cast(type[BaseModel], kind)
        update(b"M")
        _text(update, f"{model.__module__}.{model.__qualname__}")
        fields = sorted(content[1])
        update(b"%d;" % len(fields))
        for name in fields:
            _text(update, name)
        names = tuple(model.__pydantic_fields__)
        members = content[2:]
        assert len(names) == len(members), (model, names)
        update(b"%d;" % len(members))
        for name, member in zip(names, members):
            _text(update, name)
            _feed_key(update, member)
    digest = hasher.hexdigest()
    _DIGESTS[number] = digest
    return digest


def _feed_key(update: Callable[[bytes], object], key: Hashable) -> None:
    if type(key) is int:
        update(b"k")
        update(_number_digest(key).encode())
    else:
        _feed_scalar(update, cast(tuple, key))


def _scalar_digest(key: tuple) -> str:
    hasher = sha256()
    _feed_scalar(hasher.update, key)
    return hasher.hexdigest()


def _feed_scalar(update: Callable[[bytes], object], key: tuple) -> None:
    cls, value = key
    if cls is str:
        update(b"s")
        _text(update, value)
    elif cls is int:
        update(b"i%d;" % value)
    elif cls is float:
        update(b"f")
        update(value.encode())
        update(b";")
    elif cls is bool:
        update(b"t" if value else b"F")
    elif value is None:
        update(b"n")
    else:
        update(b"x")
        _text(update, f"{cls.__module__}.{cls.__qualname__}")
        base = str if isinstance(value, str) else float if isinstance(value, float) else int
        _feed_scalar(update, (base, value.hex() if base is float else base(value)))


def optional_digest(value: Identified | None) -> str | None:
    return None if value is None else content_digest(value)


_READS: Recent[tuple[object, bytes], BaseModel] = Recent(2048)


def read_payload[ModelT: BaseModel](model: type[ModelT] | TypeAdapter[ModelT], payload: JsonValue) -> ModelT:
    """``model`` validated from ``payload``, once for each distinct payload; equal payloads share the value read.

    ``model`` is a frozen model, or an adapter whose values are frozen models. A payload not read before is
    refused for a non-string key or for text that JSON cannot spell; one read before is known by its content, which
    tells the key ``1`` from ``"1"``, and is not checked again.
    """
    if not isinstance(model, TypeAdapter):
        _require_frozen(model)
    digest = sha256(_payload_content(payload)).digest()
    if (value := _READS.get((model, digest))) is None:
        _refuse_payload(payload)
        if isinstance(model, TypeAdapter):
            value = model.validate_python(payload)
            # The value an adapter reads is the one its own type reads from the same payload.
            value = _READS.get((type(value), digest)) or value
            _READS.put((type(value), digest), value)
        else:
            value = model.model_validate(payload)
        _require_frozen(type(value))
        _READS.put((model, digest), value)
    return cast(ModelT, value)


_MARSHAL_VERSION = 2
"""The last whose bytes depend on content alone: from 3, they also tell which equal strings are one object."""


def _payload_content(payload: JsonValue) -> bytes:
    try:
        return marshal.dumps(payload, _MARSHAL_VERSION)
    except ValueError:  # It holds a read-only object or array, or another subclass, which `marshal` does not write.
        _refuse_payload(payload)
        return marshal.dumps(to_jsonable_python(payload), _MARSHAL_VERSION)


def _refuse_payload(payload: JsonValue) -> None:
    """Raise canonical JSON's error for a non-string key or a lone surrogate in ``payload``."""
    refuse_non_string_keys(payload)
    try:
        to_json(payload, inf_nan_mode="constants")
    except PydanticSerializationError:
        refuse_unspellable_text(payload)
        raise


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


def shared_by_content[**P, T](kept: Recent[tuple, Any]) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Compute a function of one compiler value once per distinct content of it, and keep the results in ``kept``.

    The function's other arguments compare by equality. Its result is shared, so it must be immutable.
    """

    def share(function: Callable[P, T]) -> Callable[P, T]:
        @wraps(function)
        def shared(*args: P.args, **kwargs: P.kwargs) -> T:
            value, *context = args
            key = (function, content_key(value), *context, *sorted(kwargs.items()))
            if (result := kept.get(key)) is None:
                result = function(*args, **kwargs)
                kept.put(key, result)
            return result

        return shared

    return share
