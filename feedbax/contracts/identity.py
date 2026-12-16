"""The identity of a compiler value by its content: one walk, whose digest the value keeps as long as it lives.

A compiler value (a document, an address, a resolved Model, a request spec, a planned row) is never changed after it is
built: a function that would change one returns a new value. Its content is therefore walked once: the key of a frozen
model, a dataclass, a tuple, a list, a set or a mapping is the SHA-256 of its class, the fields it sets and its members'
keys. It is the same in every process, so it keys both memo tables (`content_key`) and stamps that outlive the process
(`content_digest`).
Nothing here is kept by a count: an entry ends with the value it is about.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Container, Hashable, Iterable, Iterator, Mapping
from contextlib import contextmanager
import copyreg
from dataclasses import fields, is_dataclass
from enum import Enum
from functools import cache, wraps
from hashlib import sha256
import marshal
import threading
from types import MappingProxyType
from typing import Any, Concatenate, cast
from weakref import WeakValueDictionary, ref

from pydantic import BaseModel, JsonValue, TypeAdapter
from pydantic_core import PydanticSerializationError, to_json

from feedbax._frozen_json import FrozenArray, FrozenObject
from feedbax._recent import Recent
from feedbax.contracts.canonical_json import refuse_non_string_keys, refuse_unspellable_text

type Identified = object
"""A compiler value: a model, a dataclass, a tuple, list, set or mapping of compiler values, bytes, a class, or a scalar."""

class _Held(ref):
    """A weak reference to a compiler value, with its ``id``, its key in `_SHARED` and, once asked for, its content's digest."""

    __slots__ = ("key", "digest", "owner")
    key: tuple | None
    digest: bytes | None
    owner: int


_MODELS: dict[int, _Held] = {}
"""By ``id``, each shared value alive, and each other frozen model or dataclass keyed that nothing can change. The entry ends with the value, before its
``id`` can be reused."""
KEYED: Container[int] = _MODELS
_SHARED: dict[tuple, _Held] = {}
"""The one value alive of each content, by its class and its members: a scalar as itself, any other member by its
``id``, which stays that member's while the value holds it."""

def _ended(held: _Held, models: dict[int, _Held] = _MODELS, shared: dict[tuple, _Held] = _SHARED) -> None:
    # The tables are arguments because a process that ends clears this module's names before the last values.
    if models.get(held.owner) is held:
        del models[held.owner]
    if held.key is not None and shared.get(held.key) is held:
        del shared[held.key]


def _hold(value: object, key: tuple | None) -> _Held:
    held = _Held(value, _ended)
    held.key = key
    held.digest = None
    held.owner = owner = id(value)
    _MODELS[owner] = held
    return held


_LONG = 64


class _Walked(threading.local):
    """By ``id``, each long tuple and dataclass this thread walked since `walked_once` began, and its key."""

    values: dict[int, tuple[object, bytes]] | None = None


_walked_here = _Walked()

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
    return made


copyreg.pickle(FrozenObject, lambda value: (freeze_json, (dict(value),)))
copyreg.pickle(FrozenArray, lambda value: (freeze_json, (list(value),)))


class NoContent(TypeError):
    """A value holds something that no content stands for, such as a function."""


class _Unspellable(Exception):
    """A non-string mapping key or a lone surrogate, which canonical JSON refuses with a path."""


def content_key(value: Identified) -> Hashable:
    """A small key equal for two values exactly when their content is equal, types included, in every process.

    Unlike equality, it tells ``True`` from ``1``, ``1`` from ``1.0`` and ``0.0`` from ``-0.0``, and keeps mapping order.
    A frozen model or read-only JSON already keyed is found by identity. A container's key is the SHA-256 of its
    content; a scalar's is its type and value.
    """
    try:
        return _key(value)
    except _Unspellable:
        refuse_unspellable_text(_spelled(value))
        raise


def content_digest(value: Identified) -> str:
    """The SHA-256 of ``value``'s content, the same in every process."""
    key = content_key(value)
    return key.hex() if type(key) is bytes else sha256(_spelling((key,))).hexdigest()


def kept_digest(value: Identified) -> bytes | None:
    """`content_digest` of ``value``, as bytes, if it has been computed and ``value`` keeps it."""
    held = _MODELS.get(id(value))
    return held.digest if held is not None and held() is value else None


@contextmanager
def walked_once() -> Iterator[None]:
    """Until it ends, while nothing walked changes, this thread walks each long tuple and each dataclass once, though
    it cannot keep its own key. Each is held meanwhile."""
    _walked_here.values = {}
    try:
        yield
    finally:
        _walked_here.values = None


def keep_digest(value: Identified, digest: bytes) -> None:
    """Keep ``digest``, which `content_digest` gave an equal value in some process, as that of ``value``, unless
    something in ``value`` can change."""
    if unchanging(value):
        if (held := _MODELS.get(id(value))) is None or held() is not value:
            held = _hold(value, None)
        held.digest = digest


def unchanging(value: object) -> bool:
    """Whether nothing in ``value`` can change: it is a scalar, a frozen model, read-only JSON, or a frozen dataclass,
    tuple, set or read-only mapping of such values."""
    cls = type(value)
    if cls in _ATOMS or cls is bytes or cls is FrozenObject or cls is FrozenArray:
        return True
    if isinstance(value, (tuple, frozenset)):
        return _ATOMS.issuperset(map(type, value)) or all(map(unchanging, value))
    if isinstance(value, BaseModel):
        return bool(value.model_config.get("frozen", False))
    if cls is MappingProxyType:
        return all(map(unchanging, value)) and all(map(unchanging, value.values()))  # type: ignore[attr-defined]
    if is_dataclass(cls):
        if (held := _MODELS.get(id(value))) is not None and held() is value:
            return True
        return cls.__dataclass_params__.frozen and all(unchanging(getattr(value, name)) for name in _field_names(cls))  # type: ignore[attr-defined]
    return isinstance(value, (Enum, type, str, int, float))


def _key(value: object) -> Hashable:
    cls = type(value)
    if cls is str or cls is int or cls is bool or value is None:
        return cls, value
    if cls is float:
        return cls, cast(float, value).hex()
    if cls is tuple:
        if len(cast(tuple, value)) >= _LONG and (walked := _walked_here.values) is not None:
            if (kept := walked.get(id(value))) is None:
                kept = walked[id(value)] = value, _walked(tuple, (), list(map(_key, cast(tuple, value))))
            return kept[1]
        return _walked(tuple, (), list(map(_key, cast(tuple, value))))
    if cls is dict:
        return _mapping_key(cast(dict, value))
    if cls is list:
        return _walked(list, (), list(map(_key, cast(list, value))))
    if cls is FrozenObject or cls is FrozenArray:
        if (held := _MODELS.get(id(value))) is not None and held() is value:
            if (digest := held.digest) is None:
                held.digest = digest = (
                    _mapping_key(cast(Mapping, value)) if cls is FrozenObject
                    else _walked(list, (), list(map(_key, cast(list, value))))
                )
            return digest
    if isinstance(value, BaseModel):
        if not value.model_config.get("frozen", False):
            return _model_key(value)
        if (held := _MODELS.get(id(value))) is None or held() is not value:
            held = _hold(value, None)
        if (digest := held.digest) is None:
            held.digest = digest = _model_key(value)
        return digest
    if isinstance(value, Mapping):
        return _mapping_key(value)
    if isinstance(value, tuple):
        return _walked(tuple, (), list(map(_key, value)))
    if isinstance(value, list):
        return _walked(list, (), list(map(_key, value)))
    if isinstance(value, Enum):
        return cls, value.value
    if isinstance(value, (str, int, float)):
        return cls, value
    if cls is bytes:
        return cls, sha256(cast(bytes, value)).hexdigest()
    if isinstance(value, (frozenset, set)):
        return _walked(cls, (), sorted(map(_key, value), key=lambda key: _spelling((key,))))
    if isinstance(value, type):
        return type, f"{value.__module__}.{value.__qualname__}"
    if is_dataclass(cls):
        if (held := _MODELS.get(id(value))) is not None and held() is value and held.digest is not None:
            return held.digest
        walked = _walked_here.values
        if walked is not None and (kept := walked.get(id(value))) is not None:
            return kept[1]
        names = _field_names(cls)
        digest = _walked(cls, names, [_key(getattr(value, name)) for name in names])
        if cls.__weakrefoffset__ and unchanging(value):
            _hold(value, None).digest = digest
        elif walked is not None:
            walked[id(value)] = value, digest
        return digest
    raise NoContent(f"{cls.__qualname__} has no content key")


@cache
def _field_names(cls: type) -> tuple[str, ...]:
    return tuple(item.name for item in fields(cls))


def _model_key(value: BaseModel) -> bytes:
    return _walked(type(value), sorted(value.model_fields_set), list(map(_key, value.__dict__.values())))


def _mapping_key(value: Mapping) -> bytes:
    if not _TEXT.issuperset(map(type, value)):
        if any(isinstance(key, (str, int, float, type(None))) for key in value):
            raise _Unspellable
        return _walked(dict, (), [_key(part) for pair in value.items() for part in pair])
    return _walked(dict, value, list(map(_key, value.values())))


def _walked(kind: type, names: Collection[str], members: list[Hashable]) -> bytes:
    """The digest of a container of ``kind``: a mapping's ``names`` are its keys, a model's are the fields it states."""
    return sha256(b"%d;%d;%b%b%b" % (len(names), len(members), _kind(kind), _texts(names), _spelling(members))).digest()


@cache
def _kind(kind: type) -> bytes:
    return _texts((kind.__module__, kind.__qualname__))


def _texts(texts: Collection[str]) -> bytes:
    return b"".join([b"%d:%b" % (len(text), text) for text in [text.encode(errors="surrogatepass") for text in texts]])


def _spelling(keys: Iterable[Hashable]) -> bytes:
    """The keys of a container's members, each spelled so that no two lists of keys are spelled alike."""
    parts = []
    for key in keys:
        if type(key) is bytes:
            parts.append(b"k" + key)
            continue
        cls, value = cast(tuple, key)
        if cls is str:
            parts.append(b"s" + _texts((value,)))
        elif cls is float:
            parts.append(b"f%b;" % value.encode())
        elif cls is bool:
            parts.append(b"t" if value else b"F")
        elif cls is int:
            parts.append(b"i%d;" % value)
        elif value is None:
            parts.append(b"n")
        else:
            parts.append(b"x" + _kind(cls) + _spelling((_key(_plain(value)),)))
    return b"".join(parts)


def _plain(value: object) -> str | int | float:
    """A scalar of a subclass of ``str``, ``int`` or ``float``, as that type."""
    base = str if isinstance(value, str) else float if isinstance(value, float) else int
    return base(value)  # type: ignore[arg-type]


def _spelled(value: object) -> object:
    if isinstance(value, BaseModel):
        return value.model_dump(round_trip=True)
    if isinstance(value, Mapping):
        return {key: _spelled(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_spelled(item) for item in value]
    return value


def optional_digest(value: Identified | None) -> str | None:
    return None if value is None else content_digest(value)


def _require_frozen(model: type) -> None:
    """Refuse to share a value of ``model`` unless it cannot change."""
    if not model.model_config.get("frozen", False):
        raise TypeError(f"{model.__qualname__} is shared once read, so it must be frozen")


def derived_once[**P, T](method: Callable[Concatenate[Any, P], T]) -> Callable[Concatenate[Any, P], T]:
    """Compute a method of a shared value once per object and argument list; arguments compare by equality.

    The value itself keeps the result, so both end together even when the result leads back to the value.
    """

    @wraps(method)
    def derived(self: Any, *args: P.args, **kwargs: P.kwargs) -> T:
        try:
            results = self.__derived__
        except AttributeError:
            if not hasattr(type(self), "__derived__"):
                raise TypeError(f"{type(self).__qualname__} is neither a shared model nor a read-only object") from None
            results = {}
            object.__setattr__(self, "__derived__", results)
        key = (method, args, tuple(sorted(kwargs.items())))
        if key not in results:
            results[key] = method(self, *args, **kwargs)
        return cast(T, results[key])

    return derived


_READS: WeakValueDictionary[tuple[object, Hashable], BaseModel] = WeakValueDictionary()
"""Each value read that is alive, by what read it and the content of its payload."""


def read_payload[ModelT: BaseModel](model: type[ModelT] | TypeAdapter[ModelT], payload: JsonValue) -> ModelT:
    """``model`` validated from ``payload``, once for each distinct payload; equal payloads share the value read.

    The value is kept as long as a read-only ``payload`` it was read from; one read from a plain payload is read again
    once nothing holds it. ``model`` is a frozen model, or an adapter whose values are frozen models. A payload not
    read before is refused for a non-string key or for text that JSON cannot spell; one read before is known by its
    content, which tells the key ``1`` from ``"1"``, and is not checked again.
    """
    return cast(ModelT, _read_kept(payload, model) if type(payload) is FrozenObject else _read(payload, model))


def _read(payload: JsonValue, model: type[BaseModel] | TypeAdapter) -> BaseModel:
    if not isinstance(model, TypeAdapter):
        _require_frozen(model)
    key = model, _payload_content(payload)
    if (value := _READS.get(key)) is None:
        _refuse_payload(payload)
        value = model.validate_python(payload) if isinstance(model, TypeAdapter) else model.model_validate(payload)
        _require_frozen(type(value))
        _READS[key] = value
    return value


_read_kept = derived_once(_read)


_MARSHAL_VERSION = 2
"""The last whose bytes depend on content alone: from 3, they also tell which equal strings are one object."""


def _payload_content(payload: JsonValue) -> Hashable:
    """What tells ``payload`` from every payload of other content, and is equal for equal ones of one form: a plain
    one, or one that is or holds a read-only value, whose own content is keyed once."""
    if type(payload) is not FrozenObject:
        try:
            return sha256(marshal.dumps(payload, _MARSHAL_VERSION)).digest()
        except ValueError:  # It holds a read-only object or array, or another subclass, which `marshal` does not write.
            pass
    return content_key(payload)


def _refuse_payload(payload: JsonValue) -> None:
    """Raise canonical JSON's error for a non-string key or a lone surrogate in ``payload``."""
    refuse_non_string_keys(payload)
    try:
        to_json(payload, inf_nan_mode="constants")
    except PydanticSerializationError:
        refuse_unspellable_text(payload)
        raise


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
