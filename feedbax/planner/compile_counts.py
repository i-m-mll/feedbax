"""Count and time named derivations while a block runs, for the compile's count tests and its profile command.

Nothing is observed outside a `counting` block: the hook uses `sys.monitoring` events on the named functions' code
only while it is entered, so a compile outside it runs exactly as it would without this module.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Iterator, Mapping
from contextlib import contextmanager
import copy
from dataclasses import dataclass, field, is_dataclass
from hashlib import blake2b
import importlib
from inspect import CO_VARARGS, CO_VARKEYWORDS, unwrap
import io
import pickle
import sys
from time import perf_counter
from types import CodeType, MappingProxyType
from typing import Any
import enum

from pydantic import BaseModel

type Arguments = Mapping[str, object]
type Target = Callable[..., object] | str
"""A function, or its ``module:qualified.name``."""


@dataclass(frozen=True)
class Derivation:
    """A function to count, and how to tell its inputs apart, if they are counted."""

    target: Target
    key: Callable[[Arguments], Hashable] | None = None
    """Maps a call's arguments, by parameter name, to the input it counts as. Without it, inputs are not counted."""


@dataclass
class DerivationCount:
    calls: int = 0
    seconds: float = 0.0
    """Inclusive wall time of the outermost calls."""
    inputs: Counter[Hashable] = field(default_factory=Counter)
    """Calls by input, empty unless the derivation counts its inputs. `UNDIGESTED` collects calls whose arguments could
    not be digested."""
    _depth: int = field(default=0, repr=False)
    _started: float = field(default=0.0, repr=False)


UNDIGESTED = "undigested"


@dataclass
class CompileCounts:
    derivations: dict[str, DerivationCount] = field(default_factory=dict)
    """By each target's qualified name."""
    deepcopies: int = 0
    """Calls of `copy.deepcopy` made outside another deep copy."""
    deep_model_copies: int = 0
    """Calls of `model_copy(deep=True)` made outside another deep copy."""

    def __getitem__(self, name: str) -> DerivationCount:
        return self.derivations[name]


def distinct_arguments(arguments: Arguments) -> Hashable:
    """A digest of every argument's content, made only while counting: the hook is measurement, never a memo key.

    Plain data, Pydantic models and dataclass instances are digested by content; anything else (a function, a type, a
    registry, a compiler) counts by identity.
    """
    buffer = io.BytesIO()
    try:
        _ContentPickler(buffer).dump(dict(arguments))
    except Exception:  # noqa: BLE001  A value that cannot be pickled is counted as such, not raised.
        return UNDIGESTED
    return blake2b(buffer.getvalue(), digest_size=16).digest()


_PLAIN = (str, bytes, int, float, complex, bool, type(None), tuple, list, dict, set, frozenset, enum.Enum, BaseModel, MappingProxyType)


class _ContentPickler(pickle.Pickler):
    def __init__(self, buffer: io.BytesIO) -> None:
        super().__init__(buffer, protocol=pickle.HIGHEST_PROTOCOL)

    def persistent_id(self, value: object) -> object:
        if isinstance(value, _PLAIN) or (
            is_dataclass(value) and not isinstance(value, type)
        ):
            return None
        return id(value)

    def reducer_override(self, obj: Any) -> Any:
        if isinstance(obj, MappingProxyType):
            return dict, (dict(obj),)
        return NotImplemented


def _resolve(target: Target) -> tuple[str, CodeType]:
    if isinstance(target, str):
        module, _, qualified = target.partition(":")
        value: object = importlib.import_module(module)
        for part in qualified.split("."):
            value = getattr(value, part)
    else:
        value = target
    function = unwrap(value)  # type: ignore[arg-type]
    return function.__qualname__, function.__code__


def _arguments(frame) -> dict[str, object]:
    code = frame.f_code
    count = code.co_argcount + code.co_kwonlyargcount
    count += bool(code.co_flags & CO_VARARGS) + bool(code.co_flags & CO_VARKEYWORDS)
    names = code.co_varnames[:count]
    values = frame.f_locals
    return {name: values[name] for name in names}


_DEEPCOPY = copy.deepcopy.__code__
_MODEL_COPY = BaseModel.model_copy.__code__


@contextmanager
def counting(*derivations: Derivation | Target) -> Iterator[CompileCounts]:
    """Count calls, inclusive time and, where a derivation asks, distinct inputs of each named function, and count deep
    copies, while the block runs.

    A call counts by the code it runs, whatever name its caller imported the function by, and in any thread.
    """
    counts = CompileCounts()
    watched: dict[CodeType, tuple[DerivationCount, Callable[[Arguments], Hashable] | None]] = {}
    for derivation in derivations:
        if not isinstance(derivation, Derivation):
            derivation = Derivation(derivation)
        name, code = _resolve(derivation.target)
        if name in counts.derivations:
            raise ValueError(f"{name} is counted twice.")
        count = DerivationCount()
        counts.derivations[name] = count
        watched[code] = count, derivation.key
    copying = 0

    def started(code: CodeType, _offset: int) -> None:
        nonlocal copying
        if code is _DEEPCOPY or code is _MODEL_COPY:
            if code is _DEEPCOPY or sys._getframe(1).f_locals["deep"]:
                if not copying:
                    if code is _DEEPCOPY:
                        counts.deepcopies += 1
                    else:
                        counts.deep_model_copies += 1
                copying += 1
            return
        count, key = watched[code]
        count.calls += 1
        if key is not None:
            count.inputs[key(_arguments(sys._getframe(1)))] += 1
        if not count._depth:
            count._started = perf_counter()
        count._depth += 1

    def ended(code: CodeType, _offset: int, _value: object) -> None:
        nonlocal copying
        if code is _DEEPCOPY or code is _MODEL_COPY:
            if copying and (code is _DEEPCOPY or sys._getframe(1).f_locals["deep"]):
                copying -= 1
            return
        if (entry := watched.get(code)) is None:
            return
        count = entry[0]
        count._depth -= 1
        if not count._depth:
            count.seconds += perf_counter() - count._started

    monitoring = sys.monitoring
    events = monitoring.events
    tool = next(identifier for identifier in range(6) if monitoring.get_tool(identifier) is None)
    codes = (*watched, _DEEPCOPY, _MODEL_COPY)
    monitoring.use_tool_id(tool, __name__)
    try:
        monitoring.register_callback(tool, events.PY_START, started)
        monitoring.register_callback(tool, events.PY_RETURN, ended)
        monitoring.register_callback(tool, events.PY_UNWIND, ended)
        for code in codes:
            monitoring.set_local_events(tool, code, events.PY_START | events.PY_RETURN)
        monitoring.set_events(tool, events.PY_UNWIND)
        yield counts
    finally:
        monitoring.set_events(tool, 0)
        for code in codes:
            monitoring.set_local_events(tool, code, 0)
        for event in (events.PY_START, events.PY_RETURN, events.PY_UNWIND):
            monitoring.register_callback(tool, event, None)
        monitoring.free_tool_id(tool)
