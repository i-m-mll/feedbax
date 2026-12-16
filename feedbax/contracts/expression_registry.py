"""Function declarations for checking, lowering, and editor projection."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, NamedTuple

from pydantic import Field

from feedbax.contracts.expression_values import (
    CallValue,
    Dimensions,
    Level,
    NodePath,
    ProblemCode,
    ValueBase,
    ValueRecord,
    ValueType,
)


POINT_INTERPOLATIONS = ("linear", "hold", "cubic")


class FunctionClass(StrEnum):
    MATH = "math"
    SHAPE = "shape"
    DRAW = "draw"
    PENALTY = "penalty"
    SWEEP_RULE = "sweep_rule"


class Evaluation(NamedTuple):
    value: Any
    defined: Any


class StateReset(StrEnum):
    TRIAL = "trial"
    EPOCH = "epoch"


class FunctionParameter(ValueRecord):
    name: str = Field(pattern=r"\S")
    label: str = Field(pattern=r"\S")


class FunctionInfo(ValueRecord):
    id: str
    signature: str
    label: str = Field(pattern=r"\S")
    parameters: tuple[FunctionParameter, ...] = ()
    """The named positional parameters, by which a part of a call is addressed and shown."""
    variadic_parameter: FunctionParameter | None = Field(default=None, exclude_if=lambda value: value is None)
    """The repeated positional parameter of a function with no maximum arity."""
    display_class: FunctionClass
    min_args: int
    max_args: int | None
    keywords: tuple[str, ...] = ()
    implicit_names: dict[str, ValueType] = Field(default_factory=dict)
    level: Level = Level.RUN
    requires_period: bool = False
    random: bool = False
    stateful: bool = False
    reset: StateReset = StateReset.TRIAL
    analysis: bool = Field(default=False, exclude_if=lambda value: not value)
    """Read only in a Compute's formula, as NaN is: anywhere else the value is traced, and NaN there is a fault."""


@dataclass(frozen=True)
class SignatureError:
    code: ProblemCode
    reason: str
    path: NodePath = ()


type Signature = Callable[
    [tuple[ValueType, ...], Mapping[str, ValueType]], ValueType | SignatureError
]


@dataclass(frozen=True)
class OperandHint:
    dimensions: Dimensions | None = None
    base: ValueBase | None = None


type ArgumentContext = Callable[
    [OperandHint, tuple[Dimensions | None, ...], tuple[str, ...]],
    tuple[tuple[OperandHint, ...], Mapping[str, OperandHint]],
]
type ResultDimensions = Callable[[tuple[Dimensions | None, ...]], Dimensions | None]


class Density(NamedTuple):
    """A draw's density over its bulk, ``low`` to ``high``, for arguments that are numbers."""

    low: float
    high: float
    pdf: Callable[[Any], Any]


@dataclass(frozen=True)
class Function:
    info: FunctionInfo
    infer: Signature
    evaluate: Callable[..., Any]
    initial_state: Callable[[ValueType], Any] | None = None
    argument_context: ArgumentContext | None = None
    result_dimensions: ResultDimensions | None = None
    bind: Callable[[Function, CallValue], tuple[Function, CallValue] | SignatureError] | None = None
    density: Callable[..., Density | None] | None = None
    nominal: Callable[..., Any] | None = None
    """A randomized function's representative value for a nominal trial."""
    binding_value_argument: int | None = None
    """A typed argument that the binder preserves without reading its authored syntax."""

    @property
    def positional_names(self) -> tuple[str, ...]:
        return tuple(parameter.name for parameter in self.info.parameters)


class FunctionRegistry:
    def __init__(self) -> None:
        self._entries: dict[str, Function] = {}
        self._sealed = False

    def register(self, entry: Function) -> None:
        info = entry.info
        if self._sealed:
            raise ValueError("The expression function registry is sealed.")
        if info.id in self._entries:
            raise ValueError(f"Expression function {info.id!r} is already registered.")
        if info.stateful != (entry.initial_state is not None):
            raise ValueError(f"Expression function {info.id!r} needs an initial-state declaration.")
        if info.stateful and info.level != Level.STEP:
            raise ValueError(f"Stateful expression function {info.id!r} must run per step.")
        if (
            not info.id
            or info.min_args < 0
            or (info.max_args is not None and info.max_args < info.min_args)
        ):
            raise ValueError("Invalid expression function declaration.")
        names = entry.positional_names
        variadic = info.variadic_parameter
        if (
            len(set(names)) != len(names)
            or (info.max_args is None and (variadic is None or variadic.name in names or len(names) > info.min_args))
            or (info.max_args is not None and (variadic is not None or len(names) != info.max_args))
        ):
            raise ValueError(f"Expression function {info.id!r} needs a label for each positional parameter.")
        self._entries[info.id] = entry

    def resolve(self, key: str) -> Function | None:
        return self._entries.get(key)

    def keys(self) -> tuple[str, ...]:
        """The functions in the order declared, so an editor offers a kind's functions in their declared order."""
        return tuple(self._entries)

    def definitions(self) -> tuple[FunctionInfo, ...]:
        return tuple(self._entries[key].info for key in self.keys())

    def seal(self) -> None:
        self._sealed = True

    @property
    def sealed(self) -> bool:
        return self._sealed
