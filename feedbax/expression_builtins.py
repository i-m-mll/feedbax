"""The first expression function declarations and their numerical operations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cache, partial
from typing import Any

from feedbax.contracts.expression_sequence import structural_integer
from feedbax.contracts.expression_values import (
    ANGLE,
    DIMENSIONLESS,
    LENGTH,
    TIME,
    CallValue,
    Dimensions,
    Level,
    LiteralValue,
    ProblemCode,
    SignalSpace,
    ValueBase,
    ValueType,
)
from feedbax.contracts.expression_registry import (
    Density,
    Evaluation,
    Function,
    FunctionClass,
    FunctionInfo,
    FunctionParameter,
    FunctionRegistry,
    OperandHint,
    POINT_INTERPOLATIONS,
    SignatureError,
    StateReset,
)


_BOOL = ValueBase.BOOLEAN
_INT = ValueBase.INTEGER
_REAL = ValueBase.REAL
_TEXT = ValueBase.TEXT
_SHAPE = FunctionClass.SHAPE
_DRAW = FunctionClass.DRAW
_PENALTY = FunctionClass.PENALTY


@dataclass(frozen=True)
class CallContext:
    """What a function's evaluation reads besides its arguments.

    ``xp`` is the array namespace it computes with: ``jax.numpy`` where a Task or Objective is traced, ``numpy`` where
    a formula is evaluated over stored arrays. A value holds one member's shape, followed by ``batch`` axes over which
    the formula is evaluated for every member at once, which are 1 where the value does not vary along them.
    """

    xp: Any
    axis: Mapping[str, Any]
    key: Any
    state: Any
    period_seconds: Any
    defined: tuple[Any, ...]
    step: Any
    discrete_uniform: bool
    sequences: tuple[bool, ...] = ()
    batch: int = 0

    def members(self, value) -> tuple[int, ...]:
        """The axes of ``value`` that hold one member's shape."""
        return tuple(range(self.xp.ndim(value) - self.batch))

    def broadcast(self, *values) -> tuple:
        """``values`` broadcast along the batch axes, keeping each one's own member shape."""
        if not self.batch:
            return values
        xp = self.xp
        shape = xp.broadcast_shapes(*(xp.shape(value)[xp.ndim(value) - self.batch:] for value in values))
        return tuple(
            xp.broadcast_to(value, (*xp.shape(value)[:xp.ndim(value) - self.batch], *shape)) for value in values
        )


def _type(reason: str) -> SignatureError:
    return SignatureError(ProblemCode.TYPE_MISMATCH, reason)


def _unit(reason: str) -> SignatureError:
    return SignatureError(ProblemCode.UNIT_MISMATCH, reason)


def _on_argument(error: SignatureError, index: int) -> SignatureError:
    return replace(error, path=("args", index))


_ANGLE_MIXES = {
    "add": "added", "sub": "subtracted",
    **dict.fromkeys(("lt", "le", "gt", "ge", "eq", "ne"), "compared"),
}


def _unequal(operation: str | None, args: tuple[ValueType, ...]) -> SignatureError:
    dimensions = [arg.dimensions for arg in args]
    if operation in _ANGLE_MIXES and sorted(dimensions, key=ANGLE.__eq__) == [DIMENSIONLESS, ANGLE]:
        return _on_argument(
            _unit(
                f"An angle and a plain number cannot be {_ANGLE_MIXES[operation]}. Write the number as an angle, "
                "such as `90deg` or `1.5 rad`, or divide the angle by `1 rad`."
            ),
            dimensions.index(DIMENSIONLESS),
        )
    return _unit("Arguments require equal dimensions.")


def _elementwise(
    args: tuple[ValueType, ...],
    _kwargs: Mapping[str, ValueType],
    *,
    base: ValueBase | None = None,
    dimensions: str = "same",
    boolean: bool = False,
    operation: str | None = None,
) -> ValueType | SignatureError:
    if any((arg.base == _BOOL) != boolean for arg in args):
        return _type("Expected boolean arguments." if boolean else "Expected numeric arguments.")
    shapes = {arg.shape for arg in args if arg.shape}
    if len(shapes) > 1:
        return _type("Argument shapes differ.")
    unit = args[0].dimensions
    if dimensions == "same" and any(arg.dimensions != unit for arg in args[1:]):
        return _unequal(operation, args)
    if dimensions == "dimensionless" and any(arg.dimensions != DIMENSIONLESS for arg in args):
        return _unit("Expected dimensionless arguments.")
    if dimensions in ("product", "quotient"):
        unit = unit.combine(args[1].dimensions, 1 if dimensions == "product" else -1)
    actual_base = base or (
        _BOOL if boolean else _REAL if any(arg.base == _REAL for arg in args) else _INT
    )
    space = _arithmetic_space(operation, args) if operation is not None else None
    if isinstance(space, SignatureError):
        return space
    return ValueType(
        base=actual_base,
        shape=next(iter(shapes), ()),
        dimensions=DIMENSIONLESS if actual_base == _BOOL else unit,
        space=space,
    )


def _arithmetic_space(operation: str, args: tuple[ValueType, ...]) -> SignalSpace | SignatureError | None:
    """The space of a result from its operands' stated spaces: a point moved by a free vector is a point, the
    difference of two points is free, and a free vector scaled by a number is free. A sum of two points, and a free
    vector less a point, are refused; any other combination states no space."""
    if len(args) == 1:
        return "free" if operation in ("neg", "pos") and args[0].space == "free" else None
    left, right = args
    match operation, left.space, right.space:
        case "add", "point", "point":
            return _on_argument(
                _type("Two points cannot be added. Subtract one from the other for the displacement between them."), 1,
            )
        case "sub", "free", "point":
            return _on_argument(_type("A point cannot be subtracted from a free vector."), 1)
        case "sub", "point", "point":
            return "free"
        case "add" | "sub", "point", "free":
            return "point"
        case "add", "free", "point":
            return "point"
        case "add" | "sub", "free", "free":
            return "free"
        case "mul", _, "free" if not left.shape:
            return "free"
        case "mul" | "div", "free", _ if not right.shape:
            return "free"
        case _:
            return None


def _vector(
    args: tuple[ValueType, ...], kwargs: Mapping[str, ValueType]
) -> ValueType | SignatureError:
    if any(arg.shape != args[0].shape for arg in args):
        return _type("Vector members must have the same shape.")
    result = _elementwise(args, kwargs, boolean=all(arg.base == _BOOL for arg in args))
    if isinstance(result, SignatureError):
        return result
    return ValueType(
        base=result.base, dimensions=result.dimensions, shape=(len(args), *result.shape)
    )


def _point(args: tuple[ValueType, ...], kwargs: Mapping[str, ValueType]) -> ValueType | SignatureError:
    if any(arg.shape or arg.base == _BOOL for arg in args):
        return _type("Point coordinates must be numeric scalars.")
    if any(arg.dimensions != LENGTH for arg in args):
        return _unit("Point coordinates must be lengths.")
    result = _vector(args, kwargs)
    return result.model_copy(update={"space": "point"}) if isinstance(result, ValueType) else result


def _index(
    args: tuple[ValueType, ...], _kwargs: Mapping[str, ValueType]
) -> ValueType | SignatureError:
    source, index = args
    if not source.shape or index != ValueType(base=_INT):
        return _type("Indexing needs an array and a scalar integer index.")
    return ValueType(base=source.base, shape=source.shape[1:], dimensions=source.dimensions)


def _where(
    args: tuple[ValueType, ...], kwargs: Mapping[str, ValueType]
) -> ValueType | SignatureError:
    condition, *branches = args
    if condition.base != _BOOL:
        return _type("Where needs a boolean condition.")
    branches = tuple(branches)
    result = _elementwise(branches, kwargs, boolean=all(arg.base == _BOOL for arg in branches))
    if isinstance(result, SignatureError):
        return result
    if condition.shape and result.shape and condition.shape != result.shape:
        return _type("Condition and branch shapes differ.")
    return result.model_copy(update={"shape": result.shape or condition.shape})


def _equality(
    operation: str, args: tuple[ValueType, ...], kwargs: Mapping[str, ValueType]
) -> ValueType | SignatureError:
    texts = [arg.base == _TEXT for arg in args]
    if any(texts):
        if not all(texts):
            return _on_argument(_type("Text is compared only with text."), texts.index(False))
        if len({arg.shape for arg in args if arg.shape}) > 1:
            return _type("Argument shapes differ.")
        return ValueType(base=_BOOL, shape=next((arg.shape for arg in args if arg.shape), ()))
    return _elementwise(
        args, kwargs, base=_BOOL, boolean=all(arg.base == _BOOL for arg in args), operation=operation,
    )


def _norm(
    args: tuple[ValueType, ...],
    kwargs: Mapping[str, ValueType],
    *,
    power: int,
) -> ValueType | SignatureError:
    result = _elementwise(args, kwargs, base=_REAL)
    if isinstance(result, SignatureError):
        return result
    return ValueType(base=_REAL, dimensions=result.dimensions.raised(power))


def _calculator(
    args: tuple[ValueType, ...],
    _kwargs: Mapping[str, ValueType],
    *,
    angle: bool = False,
    result: Dimensions = DIMENSIONLESS,
) -> ValueType | SignatureError:
    """The type of an elementwise function of one number without units, or of an angle where ``angle``."""
    (value,) = args
    if value.base == _BOOL:
        return _on_argument(_type("Expected a numeric argument."), 0)
    if value.dimensions != DIMENSIONLESS and not (angle and value.dimensions == ANGLE):
        return _on_argument(
            _unit("Expected an angle or a number without units." if angle else "Expected a number without units."), 0
        )
    return ValueType(base=_REAL, shape=value.shape, dimensions=result)


def _halved(dimensions: Dimensions) -> Dimensions | None:
    """The dimensions whose square is ``dimensions``, if their exponents are whole."""
    powers = dimensions.model_dump()
    if any(exponent % 2 for exponent in powers.values()):
        return None
    return Dimensions(**{name: exponent // 2 for name, exponent in powers.items()})


def _sqrt(
    args: tuple[ValueType, ...], _kwargs: Mapping[str, ValueType]
) -> ValueType | SignatureError:
    (value,) = args
    if value.base == _BOOL:
        return _on_argument(_type("Expected a numeric argument."), 0)
    if (dimensions := _halved(value.dimensions)) is None:
        return _on_argument(_unit("The square root of this unit has no whole exponents."), 0)
    return ValueType(base=_REAL, shape=value.shape, dimensions=dimensions)


def _sign(
    args: tuple[ValueType, ...], _kwargs: Mapping[str, ValueType]
) -> ValueType | SignatureError:
    (value,) = args
    if value.base == _BOOL:
        return _on_argument(_type("Expected a numeric argument."), 0)
    return ValueType(base=value.base, shape=value.shape)


def _arctangent(
    args: tuple[ValueType, ...], kwargs: Mapping[str, ValueType]
) -> ValueType | SignatureError:
    result = _elementwise(args, kwargs, base=_REAL)
    if isinstance(result, SignatureError):
        return _on_argument(result, 1)
    return ValueType(base=_REAL, shape=result.shape, dimensions=ANGLE)


def _vector_product(
    args: tuple[ValueType, ...], _kwargs: Mapping[str, ValueType], *, cross: bool
) -> ValueType | SignatureError:
    left, right = args
    for index, arg in enumerate(args):
        if arg.base == _BOOL or len(arg.shape) != 1 or cross and arg.shape not in ((2,), (3,)):
            return _on_argument(
                _type("Expected a numeric vector of 2 or 3 components." if cross else "Expected a numeric vector."), index
            )
    if left.shape != right.shape:
        return _on_argument(_type("The vectors differ in length."), 1)
    return ValueType(
        base=_REAL if _REAL in (left.base, right.base) else _INT,
        shape=(3,) if cross and left.shape == (3,) else (),
        dimensions=left.dimensions.combine(right.dimensions),
    )


def _polar(
    args: tuple[ValueType, ...], _kwargs: Mapping[str, ValueType]
) -> ValueType | SignatureError:
    radius, angle = args
    if radius.shape or angle.shape or _BOOL in (radius.base, angle.base):
        return _type("Polar requires numeric scalar radius and angle.")
    if angle.dimensions != ANGLE:
        return _unit("Polar requires an angle.")
    return ValueType(base=_REAL, shape=(2,), dimensions=radius.dimensions)


def _duration(value: ValueType) -> SignatureError | None:
    if value.shape or value.base == _BOOL:
        return _type("Duration must be a numeric scalar.")
    if value.dimensions != TIME:
        return _unit("Duration requires time dimensions.")
    return None


def _endpoints(
    args: tuple[ValueType, ...], kwargs: Mapping[str, ValueType]
) -> ValueType | SignatureError:
    if "over" in kwargs and (error := _duration(kwargs["over"])) is not None:
        return error
    return _elementwise(args, kwargs, base=_REAL)


def _held(
    args: tuple[ValueType, ...], _kwargs: Mapping[str, ValueType]
) -> ValueType | SignatureError:
    condition, duration = args
    if condition != ValueType(base=_BOOL):
        return _type("Held needs a scalar boolean condition.")
    return _duration(duration) or condition


def _filter(
    args: tuple[ValueType, ...], _kwargs: Mapping[str, ValueType]
) -> ValueType | SignatureError:
    value, duration = args
    if value.base == _BOOL:
        return _type("A filter requires numeric values.")
    return _duration(duration) or ValueType(
        base=_REAL, shape=value.shape, dimensions=value.dimensions
    )


def _bernoulli(
    args: tuple[ValueType, ...], kwargs: Mapping[str, ValueType]
) -> ValueType | SignatureError:
    return _elementwise(args, kwargs, base=_BOOL, dimensions="dimensionless")


def _choice(
    args: tuple[ValueType, ...], kwargs: Mapping[str, ValueType]
) -> ValueType | SignatureError:
    if any(arg.shape != args[0].shape for arg in args):
        return _type("Choice members must have the same shape.")
    return _elementwise(args, kwargs, boolean=all(arg.base == _BOOL for arg in args))


def _region(
    args: tuple[ValueType, ...], _kwargs: Mapping[str, ValueType]
) -> ValueType | SignatureError:
    center, radius = args
    if center.shape != (2,) or radius.shape or _BOOL in (center.base, radius.base):
        return _type("A disk requires a numeric 2-vector centre and scalar radius.")
    if center.dimensions != radius.dimensions:
        return _unit("A disk requires equal dimensions for its centre and radius.")
    return ValueType(base=_REAL, shape=(2,), dimensions=center.dimensions)


def _operation(op: str, context: CallContext, *args, **kwargs):
    return getattr(context.xp, op)(*args, **kwargs)


def _real_operation(op: str, context: CallContext, value):
    xp = context.xp
    return getattr(xp, op)(xp.asarray(value, dtype=xp.result_type(value, 1.0)))


def _pi(context: CallContext):
    xp = context.xp
    return xp.asarray(xp.pi, dtype=float)


def _nan(context: CallContext):
    xp = context.xp
    return xp.asarray(xp.nan, dtype=float)


def _isnan_type(args: tuple[ValueType, ...], _kwargs: Mapping[str, ValueType]) -> ValueType | SignatureError:
    (value,) = args
    if value.base not in (_REAL, _INT):
        return _on_argument(_type("Expected a numeric argument."), 0)
    return ValueType(base=_BOOL, shape=value.shape)


def _power(context: CallContext, base, exponent):
    xp = context.xp
    return xp.power(xp.asarray(base, dtype=xp.result_type(base, 1.0)), exponent)


def _sigmoid(context: CallContext, value):
    xp = context.xp
    return 0.5 + 0.5 * xp.tanh(0.5 * value)


def _softplus(context: CallContext, value):
    return context.xp.logaddexp(value, 0.0)


def _stack(context: CallContext, *args):
    xp = context.xp
    if context.sequences:
        return xp.concatenate(context.broadcast(*(
            arg if sequence else xp.expand_dims(arg, 0)
            for arg, sequence in zip(args, context.sequences, strict=True)
        )))
    return xp.stack(context.broadcast(*args))


def _at(context: CallContext, array, index):
    xp = context.xp
    if not context.batch:
        return xp.take(array, index, axis=0)
    rank = xp.ndim(index) - context.batch
    if all(size == 1 for size in xp.shape(index)[rank:]):
        return xp.take(array, xp.reshape(index, xp.shape(index)[:rank]), axis=0)
    member = xp.ndim(array) - context.batch - 1
    positions = xp.reshape(index, (1,) * (1 + member) + xp.shape(index))
    return xp.take_along_axis(array, positions, axis=0)[0]


def _polar_value(context: CallContext, radius, angle):
    xp = context.xp
    return radius * xp.stack([xp.cos(angle), xp.sin(angle)])


def _norm_value(power: int, context: CallContext, value, other=None):
    xp = context.xp
    vector = value if other is None else value - other
    squared = xp.sum(xp.square(vector), axis=context.members(vector))
    return squared if power == 2 else xp.sqrt(squared)


def _dot(context: CallContext, left, right):
    return context.xp.vecdot(left, right, axis=0)


def _cross(context: CallContext, left, right):
    if context.xp.shape(left)[0] == 2:
        return left[0] * right[1] - left[1] * right[0]
    return context.xp.cross(*context.broadcast(left, right), axis=0)


def _huber(context: CallContext, value, delta=1.0):
    xp = context.xp
    valid = xp.isfinite(delta) & (delta > 0)
    delta = xp.where(valid, delta, 1.0)
    absolute = xp.abs(value)
    penalties = xp.where(absolute <= delta, 0.5 * xp.square(value), delta * (absolute - 0.5 * delta))
    return Evaluation(xp.sum(penalties, axis=context.members(penalties)), valid & _all_defined(context))


def _hold(_context: CallContext, value):
    return value


def _interpolate(minimum_jerk: bool, context: CallContext, start, stop, *, over=None):
    xp = context.xp

    duration = context.axis["T"] if over is None else over
    fraction = xp.clip(context.axis["t"] / duration, 0, 1)
    if minimum_jerk:
        fraction = fraction**3 * (10 + fraction * (-15 + 6 * fraction))
    return start + (stop - start) * fraction


def _truncexp_quantile(mean, low, high, quantile):
    import jax.numpy as jnp

    width = -jnp.expm1(-(high - low) / mean)
    return low - mean * jnp.log1p(-quantile * width)


def _nominal_sample(family: str, context: CallContext, *args, weights=None):
    xp = context.xp

    match family:
        case "uniform" if context.discrete_uniform:
            low, high = args
            return (low + high + 1) // 2
        case "uniform":
            low, high = args
            return low + (high - low) / 2
        case "loguniform":
            low, high = args
            return xp.exp((xp.log(low) + xp.log(high)) / 2)
        case "normal":
            mean, sd = args
            return xp.broadcast_to(mean, xp.broadcast_shapes(xp.shape(mean), xp.shape(sd)))
        case "bernoulli":
            return args[0] > 0.5
        case "choice":
            members = _stack(context, *args)
            if context.sequences:
                eligible = xp.concatenate(tuple(
                    xp.broadcast_to(xp.all(defined), (xp.shape(arg)[0] if sequence else 1,))
                    for arg, defined, sequence in zip(args, context.defined, context.sequences, strict=True)
                ))
            else:
                eligible = xp.asarray(context.defined, dtype=bool)
            parts = xp.ones(members.shape[0]) if weights is None else weights
            eligible = eligible & (parts > 0)
            winner = xp.argmax(xp.where(eligible, parts, -1))
            return Evaluation(members[winner], xp.any(eligible))
        case "truncexp":
            return _truncexp_quantile(*args, 0.5)
        case "uniform_region":
            return args[0]
    raise AssertionError(family)


def _sample(family: str, context: CallContext, *args, weights=None):
    xp = context.xp
    import jax.random as random

    key = context.key
    match family:
        case "uniform" if context.discrete_uniform:
            low, high = args
            return random.randint(key, (), low, high + 1)
        case "uniform" | "loguniform":
            lo, hi = args
            shape = xp.broadcast_shapes(xp.shape(lo), xp.shape(hi))
            if family == "uniform":
                return random.uniform(key, shape, minval=lo, maxval=hi)
            return xp.exp(random.uniform(key, shape, minval=xp.log(lo), maxval=xp.log(hi)))
        case "normal":
            center, sd = args
            return center + sd * random.normal(
                key, xp.broadcast_shapes(xp.shape(center), xp.shape(sd))
            )
        case "bernoulli":
            return random.bernoulli(key, args[0])
        case "choice" if weights is not None:
            return random.choice(key, _stack(context, *args), axis=0, p=weights / weights.sum())
        case "choice":
            members = _stack(context, *args)
            return members[random.randint(key, (), 0, members.shape[0])]
        case "truncexp":
            mean, lo, hi = args
            shape = xp.broadcast_shapes(*(xp.shape(arg) for arg in args))
            return _truncexp_quantile(mean, lo, hi, random.uniform(key, shape))
        case "uniform_region":
            center, radius = args
            radial_key, angular_key = random.split(key)
            angle = 2 * xp.pi * random.uniform(angular_key)
            return center + _polar_value(
                context, radius * xp.sqrt(random.uniform(radial_key)), angle
            )
    raise AssertionError(family)


def _uniform_density(low: float, high: float) -> Density | None:
    if not low < high:
        return None
    return Density(low, high, lambda x: (x >= low) & (x <= high))


def _loguniform_density(low: float, high: float) -> Density | None:
    if not 0 < low < high:
        return None
    return Density(low, high, lambda x: ((x >= low) & (x <= high)) / x)


def _normal_density(mean: float, sd: float) -> Density | None:
    if not sd > 0:
        return None
    import numpy as np

    return Density(mean - 3 * sd, mean + 3 * sd, lambda x: np.exp(-0.5 * ((x - mean) / sd) ** 2))


def _truncexp_density(mean: float, low: float, high: float) -> Density | None:
    if not (mean > 0 and low < high):
        return None
    import numpy as np

    return Density(low, high, lambda x: np.exp(-(x - low) / mean))


def _choose(context: CallContext, condition, yes, no):
    xp = context.xp

    test_defined, yes_defined, no_defined = context.defined
    return Evaluation(
        xp.where(condition, yes, no),
        test_defined & xp.all(xp.where(condition, yes_defined, no_defined)),
    )


def _held_value(context: CallContext, condition, duration):
    xp = context.xp

    from feedbax.runtime.timing import runtime_time_steps

    condition = condition & context.defined[0] & context.defined[1]
    start = xp.where(condition, xp.where(context.state < 0, context.step, context.state), -1)
    steps = runtime_time_steps(duration, context.period_seconds)
    valid = (duration == 0) | ((duration > 0) & (steps > 0) & xp.isfinite(duration))
    return condition & valid & (context.step - start >= steps), start


def _filtered(ou: bool, context: CallContext, value, tau, *, nominal=False):
    xp = context.xp
    import jax.random as random

    previous = xp.broadcast_to(context.state, value.shape)
    mix = -xp.expm1(-context.period_seconds / tau)
    if ou:
        innovation = 0 if nominal else random.normal(context.key, value.shape)
        result = (1 - mix) * previous + value * xp.sqrt(mix * (2 - mix)) * innovation
    else:
        result = previous + mix * (value - previous)
    return result, xp.where(context.defined[0] & context.defined[1], result, previous)


def _difference_type(order, derivative, args, _kwargs):
    (value,) = args
    if value.base == _BOOL or len(value.shape) > 1:
        return _type("A backward difference needs a numeric scalar or vector.")
    if not derivative:
        return value
    return ValueType(
        base=_REAL, shape=value.shape, dimensions=value.dimensions.combine(TIME, -order)
    )


def _difference_state(order, value):
    import jax.numpy as jnp

    return (
        jnp.zeros((order, *value.shape), dtype=int if value.base == _INT else float),
        jnp.zeros(order, dtype=bool),
    )


def _difference(order, derivative, context, value):
    import jax.lax as lax
    xp = context.xp

    history, present = context.state

    def subtract(current, predecessor):
        value, defined = current
        previous, available = predecessor
        return (value - previous, defined & available), current

    current = (xp.asarray(value, dtype=history.dtype), context.defined[0])
    (value, defined), history = lax.scan(subtract, current, (history, present))
    if derivative:
        value = value / context.period_seconds**order
    return Evaluation(value, defined), history


def _difference_context(order, derivative, expected, _known, _keywords):
    dimensions = expected.dimensions
    if derivative and dimensions is not None:
        dimensions = dimensions.combine(TIME, order)
    return (OperandHint(dimensions, expected.base),), {}


def _difference_dimensions(order, derivative, known):
    (dimension,) = known
    if derivative and dimension is not None:
        return dimension.combine(TIME, -order)
    return dimension


def _power_type(power: int, args, kwargs):
    result = _elementwise(args, kwargs, base=_REAL, dimensions="base")
    if isinstance(result, SignatureError):
        return result
    return result.model_copy(update={"dimensions": result.dimensions.raised(power)})


def _power_context(power: int, expected: OperandHint, known, keywords):
    base = None
    if expected.dimensions is not None and power:
        exponents = expected.dimensions.model_dump()
        if not any(exponent % power for exponent in exponents.values()):
            base = Dimensions(**{name: exponent // power for name, exponent in exponents.items()})
    return (OperandHint(base, _REAL), OperandHint(DIMENSIONLESS, _REAL)), {}


def _bind_power(function, node):
    """A whole-number exponent written as a constant raises the base's unit to that power; any other exponent needs a
    base without units."""
    try:
        power = structural_integer(node.args[1])
    except ValueError:
        return function, node
    return replace(
        function,
        infer=partial(_power_type, power),
        argument_context=partial(_power_context, power),
        result_dimensions=lambda known: known[0].raised(power) if known[0] is not None else None,
    ), node


def _bind_difference(derivative, function, node):
    if len(node.args) == 2 and "n" in node.kwargs:
        return SignatureError(
            ProblemCode.ARITY, "Difference order was supplied twice.", ("kwargs", "n")
        )
    order_path = ("args", 1) if len(node.args) == 2 else ("kwargs", "n")
    size = node.args[1] if len(node.args) == 2 else node.kwargs.get("n", LiteralValue(value=1))
    try:
        order = structural_integer(size)
    except ValueError:
        order = 0
    if order < 1:
        return SignatureError(
            ProblemCode.STRUCTURE,
            "Difference order must be a positive whole number or an expression of family indices that gives one.",
            order_path,
        )
    return replace(
        function,
        infer=partial(_difference_type, order, derivative),
        evaluate=partial(_difference, order, derivative),
        initial_state=partial(_difference_state, order),
        argument_context=partial(_difference_context, order, derivative),
        result_dimensions=partial(_difference_dimensions, order, derivative),
    ), node.model_copy(update={"args": node.args[:1], "kwargs": {}})


def _lag_state(steps, value_type):
    import jax.numpy as jnp

    dtype = {_BOOL: bool, _INT: int, _REAL: float}[value_type.base]
    return jnp.zeros((steps, *value_type.shape), dtype=dtype), jnp.zeros(steps, dtype=bool)


def _lag(context, value):
    xp = context.xp

    history, present = context.state
    value = xp.asarray(value, dtype=history.dtype)
    state = (
        xp.concatenate((history[1:], value[None])),
        xp.concatenate((present[1:], xp.all(xp.asarray(context.defined[0]))[None])),
    )
    return Evaluation(history[0], present[0]), state


def _bind_lag(function, node):
    try:
        steps = structural_integer(node.args[1])
    except ValueError:
        steps = -1
    if steps < 0:
        return SignatureError(
            ProblemCode.STRUCTURE,
            "Lag steps must be a non-negative whole number, or an expression of family indices that gives one.",
            ("args", 1),
        )
    if steps == 0:
        return replace(
            function, info=function.info.model_copy(update={"level": Level.RUN, "stateful": False}),
            initial_state=None, evaluate=lambda _context, value: value,
        ), node.model_copy(update={"args": node.args[:1]})
    return replace(
        function, initial_state=partial(_lag_state, steps)
    ), node.model_copy(update={"args": node.args[:1]})


def _pulse_type(args, kwargs):
    low, high, at, width = args
    durations = (at, width, *kwargs.values())
    for duration in durations:
        if error := _duration(duration):
            return error
    return _elementwise((low, high), {}, boolean=low.base == _BOOL)


def _pulse(context, low, high, at, width, *, every=None):
    xp = context.xp

    def steps(seconds):
        return xp.rint(seconds / context.period_seconds)

    offset = steps(context.axis["t"]) - steps(at)
    local = offset
    rounded_width = steps(width)
    valid = (width == 0) | (rounded_width > 0)
    if every is not None:
        interval = steps(every)
        valid = valid & (interval > 0)
        local = xp.mod(offset, xp.maximum(interval, 1))
    high_now = (offset >= 0) & (local < rounded_width)
    return Evaluation(xp.where(high_now, high, low), valid & _all_defined(context))


def _points_type(mode, args, kwargs):
    at, values = args
    if len(at.shape) != 1 or at.base == _BOOL or at.dimensions != DIMENSIONLESS:
        return _type("Point positions must be a vector of dimensionless numbers.")
    if not values.shape:
        return _type("Point values must be a list.")
    if at.shape[0] != values.shape[0]:
        return SignatureError(
            ProblemCode.LIST_COUNT, "Point positions and values need the same count."
        )
    if "over" in kwargs and (error := _duration(kwargs["over"])):
        return error
    if mode != "hold" and values.base == _BOOL:
        return _type("Interpolated point values must be numeric.")
    return ValueType(
        base=values.base if mode == "hold" else _REAL,
        shape=values.shape[1:],
        dimensions=values.dimensions,
    )


def _bind_points(function, node):
    mode = node.kwargs.get("interp", CallValue(function="linear"))
    if (
        not isinstance(mode, CallValue)
        or mode.function not in POINT_INTERPOLATIONS
        or mode.args
        or mode.kwargs
    ):
        return SignatureError(
            ProblemCode.STRUCTURE,
            "Point interpolation must be linear, hold, or cubic.",
            ("kwargs", "interp"),
        )
    positions = node.args[0]
    if (
        isinstance(positions, CallValue)
        and positions.function == "vector"
        and all(
            isinstance(item, LiteralValue) and item.unit is None and type(item.value) is not bool
            for item in positions.args
        )
    ):
        values = [item.value for item in positions.args]
        if any(left >= right for left, right in zip(values, values[1:])):
            return SignatureError(
                ProblemCode.STRUCTURE, "Point positions must be strictly increasing.", ("args", 0)
            )
    return replace(
        function,
        infer=partial(_points_type, mode.function),
        evaluate=partial(_points, mode.function),
    ), node.model_copy(
        update={"kwargs": {key: value for key, value in node.kwargs.items() if key != "interp"}}
    )


def _all_defined(context):
    valid = True
    for available in context.defined:
        valid = valid & available
    return valid


def _points(mode, context, at, values, *, over=None):
    xp = context.xp

    from feedbax._interpolation import catmull_rom

    duration = context.axis["T"] if over is None else over
    u = xp.clip(context.axis["t"] / duration, at[0], at[-1])
    count = at.shape[0]
    valid = (duration > 0) & xp.all(at[1:] > at[:-1]) & _all_defined(context)
    if count == 1:
        return Evaluation(values[0], valid)
    left = xp.searchsorted(at, u, side="right") - 1
    if mode == "hold":
        return Evaluation(values[left], valid)
    left = xp.minimum(left, count - 2)
    right = left + 1
    interval = at[right] - at[left]
    fraction = (u - at[left]) / xp.where(interval > 0, interval, 1)
    start, stop = values[left], values[right]
    if mode == "linear":
        value = start + (stop - start) * fraction
    else:
        value = catmull_rom(
            values[xp.maximum(left - 1, 0)],
            start,
            stop,
            values[xp.minimum(right + 1, count - 1)],
            fraction,
        )
    return Evaluation(value, valid)


def _noise(context, mean, sd):
    xp = context.xp
    import jax.random as random

    shape = xp.broadcast_shapes(mean.shape, sd.shape)
    return mean + sd * random.normal(context.key, shape)


def _filter_state(value: ValueType):
    import jax.numpy as jnp

    return jnp.zeros(value.shape, dtype=float)


def _huber_type(
    args: tuple[ValueType, ...], kwargs: Mapping[str, ValueType]
) -> ValueType | SignatureError:
    if len(args) == 2 and args[1].shape:
        return _type("Huber delta must be scalar.")
    return _norm(args, kwargs, power=2)


def _bind_huber(function: Function, node: CallValue) -> tuple[Function, CallValue] | SignatureError:
    if len(node.args) == 2:
        delta = node.args[1]
        if isinstance(delta, LiteralValue) and type(delta.value) is not bool and delta.value <= 0:
            return SignatureError(ProblemCode.TYPE_MISMATCH, "Huber delta must be positive.", ("args", 1))
    return function, node


def _operand_context(
    expected: OperandHint,
    known: tuple[Dimensions | None, ...],
    keywords: tuple[str, ...],
    *,
    start: int = 0,
    stop: int | None = None,
    fixed: Mapping[int, OperandHint] | None = None,
    base: ValueBase | None = None,
    dimensionless: bool = False,
):
    indices = range(start, len(known) if stop is None else stop)
    anchor = (
        DIMENSIONLESS
        if dimensionless
        else next(
            (known[i] for i in indices if known[i] is not None),
            expected.dimensions,
        )
    )
    hints = tuple(
        OperandHint(anchor, base or expected.base) if i in indices else OperandHint()
        for i in range(len(known))
    )
    return tuple((fixed or {}).get(i, hint) for i, hint in enumerate(hints)), {
        key: OperandHint(TIME, _REAL) for key in keywords if key in ("over", "every")
    }


def _arithmetic_context(expected: OperandHint, known, _keywords):
    left = expected.dimensions if all(unit is None for unit in known) else None
    return (OperandHint(left, expected.base), OperandHint(base=expected.base)), {}


def _squared_context(expected: OperandHint, known, keywords):
    operand = _halved(expected.dimensions) if expected.dimensions is not None else None
    return _operand_context(OperandHint(operand, _REAL), known, keywords)


def _root_context(expected: OperandHint, known, keywords):
    operand = expected.dimensions.raised(2) if expected.dimensions is not None else None
    return _operand_context(OperandHint(operand, _REAL), known, keywords)


def _unexpected_context(_expected: OperandHint, known, keywords, *, base: ValueBase | None = None):
    """Hints of a function whose result's unit says nothing about its operands'."""
    return _operand_context(OperandHint(base=base), known, keywords)


def _known_result(known, *, start=0, stop=None, power=1):
    selected = next((unit for unit in known[start:stop] if unit is not None), None)
    return selected.raised(power) if selected is not None else None


def _known_arithmetic(known, *, power):
    if all(unit is None for unit in known):
        return None
    left, right = (unit or DIMENSIONLESS for unit in known)
    return left.combine(right, power)


def register_builtins(registry: FunctionRegistry) -> None:
    """Register one typed implementation per supported function."""

    def add(
        name,
        parameters,
        count,
        infer,
        evaluate,
        *,
        display_class=FunctionClass.MATH,
        keywords=(),
        implicit_names=None,
        level=Level.RUN,
        random=False,
        initial_state=None,
        requires_period=False,
        argument_context=_operand_context,
        result_dimensions=_known_result,
        reset=StateReset.TRIAL,
        bind=None,
        binding_value_argument=None,
        label,
        signature=None,
        variadic_parameter=None,
        density=None,
        nominal=None,
        analysis=False,
    ):
        minimum, maximum = count if isinstance(count, tuple) else (count, count)
        if signature is None:
            names = [parameter for parameter, _ in parameters]
            if variadic_parameter is not None:
                names.append(f"{variadic_parameter[0]}…")
            signature = ", ".join(names)
        registry.register(
            Function(
                FunctionInfo(
                    id=name,
                    signature=name if maximum == 0 else f"{name}({signature})",
                    label=label,
                    parameters=tuple(FunctionParameter(name=item, label=text) for item, text in parameters),
                    variadic_parameter=FunctionParameter(name=variadic_parameter[0], label=variadic_parameter[1])
                    if variadic_parameter is not None else None,
                    display_class=display_class,
                    min_args=minimum,
                    max_args=maximum,
                    keywords=keywords,
                    implicit_names=implicit_names or {},
                    level=level,
                    random=random,
                    stateful=initial_state is not None,
                    requires_period=requires_period,
                    reset=reset,
                    analysis=analysis,
                ),
                infer,
                evaluate,
                initial_state,
                argument_context,
                result_dimensions,
                bind,
                density,
                nominal,
                binding_value_argument,
            )
        )

    operands = (("x", "Left"), ("y", "Right"))
    value = (("x", "Value"),)
    for name, label, operator, dimensions, output in (
        ("add", "Add", "add", "same", None),
        ("sub", "Subtract", "subtract", "same", None),
        ("mul", "Multiply", "multiply", "product", None),
        ("div", "Divide", "true_divide", "quotient", _REAL),
        ("mod", "Remainder", "remainder", "same", None),
        ("lt", "Less than", "less", "same", _BOOL),
        ("le", "Less than or equal", "less_equal", "same", _BOOL),
        ("gt", "Greater than", "greater", "same", _BOOL),
        ("ge", "Greater than or equal", "greater_equal", "same", _BOOL),
        ("min", "Minimum", "minimum", "same", None),
        ("max", "Maximum", "maximum", "same", None),
    ):
        add(
            name,
            operands,
            2,
            partial(
                _elementwise, base=output, dimensions=dimensions,
                operation=name,
            ),
            partial(_operation, operator),
            argument_context=_arithmetic_context
            if dimensions in ("product", "quotient")
            else _operand_context,
            result_dimensions=(
                partial(_known_arithmetic, power=1 if dimensions == "product" else -1)
                if dimensions in ("product", "quotient")
                else (lambda _: DIMENSIONLESS)
                if output == _BOOL
                else _known_result
            ),
            label=label,
        )
    add(
        "pow",
        (("base", "Base"), ("exponent", "Exponent")),
        2,
        partial(_elementwise, base=_REAL, dimensions="dimensionless"),
        _power,
        argument_context=partial(_operand_context, base=_REAL, dimensionless=True),
        result_dimensions=lambda _: DIMENSIONLESS,
        bind=_bind_power,
        binding_value_argument=0,
        label="Power",
    )
    for name, label, operator in (("eq", "Equal", "equal"), ("ne", "Not equal", "not_equal")):
        add(
            name,
            operands,
            2,
            partial(_equality, name),
            partial(_operation, operator),
            result_dimensions=lambda _: DIMENSIONLESS,
            label=label,
        )
    for name, label, operator, count in (
        ("and", "And", "logical_and", 2),
        ("or", "Or", "logical_or", 2),
        ("not", "Not", "logical_not", 1),
    ):
        add(
            name,
            (("condition", "Condition"),) if count == 1 else (("left", "Left"), ("right", "Right")),
            count,
            partial(_elementwise, boolean=True),
            partial(_operation, operator),
            argument_context=partial(_operand_context, dimensionless=True),
            result_dimensions=lambda _: DIMENSIONLESS,
            label=label,
        )
    for name, label, operator in (("neg", "Negate", "negative"), ("pos", "Unary plus", "positive"), ("abs", "Absolute value", "abs")):
        add(
            name,
            value,
            1,
            partial(_elementwise, operation=name),
            partial(_operation, operator),
            display_class=_PENALTY if name == "abs" else FunctionClass.MATH,
            label=label,
        )
    add("clip", (*value, ("low", "Low"), ("high", "High")), 3, _elementwise, partial(_operation, "clip"), label="Clip")
    add(
        "where",
        (("condition", "Condition"), ("yes", "If true"), ("no", "If false")),
        3,
        _where,
        _choose,
        argument_context=partial(_operand_context, start=1),
        result_dimensions=partial(_known_result, start=1),
        label="Conditional",
    )
    add("vector", (), (1, None), _vector, _stack, label="Vector", variadic_parameter=("values", "Value"))
    add(
        "point", (("x", "X"), ("y", "Y"), ("z", "Z")), (2, 3), _point, _stack,
        signature="x, y[, z]",
        argument_context=partial(_operand_context, base=_REAL), result_dimensions=lambda _: LENGTH,
        label="Point",
    )
    add(
        "index",
        (("array", "Array"), ("index", "Index")),
        2,
        _index,
        _at,
        argument_context=partial(
            _operand_context, stop=1, fixed={1: OperandHint(DIMENSIONLESS, _INT)}
        ),
        result_dimensions=partial(_known_result, stop=1),
        label="Element at index",
    )
    add(
        "polar",
        (("radius", "Radius"), ("angle", "Angle")),
        2,
        _polar,
        _polar_value,
        argument_context=partial(
            _operand_context, stop=1, base=_REAL, fixed={1: OperandHint(ANGLE, _REAL)}
        ),
        result_dimensions=partial(_known_result, stop=1),
        label="Polar coordinates",
    )
    for name, label, power, count in (("norm", "Norm", 1, 1), ("sqnorm", "Squared norm", 2, 1), ("dist", "Distance", 1, 2)):
        add(
            name,
            value if count == 1 else operands,
            count,
            partial(_norm, power=power),
            partial(_norm_value, power),
            display_class=_PENALTY if count == 1 else FunctionClass.MATH,
            argument_context=partial(_operand_context, base=_REAL),
            result_dimensions=partial(_known_result, power=power),
            label=label,
        )
    add(
        "huber",
        (*value, ("delta", "Delta")),
        (1, 2),
        _huber_type,
        _huber,
        signature="x[, delta]",
        display_class=_PENALTY,
        argument_context=_squared_context,
        result_dimensions=partial(_known_result, power=2),
        bind=_bind_huber,
        label="Huber loss",
    )
    for name, label, nonlinear in (("sigmoid", "Sigmoid", _sigmoid), ("softplus", "Softplus", _softplus)):
        add(
            name,
            value,
            1,
            partial(_elementwise, base=_REAL, dimensions="dimensionless"),
            nonlinear,
            argument_context=partial(_operand_context, base=_REAL, dimensionless=True),
            result_dimensions=lambda _: DIMENSIONLESS,
            label=label,
        )
    add("pi", (), 0, lambda _args, _kwargs: ValueType(base=_REAL), _pi, result_dimensions=lambda _: DIMENSIONLESS, label="Pi")
    # NaN has no unit of its own: like a number written without one, it takes the unit of the value beside it.
    add("nan", (), 0, lambda _args, _kwargs: ValueType(base=_REAL), _nan, result_dimensions=lambda _: None,
        analysis=True, label="Not a number")
    add("isnan", value, 1, _isnan_type, partial(_operation, "isnan"), result_dimensions=lambda _: DIMENSIONLESS,
        analysis=True, label="Is not a number")
    for name, label, operator, angle, result in (
        ("exp", "Exponential", "exp", False, DIMENSIONLESS),
        ("log", "Natural logarithm", "log", False, DIMENSIONLESS),
        ("log10", "Base-10 logarithm", "log10", False, DIMENSIONLESS),
        ("sin", "Sine", "sin", True, DIMENSIONLESS),
        ("cos", "Cosine", "cos", True, DIMENSIONLESS),
        ("tan", "Tangent", "tan", True, DIMENSIONLESS),
        ("asin", "Arcsine", "arcsin", False, ANGLE),
        ("acos", "Arccosine", "arccos", False, ANGLE),
        ("atan", "Arctangent", "arctan", False, ANGLE),
        ("sinh", "Hyperbolic sine", "sinh", False, DIMENSIONLESS),
        ("cosh", "Hyperbolic cosine", "cosh", False, DIMENSIONLESS),
        ("tanh", "Hyperbolic tangent", "tanh", False, DIMENSIONLESS),
        ("floor", "Round down", "floor", False, DIMENSIONLESS),
        ("ceil", "Round up", "ceil", False, DIMENSIONLESS),
        ("round", "Round to nearest", "round", False, DIMENSIONLESS),
    ):
        add(
            name,
            value,
            1,
            partial(_calculator, angle=angle, result=result),
            partial(_real_operation, operator),
            argument_context=partial(_operand_context, base=_REAL, dimensionless=True),
            result_dimensions=lambda _, result=result: result,
            label=label,
        )
    add(
        "atan2",
        (("y", "Y"), ("x", "X")),
        2,
        _arctangent,
        partial(_operation, "arctan2"),
        argument_context=partial(_unexpected_context, base=_REAL),
        result_dimensions=lambda _: ANGLE,
        label="Angle of a vector",
    )
    add(
        "sqrt",
        value,
        1,
        _sqrt,
        partial(_real_operation, "sqrt"),
        argument_context=_root_context,
        result_dimensions=lambda known: _halved(known[0]) if known[0] is not None else None,
        label="Square root",
    )
    add(
        "sign",
        value,
        1,
        _sign,
        partial(_operation, "sign"),
        argument_context=_unexpected_context,
        result_dimensions=lambda _: DIMENSIONLESS,
        label="Sign",
    )
    for name, label, product in (("dot", "Dot product", _dot), ("cross", "Cross product", _cross)):
        add(
            name,
            operands,
            2,
            partial(_vector_product, cross=name == "cross"),
            product,
            argument_context=_arithmetic_context,
            result_dimensions=partial(_known_arithmetic, power=1),
            label=label,
        )
    for name, label in (("diff", "Finite difference"), ("ddt", "Time derivative")):
        derivative = name == "ddt"
        add(
            name,
            (*value, ("n", "Steps")),
            (1, 2),
            partial(_difference_type, 1, derivative),
            partial(_difference, 1, derivative),
            signature="x, n=1",
            keywords=("n",),
            level=Level.STEP,
            initial_state=partial(_difference_state, 1),
            requires_period=derivative,
            bind=partial(_bind_difference, derivative),
            label=label,
        )
    add(
        "lag",
        (("signal", "Signal"), ("steps", "Steps")),
        2,
        lambda args, _: args[0],
        _lag,
        level=Level.STEP,
        initial_state=partial(_lag_state, 1),
        bind=_bind_lag,
        binding_value_argument=0,
        label="Lag",
    )
    time = ValueType(base=_REAL, dimensions=TIME)
    add(
        "pulse",
        (("low", "Low"), ("high", "High"), ("at", "Start"), ("width", "Width")),
        4,
        _pulse_type,
        _pulse,
        signature="low, high, at, width, every=none",
        keywords=("every",),
        implicit_names={"t": time},
        level=Level.STEP,
        display_class=_SHAPE,
        requires_period=True,
        result_dimensions=partial(_known_result, stop=2),
        argument_context=partial(
            _operand_context,
            stop=2,
            fixed={2: OperandHint(TIME, _REAL), 3: OperandHint(TIME, _REAL)},
        ),
        label="Pulse",
    )
    add(
        "points",
        (("at", "Positions"), ("values", "Values")),
        2,
        partial(_points_type, "linear"),
        partial(_points, "linear"),
        signature="at, values, interp=linear, over=T",
        keywords=("interp", "over"),
        implicit_names={"t": time, "T": time},
        display_class=_SHAPE,
        level=Level.STEP,
        bind=_bind_points,
        argument_context=partial(
            _operand_context, start=1, fixed={0: OperandHint(DIMENSIONLESS, _REAL)}
        ),
        result_dimensions=partial(_known_result, start=1),
        label="Interpolated points",
    )
    add(
        "noise",
        (("mean", "Mean"), ("sd", "SD")),
        2,
        partial(_elementwise, base=_REAL),
        _noise,
        nominal=partial(_nominal_sample, "normal"),
        display_class=_SHAPE,
        level=Level.STEP,
        random=True,
        argument_context=partial(_operand_context, base=_REAL),
        label="Noise",
    )
    add(
        "hold", (("value", "Value"),), 1, lambda args, _: args[0], _hold,
        display_class=_SHAPE, level=Level.STEP, label="Hold",
    )
    for name, label in (("ramp", "Ramp"), ("minjerk", "Minimum jerk")):
        add(
            name,
            (("start", "Start"), ("stop", "Stop")),
            2,
            _endpoints,
            partial(_interpolate, name == "minjerk"),
            signature="start, stop, over=T",
            display_class=_SHAPE,
            keywords=("over",),
            implicit_names={name: ValueType(base=_REAL, dimensions=TIME) for name in ("t", "T")},
            level=Level.STEP,
            argument_context=partial(_operand_context, base=_REAL),
            label=label,
        )
    for family, label, parameters, infer, density in (
        ("uniform", "Uniform", (("low", "Low"), ("high", "High")), partial(_elementwise, base=_REAL), _uniform_density),
        ("loguniform", "Log-uniform", (("low", "Low"), ("high", "High")), partial(_elementwise, base=_REAL),
         _loguniform_density),
        ("normal", "Normal", (("mean", "Mean"), ("sd", "SD")), partial(_elementwise, base=_REAL), _normal_density),
        ("bernoulli", "Bernoulli", (("probability", "Probability"),), _bernoulli, None),
        ("choice", "Random choice", (), _choice, None),
        ("truncexp", "Truncated exponential", (("mean", "Mean"), ("low", "Low"), ("high", "High")),
         partial(_elementwise, base=_REAL), _truncexp_density),
        ("uniform_region", "Uniform over a region", (("centre", "Centre"), ("radius", "Radius")), _region, None),
    ):
        add(
            family,
            parameters,
            len(parameters) if parameters else (1, None),
            infer,
            partial(_sample, family),
            nominal=partial(_nominal_sample, family),
            display_class=_DRAW,
            label=label,
            variadic_parameter=("values", "Value") if family == "choice" else None,
            density=density,
            random=True,
            argument_context=(
                partial(_operand_context, base=_REAL, dimensionless=True)
                if family == "bernoulli"
                else _operand_context
                if family == "choice"
                else partial(_operand_context, base=_REAL)
            ),
            result_dimensions=(lambda _: DIMENSIONLESS) if family == "bernoulli" else _known_result,
        )
    add(
        "held",
        (("condition", "Condition"), ("duration", "Duration")),
        2,
        _held,
        _held_value,
        level=Level.STEP,
        initial_state=lambda _: -1,
        requires_period=True,
        reset=StateReset.EPOCH,
        argument_context=partial(_operand_context, start=2, fixed={1: OperandHint(TIME, _REAL)}),
        result_dimensions=lambda _: DIMENSIONLESS,
        label="Held condition",
    )
    for name, label, parameter in (
        ("lowpass", "Low-pass filter", ("x", "Value")),
        ("ou", "Ornstein–Uhlenbeck process", ("sd", "SD")),
    ):
        add(
            name,
            (parameter, ("tau", "Time constant")),
            2,
            _filter,
            partial(_filtered, name == "ou"),
            nominal=partial(_filtered, True, nominal=True) if name == "ou" else None,
            level=Level.STEP,
            random=name == "ou",
            reset=StateReset.EPOCH if name == "ou" else StateReset.TRIAL,
            initial_state=_filter_state,
            requires_period=True,
            argument_context=partial(
                _operand_context, stop=1, base=_REAL, fixed={1: OperandHint(TIME, _REAL)}
            ),
            result_dimensions=partial(_known_result, stop=1),
            label=label,
        )


@cache
def builtin_functions() -> FunctionRegistry:
    """The sealed registry of the built-in expression functions."""
    registry = FunctionRegistry()
    register_builtins(registry)
    registry.seal()
    return registry


def scalar_draws(registry: FunctionRegistry) -> tuple[Function, ...]:
    """The draw families each of whose parameters is one number: those a component can hold as numeric fields."""
    def scalar(function: Function) -> bool:
        info = function.info
        if info.display_class != _DRAW or info.variadic_parameter is not None or not info.parameters:
            return False
        args = tuple(ValueType(base=_REAL) for _ in info.parameters)
        return not isinstance(function.infer(args, {}), SignatureError)

    return tuple(function for key in registry.keys() if scalar(function := registry.resolve(key)))


def sample_draw(function: Function, key, shape: tuple[int, ...], *args):
    """One sample of ``shape`` from the draw ``function`` at its numeric parameters ``args``."""
    import jax.numpy as jnp

    context = CallContext(xp=jnp, axis={}, key=key, state=None, period_seconds=None, defined=(), step=None, discrete_uniform=False)
    return function.evaluate(context, *(jnp.broadcast_to(jnp.asarray(arg, dtype=float), shape) for arg in args))
