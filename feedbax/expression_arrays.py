"""Evaluate a checked formula of run-level values over arrays, in any array namespace."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

from feedbax.contracts.expression_check import Checked
from feedbax.contracts.expression_registry import Evaluation, FunctionRegistry
from feedbax.contracts.expression_units import UNITS
from feedbax.contracts.expression_values import (
    CallValue, Level, LiteralValue, NameValue, NodePath, Problem, ProblemCode, SequenceValue, ValueBase, walk,
)
from feedbax.expression_builtins import CallContext


_DTYPES = {ValueBase.REAL: float, ValueBase.INTEGER: int, ValueBase.BOOLEAN: bool, ValueBase.TEXT: str}


class ArrayFormula(Protocol):
    def __call__(self, values: Mapping[str, Any], *, xp: Any, batch: int = 0) -> Any:
        """The formula's value from each name's array. Each array holds one member's shape followed by ``batch``
        axes, of size 1 where the name does not vary along them; the result has the formula's shape followed by the
        batch axes, broadcast from its operands'."""
        ...


def array_formula(checked: Checked, functions: FunctionRegistry) -> ArrayFormula | tuple[Problem, ...]:
    """``checked`` as a function of arrays, computed with the namespace ``xp`` each call gives, such as ``numpy``.

    The formula's values must all be known before a trial: one that changes along a trial, or a number written in
    steps, which needs a Model's period, is refused.
    """
    problems = []
    for at, node in walk(checked.tree, include_sequence_bounds=False):
        typed = checked.nodes[at]
        if typed.level > Level.RUN:
            problems.append(Problem(code=ProblemCode.LEVEL_TOO_FINE, reason="This value changes within a run.", path=at))
        unit = typed.sequence.unit if typed.sequence is not None else node.unit if isinstance(node, LiteralValue) else None
        if unit == "st":
            problems.append(Problem(code=ProblemCode.OUT_OF_SCOPE, reason="A value in steps needs a model period.", path=at))
    if problems:
        return tuple(problems)

    def evaluate(values: Mapping[str, Any], *, xp: Any, batch: int = 0) -> Any:
        member = (1,) * batch

        def constant(value, base: ValueBase, shape: tuple[int, ...] = ()):
            return xp.reshape(xp.asarray(value, dtype=_DTYPES[base]), (*shape, *member))

        def visit(node, at: NodePath):
            typed = checked.nodes[at]
            if (sequence := typed.sequence) is not None:
                scale = UNITS[sequence.unit].scale if sequence.unit is not None else 1
                numbers = tuple(value * scale for value in sequence.numbers())
                return constant(numbers, typed.type.base, (len(numbers),))
            if typed.static_integer is not None:
                return constant(typed.static_integer, typed.type.base)
            if isinstance(node, LiteralValue):
                scale = UNITS[node.unit].scale if node.unit is not None else 1
                return constant(node.value if scale == 1 else node.value * scale, typed.type.base)
            if isinstance(node, NameValue):
                return values[node.reference]
            assert isinstance(node, CallValue)
            function, call = checked.calls.get(at) or (functions.resolve(node.function), node)
            assert function is not None
            args = tuple(visit(child, (*at, "args", index)) for index, child in enumerate(call.args))
            kwargs = {name: visit(child, (*at, "kwargs", name)) for name, child in call.kwargs.items()}
            sequences = tuple(isinstance(child, SequenceValue) for child in call.args)
            context = CallContext(
                xp, {}, None, None, None, (True,) * len(args), None, False, sequences if any(sequences) else (), batch,
            )
            result = function.evaluate(context, *args, **kwargs)
            if isinstance(result, Evaluation):
                result = result.value
            return xp.reshape(result, member) if batch and xp.ndim(result) == 0 else result

        return visit(checked.tree, ())

    return evaluate

