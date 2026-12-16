"""Lower checked expressions to JAX closures and explicit phase values."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import InitVar, dataclass, field
from functools import cached_property, wraps
import json
from math import isfinite
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import jax.random as random
import numpy as np

from feedbax._recent import Recent
from feedbax.contracts.expression_units import UNITS
from feedbax.contracts.expression_values import (
    CallValue,
    DrawValue,
    Expression,
    Level,
    LiteralValue,
    NameValue,
    NodePath,
    Problem,
    ProblemCode,
    SequenceValue,
    Site,
    UnresolvedValue,
    ValueBase,
    walk,
)
from feedbax.contracts.time_units import length_steps, literal_time
from feedbax.expression_builtins import CallContext
from feedbax.contracts.expression_check import Checked, at_path, check
from feedbax.contracts.identity import content_key
from feedbax.contracts.expression_registry import Evaluation, FunctionRegistry, StateReset
from feedbax.runtime._graph_key_schedule import derive_key
from feedbax.runtime.timing import runtime_time_steps


_DTYPES = {ValueBase.REAL: float, ValueBase.INTEGER: int, ValueBase.BOOLEAN: bool}


class Inputs(NamedTuple):
    parameters: tuple
    values: Mapping[str, Any]
    run_key: jax.Array
    trial_key: jax.Array
    repeat: int | jax.Array | None = None
    step: int | jax.Array = 0
    epoch_entry: bool | jax.Array = False
    defined: Mapping[str, Any] | None = None


class State(NamedTuple):
    values: dict[str, Any]
    slots: dict[str, Any]


def _parameters(compiled: Compiled) -> tuple[jax.Array, ...]:
    # Execution can first read these inside a trace, and they are kept after it ends.
    with jax.ensure_compile_time_eval():
        return tuple(jnp.asarray(value) for value in compiled.literals)


@dataclass(frozen=True)
class Compiled:
    """A compiled expression. A result's recorded computation includes these fields, so none holds a value only Plan needs."""

    literals: InitVar[tuple[Any, ...]]
    """NumPy arrays of the dtype JAX gives each declared type, or Python values whose type JAX infers."""
    checked: Checked
    parameters: tuple[jax.Array, ...] = field(init=False, default=cached_property(_parameters))
    """The literals as JAX arrays, made when they are first read."""
    initial_state: State
    evaluate_run: Callable[[Inputs], dict[str, Any]]
    evaluate_trial: Callable[[Inputs, dict[str, Any]], dict[str, Any]]
    evaluate_step: Callable[[Inputs, State], tuple[Evaluation, State]]
    observe_points: Callable[[Inputs, State, tuple[NodePath, ...]], tuple[Evaluation, ...]]

    def __post_init__(self, literals: tuple[Any, ...]) -> None:
        object.__setattr__(self, "literals", literals)

    def bound(self) -> Compiled:
        """This expression for one more use, sharing its closures, with arrays of its own.

        JAX lowers one array that two uses share as one constant, so a recorded program would differ from one in which
        each use compiled its own.
        """
        state = State(dict(self.initial_state.values), jax.tree.map(_own, self.initial_state.slots))
        return Compiled(
            self.literals, self.checked, state, self.evaluate_run, self.evaluate_trial, self.evaluate_step,
            self.observe_points,
        )

    def with_trial(self, inputs: Inputs, run_values: dict[str, Any]) -> State:
        return State(self.evaluate_trial(inputs, run_values), self.initial_state.slots)


def _own(leaf: Any) -> Any:
    return leaf.copy() if isinstance(leaf, jax.Array) else leaf


def _literal(value, dtype: type) -> np.ndarray:
    literal = np.array(value, dtype=jax.dtypes.canonicalize_dtype(dtype))
    literal.flags.writeable = False
    return literal


def _path_key(path: NodePath) -> str:
    return json.dumps(path, ensure_ascii=False, separators=(",", ":"))


def _shared(compile: Callable[..., Compiled | tuple[Problem, ...]]) -> Callable[..., Compiled | tuple[Problem, ...]]:
    """Share ``compile``'s results, which keeps its name: a recorded computation names the closures it makes."""

    @wraps(compile)
    def shared(
        tree: Expression,
        site: Site,
        functions: FunctionRegistry,
        *,
        field_address: tuple[str, ...],
        period_seconds: float | None = None,
        reset_on_epoch: bool = False,
        discrete_uniform: bool = False,
        path: NodePath = (),
        root_draw_key: bool = False,
        nominal: bool = False,
        record_points: bool = False,
    ) -> Compiled | tuple[Problem, ...]:
        options = dict(
            field_address=field_address, period_seconds=period_seconds, reset_on_epoch=reset_on_epoch,
            discrete_uniform=discrete_uniform, root_draw_key=root_draw_key, nominal=nominal, record_points=record_points,
        )
        if not functions.sealed:
            return compile(tree, site, functions, path=path, **options)
        addressed = isinstance(tree, UnresolvedValue) or any(
            isinstance(node, CallValue | DrawValue) for _, node in walk(tree)
        )
        key = (
            content_key(tree), content_key(site), functions,
            field_address if addressed else bool(field_address) and all(field_address),
            period_seconds, reset_on_epoch, discrete_uniform, root_draw_key, nominal, record_points,
            jax.config.jax_enable_x64,
        )
        if (compiled := COMPILED.get(key)) is None:
            compiled = compile(tree, site, functions, **options)
            if reset_on_epoch and isinstance(compiled, Compiled) and compiled.initial_state.slots:
                return compiled  # Its closures hold the initial state's arrays, which `bound` cannot make its own.
            COMPILED.put(key, compiled)
        return compiled.bound() if isinstance(compiled, Compiled) else at_path(compiled, path)

    return shared


COMPILED: Recent[tuple, Compiled | tuple[Problem, ...]] = Recent(8192)


@_shared
def compile_expression(
    tree: Expression,
    site: Site,
    functions: FunctionRegistry,
    *,
    field_address: tuple[str, ...],
    period_seconds: float | None = None,
    reset_on_epoch: bool = False,
    discrete_uniform: bool = False,
    path: NodePath = (),
    root_draw_key: bool = False,
    nominal: bool = False,
    record_points: bool = False,
) -> Compiled | tuple[Problem, ...]:
    """Compile with dynamic literal operands.

    A kept sweep sample supplies the root draw's already folded key.

    With a sealed registry, an expression compiles once per distinct tree, site, registry, options and x64 setting, and
    every caller shares the result; ``path`` is applied to the shared result's Problems. The field's address is part of
    the key only for a tree with calls, whose closures hold it.
    """
    checked = check(tree, site, functions, path=path)
    if not isinstance(checked, Checked):
        return checked
    tree = checked.tree
    if period_seconds is not None and (not isfinite(period_seconds) or period_seconds <= 0):
        return (
            Problem(
                code=ProblemCode.STRUCTURE, reason="The model period is not positive.", path=path
            ),
        )
    if discrete_uniform and (
        period_seconds is None
        or not isinstance(tree, DrawValue)
        or tree.family != "uniform"
        or checked.root.type.shape
    ):
        return (
            Problem(
                code=ProblemCode.STRUCTURE,
                reason="Discrete uniform draws need a scalar uniform draw and a period.",
                path=path,
            ),
        )
    if not field_address or any(not part for part in field_address):
        return (
            Problem(code=ProblemCode.STRUCTURE, reason="A field address is required.", path=path),
        )

    literals: list[Any] = []
    slots: dict[str, Any] = {}
    problems: list[Problem] = []
    run_evaluators: list[tuple[str, Callable]] = []
    trial_evaluators: list[tuple[str, Callable]] = []
    point_evaluators: dict[NodePath, Callable] = {}
    names = {value.name: value.id for value in site.names}
    draw_ordinal = 0
    random_call_ordinal = 0

    def visit(node: Expression, at: NodePath) -> Callable:
        nonlocal draw_ordinal, random_call_ordinal
        node_type = checked.nodes[at]
        slot = _path_key(at)
        if isinstance(node, SequenceValue):
            sequence = node_type.sequence
            assert sequence is not None
            unit = sequence.unit
            if unit == "st" and period_seconds is None:
                problems.append(Problem(
                    code=ProblemCode.OUT_OF_SCOPE, reason="A value in steps needs a model period.", path=(*path, *at),
                ))
            scale = (period_seconds or 1) if unit == "st" else UNITS[unit].scale if unit is not None else 1
            dtype = _DTYPES[node_type.type.base]
            try:
                values = tuple(value if scale == 1 else value * scale for value in sequence.numbers())
            except (ValueError, OverflowError) as error:
                problems.append(Problem(code=ProblemCode.STRUCTURE, reason=str(error), path=(*path, *at)))
                values = ()
            if dtype is int and any(int(value) != value or not -(2**31) <= value < 2**31 for value in values):
                problems.append(Problem(
                    code=ProblemCode.TYPE_MISMATCH, reason="Integer sequence is outside the supported range.",
                    path=(*path, *at),
                ))
                values = ()
            index = len(literals)
            literals.append(_literal(values, dtype))

            def evaluate(inputs, _values, _slots):
                return Evaluation(inputs.parameters[index], True)
        elif isinstance(node, LiteralValue) or node_type.static_integer is not None:
            if node_type.static_integer is not None:
                value, unit = node_type.static_integer, None
            else:
                assert isinstance(node, LiteralValue)
                value, unit = node.value, node.unit
            discrete_bound = discrete_uniform and len(at) == 2 and at[0] == "args"
            if discrete_bound:
                assert period_seconds is not None and isinstance(node, LiteralValue)
                try:
                    value = length_steps(literal_time(node), period_seconds)
                except ValueError as error:
                    problems.append(Problem(code=ProblemCode.STRUCTURE, reason=str(error), path=(*path, *at)))
                    value = 0
            elif unit == "st":
                if period_seconds is None:
                    problems.append(
                        Problem(
                            code=ProblemCode.OUT_OF_SCOPE,
                            reason="A value in steps needs a model period.",
                            path=(*path, *at),
                        )
                    )
                else:
                    value *= period_seconds
            elif unit is not None and (scale := UNITS[unit].scale) != 1:
                value *= scale
            dtype = int if discrete_bound else _DTYPES[node_type.type.base]
            if dtype is int and (int(value) != value or not -(2**31) <= value < 2**31):
                problems.append(
                    Problem(
                        code=ProblemCode.TYPE_MISMATCH,
                        reason="Integer literal is outside the supported range.",
                        path=(*path, *at),
                    )
                )
                value = 0
            index = len(literals)
            literals.append(_literal(value, dtype))

            def evaluate(inputs, _values, _slots):
                return Evaluation(inputs.parameters[index], True)
        elif isinstance(node, NameValue):

            def evaluate(inputs, _values, _slots):
                defined = inputs.defined.get(node.reference, True) if inputs.defined else True
                value = inputs.values[node.reference]
                if node_type.implicit_item:
                    value = value[inputs.repeat]
                    if inputs.defined and node.reference in inputs.defined:
                        defined = defined[inputs.repeat]
                return Evaluation(value, defined)
        else:
            key = node.family if isinstance(node, DrawValue) else node.function
            function = functions.resolve(key)
            assert function is not None
            if at in checked.calls:
                function, node = checked.calls[at]
            if function.info.requires_period and period_seconds is None:
                problems.append(
                    Problem(
                        code=ProblemCode.OUT_OF_SCOPE,
                        reason=f"{key} needs a model period.",
                        path=(*path, *at),
                    )
                )
            implementation = function.evaluate
            stream = None
            if nominal and (isinstance(node, DrawValue) or function.info.random):
                if function.nominal is None:
                    problems.append(Problem(
                        code=ProblemCode.OUT_OF_SCOPE, path=(*path, *at),
                        reason=f"{key} does not declare a representative value for a nominal trial.",
                    ))
                else:
                    implementation = function.nominal
            elif isinstance(node, DrawValue):
                stream = ("draw", str(draw_ordinal))
                draw_ordinal += 1
            elif function.info.random:
                stream = ("call", str(random_call_ordinal))
                random_call_ordinal += 1
            list_index = (
                key == "index" and isinstance(node.args[0], NameValue)
                and any(name.id == node.args[0].reference and name.list_count is not None for name in site.names)
            )
            args = tuple(visit(child, (*at, "args", i)) for i, child in enumerate(node.args))
            sequences = tuple(isinstance(child, SequenceValue) for child in node.args)
            if not any(sequences):
                sequences = ()
            kwargs = {
                name: visit(child, (*at, "kwargs", name))
                for name, child in (
                    sorted(node.kwargs.items()) if isinstance(node, CallValue) else ()
                )
            }
            implicit = {
                name: names[name]
                for name in function.info.implicit_names
                if name != "T" or "over" not in kwargs
            }
            if isinstance(node, DrawValue) and node.weights is not None:
                weight_index = len(literals)
                largest = max(node.weights)
                literals.append(tuple(weight / largest for weight in node.weights))
            else:
                weight_index = None
            stateful = function.initial_state is not None
            if function.initial_state is not None:
                slots[slot] = function.initial_state(node_type.type)
            resets = stateful and reset_on_epoch and function.info.reset == StateReset.EPOCH
            initial = slots.get(slot)

            def evaluate(inputs, values, state):
                source = inputs.run_key if node_type.level == Level.RUN else inputs.trial_key
                key_value = None
                if stream is not None:
                    key_value = source if root_draw_key and not at and isinstance(node, DrawValue) else derive_key(
                        source, "expression", *field_address, *stream, index=inputs.repeat,
                    )
                    if not isinstance(node, DrawValue) and node_type.level == Level.STEP:
                        key_value = random.fold_in(key_value, inputs.step)
                previous = state.get(slot)
                if resets:
                    previous = jax.tree.map(
                        lambda start, old: jnp.where(inputs.epoch_entry, start, old),
                        initial,
                        previous,
                    )
                positional = tuple(argument(inputs, values, state) for argument in args)
                named = {name: arg(inputs, values, state) for name, arg in kwargs.items()}
                defined = tuple(arg.defined for arg in positional)
                if list_index and jnp.ndim(defined[0]):
                    defined = (jnp.take(defined[0], positional[1].value), *defined[1:])
                context = CallContext(
                    jnp,
                    {name: inputs.values[ref] for name, ref in implicit.items()},
                    key_value,
                    previous,
                    period_seconds,
                    defined,
                    inputs.step,
                    discrete_uniform and not at,
                    sequences,
                )
                if weight_index is not None:
                    named["weights"] = Evaluation(inputs.parameters[weight_index], True)
                values_in_unit = tuple(arg.value for arg in positional)
                if context.discrete_uniform:
                    values_in_unit = tuple(
                        value if isinstance(child, LiteralValue) else runtime_time_steps(value, period_seconds)
                        for child, value in zip(node.args, values_in_unit, strict=True)
                    )
                result = implementation(
                    context, *values_in_unit, **{name: arg.value for name, arg in named.items()},
                )
                if stateful:
                    result, state[slot] = result
                valid = True
                for arg in named.values():
                    valid = valid & arg.defined
                if inputs.defined:
                    for ref in implicit.values():
                        valid = valid & inputs.defined.get(ref, True)
                if isinstance(result, Evaluation):
                    return Evaluation(result.value, valid & result.defined)
                for available in defined:
                    valid = valid & available
                return Evaluation(result, valid)

        resolved = evaluate
        if not isinstance(node, (LiteralValue, NameValue)) and node_type.static_integer is None and node_type.level < Level.STEP:
            phase = run_evaluators if node_type.level == Level.RUN else trial_evaluators
            phase.append((slot, evaluate))

            def resolved(_inputs, values, _state):
                return values[slot]

        if record_points and node_type.type.space == "point" and node_type.type.shape == (2,):
            point_evaluators[at] = resolved
        return resolved

    evaluate = visit(tree, ())
    if problems:
        return tuple(problems)

    def run(inputs: Inputs) -> dict[str, Any]:
        values = {}
        for slot, evaluate_node in run_evaluators:
            values[slot] = evaluate_node(inputs, values, {})
        return values

    def trial(inputs: Inputs, run_values: dict[str, Any]) -> dict[str, Any]:
        values = dict(run_values)
        for slot, evaluate_node in trial_evaluators:
            values[slot] = evaluate_node(inputs, values, {})
        return values

    result_dtype = _DTYPES[(site.expected or checked.root.type).base]

    def step(inputs: Inputs, state: State):
        next_slots = dict(state.slots)
        value, defined = evaluate(inputs, state.values, next_slots)
        return Evaluation(jnp.asarray(value, dtype=result_dtype), defined), State(
            state.values, next_slots
        )

    def observe(inputs: Inputs, state: State, paths: tuple[NodePath, ...]) -> tuple[Evaluation, ...]:
        return tuple(point_evaluators[path](inputs, state.values, dict(state.slots)) for path in paths)

    return Compiled(tuple(literals), checked, State({}, slots), run, trial, step, observe)
