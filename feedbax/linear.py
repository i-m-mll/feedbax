"""Discrete trajectory linearization of the authored graph transition."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from operator import itemgetter
import equinox as eqx
from equinox.nn import State
from functools import cache, partial
from math import prod
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from jax.tree_util import DictKey, GetAttrKey, SequenceKey

from feedbax.builtins.runtime.channel import toggle_channel_noise
from feedbax.builtins.runtime.components import RandomSample
from feedbax.compiler.model_reset import ModelResetError
from feedbax.compiler.model_signals import opening_target
from feedbax.contracts.expression_values import Level, Problem, ProblemCode
from feedbax.contracts.graph import GraphSpec
from feedbax.contracts.model_address import (
    AttachmentElement, ComponentElement, ComponentPortAddress, FieldElement, InputBoundaryEnd, ModelAddress,
    OutputBoundaryEnd, PortElement, WireElement,
)
from feedbax.contracts.model_values import SignalLeafPath
from feedbax.execution.trial_execution import sample_evaluation_trials, sample_trial, trial_model_key
from feedbax.mapped_call import Along, DoesNotFit, MappedCall, Stopped, Stream, prepare
from feedbax.execution.trial_resolution import PreparedTrialExecution
from feedbax.objectives.document import ObjectiveExecutor
from feedbax.runtime._signal_schedule import ScopedPort, SignalSchedule, SignalScheduleError, resolve_signal_schedule
from feedbax.runtime.graph import (
    Graph, GraphSignalEdits, GraphTraceRequest, _select_state_path, signal_leaf_value,
)
from feedbax.runtime.raw_state import BoundStateValue, StateCoordinates, StateLayoutError, flatten_step_state, step_state_components
from feedbax.tasks.document import PendingTrial, TaskParameters, Trial


@dataclass(frozen=True)
class Linearization:
    """A perturbation model along a trajectory in the graph's actual step convention.

    The matrices have a leading time axis only when the requested samples differ.
    States are pre-step and outputs are observed during their corresponding step.
    """

    A: jax.Array
    B: jax.Array
    C: jax.Array
    D: jax.Array
    layout: tuple[StateCoordinates, ...]
    states: jax.Array
    outputs: jax.Array
    steps: tuple[int, ...]
    dt: float
    input_coordinates: tuple[str, ...]
    output_coordinates: tuple[str, ...]

    def trajectory_matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Read each matrix at every transition, including constant blocks."""
        def series(matrix):
            return np.broadcast_to(matrix, (len(self.steps), *matrix.shape[-2:]))

        return series(self.A), series(self.B), series(self.C), series(self.D)


type LinearOutput = ModelAddress | Literal["objective"]
LinearNoise = Literal["off", "realised"]


@dataclass(frozen=True)
class QuadraticCost:
    """Stage blocks and terminal block of the compiled Objective."""

    Q: jax.Array
    R: jax.Array
    N: jax.Array
    Qf: jax.Array
    state_gradient: jax.Array
    command_gradient: jax.Array
    constant: jax.Array

    def evaluate(self, states: jax.Array, commands: jax.Array) -> jax.Array:
        x, terminal = states[:-1], states[-1]
        return (
            jnp.einsum("ti,tij,tj->", x, self.Q, x)
            + jnp.einsum("ti,tij,tj->", commands, self.R, commands)
            + 2 * jnp.einsum("ti,tij,tj->", x, self.N, commands)
            + terminal @ self.Qf @ terminal
            + jnp.vdot(states, self.state_gradient)
            + jnp.vdot(commands, self.command_gradient)
            + self.constant
        )


@dataclass(frozen=True)
class LinearInput:
    """Disturbance or declared noise at an authored Model signal.

    Injection matrices and mixed tensors have a leading time axis only when they vary.
    Mixed tensors order their other axes as output, state or command, then noise.
    A missing mixed tensor is identically zero. Covariance is constant.
    """

    kind: Literal["disturbance", "noise"]
    B: jax.Array
    D: jax.Array
    covariance: jax.Array | None = None
    B_x: jax.Array | None = None
    B_u: jax.Array | None = None
    D_x: jax.Array | None = None
    D_u: jax.Array | None = None


@dataclass(frozen=True)
class LinearProblem:
    """Open-loop discrete plant, Objective, and equilibrium in Task coordinates."""

    A: jax.Array
    B: jax.Array
    H: jax.Array
    D: jax.Array
    cost: QuadraticCost
    inputs: Mapping[str, LinearInput]
    x0: jax.Array
    X: jax.Array
    Y: jax.Array
    reference_basis: jax.Array
    steps: int
    dt: float
    layout: tuple[StateCoordinates, ...]

    @property
    def Q(self) -> jax.Array:
        return self.cost.Q

    @property
    def R(self) -> jax.Array:
        return self.cost.R

    @property
    def N(self) -> jax.Array:
        return self.cost.N

    @property
    def Qf(self) -> jax.Array:
        return self.cost.Qf



@dataclass(frozen=True)
class SampledTrials:
    """Trials sampled from a synthesis step's Task, in the lowered problem's coordinates.

    Every array has a leading trial axis. ``states`` (pre-step states and the final state) and
    ``measurements`` (the measurement read during each step) are the response to the trial's additive
    terms alone: the command is held at zero, noise is off, and the free evolution from ``x0`` about the
    trial's centre ``X @ reference`` is subtracted.
    """

    reference: np.ndarray
    variables: Mapping[str, np.ndarray]
    states: np.ndarray
    measurements: np.ndarray


@dataclass(frozen=True)
class TrialSampler:
    """Samples a synthesis step's trials on request, so that only a method that reads them pays for them."""

    _sample: Callable[[int, int], SampledTrials]

    def sample(self, count: int, seed: int = 0) -> SampledTrials | tuple[Problem, ...]:
        """Sample ``count`` trials. A trial that changes the plant or moves its reference is refused, on the
        Set entry it selects when it selects exactly one."""
        try:
            return self._sample(count, seed)
        except _Refused as error:
            return (error.problem(),)


@dataclass(frozen=True)
class _StepQuadratic:
    blocks: jax.Array
    gradient: jax.Array
    constant: jax.Array


def _probe_agrees(probe, constant, gradient, value, slope, change):
    predicted = constant + np.vdot(gradient + change, probe)
    # Each entry may cancel independently. A large unrelated derivative
    # must not hide an error in a small one.
    value_scale = np.abs(constant) + np.sum(np.abs(probe) * (np.abs(gradient) + np.abs(change)))
    slope_scale = np.abs(gradient) + 2 * np.abs(change)
    return _agree(value, predicted, scale=value_scale, eps_multiplier=128) and _agree(
        slope, gradient + 2 * change, scale=slope_scale, eps_multiplier=128,
    )


def _sample_directions(shape, dtype):
    """The unit seeds and three random probes of a quadratic over values of `shape` (steps, width)."""
    width = shape[1]
    basis = jnp.eye(width, dtype=dtype)
    seeds = jnp.broadcast_to(basis[:, None, :], (width, *shape))
    key = jax.random.key(0)
    probes = jnp.stack([jax.random.normal(jax.random.fold_in(key, index), shape, dtype=dtype) for index in range(3)])
    return basis, seeds, probes


class _Quadratics:
    """Probes of a stage-separable quadratic `score(values, *args)`: `measure` is traceable for one member's values,
    `judge` reads one member's measurement on the host, and calling it does both for a stack of members."""

    def __init__(self, score: Callable[..., jax.Array]):
        self._scalar_and_gradient = jax.value_and_grad(score)
        gradient_at = jax.grad(score)

        def direction_at(base, direction, *args):
            return jax.jvp(lambda point: gradient_at(point, *args), (base,), (direction,))[1]

        self._direction_at = direction_at
        self._hessian_direction = jax.jit(direction_at)

        @jax.jit
        def step_row(base, basis, step, *args):
            directions = jnp.zeros((len(basis), *base.shape), dtype=base.dtype).at[:, step, :].set(basis)
            return jax.vmap(lambda direction: direction_at(base, direction, *args))(directions)

        self._step_row = step_row
        self._measure_all = jax.jit(lambda bases, seeds, probes, *args: jax.vmap(
            lambda base, *member: self.measure(base, seeds, probes, *member),
        )(bases, *args))
        self._directions = cache(_sample_directions)

    def directions(self, shape, dtype):
        return self._directions(tuple(shape), jnp.dtype(dtype))

    def measure(self, base, seeds, probes, *args):
        """Blocks, gradient, constant, and each probe's value, slope and predicted change, at one member's `base`."""
        constant, gradient = self._scalar_and_gradient(base, *args)
        hv = jax.vmap(lambda direction: self._direction_at(base, direction, *args))(seeds)
        h = jnp.moveaxis(hv, 0, -1)
        blocks = (h + h.swapaxes(-1, -2)) / 4
        values, slopes = jax.vmap(lambda probe: self._scalar_and_gradient(base + probe, *args))(probes)
        changes = jnp.einsum("tij,ptj->pti", blocks, probes)
        return blocks, gradient, constant, values, slopes, changes

    def judge(self, measured, base, args) -> _StepQuadratic | Problem:
        """One member's quadratic from its measurement, or why it is not one."""
        basis, _, probes = self.directions(base.shape, base.dtype)
        blocks, gradient, constant, values, slopes, changes = measured
        host_probes = np.asarray(probes)
        failed = next((
            i for i, (probe, value, slope, change) in enumerate(zip(host_probes, values, slopes, changes, strict=True))
            if not _probe_agrees(probe, constant, gradient, value, slope, change)
        ), None)
        if failed is None:
            return _StepQuadratic(blocks, gradient, constant)
        true_change = np.asarray(self._hessian_direction(base, probes[failed], *args)) / 2
        if _probe_agrees(host_probes[failed], constant, gradient, values[failed], slopes[failed], true_change):
            tolerance = 128 * np.finfo(base.dtype).eps
            if (pair := _coupled_steps(self._step_row, basis, base, tolerance, args)) is not None:
                first, second = pair
                return Problem(
                    code=ProblemCode.STRUCTURE, path=("objective",),
                    reason=f"The Objective couples steps {first} and {second}.",
                )
        return Problem(
            code=ProblemCode.STRUCTURE, path=("objective",),
            reason="The Objective is not a stage-separable quadratic in its signals.",
        )

    def __call__(self, bases: jax.Array, *member_args, count: int):
        _, seeds, probes = self.directions(bases.shape[1:], bases.dtype)
        measured = jax.device_get(self._measure_all(bases, seeds, probes, *member_args))
        for index in range(count):
            yield self.judge(
                tuple(part[index] for part in measured), bases[index],
                jax.tree.map(itemgetter(index), member_args),
            )


def _coupled_steps(step_row, basis, base, tolerance, args):
    """Locate the earliest off-diagonal time block without allocating the dense Hessian."""
    for step in range(base.shape[0] - 1):
        values = np.abs(step_row(base, basis, jnp.asarray(step), *args))
        threshold = tolerance * values.max()
        if (later := np.flatnonzero(np.any(values[:, step + 1:] > threshold, axis=(0, 2)))).size:
            return step, step + 1 + int(later[0])
    return None


def quadratic_cost(
    objective: ObjectiveExecutor,
    task: Trial,
    observe: Callable[[jax.Array, jax.Array], Mapping[str, jax.Array]],
    *,
    state_width: int,
    command_width: int,
) -> QuadraticCost | tuple[Problem, ...]:
    """Lower the actual B3 evaluator on independent state and command samples.

    The observation function receives T+1 states and T commands and produces
    the retained signals at the evaluator's usual step alignment.
    """
    key = jax.random.key(0)
    base = jnp.zeros((objective.n_steps + 1, state_width + command_width), dtype=float)

    def score(values):
        states, commands = values[:, :state_width], values[:-1, state_width:]
        return objective.trial_loss(observe(states, commands), task, key, key)

    quadratic = next(_Quadratics(score)(base[None], count=1))
    if isinstance(quadratic, Problem):
        return (quadratic,)
    blocks, gradient = quadratic.blocks, quadratic.gradient
    return QuadraticCost(
        blocks[:-1, :state_width, :state_width], blocks[:-1, state_width:, state_width:],
        blocks[:-1, :state_width, state_width:], blocks[-1, :state_width, :state_width],
        gradient[:, :state_width], gradient[:-1, state_width:], quadratic.constant,
    )


class _Refused(ValueError):
    def __init__(self, reason: str, address: ModelAddress | None = None, *, path: tuple[str, ...] = ()):
        super().__init__(reason)
        self.address = address
        self.path = address.stored_path() if address is not None else path

    def problem(self) -> Problem:
        return Problem(
            code=ProblemCode.STRUCTURE, reason=str(self),
            path=self.path,
            model_address=self.address,
        )


@dataclass(frozen=True)
class _Signal:
    port: ScopedPort
    direction: Literal["input", "output"]
    leaf: SignalLeafPath = ()


@dataclass(frozen=True)
class _Drive:
    signal: _Signal
    shape: tuple[int, ...]
    start: int
    stop: int


def _graph_at(spec: GraphSpec, scope: tuple[str, ...]) -> GraphSpec:
    for name in scope:
        child = (spec.subgraphs or {}).get(name)
        if not isinstance(child, GraphSpec):
            raise _Refused(f"No causal graph at {scope!r}.")
        spec = child
    return spec


def _scope_path(scope: tuple[str, ...]) -> tuple[str, ...]:
    return ("graph", *(token for name in scope for token in ("subgraphs", name)))


def _signal(model: PreparedTrialExecution, address: ModelAddress) -> _Signal:
    element, leaf = address.element, ()
    if isinstance(element, FieldElement) and isinstance(element.parent, PortElement):
        element, leaf = element.parent, element.path
    if not isinstance(element, PortElement):
        raise _Refused("Select a Model signal port or signal leaf.", address)
    end, scope = element.end, address.composites
    spec = _graph_at(model.resolution.graph, scope)
    if isinstance(end, ComponentPortAddress) and end.direction in {"input", "output"}:
        if end.component in spec.nodes:
            return _Signal(ScopedPort((*scope, end.component), end.port), end.direction, leaf)
    if isinstance(end, InputBoundaryEnd):
        if scope and end.port in spec.input_bindings:
            return _Signal(ScopedPort(scope, end.port), "input", leaf)
        prefix = _scope_path(scope)
        for name in spec.nodes:
            if model.lowered.origins.get((*prefix, "nodes", name)) == ModelAddress(composites=scope, element=element):
                return _Signal(ScopedPort((*scope, name), "output"), "output", leaf)
    if isinstance(end, OutputBoundaryEnd):
        if scope and end.port in spec.output_bindings:
            return _Signal(ScopedPort(scope, end.port), "output", leaf)
        resolved = model.signal_scope.leaves.get(address.to_text())
        name = (resolved.name if resolved is not None else end.port)
        if name in spec.output_bindings:
            component, port = spec.output_bindings[name]
            return _Signal(ScopedPort((*scope, component), port), "output", leaf)
    raise _Refused("The Model signal has no executable port.", address)


def _opened_port(model: PreparedTrialExecution, address: ModelAddress) -> ScopedPort:
    if not isinstance(address.element, WireElement):
        raise _Refused("An opening must name a Model wire.", address)
    if target := opening_target(model.resolution.graph, address):
        node, port = target
        return ScopedPort((*address.composites, node), port)
    raise _Refused("The wire has no independently driven input to open.", address)


def _leaf_path(path):
    return tuple(
        key.key if isinstance(key, DictKey) else key.name if isinstance(key, GetAttrKey) else key.idx
        for key in path
        if isinstance(key, (DictKey, GetAttrKey, SequenceKey))
    )


def _adjust(value, leaf, change):
    return _edit_leaf(value, leaf, lambda part: part + jnp.asarray(change, dtype=part.dtype))


def _edit_leaf(value, leaf, edit):
    if not leaf:
        return jax.tree.map(edit, value)
    return jax.tree.map_with_path(lambda path, part: edit(part) if _leaf_path(path) == leaf else part, value)


def _concrete_signal(parameters, signal: _Signal, address: ModelAddress):
    for name in signal.port.node[:-1]:
        if name not in parameters.subgraphs:
            raise _Refused("The signal has no executable prototype.", address)
        parameters = parameters.subgraphs[name]
    name = signal.port.node[-1]
    ports = parameters.node_inputs if signal.direction == "input" else parameters.node_outputs
    key = name, signal.port.port
    try:
        value = signal_leaf_value(ports[key], signal.leaf)
    except (KeyError, IndexError, AttributeError, TypeError) as error:
        raise _Refused("The signal has no executable prototype.", address) from error
    if not hasattr(value, "dtype") or not jnp.issubdtype(value.dtype, jnp.floating):
        raise _Refused("A linearization channel needs one real array leaf.", address)
    return value


def _constant_or_series(matrices):
    if all(np.array_equal(matrices[0], other) for other in matrices[1:]):
        return jnp.asarray(matrices[0])
    return jnp.asarray(matrices)


def _actual(graph: Graph, schedule: SignalSchedule, signal: _Signal) -> _Signal:
    if graph._scoped_schedule is None:
        return signal
    aliases = schedule.input_aliases if signal.direction == "input" else schedule.output_aliases
    port = dict(aliases).get(signal.port, signal.port)
    return _Signal(port, signal.direction, signal.leaf)


def _drive_bindings(
    model: PreparedTrialExecution, graph: Graph, schedule: SignalSchedule,
    inputs: Sequence[tuple[ModelAddress, _Signal]],
) -> tuple[_Drive, ...]:
    drives, seen = [], set()
    offset = 0
    for address, signal in inputs:
        signal = _actual(graph, schedule, signal)
        prototype = _concrete_signal(model.resolution.parameters, signal, address)
        if signal in seen:
            raise _Refused("The same input signal is selected more than once.", address)
        seen.add(signal)
        width = prod(prototype.shape)
        drives.append(_Drive(signal, prototype.shape, offset, offset + width))
        offset += width
    return tuple(drives)


def _port_trace(signal: _Signal, selector: str) -> GraphTraceRequest:
    port = signal.port
    return GraphTraceRequest(
        "port", selector, node=port.node[-1], port=port.port, scope=port.node[:-1], leaf=signal.leaf,
    )


def _without_model_noise(graph: Graph) -> Graph:
    """Mute draws during Model reset as well as every analytical Step."""
    def mute(sample):
        return eqx.tree_at(lambda source: source.noise_enabled, sample, False) if isinstance(sample, RandomSample) else sample

    return jax.tree.map(
        mute, toggle_channel_noise(graph, False), is_leaf=lambda node: isinstance(node, RandomSample),
    )


def _graph_transition(
    graph: Graph,
    drives: tuple[_Drive, ...],
    traces: tuple[GraphTraceRequest, ...],
    capture: Callable,
    restore: Callable,
    *,
    cleared_inputs: frozenset[ScopedPort],
    replaced_outputs: Mapping[ScopedPort, float],
    held: tuple[_Signal, ...] = (),
) -> Callable:
    """Read one state/signal intervention through the ordinary graph execution path."""
    destinations: dict[str, dict[ScopedPort, list[_Drive]]] = {"input": {}, "output": {}}
    for drive in drives:
        destinations[drive.signal.direction].setdefault(drive.signal.port, []).append(drive)
    held_leaves: dict[str, dict[ScopedPort, list[SignalLeafPath]]] = {"input": {}, "output": {}}
    for signal in held:
        held_leaves[signal.direction].setdefault(signal.port, []).append(signal.leaf)

    def transition(base_state, base_carry, step_inputs, t, key, x, u):
        state, carry = restore(base_state, base_carry, x)

        def apply(direction, port, value):
            for drive in destinations[direction].get(port, ()):
                value = _adjust(value, drive.signal.leaf, u[drive.start:drive.stop].reshape(drive.shape))
            for leaf in held_leaves[direction].get(port, ()):
                value = _edit_leaf(value, leaf, jax.lax.stop_gradient)
            return value

        def input_edit(port, value):
            if port in cleared_inputs:
                value = jax.tree.map(jnp.zeros_like, value)
            return apply("input", port, value)

        def output_edit(port, value):
            if port in replaced_outputs:
                value = jax.tree.map(lambda part: jnp.full_like(part, replaced_outputs[port]), value)
            return apply("output", port, value)

        _, state, carry, samples = graph.step_with_trace(
            step_inputs, state, carry, key=key, t=t, trace=traces,
            signal_edits=GraphSignalEdits(input_edit, output_edit),
        )
        return capture(state, carry), samples, state, carry

    return transition


def linearize(
    model: PreparedTrialExecution,
    task: Trial,
    *,
    inputs: Sequence[ModelAddress] = (),
    outputs: Sequence[LinearOutput] = (),
    openings: Sequence[ModelAddress] = (),
    about: int | None = None,
) -> Linearization | tuple[Problem, ...]:
    """Differentiate the paired Model's step at a nominal trajectory or one of its steps.

    An input adds a perturbation to its signal. Opening a wire sets its target's
    driving value to zero before applying any perturbation at that target.
    The Objective channel measures the quadratic part of the loss change.
    """
    try:
        trajectories = linearize_trajectories(
            model, (task,), (jax.random.key(0),), inputs=tuple(inputs), outputs=tuple(outputs),
            openings=tuple(openings), about=about,
        )
        prepared = prepare(trajectories.call())
        ran = prepared.run(prepared.need)
        assert not isinstance(ran, DoesNotFit | Stopped)
        return next(trajectories.results(ran.outputs, range(1)))
    except _Refused as error:
        return (error.problem(),)
    except ModelResetError as error:
        return (error.problem,)
    except SignalScheduleError as error:
        return (_Refused(str(error), model.lowered.source_address(error.authored_path)).problem(),)
    except StateLayoutError as error:
        return (Problem(code=ProblemCode.STRUCTURE, reason=str(error), path=tuple(error.path.strip("/").split("/"))),)


def _channel_coordinates(name: str, shape: tuple[int, ...]) -> tuple[str, ...]:
    if not shape:
        return (name,)
    return tuple(f"{name}[{','.join(map(str, index))}]" for index in np.ndindex(shape))


def _objective_variables(
    schedule: SignalSchedule,
    observations: tuple[GraphTraceRequest, ...],
    drives: tuple[_Drive, ...],
    state_owners: frozenset[tuple[str, ...]],
) -> frozenset[str]:
    """Follow structural dependence on transition state and selected perturbations."""
    input_aliases = dict(schedule.input_aliases)
    output_aliases = dict(schedule.output_aliases)
    driven_outputs = {
        output_aliases.get(drive.signal.port, drive.signal.port)
        for drive in drives if drive.signal.direction == "output"
    }
    dependent = set(state_owners)
    dependent.update(
        input_aliases.get(drive.signal.port, drive.signal.port).node
        for drive in drives if drive.signal.direction == "input"
    )
    for node in schedule.order:
        if any(
            route.temporality == "recurrent" or route.source in driven_outputs or route.source.node in dependent
            for route in schedule.incoming_by_node.get(node, ())
        ):
            dependent.add(node)

    outputs = dict(schedule.outputs)

    def varies(trace: GraphTraceRequest) -> bool:
        if trace.kind == "state_path":
            return True
        assert trace.port is not None
        if trace.kind == "graph_output":
            port = outputs[trace.port]
        else:
            assert trace.kind == "port" and trace.node is not None
            scoped = ScopedPort((*trace.scope, trace.node), trace.port)
            port = output_aliases.get(scoped, scoped)
        return port in driven_outputs or port.node in dependent

    return frozenset(trace.selector for trace in observations if varies(trace))


class _ObjectiveFactors:
    """The Objective's coverage and stage quadratic along one trajectory: `measure` is traceable on one member's
    observations, and `judge` turns its measurement into the quadratic's square-root weights or a Problem."""

    def __init__(self, model: PreparedTrialExecution, variables: frozenset[str], observations: Mapping[str, jax.Array]):
        objective = model.objective
        assert objective is not None
        self.objective = objective
        self._origins = model.execution.observation_origins
        self._order = tuple(trace.selector for trace in model.execution.observations if trace.selector in variables)
        self.terms = tuple(objective.report_keys)
        self.real = tuple(
            name for name in self._order
            if (value := observations[name]).size and jnp.issubdtype(value.dtype, jnp.floating)
        )
        self.names = tuple(
            label for name in self.real
            for label in _channel_coordinates(f"objective:{name}", observations[name].shape[1:])
        )
        self._quadratic = _Quadratics(self._score)
        self._term_quadratic = cache(lambda term: _Quadratics(partial(self._score_term, term)))
        if self.real:
            width = sum(prod(observations[name].shape[1:]) for name in self.real)
            self._directions = self._quadratic.directions((objective.n_steps, width), observations[self.real[0]].dtype)

    def _bind(self, observations):
        return {operand: observations[source] for operand, source in self._origins}

    def _base(self, observations):
        return jnp.concatenate([observations[name].reshape(self.objective.n_steps, -1) for name in self.real], axis=-1)

    def _readings_at(self, flat, observations):
        boundaries = tuple(map(int, np.cumsum([prod(observations[name].shape[1:]) for name in self.real])[:-1]))
        readings = observations | {
            name: value.reshape(observations[name].shape)
            for name, value in zip(self.real, jnp.split(flat, boundaries, axis=1), strict=True)
        }
        return self._bind(readings)

    def _score(self, flat, observations, trial, key):
        return self.objective.trial_loss(self._readings_at(flat, observations), trial, key, key)

    def _score_term(self, term, flat, observations, trial, key):
        return self.objective.evaluate_trial(self._readings_at(flat, observations), trial, key, key)[term].value

    def measure(self, observations, trial, key):
        """Which terms one member's trial covers, and the probes of its quadratic."""
        covered = (
            self.objective.trial_term_coverage(self._bind(observations), trial, key, key) if self.terms
            else jnp.zeros((0,), bool)
        )
        if not self.real:
            return {"covered": covered}
        _, seeds, probes = self._directions
        return {"covered": covered, "probes": self._quadratic.measure(self._base(observations), seeds, probes,
                                                                       observations, trial, key)}

    def judge(self, measured, observations, trial, key):
        """One member's square-root weights and their channel names, or the Problem that refuses it."""
        uncovered = next((term for term, present in zip(self.terms, measured["covered"], strict=True) if not present), None)
        if uncovered is not None:
            return Problem(
                code=ProblemCode.STRUCTURE, path=("objective", "terms", uncovered),
                reason=f"Objective term {uncovered!r} is uncovered under the selected Task.",
            )
        if not self.real:
            return np.zeros((self.objective.n_steps, 0, 0), dtype=float), ()
        base = self._base(observations)
        quadratic = self._quadratic.judge(measured["probes"], base, (observations, trial, key))
        if isinstance(quadratic, Problem):
            sample = jax.tree.map(lambda value: value[None], (base, observations, trial, key))
            for term in self.objective.evaluate_trial(self._bind(observations), trial, key, key):
                problem = next(self._term_quadratic(term)(*sample, count=1))
                if isinstance(problem, Problem):
                    return problem.model_copy(update={
                        "path": ("objective", "terms", term),
                        "reason": f"Objective term {term!r}: {problem.reason}",
                    })
            return quadratic
        eigenvalues, eigenvectors = np.linalg.eigh(quadratic.blocks)
        tolerance = 128 * np.finfo(eigenvalues.dtype).eps * np.max(np.abs(eigenvalues), axis=1)
        if (indefinite := np.flatnonzero(eigenvalues[:, 0] < -tolerance)).size:
            return Problem(
                code=ProblemCode.STRUCTURE, path=("objective",),
                reason=f"The Objective is not positive semidefinite at step {indefinite[0]}.",
            )
        # Values within the roundoff bound are a zero eigenvalue of the PSD form.
        roots = (eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))[:, None, :]) @ eigenvectors.swapaxes(1, 2)
        return roots, self.names


def _linear_transition(
    model, graph, inputs, outputs, openings, capture, restore, *, hold=(), state_owners=frozenset(),
):
    schedule = resolve_signal_schedule(model.resolution.graph)
    opened = frozenset(_actual(graph, schedule, _Signal(_opened_port(model, item), "input")).port for item in openings)
    drives = _drive_bindings(model, graph, schedule, tuple((item, _signal(model, item)) for item in inputs))
    input_names = tuple(
        label for address, drive in zip(inputs, drives, strict=True)
        for label in _channel_coordinates(address.to_text(), drive.shape)
    )
    traces, output_names = [], {}
    for index, address in enumerate(outputs):
        if address == "objective":
            continue
        signal = _actual(graph, schedule, _signal(model, address))
        prototype = _concrete_signal(model.resolution.parameters, signal, address)
        output_names[index] = _channel_coordinates(address.to_text(), prototype.shape)
        traces.append(_port_trace(signal, str(index)))
    objective_at = outputs.index("objective") if "objective" in outputs else None
    observations = model.execution.observations if objective_at is not None else ()
    variables = _objective_variables(schedule, observations, drives, state_owners) if observations else frozenset()
    zero = jnp.zeros((drives[-1].stop if drives else 0,), dtype=float)
    held = []
    for index, address in enumerate(hold):
        try:
            signal = _actual(graph, schedule, _signal(model, address))
            _concrete_signal(model.resolution.parameters, signal, address)
        except _Refused as error:
            raise _Refused(str(error), path=("hold", str(index))) from error
        held.append(signal)
    step_graph = _graph_transition(
        graph, drives, (*traces, *observations), capture, restore, cleared_inputs=opened,
        replaced_outputs={}, held=tuple(held),
    )

    def transition(base_state, base_carry, step_inputs, t, key, x, u):
        next_state, sampled, state, carry = step_graph(base_state, base_carry, step_inputs, t, key, x, u)
        retained = tuple(sampled[trace.selector] for trace in observations)
        parts = []
        for index in range(len(outputs)):
            if index == objective_at:
                parts.extend(
                    value.reshape(-1) for trace, value in zip(observations, retained, strict=True)
                    if trace.selector in variables and jnp.issubdtype(value.dtype, jnp.floating)
                )
            else:
                parts.append(sampled[str(index)].reshape(-1))
        y = jnp.concatenate(parts) if parts else jnp.zeros((0,), dtype=zero.dtype)
        return (next_state, y), (state, carry, retained)

    def differentiate(state, carry, step_inputs, t, key, x, u):
        def step(x, u):
            return transition(state, carry, step_inputs, t, key, x, u)[0]

        return jax.jacrev(step, argnums=(0, 1))(x, u)

    return differentiate, transition, zero, observations, variables, input_names, output_names


MEMBER = "member"
"""The dimension of a trajectory linearization's mapped call: one element per Task member."""


@dataclass(frozen=True)
class Trajectories:
    """The linearization of each Task member's trajectory, as one mapped call over the members.

    `call` differentiates every member's transitions; `results` turns some members' outputs of it into their
    linearizations, or the Problems that refuse them.
    """

    _fn: Callable[[Mapping[str, object]], Mapping[str, object]]
    _inputs: Mapping[str, object]
    _finish: Callable[[Mapping[str, object], range], Iterator[Linearization | tuple[Problem, ...]]]
    outputs: tuple[str, ...]

    def call(
        self, stream: Callable[[range, Iterator[Linearization | tuple[Problem, ...]]], None] | None = None,
    ) -> MappedCall:
        """The mapped call; with `stream`, its outputs are not kept, and `stream` receives each block's members and
        their results as the block finishes."""
        consume = None
        if stream is not None:
            def receive(elements, values):
                members = elements[MEMBER]
                stream(members, self.results(values, members))

            consume = Stream(frozenset(self.outputs), receive)
        return MappedCall(fn=self._fn, inputs=self._inputs, dimensions=(MEMBER,), blocking=(MEMBER,), stream=consume)

    def results(self, outputs: Mapping[str, object], members: range) -> Iterator[Linearization | tuple[Problem, ...]]:
        """The linearizations of `members`, from their rows of the call's `outputs`."""
        return self._finish(outputs, members)


def linearize_trajectories(
    model: PreparedTrialExecution,
    trials: Iterable[Trial],
    keys: Iterable[jax.Array],
    *,
    inputs: tuple[ModelAddress, ...],
    outputs: tuple[LinearOutput, ...],
    openings: tuple[ModelAddress, ...],
    about: int | None,
    noise: LinearNoise = "off",
    hold: tuple[ModelAddress, ...] = (),
) -> Trajectories:
    """Differentiate each Task trajectory with one compiled transition, mapped over the members.

    The call's function reads the Model only from its inputs, so one call can serve every replicate of a Model.
    """
    graph = model.executable.graph
    if noise == "off":
        graph = _without_model_noise(graph)
    execution = model.execution
    n_steps = execution.task.n_steps
    if not n_steps or about is not None and not 0 <= about < n_steps:
        raise _Refused("The selected step is outside the nominal trial.")
    active = range(n_steps) if about is None else range(about, about + 1)
    objective_at = outputs.index("objective") if "objective" in outputs else None
    if objective_at is not None:
        if model.objective is None:
            raise _Refused("Linearization requires an Objective.", path=("objective",))
        if outputs.count("objective") > 1:
            raise _Refused("Select the Objective output once.", path=("objective",))
    authored = model.executable.resolved.graph

    def prepare(trial, key):
        external = {
            port: jnp.broadcast_to(value, (n_steps, *value.shape))
            for port, value in execution.driven_defaults
        } | _external(model, trial)
        reset = execution.reset.prepare(
            graph, trial.inits, key=key, inputs=external, input_series=True, reset_values=trial.variables,
        )
        return trial, key, external, reset.state, reset.cycle_init

    members = [prepare(trial, key) for trial, key in zip(trials, keys, strict=True)]
    first = members[0]
    layout, capture, restore, states = flatten_step_state(graph, authored, first[3], first[4])
    state_owners = frozenset(state.owner for state in states if state.model_delay is None)

    def transition(graph, state, carry):
        _, capture, restore, _ = flatten_step_state(graph, authored, state, carry)
        differentiate, advance, zero, *_ = _linear_transition(
            model, graph, inputs, outputs, openings, capture, restore, hold=hold, state_owners=state_owners,
        )
        return capture, differentiate, advance, zero

    _, advance, zero, observations, variables, input_names, output_names = _linear_transition(
        model, graph, inputs, outputs, openings, capture, restore, hold=hold, state_owners=state_owners,
    )
    horizon = n_steps if objective_at is not None else active[-1] + 1
    part = slice(active.start, active.stop)
    dynamic, static = eqx.partition(graph, eqx.is_array)
    factors = None
    if objective_at is not None:
        step_inputs = jax.tree.map(lambda value: value[0], first[2])
        _, (_, _, retained) = jax.eval_shape(
            advance, first[3], first[4], step_inputs, jnp.asarray(0), first[1], capture(first[3], first[4]), zero,
        )
        factors = _ObjectiveFactors(model, variables, {
            trace.selector: jax.ShapeDtypeStruct((horizon, *value.shape), value.dtype)
            for trace, value in zip(observations, retained, strict=True)
        })

    def trajectory(element):
        graph = eqx.combine(element["graph"], static)
        trial, key, external, state, carry = element["member"]
        capture, differentiate, advance, zero = transition(graph, state, carry)
        steps = jnp.arange(horizon)

        def step(pair, sample):
            state, carry = pair
            time, inputs = sample
            x = capture(state, carry)
            (_, y), (next_state, next_carry, retained) = advance(state, carry, inputs, time, key, x, zero)
            return (next_state, next_carry if carry is not None else None), (state, carry, x, y, retained)

        model_inputs = jax.tree.map(lambda value: value[:horizon], external)
        _, (pre_states, pre_carries, xs, ys, kept) = jax.lax.scan(step, (state, carry), (steps, model_inputs))
        selected = jax.tree.map(lambda value: value[part], (pre_states, pre_carries, model_inputs))
        jacobians = jax.vmap(differentiate, in_axes=(0, 0, 0, 0, None, 0, None))(
            *selected, steps[part], key, xs[part], zero,
        )
        ((a, b), (c, d)) = jacobians
        result = {"matrices": (a, b, c, d), "states": xs[part], "outputs": ys[part]}
        if factors is not None:
            retained = {trace.selector: value for trace, value in zip(observations, kept, strict=True)}
            result["objective"] = factors.measure(retained, trial, key)
            result["observations"] = retained
        return result

    trials, keys = tuple(member[0] for member in members), tuple(member[1] for member in members)

    def finish(values, members):
        for index, member in enumerate(members):
            factor = None
            if factors is not None:
                row = jax.tree.map(itemgetter(index), (values["objective"], values["observations"]))
                factor = factors.judge(*row, trials[member], keys[member])
                if isinstance(factor, Problem):
                    yield (factor,)
                    continue
            matrices = tuple(block[index] for block in values["matrices"])
            yield _trajectory_linearization(
                matrices, values["states"][index], values["outputs"][index], layout, active, execution.task.period,
                input_names, output_names, objective_at, len(outputs), factor,
            )

    stacked = jax.tree.map(lambda *values: Along(jnp.stack(values), (MEMBER,)), *members)
    names = ("matrices", "states", "outputs") + (("objective", "observations") if factors is not None else ())
    return Trajectories(trajectory, {"graph": dynamic, "member": stacked}, finish, names)


def _trajectory_linearization(
    matrices, states, outputs, layout, steps, period, input_names, output_names, objective_at, output_count, factors,
):
    output_names = dict(output_names)
    if factors is not None:
        roots, output_names[objective_at] = factors
        start = sum(len(output_names[index]) for index in range(objective_at))
        end = start + roots.shape[-1]

        def weighted(matrix):
            result = np.array(matrix, copy=True)
            result[:, start:end, :] = roots[steps.start:steps.stop] @ matrix[:, start:end, :]
            return result

        a, b, c, d = matrices
        matrices = a, b, weighted(c), weighted(d)
        outputs = np.array(outputs, copy=True)
        outputs[:, start:end] = 0

    return Linearization(
        *map(_constant_or_series, matrices), layout, jnp.asarray(states), jnp.asarray(outputs), tuple(steps), period, input_names,
        tuple(name for index in range(output_count) for name in output_names[index]),
    )


@dataclass(frozen=True)
class EquilibriumSample:
    state: State
    carry: dict
    inputs: dict
    key: jax.Array


def equilibrium_samples(
    model: PreparedTrialExecution,
    transition: int,
    conditions: tuple[str, ...],
    trials: Trial | PendingTrial,
    keys: jax.Array,
) -> tuple[Graph, tuple[EquilibriumSample, ...]]:
    """Return the noiseless map and its candidate states and held Task inputs."""
    execution = model.execution
    if not 0 <= transition < execution.task.n_steps:
        raise ValueError("The fixed-point transition is outside the Task.")
    graph = _without_model_noise(model.executable.graph)
    _, history, trials = execution.execute_batch(
        graph, trials, keys, capture_state=lambda state, carry: (state, carry or {}),
    )
    assert history is not None
    samples = []
    for index, condition in enumerate(conditions):
        for _, signal in execution.input_bindings:
            if not bool(trials.present[signal][index, transition]):
                raise ValueError(f"Task condition {condition!r} has no input at transition {transition}.")
        inputs = dict(execution.driven_defaults) | {
            port: jax.tree.map(itemgetter((index, transition)), trials.inputs[signal])
            for port, signal in execution.input_bindings
        }
        state, carry = jax.tree.map(itemgetter((index, transition)), history)
        samples.append(EquilibriumSample(state, carry, inputs, trial_model_key(keys[index])))
    return graph, tuple(samples)


def linearize_equilibria(
    model: PreparedTrialExecution,
    graph: Graph,
    samples: tuple[EquilibriumSample, ...],
    transition: int,
    points: jax.Array,
    finite: jax.Array,
    state_components: tuple[str, ...],
    *,
    inputs: tuple[ModelAddress, ...],
    outputs: tuple[ModelAddress, ...],
    openings: tuple[ModelAddress, ...],
) -> Linearization:
    """Differentiate each finite candidate on the same noiseless map as its solve."""
    first = samples[0]
    layout, capture, restore, _ = flatten_step_state(graph, model.executable.resolved.graph, first.state, first.carry)
    if state_components != step_state_components(layout):
        raise ValueError("Fixed-point state coordinates differ from the Model's Step state.")
    differentiate, advance, zero, _, _, input_names, output_names = _linear_transition(
        model, graph, inputs, outputs, openings, capture, restore,
    )

    def candidate(state, carry, external, t, key, x, valid):
        x = jnp.where(valid, x, capture(state, carry))
        ((a, b), (c, d)) = differentiate(state, carry, external, t, key, x, zero)
        (_, y), _ = advance(state, carry, external, t, key, x, zero)
        return jax.tree.map(lambda value: jnp.where(valid, value, jnp.nan), (a, b, c, d, x, y))

    analyze = jax.jit(jax.vmap(candidate, in_axes=(None, None, None, None, None, 0, 0)))
    matrices = [analyze(sample.state, sample.carry, sample.inputs, jnp.asarray(transition), sample.key, rows, mask)
                for sample, rows, mask in zip(samples, points, finite, strict=True)]
    a, b, c, d, states, observed = (jnp.stack(array) for array in zip(*matrices, strict=True))
    return Linearization(
        a, b, c, d, layout, states, observed, (transition,), model.execution.task.period, input_names,
        tuple(name for names in output_names.values() for name in names),
    )


@dataclass(frozen=True)
class _Excitation:
    address: ModelAddress
    signal: _Signal
    noise_std: float | None = None


@dataclass(frozen=True)
class _Cut:
    scope: tuple[str, ...]
    measurement: _Signal
    measurement_address: ModelAddress
    reference: _Signal
    reference_address: ModelAddress
    excitations: tuple[_Excitation, ...]
    drives: tuple[_Drive, ...]
    probes: tuple[tuple[GraphTraceRequest, ModelAddress], ...]
    means: Mapping[ScopedPort, float]


_MEASUREMENT = "\0measurement"
_REFERENCE = "\0reference"


def _owner_address(model: PreparedTrialExecution, path: tuple[str, ...]) -> ModelAddress:
    graph_path = (*_scope_path(path[:-1]), "nodes", path[-1])
    return model.lowered.origins.get(graph_path) or ModelAddress(
        composites=path[:-1], element=ComponentElement(kind="component", id=path[-1]),
    )


def _port_address(path: tuple[str, ...], port: str, direction: Literal["input", "output"]) -> ModelAddress:
    return ModelAddress(composites=path[:-1], element=PortElement(
        kind="port", end=ComponentPortAddress(
            owner="component", component=path[-1], port=port, direction=direction,
        ),
    ))


def _cut_controller(model: PreparedTrialExecution, controller: ModelAddress, graph: Graph) -> _Cut:
    if not isinstance(controller.element, ComponentElement):
        raise _Refused("Choose a Linear Controller composite.", controller)
    path = (*controller.composites, controller.element.id)
    parent = _graph_at(model.resolution.graph, path[:-1])
    child = (parent.subgraphs or {}).get(path[-1])
    if not isinstance(child, GraphSpec):
        raise _Refused("Choose a Linear Controller composite.", controller)
    schedule = resolve_signal_schedule(model.resolution.graph)
    command_at = _port_address(path, "command", "output")
    measurement_at = _port_address(path, "measurement", "input")
    reference_at = ModelAddress(
        composites=path, element=PortElement(kind="port", end=InputBoundaryEnd(owner="inputs", port="reference")),
    )
    def resolve(address):
        signal = _actual(graph, schedule, _signal(model, address))
        if not _concrete_signal(model.resolution.parameters, signal, address).size:
            raise _Refused("Linear synthesis needs a nonempty signal at this port.", address)
        return signal

    command, measurement, reference = map(resolve, (command_at, measurement_at, reference_at))
    command_leaf = dict(schedule.output_aliases).get(ScopedPort(path, "command"))
    for route in schedule.routes:
        if route.source.node[:len(path)] == path and route.target.node[:len(path)] != path:
            if route.source != command_leaf:
                raise _Refused("Only the command may drive the plant from inside the controller.", controller)

    means = {command.port: 0.0}
    excitations, probes = [], []
    for node_path in schedule.order:
        if node_path[:len(path)] == path:
            continue
        component = graph.get_node(node_path)
        address = _owner_address(model, node_path)
        if isinstance(component, RandomSample):
            if component.family != "normal":
                raise _Refused("A linearized random sample must be normal.", address)
            endpoint = ScopedPort(node_path, "output")
            means[endpoint] = component.mean
            excitations.append(_Excitation(
                _port_address(node_path, "output", "output"), _Signal(endpoint, "output"), component.sd,
            ))
        for port in component.output_ports:
            signal = _Signal(ScopedPort(node_path, port), "output")
            trace = _port_trace(signal, f"\0probe{len(probes)}")
            probes.append((trace, address))
    for name, (node, port) in model.resolution.graph.input_bindings.items():
        shape_dtype = graph.input_arrays.get(name)
        if shape_dtype is None or not np.issubdtype(np.dtype(shape_dtype[1]), np.floating):
            continue
        address = _owner_address(model, (node,))
        excitations.append(_Excitation(address, _Signal(ScopedPort((node,), port), "input")))
    drives = _drive_bindings(model, graph, schedule, ((command_at, command), *(
        (item.address, item.signal) for item in excitations
    )))
    return _Cut(path, measurement, measurement_at, reference, reference_at, tuple(excitations), drives, tuple(probes), means)


def _external(model: PreparedTrialExecution, trial: Trial) -> dict:
    return {port: trial.inputs[signal] for port, signal in model.execution.input_bindings}


def _magnitude(*values) -> float:
    return max(float(np.max(np.abs(np.asarray(value)), initial=0)) for value in values)


def _agree(
    actual, expected, *, scale: float | np.ndarray | jax.Array | None = None, eps_multiplier: int = 256,
) -> bool:
    actual, expected = np.asarray(actual), np.asarray(expected)
    epsilons = [np.finfo(dtype).eps for dtype in (actual.dtype, expected.dtype) if np.issubdtype(dtype, np.inexact)]
    if not epsilons:
        return np.array_equal(actual, expected)
    tolerance = eps_multiplier * max(epsilons)
    if scale is not None:
        scale = np.asarray(scale)
        return np.isfinite(scale).all() and np.allclose(actual, expected, atol=tolerance * scale, rtol=0)
    return np.allclose(actual, expected, atol=tolerance, rtol=tolerance)


def _tree_agree(actual, expected, *, scale: float | None = None) -> bool:
    return all(
        _agree(left, right, scale=scale)
        for left, right in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True)
    )


def _state_holder(model: PreparedTrialExecution, value: BoundStateValue) -> ModelAddress:
    if value.model_delay is None:
        return _owner_address(model, value.owner)
    wire, delay = value.model_delay
    return ModelAddress(composites=value.owner, element=AttachmentElement(
        kind="attachment", parent=WireElement(kind="wire", id=wire), id=delay,
    ))


def _require_constant_plant(
    model: PreparedTrialExecution, cut: _Cut, matrices: tuple[jax.Array, ...],
    layout: tuple[StateCoordinates, ...], holders: tuple[BoundStateValue, ...],
) -> None:
    series = tuple((name, np.asarray(values)) for name, values in zip(("A", "B", "H", "D"), matrices, strict=True))
    if all(_agree(values, values[0]) for _, values in series):
        return
    for step in range(1, len(series[0][1])):
        for name, values in series:
            if _agree(values[step], values[0]):
                continue
            address = cut.measurement_address
            if name in {"A", "B"}:
                row = next(
                    index for index, (current, initial) in enumerate(zip(values[step], values[0], strict=True))
                    if not _agree(current, initial)
                )
                value = next(holder for coordinates, holder in zip(layout, holders, strict=True) if coordinates.stop > row)
                address = _state_holder(model, value)
            raise _Refused(f"The plant's {name} matrix first changes at zero-based step {step}.", address)


def _stack_jacobians(jac, drive: _Drive):
    return tuple(_constant_or_series(list(part[..., drive.start:drive.stop])) for part in jac)


def _modulation(x_scaling, u_scaling, x_delta, u_delta, drive_delta):
    """The bilinear response of a state- and command-scaled noise channel to the deltas."""
    return (
        jnp.einsum("tijw,tj,tw->ti", x_scaling, x_delta, drive_delta)
        + jnp.einsum("tijw,tj,tw->ti", u_scaling, u_delta, drive_delta)
    )


def _zero_or_tensor(tensor):
    return _constant_or_series(list(tensor)) if np.any(np.asarray(tensor)) else None


def _score_layout(states: jax.Array, commands: jax.Array) -> jax.Array:
    return jnp.concatenate((states.ravel(), commands.ravel()))


def _centre_constraints(cost: QuadraticCost) -> jax.Array:
    """Sensitivity of the state and command gradients to a common state centre."""
    state_width = cost.Qf.shape[-1]
    return 2 * jnp.concatenate(
        (cost.Q.reshape((-1, state_width)), cost.Qf, cost.N.swapaxes(-1, -2).reshape((-1, state_width))),
    )


def lower(model: PreparedTrialExecution, controller: ModelAddress) -> LinearProblem | tuple[Problem, ...]:
    """Extract an affine, time-invariant plant and its quadratic synthesis problem.

    Every trial must rest at its reference's equilibrium when the command is zero.
    """
    lowered = _lowered(model, controller, additive=False)
    return lowered[0] if isinstance(lowered[0], LinearProblem) else lowered


def lower_with_trials(
    model: PreparedTrialExecution, controller: ModelAddress,
) -> tuple[LinearProblem, TrialSampler] | tuple[Problem, ...]:
    """Lower as ``lower`` does, admitting trials that differ from the nominal one by additive terms."""
    return _lowered(model, controller, additive=True)


def _lowered(model: PreparedTrialExecution, controller: ModelAddress, *, additive: bool):
    try:
        return _lower(model, controller, additive)
    except _Refused as error:
        return (error.problem(),)
    except ModelResetError as error:
        return (error.problem,)
    except SignalScheduleError as error:
        return (_Refused(str(error), model.lowered.source_address(error.authored_path)).problem(),)
    except StateLayoutError as error:
        return (Problem(code=ProblemCode.STRUCTURE, reason=str(error), path=tuple(error.path.strip("/").split("/"))),)


def _lower(model: PreparedTrialExecution, controller: ModelAddress, additive: bool):
    graph, execution, objective = model.executable.graph, model.execution, model.objective
    if objective is None:
        raise _Refused("Linear synthesis needs an Objective.", controller)
    steps, key = execution.task.n_steps, jax.random.key(0)
    if not steps:
        raise _Refused("Linear synthesis needs a nonempty Task.", controller)
    cut = _cut_controller(model, controller, graph)
    nominal = _nominal_parameters(execution.task)
    origin = sample_trial(execution.task, nominal, key, key)
    if isinstance(origin, PendingTrial):
        raise _Refused("Linear synthesis needs a model-independent Task.", controller)

    def reset(trial, trial_key):
        return execution.reset.prepare(
            graph, trial.inits, key=trial_key, inputs=_external(model, trial),
            input_series=True, reset_values=trial.variables,
        )

    first = reset(origin, key)
    layout, capture, restore, holders = flatten_step_state(
        graph, model.executable.resolved.graph, first.state, first.cycle_init, excluding=cut.scope,
    )
    x0 = capture(first.state, first.cycle_init)
    n = x0.size
    if not n:
        raise _Refused("Linear synthesis needs plant state outside the controller.", controller)
    m, width = cut.drives[0].stop, cut.drives[-1].stop
    time = jnp.arange(steps)
    xs, us, ws = (jnp.zeros((steps, size), dtype=x0.dtype) for size in (n, m, width - m))
    values = jnp.concatenate((us, ws), axis=1)
    traces = (
        _port_trace(cut.measurement, _MEASUREMENT),
        _port_trace(cut.reference, _REFERENCE),
        *execution.observations, *(trace for trace, _ in cut.probes),
    )
    step_graph = _graph_transition(
        graph, cut.drives, traces, capture, restore, cleared_inputs=frozenset(), replaced_outputs=cut.means,
    )

    @jax.jit
    def bases(initial, external, trial_key):
        def advance(carry, item):
            state, recurrent = carry
            t, inputs = item
            _, _, next_state, next_recurrent = step_graph(
                state, recurrent, inputs, t, trial_key, capture(state, recurrent), values[0],
            )
            return (next_state, next_recurrent), (state, recurrent)

        return jax.lax.scan(advance, (initial.state, initial.cycle_init), (time, external))[1]

    def sample_step(state, recurrent, external, t, trial_key, x, u):
        next_x, samples, _, _ = step_graph(state, recurrent, external, t, trial_key, x, u)
        return next_x, samples

    sample_steps = jax.jit(jax.vmap(sample_step, in_axes=(0, 0, 0, 0, None, 0, 0)))

    def dynamics(state, recurrent, external, t, trial_key, x, u):
        next_x, samples = sample_step(state, recurrent, external, t, trial_key, x, u)
        return next_x, samples[_MEASUREMENT].ravel()

    jacobians = jax.jit(jax.vmap(jax.jacrev(dynamics, argnums=(5, 6)), in_axes=(0, 0, 0, 0, None, 0, 0)))

    external = _external(model, origin)
    trial_bases = bases(first, external, key)

    def evaluate(x, u, use_key=key):
        return sample_steps(*trial_bases, external, time, use_key, x, u)

    def verify_randomness(x, u, next_x, samples):
        other_x, other = evaluate(x, u, jax.random.key(11))
        for trace, owner in cut.probes:
            if not _tree_agree(samples[trace.selector], other[trace.selector]):
                raise _Refused("This component produces random values without a declared random sample.", owner)
        if not _agree(next_x, other_x):
            raise _Refused("The plant state transition uses undeclared randomness.", controller)

    f0, signals = evaluate(xs, values)
    verify_randomness(xs, values, f0, signals)

    (As, Bs), (Hs, Ds) = jacobians(*trial_bases, external, time, key, xs, values)
    y0 = signals[_MEASUREMENT].reshape((steps, -1))
    ref = signals[_REFERENCE].reshape((steps, -1))
    if not _agree(ref, ref[0]):
        raise _Refused("Linear synthesis needs a reference fixed within each trial.", cut.reference_address)
    observed_ports = {trace.selector for trace in execution.observations if trace.kind != "state_path"}
    direct_operands = tuple(
        (operand, source) for operand, source in execution.observation_origins if source in observed_ports
    )
    for index in range(3):
        px, pu = jax.random.split(jax.random.fold_in(key, index))
        x_delta = jax.random.normal(px, xs.shape, dtype=xs.dtype)
        perturbed = jax.random.normal(pu, values.shape, dtype=values.dtype)
        u_delta = perturbed.at[:, m:].set(0)
        plus_f, plus = evaluate(x_delta, u_delta)
        if width > m and direct_operands:
            _, disturbed = evaluate(x_delta, perturbed)
            for operand, source in direct_operands:
                if not _tree_agree(disturbed[source], plus[source]):
                    signal = ".".join(model.signal_scope.paths[operand])
                    raise _Refused(
                        f"Objective signal {signal!r} depends on a disturbance or noise in its own step.",
                        model.signal_scope.leaves[operand].port,
                    )
        verify_randomness(x_delta, u_delta, plus_f, plus)
        _, minus = evaluate(-x_delta, -u_delta)
        _, twice = evaluate(2 * x_delta, 2 * u_delta)
        for trace, owner in cut.probes:
            at = trace.selector
            if not all(
                _agree(a + b, 2 * c) and _agree(d + c, 2 * a)
                for a, b, c, d in zip(*map(jax.tree.leaves, (plus[at], minus[at], signals[at], twice[at])), strict=True)
                if jnp.issubdtype(a.dtype, jnp.floating)
            ):
                raise _Refused("This component makes the open loop non-affine in state or command.", owner)
        if not _agree(plus_f, f0 + _apply_linear(As, x_delta) + _apply_linear(Bs, u_delta)):
            raise _Refused("The open-loop state transition is not affine in state and command.", controller)
        if not _agree(plus[_REFERENCE].reshape(ref.shape), ref):
            raise _Refused("The reference depends on plant state or command.", cut.reference_address)

    B, D = Bs[:, :, :m], Ds[:, :, :m]
    _require_constant_plant(model, cut, (As, B, Hs, D), layout, holders)
    A, B, H, D = As[0], B[0], Hs[0], D[0]

    state_traces = tuple(trace for trace in execution.observations if trace.kind == "state_path")
    if any(
        trace.path and tuple(trace.path.split("."))[:len(cut.scope)] == cut.scope for trace in state_traces
    ):
        raise _Refused("The Objective reads state inside the controller being cut.", controller)

    def observe(trial, baseline, trial_key, states, commands):
        def sample(state, recurrent, external, t, x, next_x, command, disturbances):
            _, samples, post_state, post_carry = step_graph(
                state, recurrent, external, t, trial_key, x, jnp.concatenate((command, disturbances)),
            )
            if state_traces:
                post_state, post_carry = restore(post_state, post_carry, next_x)
                view = graph._rollout_state_view(post_state, post_carry)
                for trace in state_traces:
                    samples[trace.selector] = _select_state_path(view, trace.path)
            return {operand: samples[source] for operand, source in execution.observation_origins}

        return jax.vmap(sample)(*baseline, _external(model, trial), time, states[:-1], states[1:], commands, ws)

    cost = quadratic_cost(
        objective, origin, lambda states, commands: observe(origin, trial_bases, key, states, commands),
        state_width=n, command_width=m,
    )
    if isinstance(cost, tuple):
        return cost

    X, Y, identified, centred = _reference_maps(
        model, cut, origin, nominal, key, A, H, cost, observe, sample_steps, trial_bases, xs, us, values, time,
    )
    _verify_synthesis_trials(
        model, cut, reset, bases, capture, sample_steps, jacobians, observe, x0, (A, B, H, D),
        X, Y, centred, xs, us, values, time, layout, holders, additive=additive,
    )
    inputs = _linear_inputs(cut, dynamics, trial_bases, external, time, key, xs, values, As, Bs, Hs, Ds, f0, y0)
    problem = LinearProblem(A, B, H, D, centred, inputs, x0, X, Y, identified, steps, execution.task.period, layout)
    return problem, TrialSampler(partial(
        _sample_trials, model, cut, reset, bases, capture, sample_steps, problem, xs, values, time,
    ))


def _apply_linear(matrix, vector):
    return jnp.einsum("tij,tj->ti", matrix, vector)


def _reference_maps(
    model, cut, origin, nominal, key, A, H, cost, observe, sample_steps, baseline, xs, us, values, time,
):
    objective, source = model.objective, model.execution.task
    assert objective is not None
    states = jnp.concatenate((xs, xs[:1]))
    raw = {
        variable.id: jnp.asarray(origin.variables[variable.id])
        for variable in source.interface.variables
        if variable.level < Level.STEP and variable.id in origin.variables
        and jnp.issubdtype(jnp.asarray(origin.variables[variable.id]).dtype, jnp.floating)
    }
    g, variables = ravel_pytree(raw)

    def at_trial(trial):
        retained = _external(model, trial)
        f, output = sample_steps(*baseline, retained, time, key, xs, values)
        ref = output[_REFERENCE].reshape((len(time), -1))
        measurement = output[_MEASUREMENT].reshape((len(time), -1))

        def score(x, u):
            return objective.trial_loss(observe(trial, baseline, key, x, u), trial, key, key)

        gradient = jax.grad(score, argnums=(0, 1))(states, us)
        return ref, measurement, jnp.concatenate((-_score_layout(*gradient), f.ravel()))

    def pinned(g):
        pins = variables(g)
        trial = sample_trial(source, nominal._replace(variables={**(nominal.variables or {}), **pins}), key, key)
        if isinstance(trial, PendingTrial):
            raise _Refused("Linear synthesis needs a model-independent Task.", cut.reference_address)
        return (*at_trial(trial), ravel_pytree({name: trial.variables[name] for name in pins})[0])

    ref, output, rhs = at_trial(origin)
    if not _agree(output, 0):
        raise _Refused("The measurement has an offset outside the reference equilibrium.", cut.reference_address)
    gradient_scale = _magnitude(cost.Q, cost.Qf, cost.N, cost.R)
    constraints = np.asarray(jnp.concatenate((
        _centre_constraints(cost),
        jnp.tile(jnp.eye(A.shape[0], dtype=A.dtype) - A, (len(time), 1)),
    )))
    norms = np.hypot.reduce(constraints, axis=1, initial=0)
    nonzero = norms != 0
    equilibrated = constraints[nonzero] / norms[nonzero, None]
    q, n = ref.shape[-1], A.shape[0]
    X = jnp.zeros((n, q), dtype=A.dtype)
    basis = jnp.zeros((q, 0), dtype=A.dtype)
    if g.size:
        # The derivative is in the Task's declared variables, including reference
        # directions absent from its finite bank of validation trials.
        try:
            ref_jacobian, output_jacobian, mixed, pin_jacobian = jax.jacfwd(pinned)(g)
        except (jax.errors.JAXTypeError, jax.errors.JAXIndexError) as error:
            raise _Refused("The Task does not support differentiation in its reference variables.", cut.reference_address) from error
        if not _agree(pin_jacobian, np.eye(g.size, dtype=g.dtype)):
            raise _Refused("The Task does not honor the pins for its reference variables.", cut.reference_address)
        if not _agree(ref_jacobian, ref_jacobian[0]) or not _agree(output_jacobian, 0):
            raise _Refused("The reference must be fixed within the trial and account for its measurement.", cut.reference_address)
        for index in range(2):
            delta = jax.random.normal(jax.random.fold_in(key, index + 31), g.shape, dtype=g.dtype)
            new_ref, new_output, new_rhs, _ = pinned(g + delta)
            if not _agree(new_ref, ref + ref_jacobian @ delta) or not _agree(new_output, 0):
                raise _Refused("The reference is not affine in the Task variables.", cut.reference_address)
            if not _agree(new_rhs, rhs + mixed @ delta, scale=gradient_scale):
                raise _Refused("The Objective or equilibrium centre is not affine in the Task variables.", path=("objective",))
        G = np.asarray(ref_jacobian[0])
        mixed = np.asarray(mixed)
        right_hand_side = mixed[nonzero] / norms[nonzero, None]
        C, *_ = np.linalg.lstsq(equilibrated, right_hand_side, rcond=None)
        if not _agree(mixed[~nonzero], 0, scale=gradient_scale) or not _agree(
            equilibrated @ C, right_hand_side,
        ):
            raise _Refused("The Task variables move the Objective centre outside the plant equilibrium.", path=("objective",))
        orthogonal, singular, right = np.linalg.svd(G, full_matrices=False)
        rank = int(np.sum(singular > singular[0] * max(G.shape) * np.finfo(G.dtype).eps))
        identified = orthogonal[:, :rank]
        X = jnp.asarray((C @ right[:rank].T / singular[:rank]) @ identified.T, dtype=A.dtype)
        residual = X @ G - C
        if not _agree(residual, 0):
            index = int(jnp.argmax(jnp.max(jnp.abs(residual), axis=0)))
            for name in sorted(raw):
                sample = raw[name]
                if index < sample.size:
                    break
                index -= sample.size
            raise _Refused(f"The reference does not carry the Objective centre's Task variable {name!r}.", cut.reference_address)
        basis = jnp.asarray(identified, dtype=A.dtype)
    centre = X @ ref[0]
    rhs = np.asarray(rhs)
    if not _agree(rhs[~nonzero], 0, scale=gradient_scale) or not _agree(
        equilibrated @ np.asarray(centre), rhs[nonzero] / norms[nonzero],
    ):
        raise _Refused("The reference is not an equilibrium the Objective is centred on.", cut.reference_address)
    shifted = replace(
        cost,
        state_gradient=jnp.zeros_like(cost.state_gradient),
        command_gradient=jnp.zeros_like(cost.command_gradient),
        constant=cost.evaluate(jnp.broadcast_to(centre, states.shape), us),
    )
    return X, H @ X, basis, shifted


def _nominal_parameters(source) -> TaskParameters:
    """Pin each Set choice to no entry, so that the trial is the step's Task without its Sets."""
    types = {variable.id: variable.type for variable in source.interface.variables}
    pins = {
        id: jnp.asarray(False if types[id].base == "bool" else 0) for id, _ in source.interface.set_choices
    }
    return TaskParameters(variables=pins) if pins else TaskParameters()


def _entry_place(source, variables: Mapping[str, jax.Array]) -> tuple[str, ...] | None:
    """The authored place of the one Set entry a trial selects, when it selects exactly one by a Set's choice."""
    types = {variable.id: variable.type for variable in source.interface.variables}
    selected = []
    for id, choices in source.interface.set_choices:
        entry = choices.entries[int(np.asarray(variables[id]))]
        if entry is not None:
            member = choices.members.get(entry)
            selected.append((id, member.entry if member is not None else entry, types[id].base))
    if len(selected) != 1:
        return None
    (axis, entry, base), = selected
    # A switched (co-occurring) Set names its choice by a digest of its axis, so only a chosen entry has a place.
    return ("set_fields", axis, "entries", entry) if base != "bool" else None


def _at_entry(source, variables, refusal: _Refused) -> _Refused:
    place = _entry_place(source, variables)
    return refusal if place is None else _Refused(str(refusal), path=place)


def _verify_synthesis_trials(
    model, cut, reset, bases, capture, sample_steps, jacobians, observe, x0, matrices,
    X, Y, cost, xs, us, values, time, layout, holders, *, additive: bool,
):
    objective, source = model.objective, model.execution.task
    assert objective is not None
    key = jax.random.key(503)
    candidates = [
        (sample_trial(source, TaskParameters(), sample_key, sample_key), sample_key)
        for sample_key in jax.random.split(key)
    ]
    if source.condition_ids:
        trials, keys = sample_evaluation_trials(source, TaskParameters(), key=key, trial_ids=source.condition_ids)
        candidates.extend((jax.tree.map(itemgetter(index), trials), sample_key) for index, sample_key in enumerate(keys))

    def score(trial, baseline, key, states, commands):
        return objective.trial_loss(observe(trial, baseline, key, states, commands), trial, key, key)

    value_and_gradient = jax.jit(jax.value_and_grad(score, argnums=(3, 4)))
    gradient_scale = _magnitude(cost.Q, cost.R, cost.N, cost.Qf)
    value_scale = max(gradient_scale, _magnitude(cost.constant))
    m = us.shape[1]
    px, pu = jax.random.split(jax.random.key(524))
    test_states = jax.random.normal(px, (len(time) + 1, len(x0)), dtype=xs.dtype)
    test_commands = jax.random.normal(pu, us.shape, dtype=us.dtype)
    def verify(trial, trial_key):
        initial = reset(trial, trial_key)
        if not _agree(capture(initial.state, initial.cycle_init), x0):
            raise _Refused("The plant's initial state varies between trials.", cut.reference_address)
        external = _external(model, trial)
        baseline = bases(initial, external, trial_key)
        (a, b), (h, d) = jacobians(*baseline, external, time, trial_key, xs, values)
        trial_matrices = (a, b[:, :, :m], h, d[:, :, :m])
        _require_constant_plant(model, cut, trial_matrices, layout, holders)
        if not all(_agree(actual, expected) for actual, expected in zip(trial_matrices, matrices, strict=True)):
            raise _Refused("The open-loop plant matrices vary between trials.", cut.reference_address)
        _, samples = sample_steps(*baseline, external, time, trial_key, xs, values)
        ref = samples[_REFERENCE].reshape((len(time), -1))
        centre = X @ ref[0]
        if not _agree(ref, ref[0]):
            raise _Refused("Linear synthesis needs a reference fixed within each trial.", cut.reference_address)
        if not additive:
            next_x, outputs = sample_steps(
                *baseline, external, time, trial_key, jnp.broadcast_to(centre, xs.shape), values,
            )
            measurement = outputs[_MEASUREMENT].reshape((len(time), -1))
            if not _agree(next_x, centre) or not _agree(measurement, Y @ ref[0]):
                raise _Refused("The reference is not an equilibrium of the plant.", cut.reference_address)
        for x, u in ((jnp.zeros_like(test_states), us), (test_states, test_commands)):
            value, gradient = value_and_gradient(trial, baseline, trial_key, x + centre, u)
            expected, prediction = jax.value_and_grad(cost.evaluate, argnums=(0, 1))(x, u)
            if not _agree(value, expected, scale=value_scale) or not _tree_agree(
                gradient, prediction, scale=gradient_scale,
            ):
                raise _Refused("The shifted Objective changes between trials or has a linear term.", path=("objective",))

    for trial, trial_key in candidates:
        if isinstance(trial, PendingTrial):
            raise _Refused("Linear synthesis needs a model-independent Task.", cut.reference_address)
        try:
            verify(trial, trial_key)
        except _Refused as refusal:
            raise _at_entry(source, trial.variables, refusal) from refusal


def _sample_trials(
    model, cut, reset, bases, capture, sample_steps, problem: LinearProblem, xs, values, time, count: int, seed: int,
) -> SampledTrials:
    source = model.execution.task
    key = jax.random.key(seed)
    trials, keys = model.execution.sample_trials(TaskParameters(), run_key=key, update_key=key, count=count)
    if isinstance(trials, PendingTrial):
        raise _Refused("Linear synthesis needs a model-independent Task.", cut.reference_address)
    m = problem.B.shape[1]
    px, pu = jax.random.split(jax.random.key(seed + 977))
    x_probe = jax.random.normal(px, xs.shape, dtype=xs.dtype)
    u_probe = jnp.zeros_like(values).at[:, :m].set(jax.random.normal(pu, (len(time), m), dtype=values.dtype))

    @jax.jit
    @jax.vmap
    def trajectories(trial, trial_key):
        initial = reset(trial, trial_key)
        external = _external(model, trial)
        baseline = bases(initial, external, trial_key)
        states = jax.vmap(capture)(*baseline)
        next_x, samples = sample_steps(*baseline, external, time, trial_key, states, values)
        probed_x, probed = sample_steps(*baseline, external, time, trial_key, states + x_probe, values + u_probe)
        return (
            capture(initial.state, initial.cycle_init), jnp.concatenate((states, next_x[-1:])),
            samples[_REFERENCE].reshape((len(time), -1)), samples[_MEASUREMENT].reshape((len(time), -1)),
            probed_x - next_x, probed[_MEASUREMENT].reshape((len(time), -1)) - samples[_MEASUREMENT].reshape((len(time), -1)),
        )

    initial, states, references, measurements, state_change, measurement_change = map(
        np.asarray, trajectories(trials, keys),
    )
    A, B, H, D, X, x0 = (np.asarray(value) for value in (problem.A, problem.B, problem.H, problem.D, problem.X, problem.x0))
    u = np.asarray(u_probe[:, :m])
    x_dir = np.asarray(x_probe)
    predicted_state = x_dir @ A.T + u @ B.T
    predicted_measurement = x_dir @ H.T + u @ D.T
    scale = _magnitude(A, B, H, D) * (_magnitude(x_dir, u) + 1)
    variables = {name: np.asarray(value) for name, value in trials.variables.items()}
    for index in range(count):
        refusal = None
        if not _agree(initial[index], x0):
            refusal = _Refused("The plant's initial state varies between trials.", cut.reference_address)
        elif not _agree(references[index], references[index, :1]):
            refusal = _Refused("Linear synthesis needs a reference fixed within each trial.", cut.reference_address)
        elif not (
            _agree(state_change[index], predicted_state, scale=scale)
            and _agree(measurement_change[index], predicted_measurement, scale=scale)
        ):
            refusal = _Refused("The open-loop plant matrices vary between trials.", cut.reference_address)
        if refusal is not None:
            raise _at_entry(source, {name: value[index] for name, value in variables.items()}, refusal)
    reference = references[:, 0]
    centre = reference @ X.T
    free = np.empty_like(states)
    free[:, 0] = x0 - centre
    for step in range(1, states.shape[1]):
        free[:, step] = free[:, step - 1] @ A.T
    free_measurements = free[:, :-1] @ H.T
    free += centre[:, None]
    return SampledTrials(
        reference=reference, variables=variables, states=states - free,
        measurements=measurements - free_measurements - (reference @ np.asarray(problem.Y).T)[:, None],
    )


def _linear_inputs(cut, dynamics, baseline, external, time, key, xs, values, As, Bs, Hs, Ds, f0, y0):
    channels = {}
    command_width = cut.drives[0].stop
    if not cut.excitations:
        return channels
    probe = jax.random.split(jax.random.key(713))
    x_delta = jax.random.normal(probe[0], xs.shape, dtype=xs.dtype)
    u_delta = jax.random.normal(probe[1], values.shape, dtype=values.dtype)
    evaluations = jax.jit(jax.vmap(dynamics, in_axes=(0, 0, 0, 0, None, 0, 0)))
    state_prediction = f0 + _apply_linear(As, x_delta) + _apply_linear(Bs, u_delta)
    measurement_prediction = y0 + _apply_linear(Hs, x_delta) + _apply_linear(Ds, u_delta)
    if any(source.noise_std is not None for source in cut.excitations):
        derivative = jax.jacrev(dynamics, argnums=6)
        mixed = jax.jit(jax.vmap(jax.jacfwd(derivative, argnums=(5, 6)), in_axes=(0, 0, 0, 0, None, 0, 0)))
        (bx, bu), (dx, du) = mixed(*baseline, external, time, key, xs, values)
    for source, drive in zip(cut.excitations, cut.drives[1:], strict=True):
        b, d = _stack_jacobians((Bs, Ds), drive)
        name = source.address.to_text()
        if source.noise_std is None:
            channels[name] = LinearInput("disturbance", b, d)
            continue
        band = slice(drive.start, drive.stop)
        mixed_terms = tuple(
            jnp.swapaxes(part[:, :, band, :limit], -1, -2)
            for part, limit in ((bx, xs.shape[1]), (bu, command_width), (dx, xs.shape[1]), (du, command_width))
        )
        state_prediction += _modulation(*mixed_terms[:2], x_delta, u_delta[:, :command_width], u_delta[:, band])
        measurement_prediction += _modulation(*mixed_terms[2:], x_delta, u_delta[:, :command_width], u_delta[:, band])
        covariance = jnp.eye(drive.stop - drive.start, dtype=b.dtype) * source.noise_std ** 2
        channels[name] = LinearInput("noise", b, d, covariance, *map(_zero_or_tensor, mixed_terms))
    actual = evaluations(*baseline, external, time, key, x_delta, u_delta)
    if not _tree_agree(actual, (state_prediction, measurement_prediction)):
        raise _Refused("Disturbances must be additive, and a random sample may only scale with state or command.", cut.reference_address)
    return channels
