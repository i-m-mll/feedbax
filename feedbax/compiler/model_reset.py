"""Declared model fields that a task may initialize for a single trial."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property, partial
from operator import attrgetter
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from equinox.nn import State, StateIndex
from jaxtyping import PRNGKeyArray, PyTree

from feedbax.contracts.expression_units import UNITS
from feedbax.contracts.expression_values import Level, Problem, ProblemCode, SignalSpace, ValueBase, ValueType
from feedbax.contracts.model_address import ComponentElement, FieldElement, ModelAddress
from feedbax.runtime._graph_key_schedule import reset_key
from feedbax.runtime._signal_schedule import ScopedPort, resolve_signal_schedule
from feedbax.runtime.graph import Graph, GraphNode
from feedbax.contracts.model_values import model_owner_class

if TYPE_CHECKING:
    from feedbax.compiler.resolution import GraphParameterResolution
    from feedbax.component_registry import ComponentRegistry


class ModelResetError(ValueError):
    """An unavailable or incompatible trial initializer."""

    def __init__(self, address: str | ModelAddress, detail: str):
        super().__init__(detail)
        self.address = address.to_text() if isinstance(address, ModelAddress) else address
        self.problem = Problem(
            code=ProblemCode.STRUCTURE, path=("links", self.address), reason=detail,
            model_address=address if isinstance(address, ModelAddress) else None,
        )


@dataclass(frozen=True)
class ModelResetField:
    """A semantic reset destination and its resolved sample contract."""

    address: ModelAddress
    type: ValueType
    dtype: str
    finest: Level = Level.TRIAL
    required: bool = False

    def accepts(self, actual: ValueType) -> bool:
        return _broadcasts_to(actual.shape, self.type.shape) and self.type.accepts(
            actual.model_copy(update={"shape": self.type.shape}),
        )


def _broadcasts_to(source: tuple[int, ...], target: tuple[int, ...]) -> bool:
    return len(source) <= len(target) and all(
        actual in (1, expected) for actual, expected in zip(reversed(source), reversed(target))
    )


@dataclass(frozen=True)
class _ResetBinding:
    field: ModelResetField
    type_id: str
    revision: int
    owner_class: type[GraphNode]
    path: tuple[str, ...]
    aliases: tuple[tuple[str, ...], ...]
    override_port: str | None

    def component(self, graph: Graph) -> GraphNode:
        address = self.field.address
        current = graph
        for name in address.composites:
            child = current.nodes.get(name)
            if not isinstance(child, Graph):
                raise ModelResetError(address.to_text(), "The declared reset composite is unavailable")
            current = child
        element = address.element
        assert isinstance(element, FieldElement) and isinstance(element.parent, ComponentElement)
        name = element.parent.id
        component = current.nodes.get(name)
        binding = current.component_bindings.get(name)
        if (
            type(component) is not self.owner_class
            or binding is None
            or (binding.type_id, binding.revision) != (self.type_id, self.revision)
        ):
            raise ModelResetError(address.to_text(), "The runtime reset owner differs from the resolved declaration")
        port = self.override_port
        if port is not None:
            target = (name, port)
            if target in current.input_bindings.values() or any(
                (wire.target_node, wire.target_port) == target for wire in current.wires
            ):
                raise ModelResetError(address.to_text(), "A wire or input overrides the trial field")
        return component


def _state_path(path: str) -> tuple[str, ...]:
    slot, marker, *parts = path.split(".")
    if marker != "init":
        raise ValueError("Trial parameter configuration must use a StateIndex")
    return slot, *parts


def _read_path(value, path):
    return attrgetter(".".join(path))(value) if path else value


def _storage(component, state, path):
    slot = getattr(component, path[0], None) if path else None
    if isinstance(slot, StateIndex):
        return _read_path(state.get(slot), path[1:])
    return _read_path(component.state_view(state), path)


def _base(dtype) -> ValueBase | None:
    if jnp.issubdtype(dtype, jnp.bool_):
        return ValueBase.BOOLEAN
    if jnp.issubdtype(dtype, jnp.integer):
        return ValueBase.INTEGER
    if jnp.issubdtype(dtype, jnp.floating):
        return ValueBase.REAL
    return None


class PreparedModelReset(NamedTuple):
    """Fresh trial state and the reads made after all trial writes."""

    state: State
    outputs: dict[str, PyTree]
    cycle_init: dict[tuple[str, str], PyTree]


@dataclass(frozen=True)
class ModelResetPlan:
    """Resolve writable addresses once and apply trial values before reset reads."""

    _bindings: tuple[_ResetBinding, ...] = ()

    @cached_property
    def fields(self) -> tuple[ModelResetField, ...]:
        return tuple(binding.field for binding in self._bindings)

    @cached_property
    def _by_address(self) -> Mapping[str, _ResetBinding]:
        return MappingProxyType({item.field.address.to_text(): item for item in self._bindings})

    def reset_state(self, graph: Graph, inits: Mapping[str, Any], *, key: PRNGKeyArray) -> State:
        """Apply trial writes and reconcile the Model's owned reset state."""
        writes = []
        for address in sorted(inits):
            value = inits[address]
            binding = self._by_address.get(address)
            if binding is None:
                raise ModelResetError(address, "Model address is not a declared writable trial field")
            component = binding.component(graph)
            try:
                value = jnp.asarray(value)
            except (TypeError, ValueError) as error:
                raise ModelResetError(address, "Trial initializer must be a numeric or boolean sample") from error
            actual = _base(value.dtype)
            expected = binding.field.type
            compatible = actual == expected.base or (
                expected.base == ValueBase.REAL and actual == ValueBase.INTEGER
            )
            if not compatible or not _broadcasts_to(value.shape, expected.shape):
                raise ModelResetError(
                    address, f"Expected {expected.base} sample broadcastable to shape {expected.shape}",
                )
            writes.append((address, binding, component, jnp.broadcast_to(value, expected.shape)))

        state = graph.init_state(key=key)
        owners = {}
        for _, binding, component, _ in writes:
            _, explicit = owners.setdefault(id(component), (component, {}))
            explicit[binding.path] = binding.field.address
        for address, binding, component, value in writes:
            _, explicit = owners[id(component)]
            paths = (binding.path, *(path for path in binding.aliases if path not in explicit))
            for path in paths:
                try:
                    current = _storage(component, state, path)
                    if (
                        current.shape != binding.field.type.shape
                        or current.dtype.name != binding.field.dtype
                    ):
                        raise ValueError("The runtime reset slot differs from the resolved shape or dtype")
                    state = GraphNode.replace_state_value(
                        component, state, path, jnp.asarray(value, dtype=current.dtype),
                    )
                except (AttributeError, TypeError, ValueError) as error:
                    raise ModelResetError(address, str(error)) from error
        for component, explicit in owners.values():
            state, problems = component.finalize_trial_state(state, frozenset(explicit))
            for path, invalid, reason in problems:
                address = explicit[path]
                if isinstance(invalid, jax.core.Tracer):
                    state = eqx.error_if(state, invalid, f"{address.to_text()}: {reason}", on_error="raise")
                elif bool(invalid):
                    raise ModelResetError(address, reason)
        return graph.state_consistency_update(state)

    def prepare(
        self, graph: Graph, inits: Mapping[str, Any], *,
        key: PRNGKeyArray,
        inputs: dict[str, PyTree] | Callable[[dict[str, PyTree]], dict[str, PyTree]] | None = None,
        input_series: bool = False, reset_values: Mapping[str, PyTree] | None = None,
    ) -> PreparedModelReset:
        """Apply a single trial's values and seed reset outputs and cycle carry."""
        state = self.reset_state(graph, inits, key=key)
        outputs = graph.initial_outputs(graph.state_view(state))
        if graph.state_output_projection is not None:
            outputs.update(graph.state_output_projection.read(graph, state, key))
        seed_inputs = inputs(outputs) if callable(inputs) else inputs
        carry = graph.initial_cycle_port_values(
            state, inputs=seed_inputs, key=reset_key(key), input_series=input_series, reset_values=reset_values,
        )
        return PreparedModelReset(state, outputs, carry)


def resolve_model_reset(
    resolution: GraphParameterResolution, components: ComponentRegistry,
) -> ModelResetPlan:
    """Project owner declarations against the resolved occurrences and prototypes."""
    bindings = []
    schedule = resolve_signal_schedule(resolution.graph)
    driven = {port for _, port in schedule.inputs} | {route.target for route in schedule.routes}

    def add_binding(
        scope: tuple[str, ...], name: str, node, owner_class, address: ModelAddress, dtype, shape: tuple[int, ...],
        unit: str, path: tuple[str, ...], aliases: tuple[tuple[str, ...], ...] = (),
        override_port: str | None = None, required: bool = False,
        space: SignalSpace | None = None,
    ) -> None:
        if override_port is not None and ScopedPort((*scope, name), override_port) in driven:
            return
        base = _base(dtype)
        if base is None:
            raise ModelResetError(address.to_text(), "Reset storage needs a real, integer or boolean dtype")
        field = ModelResetField(address, ValueType(
            base=base, shape=shape, dimensions=UNITS[unit].dimensions, space=space,
        ), dtype.name, required=required)
        bindings.append(_ResetBinding(
            field, node.type, node.revision, owner_class, path, aliases, override_port,
        ))

    def project(scope: tuple[str, ...], resolved: GraphParameterResolution) -> None:
        for name, node in resolved.graph.nodes.items():
            if name in resolved.subgraphs:
                project((*scope, name), resolved.subgraphs[name])
                continue
            owner_class = model_owner_class(node, components)
            if owner_class is None or not issubclass(owner_class, GraphNode):
                continue
            owner = owner_class.model_facts
            if owner is None:
                continue

            add = partial(add_binding, scope, name, node, owner_class)
            states = (owner.states or ()) if owner.has_state(node) else ()
            for state in states:
                if state.subtree and state.reset is None:
                    continue
                port, *prototype_path = state.prototype
                sample = _read_path(resolved.node_outputs[name, port], prototype_path)
                if state.subtree and not hasattr(sample, "dtype"):
                    continue
                add(
                    ModelAddress.at_state(scope, name, state.symbol), sample.dtype, sample.shape, state.units,
                    state.fields, state.aliases, required=state.reset is not None and state.reset.required,
                    space=state.space,
                )

            config_paths = {
                key: value for binding in owner_class.config_bindings
                for key, value in binding.projections.items()
            } if owner.trial_parameters else {}
            for parameter in owner.trial_parameters:
                path = _state_path(config_paths[parameter.name])
                if path[0] not in owner.configuration_slots:
                    raise ValueError("Trial parameter must belong to a declared configuration slot")
                dtype = (
                    resolved.node_outputs[name, parameter.dtype_from].dtype if parameter.dtype_from else
                    jnp.result_type(bool if parameter.kind == "boolean" else float)
                )
                address = ModelAddress(
                    composites=scope, element=FieldElement(
                        kind="field", parent=ComponentElement(kind="component", id=name), path=("fields", parameter.name),
                    ),
                )
                add(
                    address, dtype, (), parameter.units, path, override_port=owner.trial_parameter_override_port,
                )

    project((), resolution)
    return ModelResetPlan(tuple(bindings))
