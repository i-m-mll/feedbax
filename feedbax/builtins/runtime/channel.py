"""Queue-based modules for modeling distant, possibly noisy connections.

:copyright: Copyright 2023-2024 by MLL <mll@mll.bio>.
:license: Apache 2.0. See LICENSE for details.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any, ClassVar, Generic, Literal, Optional, Tuple, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree as jt
from equinox import Module, field
from equinox.nn import State, StateIndex
from jaxtyping import Array, PRNGKeyArray, PyTree
from pydantic import BaseModel, ConfigDict
from pydantic import Field as ConfigField

import feedbax._vendor.jax_cookbook.tree as jtree
from feedbax.contracts.component_history import Change, History
from feedbax._vendor.jax_cookbook import identity
from feedbax.contracts.component import PortType
from feedbax.contracts.model_values import ModelFacts, StateReset, StateValue
from feedbax.contracts.portable import ComponentOptions, PassedSignal, Ports
from feedbax.runtime.graph import Component, GraphNode, TrialStateProblem
from feedbax.runtime.noise import CompositeNoise, Multiplicative, Normal
from feedbax.runtime.prototypes import (
    array_prototype,
    stored_prototype,
    prototype_params,
    stateful_passthrough_output_prototype,
)

logger = logging.getLogger(__name__)


class ChannelState(Module):
    """State for a delay/noise channel.

    Attributes:
        output: The current output of the channel.
        queue: A tuple of previous inputs to the channel, with most recent last.
        noise: The noise added to the current output, zero when disabled.
            None if the state has no noise slot.
    """

    output: PyTree[Array, "T"]
    queue: Tuple[Optional[PyTree[Array, "T"]], ...]
    noise: Optional[PyTree[Array, "T"]]


StateT = TypeVar("StateT")
T = TypeVar("T")
ModelT = TypeVar("ModelT")


class ChannelSpec(Module, Generic[StateT]):
    """Specifies how to build a feedback channel from a state.

    Attributes:
        where: A function that selects the subtree of feedback states.
        delay: The number of previous inputs to store in the queue.
        noise_func: Optional noise function.
    """

    where: Callable[[StateT], PyTree[Array]]
    delay: int = 0
    noise_func: Optional[Callable[[PRNGKeyArray, Array], Array]] = None


def _noise_model(noise_func: Callable | None) -> str:
    if noise_func is None:
        return "none"
    if (
        type(noise_func) is Normal
        and not isinstance(noise_func.mean, jax.core.Tracer)
        and noise_func.mean == 0.0
    ):
        return "additive_gaussian"
    if (
        type(noise_func) is Multiplicative
        and noise_func.scale_func is identity
        and _noise_model(noise_func.noise_func) == "additive_gaussian"
    ):
        return "signal_dependent_gaussian"
    if type(noise_func) is CompositeNoise:
        if (
            len(noise_func.terms) == 2
            and _noise_model(noise_func.terms[0]) == "signal_dependent_gaussian"
            and _noise_model(noise_func.terms[1]) == "additive_gaussian"
        ):
            return "signal_dependent_plus_additive"
    return "custom"


def _channel_noise_values(channel: Any) -> dict[str, Any]:
    additive_std = 0.0
    signal_dependent_std = 0.0
    noise_func = channel.noise_func
    actual_model = _noise_model(noise_func)
    declared_model = channel.noise_model
    allowed = {
        "none": {"none"},
        "additive_gaussian": {"none", "additive_gaussian"},
        "signal_dependent_gaussian": {"none", "signal_dependent_gaussian"},
        "signal_dependent_plus_additive": {
            "none",
            "signal_dependent_gaussian",
            "additive_gaussian",
            "signal_dependent_plus_additive",
        },
    }
    if actual_model not in allowed.get(declared_model, ()):
        raise ValueError("Channel noise function does not match a portable noise model")
    terms = noise_func.terms if isinstance(noise_func, CompositeNoise) else (noise_func,)
    for term in terms:
        if term is None:
            continue
        if type(term) is Normal:
            additive_std = term.std
        else:
            signal_dependent_std = term.noise_func.std
    if actual_model == "additive_gaussian":
        include_zero = additive_std == 0
    elif actual_model == "signal_dependent_gaussian":
        include_zero = signal_dependent_std == 0
    elif actual_model == "signal_dependent_plus_additive":
        include_zero = (additive_std == 0) | (signal_dependent_std == 0)
    else:
        include_zero = False
    if (
        declared_model != actual_model
        and not isinstance(include_zero, jax.core.Tracer)
        and include_zero
    ):
        raise ValueError("Channel noise model cannot recover the declared zero-strength terms")
    return {
        "noise_model": declared_model,
        "include_zero_noise_terms": include_zero,
        "noise_std": additive_std,
        "additive_noise_std": additive_std,
        "signal_dependent_noise_std": signal_dependent_std,
        "add_noise": bool(channel.add_noise),
        "noise_role": getattr(channel, "noise_role", None),
        "noise_timing": getattr(channel, "noise_timing", None),
    }


def _channel_reset_value(component: SignalChannel, reset: ChannelState):
    leaves = [leaf for leaf in jt.leaves(reset.output) if leaf.size]

    def precision(leaf):
        return (
            jnp.issubdtype(leaf.dtype, jnp.inexact),
            jnp.finfo(leaf.dtype).nmant
            if jnp.issubdtype(leaf.dtype, jnp.inexact)
            else leaf.dtype.itemsize,
        )

    candidates = []
    for leaf in sorted(leaves, key=precision, reverse=True):
        value = leaf.reshape(-1)[0].real
        value = jnp.asarray(
            value, dtype=jnp.result_type(value, jax.dtypes.canonicalize_dtype(float))
        )
        # A finer leaf can land exactly on a coarser dtype's rounding boundary.
        candidates.append(value)
        if not isinstance(value, jax.core.Tracer):
            candidates.extend((jnp.nextafter(value, -jnp.inf), jnp.nextafter(value, jnp.inf)))
    if not candidates:
        candidates.append(_ChannelConfig.model_fields["init_value"].default)
    for candidate in candidates:
        expected = component._initial_state_value(reset.output, init_value=candidate)
        same_reset = eqx.tree_equal(reset, expected, typematch=True)
        if isinstance(same_reset, jax.core.Tracer) or same_reset:
            return candidate
    raise ValueError(
        "Channel reset payload cannot be reconstructed from one scalar init_value, delay, and noise model"
    )


def _extract_channel_params(component: Any, model: Any) -> Any:
    reset = component.state_index.init
    if not isinstance(reset, ChannelState):
        raise ValueError(
            "Channel reset payload was stripped by make_with_state; preserve initial payloads for export"
        )
    values = {
        "delay": component.delay,
        **_channel_noise_values(component),
        "init_value": _channel_reset_value(component, reset),
        **(
            prototype_params(reset.output)
            if hasattr(reset.output, "shape")
            else {"input_shape": None, "input_dtype": None}
        ),
    }
    return {name: values[name] for name in type(model).model_fields}


def _noise_params(params: Mapping[str, Any]) -> dict[str, Any]:
    noncanonical = sorted(
        set(params)
        & {
            "noise",
            "std",
            "additive_std",
            "signal_dependent_std",
        }
    )
    if noncanonical:
        raise ValueError(
            "Use canonical Channel noise parameters noise_model, noise_std, "
            "additive_noise_std, and signal_dependent_noise_std; unsupported: "
            + ", ".join(noncanonical)
        )
    model = str(params.get("noise_model", "additive_gaussian"))
    noise_std = params.get("noise_std", 0.0)
    additive_std = params.get("additive_noise_std", noise_std)
    if model == "additive_gaussian" and noise_std not in (None, 0, 0.0):
        additive_std = noise_std
    signal_dependent_std = params.get("signal_dependent_noise_std", 0.0)
    add_noise_default = model != "none"
    add_noise = bool(params.get("add_noise", add_noise_default))
    return {
        "model": model,
        "add_noise": add_noise,
        "additive_std": float(additive_std or 0.0),
        "include_zero_terms": bool(params.get("include_zero_noise_terms", False)),
        "signal_dependent_std": float(signal_dependent_std or 0.0),
        "role": params.get("noise_role"),
        "timing": params.get("noise_timing"),
    }


def _build_noise_func(noise: Mapping[str, Any]):
    model = str(noise["model"])
    additive_std = float(noise["additive_std"])
    signal_dependent_std = float(noise["signal_dependent_std"])
    supported = {
        "none",
        "additive_gaussian",
        "signal_dependent_gaussian",
        "signal_dependent_plus_additive",
    }
    if model not in supported:
        raise ValueError(
            f"Unsupported Channel noise_model {model!r}; expected one of "
            "'none', 'additive_gaussian', 'signal_dependent_gaussian', or "
            "'signal_dependent_plus_additive'"
        )
    if model == "none":
        return None
    include_zero = noise["include_zero_terms"]
    if model == "additive_gaussian":
        return Normal(std=additive_std) if additive_std or include_zero else None
    if model == "signal_dependent_gaussian":
        return (
            Multiplicative(Normal(std=signal_dependent_std))
            if signal_dependent_std or include_zero
            else None
        )
    if model == "signal_dependent_plus_additive":
        signal = (
            Multiplicative(Normal(std=signal_dependent_std))
            if signal_dependent_std or include_zero
            else None
        )
        additive = Normal(std=additive_std) if additive_std or include_zero else None
        if signal is not None and additive is not None:
            return signal + additive
        return signal if signal is not None else additive
    raise AssertionError(f"Unhandled Channel noise_model {model!r}")


def _build_channel(params: Mapping[str, Any], *, runtime_type: type[Channel]) -> Channel:
    delay = int(params.get("delay", 0))
    noise = _noise_params(params)
    noise_func = _build_noise_func(noise)
    input_proto = params.get("resolved_input_proto")
    if input_proto is None:
        input_proto = array_prototype(params)
    return runtime_type(
        delay=delay,
        noise_func=noise_func,
        add_noise=bool(noise["add_noise"]),
        input_proto=stored_prototype(input_proto),
        init_value=params.get("init_value", 0.0),
        noise_model=str(noise["model"]),
        noise_role=None if noise["role"] is None else str(noise["role"]),
        noise_timing=None if noise["timing"] is None else str(noise["timing"]),
    )


class _ChannelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    init_value: float = ConfigField(default=0.0)
    delay: int = ConfigField(default=5, ge=0)
    noise_model: Literal[
        "none", "additive_gaussian", "signal_dependent_gaussian", "signal_dependent_plus_additive"
    ] = ConfigField(default="additive_gaussian")
    noise_std: float = ConfigField(default=0.01, ge=0)
    additive_noise_std: float = ConfigField(default=0.0, ge=0)
    signal_dependent_noise_std: float = ConfigField(default=0.0, ge=0)
    include_zero_noise_terms: bool = ConfigField(default=False)
    add_noise: bool = ConfigField(default=True)
    noise_role: str | None = ConfigField(default=None)
    noise_timing: str | None = ConfigField(default=None)
    input_shape: Any = ConfigField(default=None, json_schema_extra={"feedbax": {"type": "array"}})
    input_dtype: str | None = ConfigField(default=None)


_DEFAULT_CHANNEL_NOISE = object()


class SignalChannel(GraphNode):
    """A noisy delay line."""

    ports: ClassVar[Ports] = Ports(
        inputs={"input": PortType(label="Input", dtype="any")},
        outputs={"output": PortType(label="Output", dtype="any")},
        output_leaves={("output",): PassedSignal(("input",), "type")},
    )

    input_ports: ClassVar = tuple(ports.inputs)
    output_ports: ClassVar = tuple(ports.outputs)

    delay: int
    noise_func: Optional[Callable[[PRNGKeyArray, Array], Array]]
    add_noise: bool
    input_proto: PyTree[Array]
    init_value: float
    noise_model: str = field(default="additive_gaussian", static=True)
    noise_role: Optional[str] = field(default=None, static=True)
    noise_timing: Optional[str] = field(default=None, static=True)
    state_index: StateIndex

    def __init__(
        self,
        delay: int = _ChannelConfig.model_fields["delay"].default,
        noise_func: Optional[Callable[[PRNGKeyArray, Array], Array]] = _DEFAULT_CHANNEL_NOISE,
        add_noise: bool = _ChannelConfig.model_fields["add_noise"].default,
        input_proto: Optional[PyTree[Array]] = None,
        init_value: float = _ChannelConfig.model_fields["init_value"].default,
        noise_model: str | None = None,
        noise_role: Optional[str] = _ChannelConfig.model_fields["noise_role"].default,
        noise_timing: Optional[str] = _ChannelConfig.model_fields["noise_timing"].default,
    ):
        if noise_func is _DEFAULT_CHANNEL_NOISE:
            defaults = _ChannelConfig().model_dump(mode="python")
            if noise_model is not None:
                defaults["noise_model"] = noise_model
            noise_func = _build_noise_func(_noise_params(defaults))
        if not isinstance(delay, int):
            raise ValueError("Delay must be an integer")
        self.delay = delay
        self.noise_func = noise_func
        self.add_noise = add_noise
        if input_proto is None:
            input_proto = jnp.zeros(1)
        self.input_proto = input_proto
        self.init_value = init_value
        self.noise_model = noise_model if noise_model is not None else _noise_model(noise_func)
        self.noise_role = noise_role
        self.noise_timing = noise_timing

        initial_state = self._initial_state_value(input_proto, init_value=init_value)
        self.state_index = StateIndex(initial_state)

    def _initial_state_value(self, input_proto: PyTree[Array], *, init_value) -> ChannelState:
        input_init = jt.map(lambda x: jnp.full_like(x, init_value), input_proto)
        noise_init = jt.map(jnp.zeros_like, input_init) if self.noise_func is not None else None
        return self._state_with_history(input_init, noise_init)

    def _state_with_history(self, value: PyTree, noise: PyTree | None) -> ChannelState:
        return ChannelState(output=value, queue=self.delay * (value,), noise=noise)

    def fill_history(self, state: State, value: PyTree) -> State:
        """Use one sample for the channel output and every slot of its history."""
        return state.set(
            self.state_index, self._state_with_history(value, state.get(self.state_index).noise)
        )

    def __call__(
        self,
        inputs: dict[str, PyTree],
        state: State,
        *,
        key: PRNGKeyArray,
    ) -> tuple[dict[str, PyTree], State]:
        channel_state: ChannelState = state.get(self.state_index)
        input_value = inputs["input"]

        if self.delay > 0:
            output = channel_state.queue[0]
            new_queue = channel_state.queue[1:] + (input_value,)
        else:
            output = input_value
            new_queue = channel_state.queue

        if self.add_noise and self.noise_func is not None:
            noise = jt.map(
                self.noise_func,
                jtree.random_split_like_tree(key, output),
                output,
            )
            output = jt.map(lambda x, y: x + y, output, noise)
        else:
            noise = jt.map(jnp.zeros_like, channel_state.noise)

        new_state = ChannelState(
            output=output,
            queue=new_queue,
            # Older disabled carries have no slot to record a sample.
            noise=noise if channel_state.noise is not None else None,
        )
        state = state.set(self.state_index, new_state)
        return {"output": output}, state

    def change_input(self, input_proto: PyTree[Array]) -> "Channel":
        """Return a similar Channel with a changed input structure."""
        return type(self)(
            delay=self.delay,
            noise_func=self.noise_func,
            add_noise=self.add_noise,
            input_proto=input_proto,
            init_value=self.init_value,
            noise_model=self.noise_model,
            noise_role=self.noise_role,
            noise_timing=self.noise_timing,
        )


class Channel(SignalChannel, Component):
    """Delay a signal by a fixed number of steps, optionally adding noise."""

    component_history = History(Change(2, identity=True))
    model_facts = ModelFacts(states=(
        StateValue("output", ("output",), "1", "unit", ("output",), reset=StateReset(), subtree=True),
        StateValue("queue", ("queue",), "1", "unit", ("output",), subtree=True),
        StateValue("noise", ("noise",), "1", "unit", ("output",), subtree=True),
    ))
    ports: ClassVar = SignalChannel.ports

    config: ClassVar[type[BaseModel]] = _ChannelConfig

    component_options: ClassVar[ComponentOptions] = ComponentOptions(
        reset_outputs=("output",),
        output_prototype_fn=stateful_passthrough_output_prototype,
        build_output_prototypes={"resolved_input_proto": "output"},
    )

    @classmethod
    def from_config(cls, config, **context):
        return _build_channel({**config.model_dump(mode="python"), **context}, runtime_type=cls)

    def configuration_values(self):
        return _extract_channel_params(self, self.config.model_construct())

    def change_input(self, input_proto: PyTree[Array]) -> "Channel":
        return type(self).from_config(self.configuration(), resolved_input_proto=input_proto)

    def finalize_trial_state(
        self, state: State, explicit: frozenset[tuple[str, ...]],
    ) -> tuple[State, tuple[TrialStateProblem, ...]]:
        if ("output",) in explicit:
            state = self.fill_history(state, state.get(self.state_index).output)
        return state, ()


def toggle_channel_noise(tree: ModelT, enabled: Optional[bool] = None) -> ModelT:
    """Set the noise flag on every Channel in a PyTree, or invert each flag.

    The returned tree can use the same carry as the original.
    """

    def replace_channel(leaf):
        if not isinstance(leaf, SignalChannel):
            return leaf
        add_noise = not leaf.add_noise if enabled is None else enabled
        return eqx.tree_at(lambda channel: channel.add_noise, leaf, replace=add_noise)

    return jt.map(replace_channel, tree, is_leaf=lambda leaf: isinstance(leaf, SignalChannel))
