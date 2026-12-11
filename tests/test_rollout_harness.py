"""Tests for the shared rollout scan harness in ``feedbax.runtime._rollout``.

``Graph._scan_rollout`` and ``iterate_component`` both drive this
harness: step inputs longer than the rollout are truncated, shorter ones are
rejected before the scan, and the history starts from the initial state.
"""

from equinox.nn import State, StateIndex
import jax.numpy as jnp
import jax.random as jr
import pytest

from feedbax.runtime._rollout import scan_rollout, select_step_inputs
from feedbax.runtime.graph import Component, Graph, Wire, init_state_from_component
from feedbax.runtime.iteration import iterate_component


class _Accumulate(Component):
    input_ports = ("x",)
    output_ports = ("y",)

    state_index: StateIndex

    def __init__(self):
        self.state_index = StateIndex(jnp.zeros(2))

    def __call__(self, inputs, state, *, key):
        h = jnp.tanh(state.get(self.state_index) + inputs["x"])
        state = state.set(self.state_index, h)
        return {"y": h}, state


def test_select_step_inputs_rejects_short_leaf_in_mixed_pytree():
    inputs = {
        "exact": jnp.zeros((4, 2)),
        "nested": {"long": jnp.ones((6,)), "short": jnp.arange(3)},
    }

    with pytest.raises(ValueError):
        select_step_inputs(inputs, 4)


class _AddInputs(Component):
    input_ports = ("x", "bias", "carry")
    output_ports = ("y",)

    def __call__(self, inputs, state, *, key):
        return {"y": inputs["x"] + inputs["bias"] + inputs["carry"]}, state


def _make_iterating_graph():
    return Graph(
        nodes={"add": _AddInputs()},
        wires=(Wire("add", "y", "add", "carry", temporality="recurrent"),),
        input_ports=("x", "bias"),
        output_ports=("y",),
        input_bindings={"x": ("add", "x"), "bias": ("add", "bias")},
        output_bindings={"y": ("add", "y")},
    )


def test_graph_rollout_preserves_scalar_broadcast_and_longer_input():
    graph = _make_iterating_graph()

    outputs, _ = graph(
        {"x": jnp.arange(5, dtype=jnp.float32), "bias": jnp.float32(2.0)},
        init_state_from_component(graph),
        key=jr.PRNGKey(0),
        n_steps=3,
        cycle_init={("add", "carry"): jnp.float32(0.0)},
    )

    assert jnp.array_equal(outputs["y"], jnp.array([2.0, 5.0, 9.0]))


def test_graph_rollout_rejects_short_input_before_scan():
    graph = _make_iterating_graph()

    with pytest.raises(ValueError):
        graph(
            {"x": jnp.arange(2, dtype=jnp.float32), "bias": jnp.float32(2.0)},
            init_state_from_component(graph),
            key=jr.PRNGKey(0),
            n_steps=3,
            cycle_init={("add", "carry"): jnp.float32(0.0)},
        )


def test_iterate_component_rejects_short_input_before_scan():
    component = _Accumulate()

    with pytest.raises(ValueError):
        iterate_component(
            component,
            {"x": jnp.zeros((2, 2))},
            init_state_from_component(component),
            n_steps=3,
            key=jr.PRNGKey(0),
        )


def _run(init_step_carry, step_fn, component, init_state, n_steps, **kwargs):
    inputs = {"x": jr.normal(jr.PRNGKey(1), (n_steps, 2))}
    return scan_rollout(
        step_fn,
        init_state,
        inputs,
        jr.split(jr.PRNGKey(2), n_steps),
        n_steps,
        state_view_fn=lambda state, _: component.state_view(state),
        init_step_carry=init_step_carry,
        **kwargs,
    )


def test_scan_rollout_history_prepends_initial_state_view():
    component = _Accumulate()
    init_state = init_state_from_component(component)

    def step_fn(step_input, state, step_carry, step_key, t):
        outputs, new_state = component(step_input, state, key=step_key)
        return outputs, new_state, step_carry

    outputs, final_state, history = _run(None, step_fn, component, init_state, 4)

    assert history.shape == (5, 2)
    assert jnp.array_equal(history[0], jnp.zeros(2))
    assert jnp.array_equal(history[-1], final_state.get(component.state_index))
    assert isinstance(final_state, State)
    assert outputs["y"].shape == (4, 2)


def test_scan_rollout_without_history_returns_none():
    component = _Accumulate()
    init_state = init_state_from_component(component)

    def step_fn(step_input, state, step_carry, step_key, t):
        outputs, new_state = component(step_input, state, key=step_key)
        return outputs, new_state, step_carry

    _, _, aux = _run(None, step_fn, component, init_state, 4, save_history=False)
    assert aux is None
