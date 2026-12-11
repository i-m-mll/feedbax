import equinox as eqx
import jax.numpy as jnp
from equinox.nn import StateIndex

from feedbax.runtime.graph import Component, Graph


class _NodeState(eqx.Module):
    hidden: jnp.ndarray
    output: jnp.ndarray


class _Params(eqx.Module):
    static_gain: jnp.ndarray | None
    dynamic_gain: jnp.ndarray


class _InterventionNode(Component):
    input_ports = ("input", "params_override")
    output_ports = ("output",)

    state_index: StateIndex
    params_index: StateIndex
    hidden: jnp.ndarray
    readout: jnp.ndarray

    def __init__(self):
        self.state_index = StateIndex(
            _NodeState(
                hidden=jnp.zeros((2,), dtype=jnp.float32),
                output=jnp.zeros((2,), dtype=jnp.float32),
            )
        )
        self.params_index = StateIndex(
            _Params(
                static_gain=jnp.asarray(1.0, dtype=jnp.float32),
                dynamic_gain=jnp.asarray(0.0, dtype=jnp.float32),
            )
        )
        self.hidden = jnp.asarray([1.0], dtype=jnp.float32)
        self.readout = jnp.asarray([2.0], dtype=jnp.float32)

    def __call__(self, inputs, state, *, key):
        return {"output": inputs["input"]}, state

def _graph() -> Graph:
    return Graph(
        nodes={"net": _InterventionNode()},
        wires=(),
        input_ports=("input", "gain"),
        output_ports=("output",),
        input_bindings={
            "input": ("net", "input"),
            "gain": ("net", "params_override"),
        },
        output_bindings={"output": ("net", "output")},
    )


def test_graph_get_node_attrs_returns_public_named_node_params() -> None:
    graph = _graph()

    hidden, readout = graph.get_node_attrs("net", "hidden", "readout")

    assert jnp.array_equal(hidden, jnp.asarray([1.0], dtype=jnp.float32))
    assert jnp.array_equal(readout, jnp.asarray([2.0], dtype=jnp.float32))
