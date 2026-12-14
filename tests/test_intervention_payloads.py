import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from feedbax.compiler import GraphCompilationError, GraphDocument, compile_graph
from feedbax.contracts.graph import ComponentSpec, GraphSpec
from feedbax.builtins.runtime.signal_transforms import (
    ConstantInput,
    ConstantInputParams,
    NetworkClamp,
    NetworkConstantInput,
    NetworkValueParams,
)
from feedbax.runtime.graph import init_state_from_component
from tests.support.iteration import run_component
from tests.support.application_registry import installed_component_registry


_INPUT = jnp.array([2.0, 3.0], dtype=jnp.float32)
_INPUT_PORT = {"input": ("intervention", "input")}
_OUTPUT_PORT = {"output": ("intervention", "output")}


@pytest.fixture(scope="module")
def registry():
    return installed_component_registry()


def _compile(registry, spec, signal=_INPUT):
    document = GraphDocument(graph=spec)
    document = GraphDocument.model_validate_json(document.model_dump_json())
    return compile_graph(document, registry, input_prototypes={("intervention", "input"): signal})


def _assert_rollout(graph, expected, signal=_INPUT):
    outputs, _, _ = run_component(
        graph,
        {"input": jnp.stack((signal, signal))},
        init_state_from_component(graph),
        n_steps=2,
        key=jr.key(0),
        state_filter=False,
    )
    assert outputs["output"].tolist() == [expected, expected]


def _authored_spec(component_type, params):
    return GraphSpec(
        nodes={
            "intervention": ComponentSpec(
                type=f"feedbax.{component_type}",
                params=params,
                input_ports=["input"],
                output_ports=["output"],
            )
        },
        input_ports=["input"],
        output_ports=["output"],
        input_bindings=_INPUT_PORT,
        output_bindings=_OUTPUT_PORT,
    )


@pytest.mark.parametrize(
    ("component_type", "field", "values", "expected"),
    [
        ("NetworkClamp", "unit_spec", [8.0, None], [8.0, 3.0]),
        ("NetworkConstantInput", "unit_spec", [5.0, None], [12.0, 3.0]),
        ("ConstantInput", "arrays", [5.0, 7.0], [12.0, 17.0]),
    ],
    ids=["clamp", "selected-addition", "dense-addition"],
)
def test_authored_intervention_payload_rolls_out(registry, component_type, field, values, expected):
    params = {field: values, "active": True}
    if component_type != "NetworkClamp":
        params["scale"] = 2.0
    authored = _compile(registry, _authored_spec(component_type, params))
    _assert_rollout(authored.graph, expected)

    disabled = _compile(registry, _authored_spec(component_type, {**params, "active": False}))
    _assert_rollout(disabled.graph, [2.0, 3.0])


def test_intervention_payload_must_fit_the_signal(registry):
    spec = _authored_spec("NetworkClamp", {"active": True, "unit_spec": [1.0, None, 3.0]})
    with pytest.raises(GraphCompilationError, match="unit_spec.*(shape|length|width)"):
        _compile(registry, spec)


def test_intervention_payload_preserves_state_dtype_and_precision(registry):
    with jax.enable_x64(True):
        signal = jnp.array([2.0, 3.0], dtype=jnp.float64)
        value = 8.00000001
        authored = _authored_spec(
            "NetworkClamp",
            {"active": True, "unit_spec": [value, None], "payload_dtype": "float64"},
        )
        rebuilt = _compile(registry, authored, signal).graph
        _assert_rollout(rebuilt, [value, 3.0], signal)
        state = init_state_from_component(rebuilt).get(rebuilt.nodes["intervention"].params_index)
        assert state.unit_spec.dtype == jnp.float64

    with jax.enable_x64(False), pytest.raises(GraphCompilationError, match="float64"):
        _compile(registry, authored)


@pytest.mark.parametrize(
    ("component_cls", "params_cls", "field"),
    [
        (NetworkClamp, NetworkValueParams, "unit_spec"),
        (NetworkConstantInput, NetworkValueParams, "unit_spec"),
        (ConstantInput, ConstantInputParams, "arrays"),
    ],
)
def test_runtime_vector_constraints_remain_on_traced_construction(component_cls, params_cls, field):
    @eqx.filter_jit
    def construct(payload):
        component = component_cls(params_cls(active=True, **{field: payload}))
        return getattr(component.params_index.init, field)

    vector = jnp.array([1.0, 2.0])
    assert jnp.array_equal(construct(vector), vector)
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match="nonfinite"):
        construct(vector.at[0].set(jnp.inf))


def test_missing_runtime_vector_rejects_traced_activation():
    @eqx.filter_jit
    def construct(active):
        return NetworkClamp(NetworkValueParams(active=active)).params_index.init.active

    assert not construct(jnp.array(False))
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match="unit_spec is required"):
        construct(jnp.array(True))
