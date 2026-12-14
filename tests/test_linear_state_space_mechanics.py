from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import pytest

from feedbax.contracts.project_storage import write_project_file
from feedbax.runtime.graph import Graph, init_state_from_component
from feedbax.builtins.mechanics.linear_state_space import LinearStateSpace
from feedbax.contracts.graph import ComponentSpec, GraphSpec
from feedbax.contracts.migrations import UnsupportedComponentMigration
from feedbax.contracts.project import RootDocument
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID
from feedbax.compiler.serialization import graph_to_spec
from tests.support.application_registry import application_regions, application_registries, installed_component_registry
from tests.support.graph_compiler_test_support import spec_to_graph


def test_linear_state_space_steps_without_epsilon() -> None:
    component = LinearStateSpace(
        A=jnp.array([[0.0, 1.0], [0.0, 0.0]]),
        B=jnp.array([[0.0], [1.0]]),
        dt=0.5,
        initial_state=jnp.array([1.0, 2.0]),
    )
    state = init_state_from_component(component)

    outputs, state = component({"force": jnp.array([3.0])}, state, key=jax.random.PRNGKey(0))

    expected = jnp.array([2.375, 3.5])
    assert jnp.allclose(outputs["state"], expected)
    assert jnp.allclose(state.get(component.state_index).vector, expected)


def test_linear_state_space_uses_basis_b_w_injection() -> None:
    component = LinearStateSpace(
        A=jnp.asarray([[0, 1, 0], [0, 0, 0], [0, 0, 0]]),
        B=jnp.zeros((3, 1)),
        B_w=jnp.array([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]]),
        dt=0.5,
        initial_state=jnp.zeros(3),
    )
    state = init_state_from_component(component)

    outputs, _ = component(
        {"force": jnp.array([0.0]), "epsilon": jnp.array([3.0, 4.0])},
        state,
        key=jax.random.PRNGKey(0),
    )

    assert jnp.allclose(outputs["state"], jnp.array([2.5, 4.0, 0.0]))


def test_linear_state_space_projects_effector_slices() -> None:
    component = LinearStateSpace(
        A=jnp.zeros((5, 5)),
        B=jnp.zeros((5, 2)),
        initial_state=jnp.array([9.0, 1.0, 2.0, 3.0, 4.0]),
        pos_slice=(1, 3),
        vel_slice=(3, 5),
    )
    state = init_state_from_component(component)

    outputs, _ = component({"force": jnp.array([5.0, 6.0])}, state, key=jax.random.PRNGKey(0))

    assert jnp.allclose(outputs["effector"].pos, jnp.array([1.0, 2.0]))
    assert jnp.allclose(outputs["effector"].vel, jnp.array([3.0, 4.0]))
    assert jnp.allclose(outputs["effector"].force, jnp.array([5.0, 6.0]))


def test_linear_state_space_graph_spec_round_trips() -> None:
    spec = GraphSpec(
        nodes={
            "mechanics": ComponentSpec(
                type="feedbax.LinearStateSpace",
                revision=3,
                params={
                    "A": [[0.0, 1.0], [0.0, 0.0]],
                    "B": [[0.0], [1.0]],
                    "B_w": [[1.0], [0.5]],
                    "dt": 0.25,
                    "discretization": "euler",
                    "initial_state": [1.0, 2.0],
                    "pos_slice": [0, 1],
                    "vel_slice": [1, 2],
                },
                input_ports=["force", "epsilon"],
                output_ports=["effector", "state"],
            )
        },
        input_ports=["force", "epsilon"],
        output_ports=["state"],
        input_bindings={
            "force": ("mechanics", "force"),
            "epsilon": ("mechanics", "epsilon"),
        },
        output_bindings={"state": ("mechanics", "state")},
    )

    graph = spec_to_graph(spec, installed_component_registry())
    assert isinstance(graph.nodes["mechanics"], LinearStateSpace)

    state = init_state_from_component(graph)
    outputs, _ = graph(
        {"force": jnp.array([3.0]), "epsilon": jnp.array([4.0])},
        state,
        key=jax.random.PRNGKey(0),
    )
    assert jnp.allclose(outputs["state"], jnp.array([2.5, 3.25]))

    restored = graph_to_spec(
        Graph(
            nodes={"mechanics": graph.nodes["mechanics"]},
            input_ports=("force", "epsilon"),
            output_ports=("state",),
            input_bindings={
                "force": ("mechanics", "force"),
                "epsilon": ("mechanics", "epsilon"),
            },
            output_bindings={"state": ("mechanics", "state")},
        ), application_registries().components)

    assert restored.nodes["mechanics"].type == "feedbax.LinearStateSpace"
    assert restored.nodes["mechanics"].params["A"] == [[0.0, 1.0], [0.0, 0.0]]
    assert restored.nodes["mechanics"].params["discretization"] == "euler"
    assert restored.nodes["mechanics"].params["pos_slice"] == [0, 1]


@pytest.mark.parametrize("revision", [1, 2])
def test_older_revision_is_refused(revision):
    with pytest.raises(UnsupportedComponentMigration, match=f"written at revision {revision}; its current revision is 3"):
        installed_component_registry().resolve_component_spec("feedbax.LinearStateSpace", {}, revision=revision)


@pytest.mark.parametrize("method", ["exact", "euler"])
def test_saved_model_stores_only_the_euler_override(method):
    document = RootDocument(schema=STORED_MODEL_DOCUMENT_SCHEMA_ID, label="Plant", payload={
        "step_seconds": "10 ms",
        "ports": {},
        "interior": {"components": {"plant": {
            "kind": "leaf", "label": "Plant", "type": "feedbax.LinearStateSpace",
            "revision": 3,
            "fields": {"discretization": method},
        }}},
    })
    saved = json.loads(write_project_file(document, registries=application_regions()))
    fields = saved["payload"]["interior"]["components"]["plant"].get("fields", {})
    if method == "exact":
        assert "discretization" not in fields
    else:
        assert fields["discretization"] == "euler"
