"""Exercise normal checkpoint publication with constructor and asset-backed owners."""

from __future__ import annotations

import json
from pathlib import Path
from shutil import rmtree
import subprocess
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from feedbax.builtins.training import StandardTrainingSettings, _init_supervised
from feedbax.compiler import GraphDocument, compile_graph
from feedbax.compiler.model_assets import model_asset_refs
from feedbax.compiler.model_document import lower_model_document, model_input_prototypes
from feedbax.contracts.graph import ComponentSpec, GraphSpec
from feedbax.contracts.method_checkpoint import (
    CheckpointLatestPointer,
    MethodCheckpointClock,
    MethodCheckpointIdentity,
    method_checkpoint_extra_path,
)
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.model_checkpoint import MODEL_TREE_GRAPH_PATH
from feedbax.contracts.model_values import model_owner_problem
from feedbax.training.optimizers import OPTIMIZERS
from feedbax.dataset import Dataset, Variable
from feedbax.builtins.mechanics.muscles.thelen_muscle import RigidTendonHillMuscleThelen
from feedbax.persistence.array_container import ArrayContainerReader
from feedbax.persistence.dataset import open_dataset, publish_dataset
from feedbax.runtime.graph import GraphTraceRequest
from feedbax.runtime.raw_state import bind_raw_state
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.method_checkpoint import (
    bind_method_checkpoint_content,
    materialize_checkpoint_content,
    verify_method_checkpoint_content,
)
from feedbax.persistence.checkpoint_errors import CheckpointCustodyError
from feedbax.host.method_checkpoint import (
    read_method_checkpoint,
    write_method_checkpoint,
)
from feedbax.training.method_runtime import stack_replicas
from feedbax.training.methods import TrainingState
from feedbax.host.model_checkpoint import (
    ModelCheckpointError,
    SemanticModelWriter,
)
from tests.support.hang import HANG_SECONDS
from tests.support.application_registry import installed_component_registry


def _publish(root, graph, models, templates, *, extra=(), assets=None, replica_ids=("0",), completed=2, model_store=None):
    writer = SemanticModelWriter.for_graph(graph, assets, installed_component_registry())
    assert writer is not None
    return write_method_checkpoint(
        root,
        run_id="selected-model",
        identity=MethodCheckpointIdentity(
            request_id="train:" + "1" * 64, method_key="external.Adversary",
        ),
        clock=MethodCheckpointClock(completed_updates=completed, segment_start=0, schedule_origin=0, seed=81),
        state=TrainingState(stack_replicas(models), extra),
        model_writer=writer,
        model_templates=templates,
        replica_ids=replica_ids,
        model_store=model_store,
    )


def _open(root, pointer):
    return read_method_checkpoint(root, pointer, components=installed_component_registry())


def test_ten_checkpoints_share_one_graph_and_the_last_transfers_independently(tmp_path):
    registry = installed_component_registry()
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    root = store.root / "checkpoints" / "selected-model"
    graph = GraphSpec(nodes={"linear": ComponentSpec(
        type="feedbax.Linear", params={"input_size": 1, "output_size": 1},
        input_ports=["input"], output_ports=["output"],
    )})
    template = compile_graph(GraphDocument(graph=graph), registry).graph
    writes = []
    for update in range(1, 11):
        model = eqx.tree_at(lambda item: item.nodes["linear"].layer.weight, template, jnp.array([[float(update)]]))
        writes.append(_publish(root, graph, (model,), (template,), completed=update, model_store=store))
    graph_refs = {
        file.object.sha256: file.object for write in writes for file in store.get_tree(write.manifest.model.tree).files
        if file.relative_path == MODEL_TREE_GRAPH_PATH
    }
    (graph_ref,) = graph_refs.values()
    assert list(store.root.rglob(graph_ref.sha256)) == [store.object_path(graph_ref)]

    rmtree(writes[0].manifest_path.parent)
    last = writes[-1].latest_pointer
    portable = ImmutableArtifactBlobProvider(tmp_path / "portable")
    content = bind_method_checkpoint_content(root, last, portable, model_store=store)
    assert not [path for path in (store.root, portable.root) if (path / "retention").exists()], (
        "a checkpoint's publication registers no retention root"
    )
    verify_method_checkpoint_content(portable, last, content)
    with materialize_checkpoint_content(content, portable, owner="test") as materialized:
        restored = _open(materialized, last).model.restore(template)
        np.testing.assert_array_equal(restored.nodes["linear"].layer.weight, [[10.]])


def test_model_document_checkpoints_command_multiplied_by_noise(tmp_path):
    command = {"id": "command", "name": "command", "type": {"base": "real", "shape": [2]}}
    product = {"id": "product", "name": "product", "type": {"base": "real", "shape": [2]}}
    noise_out = {"owner": "component", "component": "noise", "port": "output"}
    multiply_a = {"owner": "component", "component": "multiply", "port": "in_0"}
    multiply_b = {"owner": "component", "component": "multiply", "port": "in_1"}
    multiply_out = {"owner": "component", "component": "multiply", "port": "output"}
    model = ModelDocument.model_validate({
        "step_seconds": 0.01,
        "ports": {"inputs": [command], "outputs": [product]},
        "interior": {
            "components": {
                "multiply": {"kind": "leaf", "name": "Multiply", "type": "feedbax.Multiply"},
                "noise": {
                    "kind": "leaf", "name": "Noise", "type": "feedbax.RandomSample",
                    "fields": {"mean": 0.5, "sd": 0.25, "shape": [2]},
                },
            },
            "wires": {
                "command-to-multiply": {"source": {"owner": "inputs", "port": "command"}, "target": multiply_a},
                "noise-to-multiply": {"source": noise_out, "target": multiply_b},
                "multiply-to-product": {"source": multiply_out, "target": {"owner": "outputs", "port": "product"}},
            },
        },
    })
    registry = installed_component_registry()
    graph = lower_model_document(model, registry).graph
    problem = model_owner_problem(graph, "evaluate", registry)
    assert problem is None, problem

    compiled = compile_graph(
        GraphDocument(graph=graph), registry, input_prototypes=model_input_prototypes(graph, model, {}),
    ).graph
    written = _publish(tmp_path / "noise", graph, (compiled,), (compiled,))
    restored = _open(written.root, written.latest_pointer).model.restore(compiled)

    commands = jnp.asarray([[0., 1.], [-2., 3.], [4., -5.]])
    key = jax.random.key(82)

    def rollout(graph):
        return graph.rollout_with_trace_and_history(
            {"command": commands}, graph.init_state(key=key), key=key, n_steps=3,
            trace=(GraphTraceRequest("port", "noise", node="noise", port="output"),),
        )

    outputs, _, traces, _ = rollout(compiled)
    restored_outputs, _, _, _ = rollout(restored)
    np.testing.assert_array_equal(outputs["product"], commands * traces["noise"])
    np.testing.assert_array_equal(restored_outputs["product"], outputs["product"])


class _AdaptiveState(eqx.Module):
    configuration: bytes = eqx.field(static=True)
    price: jax.Array
    noise: jax.Array
    history: jax.Array


def test_recover_replicated_method_state_and_read_model_without_extra(tmp_path):
    graph = GraphSpec(nodes={
        "linear": ComponentSpec(
            type="feedbax.Linear", params={"input_size": 1, "output_size": 1},
            input_ports=["input"], output_ports=["output"],
        ),
    })
    template = compile_graph(GraphDocument(graph=graph), installed_component_registry()).graph
    extra = _AdaptiveState(
        b"adam", jnp.stack((jnp.asarray(3.5), jnp.asarray(-2.25))),
        jax.random.split(jax.random.key(912), 2),
        jnp.array([[0.25, 0.75], [1.5, 2]], dtype=jnp.bfloat16),
    )
    replicas = tuple(
        eqx.tree_at(lambda model: model.nodes["linear"].layer.weight, template, jnp.asarray([[weight]]))
        for weight in (0.25, -0.75)
    )
    written = _publish(
        tmp_path / "attempt", graph, replicas, (template, template),
        extra=extra, replica_ids=("left", "right"),
    )
    reader = _open(written.root, written.latest_pointer)
    fresh = _AdaptiveState(
        b"adam", jnp.stack((jnp.asarray(0.0), jnp.asarray(0.0))),
        jax.random.split(jax.random.key(0), 2),
        jnp.zeros((2, 2), dtype=jnp.bfloat16),
    )
    recovered = reader.restore_extra(fresh)
    np.testing.assert_array_equal(recovered.price, [3.5, -2.25])
    assert recovered.price.weak_type
    np.testing.assert_array_equal(jax.random.key_data(recovered.noise), jax.random.key_data(extra.noise))
    assert recovered.noise.dtype == extra.noise.dtype
    assert recovered.history.dtype == jnp.bfloat16
    np.testing.assert_array_equal(recovered.history.astype(jnp.float32), [[0.25, 0.75], [1.5, 2]])
    with pytest.raises(CheckpointCustodyError):
        reader.restore_extra(_AdaptiveState(b"sgd", fresh.price, fresh.noise, fresh.history))

    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    full = bind_method_checkpoint_content(written.root, written.latest_pointer, store)
    verify_method_checkpoint_content(store, written.latest_pointer, full)
    with materialize_checkpoint_content(full, store, owner="test") as materialized:
        moved = _open(materialized, written.latest_pointer)
        np.testing.assert_array_equal(moved.restore_extra(fresh).price, recovered.price)

    (written.manifest_path.parent / method_checkpoint_extra_path(written.manifest.extra)).unlink()
    model_only = bind_method_checkpoint_content(
        written.root, written.latest_pointer, store, include_extra=False,
    )
    verify_method_checkpoint_content(store, written.latest_pointer, model_only, include_extra=False)
    with materialize_checkpoint_content(model_only, store, owner="test", include_extra=False) as materialized:
        selected = _open(materialized, written.latest_pointer)
        assert selected.model.replica_ids == ("left", "right")
        left, right = selected.model.restore_all((template, template))
        np.testing.assert_array_equal(left.nodes["linear"].layer.weight, [[0.25]])
        np.testing.assert_array_equal(right.nodes["linear"].layer.weight, [[-0.75]])
        with pytest.raises(CheckpointCustodyError):
            selected.restore_extra(fresh)


def test_stateful_graph_adam_checkpoint_preserves_the_optimizer_abi(tmp_path):
    graph = GraphSpec(nodes={
        "cell": ComponentSpec(
            type="feedbax.GRU",
            input_ports=["input", "hidden"], output_ports=["output", "hidden"],
        ),
    })
    model = compile_graph(GraphDocument(graph=graph), installed_component_registry()).graph

    def optimizer_state(**params):
        settings = StandardTrainingSettings(
            optimizer=OPTIMIZERS["adam"].model.model_validate({"learning_rate": {"type": "constant_schedule", "value": 0.001}, **params}),
        )
        return stack_replicas((_init_supervised(settings, model, jax.random.key(0)).extra,))

    source = optimizer_state()
    written = _publish(tmp_path / "adam", graph, (model,), (model,), extra=source)
    selected = _open(written.root, written.latest_pointer)
    assert eqx.tree_equal(selected.restore_extra(optimizer_state(learning_rate={"type": "constant_schedule", "value": 0.01})), source)
    with pytest.raises(CheckpointCustodyError):
        selected.restore_extra(optimizer_state(b1=0.8))


def _thelen_graph(params):
    ports = RigidTendonHillMuscleThelen.ports
    inputs, outputs = list(ports.inputs), list(ports.outputs)
    return GraphSpec(
        nodes={"muscle": ComponentSpec(
            type="feedbax.RigidTendonHillMuscleThelen",
            params=params,
            input_ports=inputs,
            output_ports=outputs,
        )},
        input_ports=inputs,
        output_ports=outputs,
        input_bindings={name: ("muscle", name) for name in inputs},
        output_bindings={name: ("muscle", name) for name in outputs},
    )


def test_thelen_model_slot_rebuilds_owner_from_restored_source_values(tmp_path, monkeypatch):
    structural = {"n_muscles": 2, "initial_activation": 0.25}
    final_values = {
        "max_isometric_force": 710.0,
        "optimal_muscle_length": 0.24,
        "tendon_slack_length": 0.12,
        "vmax_factor": 7.5,
    }
    graph = _thelen_graph(structural)
    source = compile_graph(
        GraphDocument(graph=_thelen_graph(structural | final_values)), installed_component_registry(),
    ).graph
    template = compile_graph(GraphDocument(graph=graph), installed_component_registry()).graph
    inconsistent = eqx.tree_at(
        lambda model: model.nodes["muscle"].state_index.init,
        source,
        replace_fn=lambda leaf: jnp.full_like(leaf, 0.75),
    )
    rejected_root = tmp_path / "unreconstructible"
    with pytest.raises(ModelCheckpointError):
        _publish(rejected_root, graph, (inconsistent,), (template,))
    assert not (rejected_root / "latest.json").exists()

    written = _publish(tmp_path / "thelen", graph, (source,), (template,))
    selected = _open(written.root, written.latest_pointer).model
    restored = selected.restore(template)
    muscle = restored.nodes["muscle"]
    fresh = RigidTendonHillMuscleThelen(**structural, **final_values)
    assert template.nodes["muscle"].vmax != muscle.vmax
    for field in ("vmax", "pe_den", "ce_0", "ce_1", "ce_2", "ce_4"):
        assert getattr(muscle, field) == getattr(fresh, field)

    inputs = {
        "excitation": jnp.array([0.7, 0.4]),
        "musculotendon_length": jnp.array([0.36, 0.36]),
        "musculotendon_velocity": jnp.array([-0.31, 0.42]),
    }
    key = jax.random.PRNGKey(0)
    expected, _ = source(inputs, source.init_state(key=key), key=key)
    actual, _ = restored(inputs, restored.init_state(key=key), key=key)
    for name in ("force", "activation", "fiber_length", "fiber_velocity"):
        np.testing.assert_array_equal(expected[name], actual[name])

    capture = bind_raw_state(restored, selected.graph)
    step_inputs = {name: jnp.repeat(values[None], 4, axis=0) for name, values in inputs.items()}
    actual, _, _, history = restored.rollout_with_trace_and_history(
        step_inputs, restored.init_state(key=key), key=key, n_steps=4, trace=(),
        capture_state=capture.capture,
    )
    expected, _ = source(step_inputs, source.init_state(key=key), key=key, n_steps=4)
    assert not np.array_equal(actual["force"], template(
        step_inputs, template.init_state(key=key), key=key, n_steps=4,
    )[0]["force"])
    np.testing.assert_allclose(actual["force"], expected["force"], rtol=2e-7)
    variables, coordinates = capture.dataset_fields(
        [history], axes=("checkpoint", "condition", "trial"),
    )
    coordinates["state_time"] = Variable(np.arange(5) * muscle.dt, ("state_time",), units="s")
    coordinates["trial"] = Variable(np.array(["thelen"]), ("trial",))
    dataset = Dataset.from_arrays(variables, coords=coordinates)
    states = ImmutableArtifactBlobProvider(tmp_path / "states")
    ref = publish_dataset(states, dataset)
    reads = []
    read_tensor = ArrayContainerReader.read_tensor

    def selected_tensor(reader, name):
        reads.append(name)
        return read_tensor(reader, name)

    with monkeypatch.context() as patch:
        patch.setattr(ArrayContainerReader, "read_tensor", selected_tensor)
        with open_dataset(
            states.object_path(ref.object_ref), expected_descriptor_sha256=ref.descriptor_sha256,
        ) as opened:
            name = "/v1/model/state/muscle/activation"
            assert set(opened.descriptor.variables) == {name}
            field = opened.descriptor.variables[name]
            assert field.dims == ("checkpoint", "condition", "trial", "state_time", "muscle:muscle")
            assert field.units == "1"
            samples = opened.select(name, labels={"trial": "thelen"})[0, 0]
        assert reads == [name]
    np.testing.assert_array_equal(samples[0], [0.25, 0.25])
    np.testing.assert_allclose(samples[1:], expected["activation"], rtol=2e-7)


def _spatial_step(model):
    key = jax.random.PRNGKey(11)
    outputs, _ = model({"control": jnp.array([0.9])}, model.init_state(key=key), key=key)
    return [np.asarray(leaf).tolist() for leaf in jax.tree.leaves(outputs["effector"])]


@pytest.mark.optional_mjx
@pytest.mark.usefixtures("enable_jax_x64")
def test_asset_backed_model_slot_round_trips_from_checkpoint_closure(tmp_path):
    from tests.support.stateful_mujoco_boundary import _document, spatial

    imported = ImmutableArtifactBlobProvider(tmp_path / "imported")
    graph = _document(spatial(imported)).graph
    model = compile_graph(
        GraphDocument(graph=graph), installed_component_registry(), artifact_provider=imported,
    ).graph
    written = _publish(tmp_path / "checkpoint", graph, (model,), (model,), assets=imported)
    pointer = tmp_path / "selected.json"
    pointer.write_text(written.latest_pointer.model_dump_json())
    expected = _spatial_step(model)
    rmtree(imported.root)
    output = tmp_path / "restored.json"
    subprocess.run(
        [
            sys.executable, "-m", "tests.test_semantic_model_checkpoint",
            str(written.root), str(pointer), str(output),
        ],
        capture_output=True, text=True, timeout=HANG_SECONDS, check=True,
    )
    for actual, reference in zip(json.loads(output.read_bytes()), expected, strict=True):
        np.testing.assert_array_equal(actual, reference)

    authored_path, asset = next(model_asset_refs(graph))
    selected = _open(written.root, written.latest_pointer).model
    physical = selected.provider.object_path(asset)
    exact = physical.read_bytes()
    physical.unlink()
    with pytest.raises(ModelCheckpointError) as missing:
        _open(written.root, written.latest_pointer)
    assert str(missing.value).startswith(authored_path)
    physical.write_bytes(exact[:-1] + b"!")
    with pytest.raises(ModelCheckpointError) as changed:
        _open(written.root, written.latest_pointer)
    assert str(changed.value).startswith(authored_path)
    assert "sha256" in str(changed.value).lower()


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    root, pointer_path, output = map(Path, sys.argv[1:])
    pointer = CheckpointLatestPointer.model_validate_json(pointer_path.read_bytes())
    selected = _open(root, pointer).model
    output.write_text(json.dumps(_spatial_step(selected.restore())))
