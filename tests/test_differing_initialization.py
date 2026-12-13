"""A Train initialised from another Train's checkpoint whose Model differs: values match by component and schema."""

from copy import deepcopy

import numpy as np
import pytest

from feedbax.contracts.manifest import canonical_manifest_path, load_manifest
from feedbax.contracts.project import Project
from feedbax.planner.project_plan import compile_project
from tests.support.managed_train_fixture import managed_train_project
from tests.support.saved_project import save_project
from tests.support.host import run_rows

_MODULATED = "modulated_gru.ModulatedGRU"


def _project(source="feedbax.GRU", target=_MODULATED, *, hidden_size=4, **inline):
    """`fee` trains a Model whose cell is `source`; `cont` starts from its last checkpoint with a cell `target`."""
    data = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    data["documents"]["model"] = data["documents"].pop("point-mass")
    data["documents"]["model-2"] = deepcopy(data["documents"]["model"]) | {"label": "Model 2"}
    for document, cell_type, size in (("model", source, 4), ("model-2", target, hidden_size)):
        cell = data["documents"][document]["payload"]["interior"]["components"]["cell"]
        cell["type"], cell["fields"]["hidden_size"] = cell_type, size
        if not cell_type.startswith("feedbax."):
            cell["fields"]["input_size"] = 2  # Only Feedbax's own cells take their input width from the wire.
    fee = data["steps"].pop("train")
    fee["base"]["inline"]["trial_documents"]["model"] = {"document": "model"}
    fee["base"]["inline"]["training_config"]["replicates"] = 2
    cont = deepcopy(fee)
    cont["label"] = "Continuation"
    cont["base"]["inline"] |= {"checkpoint_initialization": "initialize_from", "seed": 11, **inline}
    cont["base"]["inline"]["trial_documents"]["model"] = {"document": "model-2"}
    cont["base"]["inline"]["training_config"]["n_batches"] = 1
    cont["inputs"] = {"checkpoint": {"step": "fee", "checkpoint": "last"}}
    data["steps"] = {"fee": fee, "cont": cont}
    return data


def _plan(bundle, data):
    plan = compile_project(Project.model_validate(data), bundle)
    assert not plan.diagnostics, plan.diagnostics
    return {run.key.step: run for run in plan.runs}


@pytest.mark.parametrize(("source", "target", "hidden_size", "detail"), [
    (_MODULATED, "feedbax.GRU", 4, "modulation is in the checkpoint and not in this component."),
    ("feedbax.GRU", _MODULATED, 8, "input_kernel is float32 (12, 2) in the checkpoint and float32 (24, 2) here."),
    ("feedbax.GRU", "modulated_gru.TwinGRU", 4, "input_kernel is in the checkpoint and not in this component."),
], ids=["source value without a target", "shared value of another shape", "same name on an unrelated type"])
def test_a_value_that_cannot_cross_reads_cant_run_on_the_cell(modulated_gru_bundle, source, target, hidden_size, detail):
    problem = _plan(modulated_gru_bundle, _project(source, target, hidden_size=hidden_size))["cont"].admission_problem
    assert problem is not None
    assert (problem.model_address.element.id, problem.detail) == ("cell", detail)


def test_carrying_state_into_a_model_with_added_values_is_refused(modulated_gru_bundle):
    carried = {"source_completed_updates": 2, "state": "preserve", "rng": "carry", "schedule": "continue"}
    runs = _plan(modulated_gru_bundle, _project(checkpoint_initialization=carried))
    assert runs["cont"].admission_problem.path == "/checkpoint_initialization/state"
    reset = carried | {"state": "reset"}
    assert _plan(modulated_gru_bundle, _project(checkpoint_initialization=reset))["cont"].admission_problem is None


def test_each_train_is_identified_by_its_own_model_and_its_source(modulated_gru_bundle):
    original = _plan(modulated_gru_bundle, _project())
    assert original["cont"].admission_problem is None
    edited_source = _project()
    edited_source["documents"]["model"]["payload"]["interior"]["components"]["plant"]["fields"]["mass"] = 2.0
    edited_target = _project()
    edited_target["documents"]["model-2"]["payload"]["interior"]["components"]["plant"]["fields"]["mass"] = 2.0
    after_source, after_target = _plan(modulated_gru_bundle, edited_source), _plan(modulated_gru_bundle, edited_target)
    assert after_source["cont"].request_id != original["cont"].request_id
    assert after_target["fee"].request_id == original["fee"].request_id
    assert after_target["cont"].request_id != original["cont"].request_id


def _saved(store, components, job, index):
    """The run's manifest and each replica's values in the checkpoint it saved `index`th."""
    from feedbax.contracts.method_checkpoint import MethodCheckpointManifest
    from feedbax.host.method_checkpoint import read_method_checkpoint
    from feedbax.persistence.canonical_train import train_attempt_path
    from feedbax.persistence.method_checkpoint import method_checkpoint_pointer
    from feedbax.contracts.manifest import training_run_manifest_id

    manifest = load_manifest(canonical_manifest_path("TrainingRunManifest", training_run_manifest_id(job), root=store.root))
    root = train_attempt_path(store.root, job)
    raw = (root / manifest.checkpoint_custody[index].uri).read_bytes()
    pointer = method_checkpoint_pointer(MethodCheckpointManifest.model_validate_json(raw), raw)
    slot = read_method_checkpoint(root, pointer, components=components, model_store=store).model
    return manifest, slot, [slot.read_replica(k).tensors for k in range(len(slot.replicas))]


def _run(bundle, raw, host, tmp_path, monkeypatch):
    """Train `fee` and `cont` of `raw`; the Store, the reviewed plan and each step's job."""
    from feedbax.jobs import JobService
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.web.services.project_folder import ProjectFolderService

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    host.policy(compute=1)
    folders = ProjectFolderService(tmp_path / "projects", bundle)
    save_project(folders.root / "modulated", Project.model_validate(raw))
    reviewed = folders.read_plan("modulated", revision=None)
    assert not reviewed.plan.diagnostics, reviewed.plan.diagnostics
    runs = {run.key.step: run for run in reviewed.plan.runs}
    assert runs["cont"].admission_problem is None
    rows = run_rows(JobService(host, bundle), folders, reviewed, (runs["fee"].key, runs["cont"].key), name="modulated")
    fee_job, cont_job = (
        next(row["id"] for row in rows if row["request"] == runs[step].request_id) for step in ("fee", "cont")
    )
    return ImmutableArtifactBlobProvider(reviewed.store_path), fee_job, cont_job


# Catches values matched by name alone, added values drawn from a key other than a fresh build's, a replicate bound to
# another replicate's source, an initialisation the Train does not record, and a restore that leaves any missing value
# fresh without being told which (an Evaluate tells it none).
def test_a_modulated_train_starts_from_a_plain_trains_values(modulated_gru_bundle, inline_host, tmp_path, monkeypatch):
    from feedbax.contracts.effective_success import read_effective_request
    from feedbax.contracts.model_input import CheckpointModelSource, InitialModelSource
    from feedbax.host.model_input import reconstruct_model
    from feedbax.persistence.canonical_train import _resolve_trial
    from feedbax.persistence.effective_success import SuccessView
    from feedbax.runtime._graph_key_schedule import model_initialization_key

    bundle = modulated_gru_bundle
    raw = _project()
    raw["steps"]["cont"]["base"]["inline"]["training_config"]["checkpoints"] = [{"at": 0}]
    store, fee_job, cont_job = _run(bundle, raw, inline_host, tmp_path, monkeypatch)
    _, source_slot, sources = _saved(store, bundle.components, fee_job, -1)
    manifest, _, started = _saved(store, bundle.components, cont_job, 0)
    added = next(address for address in started[0] if address.endswith("/modulation"))
    assert started[0].keys() - sources[0].keys() == {added}

    spec = read_effective_request(SuccessView(store).read_attempt(cont_job).receipt, store.get_object).spec
    trial = _resolve_trial(spec.trial_documents.product_documents(), bundle)
    for replica, (source, start) in enumerate(zip(sources, started, strict=True)):
        for address, value in source.items():
            assert np.asarray(start[address]).tobytes() == np.asarray(value).tobytes(), (replica, address)
        fresh = trial.realize(initialization_key=model_initialization_key(spec.seed, str(replica)))
        modulation = fresh.executable.graph.nodes["cell"].modulation
        assert np.asarray(start[added]).tobytes() == np.asarray(modulation).tobytes(), replica
    kernel = added.replace("modulation", "input_kernel")
    assert not np.array_equal(sources[0][kernel], sources[1][kernel])

    assert manifest.provenance.metadata["initialized_fresh"] == [added]

    source_spec = read_effective_request(SuccessView(store).read_attempt(fee_job).receipt, store.get_object).spec
    source_documents = source_spec.trial_documents.product_documents()
    unnamed = reconstruct_model(
        CheckpointModelSource(
            tree=source_slot.tree, encoding=source_slot.encoding,
            initial=InitialModelSource(document=source_documents.model, seed=source_spec.seed),
        ),
        registry=bundle, artifacts=store, template=_resolve_trial(source_documents, bundle).graph,
        variant=trial.graph, variant_seed=spec.seed, slot=source_slot,
    )
    assert isinstance(unnamed, tuple) and "missing authoritative tensor" in unnamed[0].reason


# Catches a frozen loaded value that moves under weight decay and an added value the Train cannot train: rlrmp3 run 9c.
def test_a_train_that_learns_only_the_added_value_keeps_every_loaded_value(
    modulated_gru_bundle, inline_host, tmp_path, monkeypatch,
):
    raw = _project()
    cont = raw["steps"]["cont"]["base"]["inline"]
    cont["training_config"]["n_batches"] = 3
    cont["settings"]["optimizer"] = {
        "type": "adamw", "weight_decay": {"type": "constant_schedule", "value": 0.5},
        "learning_rate": {"type": "constant_schedule", "value": 0.01},
    }
    components = raw["documents"]["model-2"]["payload"]["interior"]["components"]
    components["cell"]["fields"]["trainable"] = ["modulation"]
    components["readout"]["fields"]["trainable"] = False
    store, fee_job, cont_job = _run(modulated_gru_bundle, raw, inline_host, tmp_path, monkeypatch)
    _, _, sources = _saved(store, modulated_gru_bundle.components, fee_job, -1)
    _, _, started = _saved(store, modulated_gru_bundle.components, cont_job, 0)
    manifest, _, trained = _saved(store, modulated_gru_bundle.components, cont_job, -1)
    added = next(address for address in trained[0] if address.endswith("/modulation"))
    for source, start, end in zip(sources, started, trained, strict=True):
        assert all(np.asarray(end[address]).tobytes() == np.asarray(value).tobytes() for address, value in source.items())
        assert not np.array_equal(start[added], end[added])
    assert manifest.provenance.metadata["trained"] == ["cell.modulation"]
    assert manifest.provenance.metadata["initialized_fresh"] == [added]


def _field_path(component, name):
    from feedbax.contracts.model_address import ModelAddress
    from feedbax.contracts.project_sweep import model_field_path

    return model_field_path(ModelAddress.model_validate({
        "composites": [],
        "element": {"kind": "field", "parent": {"kind": "component", "id": component}, "path": ["fields", name]},
    }))


def _trained_values(bundle, plan, step):
    """The request id and the Model values the Train of `step` updates, from the compiled request."""
    from feedbax.compiler.trainability import model_trainability
    from feedbax.contracts.request_identity import decode_request
    from feedbax.persistence.canonical_train import _resolve_trial
    from feedbax.runtime._graph_key_schedule import model_initialization_key

    run = next(run for run in plan.runs if run.key.step == step)
    spec = decode_request(plan.requests[run.request_id], plan.documents.__getitem__).spec
    trial = _resolve_trial(spec.trial_documents.product_documents(), bundle)
    graph = trial.realize(initialization_key=model_initialization_key(spec.seed, "0")).executable.graph
    return run.request_id, model_trainability(graph)[0]


# Catches a patch refused for naming a component field its Model document leaves out, and one accepted but not applied.
def test_a_patch_sets_trainable_on_a_component_whose_document_omits_it(modulated_gru_bundle):
    document = _project()
    components = document["documents"]["model-2"]["payload"]["interior"]["components"]
    assert all("trainable" not in components[name]["fields"] for name in ("cell", "readout"))
    _, open_values = _trained_values(
        modulated_gru_bundle, compile_project(Project.model_validate(document), modulated_gru_bundle), "cont",
    )

    patched = _project()
    patched["steps"]["cont"]["sweep"] = {"axes": {"held": {"values": {"added-only": {"patches": {
        _field_path("cell", "trainable"): {"value": ["modulation"]},
        _field_path("readout", "trainable"): {"value": False},
    }}}}}}
    plan = compile_project(Project.model_validate(patched), modulated_gru_bundle)
    assert not plan.diagnostics, plan.diagnostics
    patched_request, patched_values = _trained_values(modulated_gru_bundle, plan, "cont")
    assert patched_values == ("cell.modulation",) != open_values

    written = _project()
    written_components = written["documents"]["model-2"]["payload"]["interior"]["components"]
    written_components["cell"]["fields"]["trainable"] = ["modulation"]
    written_components["readout"]["fields"]["trainable"] = False
    written_request, written_values = _trained_values(
        modulated_gru_bundle, compile_project(Project.model_validate(written), modulated_gru_bundle), "cont",
    )
    assert (patched_request, patched_values) == (written_request, written_values)
