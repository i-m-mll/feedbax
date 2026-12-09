"""Trial Set placements affect the producer's trials and never travel in its weights."""

from copy import deepcopy

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from feedbax.application.bundle import new_application_registry_bundle
from feedbax.application.composition import application_python_tasks
from feedbax.component_registry import ComponentRegistry
from feedbax.compiler.checkpoint_fit import Misfit, checkpoint_transfer, checkpoint_projection
from feedbax.compiler.set_fields import lower_trial_sets
from feedbax.contracts.project import Project, RootDocument
from feedbax.contracts.project_storage import apply_document_differences
from feedbax.contracts.project_sweep import TrialSetField
from feedbax.contracts.request_specs import SynthesisRequestSpec
from feedbax.contracts.rollout import RolloutParameters
from feedbax.contracts.set_document import SET_DOCUMENT_SCHEMA_ID, SetDocument
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID, StoredModelDocument
from feedbax.persistence.completion import completion_checkpoint
from feedbax.contracts.training import TrialDocuments, UnplacedTrialDocuments
from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from feedbax.host.evaluate_worker import _prepare_model_rollout
from feedbax.host.method_checkpoint import read_method_checkpoint
from feedbax.host.model_checkpoint import ModelRestoreTarget, SemanticModelSlot, SemanticModelWriter
from feedbax.host.synthesis import PreparedSynthesis, synthesize_model
from feedbax.jobs import JobService
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.planner.project_plan import RunKey
from feedbax.runtime._graph_key_schedule import model_initialization_key
from feedbax.tasks.document import TaskParameters
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.host import job_row, token, wait_until
from tests.test_canonical_evaluate_admission import _save_project
from tests.test_document_train_pair import authored_documents, document_project


@pytest.fixture
def host(inline_host):
    return inline_host


def _curl_bank():
    return RootDocument(label="Forces", schema=SET_DOCUMENT_SCHEMA_ID, payload={"entries": {
        "curl": {"label": "Curl", "differences": {
            "/interior/components/curl": {"value": {
                "kind": "leaf", "label": "Curl", "type": "feedbax.CurlField", "fields": {"active": True},
            }},
            "/interior/wires/curl-feedback": {"value": {
                "source": {"owner": "component", "component": "plant", "port": "effector"},
                "target": {"owner": "component", "component": "curl", "port": "effector"},
            }},
            "/interior/wires/plant-wire/attachments": {"value": {"push": {
                "kind": "intervention", "operation": "add", "operands": {"value": {
                    "kind": "wire", "source": {"owner": "component", "component": "curl", "port": "force"},
                }},
            }}},
        }},
    }})


def _curl_trial_documents():
    authored = authored_documents()
    functions, _, task, objective = authored
    components = ComponentRegistry()
    raw = document_project(authored)
    model = StoredModelDocument.model_validate(raw["documents"]["reach-model"]["payload"]).lower(components)
    placement = TrialSetField.model_validate({"axis": {"set": "bank"}, "sampling": {"kind": "weighted"}})
    placed_model, placed_task, _ = lower_trial_sets(
        model, task, {"bank": placement}, {"bank": _curl_bank()}.get, components, functions=functions,
    )

    def prepare(model, task):
        paired = compile_trial_execution(
            model, task, components, functions, python_tasks=application_python_tasks(),
            objective=objective, input_bindings={"task-input": "target_pos"},
            initialization_key=model_initialization_key(3),
        )
        assert isinstance(paired, PreparedTrialExecution), paired
        return paired.executable

    documents = TrialDocuments(
        model=placed_model, task=placed_task, objective=objective, input_bindings={"task-input": "target_pos"},
        unplaced=UnplacedTrialDocuments(model=model, task=task),
    )
    return components, documents, prepare


def curl_placement():
    components, documents, prepare = _curl_trial_documents()
    product = documents.product_documents()
    return components, documents, prepare(product.model, product.task), prepare(documents.model, documents.task)


def test_curl_placement_publishes_the_ordinary_product_and_can_resume_exactly(tmp_path):
    components, documents, product, placed = curl_placement()
    store = ImmutableArtifactBlobProvider(tmp_path)

    def kernel(model):
        return model.get_node(("wrapper", "controller", "cell")).cell.weight_ih

    def publish(writer, template, root):
        graph = template.graph
        result = eqx.tree_at(kernel, graph, jnp.full_like(kernel(graph), 0.125))
        checkpoint = writer.publish_to(
            store, (result,), templates=(graph,), replica_ids=("0",), root_id=root, root_kind="logical-ref",
        )
        return checkpoint, result

    ordinary_writer = SemanticModelWriter.for_graph(product.resolved.graph, store, components)
    placing_writer = SemanticModelWriter.for_graph(placed.resolved.graph, store, components)
    assert ordinary_writer is not None and placing_writer is not None
    placing_writer = placing_writer.with_product_template(product.resolved.graph, product.graph, components=components)
    ordinary, _ = publish(ordinary_writer, product, "ordinary")
    projected, trained = publish(placing_writer, placed, "placed")
    assert projected == ordinary
    slot = SemanticModelSlot.open_store(store, projected.tree, projected.encoding, components=components)
    resumed = slot.restore(product.graph, target=ModelRestoreTarget(placed.resolved.graph, placed.graph, {}))
    assert eqx.tree_equal(resumed, trained)

    product_cohort = documents.product_documents().task.condition_ids
    evaluated = _prepare_model_rollout(
        documents, RolloutParameters(trial_set={"kind": "conditions", "ids": product_cohort[:1]}, seed=8), slot, 1,
        seed=3, registry=new_application_registry_bundle(),
    )
    assert evaluated.paired.execution.task.condition_ids == product_cohort
    assert "curl" not in evaluated.graph.nodes
    assert jnp.array_equal(kernel(evaluated.graph), kernel(trained))


def test_placement_admission_refuses_a_new_learned_owner_or_a_changed_shared_owner():
    components, _, product, placed = curl_placement()
    product, placed = product.resolved.graph, placed.resolved.graph
    reader = product.subgraphs["wrapper"].subgraphs["controller"].nodes["readout"]
    with_added = placed.model_copy(update={"nodes": placed.nodes | {"new-readout": reader}})
    refusal = checkpoint_projection(with_added, product, components)
    assert isinstance(refusal, Misfit)
    assert refusal.path == ("new-readout",)
    assert "checkpoint value" in refusal.reason

    plant = placed.nodes["plant"]
    changed = plant.model_copy(update={"params": plant.params | {"mass": 3.25}})
    with_changed = placed.model_copy(update={"nodes": placed.nodes | {"plant": changed}})
    refusal = checkpoint_projection(with_changed, product, components)
    assert isinstance(refusal, Misfit)
    assert refusal.path == ("plant",)
    assert "also in the published Model" in refusal.reason


def test_a_consumer_cannot_omit_learned_values_or_the_models_own_curl():
    components, documents, prepare = _curl_trial_documents()
    product = documents.product_documents()
    original = prepare(product.model, product.task).resolved.graph
    wrapper = original.subgraphs["wrapper"]
    controller = wrapper.subgraphs["controller"]
    changed = controller.model_copy(update={"nodes": {name: node for name, node in controller.nodes.items() if name != "cell"}})
    changed = wrapper.model_copy(update={"subgraphs": {"controller": changed}})
    missing_cell = original.model_copy(update={"subgraphs": {"wrapper": changed}})
    refusal = checkpoint_transfer(original, missing_cell, components)
    assert isinstance(refusal, Misfit) and "wrapper.controller.cell is in the checkpoint" in refusal.reason

    raw = document_project(authored_documents())["documents"]["reach-model"]["payload"]
    bank = SetDocument.model_validate(_curl_bank().payload)
    authored = apply_document_differences(STORED_MODEL_DOCUMENT_SCHEMA_ID, raw, bank.entries["curl"].differences)
    with_curl = StoredModelDocument.model_validate(authored).lower(components)
    curl_graph = prepare(with_curl, product.task).resolved.graph
    refusal = checkpoint_transfer(curl_graph, original, components)
    assert isinstance(refusal, Misfit) and "curl is in the checkpoint" in refusal.reason


def test_synthesis_with_curl_publishes_the_same_product_as_unplaced_synthesis(tmp_path):
    _, documents, _ = _curl_trial_documents()
    registry = new_application_registry_bundle()
    store = ImmutableArtifactBlobProvider(tmp_path)

    def publish(trial_documents, root):
        result = synthesize_model(
            SynthesisRequestSpec(
                trial_documents=trial_documents, method="feedbax.constant_parameters", settings={"value": 0.125},
            ), registry=registry, artifacts=store,
        )
        assert isinstance(result, PreparedSynthesis), result
        return result.writer.publish_to(
            store, (result.model,), templates=(result.template,), replica_ids=("0",), root_id=root, root_kind="logical-ref",
        )

    with jax.enable_x64(True):
        ordinary = publish(documents.product_documents(), "ordinary")
        projected = publish(documents, "placed")
    assert projected == ordinary


def _curl_evaluation_project(authored, bank, trial, placement):
    raw = document_project(authored, evaluation=True)
    raw["documents"]["bank"] = bank.model_dump(mode="json", by_alias=True)
    payload = raw["documents"]["task"]["payload"]
    payload["validation_trials"] = {trial: payload["validation_trials"][trial]}
    steps = raw["steps"]
    steps["train"]["set_fields"] = {"training-force": {"axis": {"set": "bank"}, "sampling": {"kind": "weighted"}}}
    steps["own-force"] = deepcopy(steps["baseline"])
    steps["own-force"]["set_fields"] = {"evaluation-force": placement}
    return Project.model_validate(raw)


def test_saved_evaluates_use_their_own_trials_and_the_placing_trains_weights(host, tmp_path):
    registry = new_application_registry_bundle()
    jobs = JobService(host, registry)
    folders = ProjectFolderService(tmp_path / "projects", components=registry.components, functions=registry.expression_functions)
    authored = authored_documents()
    functions, model, task, objective = authored
    bank = _curl_bank()
    trial = task.condition_ids[-1]
    task = task.model_copy(update={"validation_trials": task.validation_trials[-1:]})
    placement = {"axis": {"set": "bank"}, "sampling": {"kind": "listed"}}
    project = _curl_evaluation_project(authored, bank, trial, placement)
    _save_project(folders, "placing-train", project)
    snapshot = folders.read_plan("placing-train", revision=None)
    assert not snapshot.plan.diagnostics, snapshot.plan.diagnostics

    def admit(*steps):
        keys = tuple(RunKey("default", step, "default") for step in steps)
        admitted = jobs.admit_plan(folders, snapshot, run_keys=keys, token=token(steps[0])).items
        assert all(item.disposition == "admitted" for item in admitted), admitted
        return admitted

    def finished(job):
        row = wait_until(lambda: job_row(host, job.job_id, "succeeded") or job_row(host, job.job_id, "failed"))
        assert row["state"] == "succeeded", row["outcome"]
        return row["outcome"]

    (train,) = admit("train")
    evaluations = admit("baseline", "own-force")
    published = completion_checkpoint(snapshot.store_path, finished(train)["completion"]["checkpoint"])
    slot = read_method_checkpoint(
        published.checkpoint_root, published.pointer, components=registry.components,
        model_store=ImmutableArtifactBlobProvider(snapshot.store_path),
    ).model
    assert slot is not None
    bank_model, bank_task, _ = lower_trial_sets(
        model, task, {"evaluation-force": TrialSetField.model_validate(placement)}, {"bank": bank}.get,
        registry.components, functions=functions,
    )

    def compile_case(model, task):
        paired = compile_trial_execution(
            model, task, registry.components, functions, python_tasks=registry.python_tasks,
            objective=objective, input_bindings={"task-input": "target_pos"},
        )
        assert isinstance(paired, PreparedTrialExecution), paired
        return paired

    plain, own_force = compile_case(model, task), compile_case(bank_model, bank_task)
    expected_trials = ((trial,), (f"{trial}--evaluation-force=curl",))
    observed = []
    for job, paired, trial_ids in zip(evaluations, (plain, own_force), expected_trials, strict=True):
        finished(job)
        template = paired.executable
        graph = slot.restore(plain.executable.graph, target=ModelRestoreTarget(template.resolved.graph, template.graph, {}))
        plant_index = graph.nodes["plant"].state_index
        direct = paired.execution.evaluate(
            graph, paired.objective, TaskParameters(), key=jax.random.PRNGKey(731), trial_ids=trial_ids,
            capture_state=lambda state, _: {"velocity": state.get(plant_index).effector.vel},
        )
        assert direct.objective is not None and direct.history is not None
        result = jobs.read_evaluation_result(store=snapshot.store_path, job_id=job.job_id)
        with result.open_states() as states:
            assert tuple(states.data("trial")) == trial_ids
            velocity = states.data("/v1/model/state/plant/effector~1velocity")[0, 0]
            np.testing.assert_allclose(velocity, direct.history["velocity"], rtol=2e-5, atol=1e-7)
            np.testing.assert_allclose(states.data("objective/total").item(), direct.objective.loss, rtol=2e-5)
            observed.append(velocity)
    assert np.max(np.abs(observed[0] - observed[1])) > 1e-4
