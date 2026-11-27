from copy import deepcopy

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from feedbax.application.composition import load_application
from feedbax.contracts.loaded_model import ImportedModelSource, encode_imported_model_document
from feedbax.contracts.manifest import OverridePatch
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.model_input import encode_document_input
from feedbax.contracts.project import Project
from feedbax.contracts.rollout import RolloutParameters
from feedbax.contracts.task_document import StoredTaskDocument, TaskDocument
from feedbax.contracts.training import lower_stored_trial_documents
from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from feedbax.host.evaluate_worker import _prepare_initial_rollout, _prepare_model_rollout
from feedbax.host.model_checkpoint import ModelParameterLayout, SemanticModelSlot, SemanticModelWriter
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.planner.project_plan import compile_project
from feedbax.tasks.document import TaskParameters
from tests.support.managed_train_fixture import managed_evaluation_step, managed_stored_train_payload, managed_train_project


def _endpoint(text):
    owner, port = text.split(".")
    if owner in {"inputs", "outputs"}:
        return {"owner": owner, "port": port}
    return {"owner": "component", "component": owner, "port": port}


def _wire(source, target):
    return {"source": _endpoint(source), "target": _endpoint(target)}


def _model(driven):
    result = {"id": "result", "name": "Result", "type": {"shape": [1]}}
    source = {"id": "source", "name": "Source", "type": {"shape": [1]}}
    inside = {
        "kind": "composite", "name": "Adder",
        "ports": {
            "inputs": [source | {"default": {"value": [.25]}}],
            "outputs": [result],
        },
        "interior": {
            "components": {
                "offset": {"kind": "leaf", "name": "Offset", "type": "feedbax.Constant", "fields": {"value": [3.75]}},
                "sum": {"kind": "leaf", "name": "Sum", "type": "feedbax.Sum"},
            },
            "wires": {
                "source": _wire("inputs.source", "sum.a"),
                "offset-feed": _wire("offset.output", "sum.b"),
                "result": _wire("sum.output", "outputs.result"),
            },
        },
    }
    wires = {"result": _wire("adder.result", "outputs.result")}
    if driven:
        wires["source"] = _wire("inputs.source", "adder.source")
    return ModelDocument.model_validate({
        "step_seconds": .01, "ports": {
            "inputs": [source | {"default": {"value": [2.5]}}] if driven else [], "outputs": [result],
        },
        "interior": {"components": {"adder": inside}, "wires": wires},
    })


@pytest.mark.parametrize(("driven", "expected"), [(False, 4.0), (True, 6.25)])
@pytest.mark.parametrize("bits", [32, 64])
def test_model_defaults_feed_an_unwired_composite_port_and_respect_an_existing_driver(driven, expected, bits):
    bundle = load_application().bundle
    task = TaskDocument.model_validate({
        "id": "hold", "variables": [], "signals": [], "epochs": [{"id": "hold", "name": "Hold", "end": {
            "kind": "length", "length": {"kind": "literal", "value": 2, "unit": "st"},
        }}],
    })
    with jax.enable_x64(bits == 64):
        prepared = compile_trial_execution(
            _model(driven), task, bundle.components, bundle.expression_functions, python_tasks=bundle.python_tasks,
        )
        assert isinstance(prepared, PreparedTrialExecution), prepared
        graph = prepared.executable.graph
        key = jax.random.key(0)
        rollout, _, _ = graph.rollout_with_trace({}, graph.init_state(key=key), n_steps=2, key=key, trace=())
        layout = ModelParameterLayout.from_model(prepared.lowered, graph)
    assert not layout.arrays
    assert rollout["Result"].dtype == np.dtype(f"float{bits}")
    np.testing.assert_array_equal(rollout["Result"], [[expected], [expected]])


@pytest.mark.parametrize("train_driven", [True, False], ids=["driven-to-default", "default-to-driven"])
def test_named_model_default_is_admitted_for_train_synthesize_and_evaluate(train_driven):
    raw = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    source = raw["steps"]["train"]["base"]["inline"]["trial_documents"]
    model = raw["documents"][source["model"]["document"]]["payload"]
    task = raw["documents"][source["task"]["document"]]
    check_task = deepcopy(task)
    raw["documents"]["check-task"] = check_task
    model["ports"]["inputs"]["target_pos"]["default"] = {"value": [0.0, 0.0]}
    del (check_task if train_driven else task)["payload"]["signals"]["target_pos"]
    raw["steps"]["fit"] = {
        "kind": "synthesize", "label": "Fit", "base": {"inline": {
            **source, "method": "feedbax.constant_parameters",
        }},
    }
    raw["steps"]["check"] = managed_evaluation_step("train")
    raw["steps"]["switch"] = managed_evaluation_step("train")
    raw["steps"]["switch"]["base"]["inline"]["trial_documents"] = {"task": {"document": "check-task"}}
    plan = compile_project(Project.model_validate(raw))

    assert not plan.diagnostics, plan.diagnostics
    assert {run.kind for run in plan.runs} == {"train", "synthesize", "evaluate"}
    assert not any(run.admission_problem for run in plan.runs)
    ids = {run.key.step: run.request_id for run in plan.runs}
    assert ids["check"] != ids["switch"]


@pytest.mark.parametrize("train_driven", [True, False], ids=["driven-to-default", "default-to-driven"])
def test_saved_model_weights_follow_the_evaluating_tasks_input(train_driven, tmp_path):
    registry = load_application().bundle
    raw = managed_stored_train_payload()["trial_documents"]
    raw["model"]["ports"]["inputs"]["target_pos"]["default"] = {"value": [0.0, 0.0]}
    raw["task"]["epochs"]["move"]["end"]["length"] = "4 st"
    raw["task"]["fixed_steps"] = 4
    documents = lower_stored_trial_documents(raw)
    driven = documents.task
    assert driven is not None
    defaulted = driven.model_copy(update={"signals": tuple(s for s in driven.signals if s.id != "target_pos")})
    raw["task"]["signals"]["target_pos"]["cells"]["move"]["value"] = "[0, 0]"
    explicit_zero = StoredTaskDocument.model_validate(raw["task"]).lower()
    train_task, check_task = (driven, defaulted) if train_driven else (defaulted, driven)
    expected_task = explicit_zero if train_driven else driven
    trials = driven.condition_ids[:1]
    params = RolloutParameters(seed=731, trial_policy="paired", trials=trials)
    store = ImmutableArtifactBlobProvider(tmp_path)

    def compile_task(task):
        paired = compile_trial_execution(
            documents.model, task, registry.components, registry.expression_functions,
            python_tasks=registry.python_tasks, objective=documents.objective,
        )
        assert isinstance(paired, PreparedTrialExecution), paired
        return paired

    def readout(graph):
        return graph.nodes["readout"].layer.weight

    def seeded_weights(graph):
        return eqx.tree_at(readout, graph, jnp.full_like(readout(graph), 0.125))

    def trace(paired, graph):
        plant = graph.nodes["plant"].state_index
        observed = paired.execution.evaluate(
            graph, paired.objective, TaskParameters(), key=jax.random.key(params.seed), trial_ids=trials,
            capture_state=lambda state, _: {"position": state.get(plant).effector.pos},
        )
        return observed.history["position"]

    trained = compile_task(train_task).executable
    writer = SemanticModelWriter.for_graph(trained.resolved.graph, store, registry.components)
    assert writer is not None
    saved = seeded_weights(trained.graph)
    published = writer.publish_to(
        store, (saved,), templates=(trained.graph,), replica_ids=("0",), root_id="learned", root_kind="logical-ref",
    )
    slot = SemanticModelSlot.open_store(store, published.tree, published.encoding, components=registry.components)
    trained_documents = documents.model_copy(update={"task": train_task})
    replacement = OverridePatch(op="replace", path="task", value=check_task.model_dump(mode="json"))
    native = _prepare_model_rollout(
        trained_documents, params.model_copy(update={"variation": (replacement,)}), slot, 1, seed=0, registry=registry,
    )
    loaded = ImportedModelSource(
        kind="imported", model=store.store_object(encode_imported_model_document(documents.model)),
        weights=published.tree, encoding=published.encoding,
    )
    refs = {}
    for role, value in (("subject", loaded), ("task", check_task), ("objective", documents.objective)):
        refs[role], data = encode_document_input(value)
        store.store_object(data)
    imported = _prepare_initial_rollout(refs, params, registry=registry, store=store)

    expected_pair = compile_task(expected_task)
    expected = trace(expected_pair, seeded_weights(expected_pair.executable.graph))
    source = _prepare_model_rollout(trained_documents, params, slot, 1, seed=0, registry=registry)
    assert np.max(np.abs(expected - trace(source.paired, source.graph))) > 1e-6
    names = tuple(value.field for value in source.layout.values)
    assert names
    for replay in (native, imported):
        np.testing.assert_array_equal(readout(replay.graph), readout(saved))
        np.testing.assert_array_equal(trace(replay.paired, replay.graph), expected)
        assert tuple(value.field for value in replay.layout.values) == names
