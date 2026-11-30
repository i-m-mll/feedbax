from copy import deepcopy
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pydantic import BaseModel

from feedbax.application.composition import load_application
from feedbax.compiler.model_document import lower_model_document
from feedbax.compiler.set_fields import lower_trial_sets
from feedbax.contracts.loaded_model import LOADED_MODEL_SCHEMA_ID, ImportedModelSource, encode_imported_model_document
from feedbax.contracts.manifest import OverridePatch
from feedbax.contracts.model_checkpoint import MODEL_TREE_MEDIA_TYPE
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.model_input import encode_document_input
from feedbax.contracts.project import DocumentReference, LoadedModelDocument, Project, RootDocument
from feedbax.contracts.project_resolution import BaseReaders
from feedbax.contracts.project_sweep import TrialSetField
from feedbax.contracts.effective_success import Product
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.request_refs import ContentRef
from feedbax.contracts.request_specs import DocumentTrainingRequestSpec, EvaluationRequestSpec
from feedbax.contracts.rollout import CannotRun, RolloutParameters
from feedbax.contracts.set_document import SET_DOCUMENT_SCHEMA_ID
from feedbax.contracts.task_document import StoredTaskDocument, TaskDocument
from feedbax.contracts.training import lower_stored_trial_documents
from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from feedbax.execution.trial_execution import sample_evaluation_trials
from feedbax.host.evaluate_worker import _prepare_initial_rollout, _prepare_model_rollout, _prepare_stored_rollout
from feedbax.host.model_checkpoint import ModelParameterLayout, SemanticModelSlot, SemanticModelWriter
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.canonical_train import (
    BoundStudioTrainingJobInput, bind_canonical_train, resolve_training_request_binding, train_input_driver,
)
from feedbax.persistence.project_subject import imported_model_reader
from feedbax.planner.project_plan import compile_project
from feedbax.plugins.declarations import DistributionSource, callable_declaration
from feedbax.tasks.document import TaskParameters
from feedbax.training.evaluation_variant import resolve_evaluation_variant
from feedbax.training.methods import TrainingMethodRegistry, TrainingState, training_method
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
                "source": _wire("inputs.source", "sum.in_0"),
                "offset-feed": _wire("offset.output", "sum.in_1"),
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
    params = RolloutParameters(seed=731, trial_policy="paired", trial_set={"kind": "conditions", "ids": trials})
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


class _DriverSettings(BaseModel):
    port: str = "target_pos"


def _init_driver(settings, model, key):
    return TrainingState(model)


@training_method(
    key="test.input_driver", label="Input driver", settings=_DriverSettings, init=_init_driver,
    driven_inputs=lambda settings: (settings.port,),
)
def _drive_input(state, context):
    return state, {}


@pytest.fixture
def driven_port_project():
    methods = TrainingMethodRegistry()
    methods.register_declaration(
        _drive_input, callable_declaration(_drive_input), key="test.input_driver",
        source=DistributionSource("test", "test", "0"),
    )
    registry = replace(load_application().bundle, training_methods=methods)
    raw = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    train = raw["steps"]["train"]["base"]["inline"]
    train.update(method="test.input_driver", settings={})
    documents = train["trial_documents"]
    model = raw["documents"][documents["model"]["document"]]["payload"]
    port = model["ports"]["inputs"]["target_pos"]
    port.update(label="Target position", default={"value": [0.08, 0.03]})
    task = raw["documents"][documents["task"]["document"]]["payload"]
    task["epochs"]["move"]["end"]["length"] = "4 st"
    task["fixed_steps"] = 4
    signal = task["signals"].pop("target_pos")
    return registry, raw, train, task, port, signal


@pytest.mark.parametrize(("failure", "reason"), [
    ("missing", "'absent', which the Model does not have"),
    ("no-default", "'Target position', which needs a default"),
    ("task-signal", "both drive Model input 'Target position'"),
])
def test_input_driver_refusals_appear_on_the_train_method(driven_port_project, failure, reason, tmp_path):
    registry, raw, train, task, port, signal = driven_port_project
    if failure == "missing":
        train["settings"] = {"port": "absent"}
    elif failure == "no-default":
        del port["default"]
    else:
        task["signals"]["target_pos"] = signal
    plan = compile_project(Project.model_validate(raw), training_methods=registry.training_methods)
    (run,) = plan.runs
    assert run.admission_problem.path == "/method" and reason in run.admission_problem.detail
    with pytest.raises(ValueError, match=r"^/method: Input driver"):
        bind_canonical_train(
            run.request_id, plan.requests[run.request_id], plan.documents, ImmutableArtifactBlobProvider(tmp_path),
            registries=registry,
        )


def test_method_driven_input_defaults_overrides_and_native_evaluate(driven_port_project, tmp_path):
    registry, raw, _, task_payload, _, signal = driven_port_project
    raw["steps"]["check"] = managed_evaluation_step("train")
    plan = compile_project(Project.model_validate(raw), training_methods=registry.training_methods)
    assert not plan.diagnostics and not any(run.admission_problem for run in plan.runs), plan.diagnostics
    train = next(run for run in plan.runs if run.key.step == "train")
    store = ImmutableArtifactBlobProvider(tmp_path)
    spec, canonical = bind_canonical_train(
        train.request_id, plan.requests[train.request_id], plan.documents, store, registries=registry,
    )
    launch = BoundStudioTrainingJobInput(
        project_id="driven", request_id=train.request_id, canonical_request=canonical, spec=spec, manifest_root=store.root,
    )
    bound = resolve_training_request_binding(launch, registries=registry)
    driven = bound.trial.realize()
    assert isinstance(driven, PreparedTrialExecution), driven
    assert "target_pos" in driven.executable.graph.input_shapes
    assert "target_pos" not in dict(driven.execution.input_bindings)
    assert spec.trial_documents.task is not None

    def compile_task(task):
        paired = compile_trial_execution(
            spec.trial_documents.model, task, registry.components, registry.expression_functions,
            python_tasks=registry.python_tasks, objective=spec.trial_documents.objective,
        )
        assert isinstance(paired, PreparedTrialExecution), paired
        return paired

    constant = compile_task(spec.trial_documents.task)
    signal["cells"]["move"]["value"] = "[0.4, 0.15]"
    task_payload["signals"]["target_pos"] = signal
    supplied = compile_task(StoredTaskDocument.model_validate(task_payload).lower())
    key = jax.random.key(731)
    trials = spec.trial_documents.task.condition_ids[:1]

    def readout(graph):
        return graph.nodes["readout"].layer.weight

    def weights(paired):
        graph = paired.executable.graph
        learned = jnp.linspace(-0.25, 0.75, readout(graph).size).reshape(readout(graph).shape)
        return eqx.tree_at(readout, graph, learned)

    def rollout(paired, graph, overrides=None):
        plant = graph.nodes["plant"].state_index
        samples, keys = sample_evaluation_trials(paired.execution.task, TaskParameters(), key=key, trial_ids=trials)
        retained, history, observations = paired.execution.execute_batch(
            graph, samples, keys, input_overrides=overrides,
            capture_state=lambda state, _: {"position": state.get(plant).effector.pos},
        )
        assert paired.objective is not None and history is not None
        loss = paired.objective.evaluate(retained, observations, run_key=key, trial_keys=keys).loss
        return history["position"], loss

    trained = weights(driven)
    expected, _ = rollout(constant, weights(constant))
    np.testing.assert_array_equal(rollout(driven, trained)[0], expected)
    override = jnp.broadcast_to(jnp.array([0.4, 0.15]), (1, 4, 2))
    np.testing.assert_array_equal(rollout(driven, trained, {"target_pos": override})[0], rollout(supplied, weights(supplied))[0])
    assert np.linalg.norm(jax.grad(lambda value: rollout(driven, trained, {"target_pos": value})[1])(override)) > 0

    writer = SemanticModelWriter.for_graph(driven.executable.resolved.graph, store, registry.components)
    assert writer is not None
    published = writer.publish_to(
        store, (trained,), templates=(driven.executable.graph,), replica_ids=("0",), root_id="learned", root_kind="logical-ref",
    )
    descriptor = published.tree.descriptor
    product = Product(name="model", content=ContentRef(
        sha256=descriptor.sha256, size=descriptor.size_bytes, media_type=MODEL_TREE_MEDIA_TYPE, tree=True,
    ), descriptor=published.encoding.model_dump(mode="json"))
    params = RolloutParameters(seed=731, trial_set={"kind": "conditions", "ids": trials})
    replay = _prepare_stored_rollout(store, product, spec, params, 1, registry=registry)
    assert "target_pos" not in replay.graph.input_ports
    np.testing.assert_array_equal(readout(replay.graph), readout(trained))
    np.testing.assert_array_equal(rollout(replay.paired, replay.graph)[0], expected)


@pytest.mark.parametrize("source_binding", [
    "method", "train-task", "evaluate-task", "loaded-model-defaulted", "loaded-model-fed",
])
def test_placed_evaluate_uses_its_tasks_binding_of_a_defaulted_input(driven_port_project, source_binding, tmp_path):
    registry, raw, train, train_task, _, signal = driven_port_project
    if source_binding != "method":
        registry = load_application().bundle
        train["method"] = "feedbax.supervised_gradient"
    signal["cells"]["move"]["value"] = "[0.4, 0.15]"
    check_task = deepcopy(train_task)
    check_feeds_input = source_binding in {"evaluate-task", "loaded-model-fed"}
    if source_binding in {"train-task", "loaded-model-defaulted"}:
        train_task["signals"]["target_pos"] = signal
    elif check_feeds_input:
        check_task["signals"]["target_pos"] = signal

    store = ImmutableArtifactBlobProvider(tmp_path)

    def plan_project():
        return compile_project(
            Project.model_validate(raw), training_methods=registry.training_methods,
            readers=BaseReaders(imported_model=imported_model_reader(store.root)),
        )

    source_plan = plan_project()
    (source_run,) = source_plan.runs
    assert source_run.admission_problem is None
    spec = decode_request(source_plan.requests[source_run.request_id], source_plan.documents.__getitem__).spec
    assert isinstance(spec, DocumentTrainingRequestSpec)
    source = spec.trial_documents

    def compile_task(model, task, *, driver=None):
        paired = compile_trial_execution(
            model.with_keyed_root_ports(), task, registry.components, registry.expression_functions,
            python_tasks=registry.python_tasks, objective=source.objective, input_driver=driver,
        )
        assert isinstance(paired, PreparedTrialExecution), paired
        return paired

    def readout(graph):
        return graph.nodes["readout"].layer.weight

    def use_weights(graph, values):
        return eqx.tree_at(readout, graph, values)

    trained = compile_task(source.model, source.task, driver=train_input_driver(spec, registry)).executable
    values = jnp.linspace(-0.25, 0.75, readout(trained.graph).size).reshape(readout(trained.graph).shape)
    writer = SemanticModelWriter.for_graph(trained.resolved.graph, store, registry.components)
    assert writer is not None
    weights = writer.publish_to(
        store, (use_weights(trained.graph, values),), templates=(trained.graph,),
        replica_ids=("0",), root_id="learned", root_kind="logical-ref",
    )

    names = {role: pin["document"] for role, pin in train["trial_documents"].items()}
    raw["documents"]["check-task"] = deepcopy(raw["documents"][names["task"]]) | {"payload": check_task}
    push = {"kind": "intervention", "operation": "add", "operands": {"value": {"kind": "value", "value": "[0.1, 0.2]"}}}
    bank = RootDocument(label="Perturbation", schema=SET_DOCUMENT_SCHEMA_ID, payload={"entries": {
        "push": {"label": "Push", "differences": {"/interior/wires/target/attachments": {"value": {"push": push}}}},
    }})
    raw["documents"]["bank"] = bank
    check = raw["steps"]["check"] = managed_evaluation_step("train")
    placement = {"axis": {"set": "bank"}, "sampling": {"kind": "listed"}}
    check["set_fields"] = {"perturbation": placement}
    loaded_subject = source_binding in {"loaded-model-defaulted", "loaded-model-fed"}
    if loaded_subject:
        archive = ImportedModelSource(
            kind="imported", model=store.store_object(encode_imported_model_document(source.model)),
            weights=weights.tree, encoding=weights.encoding,
        )
        loaded = LoadedModelDocument.from_source(DocumentReference(document=names["model"]), archive)
        raw["documents"]["loaded"] = RootDocument(
            label="Loaded Model", schema=LOADED_MODEL_SCHEMA_ID, payload=loaded.model_dump(mode="json"),
        )
        check["inputs"] = {
            "subject": {"kind": "loaded_model", "source": {"document": "loaded"}},
            "task": {"kind": "task", "source": {"document": "check-task"}},
            "objective": {"kind": "objective", "source": {"document": names["objective"]}},
        }
    else:
        check["base"]["inline"]["trial_documents"] = {"task": {"document": "check-task"}}
    plan = plan_project()
    assert not plan.diagnostics, plan.diagnostics
    (row,) = [row for row in plan.rows if row.key.step == "check"]
    assert not row.problems, row.problems
    run = next(run for run in plan.runs if run.key == row.key)
    assert not run.admission_problem, run.admission_problem
    if source_binding == "loaded-model-defaulted":
        assert run.request_id == "evaluate:e5ede7f1ed114a2b16359da2d361081c5e53954dd48eea033f9bab9bf011acba"
    decoded = decode_request(plan.requests[run.request_id], plan.documents.__getitem__)
    assert isinstance(decoded.spec, EvaluationRequestSpec)
    params = RolloutParameters.model_validate(decoded.spec.params)
    assert any(edit.path == "graph.input_ports" for edit in params.variation)
    if loaded_subject:
        refs = {role: members[0].reference for role, members in decoded.inputs.items()}
        for ref in refs.values():
            store.store_object(plan.documents[ref.sha256])
        replay = _prepare_initial_rollout(refs, params, registry=registry, store=store)
    else:
        descriptor = weights.tree.descriptor
        product = Product(name="model", content=ContentRef(
            sha256=descriptor.sha256, size=descriptor.size_bytes, media_type=MODEL_TREE_MEDIA_TYPE, tree=True,
        ), descriptor=weights.encoding.model_dump(mode="json"))
        replay = _prepare_stored_rollout(store, product, spec, params, 1, registry=registry)

    expected_model, expected_task, _ = lower_trial_sets(
        source.model, StoredTaskDocument.model_validate(check_task).lower(),
        {"perturbation": TrialSetField.model_validate(placement)}, {"bank": bank}.get,
        registry.components, functions=registry.expression_functions,
    )
    expected = compile_task(expected_model, expected_task)

    def trace(paired, graph):
        plant = graph.nodes["plant"].state_index
        observed = paired.execution.evaluate(
            graph, paired.objective, TaskParameters(), key=jax.random.key(params.seed), trial_ids=run.evaluation_trials[:1],
            capture_state=lambda state, _: {"position": state.get(plant).effector.pos},
        )
        return observed.history["position"]

    assert ("target_pos" in replay.graph.input_ports) == check_feeds_input
    np.testing.assert_array_equal(readout(replay.graph), values)
    np.testing.assert_array_equal(
        trace(replay.paired, replay.graph), trace(expected, use_weights(expected.executable.graph, values)),
    )


def test_evaluate_variation_refuses_removing_a_required_public_input():
    registry = load_application().bundle
    documents = lower_stored_trial_documents(managed_stored_train_payload()["trial_documents"])
    source = lower_model_document(documents.model.with_keyed_root_ports(), registry.components).graph
    patch = OverridePatch(path="graph.input_ports", op="replace", value=[])
    with pytest.raises(CannotRun, match="Only generated intervention inputs can change"):
        resolve_evaluation_variant(source, documents.task, (patch,), components=registry.components)
