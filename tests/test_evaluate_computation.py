"""Observable computation and driver evidence for managed rollout scoring."""

from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import logging
import sys
from time import time_ns

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from feedbax._frozen_json import thaw_json
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.code_validity import ComputationUnavailable
from feedbax.contracts.computation_validity import ComputationDifferent, ComputationEqual, EvaluatePrefix
from feedbax.contracts.expression_values import CallValue, LiteralValue
from feedbax.contracts.live_evaluate import (
    EVALUATE_DRIVER, REPLICATE, TRIAL, ScoredEvaluationPoint, block_slot, reduction_slot, require_evaluation_coverage,
)
from feedbax.contracts.model_input import InitialModelSource, encode_document_input
from feedbax.contracts.project import Project
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.rollout import STATES_SCHEMA, ResolvedRolloutMember, RolloutParameters
from feedbax.dataset import Dataset, Variable
from feedbax.host.source_roster import SourceRoster
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import publish_dataset
from feedbax.execution.trial_execution import TrialExecution
from feedbax.host import progress
from feedbax.host.delivery import Delivery, delivering
from feedbax.host.evaluate_computation import EvaluationComputation, RolloutExecutables, lowered_program
from feedbax.mapped_call import DoesNotFit, Ran, prepare as prepare_call
from feedbax.host import evaluate_worker
from feedbax.host.evaluate_worker import _prepare_initial_rollout, _record_rollouts, _rollouts, _scored_product
from feedbax.persistence.evidence import trace_files
from feedbax.validity.admission import observe_files, observe_notice
from feedbax.planner.project_plan import compile_project
from feedbax.validity.computation import _walk_operations, compare_computation
from feedbax.validity.recording import WorkerRecorder, numerical_work, record_computation
from feedbax.validity.source import source_catalog
from tests.support.trial_replay import trial_rows
from tests.support.document_train_pair import authored_documents
from tests.support.trial_set_fields import conditioned_project
from tests.support.saved_project import save_project
from tests.support.application_registry import application_registries

from functools import partial
from feedbax.contracts.outputs import EVALUATE_STATES

_KEPT = partial(EVALUATE_STATES.kept, keep=None, marked={})
"""What an Evaluate that marks nothing keeps."""


def test_evaluate_driver_transcript():
    """The driver's identity is the order and naming of the calls it makes for a checkpoint's replicates and trials."""
    from feedbax.contracts.live_evaluate import REPLICATE, TRIAL, block_slot, reduction_slot
    from feedbax.mapped_call import Along, MappedCall, Reduction, prepare

    cases = (
        (None, 1, 5, {TRIAL: 5}),
        (None, 1, 5, {TRIAL: 2}),
        (6, 3, 4, {REPLICATE: 3, TRIAL: 4}),
        (8, 3, 5, {REPLICATE: 2, TRIAL: 2}),
        (10, 4, 6, {REPLICATE: 4, TRIAL: 3}),
    )
    transcripts = []
    for coordinate, replicates, trials, block in cases:
        dims = (REPLICATE, TRIAL) if replicates > 1 else (TRIAL,)
        inputs = {"trial": Along(np.arange(trials, dtype=np.float32), (TRIAL,))}
        if replicates > 1:
            inputs["model"] = Along(np.arange(replicates, dtype=np.float32), (REPLICATE,))
        call = MappedCall(
            fn=lambda element: {"value": element["trial"] + element.get("model", 0)}, inputs=inputs, dimensions=dims,
            blocking=tuple(reversed(dims)), reductions={"total": Reduction("value", TRIAL, jnp.sum)},
        )
        prepared = prepare(call)
        slots = [block_slot(coordinate, planned.elements) for planned in prepared.blocks(block)]
        transcripts.append({"calls": slots, "reductions": [reduction_slot(coordinate, name) for name in prepared.reductions]})
    transcript = canonical_json_v2_bytes(transcripts)
    assert int(sha256(transcript).hexdigest()[:13], 16) == EVALUATE_DRIVER.revision


@pytest.fixture
def initial_rollout(tmp_path):
    _, model, task, objective = authored_documents()
    objective = objective.model_copy(update={
        "terms": tuple(term.model_copy(update={"weight": LiteralValue(value=2)}) for term in objective.terms),
    })
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    definition = {
        "subject": InitialModelSource(document=model, seed=19),
        "task": task,
        "objective": objective,
    }
    refs = {}
    for role, document in definition.items():
        refs[role], raw = encode_document_input(document)
        store.store_object(raw)
    params = RolloutParameters(
        trial_set={"kind": "conditions", "ids": task.condition_ids[:2]}, seed=29, trial_policy="paired", variation=(),
        input_bindings={"task-input": "target_pos"},
    )

    def prepare(*, objective_override=None):
        selected = refs
        if objective_override is not None:
            ref, raw = encode_document_input(objective_override)
            store.store_object(raw)
            selected = refs | {"objective": ref}
        return _prepare_initial_rollout(selected, params, kept=lambda _: True, registry=application_registries(), store=store)

    return store, params, prepare


@pytest.fixture
def placed_trial_rollout(tmp_path):
    _, raw = conditioned_project({"kind": "weighted", "none": 0})
    raw["documents"]["task"]["payload"]["validation_trials"] = {"reach": {
        "label": "Reach", "over": {"draw": "0..63"},
        "variables": {"start": "polar(0.1 m, draw * 5°)"},
        "epoch_steps": {"hold": "1 + draw % 4"},
    }}
    plan = compile_project(Project.model_validate(raw), application_registries())
    assert not plan.diagnostics, plan.diagnostics
    (run,) = plan.runs
    assert not run.problems, run.problems
    documents = decode_request(plan.requests[run.request_id], plan.documents.__getitem__).spec.trial_documents
    assert sum(variable.set_choices is not None for variable in documents.task.variables) == 2
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    refs = {}
    for role, document in {
        "subject": InitialModelSource(document=documents.model, seed=19),
        "task": documents.task,
        "objective": documents.objective,
    }.items():
        refs[role], encoded = encode_document_input(document)
        store.store_object(encoded)
    params = RolloutParameters(
        trial_set={"kind": "every_condition"}, seed=29, trial_policy="paired", variation=(),
        input_bindings=dict(documents.input_bindings),
    )
    prepared = _prepare_initial_rollout(refs, params, kept=_KEPT, registry=application_registries(), store=store)
    assert len(prepared.member.trials) == 64
    return store, prepared


def test_placed_trial_rollout_program_has_the_same_operation_count_for_eight_and_sixty_four_trials(
    placed_trial_rollout,
):
    _, prepared = placed_trial_rollout
    from feedbax.mapped_call import prepare

    op_counts = []
    for trial_count in (8, 64):
        scorer = replace(prepared.scorer, trials=prepared.scorer.trials[:trial_count])
        mapped = prepare(scorer.kernel(capture_state=prepared.layout.capture).call((prepared.graph,)))
        module = mapped.lowered(mapped.sizes).compiler_ir(dialect="stablehlo")
        op_counts.append(sum(op.name.startswith("stablehlo.") for op in _walk_operations(module.operation)))
    logging.getLogger(__name__).info("StableHLO operations for 8 and 64 trials: %s", op_counts)
    assert op_counts[0] == op_counts[1], op_counts


def test_recorded_trial_matches_preview_and_its_weighted_steps_reduce(initial_rollout, tmp_path):
    """The shelf, reported score and Weight's curve align with the same trial clock."""
    from fastapi.testclient import TestClient

    from feedbax.contracts.trial_record import TrialRecord
    from feedbax.execution.trial_record import aggregate_trials
    from feedbax.persistence.dataset import open_stored_dataset
    from feedbax.contracts.semantic_values import model_state_address, semantic_key
    from feedbax.persistence.evaluation_trial_records import RecordedTrialLayout, read_trial_record
    from feedbax.web.app import create_app

    store, params, prepare = initial_rollout
    _, model, task, objective = authored_documents()
    ramp = CallValue(function="ramp", args=(LiteralValue(value=1), LiteralValue(value=3)))
    objective = objective.model_copy(update={
        "terms": tuple(term.model_copy(update={"weight": ramp}) for term in objective.terms),
    })
    prepared = prepare(objective_override=objective)
    (effort,) = {origin for _, origin in prepared.paired.execution.observation_origins}
    assert params.condition_id() == "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945"
    assert prepared.member.task == "d0bc2f7ab24dfb2abbf18eb272d1b4f32552f637daf0a326a5d2eb7c97c94f11"
    result = _rollouts(
        prepared, params, lambda: False, update_axis=None,
        computation=EvaluationComputation(), executables=RolloutExecutables(),
    )
    assert result is not None
    dataset, _, *_ = result
    saved = publish_dataset(store, dataset)
    payload = {
        "model": model.model_dump(mode="json"),
        "task": task.model_dump(mode="json"),
        "objective": objective.model_dump(mode="json"),
        "input_bindings": params.input_bindings,
        "seed": params.seed,
    }
    with TestClient(create_app(projects_dir=tmp_path / "projects")) as client:
        def sample(options):
            response = client.post("/api/execution/task-trials/sample", json=payload | options)
            assert response.status_code == 200, response.text
            return [TrialRecord.model_validate(row) for row in trial_rows(response.json()["drawn"])]

        previews = sample({"evaluation_trials": list(prepared.member.trials)})
        (nominal,) = sample({"nominal": True})

    def check_weight_on_clock(trial):
        (move,) = [cue for cue in trial.timeline if cue.epoch == "move"]
        assert move.start > 0
        weight = trial.terms["effort"].weights
        assert weight is not None and len(weight) == dataset.descriptor.dimensions["transition"]
        assert weight[:move.start] == [None] * move.start
        window = move.end - move.start
        assert weight[move.start:move.end] == pytest.approx([1 + 2 * step / window for step in range(window)])
        assert weight[move.end:] == [None] * (len(weight) - move.end)

    check_weight_on_clock(nominal)
    with open_stored_dataset(store, saved, verify=True) as recorded:
        layout = RecordedTrialLayout.model_validate(recorded.descriptor.attrs["trial_record"])
        values, trials = [], []
        for index, trial in enumerate(previews):
            selection = (0, index)
            restored = read_trial_record(recorded, trial.id, selection, layout)
            assert restored.timeline == trial.timeline
            assert restored.variables == trial.variables
            assert restored.present == trial.present
            check_weight_on_clock(trial)
            check_weight_on_clock(restored)
            terms = restored.terms["effort"]
            assert terms.covered and any(terms.steps) and not all(terms.steps)
            assert terms.values is not None
            source = {
                model_state_address(state.key).to_text(): state.key for state in prepared.states
                if state.key.startswith("/v1/model/state/")
            }.get(effort, semantic_key("model", "output", (), effort))
            samples = recorded.data(source, selection)
            if "state_time" in recorded.descriptor.variables[source].dims:
                samples = samples[1:]
            oracle = np.sum(samples ** 2, axis=-1)
            np.testing.assert_allclose(
                np.asarray(terms.values)[terms.steps], oracle[terms.steps] * np.asarray(terms.weights)[terms.steps].astype(float),
                atol=1e-7,
            )
            measured = np.asarray(terms.values)[terms.steps].mean()
            expected = recorded.data("objective/trial_values/effort", selection).item()
            assert measured == pytest.approx(expected)
            assert terms.value == pytest.approx(expected)
            values.append(measured)
            trials.append(restored)
        expected = recorded.data("objective/terms/effort").item()
        assert np.mean(values) == pytest.approx(expected)
    combined = aggregate_trials(trials, dataset.descriptor.dimensions["transition"]).terms["effort"]
    assert combined.value == pytest.approx(expected)
    assert combined.covered == 1.0 and combined.percentiles is not None
    assert any(band is None for band in combined.percentiles)


def test_measures_share_post_step_velocity_and_record_its_origin_once(tmp_path):
    from feedbax.compiler.model_signals import boundary_signal_port
    from feedbax.contracts.expression_values import LENGTH, TIME, NameValue, ValueBase, ValueType
    from feedbax.contracts.model_address import ModelAddress
    from feedbax.contracts.stored_model import StoredModelDocument
    from feedbax.contracts.objective_document import ObjectiveDocument, ObjectiveTerm
    from feedbax.contracts.semantic_values import semantic_key
    from feedbax.contracts.task_document import StoredTaskDocument
    from feedbax.examples import load_shipped_projects
    from feedbax.objectives.document import ObjectiveUse, compile_objective
    from feedbax.persistence.dataset import open_stored_dataset
    from feedbax.persistence.evaluation_trial_records import RecordedTrialLayout, read_trial_record

    project = load_shipped_projects()["point-mass-reaching"]
    raw = thaw_json(project.documents["point-mass"].payload)
    raw["ports"]["outputs"] = {
        name: {"label": name, "type": {}} for name in ("velocity", "effector")
    }
    graph = raw["interior"]
    graph["components"]["observed-velocity"] = {
        "kind": "leaf", "label": "Observed velocity", "type": "feedbax.SelectState", "fields": {"paths": ["vel"]},
    }
    effector = {"owner": "component", "component": "plant", "port": "effector"}
    graph["wires"] = {
        **{key: wire for key, wire in graph["wires"].items() if wire["target"]["owner"] != "outputs"},
        "observation-select": {
            "source": effector,
            "target": {"owner": "component", "component": "observed-velocity", "port": "state"},
        },
        "observation-velocity": {
            "source": {"owner": "component", "component": "observed-velocity", "port": "output"},
            "target": {"owner": "outputs", "port": "velocity"},
        },
        "observation-effector": {"source": effector, "target": {"owner": "outputs", "port": "effector"}},
    }
    model = StoredModelDocument.model_validate(raw).lower()
    task = StoredTaskDocument.model_validate(project.documents["simple-reaches-task"].payload).lower()
    root = boundary_signal_port((), "outputs", "velocity")
    structured = ModelAddress.model_validate({
        "composites": [], "element": {
            "kind": "field", "parent": {
                "kind": "port", "end": {"owner": "outputs", "port": "effector"},
            }, "path": ["vel"],
        },
    })
    interior = ModelAddress.model_validate({
        "composites": [], "element": {
            "kind": "field", "parent": {
                "kind": "port", "end": {
                    "owner": "component", "component": "plant", "port": "effector", "direction": "output",
                },
            }, "path": ["vel"],
        },
    })
    velocity2 = ValueType(base=ValueBase.REAL, dimensions=LENGTH.combine(TIME, -1).raised(2))
    objective = ObjectiveDocument(id="velocity-aliases", terms=tuple(
        ObjectiveTerm(
            id=name, measure_type=velocity2,
            measure=CallValue(function="sqnorm", args=(NameValue(reference=address.to_text()),)),
        )
        for name, address in (("root", root), ("structured", structured), ("interior", interior))
    ))
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    refs = {}
    for role, document in {
        "subject": InitialModelSource(document=model, seed=19), "task": task, "objective": objective,
    }.items():
        refs[role], blob = encode_document_input(document)
        store.store_object(blob)
    params = RolloutParameters(
        trial_set={"kind": "conditions", "ids": task.condition_ids[:2]}, seed=29, trial_policy="paired", variation=(),
        input_bindings={"target_pos": "target_pos"},
    )
    bundle = application_registries()
    prepared = _prepare_initial_rollout(refs, params, kept=_KEPT, registry=bundle, store=store)
    scope = prepared.paired.signal_scope
    assert scope.paths[structured.to_text()] == ("effector", "vel")
    assert scope.paths[interior.to_text()][-2:] == ("effector", "vel")
    (problem,) = compile_objective(
        objective, tuple(name for name in scope.names if name.id != interior.to_text()),
        bundle.expression_functions, task=prepared.paired.execution.task, use=ObjectiveUse.INHERITED,
    )
    assert problem.path == ("terms", "interior", "measure", "args", 0)
    assert problem.model_address == interior
    result = _rollouts(
        prepared, params, lambda: False, update_axis=None,
        computation=EvaluationComputation(), executables=RolloutExecutables(),
    )
    assert result is not None
    saved = publish_dataset(store, result[0])
    field = semantic_key("model", "state", ("plant",), "effector/velocity")
    with open_stored_dataset(store, saved, verify=True) as recorded:
        layout = RecordedTrialLayout.model_validate(recorded.descriptor.attrs["trial_record"])
        assert not any(name.startswith("/v1/model/output/") for name in recorded.descriptor.variables)
        for index, trial in enumerate(prepared.member.trials):
            selection = (0, index)
            restored = read_trial_record(recorded, trial, selection, layout)
            raw_velocity = recorded.data(field, selection)
            assert np.any(raw_velocity[1:] != raw_velocity[:-1])
            oracle = np.sum(raw_velocity[1:] ** 2, axis=-1)
            for term in restored.terms.values():
                np.testing.assert_allclose(term.values, oracle, atol=1e-7)


def test_managed_rollout_relowers_without_compiling_and_detects_changed_scoring(initial_rollout, monkeypatch):
    store, params, prepare = initial_rollout
    execution = EvaluationComputation()
    result = _rollouts(
        prepare(), params, lambda: False, update_axis=None, computation=execution, executables=RolloutExecutables(),
    )
    assert result is not None
    dataset, total, *_ = result
    assert int(dataset.data("objective/coverage/effort").item()) == 2
    assert total == dataset.data("objective/total").item()
    np.testing.assert_allclose(dataset.data("objective/trial_loss").mean(axis=-1), dataset.data("objective/total"))
    previous = execution.snapshot()
    assert previous is not None and isinstance(previous.prefix, EvaluatePrefix)
    block = block_slot(None, {TRIAL: range(2)})
    assert tuple(output.slot for output in previous.prefix.outputs) == (block,)
    assert [start.slot for start in previous.starts] == [block, reduction_slot(None, "objective")]

    def recheck():
        prepared = prepare()
        present = EvaluationComputation()
        with monkeypatch.context() as probe:
            def refuse_compile(*args, **kwargs):
                pytest.fail("Validity check compiled the rollout")

            probe.setattr(jax.stages.Lowered, "compile", refuse_compile)
            _record_rollouts(prepared, present, None)
        assert (current := present.snapshot()) is not None
        return compare_computation(previous, current, read_blob=store.get_object)

    assert isinstance(recheck(), ComputationEqual)
    evaluate = TrialExecution.evaluate_trial

    def changed_score(self, *args, **kwargs):
        result = evaluate(self, *args, **kwargs)
        return result._replace(retained=jax.tree.map(lambda value: value + 1, result.retained))

    with monkeypatch.context() as probe:
        probe.setattr(TrialExecution, "evaluate_trial", changed_score)
        difference = recheck()
    assert isinstance(difference, ComputationDifferent)
    assert [(item.kind, item.slots) for item in difference.changes] == [("program", (block,))]

    class OpaqueStateView:
        def __call__(self, state):
            return state

    prepared = prepare()
    graph = replace(prepared.graph, state_view_fn=OpaqueStateView())
    opaque = EvaluationComputation()
    outcome = _rollouts(
        replace(prepared, graph=graph), params, lambda: False, update_axis=None,
        computation=opaque, executables=RolloutExecutables(),
    )
    assert outcome is not None and outcome[1] == total
    unavailable = opaque.snapshot()
    assert isinstance(unavailable, ComputationUnavailable)
    assert unavailable.reason == "arguments"
    require_evaluation_coverage(unavailable, ((None, 1, 2),))


def test_prefix_digests_use_canonical_leaf_bytes_and_change_independently():
    from struct import pack

    from feedbax.mapped_call import Block

    argument = jnp.int32(0)
    lowered = jax.jit(lambda x: x).lower(argument)
    retained = {
        "matrix": np.array([[1, 2], [3, 4]], dtype=">i4", order="F"),
        "key": jax.random.wrap_key_data(jnp.asarray([7, 11], dtype=jnp.uint32)),
        "half": jnp.asarray([1.0, 2.0], dtype=jnp.bfloat16),
        "mask": np.array([0, 2], dtype=np.uint8).view(np.bool_),
    }

    def record(signals):
        computation = EvaluationComputation()
        computation.observe(None, Block({TRIAL: range(1)}, lowered, (argument,), {"rollout": signals}), None)
        trace = computation.snapshot()
        assert isinstance(trace.prefix, EvaluatePrefix)
        assert not trace.content_references()
        return trace.prefix

    prefix = record(retained)
    assert record(retained) == prefix
    (output,) = prefix.outputs
    digests = dict(zip((leaf.path for leaf in prefix.layout), output.leaf_sha256, strict=True))
    assert digests["['rollout']['matrix']"] == sha256(pack("<4i", 1, 2, 3, 4)).hexdigest()
    assert digests["['rollout']['key']"] == sha256(pack("<2I", 7, 11)).hexdigest()
    assert digests["['rollout']['half']"] == sha256(bytes.fromhex("803f0040")).hexdigest()
    assert digests["['rollout']['mask']"] == sha256(b"\x00\x01").hexdigest()

    changed = record(retained | {"matrix": np.array([[1, 2], [3, 5]], dtype=">i4", order="F")})
    assert changed.layout == prefix.layout
    (changed_output,) = changed.outputs
    assert [
        leaf.path for leaf, before, after in zip(prefix.layout, output.leaf_sha256, changed_output.leaf_sha256, strict=True)
        if before != after
    ] == ["['rollout']['matrix']"]


def test_saved_evaluate_of_256_trials_does_not_duplicate_states_in_prefix(inline_host, tmp_path, monkeypatch):
    from tests.support.application_registry import new_application_registry_bundle
    from feedbax.examples import load_shipped_projects
    from feedbax.jobs import JobService
    from feedbax.persistence.canonical_evaluate import states_refs
    from feedbax.persistence.effective_success import SuccessView
    from feedbax.persistence.evidence import read_result_evidence
    from feedbax.web.services.project_folder import ProjectFolderService
    from tests.support.host import job_row, token, wait_until

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    raw = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    del raw["documents"]["simple-reaches-task"]["payload"]["validation_trials"]
    raw["steps"] = {"rollout": {
        "label": "Rollout", "kind": "evaluate",
        "base": {"inline": {"evaluation_type": "feedbax.rollout", "params": {
            "seed": 17, "trial_policy": "paired", "trial_set": {"kind": "sample", "count": 256},
            "input_bindings": {"target_pos": "target_pos"},
        }}},
        "inputs": {
            "subject": {"kind": "initial_model", "source": {"document": "point-mass"}},
            "task": {"kind": "task", "source": {"document": "simple-reaches-task"}},
        },
    }}
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    save_project(folders.root / "prefix", Project.model_validate(raw))
    reviewed = folders.read_plan("prefix", revision=None)
    (run,) = reviewed.plan.runs
    jobs = JobService(inline_host, new_application_registry_bundle())
    (submitted,) = jobs.admit_plan(folders, reviewed, run_keys=(run.key,), token=token("rollout")).items
    assert submitted.disposition == "admitted", submitted
    terminal = wait_until(lambda: job_row(inline_host, submitted.job_id, "succeeded") or job_row(inline_host, submitted.job_id, "failed"))
    assert terminal["state"] == "succeeded", terminal["outcome"]
    store = ImmutableArtifactBlobProvider(reviewed.store_path)
    published = SuccessView(store).read_attempt(submitted.job_id)
    trace = read_result_evidence(store, published.receipt).trace
    assert isinstance(trace.computation.prefix, EvaluatePrefix)
    result = jobs.read_evaluation_result(store=store.root, job_id=submitted.job_id)
    with result.open() as dataset:
        assert len(dataset.data("trial")) == 256
    state_paths = {store.object_path(ref.object_ref) for ref in states_refs(result._manifest()).values()}
    shared_sources = {store.object_path(source.content) for source in trace.sources}
    non_states_bytes = sum(
        path.stat().st_size for path in store.root.rglob("*") if path.is_file() and path not in state_paths
    )
    source_bytes = sum(path.stat().st_size for path in shared_sources)
    evaluate_bytes = non_states_bytes - source_bytes
    assert evaluate_bytes < 1_000_000, evaluate_bytes


def test_a_rollout_notice_places_a_scoring_edit_inside_and_a_product_wrapper_edit_outside_the_computation(tmp_path, initial_rollout, monkeypatch):
    store, params, prepare = initial_rollout
    project = tmp_path / "project"
    project.mkdir()
    score = project / "scope_score.py"
    wrapper = project / "scope_product.py"
    score.write_text("def run(*args, **kwargs):\n    return delegate(*args, **kwargs)\n")
    wrapper.write_text("def run(*args):\n    return delegate(*args)\n")

    def load(path, delegate):
        spec = spec_from_file_location(path.stem, path)
        module = module_from_spec(spec)
        module.delegate = delegate
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        return module.run

    original_score = TrialExecution.evaluate_trial
    original_product = evaluate_worker._rollout_product
    execution = EvaluationComputation()
    with SourceRoster(3, "test Evaluate source") as roster:
        roster.enable()
        recorder = WorkerRecorder(roster, boot_ns=time_ns())
        with recorder.monitor():
            recorder.bind_project(project, environment_root=project)
            monkeypatch.setattr(TrialExecution, "evaluate_trial", load(score, original_score))
            monkeypatch.setattr(evaluate_worker, "_rollout_product", load(wrapper, original_product))
            with recorder.delivery("evaluate", store.root, tmp_path / "scratch"):
                with numerical_work():
                    prepared = prepare()
                result = _rollouts(
                    prepared, params, lambda: False, update_axis=None,
                    computation=execution, executables=RolloutExecutables(),
                )
                assert result is not None
                record_computation(execution.snapshot)
                recorded = recorder.snapshot(store)

    trace = recorded.trace
    registry = {(binding.family, binding.requested_key): binding for binding in trace.registry}
    score.write_text("def run(*args, **kwargs):\n    scored = delegate(*args, **kwargs)\n    return scored\n")
    monkeypatch.setattr(TrialExecution, "evaluate_trial", load(score, original_score))

    def compare():
        notice = observe_notice(
            (trace,), catalog=source_catalog(project), registry=registry, environment=trace.environment,
            read_object=store.get_object,
        )
        assert not observe_files(trace_files(trace), catalog=source_catalog(project))
        replay = EvaluationComputation()
        _record_rollouts(prepare(), replay, None)
        former, current = trace.computation, replay.snapshot()
        assert isinstance(compare_computation(former, current), ComputationEqual)
        return notice

    def paths(differences):
        return [difference.path.path for difference in differences]

    scored = compare()
    assert (paths(scored.code), paths(scored.outside_computation)) == (["scope_score.py"], [])
    wrapper.write_text(
        "def run(*args):\n    dataset, total, member, objective = delegate(*args)\n"
        "    return dataset, total + 1, member, objective\n"
    )
    wrapped = compare()
    assert (paths(wrapped.code), paths(wrapped.outside_computation)) == (["scope_score.py"], ["scope_product.py"])


def test_live_checkpoint_preserves_the_replica_coordinate_and_mean(tmp_path):
    store = ImmutableArtifactBlobProvider(tmp_path)
    params = RolloutParameters(trial_set={"kind": "sample", "count": 1}, seed=17, trial_policy="paired", variation=())
    dataset = Dataset.from_arrays(
        {"objective/total": Variable(np.asarray([[[1.0], [3.0]]]), ("update", "replicate", "condition"))},
        coords={
            "update": Variable(np.array([4]), ("update",)),
            "replicate": Variable(np.array(["A", "B"]), ("replicate",)),
            "trial": Variable(np.array(["0"]), ("trial",)),
        }, schema_id=STATES_SCHEMA,
    )
    states = publish_dataset(store, dataset)
    member = ResolvedRolloutMember(
        coordinate=4, model_tree="1" * 64, model="2" * 64, task="3" * 64, trials=("0",),
        replica_ids=("A", "B"),
    )
    point = ScoredEvaluationPoint(
        states=states, member=member, objective="4" * 64, total=2.0, evidence=states.object_ref,
    )
    with ExitStack() as opened:
        retained, mean = _scored_product(opened, store, point, 4, params)
        assert retained.data("replicate").tolist() == ["A", "B"]
        assert mean == 2.0
        with pytest.raises(ValueError, match="summary differs"):
            _scored_product(opened, store, point.model_copy(update={"total": 3.0}), 4, params)


BLOCKED_REPLICATES = 4


def _replicas(graph):
    """Replicates that differ in every floating-point array."""
    return tuple(
        jax.tree.map(lambda x, index=index: x * (1 + 0.03 * index) if eqx.is_inexact_array(x) else x, graph)
        for index in range(BLOCKED_REPLICATES)
    )


def _least(prepared):
    refused = prepared.run(0)
    assert isinstance(refused, DoesNotFit)
    return refused.needed


def _bytes(evaluation):
    return [np.asarray(leaf).tobytes() for leaf in jax.tree.leaves(evaluation)]


def _ran(call, limit=None, observe=None) -> Ran:
    mapped = prepare_call(call)
    ran = mapped.run(mapped.need if limit is None else limit(mapped), observe=observe)
    assert isinstance(ran, Ran)
    return ran


def test_an_evaluate_is_byte_identical_whole_and_in_trial_blocks_replicate_blocks_or_both(placed_trial_rollout):
    _, prepared = placed_trial_rollout
    trials = len(prepared.scorer.trials)
    captured = prepared.scorer.kernel(capture_state=prepared.layout.capture)
    single = captured.call((prepared.graph,))
    (alone,) = captured.evaluations(_ran(single), 1)
    (alone_blocked,) = captured.evaluations(_ran(single, _least), 1)
    assert _bytes(alone_blocked) == _bytes(alone)

    # Without captured states the product is small enough beside the rollout's temporaries that a limit can force
    # blocks of replicates; with them, only blocks of trials.
    for capture, blocks in (
        (prepared.layout.capture, {(TRIAL,): {REPLICATE: BLOCKED_REPLICATES, TRIAL: 2}}),
        (None, {
            (TRIAL,): {REPLICATE: BLOCKED_REPLICATES, TRIAL: 2},
            (REPLICATE,): {REPLICATE: 2, TRIAL: trials},
            (TRIAL, REPLICATE): {REPLICATE: 2, TRIAL: 2},
        }),
    ):
        kernel = prepared.scorer.kernel(capture_state=capture)
        call = kernel.call(_replicas(prepared.graph))
        whole = [_bytes(evaluation) for evaluation in kernel.evaluations(_ran(call), BLOCKED_REPLICATES)]
        for blocking, block in blocks.items():
            programs = []
            ran = _ran(replace(call, blocking=blocking), _least, observe=lambda planned, programs=programs: programs.append(planned.lowered))
            assert ran.block == block, blocking
            assert len(programs) > 1 and len({id(lowered) for lowered in programs}) == 1, blocking
            assert [_bytes(evaluation) for evaluation in kernel.evaluations(ran, BLOCKED_REPLICATES)] == whole, blocking


def test_an_evaluate_reports_its_fraction_from_inside_the_rollout_and_a_blocked_one_a_count(
    placed_trial_rollout, tmp_path, monkeypatch,
):
    monkeypatch.setattr(progress, "INTERVAL", 0.0)
    _, prepared = placed_trial_rollout
    kernel = prepared.scorer.kernel(capture_state=prepared.layout.capture)
    trials = len(prepared.scorer.trials)

    def events(limit):
        log = tmp_path / f"events-{limit is None}"
        log.touch()
        delivery = Delivery(
            job_id="job", input=tmp_path / "input", event_log=log, stop_file=tmp_path / "stop", scratch=tmp_path,
            log=tmp_path / "log", frame=tmp_path / "frame.json",
        )
        with delivering(delivery):
            _ran(kernel.call((prepared.graph,)), limit)
        return [event["data"] for line in log.read_text().splitlines()
                if (event := json.loads(line))["kind"] == "progress"]

    whole = [event["fraction"] for event in events(None)]
    assert whole == sorted(whole) and whole[-1] == 1.0
    assert any(0 < fraction < 1 for fraction in whole)

    blocked = events(_least)
    counts = [(event["completed"], event["total"]) for event in blocked]
    assert counts[0] == (0, trials) and counts[-1] == (trials, trials)
    fractions = [event["fraction"] for event in blocked]
    assert fractions == sorted(fractions)
    assert any(0 < fraction < 2 / trials for fraction in fractions)


def test_a_host_callback_that_returns_arrays_is_never_output_free_and_a_progress_report_is():
    from feedbax.progress import step
    from feedbax.validity.computation import capture_program

    returning = jax.jit(lambda x: jax.pure_callback(
        lambda value: np.asarray(value) * 2, jax.ShapeDtypeStruct((), jnp.float32), x,
    )).lower(jnp.float32(1))
    assert [call.kind for call in lowered_program(returning).execution.calls] == ["unidentified"]
    with pytest.raises(ValueError, match="numerical results"):
        capture_program(returning, slot="/", specialization=lowered_program(returning).specialization,
                        execution_platform=jax.default_backend(), output_free_calls=frozenset({0}))
    reporting = jax.jit(lambda x: jax.lax.scan(lambda total, t: (step(t, 4) or total + 1, None), x, jnp.arange(4))[0])
    assert [call.kind for call in lowered_program(reporting.lower(jnp.float32(1))).execution.calls] == ["output_free"]
