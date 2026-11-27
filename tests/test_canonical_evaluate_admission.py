"""Saved no-plugin Train-to-Evaluate through the local Host and dataset custody."""

from hashlib import sha256
import json

import equinox as eqx
import jax
import numpy as np
import pytest

from feedbax.contracts.jobs import ReplayTrial
from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.code_validity import ReceiptEvidence
from feedbax.contracts.dataset import DatasetProductRef
from feedbax.contracts.effective_success import INDEX_REF
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.objective_document import StoredObjectiveDocument
from feedbax.contracts.project import Project
from feedbax.application.project_writer import dump_text_project
from feedbax.contracts.project_io import ProjectConfiguration
from feedbax.planner.project_plan import RunKey
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.studio_training import PublishedTrainingCheckpoint
from feedbax.host.evaluate_success import publish_evaluate_success
from feedbax.jobs import JobConflict, JobService, TrainsUnconfirmed
from feedbax.persistence.array_container import ArrayContainerError, ArrayContainerReader
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.application.bundle import new_application_registry_bundle
from feedbax.runtime.raw_state import StateLayoutError, bind_raw_state
from feedbax.persistence.canonical_evaluate import (
    RAW_STATES_SCHEMA, ROLLOUT_TYPE, STATES_SCHEMA, evaluation_manifest_id, state_key,
)
from feedbax.tasks.document import TaskParameters
from feedbax.host import evaluate_worker
from feedbax.host.method_checkpoint import read_method_checkpoint
from feedbax.runtime._graph_key_schedule import model_initialization_key
from feedbax.persistence.evidence import stage_evidence
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanService, admit_run_selection, read_settled_project_plan
from tests.support.trial_replay import trial_rows
from tests.support.host import admit, held_until_released, job_row, restart, run_job, token, wait_until
from tests.support.store_damage import writable_store_object


def _save_project(folders, project, authored):
    for name, data in dump_text_project(
        authored, ProjectConfiguration(project=project, store="results"),
    ).items():
        path = folders.root / project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def managed_evaluation_definition():
    from feedbax.contracts.project_sweep import model_field_path
    from tests.test_document_train_pair import authored_documents, document_project

    raw = document_project(authored_documents(), evaluation=True)
    baseline = raw["steps"]["baseline"]
    mass = model_field_path(ModelAddress.model_validate({
        "composites": [],
        "element": {"kind": "field", "parent": {"kind": "component", "id": "plant"}, "path": ["fields", "mass"]},
    }))
    sweep = {"axes": {"mass": {"values": {
        name: {"value": value, "patches": {mass: {"value": value}}}
        for name, value in (("nominal", 1), ("heavy", 2))
    }}}}
    raw["steps"].update(
        conditions=baseline | {"sweep": sweep},
        **{
            "unsupported-condition": baseline | {"base": {"inline": {
                "evaluation_type": ROLLOUT_TYPE,
                "params": baseline["base"]["inline"]["params"] | {
                    "variation": [{"path": "nodes.plant.params.damping", "op": "replace", "value": 1}],
                },
            }}},
            "unsupported": baseline | {
                "inputs": {"subject": {"step": "train", "checkpoint": {"best_by": "loss"}}},
            },
        },
    )
    return raw


def test_managed_plan_resolves_task_owned_trial_ids():
    from feedbax.planner.project_plan import compile_project
    from feedbax.contracts.task_document import StoredTaskDocument

    raw = managed_evaluation_definition()
    stored = StoredTaskDocument.model_validate(raw["documents"]["task"]["payload"])
    task = stored.lower()
    authored_ids = tuple(stored.validation_trials)
    assert len(authored_ids) == 28
    assert task.condition_ids == authored_ids
    points = [tuple(component.value for component in row.variables["start"].args) for row in task.validation_trials]
    assert len(set(points)) == 4
    assert all(points.count(point) == 7 for point in set(points))
    assert task.model_copy(update={"validation_trials": task.validation_trials[::-1]}).condition_ids == authored_ids[::-1]
    params = raw["steps"]["baseline"]["base"]["inline"]["params"]
    selected = [authored_ids[i] for i in (10, 0, 5)]
    params["trial_set"] = {"kind": "conditions", "ids": selected}
    plan = compile_project(Project.model_validate(raw))
    baseline = next(run for run in plan.runs if run.key.step == "baseline")
    spec = decode_request(plan.requests[baseline.request_id], plan.documents.__getitem__).spec
    assert spec.params["trial_set"] == {"kind": "conditions", "ids": selected}
    assert "trials" not in spec.params
    assert baseline.evaluation_trials == tuple(selected)
    params["trial_set"]["ids"] = ["does-not-exist"]
    plan = compile_project(Project.model_validate(raw))
    assert not any(run.key.step == "baseline" for run in plan.runs)
    assert any(problem.step == "baseline" and problem.path == "payload.params.trial_set"
               and "does-not-exist" in problem.detail for problem in plan.diagnostics)
    params.pop("trial_set")
    params["trials"] = selected
    plan = compile_project(Project.model_validate(raw))
    assert any(problem.step == "baseline" and problem.path == "payload.params.trial_set"
               and "Declare a trial-set rule" in problem.detail for problem in plan.diagnostics)


def test_saved_evaluate_scores_its_own_objective_on_the_train_checkpoint(host, tmp_path, monkeypatch):
    from tests.test_document_train_pair import authored_documents, document_project

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    registry = new_application_registry_bundle()
    jobs = JobService(host, registry)
    folders = ProjectFolderService(tmp_path / "projects")
    project = "explicit-objective"
    raw = document_project(authored_documents(), evaluation=True)
    raw["steps"]["train"]["base"]["inline"]["training_config"]["n_batches"] = 1
    authored = raw["documents"]["objective"]["payload"]
    effort = authored["terms"]["effort"] | {"weight": 3}
    score = {"id": "check-score", "terms": {"check-effort": effort}}
    raw["documents"]["check-score"] = raw["documents"]["objective"] | {"label": "Check score", "payload": score}
    inherited = raw["steps"]["baseline"]
    raw["steps"]["check"] = inherited | {"inputs": inherited["inputs"] | {
        "objective": {"kind": "objective", "source": {"document": "check-score"}},
    }}
    _save_project(folders, project, Project.model_validate(raw))
    plan = folders.read_plan(project, revision=None)
    assert not plan.plan.diagnostics, plan.plan.diagnostics
    train_key, check_key = [RunKey("default", step, "default") for step in ("train", "check")]
    assert not plan.plan.row(check_key).problems, plan.plan.row(check_key).problems
    (train,) = jobs.admit_plan(folders, plan, run_keys=(train_key,), token=token("objective-train")).items
    (check,) = jobs.admit_plan(folders, plan, run_keys=(check_key,), token=token("objective-check")).items
    assert train.disposition == check.disposition == "admitted", (train, check)
    trained = wait_until(lambda: job_row(host, train.job_id, "succeeded") or job_row(host, train.job_id, "failed"))
    assert trained["state"] == "succeeded", trained.get("outcome")
    completed = wait_until(lambda: job_row(host, check.job_id, "succeeded") or job_row(host, check.job_id, "failed"))
    assert completed["state"] == "succeeded", completed.get("outcome")

    checkpoint = PublishedTrainingCheckpoint.model_validate(trained["outcome"]["completion"]["checkpoint"])
    slot = read_method_checkpoint(
        checkpoint.checkpoint_root, checkpoint.pointer, components=registry.components,
        model_store=ImmutableArtifactBlobProvider(plan.store_path),
    ).model
    row = plan.plan.row(train_key)
    spec = decode_request(plan.plan.requests[row.request_id], plan.plan.documents.__getitem__).spec
    documents = spec.trial_documents
    objective = StoredObjectiveDocument.model_validate(score).lower()
    paired = compile_trial_execution(
        documents.model, documents.task_source, registry.components, registry.expression_functions,
        python_tasks=registry.python_tasks, objective=objective, input_bindings=documents.input_bindings,
        initialization_key=model_initialization_key(spec.seed or 0), artifact_provider=slot.provider,
    )
    assert isinstance(paired, PreparedTrialExecution), paired
    reference = paired.execution.evaluate(
        slot.restore(paired.executable.graph), paired.objective, TaskParameters(),
        key=jax.random.PRNGKey(731), trial_ids=documents.task_source.condition_ids,
    )
    result = jobs.read_evaluation_result(project=plan.project_id, store=plan.store_path, job_id=check.job_id)
    with result.open_states() as dataset:
        np.testing.assert_allclose(dataset.data("objective/trial_loss")[0, 0], reference.objective.trial_losses, atol=1e-7)
        assert {"objective/terms/check-effort", "objective/coverage/check-effort"} <= dataset.descriptor.variables.keys()

    effort["weight"] = 5
    _save_project(folders, project, Project.model_validate(raw))
    changed = folders.read_plan(project, revision=None).plan
    before = {run.key: run.request_id for run in plan.plan.runs}
    assert {run.key for run in changed.runs if run.request_id != before[run.key]} == {check_key}


# Catches a plan reread after an edit that reuses an Evaluate's lowered row when only its stated Objective changed,
# so Studio shows the finished run Done although its request is another.
def test_stating_an_objective_is_a_new_request_of_the_evaluate_alone(tmp_path):
    from tests.test_document_train_pair import authored_documents, document_project

    folders = ProjectFolderService(tmp_path / "projects")
    raw = document_project(authored_documents(), evaluation=True)
    raw["documents"]["check-score"] = raw["documents"]["objective"] | {"label": "Check score"}
    _save_project(folders, "stated", Project.model_validate(raw))
    before = {run.key: run.request_id for run in folders.read_plan("stated", revision=None).plan.runs}
    raw["steps"]["baseline"]["inputs"] = raw["steps"]["baseline"]["inputs"] | {
        "objective": {"kind": "objective", "source": {"document": "check-score"}},
    }
    _save_project(folders, "stated", Project.model_validate(raw))
    warm = {run.key: run.request_id for run in folders.read_plan("stated", revision=None).plan.runs}
    cold = {run.key: run.request_id for run in ProjectFolderService(folders.root).read_plan("stated", revision=None).plan.runs}
    assert warm == cold
    assert {key.step for key in warm if warm[key] != before[key]} == {"baseline"}


def test_saved_train_to_evaluate_with_paired_conditions(host, tmp_path, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    registry = new_application_registry_bundle()
    jobs = JobService(host, registry)
    folders = ProjectFolderService(tmp_path / "projects")
    project = "reaching"
    definition = managed_evaluation_definition()
    baseline_step = definition["steps"]["baseline"]
    observations = json.loads(json.dumps(baseline_step))
    observations["base"]["inline"]["params"]["retention"] = "observations"
    definition["steps"]["observations"] = observations
    stoppable = json.loads(json.dumps(baseline_step))
    stoppable["base"]["inline"]["params"]["seed"] += 1
    definition["steps"]["stoppable"] = stoppable
    definition["steps"]["copy"] = json.loads(json.dumps(baseline_step))
    _save_project(folders, project, Project.model_validate(definition))
    plan = folders.read_plan(project, revision=None)
    assert [(item.step, item.path) for item in plan.plan.diagnostics] == [
        ("unsupported-condition", "/params/variation/0"),
    ]
    by_key = {run.key: run for run in plan.plan.runs}
    train = RunKey("default", "train", "default")
    baseline = RunKey("default", "baseline", "default")
    conditions = {
        run.coordinates["mass"].value_id: run.key
        for run in plan.plan.runs if run.key.step == "conditions"
    }
    assert conditions.keys() == {"nominal", "heavy"}
    keys = (baseline, conditions["heavy"])
    copy = RunKey("default", "copy", "default")
    assert by_key[baseline].request_id == by_key[conditions["nominal"]].request_id == by_key[copy].request_id
    assert by_key[baseline].request_id != by_key[conditions["heavy"]].request_id
    assert all(by_key[key].request_id.startswith("evaluate:") for key in keys)

    def launch(service, rows, name):
        return service.admit_plan(folders, plan, run_keys=rows, token=token(name))

    unsupported = RunKey("default", "unsupported", "default")
    (selector,) = launch(jobs, (unsupported,), "unsupported-selector").items
    assert selector.disposition == "rejected"
    assert selector.reason.startswith("cannot_run /inputs/subject/checkpoint")
    view = read_settled_project_plan(plan, jobs)
    with pytest.raises(TrainsUnconfirmed) as unconfirmed:
        admit_run_selection(view, (baseline,), folders, jobs, token=token("unconfirmed-train"))
    assert unconfirmed.value.refusal.model_dump() == {
        "code": "trains_unconfirmed", "run_keys": [{"variant": "default", "step": "train", "row": "default"}],
    }
    assert not host.jobs(project=plan.project_id)

    host.policy(compute=1)
    release = tmp_path / "release"
    gate = run_job(
        "gate",
        held_until_released(release),
        project=project,
    )
    admit(host, token("gate"), gate)
    wait_until(lambda: job_row(host, gate.id, "running"))
    (source,) = launch(jobs, (train,), "saved-train").items
    together = launch(jobs, (*keys, copy), "evaluate")
    assert launch(jobs, (*keys, copy), "evaluate") == together
    *submitted_items, copied = together.items
    assert [item.disposition for item in submitted_items] == ["admitted"] * len(keys)
    assert copied.disposition == "attached" and copied.job_id == submitted_items[0].job_id
    for name, row in (("evaluate-live", baseline), ("evaluate-live-copy", copy)):
        (attached,) = launch(jobs, (row,), name).items
        assert attached.disposition == "attached" and attached.job_id == submitted_items[0].job_id
    with monkeypatch.context() as environment:
        environment.setenv("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
        different_execution = JobService(host, registry)
        (conflict,) = launch(different_execution, (baseline,), "evaluate-live-conflict").items
        assert conflict.disposition == "rejected"
        assert "different execution binding" in conflict.reason
    for item in submitted_items:
        (row,) = host.jobs(job_id=item.job_id, include_launch=True)
        assert row["state"] == "queued" and not row["edges"][0]["satisfied"]
        assert row["launch"]["warm_entrypoint"] == f"{evaluate_worker.__name__}:main"
        assert row["edges"][0]["authenticated_completion"]
    stoppable_key = RunKey("default", "stoppable", "default")
    (queued,) = launch(jobs, (stoppable_key,), "evaluate-queued-stop").items
    assert queued.disposition == "admitted"
    (stopped,) = jobs.stop((queued.job_id,), "checkpoint")
    assert stopped.job.status == "stopped" and not stopped.job.can_resume
    with pytest.raises(JobConflict, match="resubmit the saved Evaluate row"):
        jobs.resume(queued.job_id, token("evaluate-resume"))
    release.touch()

    trained = wait_until(lambda: job_row(host, source.job_id, "succeeded"))
    settled_plan = folders.read_plan(project, revision=None).plan
    assert settled_plan.requests == plan.plan.requests
    assert settled_plan.documents == plan.plan.documents
    cold_plan = ProjectFolderService(folders.root).read_plan(project, revision=None).plan
    assert cold_plan.requests == settled_plan.requests and cold_plan.documents == settled_plan.documents
    checkpoint = PublishedTrainingCheckpoint.model_validate(trained["outcome"]["completion"]["checkpoint"])
    slot = read_method_checkpoint(
        checkpoint.checkpoint_root, checkpoint.pointer, components=registry.components,
        model_store=ImmutableArtifactBlobProvider(plan.store_path),
    ).model
    assert slot is not None
    spec = decode_request(plan.plan.requests[by_key[train].request_id], plan.plan.documents.__getitem__).spec
    documents = spec.trial_documents
    seed = spec.seed or 0

    def template(initialization_seed):
        result = compile_trial_execution(
            documents.model, documents.task_source,
            registry.components, registry.expression_functions, python_tasks=registry.python_tasks,
            objective=documents.objective,
            input_bindings=documents.input_bindings,
            initialization_key=model_initialization_key(initialization_seed),
            artifact_provider=slot.provider,
        )
        assert isinstance(result, PreparedTrialExecution), result
        return result

    fresh, alternate = template(seed), template((seed + 1) % 2**32)
    restored = slot.restore(alternate.executable.graph)
    def cell(graph):
        return graph.nodes["wrapper"].nodes["controller"].nodes["cell"].cell
    assert not eqx.tree_equal(cell(restored), cell(alternate.executable.graph))
    assert not eqx.tree_equal(cell(restored), cell(fresh.executable.graph))
    layout = bind_raw_state(restored, fresh.executable.resolved.graph)
    trial_ids = documents.task_source.condition_ids
    reference = fresh.execution.evaluate(
        restored, fresh.objective, TaskParameters(), key=jax.random.PRNGKey(731),
        trial_ids=trial_ids, capture_state=layout.capture,
    )
    root = plan.store_path
    store = ImmutableArtifactBlobProvider(root)
    outcomes = {}
    for key, item in zip(keys, submitted_items, strict=True):
        row = wait_until(lambda: (
            job_row(host, item.job_id, "succeeded") or job_row(host, item.job_id, "failed")
        ))
        assert row["state"] == "succeeded", row.get("outcome")
        assert row["request"] == by_key[key].request_id
        (edge,) = row["edges"]
        assert edge["job_id"] == source.job_id and edge["authenticated_completion"]
        assert edge["binding"]["terminal"]["receipt"] == trained["outcome"]["store_success"]
        outcomes[key] = jobs.read_evaluation_result(project=plan.project_id, store=root, job_id=item.job_id)

    joined = ProjectPlanService(folders, jobs).read(project, revision=plan.revision)
    outcomes[copy] = outcomes[baseline]
    for key, item in zip((*keys, copy), together.items, strict=True):
        (attempt,) = joined.attempts_by_run[key]
        assert attempt.job_id == item.job_id and attempt.successful_receipt == outcomes[key].receipt
        assert attempt.checkpoint_source.job_id == source.job_id
        assert attempt.output_size_bytes == outcomes[key].size_bytes
    position = "/v1/model/state/plant/effector~1position"
    command_origin = ModelAddress.model_validate({
        "composites": ["wrapper", "controller"],
        "element": {"kind": "port", "end": {
            "owner": "component", "component": "readout", "direction": "output", "port": "output",
        }},
    }).to_text()
    command_variable = f"/v1/model/output/{command_origin}"
    (command_operand,) = [
        operand for operand, origin in fresh.execution.observation_origins if origin == command_origin
    ]
    carry = next(name for name in reference.history if name.startswith("/v1/model/carry/"))
    plant_fields = {
        state_key("plant", f"{state}/{symbol}"): (state, leaf, units)
        for state in ("skeleton", "effector")
        for symbol, leaf, units in (
            ("position", "pos", "m"), ("velocity", "vel", "m/s"), ("force", "force", "N"),
        )
    }
    target = "/v1/task/output/target_pos"
    selected = []
    read_slice = ArrayContainerReader.read_unverified_slice

    def observed(reader, name, selection):
        selected.append(name)
        return read_slice(reader, name, selection)

    with monkeypatch.context() as context:
        context.setattr(ArrayContainerReader, "read_unverified_slice", observed)
        with outcomes[baseline].open_states() as dataset:
            assert not selected
            descriptor = dataset.descriptor
            assert descriptor.schema_id == RAW_STATES_SCHEMA
            assert {name: descriptor.dimensions[name] for name in (
                "checkpoint", "condition", "trial", "state_time", "transition", "xy",
            )} == {"checkpoint": 1, "condition": 1, "trial": 28, "state_time": 81, "transition": 80, "xy": 2}
            assert {key for key in descriptor.variables if key.startswith("/v1/model/")} == {
                *reference.history, command_variable,
            }
            assert descriptor.attrs["trial_record"]["observations"][command_origin] == command_variable
            np.testing.assert_allclose(dataset.data(command_variable)[0, 0], reference.retained[command_operand], atol=1e-7)
            state_axes = ("checkpoint", "condition", "trial", "state_time")
            for key, (_, _, units) in plant_fields.items():
                field = descriptor.variables[key]
                assert (field.dims, field.units, field.frame) == ((*state_axes, "xy"), units, "world")
            assert descriptor.coords["state_time"].units == "s"
            assert position in descriptor.attrs["trial_record"]["positions"]
            target_field = descriptor.variables[target]
            assert (target_field.dims, target_field.units, target_field.frame) == (
                ("checkpoint", "condition", "trial", "transition", "xy"), "m", "world",
            )
            assert dataset.data("xy").tolist() == ["x", "y"]
            assert descriptor.attrs["source_graph_sha256"] == sha256(
                canonical_json_v2_bytes(slot.graph.model_dump(mode="json"))
            ).hexdigest()
            assert dataset.data("trial").tolist() == list(trial_ids)
            selected.clear()
            first = dataset.select(position, labels={"trial": trial_ids[0]})[0, 0, :3]
        assert selected == [position]
        selected.clear()
        with outcomes[baseline].open_states() as dataset:
            hidden = dataset.select(carry, labels={"trial": trial_ids[0]})[0, 0, :3]
        assert selected == [carry]
        selected.clear()
        replay = outcomes[baseline].replay(ReplayTrial(kind="trial", id=trial_ids[0]))
        assert {"checkpoint", "state_time", position} <= set(selected)
        assert carry not in selected
        assert replay.drawn.trials[0]["id"] == trial_ids[0]
        np.testing.assert_array_equal(np.asarray(trial_rows(replay.drawn)[0]["states"][replay.position]["samples"][:3], dtype=first.dtype), first)
    np.testing.assert_allclose(first, reference.history[position][0, :3], atol=1e-7)
    np.testing.assert_allclose(hidden, reference.history[carry][0, :3], atol=1e-7)
    cohort = {trial.id: trial for trial in documents.task_source.validation_trials}
    selected_trials = (trial_ids[1], trial_ids[0])
    subset = fresh.execution.evaluate(
        restored, fresh.objective, TaskParameters(), key=jax.random.PRNGKey(731),
        trial_ids=selected_trials, capture_state=layout.capture,
    )
    np.testing.assert_allclose(subset.history[position], np.asarray(reference.history[position])[[1, 0]], atol=1e-7)
    for index, condition in enumerate(selected_trials):
        authored = cohort[condition]
        trial_target = [component.value for component in authored.variables["target"].args]
        trial_start = [component.value for component in authored.variables["start"].args]
        np.testing.assert_allclose(subset.trials.inputs["target_pos"][index, -1], trial_target)
        np.testing.assert_allclose(subset.history[position][index, 0], trial_start)

    arrays = {}
    for key, result in outcomes.items():
        manifest = result._manifest()
        (artifact,) = manifest.artifacts
        ref = DatasetProductRef(
            content={"sha256": artifact.sha256, "size": artifact.size_bytes},
            descriptor_sha256=artifact.metadata["descriptor_sha256"],
        )
        path = store.object_path(ref.object_ref)
        assert result.size_bytes == path.stat().st_size > 0
        assert sha256(path.read_bytes()).hexdigest() == ref.content.sha256
        assert manifest.input_training_runs[0].id.endswith(source.job_id)
        assert manifest.provenance.parents[0].metadata["completed_updates"] == 2
        with result.open_states() as dataset:
            pos = dataset.data(position)[0, 0]
            tgt = dataset.data(target)[0, 0]
            loss = dataset.data("objective/total")[0, 0]
            assert np.isfinite(loss) and loss > 0
            assert dataset.data("objective/coverage/effort").item() == 28
            assert len({value.tobytes() for value in tgt}) > 1
            arrays[key] = pos, tgt, dataset.data("condition")[0]
    base_pos, base_tgt, base_condition = arrays[baseline]
    with outcomes[baseline].open_states() as dataset:
        from feedbax.builtins.operations import AlignedVelocityParameters, aligned_velocity

        analysis = aligned_velocity(dataset, AlignedVelocityParameters(
            position=position, velocity=state_key("plant", "effector/velocity"), target=target,
        ))
        assert analysis.data("trial").tolist() == list(trial_ids)
        assert np.isfinite(analysis.data("parallel_velocity")).all()
        np.testing.assert_allclose(dataset.data("state_time"), np.arange(81) * documents.model.step_seconds, atol=1e-7)
        np.testing.assert_array_equal(dataset.data("transition_start"), dataset.data("state_time")[:-1])
        np.testing.assert_array_equal(dataset.data("transition_end"), dataset.data("state_time")[1:])
        for name, values in reference.history.items():
            np.testing.assert_allclose(dataset.data(name)[0, 0], values, atol=1e-7)
        np.testing.assert_allclose(dataset.data("objective/total").item(), reference.objective.loss, rtol=2e-5)
    heavy_pos, heavy_tgt, heavy_condition = arrays[conditions["heavy"]]
    np.testing.assert_array_equal(heavy_tgt, base_tgt)
    np.testing.assert_allclose(
        heavy_pos[:, 1:] - heavy_pos[:, :1], (base_pos[:, 1:] - base_pos[:, :1]) * 0.5,
        rtol=3e-5, atol=2 * np.finfo(base_pos.dtype).eps,
    )
    np.testing.assert_array_equal(heavy_pos[:, 0], base_pos[:, 0])
    assert base_condition != heavy_condition

    live = {decision.sha256 for decision in store.collect_garbage().decisions if decision.decision == "live"}
    for result in outcomes.values():
        assert result.receipt.manifest_sha256 in live
        assert result._manifest().artifacts[0].sha256 in live

    unavailable = RunKey("default", "unsupported-condition", "default")
    (unsupported_condition,) = launch(jobs, (unavailable,), "unsupported-condition").items
    assert unsupported_condition.disposition == "rejected"
    assert unsupported_condition.job_id is None

    (observation_attempt,) = launch(jobs, (RunKey("default", "observations", "default"),), "observations").items
    observation_job = wait_until(lambda: (
        job_row(host, observation_attempt.job_id, "succeeded") or job_row(host, observation_attempt.job_id, "failed")
    ))
    assert observation_job["state"] == "succeeded", observation_job.get("outcome")
    (edge,) = observation_job["edges"]
    assert edge["job_id"] == source.job_id
    assert edge["binding"]["terminal"]["receipt"] == trained["outcome"]["store_success"]
    observation_result = jobs.read_evaluation_result(project=plan.project_id, store=root, job_id=observation_attempt.job_id)
    assert observation_result.size_bytes > 0
    with observation_result.open_states() as dataset:
        assert dataset.descriptor.schema_id == STATES_SCHEMA
        assert "source_graph_sha256" not in dataset.descriptor.attrs
        np.testing.assert_array_equal(dataset.data(position)[0, 0], base_pos)

    (raw_attempt,) = host.jobs(job_id=submitted_items[0].job_id, include_launch=True)
    view = SuccessView(store)
    raw_success = view.read_attempt(raw_attempt["id"])
    observation_success = view.read_attempt(observation_attempt.job_id)
    assert raw_success.receipt.inputs == observation_success.receipt.inputs
    assert raw_success.receipt.effective != observation_success.receipt.effective
    binding = next(edge["binding"] for edge in raw_attempt["edges"] if edge["authenticated_completion"])
    attempt = "incompatible-states-layout"
    wrong_manifest = outcomes[baseline]._manifest().model_copy(update={
        "id": evaluation_manifest_id(attempt),
        "artifacts": observation_result._manifest().artifacts,
    })
    wrong_ref = store.bind_manifest(wrong_manifest.kind, wrong_manifest.id, wrong_manifest.model_dump_json().encode())
    evidence = stage_evidence(store, ReceiptEvidence(
        attempt=attempt, trace=raw_success.receipt.trace, provenance=raw_success.receipt.provenance,
    ))
    before = store.read_ref(INDEX_REF)
    with pytest.raises(ValueError, match="states differ from accepted checkpoint coverage or trials"):
        publish_evaluate_success(
            attempt=attempt, request_id=raw_attempt["request"], project=plan.project_id,
            payload=raw_attempt["launch"]["payload"], binding=binding,
            receipt={"manifest_id": wrong_manifest.id, "manifest_sha256": wrong_ref.object.sha256},
            execution_evidence=evidence,
        )
    assert store.read_ref(INDEX_REF) == before
    assert SuccessView(store).attempt_ref(attempt) is None

    restart(host)
    assert launch(jobs, (*keys, copy), "evaluate") == together
    original = outcomes[baseline]
    artifact = original._manifest().artifacts[0]
    ref = DatasetProductRef(
        content={"sha256": artifact.sha256, "size": artifact.size_bytes},
        descriptor_sha256=artifact.metadata["descriptor_sha256"],
    )
    data_path = store.object_path(ref.object_ref)
    raw = data_path.read_bytes()
    header_end = 8 + int.from_bytes(raw[:8], "little")
    parts = json.loads(raw[8:header_end])

    def corrupt_part(name):
        begin, _ = parts[name]["data_offsets"]
        offset = header_end + begin
        with writable_store_object(data_path):
            data_path.write_bytes(raw[:offset] + bytes([raw[offset] ^ 1]) + raw[offset + 1:])

    try:
        corrupt_part(carry)
        with original.open_states(verify=True) as dataset:
            np.testing.assert_array_equal(dataset.select(position, labels={"trial": trial_ids[0]})[0, 0], base_pos[0])
            with pytest.raises(ArrayContainerError):
                dataset.select(carry, labels={"trial": trial_ids[0]})
        corrupt_part(position)
        with original.open_states(verify=True) as dataset:
            with pytest.raises(ArrayContainerError):
                dataset.select(position, labels={"trial": trial_ids[0]})
            np.testing.assert_array_equal(dataset.data(target)[0, 0], base_tgt)
    finally:
        with writable_store_object(data_path):
            data_path.write_bytes(raw)
        assert store.store_object(raw) == ref.object_ref

    (rerun,) = launch(jobs, (baseline,), "evaluate-rerun").items
    assert rerun.disposition == "admitted" and rerun.job_id != submitted_items[0].job_id
    with original.open_states() as dataset:
        np.testing.assert_array_equal(dataset.select(position, labels={"trial": trial_ids[0]})[0, 0], base_pos[0])
    manifest_ref, raw = store.resolve_manifest("EvaluationRunManifest", outcomes[baseline].receipt.manifest_id)
    manifest_path = store.object_path(manifest_ref.object)
    try:
        with writable_store_object(manifest_path):
            manifest_path.write_bytes(raw + b"\n")
        with pytest.raises(JobConflict, match="cannot be authenticated|Cannot authenticate"):
            jobs.read_evaluation_result(project=plan.project_id, store=root, job_id=submitted_items[0].job_id)
    finally:
        with writable_store_object(manifest_path):
            manifest_path.write_bytes(raw)
        assert store.store_object(raw) == manifest_ref.object

    authored_path = folders.root / project / "steps" / "baseline.json"
    changed = json.loads(authored_path.read_bytes())
    changed["base"]["inline"]["params"]["seed"] += 1
    authored_path.write_text(json.dumps(changed))
    (stale,) = launch(jobs, (baseline,), "stale-evaluate").items
    assert stale.disposition == "rejected"
    assert "payload.params.seed" in stale.reason


def test_saved_raw_state_refuses_undeclared_registered_owner(host, tmp_path, monkeypatch):
    from tests.test_document_train_pair import authored_documents, document_project

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    jobs = JobService(host, new_application_registry_bundle())
    folders = ProjectFolderService(tmp_path / "projects")
    project = "unsupported-owner"
    registry = jobs.registries
    definition = document_project(authored_documents())
    _save_project(folders, project, Project.model_validate(definition))
    reviewed = folders.read_plan(project, revision=None)
    assert not reviewed.plan.diagnostics
    run = next(run for run in reviewed.plan.runs if run.key.step == "train")
    spec = decode_request(reviewed.plan.requests[run.request_id], reviewed.plan.documents.__getitem__).spec
    documents = spec.trial_documents
    from feedbax.compiler import GraphDocument, compile_graph
    from feedbax.contracts.graph import ComponentSpec, WireSpec

    prepared = compile_trial_execution(
        documents.model, documents.task_source,
        registry.components, registry.expression_functions, python_tasks=registry.python_tasks,
        input_bindings=documents.input_bindings,
    )
    assert isinstance(prepared, PreparedTrialExecution), prepared
    graph = prepared.executable.resolved.graph
    graph.nodes["passthrough"] = ComponentSpec(
        type="feedbax.Activation", params={"activation": "identity"}, input_ports=["input"], output_ports=["output"],
    )
    graph.wires.append(WireSpec(
        source_node="wrapper", source_port="force", target_node="passthrough", target_port="input",
    ))
    compiled = compile_graph(
        GraphDocument(graph=graph), registry.components,
        input_prototypes={graph.input_bindings["task-input"]: jax.ShapeDtypeStruct((2,), np.float32)},
    )
    with pytest.raises(StateLayoutError, match="no declared raw-state layout") as failure:
        bind_raw_state(compiled.graph, compiled.resolved.graph)
    assert failure.value.path == "/inputs/subject/graph/nodes/passthrough"
