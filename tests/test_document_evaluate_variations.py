"""Exercise saved Model attachment differences through document Train and Evaluate."""

from copy import deepcopy
from hashlib import sha256

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from feedbax.contracts.authored_canonical import canonical_sha256
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.expression_values import LiteralValue, NameValue, ValueBase, ValueType
from feedbax.contracts.graph import GraphSpec
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.model_edit import ModelEditRequest
from feedbax.contracts.manifest import OverridePatch
from feedbax.contracts.objective_document import ObjectiveTerm, StoredObjectiveDocument
from feedbax.contracts.project import Project
from feedbax.planner.project_plan import RunKey
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.rollout import RolloutParameters
from feedbax.contracts.semantic_values import semantic_key
from feedbax.contracts.studio_training import PublishedTrainingCheckpoint
from feedbax.contracts.task_document import Cell, Signal, StoredTaskDocument
from feedbax.jobs import JobService
from feedbax.builtins.mechanics.muscles.thelen_muscle import RigidTendonHillMuscleThelen
from feedbax.application.bundle import new_application_registry_bundle
from feedbax.contracts.rollout import CannotRun
from feedbax.host.method_checkpoint import read_method_checkpoint
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.canonical_evaluate import read_resolved_evaluation
from feedbax.training.evaluation_variant import resolve_evaluation_variant, validate_evaluation_source
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import read_settled_project_plan
from tests.test_canonical_evaluate_admission import _save_project
from tests.test_document_train_pair import authored, document_project  # noqa: F401
from tests.support.model_documents import read_changed_model
from tests.support.host import job_row, token, wait_until
from tests.test_model_document_plan import (
    _add_attachment,
    _attachment_address,
    _attachment_owner,
    _end,
    _model_controller,
    _scale_attachment,
    _wire,
)


def test_saved_addressed_condition_restores_document_train_model(host, tmp_path, authored):  # noqa: F811
    registry = new_application_registry_bundle()
    jobs = JobService(host, registry)
    folders = ProjectFolderService(
        tmp_path / "projects",
        components=registry.components,
        functions=registry.expression_functions,
    )
    project = "addressed-condition"
    raw = document_project(authored, evaluation=True)
    raw["steps"]["condition"] = deepcopy(raw["steps"]["baseline"])
    _model_controller(raw)["wires"]["read"]["attachments"] = {
        "retain": _scale_attachment(0.8),
        "remove": _scale_attachment(0.5),
    }
    _save_project(folders, project, Project.model_validate(raw))
    authored_documents = folders.read(project).project.documents
    original = folders.read_plan(project, revision=None)
    previous = {run.key: run.request_id for run in original.plan.runs}
    train = RunKey("default", "train", "default")
    baseline = RunKey("default", "baseline", "default")
    condition = RunKey("default", "condition", "default")
    assert previous[baseline] == previous[condition]

    owner = _attachment_owner("read")

    def edit(difference):
        snapshot = folders.read(project)
        return folders.edit_model(project, ModelEditRequest.model_validate({
            "revision": snapshot.revision, "presentation_revision": snapshot.presentation_revision,
            "document": "reach-model", "step": "condition", "rows": ["default"],
            "command": {"operation": {"op": "set_attachment", "difference": difference}},
        }), registry.components).result

    assert edit(_add_attachment(owner, "invalid", "missing")).status == "refused"
    for difference in (
        _add_attachment(owner, "add", "remove", 0.4),
        {
            "op": "change",
            "address": _attachment_address(owner, "retain"),
            "attachment": _scale_attachment(0.6),
        },
        {"op": "remove", "address": _attachment_address(owner, "remove")},
    ):
        applied = edit(difference)
        assert applied.status == "applied", applied
    plan = folders.read_plan(project, revision=None)
    assert folders.read(project).project.documents == authored_documents
    current = {run.key: run.request_id for run in plan.plan.runs}
    assert current.keys() == previous.keys()
    assert {key for key in current if current[key] != previous[key]} == {condition}

    jobs_by_run = {}
    for key in (train, baseline, condition):
        (admitted,) = jobs.admit_plan(folders, plan, run_keys=(key,), token=token(key.step)).items
        assert admitted.disposition == "admitted", admitted
        jobs_by_run[key] = admitted.job_id

    completions = {}
    for run, job_id in jobs_by_run.items():
        terminal = wait_until(
            lambda: (job_row(host, job_id, "succeeded") or job_row(host, job_id, "failed")),
        )
        assert terminal["state"] == "succeeded", terminal.get("outcome")
        completions[run] = terminal
    checkpoint = completions[train]["outcome"]["completion"]
    for run in (baseline, condition):
        (edge,) = completions[run]["edges"]
        assert edge["binding"]["terminal"]["receipt"] == completions[train]["outcome"]["store_success"]
    published = PublishedTrainingCheckpoint.model_validate(checkpoint["checkpoint"])
    slot = read_method_checkpoint(
        published.checkpoint_root, published.pointer, components=registry.components,
        model_store=ImmutableArtifactBlobProvider(plan.store_path),
    ).model
    assert slot is not None
    source_hash = sha256(canonical_json_v2_bytes(slot.graph.model_dump(mode="json"))).hexdigest()
    train_request = decode_request(
        plan.plan.requests[current[train]],
        plan.plan.documents.__getitem__,
    ).spec
    condition_request = decode_request(
        plan.plan.requests[current[condition]],
        plan.plan.documents.__getitem__,
    ).spec
    params = RolloutParameters.model_validate(condition_request.params)
    variation_hash = canonical_sha256(params.model_dump(mode="json")["variation"])
    documents = train_request.trial_documents
    assert documents is not None
    variant = resolve_evaluation_variant(slot.graph, documents.task, params.variation, components=registry.components)
    task_hash = sha256(canonical_json_v2_bytes(variant.task.model_dump(mode="json"))).hexdigest()
    paired = compile_trial_execution(
        documents.model,
        variant.task,
        registry.components,
        registry.expression_functions,
        python_tasks=registry.python_tasks,
        input_bindings=documents.input_bindings,
        graph_override=variant.graph,
    )
    assert isinstance(paired, PreparedTrialExecution), paired
    effective_hash = canonical_sha256(
        {
            "resolved_graph": paired.executable.resolved.resolved_sha256,
            "model_values": slot.tree.descriptor.sha256,
            "source_overrides": {},
        }
    )

    def open_states(run):
        return jobs.read_evaluation_result(
            project=plan.project_id,
            store=plan.store_path,
            job_id=jobs_by_run[run],
        ).open_states()

    with open_states(baseline) as control, open_states(condition) as treated:
        for states in (control, treated):
            assert states.data("checkpoint").item() == 2
            assert states.data("objective/coverage/effort").item() == 28
            assert states.data("state_time").shape == (81,)
            assert states.descriptor.attrs["source_graph_sha256"] == source_hash
        assert "effective_graph_sha256" not in control.descriptor.attrs
        attrs = treated.descriptor.attrs
        assert attrs["effective_graph_sha256"] == effective_hash
        assert attrs["effective_task_sha256"] == task_hash
        assert attrs["variation_sha256"] == treated.data("condition").item() == variation_hash
        assert control.data("condition").item() != treated.data("condition").item()
        control_loss = control.data("objective/total").item()
        assert np.isfinite(control_loss) and control_loss > 0
        assert treated.data("objective/total").item() == pytest.approx(
            control_loss * ((0.6 * 0.4) / (0.8 * 0.5)) ** 2,
            rel=1e-5,
        )
        carry = "/v1/model/carry/wrapper/controller/carry/carry"
        np.testing.assert_array_equal(control.data(carry), treated.data(carry))


def _owner_field(owner, field):
    return ModelAddress.model_validate({
        "composites": (),
        "element": {
            "kind": "field", "parent": {"kind": "component", "id": owner},
            "path": ["fields", field],
        },
    })


def _set_model_field(address, value):
    return {"op": "set_field", "address": address.model_dump(mode="json"), "value": value}


def _thelen_project(documents):
    _, source_model, task, objective = documents
    raw = document_project(documents, evaluation=True)
    model = raw["documents"]["reach-model"]["payload"]
    config = {
        "optimal_muscle_length": 0.16,
        "max_isometric_force": 710.0,
        "tendon_slack_length": 0.12,
        "vmax_factor": 7.5,
        "initial_activation": 0.25,
    }
    model["interior"]["components"]["muscle"] = {
        "kind": "leaf", "label": "Muscle", "type": "feedbax.RigidTendonHillMuscleThelen",
        "fields": config | {"vmax_factor": 10.0},
    }
    samples = {"excitation": 0.5, "musculotendon_length": 0.36, "musculotendon_velocity": -0.31}
    signals = list(task.signals)
    for port, sample in samples.items():
        model["ports"]["inputs"][port] = {"label": port, "type": {"shape": []}}
        model["interior"]["wires"][port] = _wire({"owner": "inputs", "port": port}, _end("muscle", port))
        signals.append(Signal(
            id=port, name=port, type=ValueType(base=ValueBase.REAL),
            cells=(Cell(id="hold-move", first_epoch="hold", last_epoch="move", value=LiteralValue(value=sample)),),
        ))
    model["ports"]["outputs"]["muscle-force"] = {"label": "Muscle force", "type": {"shape": []}}
    model["interior"]["wires"]["muscle-force"] = _wire(
        _end("muscle", "force"), {"owner": "outputs", "port": "muscle-force"},
    )
    address = ModelAddress.model_validate({
        "composites": (),
        "element": {"kind": "port", "end": {"owner": "outputs", "port": "muscle-force"}},
    })
    term = ObjectiveTerm(id="muscle-force", measure=NameValue(reference=address.to_text()))
    raw["documents"]["objective"]["payload"] = StoredObjectiveDocument.from_lowered(
        objective.model_copy(update={"terms": (*objective.terms, term)}),
    ).model_dump(mode="json")
    raw["documents"]["task"]["payload"] = StoredTaskDocument.from_lowered(
        task.model_copy(update={"signals": tuple(signals)}),
    ).model_dump(mode="json")
    components = new_application_registry_bundle().components
    trained = read_changed_model(
        raw, "train", [_set_model_field(_owner_field("muscle", "vmax_factor"), config["vmax_factor"])],
        components=components,
    )
    params = raw["steps"]["baseline"]["base"]["inline"]["params"]
    params["trial_set"] = {"kind": "conditions", "ids": [task.condition_ids[0]]}
    raw["steps"]["condition"] = deepcopy(raw["steps"]["baseline"])
    read_changed_model(
        raw, "condition", [_set_model_field(_owner_field("muscle", "optimal_muscle_length"), 0.24)],
        base=trained, components=components,
    )
    return raw, config | {"dt": source_model.step_seconds}, samples


def test_saved_source_field_rebuilds_derived_owner(host, tmp_path, authored):  # noqa: F811
    registry = new_application_registry_bundle()
    folders = ProjectFolderService(
        tmp_path / "projects", components=registry.components, functions=registry.expression_functions,
    )
    jobs = JobService(host, registry)
    raw, config, samples = _thelen_project(authored)
    _save_project(folders, "thelen", Project.model_validate(raw))
    snapshot = folders.read_plan("thelen", revision=None)
    assert not snapshot.plan.diagnostics, snapshot.plan.diagnostics
    keys = {step: RunKey("default", step, "default") for step in ("train", "baseline", "condition")}
    admissions = {
        step: jobs.admit_plan(folders, snapshot, run_keys=(key,), token=token(step)).items[0]
        for step, key in keys.items()
    }
    completions = {}
    for step, admission in admissions.items():
        assert admission.disposition == "admitted", admission
        done = wait_until(
            lambda: job_row(host, admission.job_id, "succeeded") or job_row(host, admission.job_id, "failed"),
        )
        assert done["state"] == "succeeded", done["outcome"]
        completions[step] = done
    checkpoint = completions["train"]["outcome"]["completion"]
    published = PublishedTrainingCheckpoint.model_validate(checkpoint["checkpoint"])
    slot = read_method_checkpoint(
        published.checkpoint_root, published.pointer, components=registry.components,
        model_store=ImmutableArtifactBlobProvider(snapshot.store_path),
    ).model
    assert slot is not None
    assert slot.graph.nodes["muscle"].params["vmax_factor"] == config["vmax_factor"]
    assert slot.graph.nodes["muscle"].params["optimal_muscle_length"] == config["optimal_muscle_length"]
    condition = next(run for run in snapshot.plan.runs if run.key == keys["condition"])
    request = decode_request(snapshot.plan.requests[condition.request_id], snapshot.plan.documents.__getitem__)
    params = RolloutParameters.model_validate(request.spec.params)
    (difference,) = params.variation
    assert difference.path == "graph.nodes.muscle.params.optimal_muscle_length"
    assert difference.value == 0.24
    train_run = next(run for run in snapshot.plan.runs if run.key == keys["train"])
    documents = decode_request(
        snapshot.plan.requests[train_run.request_id], snapshot.plan.documents.__getitem__,
    ).spec.trial_documents
    variant = resolve_evaluation_variant(
        slot.graph, documents.task_source, params.variation, components=registry.components,
    )
    expected_overrides = {semantic_key("model", "value", ("muscle",), "optimal_muscle_length"): 0.24}
    assert variant.source_overrides == expected_overrides
    paired = compile_trial_execution(
        documents.model, documents.task_source,
        registry.components, registry.expression_functions, python_tasks=registry.python_tasks,
        input_bindings=documents.input_bindings, graph_override=variant.graph,
    )
    assert isinstance(paired, PreparedTrialExecution), paired
    effective_hash = canonical_sha256({
        "resolved_graph": paired.executable.resolved.resolved_sha256,
        "model_values": slot.tree.descriptor.sha256,
        "source_overrides": expected_overrides,
    })

    def fresh_rollout(muscle):
        initial = eqx.nn.State(muscle)
        inputs = {name: jnp.asarray(value, dtype=jnp.float32) for name, value in samples.items()}
        key = jax.random.key(0)

        def step(state, _):
            outputs, state = muscle(inputs, state, key=key)
            return state, (outputs["force"], outputs["activation"])

        _, (force, activation) = jax.lax.scan(step, initial, None, length=80)
        return np.mean(force), np.r_[initial.get(muscle.state_index), activation]

    baseline = RigidTendonHillMuscleThelen(**config)
    varied = RigidTendonHillMuscleThelen(**(config | {"optimal_muscle_length": 0.24}))
    stale = eqx.tree_at(lambda muscle: muscle.optimal_muscle_length, baseline, 0.24)
    assert varied.vmax != stale.vmax
    baseline_force, baseline_activation = fresh_rollout(baseline)
    varied_force, varied_activation = fresh_rollout(varied)
    assert not np.isclose(varied_force, baseline_force, rtol=1e-3)
    assert not np.isclose(varied_force, fresh_rollout(stale)[0], rtol=1e-3)
    for step, expected_force, expected_activation in (
        ("baseline", baseline_force, baseline_activation),
        ("condition", varied_force, varied_activation),
    ):
        (edge,) = completions[step]["edges"]
        assert edge["binding"]["terminal"]["receipt"] == completions["train"]["outcome"]["store_success"]
        result = jobs.read_evaluation_result(
            project=snapshot.project_id, store=snapshot.store_path, job_id=admissions[step].job_id,
        )
        with result.open_states() as states:
            if step == "condition":
                assert states.descriptor.attrs["effective_graph_sha256"] == effective_hash
            assert states.data("objective/coverage/muscle-force").item() == 1
            assert states.data("objective/terms/muscle-force").item() == pytest.approx(expected_force, rel=1e-6)
            np.testing.assert_allclose(states.data("/v1/model/state/muscle/activation")[0, 0, 0],
                                       expected_activation, rtol=1e-6, atol=1e-7)


def test_saved_evaluate_refuses_undeclared_subject_owner(host, tmp_path, authored):  # noqa: F811
    raw = document_project(authored, evaluation=True)
    valid = Project.model_validate(raw)
    folders = ProjectFolderService(tmp_path / "projects")
    project = "undeclared-owner"
    _save_project(folders, project, valid)
    initial = folders.read_plan(project, revision=None).plan
    assert not initial.diagnostics

    controller = _model_controller(raw)
    controller["components"]["passthrough"] = {
        "kind": "leaf", "label": "Passthrough", "type": "feedbax.Activation", "fields": {"activation": "identity"},
    }
    original = controller["wires"]["read"]
    original["target"], output = _end("passthrough", "input"), original["target"]
    controller["wires"]["read-output"] = _wire(_end("passthrough", "output"), output)
    _save_project(folders, project, Project.model_validate(raw))
    snapshot = folders.read_plan(project, revision=None)
    plan = snapshot.plan
    assert {run.key.step for run in plan.runs} == {"train"}
    (train,) = plan.runs
    problem, blocked = sorted(plan.diagnostics, key=lambda item: item.code == "blocked_input")
    assert (blocked.step, blocked.row, blocked.code, blocked.blocked_by) == (
        "baseline", problem.row, "blocked_input", train.key,
    )
    assert problem.step == "baseline"
    assert problem.model_address == ModelAddress.model_validate({
        "composites": ["wrapper", "controller"],
        "element": {"kind": "component", "id": "passthrough"},
    })
    assert problem.path == "/inputs/subject/graph/subgraphs/wrapper/subgraphs/controller/nodes/passthrough"
    assert "feedbax.Activation" in problem.detail and "no declared Evaluate layout" in problem.detail
    assert train.admission_problem is not None
    assert train.admission_problem.model_address == problem.model_address
    assert "no typed model checkpoint owner" in train.admission_problem.detail
    jobs = JobService(host, new_application_registry_bundle())
    key = RunKey("default", "baseline", "default")
    view = read_settled_project_plan(snapshot, jobs)
    row = next(row for row in view.status_rows() if row.key == key)
    assert row.status == "cannot_run" and row.reason is None
    refused = jobs.admit_plan(folders, snapshot, run_keys=(train.key, key), token=token("unsupported")).items
    assert len(refused) == 2 and all(item.disposition == "rejected" for item in refused)
    assert not host.jobs(project=snapshot.project_id)

    _save_project(folders, project, valid)
    restored = folders.read_plan(project, revision=None).plan
    assert not restored.diagnostics
    assert [(run.key, run.request_id) for run in restored.runs] == [
        (run.key, run.request_id) for run in initial.runs
    ]


def test_a_model_document_that_changes_the_trained_clock_is_refused_at_its_field(tmp_path, authored):  # noqa: F811
    raw = document_project(authored, evaluation=True)
    step = f"{authored[1].step_seconds * 3} s"
    raw["documents"]["slow-model"] = {
        "label": "Slow model",
        "schema": raw["documents"]["reach-model"]["schema"], "base": {"document": "reach-model"},
        "differences": {"/step_seconds": {"value": step}},
    }
    raw["steps"]["baseline"]["base"]["inline"]["trial_documents"] = {"model": {"document": "slow-model"}}
    folders = ProjectFolderService(tmp_path / "projects")
    _save_project(folders, "slow-clock", Project.model_validate(raw))
    (problem,) = folders.read_plan("slow-clock", revision=None).plan.diagnostics
    assert problem.step == "baseline"
    assert problem.detail == "This Model field changes the trained graph interface or clock"
    assert problem.path == "/step_seconds"
    assert problem.model_address == ModelAddress.model_validate({
        "composites": [], "element": {"kind": "field", "parent": {"kind": "graph"}, "path": ["step_seconds"]},
    })


def _curl_addition():
    return [
        {
            "op": "add_component",
            "address": {"composites": [], "element": {"kind": "component", "id": "curl"}},
            "component": {
                "kind": "leaf", "label": "Curl field", "type": "feedbax.CurlField",
                "fields": {"active": True, "scale": 2.0},
            },
        },
        *(
            {"op": op, "address": _attachment_owner(wire) | {"composites": []}, "source": source, "target": target}
            for op, wire, source, target in (
                ("rewire", "plant-wire", _end("wrapper", "force"), _end("curl", "force")),
                ("add_wire", "curl-drive", _end("curl", "force"), _end("plant", "force")),
                ("add_wire", "curl-feedback", _end("plant", "effector"), _end("curl", "effector")),
            )
        ),
    ]


def test_saved_curl_addition_binds_resolved_inputs_and_refuses_learned_edit(host, tmp_path, authored):  # noqa: F811
    registry = new_application_registry_bundle()
    folders = ProjectFolderService(
        tmp_path / "projects", components=registry.components, functions=registry.expression_functions,
    )
    jobs = JobService(host, registry)
    raw = document_project(authored, evaluation=True)
    steps = raw["steps"]
    task = raw["documents"]["task"]["payload"]
    task["validation_trials"] = dict(list(task["validation_trials"].items())[:1])

    def step(variation):
        result = deepcopy(steps["baseline"])
        result["base"]["inline"]["params"]["variation"] = variation
        return result

    steps["curl"] = step([])
    read_changed_model(
        raw, "curl", _curl_addition(), base=steps["train"]["base"]["inline"]["trial_documents"]["model"]["document"],
        components=registry.components,
    )
    steps["learned"] = step({"kernel": {
        "path": "graph.subgraphs.wrapper.subgraphs.controller.nodes.cell.params.input_kernel",
        "op": "add", "value": [[0.0]],
    }})
    steps["retired"] = step({"mass": {"path": "nodes.plant.params.mass", "op": "replace", "value": 2.0}})
    project = "curl-field"
    _save_project(folders, project, Project.model_validate(raw))
    snapshot = folders.read_plan(project, revision=None)
    problems = {item.step: item for item in snapshot.plan.diagnostics}
    assert set(problems) == {"learned", "retired"}, problems
    assert problems["learned"].path == "/params/variation/kernel/path"
    assert problems["learned"].code == "authored_graph_variation"
    assert problems["retired"].path == "/params/variation/mass"
    view = read_settled_project_plan(snapshot, jobs)
    rows = {row.key.step: row for row in view.status_rows()}
    assert rows["learned"].status == rows["retired"].status == "cannot_run"
    refused = jobs.admit_plan(folders, snapshot, run_keys=(rows["learned"].key,), token=token("learned"))
    assert refused.items[0].disposition == "rejected"
    assert not host.jobs(project=snapshot.project_id)

    keys = {step: RunKey("default", step, "default") for step in ("train", "baseline", "curl")}
    (train,) = jobs.admit_plan(folders, snapshot, run_keys=(keys["train"],), token=token("train")).items
    evaluations = jobs.admit_plan(
        folders, snapshot, run_keys=(keys["baseline"], keys["curl"]), token=token("evaluate"),
    ).items
    assert train.disposition == "admitted"
    assert all(item.disposition == "admitted" for item in evaluations)

    def settled(job_id):
        row = wait_until(lambda: job_row(host, job_id, "succeeded") or job_row(host, job_id, "failed"))
        assert row["state"] == "succeeded", row["outcome"]
        return row

    train_outcome = settled(train.job_id)["outcome"]
    published = PublishedTrainingCheckpoint.model_validate(train_outcome["completion"]["checkpoint"])
    slot = read_method_checkpoint(
        published.checkpoint_root, published.pointer, components=registry.components,
        model_store=ImmutableArtifactBlobProvider(snapshot.store_path),
    ).model
    assert slot is not None and "curl" not in slot.graph.nodes
    documents = decode_request(
        snapshot.plan.requests[next(run.request_id for run in snapshot.plan.runs if run.key == keys["train"])],
        snapshot.plan.documents.__getitem__,
    ).spec.trial_documents
    with pytest.raises(CannotRun, match="preserves retained learned values"):
        edits = {name: OverridePatch.model_validate(edit) for name, edit in
                 steps["learned"]["base"]["inline"]["params"]["variation"].items()}
        resolve_evaluation_variant(slot.graph, documents.task_source, edits, components=registry.components)
    results = {}
    for step, item in zip(("baseline", "curl"), evaluations, strict=True):
        (edge,) = settled(item.job_id)["edges"]
        assert edge["binding"]["terminal"]["receipt"] == train_outcome["store_success"]
        result = jobs.read_evaluation_result(project=snapshot.project_id, store=snapshot.store_path, job_id=item.job_id)
        manifest = result._manifest()
        binding = read_resolved_evaluation(ImmutableArtifactBlobProvider(snapshot.store_path), manifest)
        assert binding is not None
        assert binding.seed == 731 and binding.trial_policy == "paired"
        (member,) = binding.members
        assert member.model_tree == slot.tree.descriptor.sha256 and member.coordinate == 2
        with result.open_states() as states:
            assert member.trials == tuple(states.data("trial"))
            results[step] = (
                member, states.data("/v1/model/state/plant/effector~1position")[0, 0],
                states.data("/v1/model/state/plant/effector~1velocity")[0, 0],
                states.data("/v1/model/state/wrapper/controller/cell/hidden")[0, 0],
            )
    baseline, position, velocity, hidden = results["baseline"]
    curl, varied_position, varied_velocity, varied_hidden = results["curl"]
    assert baseline.task == curl.task and baseline.model != curl.model
    np.testing.assert_array_equal(hidden, varied_hidden)
    np.testing.assert_array_equal(position[:, :2], varied_position[:, :2])
    np.testing.assert_array_equal(velocity[:, :2], varied_velocity[:, :2])
    assert np.max(np.abs(velocity[:, 1])) > 0
    curl_acceleration = 2.0 * velocity[:, 1, ::-1] * np.array([-1.0, 1.0])
    np.testing.assert_allclose(
        varied_velocity[:, 2] - velocity[:, 2], curl_acceleration * slot.graph.nodes["plant"].params["dt"],
        rtol=2e-4, atol=1e-7,
    )
    assert np.max(np.abs(position - varied_position)) > 1e-4


def test_native_subject_refuses_before_backend_realization():
    native = GraphSpec.model_validate({"nodes": {"physics": {"type": "feedbax.AcausalSystem"}}})
    with pytest.raises(CannotRun, match="no qualified Evaluate realization") as refused:
        validate_evaluation_source(native, new_application_registry_bundle().components)
    assert refused.value.path == "/inputs/subject/graph/nodes/physics"


def test_authored_variation_refuses_added_native_owner(authored):  # noqa: F811
    _, _, task, _ = authored
    variation = {"native": OverridePatch(
        path="graph.nodes.physics", op="add", value={"type": "feedbax.AcausalSystem"},
    )}
    with pytest.raises(CannotRun, match="no qualified declaration") as refused:
        resolve_evaluation_variant(GraphSpec(), task, variation, components=new_application_registry_bundle().components)
    assert refused.value.path == "/params/variation/native"
