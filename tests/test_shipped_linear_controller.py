"""The shipped controller's open-loop model and its saved optimal rollout."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from feedbax.application.composition import load_application
from feedbax.contracts.jobs import ReplayTrials
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.model_document import DelayAttachment, ModelTime
from feedbax.contracts.model_origin import SynthesizedModelOrigin
from feedbax.contracts.project import Project
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.request_specs import SynthesisRequestSpec
from feedbax.examples import load_shipped_projects
from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from feedbax.jobs import JobService
from feedbax.linear import LinearProblem, lower
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.planner.project_plan import PlannedRun, RunKey, compile_project
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.host import job_row, token, wait_until
from tests.support.trial_replay import trial_rows
from tests.test_canonical_evaluate_admission import _save_project


@pytest.fixture
def host(inline_host):
    return inline_host

_SYNTHESIS = RunKey("default", "synthesize-controller", "default")
_EVALUATE = RunKey("default", "controller-reaches", "default")
_CONTROLLER = ModelAddress.from_authored_text("component.controller")
_STEPS = 60
_DT = 0.01
_EFFORT = 1e-4
_GOALS = {"north-east": np.array([.15, .1]), "north-west": np.array([-.12, .16])}

# Exact integration of position and velocity with a held force on a unit mass.
_A = np.eye(4)
_A[:2, 2:] = _DT * np.eye(2)
_B = np.vstack((_DT**2 / 2 * np.eye(2), _DT * np.eye(2)))


def test_shipped_point_mass_lowers_to_the_hold_transition_and_feedback_taps():
    bundle = load_application().bundle
    project = load_shipped_projects()["point-mass-reaching"]
    plan = compile_project(
        project, source_runs=(_EVALUATE,), components=bundle.components, functions=bundle.expression_functions,
        python_tasks=bundle.python_tasks, synthesis_methods=bundle.synthesis_methods,
    )
    assert not plan.diagnostics, plan.diagnostics
    run = plan.row(_SYNTHESIS)
    assert isinstance(run, PlannedRun)
    request = decode_request(plan.requests[run.request_id], plan.documents.__getitem__).spec
    assert isinstance(request, SynthesisRequestSpec)
    docs = request.trial_documents
    model = docs.model
    sense = model.interior.wires["sense"]
    delayed = sense.model_copy(update={"attachments": (
        DelayAttachment(kind="delay", id="feedback-history", delay=ModelTime(value=3, unit="st")),
    )})
    delayed_model = model.model_copy(update={"interior": model.interior.model_copy(update={
        "wires": model.interior.wires | {"sense": delayed},
    })})

    def lower_plant(model):
        prepared = compile_trial_execution(
            model, docs.task_source, bundle.components, bundle.expression_functions, python_tasks=bundle.python_tasks,
            objective=docs.objective, input_bindings=docs.input_bindings,
        )
        assert isinstance(prepared, PreparedTrialExecution), prepared
        result = lower(prepared, _CONTROLLER)
        assert isinstance(result, LinearProblem), result
        return result

    with jax.enable_x64(True):
        ordinary = lower_plant(model)
        np.testing.assert_allclose(ordinary.A, _A, rtol=0, atol=1e-15)
        np.testing.assert_allclose(ordinary.B, _B, rtol=0, atol=1e-15)
        np.testing.assert_array_equal(ordinary.H, np.eye(4))
        np.testing.assert_array_equal(ordinary.D, np.zeros((4, 2)))
        np.testing.assert_allclose(ordinary.X, np.eye(4)[:, :2], rtol=0, atol=1e-12)
        assert ordinary.steps == _STEPS

        commands = np.random.default_rng(13).normal(0, 8, (_STEPS, 2))
        states = np.zeros((_STEPS + 1, 4))
        for step, command in enumerate(commands):
            states[step + 1] = _A @ states[step] + _B @ command
        goal = _GOALS["north-east"]
        shifted = states - np.r_[goal, 0., 0.]
        expected = np.sum(shifted[:-1, :2] ** 2) + _EFFORT * np.sum(commands ** 2) + np.sum(states[-2, 2:] ** 2)
        measured = ordinary.cost.evaluate(jnp.asarray(shifted), jnp.asarray(commands))
        np.testing.assert_allclose(measured, expected, rtol=0, atol=1e-11)

        history = lower_plant(delayed_model)

    # Four plant coordinates then three oldest-to-newest taps. The first tap
    # supplies the measurement and the register appends the current plant state.
    plant, taps = history.layout
    assert plant.key.endswith("/plant/vector") and taps.shape == (3, 4)
    assert "feedback-history" in taps.key
    a = np.zeros((16, 16))
    a[:4, :4] = _A
    a[4:12, 8:16] = np.eye(8)
    a[12:, :4] = np.eye(4)
    b = np.vstack((_B, np.zeros((12, 2))))
    h = np.zeros((4, 16))
    h[:, 4:8] = np.eye(4)
    np.testing.assert_allclose(history.A, a, rtol=0, atol=1e-15)
    np.testing.assert_allclose(history.B, b, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(history.H, h)
    np.testing.assert_array_equal(history.D, np.zeros((4, 2)))


def _initial_value_matrix():
    # The feedback cycle exposes pre-transition observations to the selectors.
    # Start at the final observed sample, where the last command cannot affect
    # the measured position or velocity, then eliminate the earlier commands.
    position = np.diag([1., 1., 0., 0.])
    value = np.eye(4)
    for _ in range(_STEPS - 1):
        coupling = _B.T @ value @ _A
        action = _EFFORT * np.eye(2) + _B.T @ value @ _B
        value = position + _A.T @ value @ _A - coupling.T @ np.linalg.solve(action, coupling)
    return value


def _run(folders, jobs, host, plan, *keys, submission_label=None):
    submissions = jobs.admit_plan(
        folders, plan, run_keys=keys, token=token(submission_label or keys[0].step),
    ).items
    attempts = []
    for submission in submissions:
        assert submission.disposition == "admitted", submission
        job = wait_until(lambda: (
            job if (job := job_row(host, submission.job_id)) and job["outcome"] is not None else None
        ))
        assert job is not None and job["state"] == "succeeded", job
        attempts.append(submission.job_id)
    return attempts


def test_shipped_synthesize_then_evaluate_attains_the_riccati_cost(host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    bundle = load_application().bundle
    project = "point-mass-reaching"
    folders = ProjectFolderService(tmp_path / "projects")
    _save_project(folders, project, load_shipped_projects()[project])
    jobs = JobService(host, bundle)
    plan = folders.read_plan(project, revision=None, source_runs=(_EVALUATE,))
    assert not plan.plan.diagnostics, plan.plan.diagnostics

    synthesis, = _run(folders, jobs, host, plan, _SYNTHESIS)
    evaluate, = _run(folders, jobs, host, plan, _EVALUATE)
    result = jobs.read_evaluation_result(store=plan.store_path, job_id=evaluate)
    origin = result._manifest().model_origin
    assert isinstance(origin, SynthesizedModelOrigin) and origin.job_id == synthesis
    assert origin.key.step == _SYNTHESIS.step

    value = _initial_value_matrix()
    with result.open_states() as data:
        assert "checkpoint" not in data.descriptor.dimensions
        trials = data.data("trial").tolist()
        assert set(trials) == _GOALS.keys()
        goals = np.array([_GOALS[trial] for trial in trials])
        shifted_initial = -np.pad(goals, ((0, 0), (0, 2)))
        expected = np.einsum("ti,ij,tj->t", shifted_initial, value, shifted_initial)
        np.testing.assert_allclose(data.data("objective/trial_loss")[0], expected, rtol=8e-6, atol=1e-7)
        states = data.data("/v1/model/state/plant/vector")[0]
        assert states.dtype == np.float32
        assert states.shape == (len(trials), _STEPS + 1, 4)
        np.testing.assert_array_equal(states[:, 0], 0)
        np.testing.assert_allclose(
            data.data("objective/values/position")[0],
            np.sum((states[:, :-1, :2] - goals[:, None, :]) ** 2, axis=-1),
            rtol=8e-6, atol=1e-7,
        )
        np.testing.assert_allclose(
            data.data("objective/trial_values/terminal_velocity")[0],
            np.sum(states[:, -2, 2:] ** 2, axis=-1),
            rtol=8e-6, atol=1e-7,
        )
        assert np.all(np.linalg.norm(states[:, -1, :2] - goals, axis=1) < .1 * np.linalg.norm(goals, axis=1))

    store = ImmutableArtifactBlobProvider(plan.store_path)
    view = SuccessView(store)
    receipt = view.attempt_ref(synthesis)
    assert receipt is not None
    producer = view.read_receipt(receipt).request.object
    _assert_position_replay(result, bundle.components, states[:, :, :2], producer, monkeypatch)

    bound = result._subject_input
    assert bound is not None
    mismatched = bound.model_copy(update={"content": bound.content.model_copy(update={"sha256": "f" * 64})})
    monkeypatch.setattr(result, "_subject_input", mismatched)
    with pytest.raises(ValueError, match="differs from its exact producer product"):
        result.replay(ReplayTrials(kind="trials"), components=bundle.components)


def _assert_position_replay(result, components, expected, producer_request, monkeypatch):
    get_object = ImmutableArtifactBlobProvider.get_object
    requests = []

    def read(store, ref):
        if ref == producer_request:
            requests.append(ref)
        return get_object(store, ref)

    with monkeypatch.context() as recording:
        recording.setattr(ImmutableArtifactBlobProvider, "get_object", read)
        replay = result.replay(ReplayTrials(kind="trials"), components=components)
    assert requests == [producer_request]
    assert replay.position is not None
    assert ModelAddress.from_text(replay.position).to_authored_text() == "out.plant.effector.pos"
    tracks = [trial["states"][replay.position]["samples"] for trial in trial_rows(replay.drawn)]
    np.testing.assert_array_equal(tracks, expected)


def test_trained_matrix_gains_publish_checkpoints_and_replay_exact_best(host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    bundle = load_application().bundle
    raw = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    source = raw["steps"]
    documents = raw["documents"]
    model = documents["point-mass-controller"]["payload"]
    model["interior"]["components"]["plant"]["fields"] = {
        "pos_slice": [1, 3], "initial_state": [.1, .3, -.2, .4],
    }
    controller = model["interior"]["components"]["controller"]["interior"]["components"]
    for name in ("K", "L"):
        controller[name]["fields"]["gain"]["steps"] = 6
    raw["documents"]["controller-reaches-task"]["payload"]["epochs"]["reach"]["end"]["length"] = "6 st"
    train = source["simple-reaches"]
    train["base"]["inline"]["trial_documents"] = {
        role: {"document": key} for role, key in (
            ("model", "point-mass-controller"), ("task", "controller-reaches-task"),
            ("objective", "controller-reaches-objective"),
        )
    }
    train["base"]["inline"]["training_config"].update(n_batches=1, batch_size=2)
    train["sweep"] = {"axes": {"rate": {"values": {
        key: {"label": label, "patches": {"settings.optimizer.learning_rate.value": {"value": rate}}}
        for key, label, rate in (("warm", "Warm", .001), ("cool", "Cool", .002))
    }}}}
    fixed = source["controller-reaches"].copy()
    fixed["inputs"] = {"subject": {
        "step": "fit", "checkpoint": {"at": 1},
        "where": {"clauses": [{"rate": [{"id": "warm", "label": "Warm"}]}]},
    }}
    ranked = source["controller-reaches"].copy()
    ranked["inputs"] = {"subject": {"step": "fit", "checkpoint": "last", "where": {"rule": "lowest 1 train_loss"}}}
    ranked["sweep"] = {"axes": {"subject": {"input": "subject"}}}
    raw["steps"] = {"fit": train, "fixed": fixed, "ranked": ranked}

    folders = ProjectFolderService(tmp_path / "projects")
    project = "trained-scene"
    _save_project(folders, project, Project.model_validate(raw))
    jobs = JobService(host, bundle)
    plan = folders.read_plan(project, revision=None)
    assert not plan.plan.diagnostics, plan.plan.diagnostics
    train_keys = [run.key for run in plan.plan.runs if run.kind == "train"]
    evaluate_keys = [run.key for run in plan.plan.runs if run.kind == "evaluate"]
    assert {key.step for key in evaluate_keys} == {"fixed", "ranked"}
    first = _run(folders, jobs, host, plan, *train_keys)
    second, = _run(folders, jobs, host, plan, train_keys[0], submission_label="repeat-identical-train")
    assert second not in first
    view = SuccessView(ImmutableArtifactBlobProvider(plan.store_path))
    receipts = [view.read_attempt(attempt) for attempt in (*first, second)]
    for held in receipts:
        assert held is not None
        assert held.receipt.continuation is not None
        assert held.receipt.continuation.clock.completed_updates == 1
        checkpoint, = held.receipt.products["checkpoint"]
        assert checkpoint.name == "model" and checkpoint.content.tree
    assert receipts[0].receipt.request == receipts[-1].receipt.request
    attempts = _run(folders, jobs, host, plan, *evaluate_keys)
    for key, evaluate in zip(evaluate_keys, attempts, strict=True):
        result = jobs.read_evaluation_result(store=plan.store_path, job_id=evaluate)
        with result.open_states() as data:
            expected = np.asarray(data.data("/v1/model/state/plant/vector", (0, 0)))[..., 1:3]
        bound = result._subject_input
        assert bound is not None and bound.evaluation_subject is not None
        assert len(bound.evaluation_subject.ranked_candidates) == (2 if key.step == "ranked" else 0)
        _assert_position_replay(result, bundle.components, expected, bound.evaluation_subject.producer.object, monkeypatch)


def test_an_evaluate_plans_over_a_model_holding_an_identity():
    bundle = load_application().bundle
    project = load_shipped_projects()["point-mass-reaching"]
    interior = project.documents["point-mass-controller"].payload["interior"]["components"]["controller"]["interior"]
    interior["components"]["relay"] = {"kind": "leaf", "label": "Relay", "type": "feedbax.Identity"}
    write = interior["wires"]["write-command"]
    interior["wires"]["relay-command"] = {
        "source": {"owner": "component", "component": "relay", "port": "output"}, "target": write["target"],
    }
    write["target"] = {"owner": "component", "component": "relay", "port": "input"}
    plan = compile_project(
        project, source_runs=(_EVALUATE,), components=bundle.components, functions=bundle.expression_functions,
        python_tasks=bundle.python_tasks, synthesis_methods=bundle.synthesis_methods,
    )
    assert not plan.diagnostics, plan.diagnostics
