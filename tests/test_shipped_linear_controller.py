"""The shipped controller's open-loop model and its saved optimal rollout."""

import jax
import numpy as np

from feedbax.application.composition import load_application
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.model_document import DelayAttachment, ModelTime
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.request_specs import SynthesisRequestSpec
from feedbax.examples import load_shipped_projects
from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from feedbax.jobs import JobService
from feedbax.linear import LinearProblem, lower
from feedbax.planner.project_plan import RunKey, compile_project
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.host import job_row, token, wait_until
from tests.test_canonical_evaluate_admission import _save_project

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
            objective=docs.objective, input_bindings=docs.input_bindings, keyed_root_ports=True,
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
        expected = np.sum(shifted[1:, :2] ** 2) + _EFFORT * np.sum(commands ** 2) + np.sum(states[-1, 2:] ** 2)
        np.testing.assert_allclose(ordinary.cost.evaluate(shifted, commands), expected, rtol=0, atol=1e-11)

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
    # Each step pays for the advanced position and command. Starting from the
    # terminal velocity penalty, eliminate the command in each Bellman step.
    position = np.diag([1., 1., 0., 0.])
    value = np.diag([0., 0., 1., 1.])
    for _ in range(_STEPS):
        after = value + position
        coupling = _B.T @ after @ _A
        value = _A.T @ after @ _A - coupling.T @ np.linalg.solve(_EFFORT * np.eye(2) + _B.T @ after @ _B, coupling)
    return value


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

    def run(key):
        (submission,) = jobs.admit_plan(folders, plan, run_keys=(key,), token=token(key.step)).items
        assert submission.disposition == "admitted", submission
        job = wait_until(lambda: (
            job if (job := job_row(host, submission.job_id)) and job["outcome"] is not None else None
        ))
        assert job["state"] == "succeeded", job["outcome"]
        return submission.job_id

    synthesis = run(_SYNTHESIS)
    evaluate = run(_EVALUATE)
    result = jobs.read_evaluation_result(project=plan.project_id, store=plan.store_path, job_id=evaluate)
    origin = result._manifest().model_origin
    assert origin.kind == "synthesized" and origin.job_id == synthesis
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
        assert np.all(np.linalg.norm(states[:, -1, :2] - goals, axis=1) < .1 * np.linalg.norm(goals, axis=1))
