"""Analysis documents a package ships resolve by their prefixed name and compute what the operations they replace do."""

import numpy as np
import pytest

from feedbax.application.stored_regions import StoredRegionRegistries
from feedbax.builtins.operations import AlignedVelocityParameters, aligned_velocity
from feedbax.comparison import compare
from feedbax.contracts.analysis_document import AnalysisDocument, flatten_analysis
from feedbax.contracts.project import Project
from feedbax.contracts.project_resolution import BaseReaders, ProjectDiagnostic, resolve_step
from feedbax.dataset import Dataset, Variable
from feedbax.host.operation_runtime import run_operation
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.canonical_evaluate import STATES_SCHEMA
from feedbax.planner.project_plan import compile_project
from tests.support.application_registry import application_registries
from tests.support.composite_projects import composite_project


def _flat_elements(project: Project, tmp_path):
    """The planned step's operations, each with its params, written flat."""
    resolved = resolve_step(project, "analyze", readers=BaseReaders(stored_regions=StoredRegionRegistries(application_registries())))
    assert not isinstance(resolved, ProjectDiagnostic), resolved
    return flatten_analysis(AnalysisDocument.model_validate(resolved.payload)).operations


def _run(element, datasets, tmp_path) -> Dataset:
    registry = application_registries()
    operation = registry.operations.resolve(element.operation)
    params = operation.value.parameter_model.model_validate(element.params)
    (result,) = run_operation(
        operation, params, {}, datasets, registry=registry, artifacts=ImmutableArtifactBlobProvider(tmp_path),
    ).values()
    return result


_POSITION = "/v1/model/state/plant/effector~1position"
_VELOCITY = "/v1/model/state/plant/effector~1velocity"
_TARGET = "/v1/task/output/target_pos"
_DIMS = {"checkpoint": 2, "condition": 2, "trial": 3}


def _reach_states(rng) -> Dataset:
    """Random reaches over (checkpoint, condition, trial, state_time) with a target at each of two transitions."""
    shape = tuple(_DIMS.values())
    time = np.array([0.0, 0.01, 0.02, 0.03])
    members = ("checkpoint", "condition", "trial")
    position = rng.normal(size=(*shape, 4, 2))
    target = position[..., :1, :] + rng.normal(size=(*shape, 1, 2)) + np.zeros((*shape, 3, 2))
    return Dataset.from_arrays(
        {
            _POSITION: Variable(position, (*members, "state_time", "xy"), units="m", frame="world"),
            _VELOCITY: Variable(rng.normal(size=(*shape, 4, 2)), (*members, "state_time", "xy"), units="m/s", frame="world"),
            _TARGET: Variable(target, (*members, "transition", "xy"), units="m", frame="world"),
        },
        coords={
            "checkpoint": Variable(np.array([10, 20]), ("checkpoint",)),
            "condition": Variable(np.array(["control", "perturbed"]), ("condition",)),
            "trial": Variable(np.array(["alpha", "beta", "gamma"]), ("trial",)),
            "state_time": Variable(time, ("state_time",), units="s"),
            "transition_start": Variable(time[:-1], ("transition",), units="s"),
            "transition_end": Variable(time[1:], ("transition",), units="s"),
        },
        schema_id=STATES_SCHEMA,
    )


@pytest.mark.usefixtures("enable_jax_x64")
def test_align_to_direction_placed_by_name_equals_the_aligned_velocity_operation(tmp_path):
    """Caught: the packaged name does not resolve, a placement's difference does not reach the shipped Compute, or its
    along and across differ from `feedbax.aligned_velocity` in size, sign or frame by more than rounding."""
    names = {"vector": {"variable": _VELOCITY}, "direction": {"input": "direction", "variable": "toward"}}
    analysis = {
        "inputs": {"states": {"kind": "dataset"}},
        "operations": {
            "direction": {
                "label": "Direction", "operation": "feedbax.compute",
                "params": {"values": {"toward": f"'/v1/task/variable/target' - '{_POSITION}'"}},
                "inputs": {"dataset": {"input": "states"}},
            },
            "first": {
                "base": {"document": "feedbax.align-to-direction"},
                "differences": {"/operations/align/params/names": {"value": names}},
                "inputs": {"vector": {"input": "states"}, "direction": {"element": "direction", "product": "values"}},
            },
        },
    }
    project = composite_project(analysis)
    del project.steps["report"]
    plan = compile_project(project, application_registries())
    assert not plan.diagnostics, plan.diagnostics

    states = _reach_states(np.random.default_rng(0))
    toward = np.asarray(states.data(_TARGET))[..., -1, :] - np.asarray(states.data(_POSITION))[..., 0, :]
    direction = Dataset.from_arrays(
        {"toward": Variable(toward, (*_DIMS, "xy"), units="m", space="free", frame="world")},
        coords={name: Variable(states.data(name), (name,)) for name in _DIMS},
        schema_id="tests.direction",
    )
    aligned = _run(_flat_elements(project, tmp_path)["first/align"], {"dataset": states, "direction": direction}, tmp_path)
    old = aligned_velocity(states, AlignedVelocityParameters(position=_POSITION, velocity=_VELOCITY, target=_TARGET))
    components = Dataset.from_arrays(
        {name: Variable(aligned.data(name), aligned.descriptor.variables[name].dims) for name in ("along", "across")},
        coords={name: Variable(aligned.data(name), (name,)) for name in (*_DIMS, "state_time")},
    )
    result = compare(
        components, old, rename={"along": "parallel_velocity", "across": "lateral_velocity"}, tolerance=1e-12,
    )
    assert result.passed, result


def test_change_against_the_undisturbed_trial_subtracts_each_levels_undisturbed_trial(tmp_path):
    """Caught: a trial differenced against another level's undisturbed trial or against itself, a variable left out, or
    the baseline named in a placement's differences not reaching the shipped Difference."""
    entry = np.array(["undisturbed", "push", "pull"] * 2)
    level = np.repeat([1, 2], 3)
    rng = np.random.default_rng(1)
    speed, size = rng.normal(size=(6, 4)), rng.normal(size=6)
    dataset = Dataset.from_arrays(
        {"speed": Variable(speed, ("trial", "time")), "size": Variable(size, ("trial",))},
        coords={"disturbance": Variable(entry, ("trial",)), "level": Variable(level, ("trial",))},
        schema_id="tests.trials",
    )
    analysis = {
        "inputs": {"states": {"kind": "dataset"}},
        "operations": {"first": {
            "base": {"document": "feedbax.change-against-the-undisturbed-trial"},
            "differences": {
                "/operations/change/params/baseline/coordinate": {"value": "disturbance"},
                "/operations/change/params/pair_by": {"value": ["level"]},
            },
            "inputs": {"dataset": {"input": "states"}},
        }},
    }
    project = composite_project(analysis)
    del project.steps["report"]
    change = _run(_flat_elements(project, tmp_path)["first/change"], {"dataset": dataset}, tmp_path)
    baseline = np.repeat([0, 3], 3)
    np.testing.assert_allclose(change.data("speed"), speed - speed[baseline], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(change.data("size"), size - size[baseline], rtol=1e-12, atol=1e-15)


def test_a_name_no_package_ships_is_a_missing_document(tmp_path):
    """Caught: a prefixed name no package declares resolves to nothing without a Problem, or is read as a project
    document."""
    analysis = {
        "inputs": {"states": {"kind": "dataset"}},
        "operations": {"first": {"base": {"document": "feedbax.no-such-document"}, "inputs": {"vector": {"input": "states"}}}},
    }
    project = composite_project(analysis)
    del project.steps["report"]
    plan = compile_project(project, application_registries())
    assert any(problem.step == "analyze" and "feedbax.no-such-document" in str(problem) for problem in plan.diagnostics)
