"""Compute: named formulas over a dataset's fields, typed at Plan and evaluated in NumPy double precision."""

import numpy as np
import pytest

from feedbax.analysis.operation_inputs import OperationParametersInvalid
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.expression_units import unit_of
from feedbax.dataset import Dataset, Variable
from feedbax.host.operation_runtime import run_operation
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.planner.project_plan import ElementKey, RunKey, compile_project
from feedbax.contracts.project import Project
from feedbax.jobs import JobService
from feedbax.persistence.dataset import dataset_member, open_stored_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.application_registry import application_registries
from tests.support.environment_project import rollout_project
from tests.support.host import ended, token
from tests.support.saved_project import save_project
from tests.support.documents import editing
from tests.support.project_analyze_plan import _project


_DIMS = ("replicate", "trial", "time")
_R, _T, _S = 2, 5, 4
_rng = np.random.default_rng(0)
_VELOCITY = _rng.normal(size=(_R, _T, _S, 2))
_POSITION = _rng.normal(size=(_R, _T, _S, 2))
_TARGET = _rng.normal(size=(_T, 2))
_SIZE = _rng.choice([1.0, 2.0, 4.0], size=_T)
_START = _rng.choice([0.05, 0.15, 0.4], size=_T)
_UNDELAYED = _rng.random(_T) < 0.5
_GAIN = _rng.uniform(0.5, 1.5, size=_R)
_ENTRY = _rng.choice(["push", "kick", "sensed-velocity"], size=_T)


def _field(array, dims, **metadata) -> Variable:
    descriptor = FieldDescriptor(dims=dims, dtype={"f": "float", "b": "bool", "U": "text"}[array.dtype.kind], **metadata)
    return Variable.from_field(array, descriptor, dims)


_ROLLOUTS = Dataset.from_arrays({
    "velocity": _field(_VELOCITY, (*_DIMS, "xy"), units="m/s", space="free", frame="world"),
    "position": _field(_POSITION, (*_DIMS, "xy"), units="m", space="point", frame="world"),
    "target": _field(_TARGET, ("trial", "xy"), units="m", space="point", frame="world"),
    "size": _field(_SIZE, ("trial",), units="cm"),
    "start": _field(_START, ("trial",), units="s"),
    "undelayed": _field(_UNDELAYED, ("trial",)),
}, coords={
    "trial": _field(np.arange(_T, dtype=float), ("trial",)), "entry": _field(_ENTRY, ("trial",)),
}, schema_id="tests.rollouts")
_GAINS = Dataset.from_arrays({"gain": _field(_GAIN, ("replicate",))}, schema_id="tests.gains")


def _compute(tmp_path, values, names=None, inputs=None):
    operation = application_registries().operations.resolve("feedbax.compute")
    params = operation.value.parameter_model.model_validate({"values": values} | ({"names": names} if names else {}))
    (computed,) = run_operation(
        operation, params, {}, {"dataset": _ROLLOUTS, **(inputs or {})},
        registry=application_registries(), artifacts=ImmutableArtifactBlobProvider(tmp_path),
    ).values()
    return computed


def test_formulas_equal_the_arithmetic_written_out(tmp_path):
    """Caught: a formula is mapped over the wrong dimensions, reads a value in its stored unit rather than SI, or a later
    formula does not see an earlier one's result."""
    result = _compute(tmp_path, {
        "speed": "norm(velocity)",
        "per_size": "speed / size",
        "toward": "target - position",
        "direction": "toward / norm(toward)",
        "along": "dot(velocity, direction)",
        "across": "cross(direction, velocity)",
        "go": "start + where(undelayed, 0 s, 0.06 s)",
        "scaled": "speed * g",
        "masked": 'where(entry == "push" or entry != "kick" and size > 1 cm, speed, nan)',
        "unmasked": "not isnan(masked)",
        "sensed": 'entry == "sensed-velocity"',
    }, names={"g": {"input": "gains", "variable": "gain"}}, inputs={"gains": _GAINS})

    speed = np.sqrt(_VELOCITY[..., 0] ** 2 + _VELOCITY[..., 1] ** 2)
    toward = _TARGET[None, :, None, :] - _POSITION
    direction = toward / np.sqrt(toward[..., 0] ** 2 + toward[..., 1] ** 2)[..., None]
    expected = {
        "speed": speed,
        "per_size": speed / (_SIZE[None, :, None] / 100),
        "toward": toward,
        "direction": direction,
        "along": _VELOCITY[..., 0] * direction[..., 0] + _VELOCITY[..., 1] * direction[..., 1],
        "across": direction[..., 0] * _VELOCITY[..., 1] - direction[..., 1] * _VELOCITY[..., 0],
        "go": _START + np.where(_UNDELAYED, 0.0, 0.06),
        "scaled": speed * _GAIN[:, None, None],
        "masked": np.where(((_ENTRY == "push") | (_ENTRY != "kick") & (_SIZE > 1))[None, :, None], speed, np.nan),
    }
    np.testing.assert_array_equal(result.data("unmasked"), ~np.isnan(expected["masked"]))
    np.testing.assert_array_equal(result.data("sensed"), _ENTRY == "sensed-velocity")
    for name, value in expected.items():
        assert result.data(name).dtype == np.float64, name
        np.testing.assert_allclose(result.data(name), value, rtol=1e-12, atol=1e-15, err_msg=name)

    fields = result.descriptor.variables
    assert fields["speed"].dims == _DIMS and fields["toward"].dims == (*_DIMS, "xy")
    assert fields["go"].dims == ("trial",)
    assert unit_of(fields["speed"].units).dimensions == unit_of("m/s").dimensions
    assert unit_of(fields["per_size"].units).dimensions == unit_of("1/s").dimensions
    assert (fields["toward"].space, fields["toward"].frame, fields["toward"].units) == ("free", "world", "m")
    assert unit_of(fields["direction"].units).dimensions == unit_of("1").dimensions
    np.testing.assert_array_equal(result.data("trial"), np.arange(_T))


@pytest.mark.parametrize(("formula", "refused"), [
    ("position + target", "points"),
    ("velocity + size", "dimensions"),
    ("speed + uniform(0, 1)", "random"),
    ("lag(speed, 1)", "along a trial"),
    ("missing * 2", "missing"),
    ("later * 2", "after"),
    ("entry == 'push'", 'Text is written in double quotes: "push"'),
    ("entry", "not text"),
    ('entry + "push"', "only compared"),
    ('entry == 1', "compared only with text"),
])
def test_a_refused_formula_is_a_problem_on_that_formula(tmp_path, formula, refused):
    """Caught: a sum of positions, a sum of a speed and a length, a draw or a value along a trial is evaluated, or the
    refusal reaches the author as exception text or on another setting."""
    with pytest.raises(OperationParametersInvalid) as raised:
        _compute(tmp_path, {"speed": "norm(velocity)", "bad": formula, "later": "1"})
    (failure,) = raised.value.failures
    assert failure.loc == ("values", "bad")
    assert refused in failure.message
    assert "Traceback" not in failure.message and "Error" not in failure.message


_VELOCITY_KEY = "'/v1/model/state/plant/effector~1velocity'"
_POSITION_KEY = "'/v1/model/state/plant/effector~1position'"


def test_a_planned_compute_is_typed_from_the_ports_it_reads():
    """Caught: a formula over an Evaluate's states or another Compute's vector cannot be typed at Plan, because the
    port lacks the size of xy, or a planned result's type, unit or space differs from the checked formula's, or a
    refusal is not placed on its formula."""
    project = _project()
    with editing(project, "velocity-analysis") as analysis:
        analysis["operations"]["compute"] = {
            "label": "Speeds", "operation": "feedbax.compute",
            "params": {"values": {
                "speed": f"norm({_VELOCITY_KEY})",
                "toward": f"'/v1/task/variable/target' - {_POSITION_KEY}",
                "relative": "speed / m",
            }, "names": {"m": {"input": "summary", "variable": "maximum"}}},
            "inputs": {"dataset": {"input": "states"}, "summary": {"element": "summarize", "product": "summary"}},
        }
        analysis["operations"]["direction"] = {
            "label": "Direction", "operation": "feedbax.compute",
            "params": {"values": {"direction": "toward / norm(toward)"}},
            "inputs": {"dataset": {"element": "compute", "product": "values"}},
        }
    plan = compile_project(project, application_registries())
    assert not plan.diagnostics, plan.diagnostics
    run = RunKey("default", "analyze", "default")
    port = plan.elements[ElementKey(run, "compute")].outputs["values"]
    speed, toward, relative = (port.variables[name] for name in ("speed", "toward", "relative"))
    assert "xy" not in speed.dims and toward.dims[-1] == "xy"
    assert (toward.space, unit_of(toward.units).dimensions) == ("free", unit_of("m").dimensions)
    assert unit_of(relative.units).dimensions == unit_of("1").dimensions
    direction = plan.elements[ElementKey(run, "direction")].outputs["values"].variables["direction"]
    assert direction.dims == toward.dims and direction.space == "free"

    with editing(project, "velocity-analysis") as analysis:
        analysis["operations"]["compute"]["params"]["values"]["toward"] = (
            f"'/v1/task/variable/target' + {_POSITION_KEY}"
        )
    plan = compile_project(project, application_registries())
    (problem,) = (problem for problem in plan.diagnostics if problem.element == "compute")
    assert problem.path.endswith("params.values.toward"), problem.path


def test_a_compute_runs_on_the_host_over_a_stored_rollout(inline_host, tmp_path):
    """Caught: the Host refuses a Compute's resolved output, or what it stores differs from the arithmetic on the
    rollout it read."""
    raw = rollout_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    task = raw["documents"]["simple-reaches-task"]["payload"]
    task["fixed_steps"] = 3
    task["epochs"]["move"]["end"]["length"] = "3 st"
    raw["steps"]["speeds"] = {
        "kind": "analyze", "label": "Speeds",
        "base": {"inline": {
            "inputs": {"states": {"kind": "dataset"}},
            "operations": {"compute": {
                "label": "Speed", "operation": "feedbax.compute",
                "params": {"values": {"speed": f"norm({_VELOCITY_KEY}) * 2"}},
                "inputs": {"dataset": {"input": "states"}},
            }},
        }},
        "inputs": {"states": {"step": "rollout"}},
    }
    registry = application_registries()
    folders = ProjectFolderService(tmp_path, registry)
    save_project(folders.root / "compute", Project.model_validate(raw))
    settled = folders.read_plan("compute", revision=None)
    jobs = JobService(inline_host, registry)
    ended_jobs = {}
    for name in ("rollout", "speeds"):
        (item,) = jobs.admit_plan(folders, settled, run_keys=(RunKey("default", name, "default"),), token=token(name)).items
        assert item.disposition == "admitted", item
        job = ended(inline_host, item.job_id)
        assert job["state"] == "succeeded", job["outcome"]
        ended_jobs[name] = item.job_id
    store = ImmutableArtifactBlobProvider(settled.store_path)
    view = SuccessView(store)
    velocity_key = _VELOCITY_KEY.strip("'")
    (values,) = view.read_attempt(ended_jobs["speeds"]).receipt.products["values"]
    with open_stored_dataset(store, dataset_member(values)) as result:
        assert result.descriptor.schema_id == "feedbax.analysis.compute.v1"
        speed = np.asarray(result.data("speed"))
    for item in view.read_attempt(ended_jobs["rollout"]).receipt.products["states"]:
        with open_stored_dataset(store, dataset_member(item)) as rollout:
            if velocity_key in rollout.descriptor.variables:
                velocity = np.asarray(rollout.data(velocity_key), dtype=np.float64)
    np.testing.assert_allclose(speed, np.sqrt(velocity[..., 0] ** 2 + velocity[..., 1] ** 2) * 2, rtol=1e-12)


@pytest.mark.parametrize("spelling", ["°", "deg"])
def test_an_input_in_degrees_gives_numbers_in_the_unit_its_result_states(tmp_path, spelling):
    """Caught: a value stored in degrees or centimetres is computed with as if it were in radians or metres, so a
    result's numbers are not in the unit its field states; or a field stored in a spelling a formula accepts for
    degrees is refused."""
    degrees = np.array([0.0, 90.0, 180.0, 270.0, 45.0])
    angles = Dataset.from_arrays({"heading": _field(degrees, ("trial",), units=spelling)}, schema_id="tests.angles")
    operation = application_registries().operations.resolve("feedbax.compute")
    params = operation.value.parameter_model.model_validate({"values": {
        "turned": "heading + 90°", "east": "cos(heading)", "reach": "size * 1",
    }, "names": {"size": {"input": "rollouts", "variable": "size"}}})
    (result,) = run_operation(
        operation, params, {}, {"dataset": angles, "rollouts": _ROLLOUTS},
        registry=application_registries(), artifacts=ImmutableArtifactBlobProvider(tmp_path),
    ).values()
    fields = result.descriptor.variables
    turned = np.asarray(result.data("turned")) * unit_of(fields["turned"].units).scale
    np.testing.assert_allclose(turned, (degrees + 90) * np.pi / 180)
    np.testing.assert_allclose(result.data("east"), np.cos(degrees * np.pi / 180), atol=1e-15)
    reach = np.asarray(result.data("reach")) * unit_of(fields["reach"].units).scale
    np.testing.assert_allclose(reach, _SIZE / 100)


def test_a_dimension_named_in_shape_is_part_of_each_value(tmp_path):
    """Caught: a norm over a layer's units is taken of each unit alone, or a dimension named in shape is still mapped
    over."""
    hidden = _rng.normal(size=(_R, _T, 3))
    units = Dataset.from_arrays({"hidden": _field(hidden, ("replicate", "trial", "unit"))}, schema_id="tests.hidden")
    operation = application_registries().operations.resolve("feedbax.compute")
    params = operation.value.parameter_model.model_validate({"values": {"size": "norm(hidden)"}, "shape": ["unit"]})
    (result,) = run_operation(
        operation, params, {}, {"dataset": units},
        registry=application_registries(), artifacts=ImmutableArtifactBlobProvider(tmp_path),
    ).values()
    assert result.descriptor.variables["size"].dims == ("replicate", "trial")
    np.testing.assert_allclose(result.data("size"), np.sqrt((hidden ** 2).sum(axis=-1)))
