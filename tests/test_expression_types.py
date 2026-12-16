"""Formulas over stored variables: their types, units and spaces, and one evaluation in NumPy and JAX."""

from hypothesis import given, strategies as st
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from feedbax.contracts.expression_check import Checked, check
from feedbax.contracts.expression_text import ParsedField, parse
from feedbax.contracts.expression_units import UNITS, canonical_unit, unit_of
from feedbax.contracts.expression_values import (
    DIMENSIONLESS, LENGTH, TIME, Dimensions, Level, ProblemCode, ScopedValue, Site, ValueBase, ValueType,
)
from feedbax.contracts.rollout_dataset import rollout_signal_field
from feedbax.contracts.task_document import VALUE_TYPES
from feedbax.expression_arrays import array_formula
from feedbax.expression_builtins import builtin_functions
from feedbax.expression_compile import Compiled, Inputs, compile_expression


FUNCTIONS = builtin_functions()
FORCE = UNITS["N"].dimensions
_REAL = ValueBase.REAL
TYPES = dict(VALUE_TYPES) | {
    "Command": ValueType(base=_REAL, shape=(2,), dimensions=FORCE, space="free"),
    "Size": ValueType(base=_REAL, dimensions=FORCE),
    "Level": ValueType(base=_REAL),
    "Flag": ValueType(base=ValueBase.BOOLEAN),
    "Index": ValueType(base=ValueBase.INTEGER),
    "Duration": ValueType(base=_REAL, dimensions=TIME),
}
NAMES = {
    "p": "Point", "q": "Point", "offset": "Displacement", "velocity": "Velocity", "c": "Command", "d": "Command",
    "size": "Size", "level": "Level", "flag": "Flag", "i": "Index", "duration": "Duration",
}


def _drawn(rng: np.random.Generator, base: ValueBase, shape: tuple[int, ...]) -> np.ndarray:
    if base is ValueBase.REAL:
        return rng.uniform(0.1, 1.0, shape)
    if base is ValueBase.INTEGER:
        return rng.integers(-2, 2, shape)
    return rng.random(shape) > 0.5


def scope(expected: ValueType | None = None) -> Site:
    names = tuple(ScopedValue(id=name, name=name, type=TYPES[kind], level=Level.RUN) for name, kind in NAMES.items())
    return Site(expected=expected, finest=Level.RUN, names=names, structural=True)


def checked(text: str, expected: ValueType | None = None) -> Checked | tuple:
    site = scope(expected)
    parsed = parse(text, site, FUNCTIONS)
    assert isinstance(parsed, ParsedField), parsed
    return check(parsed.value, site, FUNCTIONS)


def inferred(text: str) -> ValueType:
    result = checked(text)
    assert isinstance(result, Checked), (text, result)
    return result.root.type


def refusal(text: str):
    (problem,) = checked(text)
    return problem.code, problem.path


def test_a_formula_has_a_type_with_no_type_expected():
    """Caught: a formula is typed against a destination it does not have, or the inferred type loses its unit."""
    assert inferred("norm(c) / size") == ValueType(base=_REAL)
    assert inferred("c * 2") == TYPES["Command"]
    assert inferred("flag and level > 0.5") == ValueType(base=ValueBase.BOOLEAN)
    assert inferred("i + 1") == ValueType(base=ValueBase.INTEGER)


def test_two_points_are_not_added_and_a_point_is_not_taken_from_a_free_vector():
    """Caught: a sum of positions, which depends on where the origin is, is accepted as a value."""
    assert refusal("p + q") == (ProblemCode.TYPE_MISMATCH, ("args", 1))
    assert refusal("offset - p") == (ProblemCode.TYPE_MISMATCH, ("args", 1))
    assert inferred("p - q").space == "free"
    assert inferred("p + offset").space == "point"
    assert inferred("p - offset").space == "point"


def test_a_free_vector_stays_free_when_scaled_divided_or_negated():
    """Caught: the direction from one point to another, or a velocity times a duration, loses its space, so a raw
    position would be accepted where a free vector is required."""
    direction = inferred("(q - p) / norm(q - p)")
    assert (direction.space, direction.dimensions) == ("free", DIMENSIONLESS)
    assert inferred("velocity * duration") == TYPES["Displacement"]
    assert inferred("duration * velocity") == TYPES["Displacement"]
    assert inferred("-offset") == TYPES["Displacement"]
    assert isinstance(checked("p + velocity * duration", TYPES["Point"]), Checked)
    assert isinstance(checked("(q - p) / 2", TYPES["Displacement"]), Checked)


def test_a_whole_number_power_raises_the_unit():
    """Caught: the square of a quantity with units is refused, or is typed with the base's unit."""
    assert inferred("size ** 2").dimensions == FORCE.raised(2)
    assert inferred("duration ** -1").dimensions == Dimensions(time=-1)
    assert inferred("sqrt(size ** 2)").dimensions == FORCE
    assert isinstance(checked("2 ** 2", ValueType(base=_REAL, dimensions=LENGTH.raised(2))), Checked)
    assert refusal("size ** 0.5")[0] == ProblemCode.UNIT_MISMATCH
    assert refusal("size ** level")[0] == ProblemCode.UNIT_MISMATCH


@given(st.lists(st.integers(-4, 4), min_size=8, max_size=8))
def test_every_unit_has_a_spelling_that_reads_back(exponents):
    """Caught: a result whose unit has no registered name is stored without units, and so reads as unknown."""
    dimensions = Dimensions(**dict(zip(Dimensions.model_fields, exponents, strict=True)))
    spelled = canonical_unit(dimensions)
    assert spelled is not None
    assert unit_of(spelled).dimensions == dimensions
    assert unit_of(spelled).scale == 1


def test_a_spelled_unit_reads_as_its_dimensions_and_scale():
    assert canonical_unit(LENGTH.raised(2)) == "m^2"
    assert canonical_unit(LENGTH.combine(TIME, -2)) == "m/s^2"
    assert unit_of("cm/s").dimensions == LENGTH.combine(TIME, -1)
    assert unit_of("cm/s").scale == pytest.approx(0.01)
    assert unit_of("N*m") == UNITS["N*m"]
    assert unit_of("furlong") is None
    assert unit_of("deg") == unit_of("°")
    assert unit_of("deg/s").scale == pytest.approx(unit_of("°").scale)


_FORMULAS = (
    "norm(c) / size", "p - q", "dist(p, q)", "sqnorm(p - q)", "c / size * 2", "q - p * 0.5",
    "index(c, 0) + index(c, i)", "c[0..1]", "vector(size, 2 N)", "[size, 0 N..2 N]", "polar(size, 30°)",
    "(level + 1) ** 2", "size ** 2", "clip(level, 0.2, 0.8) % 0.3", "sigmoid(level) + softplus(level)",
    "where(level > 0.3 and not flag, abs(size), -size)", "min(size, 2 N) == 2 N", "dot(c, d)", "cross(c, d)",
    "huber(c)", "pi * level", "atan2(c[1], c[0])", "sin(level * 1 rad) + exp(level)", "norm(c) / size > 1",
    "i + 1", "2", "(q - p) / norm(q - p)",
)


@pytest.mark.parametrize("text", _FORMULAS)
def test_numpy_over_every_member_gives_jaxs_value_for_each(text):
    """Caught: a function reduces or indexes across members instead of within one, or has no NumPy form."""
    result = checked(text)
    assert isinstance(result, Checked), result
    members = (3, 4)
    rng = np.random.default_rng(0)
    arrays = {}
    for name, kind in NAMES.items():
        kind = TYPES[kind]
        shape = (*kind.shape, *members)
        arrays[name] = _drawn(rng, kind.base, shape)
    arrays["size"] = arrays["size"][:, :1]  # a name that does not vary along one of the batch axes
    evaluate = array_formula(result, FUNCTIONS)
    assert callable(evaluate), evaluate
    batched = np.broadcast_to(
        evaluate(arrays, xp=np, batch=2), (*result.root.type.shape, *members),
    )
    if result.root.type.base == _REAL:
        assert batched.dtype == np.float64

    compiled = compile_expression(result.tree, scope(), FUNCTIONS, field_address=("compute",))
    assert isinstance(compiled, Compiled), compiled
    key = jax.random.key(0)
    for member in np.ndindex(*members):
        values = {
            name: jnp.asarray(np.broadcast_to(array, (*array.shape[:array.ndim - 2], *members))[(..., *member)])
            for name, array in arrays.items()
        }
        inputs = Inputs(compiled.parameters, values, key, key)
        state = compiled.with_trial(inputs, compiled.evaluate_run(inputs))
        expected = compiled.evaluate_step(inputs, state)[0].value
        np.testing.assert_allclose(batched[(..., *member)], expected, rtol=2e-6, atol=1e-6, err_msg=text)


def test_a_formula_over_arrays_refuses_a_value_in_steps():
    result = checked("duration + 3 st")
    (problem,) = array_formula(result, FUNCTIONS)
    assert (problem.code, problem.path) == (ProblemCode.OUT_OF_SCOPE, ("args", 1))


def test_a_task_signal_states_its_space():
    """Caught: a Task's target position is accepted where a free vector is required, because its field states no
    space."""
    for kind in ("Point", "Displacement", "Velocity"):
        _, field = rollout_signal_field("target", TYPES[kind], ("condition",))
        assert field.space == TYPES[kind].space


def test_a_planned_evaluate_states_state_spaces_and_element_sizes(tmp_path):
    """Caught: a formula over the Model's command cannot be typed at Plan, because the size of its components is not
    on the port, or a position state reads as a free vector."""
    from feedbax.contracts.project import Project
    from feedbax.web.services.project_folder import ProjectFolderService
    from tests.support.application_registry import application_registries
    from tests.support.saved_project import save_project
    from tests.support.saved_update_series import definition

    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    save_project(folders.root / "series", Project.model_validate(definition([{"every": 2}])))
    plan = folders.read_plan("series", revision=None)
    (run,) = (run for run in plan.plan.runs if run.key.step == "baseline")
    port = run.dataset_port
    states = {key.rsplit("/", 1)[-1]: field for key, field in port.variables.items() if "/state/plant/" in key}
    assert states["effector~1position"].space == "point"
    assert states["effector~1velocity"].space == "free"
    (command,) = (field for key, field in port.variables.items() if '"port":"command"' in key)
    assert port.element_sizes[command.dims[-1]] == 2
    assert port.element_sizes["xy"] == 2
