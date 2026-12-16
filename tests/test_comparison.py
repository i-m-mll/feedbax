"""Two datasets compared variable by variable: what counts as equal, as within the tolerance, and as different."""

import numpy as np
import pytest

from feedbax.comparison import bounds_limit, compare
from feedbax.dataset import Dataset, Variable

TRIALS = np.array(["left", "right", "up", "down"])
TIME = np.arange(5)


def dataset(velocity, *, trials=TRIALS, extra=None, **names):
    """Velocity over (trial, time), with the trial names as a coordinate."""
    variables = {names.get("variable", "velocity"): Variable(np.asarray(velocity), (names.get("trial", "trial"), "time"))}
    coords = {"direction": Variable(np.asarray(trials), (names.get("trial", "trial"),))}
    return Dataset.from_arrays(variables | (extra or {}), coords=coords)


@pytest.fixture
def velocity():
    return np.random.default_rng(0).normal(size=(4, 5)) * 10 + 100


def by_name(result):
    return {item.name: item for item in result.fields}


def test_equal_outputs_agree_whatever_the_order_of_members_and_dimensions_and_the_precision(velocity):
    """Caught: members matched by position when coordinates say otherwise, or a transposed or narrower copy of the
    same numbers reported as different."""
    order = [2, 0, 3, 1]
    first = dataset(velocity.astype(np.float32).astype(np.float64))
    second = Dataset.from_arrays(
        {"velocity": Variable(velocity.astype(np.float32).T[:, order], ("time", "trial"))},
        coords={"direction": Variable(TRIALS[order], ("trial",))},
    )
    result = compare(first, second, tolerance=1e-9)
    assert result.passed
    assert [(item.name, item.by, item.members) for item in result.dimensions] == [("trial", "coordinates", 4), ("time", "position", 5)]
    assert by_name(result)["velocity"].relative == 0.0


@pytest.mark.parametrize(("change", "passes"), [(1e-10, True), (1e-4, False)])
def test_a_difference_within_the_tolerance_passes_and_one_beyond_it_fails_naming_the_cell(velocity, change, passes):
    """Caught: a tolerance taken relative to one cell or one side, a difference reported at the wrong member, or a
    failed comparison that reports success. The scale is the largest absolute value of either side."""
    changed = velocity.copy()
    changed[2, 3] += change
    scale = max(np.abs(velocity).max(), np.abs(changed).max())
    result = compare(dataset(velocity), dataset(changed, trials=TRIALS), tolerance=1e-9)
    item = by_name(result)["velocity"]
    assert result.passed is passes and item.passed is passes
    assert item.max_absolute == pytest.approx(change, rel=1e-3)
    assert item.relative == pytest.approx(change / scale, rel=1e-3)
    assert item.scale == pytest.approx(scale)
    assert item.cell == {"trial": 2, "time": 3} and item.members == {"trial": "up"}


def test_the_relative_difference_does_not_depend_on_which_output_is_first(velocity):
    changed = velocity * 1.001
    forward = by_name(compare(dataset(velocity), dataset(changed), tolerance=1e-9))["velocity"]
    backward = by_name(compare(dataset(changed), dataset(velocity), tolerance=1e-9))["velocity"]
    assert forward.relative == backward.relative and forward.scale == backward.scale


def test_the_map_renames_variables_dimensions_and_coordinates_and_an_unmapped_variable_fails_unless_ignored(velocity):
    """Caught: a renamed variable reported missing on both sides, or a variable only one output has passing silently."""
    old = Dataset.from_arrays(
        {"aligned_velocity": Variable(velocity, ("reach", "time")), "count": Variable(np.arange(4), ("reach",))},
        coords={"direction": Variable(TRIALS, ("reach",))},
    )
    new = dataset(velocity, variable="along")
    assert not compare(old, new, tolerance=1e-9).passed
    rename = {"aligned_velocity": "along", "reach": "trial"}
    unmapped = compare(old, new, rename=rename, tolerance=1e-9)
    assert not unmapped.passed
    assert {item.name: item.passed for item in unmapped.fields} == {"along": True, "direction": True, "count": False}
    assert compare(old, new, rename=rename, ignore=["count"], tolerance=1e-9).passed
    assert not compare(old, new, rename=rename | {"nothing": "x"}, ignore=["count"], tolerance=1e-9).passed


def test_members_without_identifying_coordinates_match_by_position_and_a_size_that_differs_fails(velocity):
    """Caught: members of a dimension with no coordinates silently truncated to the shorter side."""
    bare = Dataset.from_arrays({"velocity": Variable(velocity, ("trial", "time"))})
    result = compare(bare, bare, tolerance=1e-9)
    assert result.passed and [item.by for item in result.dimensions] == ["position", "position"]
    shorter = Dataset.from_arrays({"velocity": Variable(velocity[:3], ("trial", "time"))})
    result = compare(bare, shorter, tolerance=1e-9)
    assert not result.passed and by_name(result)["velocity"].problems and "trial" in result.problems[0]


def test_members_present_on_one_side_only_fail_and_the_rest_are_still_compared(velocity):
    """Caught: a missing member ignored because the members both have agree."""
    fewer = dataset(velocity[:3], trials=TRIALS[:3])
    result = compare(dataset(velocity), fewer, tolerance=1e-9)
    assert not result.passed and "'down'" in result.problems[0]
    assert by_name(result)["velocity"].passed and by_name(result)["velocity"].cells == 15


def test_a_dimension_of_size_one_on_one_side_is_dropped_and_any_other_extra_dimension_fails(velocity):
    """Caught: a squeezed dimension reported as a mismatch, or an extra dimension of several members squeezed away."""
    replicated = Dataset.from_arrays(
        {"velocity": Variable(velocity[None], ("replicate", "trial", "time"))},
        coords={"direction": Variable(TRIALS, ("trial",))},
    )
    result = compare(dataset(velocity), replicated, tolerance=1e-9)
    assert result.passed and [(item.name, item.side) for item in result.dropped] == [("replicate", "second")]
    several = Dataset.from_arrays(
        {"velocity": Variable(np.stack([velocity, velocity]), ("replicate", "trial", "time"))},
        coords={"direction": Variable(TRIALS, ("trial",))},
    )
    result = compare(dataset(velocity), several, tolerance=1e-9)
    assert not result.passed and "replicate" in result.problems[0]


def test_non_finite_values_agree_only_in_the_same_cells_and_integers_and_text_agree_only_exactly(velocity):
    """Caught: NaN equal to a number, an infinity of the other sign equal, and a count off by one inside a tolerance."""
    nan, inf = velocity.copy(), velocity.copy()
    nan[0, 0] = np.nan
    inf[0, 0], inf[1, 1] = np.inf, -np.inf
    assert compare(dataset(nan), dataset(nan), tolerance=1e-9).passed
    assert not compare(dataset(nan), dataset(velocity), tolerance=1e-9).passed
    assert compare(dataset(inf), dataset(inf), tolerance=1e-9).passed
    flipped = inf.copy()
    flipped[1, 1] = np.inf
    assert not compare(dataset(inf), dataset(flipped), tolerance=1e-9).passed

    counts = lambda values, words: dataset(velocity, extra={  # noqa: E731
        "count": Variable(np.array(values), ("trial",)), "note": Variable(np.array(words), ("trial",)),
    })
    same = counts([10**12, 2, 3, 4], ["a", "b", "c", "d"])
    assert compare(same, counts([10**12, 2, 3, 4], ["a", "b", "c", "d"]), tolerance=1e-9).passed
    off = compare(same, counts([10**12 + 1, 2, 3, 4], ["a", "b", "c", "x"]), tolerance=1e-3)
    assert {item.name: item.passed for item in off.fields if item.name in {"count", "note"}} == {"count": False, "note": False}
    assert by_name(off)["count"].members == {"trial": "left"} and by_name(off)["note"].members == {"trial": "down"}


DRAWS = 20_000


def interval(value, lower, upper, spread=None):
    """An observed value with an interval, one cell per trial."""
    variables = {name: Variable(np.asarray(data), ("trial",)) for name, data in
                 {"value": value, "lower": lower, "upper": upper, **({"standard_error": spread} if spread is not None else {})}.items()}
    return Dataset.from_arrays(variables, coords={"direction": Variable(TRIALS, ("trial",))})


@pytest.fixture
def estimates():
    """Values that reach 50 beside an interval of width 0.03: a tolerance relative to the largest value would pass any
    error in the narrow interval."""
    value = np.array([50.0, 2.0, 0.005, 1.0])
    lower = np.array([49.0, 1.0, -0.01, 1.0])
    upper = np.array([51.0, 3.0, 0.02, 1.0])
    return value, lower, upper, np.array([0.5, 0.5, 0.01, 0.0])


@pytest.mark.parametrize(("widths", "passes"), [(0.5, True), (2.0, False)])
def test_a_bound_passes_within_the_limit_for_its_draws_in_widths_of_the_interval_and_fails_beyond_it(estimates, widths, passes):
    """Caught: a bound held to the observed value's tolerance (1e-9), or to the largest value's scale, which would let
    any error in the narrow interval pass; and a limit that is not the one function of the draws."""
    value, lower, upper, spread = estimates
    shifted = upper.copy()
    shifted[2] += widths * bounds_limit(DRAWS) * 0.03
    result = compare(
        interval(value, lower, upper), interval(value, lower, shifted), tolerance=1e-9,
        bounds=[(("lower", "upper"), DRAWS)],
    )
    item = by_name(result)["upper"]
    assert item.passed is passes and result.passed is passes
    assert item.tolerance == bounds_limit(DRAWS) and "lower" in item.scaled_by and "upper" in item.scaled_by
    assert item.relative == pytest.approx(widths * bounds_limit(DRAWS) * 0.03 / (0.03 + widths * bounds_limit(DRAWS) * 0.03 / 2), rel=1e-6)
    assert item.cell == {"trial": 2} and item.scale == pytest.approx(0.03 + widths * bounds_limit(DRAWS) * 0.03 / 2)
    assert by_name(result)["lower"].passed and by_name(result)["value"].scaled_by != item.scaled_by


def test_the_observed_value_stays_at_the_ordinary_tolerance_and_a_cell_without_width_must_agree_at_it(estimates):
    """Caught: a bounds option that loosens the value beside it, and a cell of no width divided by zero or waved
    through at the bounds limit."""
    value, lower, upper, _ = estimates
    bounds = [(("lower", "upper"), DRAWS)]
    off = value * (1 + 1e-6)
    result = compare(interval(value, lower, upper), interval(off, lower, upper), tolerance=1e-9, bounds=bounds)
    assert {name: item.passed for name, item in by_name(result).items() if name != "direction"} == {
        "value": False, "lower": True, "upper": True,
    }
    flat = lower.copy()
    flat[3] = 1.0 + 1e-3
    moved = compare(interval(value, lower, upper), interval(value, flat, upper + [0, 0, 0, 1e-3]), tolerance=1e-9, bounds=bounds)
    assert not by_name(moved)["lower"].passed and "no width" in by_name(moved)["lower"].problems[0]
    assert compare(interval(value, lower, upper), interval(value, lower, upper), tolerance=1e-9, bounds=bounds).passed


@pytest.mark.parametrize(("share", "passes"), [(0.5, True), (2.0, False)])
def test_a_spread_made_from_draws_is_scaled_by_its_own_value(estimates, share, passes):
    """Caught: a standard error compared in absolute terms, so that a large one hides an error in a small one."""
    value, lower, upper, spread = estimates
    changed = spread.copy()
    changed[1] *= 1 + share * bounds_limit(DRAWS)
    result = compare(
        interval(value, lower, upper, spread), interval(value, lower, upper, changed), tolerance=1e-9,
        bounds=[(("standard_error",), DRAWS)],
    )
    item = by_name(result)["standard_error"]
    assert item.passed is passes and item.scaled_by == "its own value"
    assert item.cell == {"trial": 1} and item.tolerance == bounds_limit(DRAWS)


def test_bounds_that_name_no_field_or_one_twice_fail(estimates):
    value, lower, upper, _ = estimates
    both = interval(value, lower, upper)
    assert not compare(both, both, tolerance=1e-9, bounds=[(("lower", "top"), DRAWS)]).passed
    assert not compare(both, both, tolerance=1e-9, bounds=[(("lower", "upper"), DRAWS), (("upper",), DRAWS)]).passed
