"""Two datasets compared variable by variable: what counts as equal, as within the tolerance, and as different."""

import numpy as np
import pytest

from feedbax.comparison import compare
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
