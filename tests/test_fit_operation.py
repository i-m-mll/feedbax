"""Fit against least squares written plainly in the test."""

import numpy as np
import pytest

from feedbax.analysis.operation_inputs import OperationParametersInvalid
from feedbax.dataset import Dataset, Variable
from tests.support.application_registry import application_registries


def _fit(dataset, **settings):
    run = application_registries().operations.resolve("feedbax.fit")
    return run.defining_object(dataset, run.value.parameter_model.model_validate(settings))


def _dataset(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(1, 5, (3, 8))
    x[2, :] = 0.1
    y = 2.0 - 3.0 * x[None] + 0.1 * rng.normal(size=(4, 3, 8))
    y[1, 0, 2] = np.nan
    y[2, 1, :7] = np.nan
    return Dataset.from_arrays(
        {
            "y": Variable(y, ("replicate", "group", "point"), dtype="float", units="m"),
            "x": Variable(x, ("group", "point"), dtype="float"),
        },
        coords={"group": Variable(np.array(["a", "b", "c"]), ("group",))},
        schema_id="tests.fit",
    ), x, y


def test_fit_is_least_squares_among_present_points_and_nan_without_a_line():
    dataset, x, y = _dataset()
    result = _fit(dataset, y="y", x="x", over="point")
    assert result.descriptor.variables["slope"].dims == ("replicate", "group")
    assert result.descriptor.variables["intercept"].units == "m"
    np.testing.assert_array_equal(result.data("group"), ["a", "b", "c"])
    for r in range(4):
        for g in range(3):
            keep = ~np.isnan(y[r, g])
            assert result.data("count")[r, g] == keep.sum()
            if keep.sum() < 2 or np.ptp(x[g][keep]) == 0:
                assert np.isnan(result.data("slope")[r, g]) and np.isnan(result.data("intercept")[r, g])
                continue
            slope, intercept = np.polyfit(x[g][keep], y[r, g][keep], 1)
            np.testing.assert_allclose(result.data("slope")[r, g], slope, rtol=1e-10)
            np.testing.assert_allclose(result.data("intercept")[r, g], intercept, rtol=1e-10)


def test_fit_refuses_a_dimension_that_one_variable_lacks():
    dataset, _, _ = _dataset()
    with pytest.raises(OperationParametersInvalid):
        _fit(dataset, y="y", x="x", over="replicate")


def test_x_may_be_a_coordinate_broadcast_by_dimension_name():
    rng = np.random.default_rng(1)
    level = np.array([0.5, 1.0, 2.0, 4.0])
    y = 1.0 + 2.0 * level[None, :] + 0.05 * rng.normal(size=(3, 4))
    dataset = Dataset.from_arrays(
        {"y": Variable(y, ("replicate", "level"), dtype="float")},
        coords={"level": Variable(level, ("level",), dtype="float")}, schema_id="tests.fit",
    )
    result = _fit(dataset, y="y", x="level", over="level")
    for r in range(3):
        slope, intercept = np.polyfit(level, y[r], 1)
        np.testing.assert_allclose([result.data("slope")[r], result.data("intercept")[r]], [slope, intercept], rtol=1e-10)


def test_a_slope_states_the_units_of_y_over_x_where_both_are_read():
    dataset, _, _ = _dataset()
    assert _fit(dataset, y="y", x="x", over="point").descriptor.variables["slope"].units is None
    metres_over_seconds = Dataset.from_arrays(
        {
            "y": Variable(dataset.data("y"), ("replicate", "group", "point"), dtype="float", units="m"),
            "x": Variable(dataset.data("x"), ("group", "point"), dtype="float", units="s"),
        },
        schema_id="tests.fit",
    )
    result = _fit(metres_over_seconds, y="y", x="x", over="point")
    assert result.descriptor.variables["slope"].units == "m/s"
    assert result.descriptor.variables["intercept"].units == "m"
