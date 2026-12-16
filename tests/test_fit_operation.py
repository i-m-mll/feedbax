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


def _counts(points: int, draws: int, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    counts = np.zeros((draws, points), dtype=np.int64)
    counts[0] = 1
    np.add.at(counts, (np.arange(1, draws)[:, None], rng.integers(0, points, (draws - 1, points))), 1)
    counts[1] = 0
    counts[1, :2] = 3
    return counts


def test_fit_with_counts_equals_fit_over_the_points_gathered():
    """Caught: weights that differ from repeating a point, a NaN point counted, a draw of one distinct x given a
    slope, or draws placed other than first."""
    dataset, x, y = _dataset()
    counts = _counts(x.shape[1], 30)
    weighted = Dataset.from_arrays(
        {name: Variable(dataset.data(name), dataset.descriptor.variables[name].dims, dtype="float") for name in ("y", "x")},
        coords={
            "group": Variable(np.array(["a", "b", "c"]), ("group",)),
            "counts": Variable(counts, ("resample", "point"), dtype="int", counts="point"),
        },
        schema_id="tests.fit",
    )
    result = _fit(weighted, y="y", x="x", over="point")
    assert result.descriptor.variables["slope"].dims == ("resample", "replicate", "group")
    for draw in range(len(counts)):
        members = np.repeat(np.arange(x.shape[1]), counts[draw])
        gathered = Dataset.from_arrays(
            {"y": Variable(y[..., members], ("replicate", "group", "point"), dtype="float"),
             "x": Variable(x[..., members], ("group", "point"), dtype="float")},
            schema_id="tests.fit",
        )
        expected = _fit(gathered, y="y", x="x", over="point")
        for name in ("slope", "intercept", "count"):
            np.testing.assert_allclose(result.data(name)[draw], expected.data(name), rtol=1e-9, atol=1e-12)


def _held_out_reference(features, sign, fold, held, ridge):
    """rlrmp3.responses.held_out_accuracy's fit for one fold, copied: the ridge weights and the prediction's offset."""
    train = fold != held
    mean = features[train].mean(0)
    x = features[train] - mean
    scale = np.trace(x.T @ x) / x.shape[1]
    weights = np.linalg.solve(
        x.T @ x + ridge * max(scale, 1e-12) * np.eye(x.shape[1]), x.T @ (sign[train] - sign[train].mean()),
    )
    return weights, sign[train].mean() - mean @ weights


def test_ridge_on_each_fitting_part_equals_the_closed_form_of_held_out_accuracy():
    """Caught: a penalty scaled other than by the features' mean centred sum of squares, a penalised intercept, or a
    fold's held-out trials weighed in its fit."""
    rng = np.random.default_rng(4)
    trials, units, folds, ridge = 60, 12, 5, 0.1
    sign = np.where(rng.random(trials) < 0.5, -1.0, 1.0)
    features = rng.normal(size=(trials, units)) + 0.4 * sign[:, None] * rng.normal(size=units)
    fold = np.empty(trials, dtype=int)
    for value in (-1, 1):
        members = np.flatnonzero(sign == value)
        fold[members] = np.arange(members.size) % folds
    fitting = (fold[None] != np.arange(folds)[:, None]).astype(np.int64)
    dataset = Dataset.from_arrays(
        {"sign": Variable(sign, ("trial",), dtype="float"), "hidden": Variable(features, ("trial", "unit"), dtype="float")},
        coords={"fitting": Variable(fitting, ("fold", "trial"), dtype="int", counts="trial")},
        schema_id="tests.fit",
    )
    result = _fit(dataset, y="sign", x="hidden", over="trial", method="ridge", features="unit", penalty=ridge)
    assert result.descriptor.variables["coefficients"].dims == ("fold", "unit")
    for held in range(folds):
        weights, intercept = _held_out_reference(features, sign, fold, held, ridge)
        np.testing.assert_allclose(result.data("coefficients")[held], weights, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(result.data("intercept")[held], intercept, rtol=1e-9, atol=1e-12)
        assert result.data("count")[held] == (fold != held).sum()


@pytest.mark.parametrize("settings", [
    {"method": "ridge", "penalty": 0.1},
    {"method": "ridge", "features": "point", "penalty": 0.1},
    {"method": "ridge", "features": "group"},
    {"penalty": 0.1},
], ids=["no features", "features is over", "no penalty", "penalty on a line"])
def test_ridge_settings_are_refused_where_they_do_not_make_a_ridge_map(settings):
    dataset, _, _ = _dataset()
    with pytest.raises(OperationParametersInvalid):
        _fit(dataset, y="y", x="x", over="point", **settings)
