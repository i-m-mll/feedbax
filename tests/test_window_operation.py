"""Window at an event against a loop over members written in the test."""

import numpy as np
import pytest

from feedbax.analysis.operation_inputs import OperationParametersInvalid
from feedbax.builtins.window_operation import WindowParameters, window_at_event
from feedbax.dataset import Dataset, Variable

STEPS, DT, TRIALS = 40, 0.01, 6


def _data(seed=0):
    rng = np.random.default_rng(seed)
    command = rng.normal(size=(3, TRIALS, STEPS, 2))
    first = np.array([0.0, 5.0, 12.0, np.nan, 37.0, 20.0])
    onset = np.array([0.0, 0.05, 0.12, np.nan, 0.37, 0.2]) + 0.002
    dataset = Dataset.from_arrays(
        {
            "command": Variable(command, ("replicate", "trial", "sample", "xy"), dtype="float", units="N"),
            "gain": Variable(rng.normal(size=(3, TRIALS)), ("replicate", "trial"), dtype="float"),
            "code": Variable(np.arange(TRIALS * STEPS).reshape(TRIALS, STEPS), ("trial", "sample"), dtype="int"),
            "first": Variable(first, ("trial",), dtype="float"),
            "onset": Variable(onset, ("trial",), dtype="float", units="s"),
        },
        coords={"sample": Variable(np.arange(STEPS) * DT, ("sample",), dtype="float", units="s")},
        schema_id="tests.window",
    )
    return dataset, command, first, onset


def _expected(command, first, offsets):
    out = np.full((3, TRIALS, len(offsets), 2), np.nan)
    for t in range(TRIALS):
        for k, offset in enumerate(offsets):
            at = first[t] + offset
            if not np.isnan(at) and 0 <= at < STEPS:
                out[:, t, k] = command[:, t, int(at)]
    return out


def test_each_member_is_windowed_from_its_own_event_and_leaves_nan_outside_the_samples():
    dataset, command, first, _ = _data()
    result = window_at_event(dataset, WindowParameters(time="sample", event="first", first=-2, samples=5, variables=("command", "gain")))
    np.testing.assert_array_equal(result.data("command"), _expected(command, first, range(-2, 3)))
    assert result.descriptor.variables["command"].dims == ("replicate", "trial", "offset", "xy")
    assert set(result.descriptor.variables) == {"command", "gain"}
    np.testing.assert_array_equal(result.data("offset"), np.arange(-2, 3))
    np.testing.assert_array_equal(result.data("gain"), dataset.data("gain"))
    times = result.data("sample")
    assert result.descriptor.coords["sample"].dims == ("trial", "offset")
    for t in range(TRIALS):
        for k, offset in enumerate(range(-2, 3)):
            at = first[t] + offset
            valid = not np.isnan(at) and 0 <= at < STEPS
            assert (times[t, k] == int(at) * DT) if valid else np.isnan(times[t, k])


def test_an_event_stated_in_time_is_the_nearest_sample_and_refused_when_further_than_half_a_step():
    dataset, command, first, onset = _data()
    result = window_at_event(dataset, WindowParameters(time="sample", event="onset", measured_in="sample", samples=3, variables=("command",)))
    np.testing.assert_array_equal(result.data("command"), _expected(command, first, range(3)))
    off = Variable(np.where(np.isnan(onset), np.nan, onset + 1.0), ("trial",), dtype="float", units="s")
    moved = Dataset.from_arrays(
        {name: Variable(dataset.data(name), dataset.descriptor.variables[name].dims, dtype=dataset.descriptor.variables[name].dtype)
         for name in ("command",)} | {"onset": off},
        coords={"sample": Variable(dataset.data("sample"), ("sample",), dtype="float")}, schema_id="tests.window",
    )
    with pytest.raises(OperationParametersInvalid, match="half a step"):
        window_at_event(moved, WindowParameters(time="sample", event="onset", measured_in="sample", samples=3))


def test_a_window_that_leaves_the_samples_is_refused_for_a_variable_that_holds_no_nan():
    dataset, _, _, _ = _data()
    with pytest.raises(OperationParametersInvalid):
        window_at_event(dataset, WindowParameters(time="sample", event="first", samples=5, variables=("code",)))
    inside = window_at_event(dataset.__class__.from_arrays(
        {"code": Variable(dataset.data("code"), ("trial", "sample"), dtype="int"),
         "first": Variable(np.array([0, 5, 12, 3, 20, 30]), ("trial",), dtype="int")}, schema_id="tests.window",
    ), WindowParameters(time="sample", event="first", samples=5))
    expected = np.stack([np.arange(5) + t * STEPS + start for t, start in enumerate([0, 5, 12, 3, 20, 30])])
    np.testing.assert_array_equal(inside.data("code"), expected)
