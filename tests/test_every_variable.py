"""Summarize and Difference with no `variable` read every float variable of their input at once."""

import numpy as np

from feedbax.analysis.operation_inputs import dataset_port
from feedbax.builtins.summary_operations import DifferenceParameters, SummaryParameters
from feedbax.contracts.operation import DatasetPort
from feedbax.dataset import Dataset, Variable
from feedbax.host.operation_runtime import run_operation
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from tests.support.application_registry import application_registries

_REPLICATES, _TRIALS, _TIME = 3, 7, 5


def _measures(seed: int = 0) -> Dataset:
    """Three float variables with different dimensions and units, an int and a text variable, NaN trials."""
    rng = np.random.default_rng(seed)
    speed = rng.normal(size=(_REPLICATES, _TRIALS, _TIME))
    speed[1, 2, :] = np.nan
    cost = rng.normal(size=(_REPLICATES, _TRIALS))
    cost[0, 4] = np.nan
    return Dataset.from_arrays(
        {
            "speed": Variable(speed, ("replicate", "trial", "time"), units="m/s"),
            "cost": Variable(cost, ("replicate", "trial"), units="J"),
            "bias": Variable(rng.normal(size=(_TRIALS, _REPLICATES)), ("trial", "replicate"), units="J"),
            "attempts": Variable(rng.integers(0, 9, size=(_REPLICATES, _TRIALS)), ("replicate", "trial"), dtype="int"),
            "note": Variable(np.full((_REPLICATES, _TRIALS), "x"), ("replicate", "trial")),
            "setpoint": Variable(rng.normal(size=(_TIME,)), ("time",)),
        },
        coords={
            "trial": Variable(np.arange(_TRIALS), ("trial",), dtype="int"),
            "phase": Variable(np.array(["go", "stop", "go", "go", "stop", "go", "stop"]), ("trial",)),
        },
        schema_id="tests.measures",
    )


def _port(data: Dataset) -> DatasetPort:
    return dataset_port(data, selected=data.descriptor.variables, selected_coordinates=data.descriptor.coords)


def _run(tmp_path, key: str, params, data: Dataset) -> tuple[Dataset, DatasetPort]:
    application = application_registries()
    operation = application.operations.resolve(key)
    planned = operation.value.resolve_output({"dataset": _port(data)}, params)
    assert isinstance(planned, DatasetPort)
    (output,) = run_operation(
        operation, params, {}, {"dataset": data}, registry=application, artifacts=ImmutableArtifactBlobProvider(tmp_path),
    ).values()
    return output, planned


def _numpy_summary(values: np.ndarray, axis: int | tuple[int, ...], ddof: int) -> dict[str, np.ndarray]:
    count = np.sum(~np.isnan(values), axis=axis)
    mean = np.nanmean(values, axis=axis)
    sd = np.sqrt(np.nansum((values - np.nanmean(values, axis=axis, keepdims=True)) ** 2, axis=axis) / (count - ddof))
    return {"mean": mean, "standard_deviation": sd, "standard_error": sd / np.sqrt(count), "count": count}


def test_summary_of_every_float_variable_stacks_them_along_a_variable_dimension(tmp_path):
    data = _measures()
    params = SummaryParameters(over=("replicate", "trial"), ddof=1)
    output, planned = _run(tmp_path, "feedbax.summarize", params, data)
    assert list(output.data("variable")) == ["speed", "cost", "bias"]
    for name, field in planned.variables.items():
        assert output.descriptor.variables[name] == field
    assert planned.variables["mean"].dims == ("variable", "time")
    assert planned.variables["mean"].units is None
    speed = np.asarray(data.data("speed"))
    cost = np.asarray(data.data("cost"))[..., None] * np.ones(_TIME)
    bias = np.asarray(data.data("bias")).T[..., None] * np.ones(_TIME)
    stacked = np.stack([speed, cost, bias])
    expected = _numpy_summary(stacked.transpose(0, 3, 1, 2).reshape(3, _TIME, -1), axis=-1, ddof=1)
    for name in ("mean", "standard_deviation", "standard_error"):
        np.testing.assert_allclose(output.data(name), expected[name], rtol=1e-10)
    np.testing.assert_array_equal(output.data("count"), expected["count"])


def test_summary_of_every_float_variable_by_a_coordinate_matches_numpy_per_group(tmp_path):
    data = _measures(seed=1)
    params = SummaryParameters(over=("trial",), by=("phase",), ddof=0)
    output, _ = _run(tmp_path, "feedbax.summarize", params, data)
    phase = np.asarray(data.data("phase"))
    assert output.descriptor.variables["mean"].dims == ("variable", "replicate", "time", "phase")
    groups = list(output.data("phase"))
    assert groups == ["go", "stop"]
    speed = np.asarray(data.data("speed"))
    cost = np.asarray(data.data("cost"))
    bias = np.asarray(data.data("bias")).T
    for index, label in enumerate(groups):
        chosen = phase == label
        np.testing.assert_allclose(output.data("mean")[0, :, :, index], np.nanmean(speed[:, chosen], axis=1))
        np.testing.assert_allclose(output.data("mean")[1, :, 0, index], np.nanmean(cost[:, chosen], axis=1))
        np.testing.assert_allclose(output.data("maximum")[2, :, 0, index], np.max(bias[:, chosen], axis=1))
        np.testing.assert_array_equal(output.data("count")[1, :, 0, index], np.sum(~np.isnan(cost[:, chosen]), axis=1))


def test_summary_without_a_variable_over_a_single_qualifying_variable_is_that_variables_summary(tmp_path):
    data = Dataset.from_arrays(
        {"speed": Variable(np.array([[1., 3.], [5., 9.]]), ("model", "trial")),
         "label": Variable(np.array(["a", "b"]), ("model",))},
        schema_id="tests.one",
    )
    every, _ = _run(tmp_path, "feedbax.summarize", SummaryParameters(over=("trial",), ddof=1), data)
    named, _ = _run(tmp_path, "feedbax.summarize", SummaryParameters(variable="speed", over=("trial",), ddof=1), data)
    assert every.descriptor.variables["mean"].dims == ("model",)
    for name in ("mean", "standard_deviation", "count"):
        np.testing.assert_array_equal(every.data(name), named.data(name))


def test_summary_without_a_variable_refuses_an_input_with_nothing_to_reduce():
    application = application_registries()
    operation = application.operations.resolve("feedbax.summarize")
    port = _port(_measures())
    planned = operation.value.resolve_output(
        {"dataset": port}, SummaryParameters(over=("condition",), ddof=1),
    )
    assert isinstance(planned, tuple) and planned[0].loc == ("over",)


def test_difference_of_every_float_variable_keeps_each_variable_under_its_name(tmp_path):
    rng = np.random.default_rng(2)
    fields = {
        "speed": Variable(rng.normal(size=(_REPLICATES, _TRIALS, _TIME)), ("replicate", "trial", "time"), units="m/s"),
        "cost": Variable(rng.normal(size=(_REPLICATES, _TRIALS)), ("replicate", "trial"), units="J"),
        "setpoint": Variable(rng.normal(size=(_TIME,)), ("time",)),
    }
    data = Dataset.from_arrays(
        fields, coords={
            "arm": Variable(np.array(["x", "y", "base", "z", "w", "v", "u"]), ("trial",)),
            "tag": Variable(np.arange(_TRIALS), ("trial",)),
        },
        schema_id="tests.measures",
    )
    params = DifferenceParameters(baseline={"coordinate": "arm", "value": "base"})
    output, planned = _run(tmp_path, "feedbax.difference", params, data)
    assert set(planned.variables) == set(output.descriptor.variables) == {"speed", "cost"}
    for name in ("speed", "cost"):
        values = np.asarray(data.data(name))
        np.testing.assert_allclose(output.data(name), values - values[:, 2:3])
        assert output.descriptor.variables[name] == planned.variables[name]
        assert output.descriptor.variables[name].units == fields[name].units


def test_fields_read_by_the_form_without_a_variable_is_every_float_variable():
    application = application_registries()
    summarize = application.operations.resolve("feedbax.summarize").value
    port = _port(_measures())
    params = summarize.parameter_model.model_validate({"over": ["trial"], "ddof": 1})
    (read,) = summarize.fields_read(params, {"dataset": port}, {"summary": {"mean"}}).values()
    assert read is not None and {"speed", "cost", "bias"} <= read
    assert not read & {"attempts", "note"}
    named = summarize.parameter_model.model_validate({"variable": "cost", "over": ["trial"], "ddof": 1})
    (read,) = summarize.fields_read(named, {"dataset": port}, {"summary": {"mean"}}).values()
    assert read is not None and "cost" in read and "speed" not in read
