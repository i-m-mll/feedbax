"""Built-in operations over saved Evaluate dataset products."""

from typing import Annotated

import numpy as np
import pytest
from pydantic import ValidationError

from feedbax.analysis.operations import DatasetOutput, OperationDeclaration, OperationRegistry
from feedbax.builtins.operations import (
    AlignedVelocityParameters,
    aligned_velocity,
)
from feedbax.analysis.operation_inputs import OperationParametersInvalid, dataset_port
from feedbax.builtins.summary_operations import DifferenceParameters, PeakParameters, SummaryParameters, difference, peak
from feedbax.contracts.dataset import TrialFigureTime
from feedbax.contracts.operation import DatasetInputPort, DatasetPort
from feedbax.host.operation_runtime import run_operation
from feedbax.dataset import Dataset, Variable
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import open_dataset, publish_dataset
from feedbax.application.composition import load_application
from feedbax.persistence.canonical_evaluate import RAW_STATES_SCHEMA, state_key
from feedbax.plugins.declarations import DistributionSource


_POSITION = state_key("plant", "effector/position")
_VELOCITY = state_key("plant", "effector/velocity")
_TARGET = "/v1/task/output/reach_target"
_PARAMETERS = AlignedVelocityParameters(position=_POSITION, velocity=_VELOCITY, target=_TARGET)


def _states(*, changing_target=False, conditions=("control", "perturbed")):
    members = ("checkpoint", "condition", "trial")
    state_axes = (*members, "state_time", "xy")
    transition_axes = (*members, "transition", "xy")
    position = np.full((2, 2, 3, 3, 2), 0.5, dtype=np.float32)
    position[..., 1:, :] += 1.0
    velocities = np.arange(position.size, dtype=np.float32).reshape(position.shape) / 4
    directions = np.broadcast_to(np.array([[1, 0], [0, -1], [-1, 0]], np.float32), (2, 2, 3, 2))
    target = np.repeat((position[..., 0, :] + directions)[..., None, :], 2, axis=-2)
    if changing_target:
        target[..., 0, :] = position[..., 0, :]
    time = np.array([0, 0.01, 0.02], dtype=np.float64)
    dataset = Dataset.from_arrays(
        {
            _POSITION: Variable(position, state_axes, units="m", frame="world"),
            _VELOCITY: Variable(velocities, state_axes, units="m/s", frame="world"),
            _TARGET: Variable(target, transition_axes, units="m", frame="world"),
        },
        coords={
            "checkpoint": Variable(np.array([10, 20]), ("checkpoint",)),
            "condition": Variable(np.array(conditions), ("condition",)),
            "trial": Variable(np.array(["alpha", "beta", "gamma"]), ("trial",)),
            "state_time": Variable(time, ("state_time",), units="s"),
            "transition_start": Variable(time[:-1], ("transition",), units="s"),
            "transition_end": Variable(time[1:], ("transition",), units="s"),
        },
        schema_id=RAW_STATES_SCHEMA,
    )
    parallel = np.einsum("...ti,...i->...t", velocities, directions)
    lateral = directions[..., 0, None] * velocities[..., 1] - directions[..., 1, None] * velocities[..., 0]
    return dataset, parallel, lateral


def test_registering_an_operation_refuses_an_unlabelled_dataset_input():
    port = DatasetPort(schema_ids=(RAW_STATES_SCHEMA,))

    def operation(
        states: Annotated[Dataset, port], params: AlignedVelocityParameters,
    ) -> Annotated[Dataset, DatasetOutput("result", port, label="Result")]:
        return states

    registry = OperationRegistry()
    with pytest.raises(TypeError, match="must declare a labeled DatasetInputPort"):
        registry.register_declaration(
            operation, OperationDeclaration(settings_model=AlignedVelocityParameters),
            key="test.operation", source=DistributionSource("test", "test", "0"),
        )


def test_registered_operations_publish_typed_products_from_saved_states(tmp_path):
    states, parallel, lateral = _states()
    store = ImmutableArtifactBlobProvider(tmp_path)
    states_ref = publish_dataset(store, states)
    operations = load_application().bundle.operations
    run = operations.resolve("feedbax.aligned_velocity")
    with (
        store.open_owned_object(states_ref.object_ref) as path,
        open_dataset(path, expected_descriptor_sha256=states_ref.descriptor_sha256) as saved,
    ):
        velocity = run.defining_object(saved, run.value.parameter_model.model_validate(_PARAMETERS.model_dump()))
    np.testing.assert_allclose(velocity.data("parallel_velocity"), parallel, atol=1e-6)
    np.testing.assert_allclose(velocity.data("lateral_velocity"), lateral, atol=1e-6)
    run = operations.resolve("feedbax.summarize")
    for ddof, scale in ((0, 0.5), (1, 2.0)):
        product = run.defining_object(velocity, SummaryParameters(
            variable="parallel_velocity", over=("trial",), ddof=ddof, bounds_scale=scale,
        ))
        result_ref = publish_dataset(store, product)
        with (
            store.open_owned_object(result_ref.object_ref) as path,
            open_dataset(path, expected_descriptor_sha256=result_ref.descriptor_sha256) as reopened,
        ):
            mean, sd = parallel.mean(axis=2), parallel.std(axis=2, ddof=ddof)
            np.testing.assert_allclose(reopened.data("mean"), mean, atol=1e-6)
            np.testing.assert_allclose(reopened.data("standard_deviation"), sd, atol=1e-6)
            np.testing.assert_allclose(reopened.data("lower"), mean - scale * sd, atol=2e-6)
            np.testing.assert_allclose(reopened.data("upper"), mean + scale * sd, atol=2e-6)
            np.testing.assert_array_equal(reopened.data("count"), np.full(mean.shape, 3))
            for name in ("checkpoint", "condition", "state_time"):
                np.testing.assert_array_equal(reopened.data(name), states.data(name))


def test_velocity_uses_the_authored_reference_transition():
    states, parallel, _ = _states(changing_target=True)
    np.testing.assert_allclose(aligned_velocity(states, _PARAMETERS).data("parallel_velocity"), parallel)
    first = AlignedVelocityParameters(position=_POSITION, velocity=_VELOCITY, target=_TARGET, target_transition=0)
    with pytest.raises(ValueError, match="finite nonzero length"):
        aligned_velocity(states, first)


def test_peak_uses_the_first_maximum_and_its_own_members_clock():
    clock = TrialFigureTime(zero_epoch="go")
    dataset = Dataset.from_arrays(
        {"signal": Variable(
            np.array([[[1., 4., 4.], [-6., -2., -4.]], [[8., 7., 6.], [1., 2., 3.]]]),
            ("model", "trial", "sample"), units="m/s",
        )},
        coords={
            "model": Variable(np.array(["left", "right"]), ("model",)),
            "sample": Variable(np.array([[0., .02, .07], [.1, .2, .35]]), ("model", "sample"), units="s", trial_time=clock),
        },
        schema_id="tests.peak",
    )
    result = peak(dataset, PeakParameters(variable="signal", over="sample"))
    np.testing.assert_array_equal(result.data("peak"), [[4., -2.], [8., 3.]])
    np.testing.assert_allclose(result.data("peak_at"), [[.02, .02], [.1, .35]])
    field = result.descriptor.variables["peak_at"]
    assert (field.dims, field.units, field.trial_time, field.dtype) == (("model", "trial"), "s", clock, "float")
    np.testing.assert_array_equal(result.data("model"), ["left", "right"])
    assert "sample" not in result.descriptor.dimensions


def test_peak_at_preserves_the_stored_text_member():
    source = Dataset.from_arrays(
        {"signal": Variable(np.array([1., 4., 2.]), ("case",))},
        coords={"case": Variable(np.array(["carrier", "control", "offset"]), ("case",))},
    )
    result = peak(source, PeakParameters(variable="signal", over="case"))
    assert result.data("peak_at").item() == "control"
    assert result.descriptor.variables["peak_at"].dtype == "text"


def test_registered_summary_resolves_each_producers_dimensions_and_units(tmp_path):
    application = load_application().bundle
    operation = application.operations.resolve("feedbax.summarize")
    for schema, field, dims, units, values, over, result_dims, means in (
        ("tests.speed", "velocity", ("time", "trial"), "m/s", [[2., 4.], [6., 10.]], "trial", ("time",), [3., 8.]),
        ("tests.damage", "cost", ("sample",), "J", [1., 3., 8.], "sample", (), 4.),
    ):
        data = Dataset.from_arrays({field: Variable(np.asarray(values), dims, units=units)}, schema_id=schema)
        params = SummaryParameters(variable=field, over=(over,), ddof=1)
        planned = operation.value.resolve_output({"dataset": dataset_port(data)}, params)
        assert isinstance(planned, DatasetPort)
        assert set(planned.variables) == {"mean", "standard_deviation", "standard_error", "lower", "upper", "maximum", "count"}
        output = run_operation(operation, params, {}, {"dataset": data}, registry=application,
                               artifacts=ImmutableArtifactBlobProvider(tmp_path))
        assert (planned.variables["mean"].dims, planned.variables["mean"].units) == (result_dims, units)
        assert output.descriptor.variables["mean"] == planned.variables["mean"]
        np.testing.assert_array_equal(output.data("mean"), means)


def test_summary_pools_replicates_with_trials_and_preserves_empty_group_cells(tmp_path):
    data = Dataset.from_arrays(
        {"speed": Variable(np.array([[[5., 0., 2., 2.]], [[7., 4., 4., 6.]], [[9., 8., 6., 10.]]]),
                           ("replicate", "condition", "trial"), units="m/s")},
        coords={
            "replicate": Variable(np.array(["r3", "r1", "r2"]), ("replicate",)),
            "level": Variable(np.array([[2, 1, 2, 1]]), ("condition", "trial"), dtype="int", label="Level"),
            "kind": Variable(np.array([[1, 0, 0, 0]]), ("condition", "trial")),
            "condition": Variable(np.array(["authored-row"]), ("condition",)),
        },
        schema_id="tests.grouped",
    )
    application = load_application().bundle
    operation = application.operations.resolve("feedbax.summarize")
    params = SummaryParameters(variable="speed", over=("trial", "replicate"), by=("level", "kind"), ddof=1)
    source = dataset_port(data)
    level = source.coordinates["level"].model_copy(update={"inline_values": (2, 1, 2, 1)})
    source = source.model_copy(update={"coordinates": source.coordinates | {"level": level}})
    planned = operation.value.resolve_output({"dataset": source}, params)
    assert isinstance(planned, DatasetPort)
    assert (planned.coordinates["level"].label, planned.coordinates["level"].inline_values) == ("Level", (1, 2))
    assert planned.coordinates["kind"].inline_values is None
    output = run_operation(operation, params, {}, {"dataset": data}, registry=application,
                           artifacts=ImmutableArtifactBlobProvider(tmp_path))
    assert output.descriptor.variables["mean"].dims == ("condition", "level", "kind")
    assert "replicate" not in output.descriptor.dimensions
    np.testing.assert_array_equal(output.data("level"), [1, 2])
    np.testing.assert_array_equal(output.data("kind"), [0, 1])
    maximum = output.descriptor.variables["maximum"]
    assert maximum == planned.variables["maximum"]
    assert (maximum.dims, maximum.units, maximum.label) == (("condition", "level", "kind"), "m/s", "Maximum")
    np.testing.assert_allclose(output.data("maximum"), [[[10., np.nan], [6., 9.]]])
    np.testing.assert_array_equal(output.data("count"), [[[6, 0], [3, 3]]])
    np.testing.assert_allclose(output.data("mean"), [[[5., np.nan], [4., 7.]]])
    np.testing.assert_allclose(output.data("standard_deviation"), [[[np.sqrt(14.), np.nan], [2., 2.]]])
    np.testing.assert_allclose(output.data("standard_error"), [[[np.sqrt(7. / 3), np.nan], [np.sqrt(4. / 3), np.sqrt(4. / 3)]]])


def test_summary_maximum_ignores_missing_samples_and_preserves_negative_values():
    dataset = Dataset.from_arrays(
        {"signal": Variable(np.array([[-3., np.nan, -2.], [np.nan, np.nan, np.nan]]), ("model", "trial"))},
        schema_id="tests.missing_samples",
    )
    operation = load_application().bundle.operations.resolve("feedbax.summarize")
    params = SummaryParameters(variable="signal", over=("trial",), ddof=1)
    result = operation.defining_object(dataset, params)
    np.testing.assert_allclose(result.data("maximum"), [-2., np.nan])


def test_summary_refuses_a_group_coordinate_that_varies_on_a_retained_axis():
    dataset = Dataset.from_arrays(
        {"speed": Variable(np.array([[3., 4.], [7., 10.]]), ("model", "trial"))},
        coords={"level": Variable(np.array([[1, 2], [3, 4]]), ("model", "trial"), label="Level")},
        schema_id="tests.varying_groups",
    )
    entry = load_application().bundle.operations.resolve("feedbax.summarize")
    params = SummaryParameters(variable="speed", over=("trial",), by=("level",), ddof=0)
    with pytest.raises(OperationParametersInvalid, match=r"params\.by.*Level.*model"):
        entry.defining_object(dataset, params)


def test_difference_pairs_every_member_with_its_own_level_baseline():
    def observations(entries):
        return Dataset.from_arrays(
            {"cost": Variable(np.array([[12., 105., 2., 16., 100., 10., 110., 1., 4.],
                                        [22., 205., 6., 26., 200., 20., 210., 5., 8.]]), ("replicate", "trial"), units="J")},
            coords={
                "entry": Variable(np.array(entries), ("trial",)),
                "level": Variable(np.array([2, 3, 1, 2, 3, 2, 3, 1, 1]), ("trial",), label="Level"),
            },
            schema_id="tests.paired",
        )

    entries = ["left", "left", "left", "right", "nominal", "nominal", "right", "nominal", "right"]
    params = DifferenceParameters(variable="cost", baseline={"coordinate": "entry", "value": "nominal"}, pair_by=("level",))
    observed = difference(observations(entries), params)
    np.testing.assert_array_equal(observed.data("difference"), [[2, 5, 1, 6, 0, 0, 10, 0, 3], [2, 5, 1, 6, 0, 0, 10, 0, 3]])
    assert observed.descriptor.variables["difference"].units == "J"
    with pytest.raises(OperationParametersInvalid, match=r"params\.pair_by.*3 baseline members"):
        difference(observations(entries), params.model_copy(update={"pair_by": ()}))
    entries[5] = "missing"
    with pytest.raises(OperationParametersInvalid, match=r"params\.pair_by.*Level=2.*0 baseline"):
        difference(observations(entries), params)


def test_registering_any_schema_requires_a_declared_variable_selector():
    port = DatasetInputPort(label="Whole dataset", schema_ids="any")

    def operation(
        dataset: Annotated[Dataset, port], params: SummaryParameters,
    ) -> Annotated[Dataset, DatasetOutput("result", DatasetPort(schema_ids=("tests.result",)), label="Result")]:
        return dataset

    registry = OperationRegistry()
    with pytest.raises(TypeError, match="must declare a selected variable"):
        registry.register_declaration(
            operation, OperationDeclaration(settings_model=SummaryParameters),
            key="test.operation", source=DistributionSource("test", "test", "0"),
        )


def test_summary_distinguishes_missing_observations_from_estimated_variation():
    dataset = Dataset.from_arrays(
        {"value": Variable(np.array([[np.nan, 3.], [np.nan, np.nan]]), ("condition", "trial"))},
        schema_id="tests.missing",
    )
    entry = load_application().bundle.operations.resolve("feedbax.summarize")
    settings = {"variable": "value", "over": ["trial"]}
    with pytest.raises(ValidationError, match="ddof"):
        SummaryParameters.model_validate(settings)
    result = entry.defining_object(dataset, SummaryParameters(**settings, ddof=1))
    np.testing.assert_array_equal(result.data("count"), [1, 0])
    np.testing.assert_allclose(result.data("mean"), [3., np.nan])
    np.testing.assert_allclose(result.data("standard_deviation"), [np.nan, np.nan])
