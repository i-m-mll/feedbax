"""Window at an event, Arrange by, Bin and Fit as registered operations: labelled, planned from ports, and run through
the registry's own check of what they return."""

import numpy as np
import pytest

from feedbax.analysis.operation_inputs import dataset_port
from feedbax.dataset import Dataset, Variable
from feedbax.host.operation_runtime import run_operation
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from tests.support.application_registry import application_registries


def _dataset():
    rng = np.random.default_rng(3)
    return Dataset.from_arrays(
        {
            "x": Variable(rng.normal(size=(2, 4, 12)), ("replicate", "trial", "sample"), dtype="float"),
            "start": Variable(np.array([1.0, 3.0, np.nan, 8.0]), ("trial",), dtype="float"),
        },
        coords={
            "sample": Variable(np.arange(12) * 0.01, ("sample",), dtype="float", label="Sample"),
            "trial": Variable(np.arange(4), ("trial",), dtype="int", label="Trial"),
            "bearing": Variable(np.array([0, 90, 0, 90]), ("trial",), dtype="int"),
            "level": Variable(np.array([1.0, 1.0, 2.0, 2.0]), ("trial",), dtype="float"),
        },
        schema_id="tests.reshape",
    )


CASES = (
    ("feedbax.window_at_event", "Window at an event", {"time": "sample", "event": "start", "samples": 3}, "x", ("replicate", "trial", "offset")),
    ("feedbax.arrange_by", "Arrange by", {"by": ["bearing", "level"]}, "x", ("replicate", "bearing", "level", "sample")),
    ("feedbax.bin_coordinate", "Bin", {
        "coordinate": "level", "name": "band", "ranges": [{"name": "low", "first": 0.0, "last": 1.5}], "other": "high",
    }, "x", ("replicate", "trial", "sample")),
    ("feedbax.fit", "Fit", {"y": "x", "x": "level", "over": "trial"}, "slope", ("replicate", "sample")),
)


@pytest.mark.parametrize(("key", "label", "settings", "variable", "dims"), CASES)
def test_the_operation_is_labelled_and_what_it_returns_matches_the_port_planned_for_it(
    key, label, settings, variable, dims, tmp_path,
):
    bundle = application_registries()
    operation = bundle.operations.resolve(key)
    assert operation.value.definition.label == label
    params = operation.value.parameter_model.model_validate(settings)
    dataset = _dataset()
    planned = operation.value.resolve_outputs({"dataset": dataset_port(dataset, selected=tuple(dataset.descriptor.variables))}, params)
    assert not isinstance(planned, tuple), planned
    (port,) = planned.values()
    assert port.variables[variable].dims == dims
    (result,) = run_operation(
        operation, params, {}, {"dataset": dataset}, registry=bundle, artifacts=ImmutableArtifactBlobProvider(tmp_path),
    ).values()
    assert result.descriptor.variables[variable].dims == dims
