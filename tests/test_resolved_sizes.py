"""An operation's resolver, given the port of an opened dataset as the operation reads it, states the size of every dimension of its output,
and the size it states is the size of the dataset the operation returns: a job is claimed at its outputs' real size."""

import numpy as np
import pytest

from feedbax.contracts.rollout import STATES_SCHEMA
from feedbax.contracts.rollout_dataset import rollout_coordinates
from feedbax.dataset import Dataset, Variable
from feedbax.host.operation_runtime import input_port, run_operation
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from tests.support.application_registry import application_registries

_STATE = "/v1/model/state/controller/hidden"


def _dataset() -> Dataset:
    rng = np.random.default_rng(3)
    return Dataset.from_arrays({
        "x": Variable(rng.normal(size=(6, 4, 12)), ("replicate", "trial", "sample"), dtype="float", units="m"),
        "start": Variable(np.array([1.0, 3.0, np.nan, 8.0]), ("trial",), dtype="float"),
        "gain": Variable(rng.normal(size=6), ("replicate",), dtype="float"),
    }, coords={
        "replicate": Variable(np.asarray([f"r{index}" for index in range(6)]), ("replicate",), dtype="text"),
        "trial": Variable(np.arange(4), ("trial",), dtype="int", label="Trial"),
        "sample": Variable(np.arange(12) * 0.01, ("sample",), dtype="float", label="Sample"),
        "side": Variable(np.asarray(["left", "right", "left", "right"]), ("trial",), dtype="text"),
        "pairing": Variable(np.array([0, 0, 1, 1]), ("trial",), dtype="int"),
        "bearing": Variable(np.array([0, 90, 0, 90]), ("trial",), dtype="int"),
        "level": Variable(np.array([1.0, 1.0, 2.0, 2.0]), ("trial",), dtype="float"),
    }, schema_id="tests.sizes")


def _states() -> Dataset:
    values = np.random.default_rng(4).normal(size=(1, 3, 5, 4)).astype(np.float32)
    return Dataset.from_arrays({
        _STATE: Variable(values, ("condition", "trial", "state_time", "hidden"), units="1", dtype="float"),
    }, coords={
        "condition": Variable(np.asarray(["condition"]), ("condition",), dtype="text"),
        "trial": Variable(np.asarray(["a", "b", "c"]), ("trial",), dtype="text"),
        "state_time": Variable.from_field(np.arange(5) * 0.1, rollout_coordinates(None)["state_time"], ("state_time",)),
        "hidden": Variable(np.arange(4), ("hidden",), dtype="int"),
    }, schema_id=STATES_SCHEMA)


CASES = {
    "feedbax.summarize": {"over": ["trial"], "by": ["side"], "ddof": 1},
    "feedbax.peak": {"variable": "x", "over": "sample"},
    "feedbax.difference": {"variable": "x", "baseline": {"coordinate": "side", "value": "left"}, "pair_by": ["pairing"]},
    "feedbax.select": {"dimension": "trial", "selection": {"kind": "values", "coordinate": "side", "values": ["left"]}},
    "feedbax.arrange_by": {"by": ["bearing", "level"]},
    "feedbax.bin_coordinate": {
        "coordinate": "level", "name": "band", "ranges": [{"name": "low", "first": 0.0, "last": 1.5}], "other": "high",
    },
    "feedbax.window_at_event": {"time": "sample", "event": "start", "samples": 3},
    "feedbax.fit": {"y": "x", "x": "level", "over": "trial"},
    "feedbax.compute": {"values": {"scaled": "gain * start"}},
    "feedbax.resample": {"over": "replicate", "count": 5, "seed": 0},
    "feedbax.split": {"over": "trial", "folds": 2},
    "feedbax.interval": {"variable": "x", "over": "sample"},
    "feedbax.variance_without_pair": {"variable": "x", "over": "replicate", "pair": "pair", "ddof": 1},
    "feedbax.cross_validated_product": {"unit": "replicate", "over": "sample", "variables": ["x"]},
    "feedbax.hidden_state_pca": {"state": _STATE, "n_components": 2},
}


def test_every_operation_with_a_resolver_is_listed():
    """Caught: a new general operation whose sizes nothing checks."""
    operations = application_registries().operations
    assert {key for key in operations.keys() if operations.resolve(key).value.resolvers} == CASES.keys()


@pytest.mark.parametrize("key", CASES)
def test_the_sizes_a_resolver_states_are_those_of_the_dataset_returned(key, tmp_path):
    """Caught: a resolver that leaves a size out, so its job is claimed by estimate, or states a wrong one."""
    bundle = application_registries()
    operation = bundle.operations.resolve(key)
    params = operation.value.parameter_model.model_validate(CASES[key])
    dataset = _states() if key == "feedbax.hidden_state_pca" else _dataset()
    (role,) = (name for name in operation.value.definition.inputs if name not in operation.value.input_roles)
    port = input_port(operation.value, role, params, dataset)
    planned = operation.value.resolve_outputs({role: port}, params)
    assert not isinstance(planned, tuple), planned
    returned = run_operation(
        operation, params, {}, {role: dataset}, registry=bundle, artifacts=ImmutableArtifactBlobProvider(tmp_path),
    )
    for name, result in returned.items():
        sizes = result.descriptor.dimensions
        stated = planned[name].element_sizes
        assert {dim: stated.get(dim) for dim in planned[name].dimensions} == {
            dim: sizes[dim] for dim in planned[name].dimensions
        }, name
