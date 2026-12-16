"""Variance without the pair and the cross-validated product against plain loops over units written in the test."""

import itertools

import numpy as np
import pytest

from feedbax.analysis.operation_inputs import OperationParametersInvalid, dataset_port
from feedbax.builtins.cross_validated_operations import (
    PairVarianceParameters, ProductParameters, cross_validated_product, variance_without_pair,
)
from feedbax.dataset import Dataset, Variable
from feedbax.host import light_worker, memory
from feedbax.host.light_worker import JobStep, run_job
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from tests.support.light_job import STATES, analysis_request, made_output, no_scratch, published_member

UNITS, NETWORKS, COORDINATES, TIMES, DRAWS = 6, 2, 4, 3, 12


def _vectors(counts: np.ndarray | None = None) -> Dataset:
    rng = np.random.default_rng(0)
    shape = (NETWORKS, UNITS, COORDINATES, TIMES)
    coords = {
        "network": Variable(np.asarray(["a", "b"]), ("network",), dtype="text"),
        "replicate": Variable(np.asarray([f"r{index}" for index in range(UNITS)]), ("replicate",), dtype="text"),
    }
    if counts is not None:
        coords["counts"] = Variable(counts, ("resample", "replicate"), dtype="int", counts="replicate")
    return Dataset.from_arrays({
        "d": Variable(rng.normal(size=shape), ("network", "replicate", "coordinate", "time"), dtype="float", units="m"),
        "v": Variable(rng.normal(size=shape) + 1.0, ("network", "replicate", "coordinate", "time"), dtype="float", units="m"),
    }, coords=coords, schema_id="tests.vectors")


def _scale() -> Dataset:
    rng = np.random.default_rng(1)
    return Dataset.from_arrays({
        "variance": Variable(rng.uniform(0.5, 2.0, (UNITS, UNITS, COORDINATES)), ("replicate", "pair", "coordinate"), dtype="float"),
    }, schema_id="tests.scale")


def _counts() -> np.ndarray:
    rng = np.random.default_rng(2)
    counts = np.zeros((DRAWS, UNITS), dtype=np.int64)
    counts[0] = 1
    np.add.at(counts, (np.arange(1, DRAWS)[:, None], rng.integers(0, UNITS, (DRAWS - 1, UNITS))), 1)
    counts[1] = 0
    counts[1, 3] = UNITS
    return counts


def test_variance_without_the_pair_is_the_variance_of_the_other_units():
    """Caught: a unit of the pair counted, a degree of freedom other than the one stated, variables stacked out of
    order, or a unit paired with itself given a value."""
    data = _vectors()
    result = variance_without_pair(dataset=data, params=PairVarianceParameters(over="replicate", pair="pair", ddof=1))
    assert result.descriptor.variables["variance"].dims == ("variable", "replicate", "pair", "network", "coordinate", "time")
    assert result.descriptor.variables["variance"].units not in (None, "m")
    np.testing.assert_array_equal(result.data("pair"), data.data("replicate"))
    variance = result.data("variance")
    for v, name in enumerate(("d", "v")):
        values = data.data(name)
        for i, j in itertools.product(range(UNITS), repeat=2):
            if i == j:
                assert np.isnan(variance[v, i, j]).all()
                continue
            rest = np.delete(values, [i, j], axis=1)
            np.testing.assert_allclose(variance[v, i, j], rest.var(axis=1, ddof=1), rtol=1e-10)


def test_variance_without_the_pair_of_resampled_units_is_refused_at_plan():
    """Caught: a scale computed per draw of gathered units, whose pairs would be draws, not the units named."""
    operation = light_worker.operation_application().operations.resolve("feedbax.variance_without_pair").value
    planned = operation.resolve_output(
        {"dataset": dataset_port(_vectors(_counts()))}, PairVarianceParameters(over="replicate", pair="pair", ddof=1),
    )
    assert isinstance(planned, tuple) and planned[0].loc == ("inputs", "dataset")


def _reference(data: Dataset, scale: np.ndarray | None, members: np.ndarray) -> np.ndarray:
    """The mean, over pairs of positions in ``members`` holding different units, of each product of a vector with
    another over the coordinates, as (variable, variable, network, network, time)."""
    vectors = np.stack([data.data("d"), data.data("v")])
    out = np.zeros((2, 2, NETWORKS, NETWORKS, TIMES))
    pairs = [(i, j) for i, j in itertools.product(members, repeat=2) if i != j]
    for a, b, n, m, t in itertools.product(range(2), range(2), range(NETWORKS), range(NETWORKS), range(TIMES)):
        out[a, b, n, m, t] = np.mean([
            np.sum(vectors[a, n, i, :, t] * vectors[b, m, j, :, t] / (1.0 if scale is None else scale[i, j]))
            for i, j in pairs
        ])
    return out


@pytest.mark.parametrize("scaled", [False, True], ids=["unscaled", "scaled"])
def test_a_product_between_networks_is_the_mean_over_pairs_of_different_units(scaled):
    """Caught: a unit's product with itself included, a scale applied to the wrong pair, or crossed dimensions out of
    order."""
    data = _vectors()
    params = ProductParameters(unit="replicate", over="coordinate", between=("network",), pair="pair" if scaled else None)
    result = cross_validated_product(dataset=data, scales={"scale": _scale()} if scaled else {}, params=params)
    assert result.descriptor.variables["product"].dims == ("variable", "variable_b", "network", "network_b", "time")
    np.testing.assert_array_equal(result.data("network_b"), ["a", "b"])
    np.testing.assert_array_equal(result.data("variable_b"), ["d", "v"])
    scale = _scale().data("variance") if scaled else None
    np.testing.assert_allclose(result.data("product"), _reference(data, scale, np.arange(UNITS)), rtol=1e-10)


def test_a_product_with_counts_equals_the_product_over_the_units_gathered():
    """Caught: weights other than a pair's counts multiplied, a unit drawn twice paired with itself, or draws placed
    other than first."""
    counts = _counts()
    data = _vectors(counts)
    params = ProductParameters(unit="replicate", over="coordinate", between=("network",), pair="pair")
    result = cross_validated_product(dataset=data, scales={"scale": _scale()}, params=params)
    assert result.descriptor.variables["product"].dims[0] == "resample"
    scale = _scale().data("variance")
    for draw in range(DRAWS):
        members = np.repeat(np.arange(UNITS), counts[draw])
        if len(set(members)) < 2:
            assert np.isnan(result.data("product")[draw]).all()
            continue
        np.testing.assert_allclose(result.data("product")[draw], _reference(data, scale, members), rtol=1e-10)


def test_a_resampled_scale_and_a_taken_twin_are_refused_at_plan():
    """Caught: a scale that varies by draw read as if it were the data as observed, or a second dimension that
    collides with one the input has."""
    operation = light_worker.operation_application().operations.resolve("feedbax.cross_validated_product").value
    params = ProductParameters(unit="replicate", over="coordinate", pair="pair")
    resampled = Dataset.from_arrays(
        {"variance": Variable(_scale().data("variance"), ("replicate", "pair", "coordinate"), dtype="float")},
        coords={"counts": Variable(_counts(), ("resample", "replicate"), dtype="int", counts="replicate")},
        schema_id="tests.scale",
    )
    planned = operation.resolve_output({"dataset": dataset_port(_vectors()), "scale": dataset_port(resampled)}, params)
    assert isinstance(planned, tuple) and planned[0].loc == ("inputs", "scale")
    taken = Dataset.from_arrays(
        {"d": Variable(np.ones((UNITS, COORDINATES, 2)), ("replicate", "coordinate", "network"), dtype="float")},
        coords={"network_b": Variable(np.arange(2), ("network",), dtype="int")}, schema_id="tests.vectors",
    )
    with pytest.raises(OperationParametersInvalid):
        cross_validated_product(dataset=taken, scales={}, params=ProductParameters(
            unit="replicate", over="coordinate", between=("network",),
        ))


def test_a_product_job_claims_its_gram_term_and_is_cut_along_a_mapped_dimension(tmp_path, monkeypatch):
    """Caught: a job sized by its inputs and outputs alone, when the products of every pair of units it holds are
    larger than either, or blocks whose products differ from the job run whole."""
    units, coordinates, times = 40, 4, 6
    rng = np.random.default_rng(5)
    data = Dataset.from_arrays({
        name: Variable(rng.normal(size=(units, coordinates, times)), ("replicate", "coordinate", "time"), dtype="float")
        for name in ("d", "v")
    }, schema_id="tests.vectors")
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    operation = light_worker.operation_application().operations.resolve("feedbax.cross_validated_product")
    request = analysis_request(f"analyze:{'1' * 64}", "feedbax.cross_validated_product", STATES, {
        "unit": "replicate", "over": "coordinate",
    })
    step = JobStep(request, operation, {"dataset": (published_member(store, data),)}, {"product": True})
    _, whole = made_output(store, run_job(store, [step], "whole", scratch=no_scratch)[request.id])
    claims, cut_along = [], []
    take = light_worker._take

    def taking(dataset, dimension, span):
        cut_along.append(dimension)
        return take(dataset, dimension, span)

    def granting(need, least, **_):
        claims.append((need, least))
        return memory.Grant(least)

    monkeypatch.setattr(light_worker, "_take", taking)
    monkeypatch.setattr(memory, "claim", granting)
    _, cut = made_output(store, run_job(store, [step], "cut", scratch=no_scratch)[request.id])
    gram = (2 * units) ** 2 * times * 8
    inputs_and_output = (2 * units * coordinates + 2 * 2) * times * 8
    ((need, least),) = claims
    assert gram > inputs_and_output and need >= gram and least >= gram / times
    assert set(cut_along) == {"time"}
    np.testing.assert_allclose(cut["product"], whole["product"], rtol=1e-12)
