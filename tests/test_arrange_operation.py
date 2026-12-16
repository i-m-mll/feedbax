"""Arrange by against a loop over cells written in the test."""

import numpy as np
import pytest

from feedbax.analysis.operation_inputs import OperationParametersInvalid, dataset_port
from feedbax.builtins.arrange_operation import ArrangeParameters, arrange_by, arrange_port
from feedbax.dataset import Dataset, Variable


def _trials(seed=0):
    rng = np.random.default_rng(seed)
    cells = [(bearing, level) for bearing in range(5) for level in (0.0, 0.5, 1.0, 2.0)]
    rng.shuffle(cells)
    cells = cells[:17]
    trials = len(cells)
    x = rng.normal(size=(1, 3, trials, 6))
    n = rng.integers(1, 9, (1, trials))
    dataset = Dataset.from_arrays(
        {
            "x": Variable(x, ("condition", "replicate", "trial", "sample"), dtype="float", units="m"),
            "n": Variable(n, ("condition", "trial"), dtype="int"),
        },
        coords={
            "bearing": Variable(np.array([[bearing for bearing, _ in cells]]), ("condition", "trial"), dtype="int"),
            "level": Variable(np.array([[level for _, level in cells]]), ("condition", "trial"), dtype="float"),
            "trial": Variable(np.array([f"t{i}" for i in range(trials)]), ("trial",), dtype="text"),
        },
        schema_id="tests.arrange",
    )
    return dataset, cells, x, n


def test_each_member_lands_in_its_own_cell_and_the_other_cells_are_empty():
    dataset, cells, x, n = _trials()
    result = arrange_by(dataset, ArrangeParameters(by=("bearing", "level")))
    bearings, levels = list(result.data("bearing")), list(result.data("level"))
    assert result.descriptor.variables["x"].dims == ("condition", "replicate", "bearing", "level", "sample")
    assert result.descriptor.variables["count"].dims == ("bearing", "level")
    expected_x = np.full((1, 3, 5, 4, 6), np.nan)
    expected_n = np.zeros((1, 5, 4), dtype=int)
    expected_count = np.zeros((5, 4), dtype=int)
    expected_trial = np.full((5, 4), None, dtype=object)
    for i, (bearing, level) in enumerate(cells):
        b, l = bearings.index(bearing), levels.index(level)
        expected_x[:, :, b, l] = x[:, :, i]
        expected_n[:, b, l] = n[:, i]
        expected_count[b, l] = 1
        expected_trial[b, l] = f"t{i}"
    np.testing.assert_array_equal(result.data("x"), expected_x)
    np.testing.assert_array_equal(result.data("n"), expected_n)
    np.testing.assert_array_equal(result.data("count"), expected_count)
    np.testing.assert_array_equal(result.data("trial"), expected_trial)
    assert expected_count.sum() == 17 and (expected_count == 0).sum() == 3


def test_two_members_in_one_cell_are_refused_at_run_and_at_plan_when_their_values_are_listed():
    dataset, _, _, _ = _trials()
    with pytest.raises(OperationParametersInvalid, match="more than one member"):
        arrange_by(dataset, ArrangeParameters(by=("bearing",)))
    port = dataset_port(dataset, selected_coordinates=("bearing",))
    listed = port.coordinates["bearing"].model_copy(update={"inline_values": tuple(dataset.data("bearing").reshape(-1).tolist())})
    refused = arrange_port({"dataset": port.model_copy(update={"coordinates": port.coordinates | {"bearing": listed}})},
                           ArrangeParameters(by=("bearing",)))
    assert isinstance(refused, tuple) and "share a cell" in refused[0].message
    known = arrange_port({"dataset": port}, ArrangeParameters(by=("bearing", "level")))
    assert not isinstance(known, tuple) and known.variables["x"].dims == ("condition", "replicate", "bearing", "level", "sample")
