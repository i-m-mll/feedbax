"""Bin against a loop over values written in the test."""

import numpy as np
import pytest
from pydantic import ValidationError

from feedbax.analysis.operation_inputs import OperationParametersInvalid, dataset_port
from feedbax.builtins.bin_operation import BinParameters, bin_coordinate, bin_port
from feedbax.dataset import Dataset, Variable

RANGES = [{"name": "early", "first": 0.0, "last": 0.1}, {"name": "mid", "first": 0.15, "last": 0.3}, {"name": "late", "first": 0.35, "last": 0.5}]


def _dataset(onsets):
    onsets = np.asarray(onsets, dtype=float)
    rng = np.random.default_rng(0)
    return Dataset.from_arrays(
        {"x": Variable(rng.normal(size=(2, onsets.size)), ("replicate", "trial"), dtype="float")},
        coords={"onset": Variable(onsets, ("trial",), dtype="float", units="s")}, schema_id="tests.bin",
    )


def test_each_value_gets_its_range_with_both_ends_included_and_the_rest_named_other():
    onsets = [0.0, 0.1, 0.15, 0.3, 0.35, 0.5, 0.12, 0.7, np.nan]
    dataset = _dataset(onsets)
    result = bin_coordinate(dataset, BinParameters(coordinate="onset", name="family", ranges=RANGES, other="none"))
    expected = []
    for value in onsets:
        hits = [item["name"] for item in RANGES if item["first"] <= value <= item["last"]]
        expected.append(hits[0] if hits else "none")
    assert result.data("family").tolist() == expected
    assert result.descriptor.coords["family"].dims == ("trial",)
    np.testing.assert_array_equal(result.data("x"), dataset.data("x"))
    np.testing.assert_array_equal(result.data("onset"), dataset.data("onset"))


def test_a_value_in_no_range_is_refused_without_other_and_known_values_are_refused_at_plan():
    dataset = _dataset([0.0, 0.12])
    params = BinParameters(coordinate="onset", name="family", ranges=RANGES)
    with pytest.raises(OperationParametersInvalid, match="no range"):
        bin_coordinate(dataset, params)
    port = dataset_port(dataset)
    listed = port.coordinates["onset"].model_copy(update={"inline_values": (0.0, 0.12)})
    refused = bin_port({"dataset": port.model_copy(update={"coordinates": {"onset": listed}})}, params)
    assert isinstance(refused, tuple)
    fine = bin_port({"dataset": port.model_copy(update={"coordinates": {"onset": listed}})}, params.model_copy(update={"other": "rest"}))
    assert fine.coordinates["family"].inline_values == ("early", "rest")


def test_overlapping_ranges_and_repeated_names_are_refused():
    with pytest.raises(OperationParametersInvalid, match="more than one"):
        bin_coordinate(_dataset([0.12]), BinParameters(
            coordinate="onset", name="family",
            ranges=[{"name": "a", "first": 0.0, "last": 0.2}, {"name": "b", "first": 0.1, "last": 0.3}],
        ))
    with pytest.raises(ValidationError):
        BinParameters(coordinate="onset", name="family", ranges=[RANGES[0], RANGES[0]])
