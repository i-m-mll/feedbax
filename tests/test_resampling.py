"""Resample and Split add counts to a dataset, and Interval reads across their draws: composed with Summarize they
equal a bootstrap and k-fold written plainly in NumPy, and a job holding them runs in one process, cut along any
dimension but the draws."""

import numpy as np
import pytest
from pydantic import ValidationError

from feedbax.builtins.resampling_operations import (
    FITTING_COUNTS, HELD_OUT_COUNTS, RESAMPLE_COUNTS, IntervalParameters, ResampleParameters, SplitParameters, interval,
    resample, split,
)
from feedbax.builtins.summary_operations import SummaryParameters, summarize
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE
from feedbax.contracts.effective_success import BoundMember
from feedbax.contracts.request_identity import DecodedRequest
from feedbax.contracts.request_refs import ALONE_KEY, InputMember, ProductRef
from feedbax.contracts.request_specs import AnalysisRequestSpec
from feedbax.dataset import Dataset, Variable
from feedbax.host import light_worker, memory
from feedbax.host.light_worker import JobStep, Made, run_job
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import dataset_member, open_stored_dataset, publish_dataset

UNITS, TRIALS, CELLS, COUNT, SEED = 10, 4, 12, 2000, 7


def _values() -> np.ndarray:
    return np.random.default_rng(0).normal(3.0, 1.0, (UNITS, TRIALS, CELLS))


def _data(values: np.ndarray, schema: str = "tests.replicates", prefix: str = "r") -> Dataset:
    return Dataset.from_arrays({
        "speed": Variable(values, ("replicate", "trial", "cell"), dtype="float", units="m/s"),
    }, coords={
        "replicate": Variable(np.asarray([f"{prefix}{index}" for index in range(values.shape[0])]), ("replicate",), dtype="text"),
        "cell": Variable(np.arange(values.shape[2], dtype=float), ("cell",), dtype="float"),
    }, schema_id=schema)


def _bootstrap(values: np.ndarray, confidence: float = 0.95) -> dict[str, np.ndarray]:
    """The mean over replicates, and its percentile interval and standard error over draws with replacement."""
    draws = np.random.default_rng(SEED).integers(0, UNITS, (COUNT, UNITS))
    means = values[draws].mean(axis=1)
    tail = 50 * (1 - confidence)
    return {
        "value": values.mean(axis=0), "lower": np.percentile(means, tail, axis=0),
        "upper": np.percentile(means, 100 - tail, axis=0), "standard_error": means.std(axis=0, ddof=1),
    }


_RESAMPLE = {"over": "replicate", "count": COUNT, "seed": SEED}
_SUMMARY = {"variable": "speed", "over": ["replicate"], "ddof": 1}


@pytest.mark.parametrize("bounds", [{}, {"interval": {"kind": "standard_error"}}], ids=["percentile", "standard error"])
def test_an_interval_of_a_resampled_summary_equals_a_plain_bootstrap(bounds):
    """Caught: draws other than the seeded ones, the observed value taken from a draw, the observed member counted
    among the draws, or percentiles taken over the wrong dimension."""
    values = _values()
    drawn = resample(dataset=_data(values), drawn_with={}, params=ResampleParameters.model_validate(_RESAMPLE))
    summary = summarize(dataset=drawn, params=SummaryParameters.model_validate(_SUMMARY))
    result = interval(dataset=summary, params=IntervalParameters.model_validate({"variable": "mean", **bounds}))
    expected = _bootstrap(values)
    for name in result.descriptor.variables:
        assert result.descriptor.variables[name].dims == ("trial", "cell")
        np.testing.assert_allclose(np.asarray(result.data(name)), expected[name], rtol=0, atol=1e-12)


def test_split_holds_out_each_member_in_one_fold_dealt_within_strata():
    """Caught: a member held out twice or never, a fitting part that overlaps its held-out part, or folds dealt
    across strata rather than within each."""
    sign = np.asarray([1, -1, -1, 1, 1, -1, 1, 1, -1, 1, -1, -1, 1])
    data = Dataset.from_arrays(
        {"x": Variable(np.arange(sign.size, dtype=float), ("trial",), dtype="float")},
        coords={"sign": Variable(sign, ("trial",), dtype="int")}, schema_id="tests.trials",
    )
    parts = split(dataset=data, drawn_with={}, params=SplitParameters(over="trial", folds=3, strata="sign"))
    held = np.asarray(parts["held_out"].data(HELD_OUT_COUNTS))
    fitting = np.asarray(parts["fitting"].data(FITTING_COUNTS))
    assert held.shape == (3, sign.size)
    np.testing.assert_array_equal(held.sum(axis=0), 1)
    np.testing.assert_array_equal(held + fitting, 1)
    for value in (-1, 1):
        members = np.flatnonzero(sign == value)
        np.testing.assert_array_equal(held[:, members].argmax(axis=0), np.arange(members.size) % 3)
    each = split(dataset=data, drawn_with={}, params=SplitParameters(over="trial", folds="each"))
    np.testing.assert_array_equal(np.asarray(each["held_out"].data(HELD_OUT_COUNTS)), np.eye(sign.size))
    wired = split(dataset=data, drawn_with={"draw": parts["fitting"]}, params=SplitParameters(over="trial"))
    np.testing.assert_array_equal(np.asarray(wired["held_out"].data(HELD_OUT_COUNTS)), held)


def test_a_resample_wired_to_another_takes_its_draw_and_states_nothing_else():
    """Caught: a joint draw that differs between the inputs it joins, a draw stated twice, or one taken over
    different members."""
    first = resample(dataset=_data(_values()), drawn_with={}, params=ResampleParameters.model_validate(_RESAMPLE))
    other = _data(_values() * 2, schema="tests.other")
    joined = resample(dataset=other, drawn_with={"draw": first}, params=ResampleParameters(over="replicate"))
    np.testing.assert_array_equal(np.asarray(joined.data(RESAMPLE_COUNTS)), np.asarray(first.data(RESAMPLE_COUNTS)))
    operation = light_worker.operation_application().operations.resolve("feedbax.resample").value
    assert set(operation.input_ports(ResampleParameters(over="replicate"))) == {"dataset", "draw"}
    assert set(operation.input_ports(ResampleParameters.model_validate(_RESAMPLE))) == {"dataset"}
    with pytest.raises(ValidationError):
        ResampleParameters(over="replicate", count=COUNT)
    with pytest.raises(ValueError, match="other members"):
        resample(dataset=_data(_values(), prefix="q"), drawn_with={"draw": first}, params=ResampleParameters(over="replicate"))


def _publish(store: ImmutableArtifactBlobProvider, dataset: Dataset) -> BoundMember:
    stored = publish_dataset(store, dataset)
    return BoundMember(
        key=ALONE_KEY, content=stored.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}),
        descriptor={"descriptor_sha256": stored.descriptor_sha256},
    )


_EDGE = ProductRef(request_id=f"evaluate:{'0' * 64}", role="states")


def _step(request: str, key: str, settings: dict, inputs: dict[str, ProductRef], bound=None, produces=None) -> JobStep:
    operation = light_worker.operation_application().operations.resolve(key)
    params = operation.value.parameter_model.model_validate(settings).model_dump(mode="json")
    decoded = DecodedRequest("analyze", AnalysisRequestSpec(analysis_type=key, params=params), {
        role: (InputMember(reference=reference),) for role, reference in inputs.items()
    }, request)
    return JobStep(decoded, operation, bound or {}, produces or {name: None for name in operation.value.definition.outputs})


def _no_scratch():
    raise AssertionError("Every output of this job is kept.")


def _read(store: ImmutableArtifactBlobProvider, outcome) -> dict[str, np.ndarray]:
    assert isinstance(outcome, Made), outcome
    (product,) = outcome.products[next(iter(outcome.products))]
    member = BoundMember(key=ALONE_KEY, content=product.content, descriptor=product.descriptor)
    with open_stored_dataset(store, dataset_member(member)) as dataset:
        return {name: np.asarray(dataset.data(name)) for name in dataset.descriptor.variables}


def test_a_job_of_resample_summarize_and_interval_is_cut_along_the_cells_and_equals_it_whole(tmp_path, monkeypatch):
    """Caught: a job cut along the draws or the resampled members, which the interval and the weighted mean read
    across; a Resample inside a job whose draws are not sized from its port; or blocks whose result differs."""
    values = _values()
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    drawn, summary, bounds = (f"analyze:{digit * 64}" for digit in "123")
    steps = [
        _step(bounds, "feedbax.interval", {"variable": "mean"}, {"dataset": ProductRef(request_id=summary, role="summary")},
              produces={"interval": True}),
        _step(summary, "feedbax.summarize", _SUMMARY, {"dataset": ProductRef(request_id=drawn, role="resampled")}),
        _step(drawn, "feedbax.resample", _RESAMPLE, {"dataset": _EDGE}, {"dataset": (_publish(store, _data(values)),)}),
    ]
    whole = _read(store, run_job(store, steps, "whole", scratch=_no_scratch)[bounds])
    cut_along = []
    take = light_worker._take

    def taking(dataset, dimension, span):
        cut_along.append(dimension)
        return take(dataset, dimension, span)

    claims = []

    def claim(need, least, **_):
        claims.append((need, least))
        return memory.Grant(least)

    monkeypatch.setattr(light_worker, "_take", taking)
    monkeypatch.setattr(memory, "claim", claim)
    cut = _read(store, run_job(store, steps, "cut", scratch=_no_scratch)[bounds])
    assert set(cut_along) == {"cell"} and len(cut_along) == CELLS
    (need, least), = claims
    assert need >= (COUNT + 1) * TRIALS * CELLS * 8 > least
    expected = _bootstrap(values)
    for name, array in cut.items():
        np.testing.assert_array_equal(array, whole[name])
        np.testing.assert_allclose(array, expected[name], rtol=0, atol=1e-12)


def test_a_split_whose_strata_lie_along_the_members_is_cut_along_another_dimension(tmp_path, monkeypatch):
    """Caught: a setting that names a coordinate taken to read across every dimension, so that a job whose Split
    deals its folds within strata along the replicates is never cut along the cells."""
    values = _values()
    data = _data(values)
    strata = Variable(np.arange(UNITS) % 2, ("replicate",), dtype="int")
    data = Dataset.from_arrays(
        {"speed": Variable(values, ("replicate", "trial", "cell"), dtype="float", units="m/s")},
        coords={**{name: Variable(np.asarray(data.data(name)), field.dims, dtype=field.dtype)
                   for name, field in data.descriptor.coords.items()}, "side": strata},
        schema_id="tests.replicates",
    )
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    folds, summary = (f"analyze:{digit * 64}" for digit in "12")
    steps = [
        _step(summary, "feedbax.summarize", _SUMMARY, {"dataset": ProductRef(request_id=folds, role="held_out")},
              produces={"summary": True}),
        _step(folds, "feedbax.split", {"over": "replicate", "folds": 2, "strata": "side"}, {"dataset": _EDGE},
              {"dataset": (_publish(store, data),)}),
    ]
    whole = _read(store, run_job(store, steps, "whole", scratch=_no_scratch)[summary])
    cut_along = []
    take = light_worker._take

    def taking(dataset, dimension, span):
        cut_along.append(dimension)
        return take(dataset, dimension, span)

    monkeypatch.setattr(light_worker, "_take", taking)
    monkeypatch.setattr(memory, "claim", lambda need, least, **_: memory.Grant(least))
    cut = _read(store, run_job(store, steps, "cut", scratch=_no_scratch)[summary])
    assert set(cut_along) == {"cell"} and len(cut_along) == CELLS
    for name, array in cut.items():
        np.testing.assert_array_equal(array, whole[name])


def test_inputs_drawn_differently_over_one_dimension_are_refused_at_run(tmp_path):
    """Caught: two datasets resampled by unrelated draws combined member by member as if drawn together."""
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    first, second, combined = (f"analyze:{digit * 64}" for digit in "123")
    steps = [
        _step(combined, "feedbax.compute", {
            "values": {"sum": "speed + other"}, "names": {"other": {"input": "b", "variable": "speed"}},
        }, {"dataset": ProductRef(request_id=first, role="resampled"), "b": ProductRef(request_id=second, role="resampled")},
            produces={"values": True}),
        _step(first, "feedbax.resample", _RESAMPLE, {"dataset": _EDGE}, {"dataset": (_publish(store, _data(_values())),)}),
        _step(second, "feedbax.resample", _RESAMPLE | {"seed": SEED + 1}, {"dataset": _EDGE},
              {"dataset": (_publish(store, _data(_values() + 1)),)}),
    ]
    outcome = run_job(store, steps, "refused", scratch=_no_scratch)[combined]
    assert not isinstance(outcome, Made) and "drawn differently" in outcome.error["message"]
