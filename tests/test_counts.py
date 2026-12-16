"""Counts on a dataset stand for its members gathered as many times as each draw counts them: a reduction that
accepts counts weights by them, one that does not runs once per draw on the members gathered, and either equals the
same reduction run on the gathered members."""

import numpy as np
import pytest

from typing import Annotated

from feedbax.analysis.operation_inputs import dataset_port
from feedbax.analysis.operations import DatasetOutput, OperationDeclaration, OperationRegistry
from feedbax.builtins import summary_operations
from feedbax.contracts.base import StrictModel
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.operation import DatasetInputPort, DatasetPort
from feedbax.host.operation_runtime import run_operation
from feedbax.plugins.declarations import DistributionSource
from feedbax.builtins.summary_operations import SummaryParameters, summarize
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE, DatasetDescriptor, counted
from feedbax.contracts.effective_success import BoundMember
from feedbax.contracts.request_identity import DecodedRequest
from feedbax.contracts.request_refs import ALONE_KEY, InputMember, ProductRef
from feedbax.contracts.request_specs import AnalysisRequestSpec
from feedbax.dataset import Dataset, Variable
from feedbax.host import light_worker, memory
from feedbax.host.light_worker import JobStep, Made, run_job
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import dataset_member, open_stored_dataset, publish_dataset

UNITS, DRAWS = 6, 25


def _counts(seed: int = 1) -> np.ndarray:
    """Bootstrap counts over the units, the first draw the data as observed."""
    rng = np.random.default_rng(seed)
    counts = np.zeros((DRAWS, UNITS), dtype=np.int64)
    counts[0] = 1
    np.add.at(counts, (np.arange(1, DRAWS)[:, None], rng.integers(0, UNITS, (DRAWS - 1, UNITS))), 1)
    return counts


def _data(values: np.ndarray, counts: np.ndarray | None = None) -> Dataset:
    units = values.shape[0]
    coords = {
        "replicate": Variable(np.asarray([f"r{index}" for index in range(units)]), ("replicate",), dtype="text"),
        "side": Variable(np.asarray(["left", "right", "left", "right"]), ("trial",), dtype="text"),
        "cell": Variable(np.arange(values.shape[2], dtype=float), ("cell",), dtype="float"),
    }
    if counts is not None:
        coords["counts"] = Variable(counts, ("resample", "replicate"), dtype="int", counts="replicate")
    return Dataset.from_arrays({
        "speed": Variable(values, ("replicate", "trial", "cell"), dtype="float", units="m/s"),
        "force": Variable(2 * values + 1, ("replicate", "trial", "cell"), dtype="float", units="N"),
    }, coords=coords, schema_id="tests.counted")


def _values(nan: bool = True, cells: int = 5) -> np.ndarray:
    rng = np.random.default_rng(0)
    values = rng.normal(3.0, 1.0, (UNITS, 4, cells))
    if nan:
        values[rng.random(values.shape) < 0.15] = np.nan
    return values


def _gathered(values: np.ndarray, counts: np.ndarray, draw: int) -> Dataset:
    return _data(values[np.repeat(np.arange(UNITS), counts[draw])])


@pytest.mark.parametrize("settings", [
    {"variable": "speed", "over": ["replicate"]},
    {"over": ["trial", "replicate"]},
    {"variable": "speed", "over": ["replicate", "trial"], "by": ["side"]},
], ids=["one variable", "every variable", "groups"])
def test_summarize_with_counts_equals_summarize_over_the_members_gathered(settings):
    """Caught: weights that differ from repeating a member, NaN members counted, a draw of one member given a spread,
    or draws placed other than in front."""
    values, counts = _values(), _counts()
    params = SummaryParameters.model_validate({**settings, "ddof": 1})
    weighted = summarize(dataset=_data(values, counts), params=params)
    assert "counts" not in weighted.descriptor.coords
    for draw in range(DRAWS):
        gathered = summarize(dataset=_gathered(values, counts, draw), params=params)
        for name, field in gathered.descriptor.variables.items():
            assert weighted.descriptor.variables[name].dims == ("resample", *field.dims)
            np.testing.assert_allclose(
                np.asarray(weighted.data(name))[draw], np.asarray(gathered.data(name)), rtol=1e-12, atol=1e-12,
            )


def test_counts_are_carried_while_the_dimension_they_count_survives_and_planned_from_ports_alone():
    """Caught: counts dropped by an operation that keeps their dimension (a mean of the data as observed returned for
    every draw), or a planned port that does not know the draws a summary returns."""
    counts = _counts()
    data = _data(_values(), counts)
    registry = light_worker.operation_application().operations
    summary = registry.resolve("feedbax.summarize").value
    over_trial = SummaryParameters(variable="speed", over=("trial",), ddof=1)
    kept = summarize(dataset=data, params=over_trial)
    assert kept.descriptor.coords["counts"] == data.descriptor.coords["counts"]
    np.testing.assert_array_equal(kept.data("counts"), counts)
    port = dataset_port(data)
    assert summary.resolve_output({"dataset": port}, over_trial).coordinates["counts"].counts == "replicate"
    reduced = summary.resolve_output({"dataset": port}, SummaryParameters(variable="speed", over=("replicate",), ddof=1))
    assert "counts" not in reduced.coordinates and reduced.variables["mean"].dims == ("resample", "trial", "cell")


def test_a_counts_coordinate_states_its_draws_and_is_never_a_variable():
    """Caught: a stored dataset whose counts cannot be told from an integer coordinate, or counts on a variable that
    no reduction would see."""
    data = _data(_values(), _counts())
    stored = DatasetDescriptor.from_json_value(data.descriptor.json_value())
    assert stored.coords["counts"].counts == "replicate" and counted(stored.coords)["counts"].draws == "resample"
    assert "counts" not in _data(_values()).descriptor.json_value()["coords"]["cell"]
    with pytest.raises(ValueError, match="count a dimension"):
        Dataset.from_arrays({"counts": Variable(_counts(), ("resample", "replicate"), dtype="int", counts="replicate")})


def _publish(store: ImmutableArtifactBlobProvider, dataset: Dataset) -> BoundMember:
    stored = publish_dataset(store, dataset)
    return BoundMember(
        key=ALONE_KEY, content=stored.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}),
        descriptor={"descriptor_sha256": stored.descriptor_sha256},
    )


def _request(request: str, key: str, source: ProductRef, settings: dict) -> DecodedRequest:
    model = light_worker.operation_application().operations.resolve(key).value.parameter_model
    return DecodedRequest("analyze", AnalysisRequestSpec(
        analysis_type=key, params=model.model_validate(settings).model_dump(mode="json"),
    ), {"dataset": (InputMember(reference=source),)}, request)


_STATES = ProductRef(request_id=f"evaluate:{'0' * 64}", role="states")


def _no_scratch():
    raise AssertionError("Every output of this job is kept.")


def _output(store: ImmutableArtifactBlobProvider, outcome) -> tuple[DatasetDescriptor, dict[str, np.ndarray]]:
    """The descriptor and arrays of the one output an outcome made, read back from the Store."""
    assert isinstance(outcome, Made), outcome
    (product,) = outcome.products[next(iter(outcome.products))]
    member = BoundMember(key=ALONE_KEY, content=product.content, descriptor=product.descriptor)
    with open_stored_dataset(store, dataset_member(member)) as dataset:
        descriptor = dataset.descriptor
        return descriptor, {name: np.asarray(dataset.data(name)) for name in (*descriptor.variables, *descriptor.coords)}


def test_a_reduction_that_does_not_accept_counts_runs_once_per_draw_on_the_members_gathered(tmp_path):
    """Caught: a reduction that cannot weight given the data as observed for every draw, draws stacked out of order,
    or a Plan that does not know the draws it returns."""
    values, counts = _values(nan=False), _counts()
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    peak = light_worker.operation_application().operations.resolve("feedbax.peak")
    settings = {"variable": "speed", "over": "replicate"}
    request = _request(f"analyze:{'1' * 64}", "feedbax.peak", _STATES, settings)
    data = _data(values, counts)
    step = JobStep(request, peak, {"dataset": (_publish(store, data),)}, {"peak": True})
    outcome = run_job(store, [step], "drawn", scratch=_no_scratch)[request.id]
    descriptor, result = _output(store, outcome)
    planned = peak.value.resolve_output({"dataset": dataset_port(data, selected_coordinates=("replicate",))}, peak.value.parameter_model.model_validate(settings))
    assert descriptor.variables["peak"].dims == planned.variables["peak"].dims == ("resample", "trial", "cell")
    ids = np.asarray([f"r{index}" for index in range(UNITS)])
    for draw in range(DRAWS):
        members = np.repeat(np.arange(UNITS), counts[draw])
        gathered = values[members]
        np.testing.assert_array_equal(result["peak"][draw], gathered.max(axis=0))
        np.testing.assert_array_equal(result["peak_at"][draw], ids[members][gathered.argmax(axis=0)])


def test_a_reduction_that_reads_across_counts_and_keeps_them_is_refused_at_plan():
    """Caught: an operation run per draw whose output's members are draws, not the members its coordinates name."""
    difference = light_worker.operation_application().operations.resolve("feedbax.difference").value
    params = difference.parameter_model.model_validate({"baseline": {"coordinate": "replicate", "value": "r0"}})
    planned = difference.resolve_output({"dataset": dataset_port(_data(_values(), _counts()))}, params)
    assert isinstance(planned, tuple) and planned[0].loc == ("inputs", "dataset") and "Resample" in planned[0].message


def test_a_job_with_counts_is_cut_across_the_statistics_dimensions(tmp_path, monkeypatch):
    """Caught: a job cut along the draws or along the counted members, which a percentile or a weighted mean reads
    across, or blocks whose results differ from the job run whole."""
    values, counts = _values(cells=12), _counts()
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    summarize_operation = light_worker.operation_application().operations.resolve("feedbax.summarize")
    first, second = (f"analyze:{digit * 64}" for digit in "12")
    steps = [
        JobStep(_request(second, "feedbax.summarize", ProductRef(request_id=first, role="summary"), {
            "variable": "mean", "over": ["trial"], "ddof": 0,
        }), summarize_operation, {}, {"summary": True}),
        JobStep(_request(first, "feedbax.summarize", _STATES, {"variable": "speed", "over": ["replicate"], "ddof": 1}),
                summarize_operation, {"dataset": (_publish(store, _data(values, counts)),)}, {"summary": None}),
    ]
    _, whole = _output(store, run_job(store, steps, "whole", scratch=_no_scratch)[second])
    cut_along = []
    take = light_worker._take

    def taking(dataset, dimension, span):
        cut_along.append(dimension)
        return take(dataset, dimension, span)

    monkeypatch.setattr(light_worker, "_take", taking)
    monkeypatch.setattr(memory, "claim", lambda need, least, **_: memory.Grant(least))
    descriptor, cut = _output(store, run_job(store, steps, "cut", scratch=_no_scratch)[second])
    assert set(cut_along) == {"cell"} and len(cut_along) == values.shape[2]
    assert descriptor.variables["mean"].dims == ("resample", "cell")
    np.testing.assert_allclose(cut["mean"], whole["mean"], rtol=1e-12)


class _Nothing(StrictModel):
    pass


def _twice(
    dataset: Annotated[Dataset, DatasetInputPort(label="Dataset", schema_ids=("tests.counted",), variables={
        "speed": FieldDescriptor(dims=("trial", "cell"), dtype="float", label="Speed"),
    })],
    params: _Nothing,
) -> Annotated[Dataset, DatasetOutput("twice", DatasetPort(schema_ids=("tests.twice",), variables={
    "twice": FieldDescriptor(dims=("trial", "cell"), dtype="float", label="Twice"),
}), label="Twice", carries="dataset")]:
    return Dataset.from_arrays(
        {"twice": Variable(2 * np.asarray(dataset.data("speed")), ("trial", "cell"), dtype="float")},
        schema_id="tests.twice",
    )


def test_counts_of_the_replicates_survive_an_operation_run_one_replicate_at_a_time(tmp_path):
    """Caught: counts lost by an operation written for one replicate, whose replicates the runtime maps and restacks."""
    registry = OperationRegistry()
    registry.register_declaration(
        _twice, OperationDeclaration(settings_model=_Nothing), key="tests.twice", source=DistributionSource("t", "t", "0"),
    )
    counts = _counts()
    (output,) = run_operation(
        registry.resolve("tests.twice"), _Nothing(), {}, {"dataset": _data(_values(), counts)},
        registry=light_worker.operation_application(), artifacts=ImmutableArtifactBlobProvider(tmp_path),
    ).values()
    assert output.descriptor.coords["counts"].counts == "replicate"
    np.testing.assert_array_equal(output.data("counts"), counts)


def test_a_job_whose_output_alone_exceeds_memory_is_refused_with_its_size(tmp_path, monkeypatch):
    """Caught: an output too large for memory cut into blocks it must be held whole after, or refused without saying
    which output and how large."""
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    operation = light_worker.operation_application().operations.resolve("feedbax.summarize")
    request = _request(f"analyze:{'1' * 64}", "feedbax.summarize", _STATES, {"over": ["replicate"], "ddof": 1})
    step = JobStep(request, operation, {"dataset": (_publish(store, _data(_values(), _counts())),)}, {"summary": True})
    monkeypatch.setattr(memory, "claim", lambda need, least, **_: memory.Refused(needed=least, budget=1000))
    (outcome,) = run_job(store, [step], "refused", scratch=_no_scratch).values()
    assert not isinstance(outcome, Made) and outcome.error["message"].startswith("Its output needs ")


def test_a_summary_with_counts_makes_only_the_statistics_its_readers_read(tmp_path, monkeypatch):
    """Caught: every statistic made for every draw when a reader in the job reads one, or a kept summary missing one."""
    values, counts = _values(), _counts()
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    operation = light_worker.operation_application().operations.resolve("feedbax.summarize")
    first, second = (f"analyze:{digit * 64}" for digit in "12")
    made = []
    weighted = summary_operations._weighted

    def making(member, statistics, params, weights):
        made.append(set(statistics))
        return weighted(member, statistics, params, weights)

    monkeypatch.setattr(summary_operations, "_weighted", making)
    for kept in (None, True):
        made.clear()
        steps = [
            JobStep(_request(second, "feedbax.summarize", ProductRef(request_id=first, role="summary"), {
                "variable": "mean", "over": ["trial"], "ddof": 0,
            }), operation, {}, {"summary": True}),
            JobStep(_request(first, "feedbax.summarize", _STATES, {
                "variable": "speed", "over": ["replicate"], "ddof": 1,
            }), operation, {"dataset": (_publish(store, _data(values, counts)),)}, {"summary": kept}),
        ]
        outcomes = run_job(store, steps, "kept" if kept else "read", scratch=_no_scratch)
        assert all(isinstance(outcome, Made) for outcome in outcomes.values())
        assert made == ([{"mean"}] if kept is None else [set(summary_operations._NEEDS)])
