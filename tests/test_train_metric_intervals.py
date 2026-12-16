"""Read checkpoint-owned metric arrays at a resolution the Studio chart can draw."""

import json
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pytest

from feedbax.contracts.jobs import StudioTrainMetricHistory
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.train_metric_intervals import metric_interval_history
from feedbax.persistence.train_metrics import NO_METRIC_VALUES, MetricDelta, metric_segments, read_metric_prefix
from feedbax.web.api.jobs import router


def _store_history(store, segments, *, origin=0):
    writer = MetricDelta(start=origin, previous=None, inherited={}, head=NO_METRIC_VALUES)
    start = origin
    for end, metrics in segments:
        writer.write(start, end, metrics, replicas=1)
        ref, _ = writer.checkpoint(store, end)
        start = end
    return read_metric_prefix(store, ref, completed=start, origin=origin)


def test_shared_fixture_matches_the_route_bytes_and_roundtrips_float32(tmp_path):
    """The reply holds the declared metrics alone, in declaration order, each with its label."""
    fixture = json.loads((Path(__file__).parent / "fixtures" / "train_metric_intervals.json").read_text())
    store = ImmutableArtifactBlobProvider(tmp_path)
    segments = fixture["segments"]
    history = _store_history(store, [
        (segment["end_inclusive"], {
            "count": np.asarray(values["count"], dtype=np.int32)[:, None],
            "diagnostic": {"signal.with.dot": np.asarray(values["diagnostic"]["signal.with.dot"], dtype=np.float32)[:, None]},
            "loss": np.asarray(values["loss"], dtype=np.float32)[:, None],
            "undeclared": np.asarray(values["undeclared"], dtype=np.int32)[:, None],
        })
        for segment in segments
        for values in [segment["metrics"]]
    ], origin=segments[0]["start_exclusive"])
    labels = tuple((tuple(path), label) for path, label in fixture["labels"])
    arrays = None

    def read(*, store, job_id, intervals):
        nonlocal arrays
        arrays = metric_interval_history(
            ImmutableArtifactBlobProvider(store), history,
            job_id=job_id, attempt_start=segments[0]["start_exclusive"], intervals=intervals, labels=labels,
        )
        return arrays

    app = FastAPI()
    app.include_router(router)
    app.state.job_service = SimpleNamespace(read_train_metric_history=read)
    app.state.project_folders = SimpleNamespace(
        read_authored_snapshot=lambda _project, **_scope: SimpleNamespace(store_path=tmp_path),
    )
    client = TestClient(app)
    endpoint = f"/api/jobs/{fixture['reply']['job_id']}/training-metrics"
    response = client.get(endpoint, params={"project": "projection", "intervals": fixture["intervals"]})
    assert response.status_code == 200, response.text
    assert response.json() == fixture["reply"]
    wire = StudioTrainMetricHistory.model_validate_json(response.content)
    for metric, series in zip(wire.metrics, arrays["metrics"], strict=True):
        for name in ("mean", "min", "max", "final"):
            expected = np.asarray(series[name])
            parsed = np.asarray(getattr(metric, name), dtype=expected.dtype)
            if expected.dtype == np.dtype("float32"):
                finite = np.isfinite(expected)
                np.testing.assert_array_equal(parsed[finite].view(np.uint32), expected[finite].view(np.uint32))
                np.testing.assert_array_equal(~np.isfinite(parsed), ~finite)
            elif expected.dtype.kind == "f":
                np.testing.assert_array_equal(parsed, expected)
    # Dotted text is an authored key, and the stored nonfinite values retain their signs.
    first, last = metric_segments(store, history)
    assert np.isposinf(first[("diagnostic", "signal.with.dot")][1, 1])
    assert np.isneginf(last[("diagnostic", "signal.with.dot")][0, 1])


@pytest.mark.parametrize("updates", (100, 10_000))
def test_interval_count_is_independent_of_saved_update_count(tmp_path, updates):
    store = ImmutableArtifactBlobProvider(tmp_path)
    history = _store_history(store, [(updates, {"loss": np.zeros((updates, 1), dtype=np.float32)})])
    reply = metric_interval_history(store, history, job_id="train", attempt_start=0, intervals=10, labels=((("loss",), "Loss"),))
    assert len(reply["ends"]) == 10 and reply["ends"][-1] == updates


def test_checkpoint_cuts_are_exact_at_every_resolution(tmp_path):
    store = ImmutableArtifactBlobProvider(tmp_path)
    history = _store_history(store, [
        (4, {"ordinary": np.zeros((4, 1), dtype=np.bool_)}),
        (8, {"ordinary": np.ones((4, 1), dtype=np.bool_)}),
        (9, {"ordinary": np.ones((1, 1), dtype=np.bool_)}),
    ])
    for intervals, ends in [(1, [4, 8, 9]), (3, [4, 8, 9]), (7, [2, 4, 6, 8, 9])]:
        history_view = metric_interval_history(
            store, history, job_id="cut", attempt_start=0, intervals=intervals, labels=((("ordinary",), "Ordinary"),),
        )
        assert history_view["ends"] == ends
        (metric,) = history_view["metrics"]
        assert metric["final"] == 1
        assert metric["min"].dtype.kind in "ui"


def test_resume_rejects_changes_in_metric_layout_and_keeps_ambiguous_keys_distinct(tmp_path):
    store = ImmutableArtifactBlobProvider(tmp_path)
    history = _store_history(store, [(1, {
        "a.b": np.array([[1]], dtype=np.int32),
        "a": {"b": np.array([[2]], dtype=np.int32)},
    })])
    (inherited,) = metric_segments(store, history)
    assert inherited[("a.b",)].tolist() == [1] and inherited[("a", "b")].tolist() == [2]
    ref, _ = history.chunks[-1]
    delta = MetricDelta(start=1, previous=ref, inherited=inherited, head=history.chunks[-1][1].values_sha256)
    with pytest.raises(ValueError, match="paths, dtypes or shapes changed"):
        delta.write(1, 2, {"a.b": np.array([[3]], dtype=np.int32), "a": {"b": np.array([[4.]])}}, replicas=1)
