"""An Analyze model role uses its chosen publications after Train has finished."""

import json
import shutil

import numpy as np
import pytest

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.effective_success import CheckpointSeriesValue, success_content_ref
from feedbax.host.light_jobs import dataset_member
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import open_stored_dataset
from feedbax.persistence.effective_success import SuccessView
from tests.support.host import private_host as host, job_row, wait_until  # noqa: F401 -- pytest fixture
from tests.support.exact_operation_checkpoint import probe  # noqa: F401 -- pytest fixture


_ROUND = pytest.mark.real_process(
    "A plugin distribution installed for this test must reach a real worker's training methods and operations."
)


def _product(store, row, role):
    ref = ContentObjectRef.model_validate(row["outcome"]["store_success"])
    receipt = SuccessView(store).read_success(ref).receipt
    (product,) = receipt.products[role]
    return receipt, product


@_ROUND
def test_exact_model_operation_uses_earlier_publication_and_refuses_missing(probe):
    (trained,) = probe.run(probe.save(), "train")
    assert trained["state"] == "succeeded", trained["outcome"]
    probe.document("read-model", "read_weight")
    for name, selector in (("earlier", {"at": 2}), ("last", "last"), ("missing", {"at": 1})):
        probe.analyze(name, "read-model", selector)
    review = probe.save()
    (earlier,) = probe.run(review, "earlier")
    (last,) = probe.run(review, "last")
    (missing,) = probe.run(review, "missing")
    assert earlier["state"] == last["state"] == "succeeded", (earlier["outcome"], last["outcome"])
    assert missing["state"] == "blocked" and missing["outcome"]["error"]["code"] == "input_unavailable"

    store = ImmutableArtifactBlobProvider(review.store_path)
    shutil.rmtree(store.root / "checkpoints" / trained["id"])
    for row, expected in ((earlier, 3), (last, 4)):
        _, product = _product(store, row, "weight")
        with open_stored_dataset(store, dataset_member(product)) as data:
            assert data.data("weight").item() == expected


@_ROUND
def test_a_series_of_checkpoints_runs_the_operation_once_per_saved_update_and_records_the_gaps(probe):
    """The series reads update 0, the saved update 2, and records update 1, which the Train did not save, as a gap.
    A figure over two copies of the Train draws one panel per copy, one line per update."""
    train = probe.raw["steps"]["train"]
    train["sweep"] = {"axes": {"copy": {"label": "Copy", "values": {
        name: {"label": label, "patches": {"seed": {"value": seed}}}
        for name, label, seed in (("a", "A", 7), ("b", "B", 8))
    }}}}
    probe.document("read-model", "read_weight")
    probe.document("read-row", "read_row")
    probe.analyze("series", "read-model", [{"at": 0}, {"at": 1}, {"at": 2}])
    probe.analyze("rows", "read-row", [{"at": 0}, {"at": 2}])
    probe.raw["steps"]["plot"] = {
        "label": "Plot", "kind": "analyze",
        "inputs": {"rows": {"step": "rows", "element": "read_row", "product": "row"}},
        "base": {"inline": {
            "inputs": {"rows": {"kind": "dataset"}},
            "views": {"rows": {"label": "Rows", "inputs": {"rows": {"input": "rows"}}, "figure": {
                "data": ["rows"],
                "layout": {"a": {"row": 1, "col": 1}, "b": {"row": 1, "col": 2}},
                "layers": {
                    copy: {
                        "role": "rows", "panel": copy, "mark": "line", "select": {"copy": copy},
                        "group": ["update"], "encode": {"x": "unit", "y": "weight"},
                    }
                    for copy in ("a", "b")
                },
            }}},
        }},
    }
    review = probe.save()
    trained = probe.run(review, "train")
    assert all(row["state"] == "succeeded" for row in trained), [row["outcome"] for row in trained]
    series = probe.run(review, "series")
    assert len(series) == 2 and all(row["state"] == "succeeded" for row in series), [row["outcome"] for row in series]

    store = ImmutableArtifactBlobProvider(review.store_path)
    receipt, product = _product(store, series[0], "weight")
    with open_stored_dataset(store, dataset_member(product)) as data:
        assert data.data("update").tolist() == [0, 2]
        assert data.descriptor.variables["weight"].dims[0] == "update"
        weights = np.asarray(data.data("weight")).reshape(2, -1)
    assert np.all(weights[1] - weights[0] > 1.5)
    (bound,) = receipt.inputs["model"]
    value = CheckpointSeriesValue.model_validate_json(store.get_object(success_content_ref(bound.content)))
    assert [gap.update for gap in value.gaps] == [1]

    snapshot = probe.host.jobs_snapshot(
        project=review.project_id, job_id=series[0]["id"], start_host=False,
        checkpoint_admission=(str(review.store_path), [series[0]["request"]]),
    )
    assert not snapshot.get("checkpoint_differences"), snapshot.get("checkpoint_differences")
    (plot,) = probe.run(review, "plot")
    assert plot["state"] == "succeeded", plot["outcome"]
    _, figure = _product(store, plot, "figure")
    traces = json.loads(store.get_object(success_content_ref(figure.content)))["data"]
    panels = {}
    for trace in traces:
        panels.setdefault(trace.get("xaxis", "x"), []).append(trace)
    assert len(panels) == 2 and all(len(lines) == 2 for lines in panels.values()), traces
