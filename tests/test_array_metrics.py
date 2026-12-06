"""A method's per-update record with named dimensions: saved described, and kept out of the live views."""

from base64 import b64decode
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from feedbax.application.composition import load_application
from feedbax.application.project_writer import dump_text_project
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.effective_success import success_content_ref
from feedbax.contracts.project import Project
from feedbax.contracts.project_io import ProjectConfiguration
from feedbax.jobs import JobService
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.train_metrics import (
    MetricDelta, metric_descriptions, metric_segments, read_final_train_metrics, read_metric_prefix, train_metrics_ref,
)
from feedbax.project_folder import ProjectFolder
from feedbax.training.methods import MetricDescription
from tests.support import array_metric_method
from tests.support.host import wait_until
from tests.support.managed_train_fixture import managed_train_project

_UPDATES = 4
_REPLICATES = 2
_BANDS = ["low", "mid", "high", "top"]


@pytest.fixture
def recorded_method(tmp_path, monkeypatch):
    """The recorded method installed as a plugin of this process and the Hosts it starts."""
    plugins = tmp_path / "plugins"
    package = plugins / "array_metric_probe"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(Path(array_metric_method.__file__).read_text())
    metadata = plugins / "array_metric_probe-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: array-metric-probe\nVersion: 1.0\n")
    (metadata / "entry_points.txt").write_text("[feedbax.plugins]\narray_metric_probe = array_metric_probe\n")
    monkeypatch.syspath_prepend(str(plugins))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (str(plugins), os.environ.get("PYTHONPATH")))))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    yield load_application().bundle
    for name in [name for name in sys.modules if name.split(".")[0] == "array_metric_probe"]:
        del sys.modules[name]


def test_a_record_is_saved_with_its_dimensions_and_left_out_of_live_progress_and_the_chart(
    tmp_path, recorded_method, request,
):
    host = request.getfixturevalue("private_host")
    registries = recorded_method
    folders = ProjectFolder(
        tmp_path / "projects", components=registries.components, python_tasks=registries.python_tasks,
        operations=registries.operations, functions=registries.expression_functions,
        training_methods=registries.training_methods,
    )
    raw = managed_train_project(batches=_UPDATES).model_dump(mode="json", by_alias=True, exclude_unset=True)
    authored = raw["steps"]["train"]["base"]["inline"]
    authored.update(method="array_metric_probe.recorded", settings={"bands": _BANDS}, seed=5)
    authored["training_config"].update(n_batches=_UPDATES, batch_size=2, checkpoints=[{"every": 2}], replicates=_REPLICATES)
    for name, data in dump_text_project(
        Project.model_validate(raw), ProjectConfiguration(project="recorded", store=str(tmp_path / "results")),
    ).items():
        path = folders.root / "recorded" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    plan = folders.read_plan("recorded", revision=None)
    assert not plan.plan.diagnostics, plan.plan.diagnostics
    jobs = JobService(host, registries)
    (run,) = plan.plan.runs
    (item,) = jobs.admit_plan(folders, plan, run_keys=(run.key,), token="recorded").items
    assert item.disposition == "admitted", item.reason

    def finished():
        (row,) = host.jobs(job_id=item.job_id)
        return row if row["outcome"] is not None else None

    row = wait_until(finished)
    assert row["state"] == "succeeded", row["outcome"]
    store = ImmutableArtifactBlobProvider(plan.store_path)
    success = SuccessView(store).read_owned_success(ContentObjectRef.model_validate(row["outcome"]["store_success"]))

    history = read_metric_prefix(store, train_metrics_ref(success.receipt), completed=_UPDATES, origin=0)
    described = metric_descriptions(store, history)
    record = described[("push_energy",)]
    assert (record.label, record.units, record.dims) == ("Push energy", "J", ("level_band", "time", "channel"))
    assert record.coords == {"level_band": tuple(_BANDS), "channel": array_metric_method.CHANNELS}
    assert described[("train_loss",)] == MetricDescription(("train_loss",), "Train loss")
    saved = np.concatenate([segment[("push_energy",)] for segment in metric_segments(store, history)])
    assert saved.shape == (_UPDATES, _REPLICATES, len(_BANDS), array_metric_method.STEPS, 3)

    progress = [
        event["data"] for event in host.events(projects=(plan.project_id,))["events"]
        if event["job_id"] == item.job_id and event["kind"] == "progress"
    ]
    assert any("train_loss" in data["metrics"] for data in progress)
    assert all("push_energy" not in data["metrics"] for data in progress)
    charted = [
        series["path"] for data in progress for series in data.get("metric_interval", {}).get("series", ())
    ]
    assert ["train_loss"] in charted and ["push_energy"] not in charted
    assert not any("metric_problem" in data for data in progress)

    chart = jobs.read_train_metric_history(store=plan.store_path, job_id=item.job_id, intervals=2)
    assert {metric["path"] for metric in chart["metrics"]} >= {("train_loss",), ("grad_norm",)}
    assert ("push_energy",) not in {metric["path"] for metric in chart["metrics"]}

    final = read_final_train_metrics(store, success.receipt, success.receipt.request.id)
    assert np.isfinite(final("train_loss"))


def test_a_record_whose_coordinates_disagree_with_its_shape_is_refused(tmp_path):
    delta = MetricDelta(start=0, previous=None, inherited={}, descriptions=(
        MetricDescription(("energy",), "Energy", dims=("band", "channel"), coords={"channel": ("x", "y", "z")}),
    ))
    with pytest.raises(ValueError, match="Energy has 2 values along channel"):
        delta.write(0, 1, {"energy": np.zeros((1, 1, 4, 2), dtype=np.float32)}, replicas=1)
    with pytest.raises(ValueError, match="Energy has 1 axes"):
        delta.write(0, 1, {"energy": np.zeros((1, 1, 4), dtype=np.float32)}, replicas=1)


def test_an_analyze_draws_train_metrics_against_update_and_overlays_two_train_steps(tmp_path, recorded_method, request):
    """A figure reads a declared record of one Train step against update, and another overlays the losses of two
    Train steps, one line per step and run."""
    host = request.getfixturevalue("private_host")
    host.policy(compute=2, light=1)
    registries = recorded_method
    folders = ProjectFolder(
        tmp_path / "projects", components=registries.components, python_tasks=registries.python_tasks,
        operations=registries.operations, functions=registries.expression_functions,
        training_methods=registries.training_methods,
    )
    raw = managed_train_project(batches=_UPDATES).model_dump(mode="json", by_alias=True, exclude_unset=True)
    train = raw["steps"]["train"]
    train["label"] = "Swept"
    authored = train["base"]["inline"]
    authored.update(method="array_metric_probe.recorded", settings={"bands": _BANDS}, seed=5)
    authored["training_config"].update(n_batches=_UPDATES, batch_size=2, replicates=1)
    train["sweep"] = {"axes": {"copy": {"label": "Copy", "values": {
        name: {"label": label, "patches": {"seed": {"value": seed}}} for name, label, seed in (("a", "A", 5), ("b", "B", 6))
    }}}}
    raw["steps"]["other"] = {key: value for key, value in train.items() if key != "sweep"} | {"label": "Other"}
    raw["steps"]["other"]["base"] = {"inline": {**authored, "seed": 7}}

    def figure(inputs, layers):
        return {"kind": "analyze", "inputs": {"metrics": inputs}, "base": {"inline": {
            "inputs": {"metrics": {"kind": "dataset"}},
            "views": {"plot": {"label": "Plot", "inputs": {"metrics": {"input": "metrics"}}, "figure": {
                "data": ["metrics"], "layout": {"plot": {"row": 1, "col": 1}}, "layers": layers,
            }}},
        }}}

    raw["steps"]["energy"] = figure({"step": "other"}, {"energy": {
        "role": "metrics", "panel": "plot", "mark": "line", "group": ["replicate"],
        "select": {"level_band": "mid", "time": {"index": 0}, "channel": "y"},
        "encode": {"x": "update", "y": "push_energy"},
    }}) | {"label": "Energy"}
    raw["steps"]["losses"] = figure([{"step": "train"}, {"step": "other"}], {"loss": {
        "role": "metrics", "panel": "plot", "mark": "line", "group": ["member", "replicate"],
        "encode": {"x": "update", "y": "train_loss"}, "style": {"label": "{member}"},
    }}) | {"label": "Losses"}
    for name, data in dump_text_project(
        Project.model_validate(raw), ProjectConfiguration(project="recorded", store=str(tmp_path / "results")),
    ).items():
        path = folders.root / "recorded" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    review = folders.read_plan("recorded", revision=None)
    assert not review.plan.diagnostics, [(d.path, d.detail) for d in review.plan.diagnostics]
    jobs = JobService(host, registries)
    result = jobs.admit_plan(folders, review, run_keys=tuple(row.key for row in review.plan.rows), token="all")
    assert all(item.disposition == "admitted" for item in result.items), result

    def finished():
        rows = host.jobs(project=review.project_id)
        return rows if rows and all(row["outcome"] is not None for row in rows) else None

    rows = wait_until(finished)
    assert all(row["state"] == "succeeded" for row in rows), [row["outcome"] for row in rows]
    store = ImmutableArtifactBlobProvider(review.store_path)

    def traces(step):
        (row,) = (row for row in rows if any(
            item.job_id == row["id"] and item.run_key.split("/")[0] == f'["default","{step}","default"]'
            for item in result.items
        ))
        receipt = SuccessView(store).read_success(ContentObjectRef.model_validate(row["outcome"]["store_success"]))
        (product,) = receipt.receipt.products["figure"]
        return json.loads(store.get_object(success_content_ref(product.content)))["data"]

    def array(values):
        return np.frombuffer(b64decode(values["bdata"]), dtype=values["dtype"]) if isinstance(values, dict) else values

    updates = list(range(1, _UPDATES + 1))
    (energy,) = traces("energy")
    assert array(energy["x"]).tolist() == updates
    assert len(array(energy["y"])) == _UPDATES and np.all(np.isfinite(array(energy["y"])))
    losses = traces("losses")
    assert sorted(trace["name"] for trace in losses) == ["Other", "Swept · A", "Swept · B"]
    assert all(array(trace["x"]).tolist() == updates for trace in losses)
    (other,) = (trace for trace in losses if trace["name"] == "Other")
    position = _BANDS.index("mid") * array_metric_method.STEPS * 3 + array_metric_method.CHANNELS.index("y")
    assert np.allclose(array(energy["y"]), (position + 1) * array(other["y"]), rtol=1e-4)
