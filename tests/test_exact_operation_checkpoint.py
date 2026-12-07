"""An Analyze model role uses its chosen publications after Train has finished."""

import json
import os
import shutil

import numpy as np
import pytest

from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.effective_success import CheckpointSeriesValue, success_content_ref
from feedbax.contracts.project import Project
from feedbax.application.project_writer import dump_text_project
from feedbax.contracts.project_io import ProjectConfiguration
from feedbax.jobs import JobService
from feedbax.host.light_jobs import dataset_member
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import open_stored_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.application.composition import load_application
from feedbax.project_folder import ProjectFolder
from tests.support.managed_train_fixture import managed_train_project
from tests.support.host import private_host as host, job_row, wait_until  # noqa: F401 -- pytest fixture


_ROUND = pytest.mark.real_process(
    "A plugin distribution installed for this test must reach a real worker's training methods and operations."
)

_PROBE = '''
from typing import Annotated

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from pydantic import BaseModel

from feedbax.analysis.operations import DatasetOutput, operation
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.operation import DatasetPort, JaxOperation, ModelPort
from feedbax.dataset import Dataset, Variable
from feedbax.runtime.graph import Graph
from feedbax.training.methods import TrainingState, training_method


class Settings(BaseModel):
    pass


def weight(model):
    return model.nodes["readout"].layer.weight


def initialize(settings, model, key):
    return TrainingState(eqx.tree_at(weight, model, replace_fn=jnp.ones_like), ())


@training_method(settings=Settings, init=initialize)
def increment(state, ctx):
    return TrainingState(eqx.tree_at(weight, state.model, replace_fn=lambda value: value + 1), ()), {}


@operation(settings=Settings, numerical=JaxOperation(backend="cpu", floating_point_bits=32))
def read_weight(model: Annotated[Graph, ModelPort(label="Model")], params: Settings) -> Annotated[
    Dataset, DatasetOutput("weight", DatasetPort(schema_ids=("checkpoint_probe.weight.v1",)), label="Weight"),
]:
    return Dataset.from_arrays(
        {"weight": Variable(weight(model)[0, 0], ())}, schema_id="checkpoint_probe.weight.v1",
    )


@operation(settings=Settings, numerical=JaxOperation(backend="cpu", floating_point_bits=32))
def read_row(model: Annotated[Graph, ModelPort(label="Model")], params: Settings) -> Annotated[
    Dataset, DatasetOutput("row", DatasetPort(
        schema_ids=("checkpoint_probe.row.v1",),
        variables={"weight": FieldDescriptor(dims=("unit",), dtype="float", label="Weight")},
        coordinates={"unit": FieldDescriptor(dims=("unit",), dtype="int", label="Unit")},
    ), label="Row"),
]:
    row = weight(model)[0]
    return Dataset.from_arrays(
        {"weight": Variable(row, ("unit",), label="Weight")},
        coords={"unit": Variable(np.arange(row.shape[0]), ("unit",), label="Unit")},
        schema_id="checkpoint_probe.row.v1",
    )
'''


class _Probe:
    """A project whose Train sets a readout weight to one and adds one per update, saving updates 0, 2 and 3."""

    def __init__(self, request, tmp_path):
        self.host = request.getfixturevalue("host")
        self.host.policy(compute=1)
        registries = load_application().bundle
        self.folders = ProjectFolder(
            tmp_path / "projects", components=registries.components, python_tasks=registries.python_tasks,
            operations=registries.operations, functions=registries.expression_functions,
            training_methods=registries.training_methods,
        )
        self.jobs = JobService(self.host, registries)
        self.raw = managed_train_project(batches=3).model_dump(mode="json", by_alias=True, exclude_unset=True)
        authored = self.raw["steps"]["train"]["base"]["inline"]
        authored.update(method="checkpoint_probe.increment", settings={}, seed=7)
        authored["training_config"].update(n_batches=3, batch_size=1, checkpoints=[{"every": 2}], replicates=1)

    def save(self):
        for name, data in dump_text_project(
            Project.model_validate(self.raw), ProjectConfiguration(project="probe", store="results"),
        ).items():
            path = self.folders.root / "probe" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        review = self.folders.read_plan("probe", revision=None)
        assert not review.plan.diagnostics, [(d.path, d.detail) for d in review.plan.diagnostics]
        return review

    def run(self, review, *steps):
        keys = tuple(row.key for row in review.plan.rows if row.key.step in steps)
        result = self.jobs.admit_plan(self.folders, review, run_keys=keys, token="-".join(steps))
        items = [item for item in result.items if json.loads(item.run_key.split("/")[0])[1] in steps]
        assert len(items) == len(keys)
        assert all(item.job_id is not None and item.disposition == "admitted" for item in items), result

        def settled():
            rows = [job_row(self.host, item.job_id) for item in items]
            return rows if all(row is not None and row["outcome"] is not None for row in rows) else None

        return wait_until(settled)

    def analyze(self, name, document, selector):
        self.raw["steps"][name] = {
            "label": name.capitalize(),
            "kind": "analyze", "base": {"document": document},
            "inputs": {"model": {"step": "train", "checkpoint": selector}},
            "sweep": {"axes": {"model": {"input": "model"}}},
        }

    def document(self, name, operation):
        self.raw["documents"][name] = {"label": name, "schema": ANALYSIS_SCHEMA, "payload": {
            "inputs": {"model": {"kind": "model"}},
            "operations": {operation: {
                "label": "Read", "operation": f"checkpoint_probe.{operation}", "inputs": {"model": {"input": "model"}},
            }},
        }}


@pytest.fixture
def probe(request, tmp_path, monkeypatch):
    package = tmp_path / "checkpoint_probe"
    package.mkdir()
    (package / "__init__.py").write_text(_PROBE)
    metadata = tmp_path / "checkpoint_probe-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: checkpoint-probe\nVersion: 1.0\n")
    (metadata / "entry_points.txt").write_text("[feedbax.plugins]\nprobe = checkpoint_probe\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (str(tmp_path), os.environ.get("PYTHONPATH")))))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    return _Probe(request, tmp_path)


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
