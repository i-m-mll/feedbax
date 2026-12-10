"""Builders shared by the tests of exact operation checkpoint."""

import json
import os

import pytest

from feedbax.application.composition import load_application
from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.project import Project
from feedbax.jobs import JobService
from feedbax.project_folder import ProjectFolder
from tests.support.host import job_row, wait_until
from tests.support.managed_train_fixture import managed_train_project
from tests.support.saved_project import save_project

PROBE = '''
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


class Probe:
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
        save_project(self.folders.root / "probe", Project.model_validate(self.raw))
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
    (package / "__init__.py").write_text(PROBE)
    metadata = tmp_path / "checkpoint_probe-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: checkpoint-probe\nVersion: 1.0\n")
    (metadata / "entry_points.txt").write_text("[feedbax.plugins]\nprobe = checkpoint_probe\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (str(tmp_path), os.environ.get("PYTHONPATH")))))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    return Probe(request, tmp_path)
