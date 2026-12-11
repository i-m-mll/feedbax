"""Builders shared by the tests of model archive."""

from shutil import rmtree

import pytest

import equinox as eqx
import jax
import jax.numpy as jnp

from feedbax._frozen_json import thaw_json
from tests.support.application_registry import new_application_registry_bundle
from feedbax.contracts.stored_model import StoredModelDocument
from feedbax.contracts.task_document import StoredTaskDocument
from feedbax.examples import load_shipped_projects
from tests.support.native_model_archive import publish_model_archive


def publish_archive(model, task, registry, transaction):
    def edited(graph):
        weight = graph.nodes["readout"].layer.weight
        return eqx.tree_at(lambda model: model.nodes["readout"].layer.weight, graph, jnp.full_like(weight, 0.25))

    result = publish_model_archive(
        model, task, registry, transaction, input_bindings={"target_pos": "target_pos"}, second_replica=edited,
    )
    rmtree(transaction)
    return result


def delay_archive(root, *, x64):
    project = load_shipped_projects()["point-mass-reaching"]
    raw = thaw_json(project.documents["point-mass"].payload)
    raw["interior"]["wires"]["command"]["attachments"] = {
        "lag": {"kind": "delay", "delay": "2 st"},
    }
    model = StoredModelDocument.model_validate(raw).lower()
    task = StoredTaskDocument.model_validate(project.documents["simple-reaches-task"].payload).lower()
    registry = new_application_registry_bundle()
    with jax.enable_x64(x64):
        return model, registry, *publish_archive(model, task, registry, root)


@pytest.fixture(scope="module")
def native_archive(tmp_path_factory):
    project = load_shipped_projects()["point-mass-reaching"]
    model = StoredModelDocument.model_validate(project.documents["point-mass"].payload).lower()
    task = StoredTaskDocument.model_validate(project.documents["simple-reaches-task"].payload).lower()
    registry = new_application_registry_bundle()
    return model, registry.components, *publish_archive(model, task, registry, tmp_path_factory.mktemp("native-train"))
