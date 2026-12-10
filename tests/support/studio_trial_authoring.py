"""Builders shared by the tests of studio trial authoring."""

from tests.support.document_train_pair import authored_documents, document_project
from tests.support.plugins.reaching_task import REACHING_TASK


def python_project():
    raw = document_project(authored_documents(), evaluation=True)
    model = raw["documents"]["reach-model"]["payload"]
    raw["documents"]["reach-model"]["payload"] = {"step_seconds": model["step_seconds"], "ports": {}, "interior": {}}
    raw["documents"]["task"] = {
        "label": "Task",
        "schema": "feedbax.spec.python_task",
        "payload": {"type": REACHING_TASK, "params": {}},
    }
    raw["documents"]["objective"]["payload"]["terms"] = {}
    documents = raw["steps"]["train"]["base"]["inline"]["trial_documents"]
    documents.pop("input_bindings")
    documents.update(task=None, python_task={"document": "task"})
    raw["steps"]["baseline"]["base"]["inline"]["params"]["trial_set"] = {"kind": "sample", "count": 1}
    return raw
