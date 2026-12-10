"""Builders shared by the tests of evaluate documents."""

from copy import deepcopy

from feedbax.contracts.project import diff
from tests.support.managed_train_fixture import managed_evaluation_step, managed_train_project

TASK = "simple-reaches-task"


MASS = {"composites": [], "element": {"kind": "field", "parent": {"kind": "component", "id": "plant"}, "path": ["fields", "mass"]}}


PUSH = {"kind": "intervention", "id": "push", "operation": "Scale", "operands": {"factor": {"kind": "value", "value": 0.5}}}


def _data():
    data = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    data["documents"]["model"] = data["documents"].pop("point-mass")
    fee = data["steps"].pop("train")
    fee["base"]["inline"]["seed"] = 0
    fee["base"]["inline"]["trial_documents"]["model"] = {"document": "model"}
    data["steps"] = {"fee": fee, "check": managed_evaluation_step("fee")}
    return data


def _model(data, name="model"):
    return deepcopy(data["documents"][name]["payload"])


def with_mass(payload, mass):
    payload["interior"]["components"]["plant"].setdefault("fields", {})["mass"] = mass
    return payload


def with_push(payload):
    payload["interior"]["wires"]["drive"]["attachments"] = {
        PUSH["id"]: {key: deepcopy(value) for key, value in PUSH.items() if key != "id"},
    }
    return payload


def _based(data, name, content, base="model"):
    data["documents"][name] = {
        "label": "Document",
        "schema": data["documents"][base]["schema"], "base": {"document": base},
        "differences": {
            path: value.model_dump(mode="json") for path, value in diff(_model(data, base), content).items()
        },
    }


def _reads(data, step, role, document):
    data["steps"][step]["base"]["inline"].setdefault("trial_documents", {})[role] = {"document": document}
