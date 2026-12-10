"""Builders shared by the tests of set view."""

from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from feedbax.contracts.project import Project
from feedbax.web.app import create_app
from tests.support.saved_project import save_project
from web.e2e.studio.fixtures.canonical_train import hold_campaign_files

PROJECT = "bank"


BASE = f"/api/projects/{PROJECT}"


SIGNS = {"minus": {"value": -1, "label": "−"}, "plus": {"value": 1, "label": "+"}}


AXES = {"x": "[1, 0]", "y": "[0, 1]"}


def window(offset: str) -> dict:
    return {"spans": [{
        "kind": "interval", "start": {"anchor": {"kind": "trial", "edge": "start"}, "offset": offset},
        "end": {"offset": "5 st"},
    }]}


def _push(variable: str) -> dict:
    return {
        "kind": "intervention", "operation": "add", "operands": {"value": {"kind": "task", "variable": variable}},
        "window": window("10 st"),
    }


def family(label: str, variable: str, rule: str, wire: str) -> dict:
    return {
        "label": label, "over": {"axis": AXES, "sign": SIGNS},
        "task_variables": {variable: {"label": variable.title(), "type": {"base": "real", "shape": [2]}, "value": rule}},
        "differences": {f"{wire}/attachments/{variable}-pulse": {"value": _push(variable)}},
    }


def _raw() -> dict:
    files = hold_campaign_files()
    documents = {file["id"]: file["document"] for file in files if file["kind"] == "document"}
    steps = {file["id"]: file["step"] for file in files if file["kind"] == "step"}
    model = documents["heavy-point-mass"]["differences"]
    model["/interior/components/motor"] = {"value": {
        "kind": "composite", "label": "Motor",
        "ports": {
            "inputs": {"in": {"label": "In", "type": {"shape": [2]}}},
            "outputs": {"out": {"label": "Out", "type": {"shape": [2]}}},
        },
        "interior": {"wires": {"pass": {
            "source": {"owner": "inputs", "port": "in"}, "target": {"owner": "outputs", "port": "out"},
        }}},
    }}
    model["/interior/wires/drive/target"] = {"value": {"owner": "component", "component": "motor", "port": "in"}}
    model["/interior/wires/moved"] = {"value": {
        "source": {"owner": "component", "component": "motor", "port": "out"},
        "target": {"owner": "component", "component": "plant", "port": "force"},
    }}
    documents["bank"] = {"schema": "feedbax.set_document.v2", "label": "Bank", "payload": {"entries": {
        "nominal": {"label": "Nominal"},
        "pulse": family("Command pulse", "kick", "0.5 * sign * axis", "/interior/wires/drive"),
        "inner": family("Inner pulse", "amplitude", "0.1 * sign * axis", "/interior/components/motor/interior/wires/pass"),
    }}}
    documents["variants"] = {"schema": "feedbax.set_document.v2", "label": "Variants", "payload": {"entries": {
        "heavy": {"label": "Heavy", "differences": {"/interior/components/plant/fields/mass": {"value": 3}}},
        "kicked": {
            "label": "Kicked",
            "task_variables": {"push": {"label": "Push", "type": {"base": "real", "shape": [2]}, "value": "[0.1, 0]"}},
            "differences": {"/interior/wires/drive/attachments/push-pulse": {"value": _push("push")}},
        },
    }}}
    train = steps["train"]
    train["set_fields"] = {"kicks": {"axis": {"set": "bank"}, "sampling": {"kind": "weighted"}}}
    check = steps["kick-check"]
    check["sweep"] = {"axes": {"kick": {"set": "bank"}}}
    steps["train-2"] = deepcopy(train) | {"label": "Second training"}
    steps["check-2"] = deepcopy(check) | {"label": "Second check"}
    plain = {key: value for key, value in deepcopy(train).items() if key != "set_fields"}
    steps["plain"] = plain | {"label": "Plain training"}
    steps["varied"] = deepcopy(train) | {"label": "Varied training", "set_fields": {
        "v": {"axis": {"set": "variants"}, "sampling": {"kind": "weighted"}},
    }}
    return {"documents": documents, "steps": steps}


@pytest.fixture
def studio(tmp_path):
    app = create_app(projects_dir=tmp_path)
    folders = app.state.project_folders
    save_project(folders.root / PROJECT, Project.model_validate(_raw()))
    with TestClient(app) as client:
        yield folders, client
