"""Builders shared by the tests of set document plan."""

from copy import deepcopy

from feedbax.contracts.project import Project
from feedbax.contracts.set_document import SET_DOCUMENT_SCHEMA_ID
from feedbax.planner.project_plan import compile_project
from tests.support.document_train_pair import authored_documents, document_project
from tests.support.application_registry import application_registries

GAIN = {
    "kind": "leaf", "label": "Gain", "type": "feedbax.Scale", "revision": None, "fields": {"scale": 0.5},
    "port_counts": {}, "attachments": {"sources": {}, "sinks": {}},
}


def _entries():
    return {
        "gain": {"label": "Gain", "differences": {
            "/interior/components/gain": {"value": GAIN},
            "/interior/wires/plant-wire/target": {"value": {"owner": "component", "component": "gain", "port": "input"}},
            "/interior/wires/gain-wire": {"value": {
                "source": {"owner": "component", "component": "gain", "port": "output"},
                "target": {"owner": "component", "component": "plant", "port": "force"},
            }},
        }},
        "scaled": {"label": "Scaled force", "differences": {"/interior/wires/plant-wire/attachments": {"value": {
            "scale": {"kind": "intervention", "operation": "Scale", "operands": {"factor": {"kind": "value", "value": 0.5}}},
        }}}},
        "heavy": {"label": "Heavy", "differences": {"/interior/components/plant/fields/mass": {"value": 2.0}}},
    }


def _project(entries=None):
    raw = document_project(authored_documents(), evaluation=True)
    raw["steps"]["plain"] = deepcopy(raw["steps"]["train"])
    evaluate = raw["steps"]["baseline"]
    evaluate["inputs"]["subject"]["step"] = "plain"
    evaluate["base"]["inline"]["trial_documents"] = {"model": {"document": "reach-model"}}
    raw["documents"]["alterations"] = {
        "label": "Alterations",
        "schema": SET_DOCUMENT_SCHEMA_ID, "payload": {"entries": entries or _entries()},
    }
    for step in ("train", "baseline"):
        raw["steps"][step]["sweep"] = {"axes": {"alteration": {"set": "alterations"}}}
    return raw


def _plan(raw, *, source_runs=()):
    return compile_project(Project.model_validate(raw), application_registries(), source_runs=source_runs)
