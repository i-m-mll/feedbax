"""Builders shared by the tests of trial gain."""

from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID, StoredModelDocument
from feedbax.contracts.task_document import STORED_TASK_DOCUMENT_SCHEMA_ID, StoredTaskDocument
from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from tests.support.linearize import _port
from tests.support.application_registry import application_registries


def component(name, label, *, revision=None, **fields):
    declaration = {"kind": "leaf", "label": label, "type": f"feedbax.{name}", "fields": fields}
    return declaration if revision is None else declaration | {"revision": revision}


def wire(source, target):
    def end(value):
        owner, port = value.split(".")
        if owner in {"inputs", "outputs"}:
            return {"owner": owner, "port": port}
        return {"owner": "component", "component": owner, "port": port}

    return {"source": end(source), "target": end(target)}


def _model(*, noise=True, multiplicative=False):
    components = {
        "drive": component("Sum", "Command"),
        "nonlinear": component("Multiply", "Square"),
        "plant": component("LinearStateSpace", "Plant", revision=3, A=[[-4.]], B=[[8.]], initial_state=[.2],
                            pos_slice=[0, 1], vel_slice=[1, 1], discretization="euler"),
    }
    all_wires = {
        "command": wire("inputs.force", "drive.in_0"),
        "square-a": wire("drive.output", "nonlinear.in_0"),
        "square-b": wire("drive.output", "nonlinear.in_1"),
        "advance": wire("nonlinear.output", "plant.force"),
        "response": wire("nonlinear.output", "outputs.response"),
        "applied": wire("drive.output", "outputs.applied"),
    }
    if noise:
        components["draw"] = component("RandomSample", "Disturbance", sd=.25)
        all_wires["noise"] = wire("draw.output", "drive.in_1")
    if multiplicative:
        components["modulation"] = component("Multiply", "Signal dependent disturbance")
        all_wires.update({
            "noise": wire("draw.output", "modulation.in_1"),
            "modulate": wire("inputs.force", "modulation.in_0"),
            "disturbance": wire("modulation.output", "drive.in_1"),
        })
    return StoredModelDocument.model_validate({
        "step_seconds": "125 ms",
        "ports": {
            "inputs": {"force": {"label": "Force", "type": {"shape": [1]}}},
            "outputs": {
                "response": {"label": "Response", "type": {"shape": [1]}},
                "applied": {"label": "Applied input", "type": {"shape": [1]}},
            },
        },
        "interior": {"components": components, "wires": all_wires},
    })


def _task(members, *, steps=3):
    document = {
        "id": "disturbed-reach",
        "fixed_steps": steps,
        "variables": {"command": {"label": "Command", "type": {"base": "real"}, "value": "U(0.4, 0.6)"}},
        "epochs": {"reach": {"label": "Reach", "end": {"kind": "rest"}}},
        "signals": {"force": {
            "label": "Force", "type": {"base": "real", "shape": [1]},
            "cells": {"reach": {"first_epoch": "reach", "last_epoch": "reach", "value": "vector(command)"}},
        }},
    }
    if members > 1:
        document["validation_trials"] = {
            "repeat": {"label": "Repeats", "member_label": "Repeat {draw}", "over": {"draw": f"0..{members - 1}"}},
        }
    return StoredTaskDocument.model_validate(document)


DRIVE = _port("inputs", "force", "input")


RESPONSE = _port("outputs", "response", "output")


MODULATION = _port("modulation", "output", "output")


def managed_project():
    model = _model(multiplicative=True).model_dump(mode="json", exclude_none=True)
    model["interior"]["components"]["marker"] = component("Constant", "Marker", value=True, dtype="bool")
    model["interior"]["wires"]["show-marker"] = wire("marker.output", "outputs.marker")
    model["ports"]["outputs"]["marker"] = {"label": "Flag", "type": {"base": "boolean"}}
    return {
        "documents": {
            "model": {"label": "Noisy plant", "schema": STORED_MODEL_DOCUMENT_SCHEMA_ID, "payload": model},
            "task": {"label": "Reach draws", "schema": STORED_TASK_DOCUMENT_SCHEMA_ID,
                     "payload": _task(3).model_dump(mode="json", exclude_none=True)},
            "analysis": {
                "label": "Noisy gain", "schema": ANALYSIS_SCHEMA,
                "payload": {
                    "inputs": {"model": {"kind": "model"}, "task": {"kind": "task"}},
                    "operations": {"gain": {
                        "label": "Noisy gain", "operation": "feedbax.trial_gain",
                        "inputs": {"model": {"input": "model"}, "task": {"input": "task"}},
                        "params": {
                            "inputs": [DRIVE.model_dump(mode="json")],
                            "outputs": [RESPONSE.model_dump(mode="json")],
                            "noise": "realised", "hold": [MODULATION.model_dump(mode="json")], "seed": 13,
                        },
                    }},
                },
            },
        },
        "steps": {"analyze": {
            "kind": "analyze", "label": "Realised gain", "base": {"document": "analysis"},
            "inputs": {
                "model": {"kind": "initial_model", "source": {"document": "model"}},
                "task": {"kind": "task", "source": {"document": "task"}},
            },
        }},
    }


def _pair(model, task, *, objective=None):
    bundle = application_registries()
    paired = compile_trial_execution(
        model.lower(bundle.components).with_keyed_root_ports(), task.lower(),
        bundle.components, bundle.expression_functions, python_tasks=bundle.python_tasks, objective=objective,
    )
    assert isinstance(paired, PreparedTrialExecution), paired
    return paired
