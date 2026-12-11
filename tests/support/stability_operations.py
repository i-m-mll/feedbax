"""Builders shared by the tests of stability operations."""

from feedbax.contracts.stored_model import StoredModelDocument
from feedbax.contracts.task_document import StoredTaskDocument
from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from tests.support.application_registry import application_registries


def _model():
    def plant(label, a, b, x):
        return {
            "kind": "leaf", "label": label, "type": "feedbax.LinearStateSpace", "revision": 3,
            "fields": {
                "A": [[a]], "B": [[b]], "initial_state": [x],
                "pos_slice": [0, 1], "vel_slice": [1, 1], "discretization": "euler",
            },
        }

    def component(name, port):
        return {"owner": "component", "component": name, "port": port}

    return {
        "step_seconds": "100 ms",
        "ports": {
            "inputs": {"force": {"label": "force", "type": {"shape": [1]}}},
            "outputs": {
                "position": {"label": "Position", "type": {"shape": [1]}},
                "leader-state": {"label": "Leader position", "type": {"shape": [1]}},
            },
        },
        "interior": {
            "components": {
                "follower": plant("Follower", -5, 10, 1),
                "leader": plant("Leader", 2, 10, 2),
            },
            "wires": {
                "force": {"source": {"owner": "inputs", "port": "force"}, "target": component("leader", "force")},
                "coupling": {"source": component("leader", "state"), "target": component("follower", "force")},
                "read-leader": {
                    "source": component("leader", "state"), "target": {"owner": "outputs", "port": "leader-state"},
                },
                "read": {"source": component("follower", "state"), "target": {"owner": "outputs", "port": "position"}},
            },
        },
    }


def _task():
    return {
        "id": "drive",
        "variables": {},
        "fixed_steps": 2,
        "epochs": {"drive": {"label": "Drive", "end": {"kind": "rest"}}},
        "signals": {"force": {
            "label": "force", "type": {"base": "real", "shape": [1]},
            "cells": {"drive": {"first_epoch": "drive", "last_epoch": "drive", "value": "vector(0)"}},
        }},
    }


def _pair(*, model=None, task=None):
    bundle = application_registries()
    pair = compile_trial_execution(
        StoredModelDocument.model_validate(model or _model()).lower(), StoredTaskDocument.model_validate(task or _task()).lower(),
        bundle.components, bundle.expression_functions, python_tasks=bundle.python_tasks,
    )
    assert isinstance(pair, PreparedTrialExecution), pair
    return pair


def _validation_task():
    task = _task()
    task["variables"] = {"bias": {"label": "Force bias", "type": {"base": "real"}, "value": 0}}
    task["signals"]["force"]["cells"]["drive"]["value"] = "vector(bias)"
    task["validation_trials"] = {
        name: {"label": name, "variables": {"bias": bias}}
        for name, bias in (("lowest", -.3), ("middle", .1), ("highest", .7))
    }
    return task
