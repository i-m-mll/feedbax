"""Builders shared by the tests of evaluate observations."""

from feedbax.compiler.model_signals import boundary_signal_port
from feedbax.contracts.project import Project
from feedbax.contracts.objective_document import STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID
from feedbax.contracts.semantic_values import semantic_key
from tests.support.environment_project import rollout_project
from tests.support.model_input_defaults import _wire


def _model():
    def port(label, width, **type_):
        return {"label": label, "type": {"shape": [width], **type_}}

    def card(label, kind, **fields):
        return {"kind": "leaf", "label": label, "type": f"feedbax.{kind}", "fields": fields}

    return {
        "step_seconds": "1 s",
        "ports": {
            "inputs": {"drive": port("drive", 2, unit="m/s", space="free")},
            "outputs": {
                "state": port("State vector", 4, unit="1"),
                "velocity": port("Observed velocity", 2, unit="m/s", space="free"),
                "mixed": port("Mixed", 2, unit="m/s", space="free"),
                "step": port("Drive sample", 2, unit="m/s", space="free"),
            },
        },
        "interior": {
            "components": {
                "plant": card(
                    "Plant", "LinearStateSpace", A=[[0] * 4 for _ in range(4)],
                    B=[[0, 0], [0, 0], [1, 0], [0, 1]], discretization="euler", initial_state=[3, 4, 2, -1],
                ) | {"revision": 3},
                "split": card("Split state", "Split", sizes=[2, 2]),
                "gain": card("Scale velocity", "Gain", gain=-2),
                "mix": card("Mix drive", "Sum"),
            },
            "wires": {
                "drive-plant": _wire("inputs.drive", "plant.force") | {
                    "attachments": {"lag": {
                        "kind": "delay", "delay": "1 st", "initial_source": {"kind": "value", "value": 0},
                    }},
                },
                "direct": _wire("plant.state", "outputs.state"),
                "state-split": _wire("plant.state", "split.input"),
                "split-gain": _wire("split.out_1", "gain.input"),
                "velocity": _wire("gain.output", "outputs.velocity"),
                "split-mix": _wire("split.out_1", "mix.in_0"),
                "drive-mix": _wire("inputs.drive", "mix.in_1"),
                "mixed": _wire("mix.output", "outputs.mixed"),
                "step": _wire("inputs.drive", "outputs.step"),
            },
        },
    }


def _task():
    return {
        "id": "drive",
        "fixed_steps": 3,
        "variables": {},
        "epochs": {"go": {"label": "Go", "end": {"kind": "rest"}}},
        "signals": {"drive": {
            "label": "drive", "type": {"base": "real", "shape": [2], "dimensions": {"length": 1, "time": -1}, "space": "free"},
            "cells": {"drive": {"first_epoch": "go", "last_epoch": "go", "value": "vector(1 m/s, 2 m/s)"}},
        }},
    }


_STATE = semantic_key("model", "state", ("plant",), "vector")


def _output(name):
    return semantic_key("model", "output", (), boundary_signal_port((), "outputs", name).to_text())


def evaluation_project(keep_outputs=None):
    authored = rollout_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    authored["documents"]["point-mass"]["payload"] = _model()
    task = _task()
    task["signals"]["drive"]["intervention"] = boundary_signal_port((), "inputs", "drive").to_authored_text()
    task["variables"]["speed-target"] = {"label": "Speed target", "type": {"base": "real"}, "value": "1 + time / (1 s)"}
    authored["documents"]["simple-reaches-task"]["payload"] = task
    authored["documents"]["velocity-cost"] = {
        "schema": STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID, "label": "Velocity cost",
        "payload": {"id": "last-speed", "terms": {"speed": {
            "label": "Squared speed", "measure": "sqnorm(outputs.velocity)",
            "measure_type": {"base": "real", "dimensions": {"length": 2, "time": -2}}, "reduction": "last",
        }}},
    }
    step = authored["steps"]["rollout"]
    step["inputs"]["objective"] = {"kind": "objective", "source": {"document": "velocity-cost"}}
    step["base"]["inline"]["params"].update(trial_set={"kind": "sample", "count": 1})
    if keep_outputs:
        step["keep_outputs"] = keep_outputs
    return authored


def evaluate_reader(field: str, kept: list[str]) -> Project:
    """A rollout that keeps the fields ``kept``, and a figure of ``field`` over time that reads it."""
    authored = evaluation_project(dict.fromkeys(kept, True))
    authored["steps"]["rollout"]["keep"] = False
    authored["documents"]["reader"] = {"schema": "feedbax.analysis_document.v2", "label": "Reader", "payload": {
        "inputs": {"states": {"kind": "dataset"}}, "views": {"trace": {
            "label": "Trace", "inputs": {"states": {"input": "states"}}, "figure": {
                "data": ["states"], "layout": {"panel": {"row": 1, "col": 1}}, "layers": {"line": {
                    "mark": "line", "role": "states", "panel": "panel", "encode": {"x": "transition_start", "y": field},
                }},
            },
        }},
    }}
    authored["steps"]["read"] = {
        "kind": "analyze", "label": "Read", "base": {"document": "reader"}, "inputs": {"states": {"step": "rollout"}},
    }
    return Project.model_validate(authored)
