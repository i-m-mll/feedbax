"""Builders shared by the tests of evaluate observations."""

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
