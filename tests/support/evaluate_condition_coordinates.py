"""Builders shared by the tests of evaluate condition coordinates."""

from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.set_document import SET_DOCUMENT_SCHEMA_ID
from tests.support.environment_project import rollout_project

DISTANCE = "/v1/task/variable/distance"


BEARING = "/v1/task/variable/bearing"


LOAD = "/v1/task/variable/load"


DRAW = "/v1/task/variable/draw"


def _project():
    raw = rollout_project("feedbax.trial_speed").model_dump(mode="json", by_alias=True, exclude_unset=True)
    task = raw["documents"]["simple-reaches-task"]["payload"]
    task["fixed_steps"] = 3
    task["epochs"]["move"]["end"]["length"] = "3 st"
    task["variables"].update({
        "distance": {"label": "Reach distance", "type": {"base": "real", "dimensions": {"length": 1}}, "value": "1 m"},
        "bearing": {"label": "Bearing", "type": {"base": "integer"}, "value": 0},
        "held_out": {"label": "Held out", "type": {"base": "boolean"}, "value": False},
    })
    task["validation_trials"] = {
        "reach": {
            "label": "Reach",
            "over": {
                "length": "linspace(0.25 m, 0.75 m, 2)",
                "side": {"left": {"value": -1, "label": "Leftward"}, "right": {"value": 1, "label": "Rightward"}},
            },
            "variables": {
                "start": "[0, 0]", "target": "[side * length, 0]",
                "distance": "length", "bearing": "side", "held_out": "side > 0",
            },
        },
    }
    raw["documents"]["loads"] = {
        "label": "Load bank", "schema": SET_DOCUMENT_SCHEMA_ID,
        "payload": {"entries": {"quiet": {"label": "Quiet"}, "shift": {"label": "Shifted"}}},
    }
    raw["steps"]["rollout"]["set_fields"] = {
        "load": {"axis": {"set": "loads"}, "sampling": {"kind": "listed"}},
    }
    analysis = raw["steps"].pop("analysis-0")
    analysis["base"]["inline"]["views"] = {
        "speeds": {
            "label": "Reach speeds",
            "inputs": {"speed": {"element": "speed", "product": "speed"}},
            "figure": {
                "data": ["speed"],
                "layout": {"reach": {"row": 1, "col": 1}},
                "layers": {"samples": {
                    "role": "speed", "panel": "reach", "mark": "points", "group": [BEARING],
                    "style": {"label": "{" + BEARING + "}"},
                    "encode": {
                        "x": DISTANCE,
                        "y": {"variable": "speed", "select": {"state_time": {"index": 1}}},
                    },
                }},
            },
        },
    }
    raw["documents"]["speed-analysis"] = {
        "label": "Reach analysis", "schema": ANALYSIS_SCHEMA, "payload": analysis["base"]["inline"],
    }
    raw["steps"]["analyze"] = analysis | {"base": {"document": "speed-analysis"}}
    return raw
