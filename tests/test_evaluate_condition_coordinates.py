"""Condition metadata from an authored cohort stays usable by Analyze."""

from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.project import Project
from feedbax.contracts.set_document import SET_DOCUMENT_SCHEMA_ID
from feedbax.planner.project_plan import RunKey, compile_project
from tests.support.environment_project import rollout_project
from tests.test_project_analyze_plan import _operations


DISTANCE = "/v1/task/variable/distance"
BEARING = "/v1/task/variable/bearing"
HELD_OUT = "/v1/task/variable/held_out"
LOAD = "/v1/task/variable/load"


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


def test_analyze_can_plan_a_figure_grouped_by_an_authored_trial_variable():
    """A figure can bind the authored variables even when it reads an operation's product."""
    plan = compile_project(Project.model_validate(_project()), operations=_operations())
    assert not plan.diagnostics, plan.diagnostics
    rollout = plan.row(RunKey("default", "rollout", "default"))
    analysis = plan.row(RunKey("default", "analyze", "default"))
    assert not rollout.problems and not analysis.problems
    for port in (rollout.dataset_port, analysis.dataset_outputs["speed"]["speed"]):
        assert {name: (port.coordinates[name].dims, port.coordinates[name].dtype) for name in (
            DISTANCE, BEARING, HELD_OUT, LOAD,
        )} == {
            DISTANCE: (("condition", "trial"), "float"),
            BEARING: (("condition", "trial"), "int"),
            HELD_OUT: (("condition", "trial"), "bool"),
            LOAD: (("condition", "trial"), "text"),
        }
        assert port.coordinates[DISTANCE].units == "m"
        assert port.coordinates[DISTANCE].label == "Reach distance"
