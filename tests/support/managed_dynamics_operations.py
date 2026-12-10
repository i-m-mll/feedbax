"""Builders shared by the tests of managed dynamics operations."""

from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.semantic_values import semantic_key
from feedbax.examples import load_shipped_projects


def dynamics_project():
    project = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    task_name = "simple-reaches-task"
    task = project["documents"][task_name]["payload"]
    task["fixed_steps"] = 8
    task["epochs"]["move"]["end"]["length"] = "8 st"
    task["validation_trials"] = dict(list(task["validation_trials"].items())[:2])
    trained = {"step": "train", "checkpoint": "last"}
    task_binding = {"kind": "task", "source": {"document": task_name}}
    project["steps"] = {
        "train": project["steps"]["simple-reaches"],
        "rollout": {
            "label": "Rollout",
            "kind": "evaluate",
            "base": {"inline": {"evaluation_type": "feedbax.rollout", "params": {
                "seed": 7, "trial_policy": "paired", "trial_set": {"kind": "every_condition"},
            }}},
            "inputs": {"subject": trained},
        },
        "analyze": {
            "label": "Analyze",
            "kind": "analyze",
            "base": {"inline": {
                "inputs": {"states": {"kind": "dataset"}, "model": {"kind": "model"}, "task": {"kind": "task"}},
                "operations": {
                    "pca": {
                        "label": "Pca",
                        "operation": "feedbax.hidden_state_pca",
                        "inputs": {"states": {"input": "states"}},
                        "params": {"state": semantic_key("model", "state", ("cell",), "hidden")},
                    },
                    "roots": {
                        "label": "Roots",
                        "operation": "feedbax.fixed_points",
                        "inputs": {"model": {"input": "model"}, "task": {"input": "task"}},
                        "params": {"loss_tolerance": 1e-6, "max_updates": 1600},
                    },
                },
                "views": {
                    "pc-plane": {
                        "label": "Pc plane",
                        "inputs": {"trajectory": {"element": "pca", "product": "pca"}},
                        "figure": {
                            "data": ["trajectory"],
                            "layout": {"pc": {"row": 1, "col": 1}},
                            "layers": {"pc-plane": {
                                "role": "trajectory", "panel": "pc", "mark": "line",
                                "group": ["trial"],
                                "select": {"checkpoint": {"index": 0}, "condition": {"index": 0}},
                                "encode": {
                                    "x": {"variable": "scores", "select": {"component": 1}},
                                    "y": {"variable": "scores", "select": {"component": 2}},
                                },
                            }},
                        },
                    },
                },
            }},
            "inputs": {"states": {"step": "rollout"}, "model": trained, "task": task_binding},
        },
    }
    train_config = project["steps"]["train"]["base"]["inline"]["training_config"]
    train_config.update(batch_size=1, replicates=1)
    analysis = project["steps"]["analyze"]["base"]["inline"]
    project["documents"]["dynamics-analysis"] = {"label": "Dynamics analysis", "schema": ANALYSIS_SCHEMA, "payload": analysis}
    project["steps"]["analyze"]["base"] = {"document": "dynamics-analysis"}
    return project
