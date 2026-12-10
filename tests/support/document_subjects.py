"""Builders shared by the tests of document subjects."""

from feedbax.examples import load_shipped_projects


def _evaluate(subject, sweep=None) -> dict:
    step = {
        "label": "Reaches", "kind": "evaluate",
        "base": {"inline": {"evaluation_type": "feedbax.rollout", "params": {
            "seed": 17, "trial_policy": "paired", "variation": [],
            "trial_set": {"kind": "every_condition"}, "input_bindings": {"target_pos": "target_pos"},
        }}},
        "inputs": {"subject": subject, "task": {"kind": "task", "source": {"document": "task"}}},
    }
    return step | ({"sweep": sweep} if sweep is not None else {})


def _project(**steps) -> dict:
    """Two Model documents, ``point-mass`` and ``heavy``, and a short Task, with ``steps``."""
    shipped = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    task = shipped["documents"]["simple-reaches-task"]
    task["payload"]["fixed_steps"] = 8
    task["payload"]["epochs"]["move"]["end"]["length"] = "8 st"
    model = shipped["documents"]["point-mass"]
    heavy = {
        "label": "Heavy point mass", "schema": model["schema"], "base": {"document": "point-mass"},
        "differences": {"/interior/components/plant/fields/mass": {"value": 2.0}},
    }
    return {"documents": {"point-mass": model, "heavy": heavy, "task": task}, "steps": steps}
