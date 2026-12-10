"""Builders shared by the tests of synthesis runtime."""

from feedbax.examples import load_shipped_projects
from tests.support.managed_train_fixture import managed_evaluation_step


def synthesis_project():
    raw = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    evaluate = managed_evaluation_step("synthesize")
    evaluate["inputs"]["subject"].pop("checkpoint")
    raw["steps"] = {
        "synthesize": {"label": "Synthesize", "kind": "synthesize", "base": {"inline": {
            "model": {"document": "point-mass"},
            "task": {"document": "simple-reaches-task"},
            "objective": {"document": "simple-reaches-objective"},
            "method": "feedbax.constant_parameters",
        }}},
        "baseline": evaluate,
    }
    return raw
