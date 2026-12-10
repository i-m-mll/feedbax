"""Builders shared by the tests of list subsets."""

from copy import deepcopy

from tests.support.saved_best_evaluate import authored_best

RATE = "settings.optimizer.learning_rate.value"


def rates(values):
    return {"axes": {"rate": {"values": {
        name: {"value": value, "patches": {RATE: {"value": value}}} for name, value in values.items()
    }}}}


def listed_best():
    """One Evaluate over the best two runs of each of two Train steps, and a named subset of the first."""
    raw = authored_best()
    steps = raw["steps"]
    steps["train_b"] = deepcopy(steps["train"]) | {"label": "Train b", "sweep": rates({"d": 0.004, "e": 0.0005, "f": 0.0015})}
    best = {"rule": "lowest 2 train_loss"}
    raw["documents"]["chosen"] = {"label": "Chosen", "schema": "subset", "payload": {"clauses": [{"rate": [{"id": "b", "label": "b"}]}]}}
    steps["baseline"]["inputs"]["subject"] = [
        {"step": "train", "checkpoint": "last", "where": deepcopy(best)},
        {"step": "train_b", "checkpoint": "last", "where": deepcopy(best)},
        {"step": "train", "checkpoint": "last", "where": {"subset": "chosen"}},
    ]
    return raw
