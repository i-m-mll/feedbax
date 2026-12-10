"""Builders shared by the tests of list inputs."""

from copy import deepcopy

from tests.support.saved_light_run import saved_light_definition


def two_model_definition(masses=None):
    """Two Evaluate steps over a mass axis, each taking the Train step and one chosen row of a second.

    ``masses`` renames and revalues the second Evaluate's masses, so that no two Evaluate rows are one request.
    """
    definition = saved_light_definition(paired=True)
    steps = definition["steps"]
    del steps["baseline"]
    steps["train_b"] = deepcopy(steps["train"]) | {"sweep": {"axes": {"rate": {
        "values": {
            key: {"value": rate, "patches": {"settings.optimizer.learning_rate.value": {"value": rate}}}
            for key, rate in (("low", 0.001), ("high", 0.003))
        },
    }}}}
    conditions = steps["conditions"]
    conditions["inputs"]["subject"] = [
        {"step": "train", "checkpoint": "last"},
        {"step": "train_b", "checkpoint": "last", "where": {"clauses": [{"rate": [{"id": "high", "label": "0.003"}]}]}},
    ]
    conditions["sweep"]["axes"] = {"model": {"input": "subject"}, **conditions["sweep"]["axes"]}
    steps["conditions_b"] = deepcopy(conditions)
    values = steps["conditions_b"]["sweep"]["axes"]["mass"]["values"]
    for old, (new, mass) in (masses or {}).items():
        value = values.pop(old)
        value["value"] = mass
        for patch in value["patches"].values():
            patch["value"] = mass
        values[new] = value
    steps["analyze"]["inputs"]["states"] = [{"step": "conditions"}, {"step": "conditions_b"}]
    bounds = definition["documents"]["velocity-figure"]["payload"]["layers"]["bounds"]
    bounds["group"] = ["member"]
    bounds["style"] = {"label": "{member}"}
    return definition


def checkpointed(definition):
    """``definition`` with one Evaluate over both Trains, each saving every second of eight updates."""
    for step in ("train", "train_b"):
        definition["steps"][step]["base"]["inline"]["training_config"].update(n_batches=8, checkpoints=[{"every": 2}])
    del definition["steps"]["conditions_b"]
    definition["steps"]["analyze"]["inputs"]["states"] = [{"step": "conditions"}]
    return definition
