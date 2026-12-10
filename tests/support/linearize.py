"""Builders shared by the tests of linearize."""

import jax

from feedbax.contracts.model_address import ModelAddress
from feedbax.execution.trial_execution import sample_trial
from feedbax.tasks.document import TaskParameters


def _port(owner, port, direction):
    return ModelAddress.model_validate({
        "composites": [], "element": {"kind": "port", "end": (
            {"owner": owner, "port": port}
            if owner in {"inputs", "outputs"} else
            {"owner": "component", "component": owner, "port": port, "direction": direction}
        )},
    })


def _trial(pairing):
    key = jax.random.key(0)
    return sample_trial(pairing.execution.task, TaskParameters(), key, key)
