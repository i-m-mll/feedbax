"""Builders shared by the tests of saved best evaluate."""

from tests.support.saved_update_series import definition


def authored_best():
    raw = definition("last")
    path = "settings.optimizer.learning_rate.value"
    raw["steps"]["train"]["sweep"] = {"axes": {"rate": {"values": {
        name: {"value": value, "patches": {path: {"value": value}}}
        for name, value in (("a", 0.003), ("b", 0.002), ("c", 0.001))
    }}}}
    subject = raw["steps"]["baseline"]["inputs"]["subject"]
    subject["where"] = {"rule": "lowest 2 train_loss"}
    raw["steps"]["baseline"]["sweep"] = {"axes": {"subject": {"input": "subject"}}}
    return raw
