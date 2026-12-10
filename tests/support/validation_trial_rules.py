"""Builders shared by the tests of validation trial rules."""

from feedbax.contracts.task_document import StoredTaskDocument


def _task(trials):
    return StoredTaskDocument.model_validate({
        "id": "trial-rules",
        "fixed_steps": 8,
        "variables": {
            "drawn": {"label": "Drawn", "type": {"base": "real"}, "value": "U(3, 7)"},
            "assigned": {"label": "Assigned", "type": {"base": "real"}, "value": 0},
        },
        "epochs": {
            "prep": {"label": "Preparation", "end": {"kind": "length", "length": "4 st"}},
            "move": {"label": "Movement", "end": {"kind": "rest"}},
        },
        "signals": {},
        "validation_trials": trials,
    })
