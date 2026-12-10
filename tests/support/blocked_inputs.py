"""Builders shared by the tests of blocked inputs."""

from tests.support.document_train_pair import (
    authored_documents,
    document_project,
    two_optimizer_rates,
)

BAD_LINEAR = {"kind": "leaf", "label": "Left", "type": "feedbax.equinox.Linear", "fields": {}}


def one_bad_train_row() -> dict:
    """A two-row Train step whose ``rate=low`` row adds a Linear without its required parameters, read by an
    Evaluate over every Train row."""
    raw = document_project(authored_documents(), evaluation=True)
    two_optimizer_rates(raw)
    raw["steps"]["train"]["sweep"]["exceptions"] = {"broken": {
        "where": {"rule": "rate=low"},
        "patches": {"trial_documents.model.interior.components.left": {"value": BAD_LINEAR, "op": "add"}},
    }}
    raw["steps"]["baseline"]["sweep"] = {"axes": {"model": {"input": "subject"}}}
    return raw
