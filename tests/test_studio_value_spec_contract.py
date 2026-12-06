"""Tests for the durable Studio ValueSpec v2 contract."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from feedbax.contracts.graph import ComponentSpec, StudioValueSpec


def test_studio_value_spec_rejects_unknown_version_and_bad_sweep() -> None:
    with pytest.raises(ValidationError, match="unsupported StudioValueSpec schema_version"):
        StudioValueSpec.model_validate(
            {
                "schema_version": "feedbax.spec.studio.value.v0",
                "mode": "constant",
                "value": 1,
                "metadata": {},
            }
        )

    with pytest.raises(ValidationError, match="sweep variation requires an enumerable"):
        StudioValueSpec.model_validate(
            {
                "schema_version": "feedbax.spec.studio.value.v2",
                "value_form": "literal",
                "mode": "constant",
                "value": 1,
                "variation": {"scope": "sweep"},
                "metadata": {},
            }
        )


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        (
            {
                "schema_version": "feedbax.spec.studio.value.v0",
                "mode": "constant",
                "value": 1,
                "metadata": {},
            },
            "unsupported StudioValueSpec schema_version",
        ),
        (
            {
                "schema_version": "feedbax.studio.value.v0",
                "mode": "constant",
                "value": 1,
                "metadata": {},
            },
            "unsupported StudioValueSpec schema_version",
        ),
        (
            {
                "schema_id": "feedbax.spec.studio.value",
                "schema_version": "third.party.value.v1",
                "mode": "constant",
                "value": 1,
                "metadata": {},
            },
            "unsupported StudioValueSpec schema_version",
        ),
    ],
)
def test_component_params_reject_unsupported_value_spec_like_payloads(
    payload: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(ValidationError, match=match):
        ComponentSpec.model_validate(
            {
                "type": "feedbax.test.Component",
                "params": {"gain": payload},
                "input_ports": [],
                "output_ports": [],
            }
        )

