from __future__ import annotations

from dataclasses import replace
from typing import Literal

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from feedbax.application.bundle import BootstrapState
from feedbax.builtins.runtime.components import Gain
from feedbax.contracts.component_presentation import PresentationOverride
from feedbax.contracts.migrations import default_spec_registry
from feedbax.contracts.representation import REPRESENTATION_SCHEMA_VERSION, RepresentationSpec
from feedbax.contracts.studio_api import (
    ComponentListResponse,
    STUDIO_API_TRANSPORT_SCHEMA_ID,
    STUDIO_API_TRANSPORT_SCHEMA_VERSION,
    SuccessPayload,
)
from feedbax.web.app import create_app
from feedbax.contracts.base import SharedModel
from scripts.generate_studio_contracts import generated, union_tags
from tests.support.application_registry import installed_component_registry
from tests.support.component_owners import register_owners


def test_component_api_serves_representation_contract(tmp_path) -> None:
    class ApiRepresentedGain(Gain):
        """API represented component fixture."""

    registry = installed_component_registry()
    ApiRepresentedGain.component_presentation = PresentationOverride(
        representation=RepresentationSpec.model_validate(
        {
            "anchors": [
                {
                    "id": "endpoint",
                    "semantic_role": "endpoint",
                    "interaction_roles": ["selectable"],
                    "binding": {"kind": "param_path", "path": "gain"},
                }
            ],
            "elements": [
                {
                    "id": "glyph",
                    "archetype": "marker",
                    "anchors": ["endpoint"],
                    "frame_provider": {
                        "kind": "from_input_port",
                        "input_port": "input",
                    },
                }
            ],
        }
        ),
    )
    register_owners(registry, "example", ApiRepresentedGain)
    app = create_app(projects_dir=tmp_path)
    with TestClient(app) as client:
        registry.seal()
        current = app.state.bootstrap_state
        app.state.bootstrap_state = BootstrapState(
            replace(current.bundle, components=registry)
        )
        response = client.post("/api/op/listComponents", json={})

    assert response.status_code == 200
    contract = ComponentListResponse.model_validate(response.json())
    represented = next(
        item for item in contract.data.components if item.name == "example.ApiRepresentedGain"
    )
    assert represented.representation is not None
    assert represented.representation.schema_version == REPRESENTATION_SCHEMA_VERSION
    assert represented.representation.elements[0].archetype == "marker"


def test_studio_api_transport_models_declare_identity_and_reject_old_or_extra() -> None:
    with pytest.raises(ValidationError, match="literal_error"):
        SuccessPayload.model_validate(
            {
                "schema_id": STUDIO_API_TRANSPORT_SCHEMA_ID,
                "schema_version": "feedbax.spec.studio.api_transport.v0",
                "success": True,
            }
        )

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        SuccessPayload.model_validate({"success": True, "unexpected": True})

    family = default_spec_registry.resolve("StudioApiTransport")
    assert family.identity == STUDIO_API_TRANSPORT_SCHEMA_ID
    assert family.current_version == STUDIO_API_TRANSPORT_SCHEMA_VERSION


def test_generated_studio_contracts_are_current(tmp_path) -> None:
    # OpenAPI can annotate recursive root references through endpoint fields.
    create_app(projects_dir=tmp_path).openapi()
    for path, text in generated().items():
        assert path.read_text(encoding="utf-8") == text, path



class _Near(SharedModel):
    kind: Literal["near"] = "near"
    distance: float


class _Far(SharedModel):
    kind: Literal["far"] = "far"
    distance: float


class _Anywhere(SharedModel):
    kind: Literal["anywhere"] = "anywhere"


class _Twins(SharedModel):
    place: _Near | _Far


class _Apart(SharedModel):
    place: _Near | _Anywhere


def test_a_sent_union_is_read_only_if_its_members_can_be_told_apart() -> None:
    twins = union_tags([_Twins])
    assert twins.filled == {}
    assert {name.rsplit(".", 2)[-2] for name in twins.refused} == {"_Near", "_Far"}
    apart = union_tags([_Apart])
    assert apart == ({"_Near": {"kind": "near"}, "_Anywhere": {"kind": "anywhere"}}, [])
