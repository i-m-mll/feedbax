from __future__ import annotations

import pytest
from pydantic import ValidationError

from feedbax.contracts.acausal import (
    ACAUSAL_GRAPH_SCHEMA_ID,
    ACAUSAL_GRAPH_SCHEMA_VERSION,
    AcausalConnectionSpec,
    AcausalGraphSpec,
)
from feedbax.contracts.graph import (
    GRAPH_SPEC_SCHEMA_ID,
    GRAPH_SPEC_SCHEMA_VERSION,
    ComponentSpec,
    GraphMetadata,
    GraphSpec,
    ParamSchema,
    WireSpec,
)
from feedbax.contracts.array_values import (
    ARRAY_VALUE_SCHEMA_ID,
    ARRAY_VALUE_SCHEMA_VERSION,
)
from feedbax.contracts.migrations import (
    UnsupportedSpecVersion,
    migrate_graph_spec,
)
from tests.support.application_registry import registry_bundle_fixture as registry_bundle_fixture


def _current_graph_payload() -> dict[str, object]:
    return GraphSpec().model_dump(mode="json")


def _acausal_graph_payload(
    *,
    schema_version: str = ACAUSAL_GRAPH_SCHEMA_VERSION,
    subgraphs: dict[str, object] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_id": ACAUSAL_GRAPH_SCHEMA_ID,
        "schema_version": schema_version,
        "physical_domain": "translational",
        "nodes": {
            "mass": {
                "type": "Mass",
                "params": {"mass": 1.0},
                "input_ports": [],
                "output_ports": [],
            },
            "ground": {
                "type": "Ground",
                "params": {},
                "input_ports": [],
                "output_ports": [],
            },
        },
        "connections": [
            {"a": ("mass", "p"), "b": ("ground", "p")},
        ],
        "solver": {"solver_type": "euler", "dt": 0.001},
    }
    if subgraphs is not None:
        payload["subgraphs"] = subgraphs
    return payload


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (ParamSchema, {"name": "gain", "type": "float", "unknown": True}),
        (ComponentSpec, {"type": "Gain", "unknown": True}),
        (
            WireSpec,
            {
                "source_node": "a",
                "source_port": "output",
                "target_node": "b",
                "target_port": "input",
                "unknown": True,
            },
        ),
        (
            GraphMetadata,
            {
                "name": "g",
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-01T00:00:00Z",
                "unknown": True,
            },
        ),
        (GraphSpec, {"nodes": {}, "wires": [], "unknown": True}),
    ],
)
def test_graph_spec_core_models_reject_unknown_extra_fields(model, payload) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        model.model_validate(payload)


def test_acausal_connection_canonicalizes_undirected_endpoints() -> None:
    connection = AcausalConnectionSpec.model_validate({"a": ("mass", "p"), "b": ("ground", "p")})

    assert connection.a == ("ground", "p")
    assert connection.b == ("mass", "p")

    with pytest.raises(ValidationError, match="endpoints must be distinct"):
        AcausalConnectionSpec.model_validate({"a": ("mass", "p"), "b": ("mass", "p")})


def test_acausal_graph_spec_rejects_unknown_extra_fields() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        AcausalGraphSpec.model_validate({**_acausal_graph_payload(), "unknown": True})


@pytest.mark.parametrize("version", ["feedbax.spec.acausal_graph.v0", "feedbax.spec.acausal_graph.v1"])
def test_older_acausal_graph_versions_are_refused_in_nested_graphs(version) -> None:
    with pytest.raises(UnsupportedSpecVersion) as excinfo:
        migrate_graph_spec(
            {
                "schema_id": GRAPH_SPEC_SCHEMA_ID,
                "schema_version": GRAPH_SPEC_SCHEMA_VERSION,
                "nodes": {},
                "wires": [],
                "subgraphs": {
                    "plant": _acausal_graph_payload(schema_version=version)
                },
            }
        )

    message = str(excinfo.value)
    assert "kind='AcausalGraphSpec'" in message
    assert f"found_version={version!r}" in message
    assert f"expected_version={ACAUSAL_GRAPH_SCHEMA_VERSION!r}" in message


def test_nested_acausal_subgraphs_validate_recursively() -> None:
    nested = AcausalGraphSpec.model_validate(
        _acausal_graph_payload(subgraphs={"inner": _acausal_graph_payload()})
    )

    assert isinstance(nested.subgraphs["inner"], AcausalGraphSpec)


def test_graph_spec_migration_stamps_versionless_current_payload() -> None:
    result = migrate_graph_spec({"nodes": {}, "wires": []})

    assert result.payload["schema_id"] == GRAPH_SPEC_SCHEMA_ID
    assert result.payload["schema_version"] == GRAPH_SPEC_SCHEMA_VERSION
    assert result.migration_records == []


def test_acausal_interior_rejects_component_param_array_values_at_typed_boundary() -> None:
    payload = _acausal_graph_payload()
    payload["nodes"]["mass"]["params"]["matrix"] = {
        "schema_id": ARRAY_VALUE_SCHEMA_ID,
        "schema_version": ARRAY_VALUE_SCHEMA_VERSION,
        "encoding": "constant",
        "shape": [2, 2],
        "dtype": "float32",
        "nonfinite": "forbid",
        "value": 0.0,
    }

    with pytest.raises(ValidationError, match="AcausalGraphSpec does not support"):
        AcausalGraphSpec.model_validate(payload)


