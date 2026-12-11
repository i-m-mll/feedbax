from __future__ import annotations

import pytest

from feedbax.component_registry import DomainRegistry
from feedbax.contracts.domain import (
    ACAUSAL_DOMAIN_ID,
    CAUSAL_DOMAIN_ID,
    PENZAI_DOMAIN_ID,
    DomainMeta,
    EditorCapability,
    DomainTheme,
)
from feedbax.contracts.graph import ComponentSpec, GraphSpec
from tests.support.graph_compiler_test_support import spec_to_graph
from tests.support.application_registry import installed_component_registry


def _domain(domain_id: str) -> DomainMeta:
    return DomainMeta(
        id=domain_id,
        display_name="Test",
        interior_schema_id=None,
        edge_semantics="directed",
        allows_multi_edge_per_port=False,
        nestable_domains=[],
        editor=EditorCapability(kind="none", editable=False),
        theme=DomainTheme(color="test", icon="Box", edge_style="directed"),
        compiler_id=None,
    )


def test_domain_registry_rejects_duplicate_and_invalid_ids() -> None:
    registry = DomainRegistry()
    registry.register(_domain("feedbax.domain.test"))

    with pytest.raises(ValueError, match="already registered"):
        registry.register(_domain("feedbax.domain.test"))

    with pytest.raises(ValueError, match=r"feedbax\.domain\.\*"):
        _domain("feedbax.spec.not-a-domain")


def test_component_definitions_carry_domain_metadata() -> None:
    registry = installed_component_registry()

    for definition in registry.list_all():
        assert definition.domain.startswith("feedbax.domain.")

    assert registry.get("feedbax.Subgraph").interior_domain == CAUSAL_DOMAIN_ID  # type: ignore[union-attr]
    assert registry.get("feedbax.AcausalSystem").interior_domain == ACAUSAL_DOMAIN_ID  # type: ignore[union-attr]
    assert registry.get("feedbax.PenzaiAdapter").interior_domain == PENZAI_DOMAIN_ID  # type: ignore[union-attr]


def test_acausal_missing_interior_error_names_domain() -> None:
    graph = GraphSpec(
        nodes={
            "arm": ComponentSpec(
                type="feedbax.AcausalSystem",
                params={"dt": 0.001},
                input_ports=["input"],
                output_ports=["state"],
            )
        }
    )

    with pytest.raises(ValueError) as exc_info:
        spec_to_graph(graph, installed_component_registry())

    message = str(exc_info.value)
    assert "requires an acausal interior" in message
    assert ACAUSAL_DOMAIN_ID in message


def test_subgraph_missing_interior_behavior_remains_unchanged() -> None:
    graph = GraphSpec(
        nodes={
            "nested": ComponentSpec(
                type="feedbax.Subgraph",
                params={},
                input_ports=[],
                output_ports=[],
            )
        }
    )

    with pytest.raises(ValueError, match="Subgraph node 'nested' requires a subgraph"):
        spec_to_graph(graph, installed_component_registry())

