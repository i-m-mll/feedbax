from __future__ import annotations
from tests.support.component_owners import register_owners
from feedbax.contracts.component import DynamicPortPolicy

from typing import Any, ClassVar
from types import ModuleType

from feedbax.runtime.graph import Component
from feedbax.contracts.portable import Ports

import pytest
from pydantic import ValidationError

import feedbax.contracts as contracts
from feedbax.component_registry import ComponentRegistry
from feedbax.compiler.model_ports import ModelRegistryPorts
from feedbax.contracts.component import (
    COMPONENT_DEFINITION_DYNAMIC_PORT_POLICY_MIGRATION_ID,
    COMPONENT_DEFINITION_PORT_KIND_MIGRATION_ID,
    COMPONENT_DEFINITION_SCHEMA_ID,
    COMPONENT_DEFINITION_SCHEMA_VERSION,
    COMPONENT_DEFINITION_SCHEMA_VERSION_V1,
    COMPONENT_DEFINITION_SCHEMA_VERSION_V2,
    ComponentDefinition,
    DynamicPortPolicyError,
    PortType,
    derive_dynamic_port_count,
    derive_dynamic_port_layout,
    validate_dynamic_port_layout,
)
from feedbax.contracts.migrations import default_spec_registry


def test_builtin_concatenate_and_split_policies_preserve_dynamic_port_layouts() -> None:
    from feedbax.builtins.runtime.components import Split, Input, Concatenate

    direct_concatenate = Concatenate(n_inputs=3)
    direct_split = Split(sizes=(2, 1, 3))
    direct_input = Input(output_port="renamed")
    assert direct_concatenate.input_ports == ("in_0", "in_1", "in_2")
    assert direct_split.output_ports == ("out_0", "out_1", "out_2")
    assert direct_input.input_ports == ("input",)
    assert direct_input.output_ports == ("renamed",)

    registry = ComponentRegistry()
    concatenate = registry.get("feedbax.Concatenate")
    split = registry.get("feedbax.Split")

    assert concatenate is not None and concatenate.dynamic_port_policy is not None
    assert split is not None and split.dynamic_port_policy is not None
    validate_dynamic_port_layout(
        concatenate.dynamic_port_policy,
        concatenate.default_params,
        input_ports=concatenate.input_ports,
        output_ports=concatenate.output_ports,
    )
    validate_dynamic_port_layout(
        split.dynamic_port_policy,
        split.default_params,
        input_ports=split.input_ports,
        output_ports=split.output_ports,
    )
    assert derive_dynamic_port_layout(
        concatenate.dynamic_port_policy,
        {"n_inputs": 3},
    ).model_dump(mode="json") == {
        "input_ports": ["in_0", "in_1", "in_2"],
        "output_ports": ["output"],
    }
    assert derive_dynamic_port_layout(
        split.dynamic_port_policy,
        {"sizes": [2, 1, 3]},
    ).model_dump(mode="json") == {
        "input_ports": ["input"],
        "output_ports": ["out_0", "out_1", "out_2"],
    }


def test_dynamic_arity_derivation_is_policy_driven_for_external_component() -> None:
    policy = DynamicPortPolicy(
        count_param="channels",
        count_mode="sequence_length",
        direction="input",
        fixed_output_ports=["combined"],
        generated_name_template="channel_{index}",
        generated_index_origin=1,
        dynamic_port_type=PortType(label="Signal", dtype="scalar"),
    )

    assert derive_dynamic_port_layout(policy, {"channels": ["left", "right"]}).model_dump(
        mode="json"
    ) == {
        "input_ports": ["channel_1", "channel_2"],
        "output_ports": ["combined"],
    }


def test_dynamic_port_layout_validation_fails_closed() -> None:
    policy = DynamicPortPolicy(
        count_param="width",
        count_mode="integer",
        direction="output",
        fixed_input_ports=["input"],
        generated_name_template="result_{index}",
        dynamic_port_type=PortType(label="Signal", dtype="vector"),
    )

    with pytest.raises(DynamicPortPolicyError, match="dynamic port layout mismatch"):
        validate_dynamic_port_layout(
            policy,
            {"width": 2},
            input_ports=["input"],
            output_ports=["result_0"],
        )


def test_external_dynamic_ports_publish_the_declared_labels_after_resizing() -> None:
    module = ModuleType("test_dynamic_policy_owner")

    class VariableFanIn(Component):
        fan_in: int = 2
        ports: ClassVar = Ports(
            inputs={},
            outputs={"output": PortType(label="Output", dtype="vector")},
            dynamic=DynamicPortPolicy(
                count_param="fan_in",
                count_mode="integer",
                direction="input",
                fixed_output_ports=["output"],
                generated_name_template="source_{index}",
                dynamic_port_type=PortType(label="Incoming sample", dtype="vector"),
            ),
        )

        def __call__(self, inputs, state, *, key):
            return {"output": sum(inputs.values())}, state

    VariableFanIn.__module__ = module.__name__
    module.VariableFanIn = VariableFanIn
    direct = VariableFanIn(fan_in=3)
    assert direct.input_ports == ("source_0", "source_1", "source_2")
    registry = ComponentRegistry()
    register_owners(registry, "example", VariableFanIn)

    definition = next(item for item in registry.list_all() if item.name == "example.VariableFanIn")
    payload = definition.model_dump(mode="json")

    assert payload["schema_id"] == COMPONENT_DEFINITION_SCHEMA_ID
    assert payload["schema_version"] == COMPONENT_DEFINITION_SCHEMA_VERSION
    assert payload["dynamic_port_policy"]["count_param"] == "fan_in"
    assert ComponentDefinition.model_validate(payload) == definition
    assert payload["port_types"]["inputs"]["source_0"]["label"] == "Incoming sample 1"
    occurrence = {"type": definition.name, "fields": {}, "port_counts": {"fan_in": 3}}
    port = ModelRegistryPorts(registry).port(occurrence, "input", "source_2")
    assert port is not None and port.label == "Incoming sample 3"


@pytest.mark.parametrize("label", [{}, {"label": "  "}])
def test_plugin_cannot_declare_a_port_without_a_label(label) -> None:
    with pytest.raises(ValidationError, match="label"):
        PortType(dtype="vector", **label)


def test_component_definition_v2_migrates_to_optional_dynamic_port_policy() -> None:
    payload = {
        "schema_id": COMPONENT_DEFINITION_SCHEMA_ID,
        "schema_version": COMPONENT_DEFINITION_SCHEMA_VERSION_V2,
        "name": "feedbax.Gain",
        "category": "Test",
        "description": "A v2 definition without a dynamic-port policy.",
    }

    result = default_spec_registry.migrate("ComponentDefinition", payload)
    definition = ComponentDefinition.model_validate(result.payload)

    assert [record.migration_id for record in result.migration_records] == [
        COMPONENT_DEFINITION_DYNAMIC_PORT_POLICY_MIGRATION_ID,
        "component-definition-v3-to-v4-component-revisions",
    ]
    assert definition.schema_version == COMPONENT_DEFINITION_SCHEMA_VERSION
    assert definition.dynamic_port_policy is None


@pytest.mark.parametrize(
    "fixed_input_ports, message",
    [
        (("",), "must be non-empty"),
        (("input", "input"), "must be unique"),
    ],
)
def test_policy_rejects_invalid_fixed_port_names(
    fixed_input_ports: tuple[str, ...],
    message: str,
) -> None:
    with pytest.raises(ValidationError, match=message):
        DynamicPortPolicy(
            count_param="count",
            count_mode="integer",
            direction="output",
            fixed_input_ports=fixed_input_ports,
            generated_name_template="out_{index}",
            dynamic_port_type=PortType(label="Signal", dtype="vector"),
        )


@pytest.mark.parametrize(
    "template",
    [
        "out",
        "{{index}}",
        "{{index}}_{index}",
        "out_{other}",
        "out_{index.value}",
        "out_{index[0]}",
        "out_{index!r}",
        "out_{index:03d}",
        "out_{index:}",
        "out_{index",
        "out_{}",
    ],
)
def test_policy_rejects_non_declarative_generated_name_templates(template: str) -> None:
    with pytest.raises(ValidationError, match="only unformatted"):
        DynamicPortPolicy(
            count_param="count",
            count_mode="integer",
            direction="output",
            generated_name_template=template,
            dynamic_port_type=PortType(label="Signal", dtype="vector"),
        )


def test_derivation_rejects_generated_fixed_name_collision() -> None:
    policy = DynamicPortPolicy(
        count_param="count",
        count_mode="integer",
        direction="input",
        fixed_input_ports=("in_0",),
        generated_name_template="in_{index}",
        dynamic_port_type=PortType(label="Signal", dtype="vector"),
    )

    with pytest.raises(DynamicPortPolicyError, match="collide with fixed input"):
        derive_dynamic_port_layout(policy, {"count": 1})


def test_derivation_defensively_rejects_duplicate_generated_names() -> None:
    policy = DynamicPortPolicy(
        count_param="count",
        count_mode="integer",
        direction="output",
        generated_name_template="out_{index}",
        dynamic_port_type=PortType(label="Signal", dtype="vector"),
    ).model_copy(update={"generated_name_template": "same"})

    with pytest.raises(DynamicPortPolicyError, match="must be unique"):
        derive_dynamic_port_layout(policy, {"count": 2})


def test_derivation_wraps_bypassed_template_formatting_errors() -> None:
    policy = DynamicPortPolicy(
        count_param="count",
        count_mode="integer",
        direction="output",
        generated_name_template="out_{index}",
        dynamic_port_type=PortType(label="Signal", dtype="vector"),
    ).model_copy(update={"generated_name_template": None})

    with pytest.raises(DynamicPortPolicyError, match="only unformatted"):
        derive_dynamic_port_layout(policy, {"count": 1})


@pytest.mark.parametrize(
    "params, message",
    [
        ({}, "missing dynamic-port parameter"),
        ({"count": True}, "must be an integer"),
        ({"count": 1.5}, "must be an integer"),
    ],
)
def test_integer_count_derivation_rejects_invalid_values(
    params: dict[str, Any],
    message: str,
) -> None:
    policy = DynamicPortPolicy(
        count_param="count",
        count_mode="integer",
        direction="output",
        generated_name_template="out_{index}",
        dynamic_port_type=PortType(label="Signal", dtype="vector"),
    )

    with pytest.raises(DynamicPortPolicyError, match=message):
        derive_dynamic_port_count(policy, params)


@pytest.mark.parametrize("value", ["abc", {"size": 1}, 3])
def test_sequence_count_derivation_rejects_non_sequences(value: Any) -> None:
    policy = DynamicPortPolicy(
        count_param="items",
        count_mode="sequence_length",
        direction="output",
        generated_name_template="out_{index}",
        dynamic_port_type=PortType(label="Signal", dtype="vector"),
    )

    with pytest.raises(DynamicPortPolicyError, match="must be a sequence"):
        derive_dynamic_port_count(policy, {"items": value})


def test_count_derivation_enforces_minimum() -> None:
    policy = DynamicPortPolicy(
        count_param="count",
        count_mode="integer",
        direction="output",
        generated_name_template="out_{index}",
        minimum_count=2,
        dynamic_port_type=PortType(label="Signal", dtype="vector"),
    )

    with pytest.raises(DynamicPortPolicyError, match="minimum is 2"):
        derive_dynamic_port_count(policy, {"count": 1})


def test_component_definition_rejects_unknown_schema_version() -> None:
    with pytest.raises(ValidationError, match="schema_version"):
        ComponentDefinition.model_validate(
            {
                "schema_id": COMPONENT_DEFINITION_SCHEMA_ID,
                "schema_version": "feedbax.spec.component_definition.v99",
                "name": "FutureDefinition",
                "category": "Test",
                "description": "Unsupported future schema.",
            }
        )


def test_component_definition_v1_migration_records_all_format_steps() -> None:
    result = default_spec_registry.migrate(
        "ComponentDefinition",
        {
            "schema_id": COMPONENT_DEFINITION_SCHEMA_ID,
            "schema_version": COMPONENT_DEFINITION_SCHEMA_VERSION_V1,
            "name": "feedbax.Gain",
            "category": "Test",
            "description": "Legacy schema.",
        },
    )

    assert [record.migration_id for record in result.migration_records] == [
        COMPONENT_DEFINITION_PORT_KIND_MIGRATION_ID,
        COMPONENT_DEFINITION_DYNAMIC_PORT_POLICY_MIGRATION_ID,
        "component-definition-v3-to-v4-component-revisions",
    ]
    assert result.payload["schema_version"] == COMPONENT_DEFINITION_SCHEMA_VERSION


def test_public_contract_exports_dynamic_port_policy_helpers() -> None:
    assert contracts.DynamicPortPolicy is DynamicPortPolicy
    assert contracts.DynamicPortPolicyError is DynamicPortPolicyError
    assert contracts.derive_dynamic_port_count is derive_dynamic_port_count
    assert contracts.derive_dynamic_port_layout is derive_dynamic_port_layout
    assert contracts.validate_dynamic_port_layout is validate_dynamic_port_layout
    assert contracts.DynamicPortLayout.__name__ == "DynamicPortLayout"
