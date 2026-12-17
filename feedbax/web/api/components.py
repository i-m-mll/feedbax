"""The registered component types."""

from __future__ import annotations

from feedbax.compiler.model_templates import with_model_placement_reason
from feedbax.contracts.refusal import ComponentMissing, Refused
from feedbax.contracts.studio_api import ComponentDetailResponse, ComponentListResponse, ComponentRequest
from feedbax.web.operations import Backend, Operations

operations = Operations()


@operations()
def list_components(backend: Backend) -> ComponentListResponse:
    registry = backend.bootstrap_state.bundle.components
    return ComponentListResponse(data={
        "components": [with_model_placement_reason(definition, registry) for definition in registry.list_all()],
    })


@operations()
def read_component(backend: Backend, request: ComponentRequest) -> ComponentDetailResponse:
    registry = backend.bootstrap_state.bundle.components
    component = registry.get(request.name)
    if component is None:
        raise Refused(ComponentMissing())
    return ComponentDetailResponse(data=with_model_placement_reason(registry._to_definition(component), registry))
