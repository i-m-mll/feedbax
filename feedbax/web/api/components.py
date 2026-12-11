from __future__ import annotations
from fastapi import APIRouter, Request

from feedbax.compiler.model_templates import with_model_placement_reason
from feedbax.contracts.refusal import ComponentMissing, Refused
from feedbax.contracts.studio_api import (
    ComponentDetailResponse,
    ComponentListResponse,
)

router = APIRouter()


@router.get("", response_model=ComponentListResponse)
async def list_components(request: Request) -> ComponentListResponse:
    registry = request.app.state.bootstrap_state.bundle.components
    return ComponentListResponse(data={
        "components": [with_model_placement_reason(definition, registry) for definition in registry.list_all()],
    })


@router.get("/{name}", response_model=ComponentDetailResponse)
async def get_component(name: str, request: Request) -> ComponentDetailResponse:
    registry = request.app.state.bootstrap_state.bundle.components
    component = registry.get(name)
    if component is None:
        raise Refused(ComponentMissing())
    return ComponentDetailResponse(data=with_model_placement_reason(registry._to_definition(component), registry))
