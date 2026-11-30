"""Studio's help text."""

from fastapi import APIRouter, Request

from feedbax.contracts.studio_api import StudioHelp
from feedbax.help import loaded_help

router = APIRouter()


@router.get("/api/help", response_model=StudioHelp, response_model_exclude_defaults=True)
async def studio_help(request: Request) -> StudioHelp:
    return StudioHelp(catalogue=loaded_help(request.app.state.bootstrap_state.bundle))
