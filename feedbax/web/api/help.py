"""Studio's help text, and its edits in a Service started for editing it."""

import os
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from feedbax.contracts.studio_api import StudioHelp, StudioHelpEdit
from feedbax.help import PENDING_VARIABLE, loaded_help, pending_help, save_pending_help

router = APIRouter()


def _pending_path() -> Path | None:
    configured = os.environ.get(PENDING_VARIABLE)
    return Path(configured) if configured else None


def _help(request: Request, pending: dict[str, str | None]) -> StudioHelp:
    catalogue = loaded_help(request.app.state.bootstrap_state.bundle)
    return StudioHelp(catalogue=catalogue, pending=pending, editable=_pending_path() is not None)


@router.get("/api/help", response_model=StudioHelp, response_model_exclude_defaults=True)
async def studio_help(request: Request) -> StudioHelp:
    path = _pending_path()
    return _help(request, pending_help(path) if path is not None else {})


@router.put("/api/help/pending", response_model=StudioHelp, response_model_exclude_defaults=True)
async def save_help(request: Request, edit: StudioHelpEdit) -> StudioHelp:
    path = _pending_path()
    if path is None:
        raise HTTPException(status_code=409, detail="This Studio was not started for editing help.")
    try:
        return _help(request, save_pending_help(path, edit.id, edit.text))
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
