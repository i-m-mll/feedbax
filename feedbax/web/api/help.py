"""Studio's help text, and its edits in a Service started for editing it."""

from fastapi import APIRouter, Request

from feedbax.contracts.refusal import HelpEditRefused, HelpNotEditable, Refused
from feedbax.contracts.studio_api import StudioHelp, StudioHelpEdit
from feedbax.help import loaded_help, pending_help, pending_path, save_pending_help

router = APIRouter()


def _help(request: Request, pending: dict[str, str | None]) -> StudioHelp:
    catalogue = loaded_help(request.app.state.bootstrap_state.bundle)
    return StudioHelp(catalogue=catalogue, pending=pending, editable=pending_path() is not None)


@router.get("/api/help", response_model=StudioHelp, response_model_exclude_defaults=True)
async def studio_help(request: Request) -> StudioHelp:
    path = pending_path()
    return _help(request, pending_help(path) if path is not None else {})


@router.put("/api/help/pending", response_model=StudioHelp, response_model_exclude_defaults=True)
async def save_help(request: Request, edit: StudioHelpEdit) -> StudioHelp:
    path = pending_path()
    if path is None:
        raise Refused(HelpNotEditable())
    try:
        return _help(request, save_pending_help(path, edit.id, edit.text))
    except ValueError as error:
        raise Refused(HelpEditRefused(detail=str(error))) from error
