"""Studio's help text, and its edits in a Service started for editing it."""

from __future__ import annotations

from feedbax.contracts.refusal import HelpEditRefused, HelpNotEditable, Refused
from feedbax.contracts.studio_api import StudioHelp, StudioHelpEdit
from feedbax.help import loaded_help, pending_help, pending_path, save_pending_help
from feedbax.web.operations import Backend, Operations

operations = Operations()


def _help(backend: Backend, pending: dict[str, str | None]) -> StudioHelp:
    catalogue = loaded_help(backend.bootstrap_state.bundle)
    return StudioHelp(catalogue=catalogue, pending=pending, editable=pending_path() is not None)


@operations()
def read_help(backend: Backend) -> StudioHelp:
    path = pending_path()
    return _help(backend, pending_help(path) if path is not None else {})


@operations(writes=True)
def save_help(backend: Backend, request: StudioHelpEdit) -> StudioHelp:
    path = pending_path()
    if path is None:
        raise Refused(HelpNotEditable())
    try:
        return _help(backend, save_pending_help(path, request.id, request.text))
    except ValueError as error:
        raise Refused(HelpEditRefused(detail=str(error))) from error
