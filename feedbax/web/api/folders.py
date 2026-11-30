"""Open Folder and Remove from List, served only by a backend its launcher serves."""

from __future__ import annotations

from functools import partial

from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from feedbax.contracts.project_inputs import ProjectName
from feedbax.contracts.studio_project import StudioOpenedFolder
from feedbax.project_folder import ProjectFolderLocation
from feedbax.web.api.projects import _NO_STORE, _project_response
from feedbax.web.launcher import Refused, StudioLauncher

router = APIRouter(prefix="/api/projects", tags=["projects"])


def _refused(refusal: Refused) -> HTTPException:
    return HTTPException(409 if refusal.busy else 422, detail=refusal.reason, headers=_NO_STORE)


@router.post(
    "/open-folder", response_model=StudioOpenedFolder,
    responses={204: {"description": "The owner cancelled the folder dialog."}},
)
async def open_folder(request: Request, response: Response):
    """Show the system's folder dialog and open the chosen folder in place, in its own environment."""
    launcher: StudioLauncher = request.app.state.launcher
    chosen = await run_in_threadpool(launcher.choose)
    if isinstance(chosen, Refused):
        raise _refused(chosen)
    if chosen.folder is None:
        return Response(status_code=204, headers=_NO_STORE)
    folders = request.app.state.project_folders
    def select() -> ProjectFolderLocation:
        location = folders.select_native_folder(chosen.folder)
        location.verify_declaration()
        return location

    location = await run_in_threadpool(_project_response, response, select)
    added = await run_in_threadpool(
        partial(launcher.add, location.path, listed=location.path.parent != folders.root),
    )
    if isinstance(added, Refused):
        raise _refused(added)
    return StudioOpenedFolder(location=added.location)


@router.delete("/{project_id}/listing", status_code=204)
async def remove_from_list(project_id: ProjectName, request: Request) -> None:
    """Stop listing a folder opened in place; the folder itself is untouched."""
    launcher: StudioLauncher = request.app.state.launcher

    def listed() -> ProjectFolderLocation | None:
        for folder in launcher.folders().folders:
            try:
                location = ProjectFolderLocation.selected(folder)
            except (OSError, ValueError):
                continue
            if location.project_id == project_id:
                return location
        return None

    location = await run_in_threadpool(listed)
    if location is None:
        raise HTTPException(404, detail="That folder is not listed.", headers=_NO_STORE)
    await run_in_threadpool(launcher.remove, location.path)
