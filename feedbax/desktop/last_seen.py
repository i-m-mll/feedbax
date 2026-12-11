"""What each project's window last showed on this computer, served only by the desktop service."""

import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from feedbax._private_json import read_private_json_value, write_private_json
from feedbax.contracts.jobs import StudioLastSeen
from feedbax.contracts.project_inputs import ProjectName
from feedbax.contracts.refusal import LastSeenTooLarge, Refused

_MAX_BYTES = 2 * 1024 * 1024


def register_last_seen(app: FastAPI, folder: Path) -> None:
    def path(project_id: str) -> Path:
        return folder / f"{project_id}.json"

    @app.get("/api/desktop/last-seen/{project_id}", response_model=None)
    def get_last_seen(project_id: ProjectName) -> JSONResponse:
        """The stored record as written, which another version of Studio may have done, or null."""
        try:
            record = read_private_json_value(path(project_id), max_bytes=_MAX_BYTES)
        except (FileNotFoundError, ValueError):
            record = None
        return JSONResponse(record)

    @app.put("/api/desktop/last-seen/{project_id}", status_code=204)
    def set_last_seen(project_id: ProjectName, seen: StudioLastSeen) -> None:
        record = seen.model_dump(mode="json", exclude_unset=True)
        if len(json.dumps(record, separators=(",", ":"))) > _MAX_BYTES:
            raise Refused(LastSeenTooLarge())
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_json(path(project_id), record)
