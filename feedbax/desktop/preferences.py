"""The app settings and window preferences of a home: one file, which each of its backends serves to its windows."""

import fcntl
import json
import os
from collections.abc import Callable
from contextlib import contextmanager
from datetime import timedelta
from functools import partial
from pathlib import Path

from fastapi import FastAPI
from pydantic import JsonValue

from feedbax.contracts.project_inputs import ProjectName
from feedbax.contracts.refusal import PreferencesTooLarge, Refused
from feedbax.contracts.window_arrangement import WindowArrangement
from feedbax._private_json import read_private_json, read_private_json_value, write_private_json
from feedbax.project_location import ProjectFolderLocation
from feedbax.validity.admission import LONG_RUN_THRESHOLD

_MAX_BYTES = 128 * 1024
_MAX_WINDOW_SESSION_BYTES = 1024 * 1024


def _stored(path: Path) -> dict:
    try:
        return read_private_json(path, max_bytes=_MAX_BYTES)
    except FileNotFoundError:
        return {}


def long_run_threshold(path: Path) -> timedelta:
    """The Long Run Threshold the settings file at ``path`` stores now, or the default when it stores no duration."""
    seconds = _stored(path).get("app", {}).get("longRunThreshold")
    if isinstance(seconds, bool) or not isinstance(seconds, int | float) or not 0 <= seconds <= timedelta.max.total_seconds():
        return LONG_RUN_THRESHOLD
    return timedelta(seconds=seconds)


def _legacy_bindings(settings: Path, alias: str) -> list[object]:
    bindings = []
    try:
        windows = read_private_json(settings / "studio-windows.json", max_bytes=_MAX_WINDOW_SESSION_BYTES)
        if alias in windows:
            window = windows[alias]
            bindings.append(window.get("folder") if isinstance(window, dict) else None)
    except FileNotFoundError:
        pass
    try:
        recents = read_private_json_value(settings / "studio-recents.json", max_bytes=_MAX_WINDOW_SESSION_BYTES)
        if not isinstance(recents, list):
            raise ValueError("invalid Studio recent projects")
        bindings.extend(entry.get("folder") for entry in recents if isinstance(entry, dict) and entry.get("id") == alias)
    except FileNotFoundError:
        pass
    return bindings


def register_preferences(app: FastAPI, path: Path) -> Callable[[str, ProjectFolderLocation], None]:
    """Serve the settings file at ``path`` to ``app``'s windows, and judge the runs submitted to ``app`` by it."""
    app.state.long_run_threshold = partial(long_run_threshold, path)

    @contextmanager
    def writing():
        fd = os.open(path.with_suffix(".lock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def save(preferences: dict) -> None:
        if len(json.dumps(preferences, separators=(",", ":")).encode()) > _MAX_BYTES:
            raise Refused(PreferencesTooLarge())
        write_private_json(path, preferences)

    def rebind_arrangement(project_id: str, location: ProjectFolderLocation) -> None:
        alias = location.path.name
        if alias == project_id:
            return
        with writing():
            preferences = _stored(path)
            windows = preferences.get("windows", {})
            if alias not in windows:
                return
            bindings = _legacy_bindings(path.parent, alias)
            expected = {"path": str(location.path), "inode": location.inode}
            if bindings and all(folder == expected for folder in bindings):
                windows.setdefault(project_id, windows.pop(alias))
                save(preferences)

    @app.get("/api/desktop/preferences/app")
    async def get_settings() -> dict[str, JsonValue]:
        return _stored(path).get("app", {})

    @app.put("/api/desktop/preferences/app", status_code=204)
    def set_settings(settings: dict[str, JsonValue]) -> None:
        with writing():
            preferences = _stored(path)
            preferences["app"] = settings
            save(preferences)

    @app.get("/api/desktop/preferences/windows/{project_id}", response_model_exclude_unset=True)
    async def get_arrangement(project_id: ProjectName) -> WindowArrangement | None:
        value = _stored(path).get("windows", {}).get(project_id)
        return WindowArrangement.model_validate(value) if value is not None else None

    @app.put("/api/desktop/preferences/windows/{project_id}", status_code=204)
    def set_arrangement(project_id: ProjectName, arrangement: WindowArrangement) -> None:
        with writing():
            preferences = _stored(path)
            preferences.setdefault("windows", {})[project_id] = arrangement.model_dump(mode="json", exclude_unset=True)
            save(preferences)

    return rebind_arrangement
