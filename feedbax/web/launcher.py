"""The private channel between Studio's development launcher and the backend it serves.

The launcher holds the folders opened in place and the environment they run in, and shows the system's folder dialog.
A path crosses only this channel, a Unix socket in an owner-only directory, never HTTP.
"""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Annotated, Literal, Protocol

from pydantic import Field, TypeAdapter

from feedbax.contracts.base import StrictModel

LAUNCHER_VARIABLE = "FEEDBAX_STUDIO_LAUNCHER"


class Folders(StrictModel):
    op: Literal["folders"] = "folders"


class Choose(StrictModel):
    op: Literal["choose"] = "choose"


class Add(StrictModel):
    op: Literal["add"] = "add"
    folder: Path
    listed: bool
    """Whether the folder joins the opened set; a project in Studio's data home is listed already."""


class Remove(StrictModel):
    op: Literal["remove"] = "remove"
    folder: Path


LauncherRequest = TypeAdapter(Annotated[Folders | Choose | Add | Remove, Field(discriminator="op")])


class OpenedFolders(StrictModel):
    folders: list[Path]
    """The folders opened in place."""
    dialog: bool
    """Whether the launcher can show the system's folder dialog."""


class Chosen(StrictModel):
    folder: Path | None
    """The folder the owner chose; None when they cancelled."""


class Refused(StrictModel):
    """Why the launcher did not do what it was asked; the reason is shown to the owner as it stands."""

    reason: str
    busy: bool = False
    """A folder dialog is already open."""


class Opened(StrictModel):
    location: str
    """The absolute URL of the folder's project window."""


class Done(StrictModel):
    pass


LauncherReply = TypeAdapter(OpenedFolders | Chosen | Refused | Opened | Done)


class StudioLauncher(Protocol):
    def folders(self) -> OpenedFolders: ...

    def choose(self) -> Chosen | Refused: ...

    def add(self, folder: Path, *, listed: bool) -> Opened | Refused:
        """Open ``folder`` in place, in its own environment; the backend is replaced when that environment differs."""
        ...

    def remove(self, folder: Path) -> Done: ...


class LauncherChannel:
    """The backend's end of the channel."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _call[Reply](self, request: Folders | Choose | Add | Remove, *replies: type[Reply]) -> Reply:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.connect(str(self.path))
            connection.sendall(request.model_dump_json().encode() + b"\n")
            connection.shutdown(socket.SHUT_WR)
            data = b"".join(iter(lambda: connection.recv(65536), b""))
        reply = LauncherReply.validate_python(json.loads(data))
        if not isinstance(reply, replies):
            raise TypeError(f"The launcher answered {request.op} with {type(reply).__name__}")
        return reply

    def folders(self) -> OpenedFolders:
        return self._call(Folders(), OpenedFolders)

    def choose(self) -> Chosen | Refused:
        return self._call(Choose(), Chosen, Refused)

    def add(self, folder: Path, *, listed: bool) -> Opened | Refused:
        return self._call(Add(folder=folder, listed=listed), Opened, Refused)

    def remove(self, folder: Path) -> Done:
        return self._call(Remove(folder=folder), Done)
