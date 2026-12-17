"""What the Studio Service and a backend's control socket send the desktop shell: the Service's health and paths, the
lines of a ticket stream, and a represented project's declaration. The shell's Rust records are generated from these
(`scripts/generate_studio_contracts.py`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal, TypedDict, get_args

from pydantic import ConfigDict, Field

from feedbax.contracts.base import StrictModel
from feedbax.contracts.project_inputs import ProjectName

class HostSource(TypedDict):
    """The Feedbax package a process loaded, identified by its path and the digest of its source."""

    package: str
    sha256: str


type TicketFault = Literal[
    "lock_stale", "sync_failed", "no_feedbax", "feedbax_differs", "host_differs", "not_found", "project_invalid",
    "backend_failed", "backend_exited", "stopping", "host_did_not_start", "host_disconnected", "host_unanswered",
]
"""The refusal codes a ticket stream's ``refused`` line states as its fault; any other refusal is stated as
``not_found``."""
TICKET_CODES = frozenset(get_args(TicketFault.__value__))

type Inode = Annotated[int, Field(ge=0)]


class ServiceRuntimeInfo(StrictModel):
    """What a Service runs: its interpreter and, for an installed release, the source commit it is checked to load."""

    python: str
    python_version: str
    source_commit: str | None


class ServiceHealth(StrictModel):
    status: Literal["ready", "stopping"]
    protocol: Annotated[int, Field(ge=0)]
    release: str | None
    """The digest of the installed release's manifest; none at a home other than the installed one."""
    installed_path: Path | None
    pid: Annotated[int, Field(ge=0)]
    runtime: ServiceRuntimeInfo


class ServicePaths(StrictModel):
    """Where an installed release keeps what the shell reads and writes."""

    logs: Path
    settings: Path
    control: Path
    service_socket: Path
    projects: Path
    storage_id: Annotated[list[Annotated[int, Field(ge=0, le=255)]], Field(min_length=16, max_length=16)]
    """The shell's web data store for this home."""
    release: str


class OpenedProject(StrictModel):
    id: str
    title: str


class ProjectFolder(StrictModel):
    path: Path
    inode: Inode


class TicketOpening(StrictModel):
    """The project a ticket opens, once its folder is identified."""

    state: Literal["opening"] = "opening"
    project: OpenedProject
    folder: ProjectFolder


class TicketReady(StrictModel):
    """The backend that serves the window, and the ticket its page exchanges."""

    state: Literal["ready"] = "ready"
    origin: str
    generation: str
    ticket: str
    source: HostSource | None
    """The Feedbax the backend loaded at its start."""


class ProjectTicketReady(TicketReady):
    project: OpenedProject
    folder: ProjectFolder
    declaration: Path


class TicketRefused(StrictModel):
    """Why the ticket was refused: its refusal's code as the fault, and the refusal's other members."""

    model_config = ConfigDict(extra="allow")

    state: Literal["refused"] = "refused"
    fault: TicketFault


class RepresentedProject(StrictModel):
    """A project a window shows, asked for the declaration its title bar represents."""

    project_id: ProjectName
    folder_inode: Inode
    generation: str


class RepresentedDeclaration(StrictModel):
    declaration: Path | None
