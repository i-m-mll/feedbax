"""The Service's operations on its control socket, besides the menu bar's (`activity`): its health, and the declaration a
window's title bar represents. A ticket and a stop answer in lines while they work, so they are routes of their own
(`transport`, `__main__`)."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import TYPE_CHECKING

from fastapi import FastAPI

from feedbax.contracts.refusal import Refused, WindowMustReconnect
from feedbax.contracts.service import RepresentedDeclaration, RepresentedProject, ServiceHealth, ServiceRuntimeInfo
from feedbax.desktop import activity
from feedbax.desktop.release import SERVICE_PROTOCOL, Release
from feedbax.web.operation_routes import mount
from feedbax.web.operations import CONTROL_ROOT, Backend, Operations

if TYPE_CHECKING:
    from feedbax.desktop.backends import Backends

operations = Operations(root=CONTROL_ROOT)


@operations()
def health(backend: Backend) -> ServiceHealth:
    release = backend.release
    return ServiceHealth(
        status="stopping" if backend.stopping() else "ready",
        protocol=SERVICE_PROTOCOL,
        release=release.digest if release is not None else None,
        installed_path=release.contents if release is not None else None,
        pid=os.getpid(),
        runtime=backend.runtime,
    )


@operations()
def represented_project(backend: Backend, request: RepresentedProject) -> RepresentedDeclaration:
    if backend.stopping():
        raise Refused(WindowMustReconnect())
    return RepresentedDeclaration.model_validate(
        backend.backends.represented(request.generation, request.model_dump(mode="json")),
    )


SERVICE = Operations(operations, activity.operations)
"""The Service's table; the menu bar's operations are served only by an installed release's Service."""


def mount_service(
    app: FastAPI, *, stopping: Callable[[], bool], backends: Backends, release: Release | None,
    runtime: ServiceRuntimeInfo,
) -> None:
    """Serve the Service's operations but the menu bar's on ``app``: ``stopping`` says whether it is stopping, and
    ``backends`` serve its windows."""
    app.state.stopping = stopping
    app.state.backends = backends
    app.state.release = release
    app.state.runtime = runtime
    mount(app, operations)
