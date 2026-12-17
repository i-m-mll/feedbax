"""A backend's operations on its control socket, which the Service asks: whether it is unused, and the declaration a
window's title bar represents. Its ticket and its read after an update answer in lines, so they are routes of their own
(`transport`, `read_again`)."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from feedbax.contracts.base import StrictModel
from feedbax.contracts.service import RepresentedDeclaration, RepresentedProject
from feedbax.desktop.last_use import UsedProject
from feedbax.web.operations import CONTROL_ROOT, Backend, Operations


class Unused(StrictModel):
    """Whether the backend has ended as unused, and the projects it knows to have been used."""

    ended: bool
    idle_in: Annotated[float, Field(ge=0)]
    """The seconds before the backend could be asked again; zero once it has ended."""
    projects: list[UsedProject]


operations = Operations(root=CONTROL_ROOT)


@operations(writes=True)
def end_unused(backend: Backend) -> Unused:
    return backend.desktop.end_unused()


@operations()
def represented_declaration(backend: Backend, request: RepresentedProject) -> RepresentedDeclaration:
    return backend.desktop.represented(request)
