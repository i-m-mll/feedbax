"""Each request a client can make of a process, declared once as an operation, and the one way it runs.

An operation is the function that answers it. Its id is the function's name in camel case, which is the id of the page
command that performs it when it is an action. What it takes and returns are the annotations of its ``request``
parameter and of its return; a function with a ``project`` parameter is asked of one project, named in the URL. It
says whether it changes anything, and which refusal codes its caller branches on (``answers``): the page's client
returns those as values and throws every other refusal.

The routes (`feedbax.web.operation_routes`), the page's client map (``scripts/generate_studio_contracts.py``) and ``feedbax call`` derive
from a process's table, and ``invoke`` is the only way an operation runs, whoever asks. A table declared at
``CONTROL_ROOT`` is served on the control socket only, to the Service, the shell and the commands, and never to a page;
its reads take no turn.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, get_type_hints

from pydantic import BaseModel

from feedbax.contracts.base import StrictModel
from feedbax.contracts.refusal import ProjectFileUnavailable, Refusal, Refused
from feedbax.desktop.control import CONTROL_ROUTE

if TYPE_CHECKING:
    from starlette.datastructures import State

type Backend = State
"""The process an operation runs in, as its handler reads it."""

PAGE_ROOT = "/api"
CONTROL_ROOT = CONTROL_ROUTE
"""The root of the operations served on a control socket, which a window's transport refuses to a page."""


class NoRequest(StrictModel):
    """The request of an operation that takes nothing."""


class NoResponse(StrictModel):
    """The answer of an operation that returns nothing."""


@dataclass(frozen=True)
class Operation:
    id: str
    request: type[BaseModel]
    response: type[BaseModel]
    handler: Callable[..., BaseModel]
    in_project: bool
    takes_request: bool
    writes: bool
    answers: tuple[type[Refusal], ...]
    root: str

    @property
    def path(self) -> str:
        return f"{self.root}/projects/{{project}}/op/{self.id}" if self.in_project else f"{self.root}/op/{self.id}"


def _camel(name: str) -> str:
    head, *rest = name.split("_")
    return head + "".join(part.title() for part in rest)


def _declared(
    handler: Callable[..., BaseModel], writes: bool, answers: tuple[type[Refusal], ...], root: str,
) -> Operation:
    hints = get_type_hints(handler)
    parameters = list(inspect.signature(handler).parameters)
    if parameters[:1] != ["backend"] or not set(parameters[1:]) <= {"project", "request"}:
        raise TypeError(f"Operation {handler.__name__} takes (backend, [project], [request]), not {parameters}")
    return Operation(
        id=_camel(handler.__name__),
        request=hints.get("request", NoRequest),
        response=hints["return"],
        handler=handler,
        in_project="project" in parameters,
        takes_request="request" in parameters,
        writes=writes,
        answers=answers,
        root=root,
    )


class Operations(Mapping[str, Operation]):
    """A table of operations by id: one module's, declared at ``root``, or a process's, joined from its modules'
    tables."""

    def __init__(self, *tables: Operations, root: str = PAGE_ROOT) -> None:
        self.root = root
        self._by_id: dict[str, Operation] = {}
        for table in tables:
            for operation in table.values():
                self._add(operation)

    def _add(self, operation: Operation) -> None:
        if operation.id in self._by_id:
            raise TypeError(f"Operation {operation.id} is declared twice")
        self._by_id[operation.id] = operation

    def __call__[HandlerT: Callable[..., BaseModel]](
        self, *, writes: bool = False, answers: tuple[type[Refusal], ...] = (),
    ) -> Callable[[HandlerT], HandlerT]:
        """Declare the decorated function an operation of this table."""
        def declare(handler: HandlerT) -> HandlerT:
            self._add(_declared(handler, writes, answers, self.root))
            return handler

        return declare

    def __getitem__(self, id: str) -> Operation:
        return self._by_id[id]

    def __iter__(self) -> Iterator[str]:
        return iter(self._by_id)

    def __len__(self) -> int:
        return len(self._by_id)


def invoke(backend: Backend, id: str, request: BaseModel, *, project: str | None = None) -> BaseModel:
    """Operation ``id`` of ``backend``'s table answered for ``request``, asked of ``project`` when it is a project's."""
    operation: Operation = backend.operations[id]
    if not isinstance(request, operation.request) or operation.in_project != (project is not None):
        raise TypeError(f"Operation {id} takes a {operation.request.__name__}"
                        f"{' and a project' if operation.in_project else ' and no project'}")
    arguments: dict[str, Any] = {"backend": backend}
    if operation.in_project:
        arguments["project"] = project
    if operation.takes_request:
        arguments["request"] = request
    try:
        answer = operation.handler(**arguments)
    except OSError as error:
        if not operation.in_project:
            raise
        raise Refused(ProjectFileUnavailable()) from error
    if not isinstance(answer, operation.response):
        raise TypeError(f"Operation {id} answered with a {type(answer).__name__}, not a {operation.response.__name__}")
    return answer
