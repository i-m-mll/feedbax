"""The routes that serve a process's operations (`feedbax.web.operations`)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import Response

from feedbax.contracts.base import sent_json
from feedbax.contracts.project_inputs import ProjectName
from feedbax.web.operations import PAGE_ROOT, Operation, Operations, invoke
from feedbax.web.reads import StudioRoute, read

_NO_STORE = {"Cache-Control": "no-store"}


def _sent(operation: Operation, answer: BaseModel) -> str:
    """``answer`` as its caller reads it: a page's in `sent_json`, and a control socket's whole, since the shell and the
    commands validate it against its record, whose tags a default leaves unset."""
    return sent_json(answer) if operation.root == PAGE_ROOT else answer.model_dump_json(by_alias=True)


def _endpoint(operation: Operation) -> Callable[..., Any]:
    async def answered(request: Request, project: str | None) -> Response:
        try:
            asked = operation.request.model_validate_json(await request.body())
        except ValidationError as error:
            raise RequestValidationError(error.errors(include_url=False)) from error
        answer = await run_in_threadpool(invoke, request.app.state, operation.id, asked, project=project)
        return Response(_sent(operation, answer), media_type="application/json", headers=_NO_STORE)

    if operation.in_project:
        async def in_project(request: Request, project: ProjectName) -> Response:
            return await answered(request, project)

        endpoint = in_project
    else:
        async def at_home(request: Request) -> Response:
            return await answered(request, None)

        endpoint = at_home
    return read(endpoint) if not operation.writes and operation.root == PAGE_ROOT else endpoint


def mount(app: FastAPI, table: Operations) -> None:
    """Serve each operation of ``table`` at its own path, for POST, and make ``app``'s state the backend it runs in:
    its table is joined from every table mounted on ``app``."""
    app.state.operations = Operations(getattr(app.state, "operations", Operations()), table)
    for operation in table.values():
        app.router.add_api_route(
            operation.path, _endpoint(operation), methods=["POST"], name=operation.id,
            route_class_override=StudioRoute,
        )
