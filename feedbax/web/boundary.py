"""What crosses the HTTP boundary when a request fails: its refusals, or a defect's ref.

A ``Refused`` is answered with the status of its kind and ``{"refusals": [...]}``. An exception of a family not yet
converted is answered as its family's refusal (``feedbax.web.families``). Any other exception is a defect: the
traceback goes to the log under a ref, and the reply is 500 with ``{"defect": ref}``. A request that fails its
contract is the caller's defect, since the page checks every body before sending it. An ``HTTPException`` is answered
by the framework as before.
"""

from __future__ import annotations

import logging
import secrets
from collections.abc import Callable, Sequence

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from feedbax.contracts.refusal import Refusal, RefusalKind, Refused

_log = logging.getLogger(__name__)

STATUS: dict[RefusalKind, int] = {"refused": 422, "conflict": 409, "unavailable": 503}
_NO_STORE = {"Cache-Control": "no-store"}
_PRECEDENCE: tuple[RefusalKind, ...] = ("unavailable", "conflict", "refused")


def kind_of(refusals: Sequence[Refusal]) -> RefusalKind:
    """The kind that answers for several refusals: something that did not answer, else a change, else a refusal."""
    return next(kind for kind in _PRECEDENCE if any(refusal.kind == kind for refusal in refusals))


def defect_ref(error: BaseException, during: str) -> str:
    """A new ref for ``error``, its traceback logged under it."""
    ref = secrets.token_hex(4)
    _log.error("Defect %s during %s", ref, during, exc_info=error)
    return ref


def refused_response(refused: Refused) -> JSONResponse:
    return JSONResponse(
        {"refusals": [refusal.model_dump(mode="json") for refusal in refused.refusals]},
        status_code=STATUS[kind_of(refused.refusals)], headers=_NO_STORE,
    )


def defect_response(ref: str) -> JSONResponse:
    return JSONResponse({"defect": ref}, status_code=500, headers=_NO_STORE)


def _during(scope: Scope) -> str:
    return f"{scope.get('method', '')} {scope.get('path', '')}"


async def request_failed_contract(request: Request, error: Exception) -> JSONResponse:
    """A request that fails its contract (FastAPI's ``RequestValidationError``): the caller's defect, its failures in
    the log."""
    ref = secrets.token_hex(4)
    _log.error("Defect %s during %s: the request fails its contract: %s", ref, _during(request.scope), error)
    return defect_response(ref)


class RefusalBoundary:
    """Answers every exception a request raises before its response starts, as a refusal or a defect.

    ``refuse`` turns an exception of a family not yet converted into its refusal, or gives None.
    """

    def __init__(self, app: ASGIApp, refuse: Callable[[Exception], Refused | None] = lambda error: None) -> None:
        self.app = app
        self.refuse = refuse

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def sending(message: Message) -> None:
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, receive, sending)
        except Exception as error:
            if started:
                raise
            refused = error if isinstance(error, Refused) else self.refuse(error)
            response = (
                refused_response(refused) if refused is not None
                else defect_response(defect_ref(error, _during(scope)))
            )
            await response(scope, receive, send)
