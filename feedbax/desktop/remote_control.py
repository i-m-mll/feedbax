"""The routes of the app's one owner of remote runs, which the home backend keeps and serves on its control socket to
the project backends, the Service and the commands (`remote_client`)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from time import monotonic
from typing import Any

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from feedbax.contracts.jobs import (
    RemoteQuoteRequest, RunPodAccountConnect, RunPodConnectMethod, RunPodEmailCode, RunPodMachine,
)
from feedbax.contracts.refusal import Refused
from feedbax.desktop import remote_client as wire
from feedbax.desktop.control import REMOTE_RUNS_ROUTE as ROUTE, STREAM_REPEAT_SECONDS
from feedbax.job_requests import JobConflict
from feedbax.jobs import JobService
from feedbax.orchestration.session import SessionError
from feedbax.web.families import family_refused
from feedbax.web.services.remote_runs import RemoteRunsOwner


def _fault(error: Exception) -> dict:
    """The control socket's reply to a command that was refused: the refusals it stated."""
    refused = error if isinstance(error, Refused) else family_refused(error)
    assert refused is not None
    return {"fault": "refused", "refusals": wire.REFUSALS.dump_python(list(refused.refusals), mode="json")}


def register_remote_runs_control(app: FastAPI, owner: RemoteRunsOwner, local: Callable[[], JobService]) -> None:
    """Serve ``owner``'s commands on the control socket; ``local`` is the home backend's own Jobs."""

    def answer(command: Callable[[], Any]) -> Any:
        try:
            return command()
        except (Refused, JobConflict, SessionError) as error:
            return JSONResponse(_fault(error), status_code=409)

    @app.get(ROUTE + "/state", include_in_schema=False)
    def state(after: int | None = None, wait: float = 0):
        document = owner.state(after, min(wait, STREAM_REPEAT_SECONDS))
        return Response(status_code=204) if document is None else document

    @app.get(ROUTE + "/states", include_in_schema=False)
    async def states():
        """The document and then each new one, a JSON line each; while none follows for `STREAM_REPEAT_SECONDS`, a
        ``{"seconds": n}`` line, so that a follower limits the owner's silence."""

        async def lines() -> AsyncIterator[bytes]:
            after, since = None, monotonic()
            while True:
                document = await run_in_threadpool(owner.state, after, STREAM_REPEAT_SECONDS)
                if document is None:
                    yield (json.dumps({"seconds": round(monotonic() - since)}) + "\n").encode()
                    continue
                after, since = document.version, monotonic()
                yield document.model_dump_json().encode() + b"\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    @app.post(ROUTE + "/quote", include_in_schema=False)
    def quote(body: RemoteQuoteRequest):
        return answer(lambda: owner.quote_machine(body))

    @app.post(ROUTE + "/staged", include_in_schema=False)
    def staged(body: wire.Quote):
        return answer(lambda: owner.staged(body.quote, body.project))

    @app.post(ROUTE + "/attest", include_in_schema=False)
    def attest(body: wire.Quote):
        return answer(lambda: owner.attest(body.quote, body.project))

    @app.post(ROUTE + "/stage", include_in_schema=False)
    def stage(body: wire.Stage):
        return answer(lambda: owner.stage(body.quote, body.delegation))

    @app.post(ROUTE + "/acknowledge-opening", include_in_schema=False)
    def acknowledge_opening(body: wire.Opening):
        return answer(lambda: owner.acknowledge_opening(body.quote))

    @app.post(ROUTE + "/stop", include_in_schema=False)
    def stop(body: wire.Stop):
        return answer(lambda: owner.stop(body.job_ids, body.mode))

    @app.post(ROUTE + "/resume", include_in_schema=False)
    def resume(body: wire.Resume):
        return answer(lambda: owner.resume(
            local(), body.run, body.job_id, body.token, until=body.until, guards=body.guards, actor=body.actor,
        ))

    @app.post(ROUTE + "/acknowledge", include_in_schema=False)
    def acknowledge(body: wire.Job):
        return answer(lambda: owner.acknowledge(local(), body.job_id))

    @app.post(ROUTE + "/dismiss-opening", include_in_schema=False)
    def dismiss_opening(body: wire.DismissOpening):
        return answer(lambda: list(owner.dismiss_opening(body.project, body.store, body.key)))

    @app.post(ROUTE + "/close", include_in_schema=False)
    def close(body: wire.Close):
        return answer(lambda: owner.close(body.session_id))

    @app.post(ROUTE + "/spending", include_in_schema=False)
    def change_spending(body: wire.Spending):
        return answer(lambda: owner.change_spending(body.change))

    @app.get(ROUTE + "/live-sessions", include_in_schema=False)
    def live_sessions():
        return {"sessions": [str(session) for session in owner.live_sessions()]}

    @app.get(ROUTE + "/runpod-account", include_in_schema=False)
    def runpod_account():
        state = owner.state()
        assert state is not None
        return state.runpod

    @app.post(ROUTE + "/runpod-account/email-code", include_in_schema=False)
    def send_runpod_email_code(body: RunPodEmailCode):
        return answer(lambda: owner.send_runpod_email_code(body))

    @app.post(ROUTE + "/runpod-account/check", include_in_schema=False)
    def check_runpod_account(body: RunPodConnectMethod):
        return answer(lambda: owner.check_runpod_account(body))

    @app.post(ROUTE + "/runpod-account/connect", include_in_schema=False)
    def connect_runpod_account(body: RunPodAccountConnect):
        return answer(lambda: owner.connect_runpod_account(body.candidate))

    @app.post(ROUTE + "/runpod-account/disconnect", include_in_schema=False)
    def disconnect_runpod_account():
        return answer(owner.disconnect_runpod_account)

    @app.get(ROUTE + "/runpod-machines/offers", include_in_schema=False)
    def runpod_machine_offers():
        return answer(owner.runpod_machine_offers)

    @app.post(ROUTE + "/runpod-machines", include_in_schema=False)
    def add_runpod_machine(body: RunPodMachine):
        return answer(lambda: owner.add_runpod_machine(body))

    @app.post(ROUTE + "/frame", include_in_schema=False)
    def frame(body: wire.Job):
        return answer(lambda: {"frame": owner.venue_frame(body.job_id)})

    @app.post(ROUTE + "/log", include_in_schema=False)
    def log(body: wire.Log):
        return answer(lambda: {"log": owner.venue_log(body.job_id, start=body.start, limit=body.limit, wait=body.wait)})

    @app.post(ROUTE + "/run-events", include_in_schema=False)
    def run_events(body: wire.Job):
        return answer(lambda: wire.RunEvents(events=owner.venue_run_events(body.job_id)))

    @app.post(ROUTE + "/history", include_in_schema=False)
    def history(body: wire.History):
        return answer(lambda: owner.venue_history(
            body.stream, after=body.after, through=body.through, projects=body.projects,
        ))
