"""The rules process: Studio's answers that are a function of their request alone, served apart from the Service.

The Service compiles projects on several threads, and any Python it runs waits for the interpreter lock behind them.
A draw of a Task's structure changes is a pure function of the task and the changes, so it is answered here, from its
request, by a process that holds no project, Store or session and keeps nothing between requests.
"""

from __future__ import annotations

import argparse
from importlib.resources import files
import json

from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route
from starlette.types import ASGIApp

from feedbax.contracts.member_family import FamilyPositions, FamilyProblem, family_reason
from feedbax.contracts.studio_trials import (
    StudioTrialStructureDraw, StudioTrialStructureDrawn, StudioTrialStructureRefused, StudioTrialStructureRequest,
    StudioTrialTaskStructure, StudioValidationMember, StudioValidationMembers, StudioValidationMembersListed,
    StudioValidationMembersRefused, StudioValidationMembersRequest,
)
from feedbax.contracts.task_document import StoredTaskDocument
from feedbax.contracts.base import diagnostic_detail
from feedbax.contracts.task_structure import AddMember, SetSpan
from feedbax.tasks.structure import restructured_stored, shown_task
from feedbax.web.origin import StudioOrigin

STRUCTURE_ROUTE = "/structure"
MEMBERS_ROUTE = "/validation-members"
_HEALTH_ROUTE = "/health"
_SAMPLE = "point-mass-reaching/documents/delayed-reaches-task.json"


def draw_structure(body: StudioTrialStructureRequest) -> StudioTrialStructureDraw:
    """The task the authoring read shows once ``body.changes`` are stored, or the Problem that refuses them."""
    start = body.structure
    after = restructured_stored(body.changes, start.task, start.stored, start.spellings)
    if isinstance(after, tuple):
        return StudioTrialStructureDraw(StudioTrialStructureRefused(kind="refused", problems=list(after)))
    return StudioTrialStructureDraw(StudioTrialStructureDrawn(kind="drawn", task=shown_task(after, start.scoped)))


def validation_members(body: StudioValidationMembersRequest) -> StudioValidationMembers:
    """The members of a validation trial family in ``body.range``, in order, each with its index values bound in the
    values it gives."""
    try:
        positions = FamilyPositions(body.key, body.trial)
        first = min(body.range.first, positions.count)
        stop = positions.count if body.range.count is None else min(positions.count, first + body.range.count)
        members = []
        for ordinal in range(first, stop):
            member = positions.at(ordinal)
            members.append(StudioValidationMember.model_validate({
                "ordinal": ordinal, "label": member.value.label,
                **member.value.model_dump(mode="json", include={"variables", "epoch_steps"}),
            }))
    except FamilyProblem as error:
        return StudioValidationMembers(StudioValidationMembersRefused(
            kind="refused", reason=family_reason(str(error), error.coordinates),
        ))
    return StudioValidationMembers(StudioValidationMembersListed(kind="listed", count=positions.count, members=members))


def _answer(contract, answer):
    async def respond(request: Request) -> Response:
        try:
            body = contract.model_validate_json(await request.body())
        except ValidationError as error:
            return JSONResponse({"detail": diagnostic_detail(error)}, status_code=422)
        return Response(answer(body).model_dump_json(by_alias=True), media_type="application/json")
    return respond


async def _health(_: Request) -> Response:
    return PlainTextResponse("ready")


def warm() -> None:
    """Parse and draw a request for the shipped Delayed reaches task, so that a page's first draw does not pay for the
    parser's first use of each kind of value."""
    document = json.loads(files("feedbax.examples").joinpath(_SAMPLE).read_text())
    stored = StoredTaskDocument.model_validate(document["payload"])
    sample = StudioTrialStructureRequest(
        structure=StudioTrialTaskStructure(task=stored.lower(first=True), stored=stored),
        changes=[
            SetSpan(op="set_span", signal="goal", cell="hold-cue", first_epoch="hold", last_epoch="hold"),
            AddMember(op="add", member="variable", name="sample"),
        ],
    )
    draw_structure(StudioTrialStructureRequest.model_validate_json(sample.model_dump_json(by_alias=True)))


def create_rules_app(origins: frozenset[str]) -> ASGIApp:
    """The rules application, answering pages of ``origins`` across ports and refusing every other site."""
    app = Starlette(routes=[
        Route(STRUCTURE_ROUTE, _answer(StudioTrialStructureRequest, draw_structure), methods=["POST"]),
        Route(MEMBERS_ROUTE, _answer(StudioValidationMembersRequest, validation_members), methods=["POST"]),
        Route(_HEALTH_ROUTE, _health, methods=["GET"]),
    ])
    cors = CORSMiddleware(app, allow_origins=sorted(origins), allow_methods=["POST"], allow_headers=["content-type"])
    return StudioOrigin(cors, origins=origins)


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    from feedbax.host.platform import end_with

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd", type=int, required=True, help="serve on this inherited listening socket")
    parser.add_argument("--owner", type=int, required=True, help="exit when this process exits")
    parser.add_argument("--origin", action="append", required=True, help="answer pages of this origin")
    args = parser.parse_args(argv)
    end_with(args.owner)
    warm()
    uvicorn.run(create_rules_app(frozenset(args.origin)), fd=args.fd, access_log=False, log_level="warning")


if __name__ == "__main__":
    main()
