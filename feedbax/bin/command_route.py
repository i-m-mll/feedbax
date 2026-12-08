"""The command route: a client's ``feedbax`` command line, run in this backend on the state it holds.

The backend entries register it, since the commands sit above the web application.
"""

from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING

from feedbax.bin.client import COMMAND_ROUTE
from feedbax.bin.project_commands import run_project_command
from feedbax.contracts.base import StrictModel

if TYPE_CHECKING:
    from fastapi import FastAPI


class CommandRequest(StrictModel):
    argv: list[str]
    """The command's name, then its arguments, as the client was given them."""
    cwd: Path
    """The client's working directory, against which relative paths in ``argv`` resolve."""
    environment: dict[str, str] = {}
    """The client's values of the variables a command reads (`CLIENT_VARIABLES`)."""


class CommandResult(StrictModel):
    stdout: str
    stderr: str
    exit_code: int


def register_command_route(app: "FastAPI") -> None:
    from fastapi import HTTPException, Request

    @app.post(COMMAND_ROUTE, response_model=CommandResult)
    def run_command(body: CommandRequest, request: Request) -> CommandResult:
        if not body.cwd.is_absolute():
            raise HTTPException(422, "The working directory must be absolute.")
        stdout, stderr = StringIO(), StringIO()
        code = run_project_command(
            request.app.state, body.argv, cwd=body.cwd, environment=body.environment, stdout=stdout, stderr=stderr,
        )
        return CommandResult(stdout=stdout.getvalue(), stderr=stderr.getvalue(), exit_code=code)
