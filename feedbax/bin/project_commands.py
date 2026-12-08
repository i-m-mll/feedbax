"""Dispatch and output for the managed project commands."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pydantic import BaseModel

    from feedbax.host import HostClient

    from feedbax.contracts.jobs import StudioProjectWindowMapProblem
    from feedbax.contracts.model_address import ModelAddress
    from feedbax.contracts.project_resolution import ProjectDiagnostic

EXIT_CODES = (
    "Exit codes:\n"
    "  0  Success.\n"
    "  1  Review drift or a selected run did not succeed.\n"
    "  2  Invalid project or command could not be carried out."
)


@dataclass(frozen=True)
class ProjectCommand:
    module: str
    summary: str
    configure: str = "configure_parser"
    execute: str = "run"
    delegated: bool = False


PROJECT_COMMANDS = {
    "check": ProjectCommand("check", "Verify the Store and check authored project files or one result closure."),
    "plan": ProjectCommand("project_plan", "Compile an authored text project for review."),
    "status": ProjectCommand(
        "project_plan", "Show saved project run and element states.",
        configure="configure_status_parser", execute="run_status",
    ),
    "run": ProjectCommand(
        "run", "Submit saved project rows for local admission and print their dispositions.",
        execute="run_saved_project", delegated=True,
    ),
    "describe": ProjectCommand("describe", "Show authored schemas and registry declarations."),
    "store": ProjectCommand("store", "Inspect the project Store or transfer a local receipt packet."),
    "accept": ProjectCommand(
        "accept", "Accept selected saved results whose code changed, through the running Studio's project backend.",
    ),
}


class CommandOutput:
    def __init__(self, command: str, *, json: bool) -> None:
        self.command = command
        self.json = json

    def write(self, line: str) -> None:
        if not self.json:
            print(line)

    def response(self, result: BaseModel, *, exclude_unset: bool = True) -> None:
        print(result.model_dump_json(by_alias=True, exclude_unset=exclude_unset))

    def error(self, code: str, detail: str, *, path: str, address: str, text: str | None = None) -> None:
        if self.json:
            from feedbax.contracts.jobs import StudioProjectWindowMapProblem

            problem = StudioProjectWindowMapProblem(
                code=code, path=path, address=address, detail=detail,
                variant=None, step=None, row=None, place=None,
            )
            print(problem.model_dump_json(exclude_unset=True), file=sys.stderr)
        else:
            print(text or f"feedbax {self.command}: {detail}", file=sys.stderr)

    def failure(
        self, error: Exception, *, path: str | Path, detail: str | None = None,
    ) -> None:
        from feedbax.contracts.project_io import ProjectReadError

        source = error if isinstance(error, ProjectReadError) else error.__cause__
        if isinstance(source, ProjectReadError):
            path = source.source
            code = "invalid_project_input"
        elif isinstance(error, OSError):
            path = error.filename or path
            code = "io_error"
        else:
            code = getattr(error, "code", "command_failed")
        address = getattr(error, "plugin_id", None) or str(path)
        self.error(code, detail or str(error), path=str(path), address=address)

    def diagnostic(self, problem: ProjectDiagnostic, *, declaration: str) -> None:
        from feedbax.contracts.jobs import StudioProjectWindowMapProblem

        projected = StudioProjectWindowMapProblem.from_diagnostic(problem, declaration=declaration)
        self._problem(projected, problem.document, problem.model_address)

    def row_problem(self, problem: StudioProjectWindowMapProblem, *, run: str) -> None:
        """Write a Problem that keeps a row from running, with the address of its run."""
        place = problem.place
        self._problem(problem, getattr(place, "document", None), getattr(place, "member", None), run=run)

    def _problem(
        self, problem: StudioProjectWindowMapProblem, document: str | None, member: ModelAddress | None,
        *, run: str | None = None,
    ) -> None:
        if self.json:
            print(problem.model_dump_json(exclude_unset=True), file=sys.stderr)
            return
        layer = f" ({problem.layer})" if problem.layer else ""
        stored_path = f":{problem.authored_path}" if problem.authored_path else ""
        document_path = f":{problem.document_path}" if problem.document_path else ""
        held = f" [documents/{document}.json{document_path}]" if document else ""
        address = f" model={member.to_text()}" if member else ""
        on = f" run={run}" if run else ""
        print(
            f"{problem.address}{stored_path}{layer}{held} {problem.path}{address}{on} [{problem.code}]: {problem.detail}",
            file=sys.stderr,
        )


def add_home_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--home", type=Path,
        help="Address the Studio of this home (default: the home FEEDBAX_HOST_ROOT names, else the installed Studio).",
    )


def studio_host(home: Path | None, *, start: bool) -> HostClient:
    """A client of the Host the command addresses; it may start that Host only when ``start`` and the home is not
    the installed Studio's, whose service alone starts its Host."""
    from feedbax.desktop.release import addressed_host
    from feedbax.host import HostClient

    addressed = addressed_host(home)
    return HostClient(addressed.root, interpreter=Path(sys.executable) if start and not addressed.installed else None)


def not_running(host: HostClient) -> str:
    return f"Studio is not running at {host.root}; --home names another home."


def reached(host: HostClient) -> HostClient:
    """``host``, once its Host answers, starting it if the client may."""
    from feedbax.host import HostError

    try:
        host.ping()
    except HostError as error:
        if error.code == "disconnected":
            raise HostError("studio_not_running", not_running(host)) from error
        raise
    return host


class UsageError(ValueError):
    pass


class ProjectArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise UsageError(message)


def wants_json(argv: Sequence[str]) -> bool:
    for argument in argv:
        if argument == "--":
            return False
        if argument == "--json":
            return True
    return False


def _configure(parser: argparse.ArgumentParser, command: ProjectCommand):
    module = import_module(f"feedbax.bin.{command.module}")
    parser.add_argument("--json", action="store_true", help="Write the shared response contract as JSON.")
    getattr(module, command.configure)(parser)
    return getattr(module, command.execute)


def register_engine_commands(subparsers) -> None:
    for name, command in PROJECT_COMMANDS.items():
        if not command.delegated:
            parser = subparsers.add_parser(
                name, prog=f"feedbax {name}", help=command.summary,
                allow_abbrev=False, epilog=EXIT_CODES,
                formatter_class=argparse.RawDescriptionHelpFormatter,
            )
            _configure(parser, command)


def run_project_command(name: str, argv: Sequence[str]) -> int:
    command = PROJECT_COMMANDS[name]
    parser = ProjectArgumentParser(
        prog=f"feedbax {name}", description=command.summary,
        exit_on_error=False, allow_abbrev=False, epilog=EXIT_CODES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    execute = _configure(parser, command)
    parse = parser.parse_known_intermixed_args if command.delegated else parser.parse_known_args
    try:
        args, extras = parse(argv)
    except (argparse.ArgumentError, UsageError) as error:
        address = getattr(error, "argument_name", None) or name
        return _usage_error(parser, argv, str(error), address)
    if extras:
        return _usage_error(parser, argv, f"unrecognized arguments: {' '.join(extras)}", extras[0])
    return execute(args, CommandOutput(name, json=args.json))


def _usage_error(
    parser: ProjectArgumentParser, argv: Sequence[str], detail: str, address: str,
) -> int:
    output = CommandOutput(parser.prog.removeprefix("feedbax "), json=wants_json(argv))
    if not output.json:
        parser.print_usage(sys.stderr)
    output.error(
        "invalid_arguments", detail, path=address, address=address,
        text=f"{parser.prog}: error: {detail}",
    )
    return 2
