"""Dispatch and output for the managed project commands."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Collection, Mapping, Sequence
import os
from contextlib import ExitStack
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
import sys
from typing import TYPE_CHECKING, TextIO

if TYPE_CHECKING:
    from pydantic import BaseModel
    from starlette.datastructures import State

    from feedbax.application.composition import BootstrapState
    from feedbax.contracts.project import Project
    from feedbax.contracts.project_resolution import ProjectDiagnostic
    from feedbax.project_folder import CapturedPlan, SettledProjectPlan
    from feedbax.contracts.refusal import Refusal, Refused, RunNamer
    from feedbax.planner.project_plan import ProjectPlan
    from feedbax.web.services.project_plan import ProjectPlanRead

EXIT_CODES = (
    "Exit codes:\n"
    "  0  Success.\n"
    "  1  Review drift or a selected run did not succeed.\n"
    "  2  Invalid project or command could not be carried out."
)


@dataclass(frozen=True)
class ProjectCommand:
    """A command that runs in a backend: this module configures its parser, so that a client parses its arguments
    without importing ``module``, whose ``execute`` takes the backend's state. The parser's ``project_dir`` chooses the
    project whose backend it is; a command that reads no project sets it to None, and runs in the home backend."""

    module: str
    summary: str
    configure: str
    execute: str = "run"
    intermixed: bool = False
    """Selectors and options may alternate on the command line."""


PROJECT_COMMANDS = {
    "check": ProjectCommand(
        "check", "Check and advise on authored project files, or verify the Store or one result closure.",
        configure="configure_check_parser",
    ),
    "plan": ProjectCommand(
        "project_plan", "Compile an authored text project for review.",
        configure="configure_plan_parser", execute="run_plan",
    ),
    "status": ProjectCommand(
        "project_plan", "Show saved project run and element states.",
        configure="configure_status_parser", execute="run_status",
    ),
    "run": ProjectCommand(
        "run", "Submit saved project rows for local admission and print their dispositions.",
        configure="configure_run_parser", execute="run_saved_project", intermixed=True,
    ),
    "resume": ProjectCommand(
        "resume", "Resume the latest attempt of saved Train rows and print the attempts it starts.",
        configure="configure_resume_parser", execute="resume_saved_project", intermixed=True,
    ),
    "stop": ProjectCommand(
        "stop", "Stop the live attempts of saved rows, saving a checkpoint first, or at once with --force.",
        configure="configure_stop_parser", execute="stop_saved_project", intermixed=True,
    ),
    "side-run": ProjectCommand(
        "side_run", "List, promote or dismiss the side runs of a project.",
        configure="configure_side_run_parser",
    ),
    "jobs": ProjectCommand(
        "jobs", "Dismiss a finished job, which lets go of the past results only it holds, or a failed machine opening.",
        configure="configure_jobs_parser",
    ),
    "result": ProjectCommand(
        "result", "Keep or stop keeping outputs, recompute Analyze and Evaluate results, list kept outputs marked not kept, or list the outputs of results.",
        configure="configure_result_parser",
    ),
    "analysis": ProjectCommand(
        "analysis", "Group operations of an Analyze step into a composite, ungroup one, or save one as a document.",
        configure="configure_analysis_parser",
    ),
    "compare": ProjectCommand(
        "compare", "Compare two outputs variable by variable and fail beyond a relative tolerance.",
        configure="configure_compare_parser",
    ),
    "describe": ProjectCommand(
        "describe", "Show authored schemas and registry declarations.",
        configure="configure_describe_parser",
    ),
    "help": ProjectCommand(
        "help", "List Studio help ids without help text or catalogue entries that name nothing, or apply help edited in Studio.",
        configure="configure_help_parser",
    ),
    "store": ProjectCommand(
        "store", "Inspect the project Store, retire results from it, or transfer a local receipt packet.",
        configure="configure_store_parser",
    ),
}


CLIENT_VARIABLES = ("FEEDBAX_ACTOR_LABEL",)
"""The environment variables of the client that a command run in the backend reads."""


def client_environment() -> dict[str, str]:
    return {name: os.environ[name] for name in CLIENT_VARIABLES if name in os.environ}


@dataclass(frozen=True)
class CommandBackend:
    """What a command run in a backend reads: the backend's state, and the client's working directory
    and environment."""

    state: State
    cwd: Path
    environment: Mapping[str, str]
    using: ExitStack = field(default_factory=ExitStack)
    """Ends with the command, and holds each project it opened as in use."""
    planned: Callable[[ProjectPlan], None] = lambda plan: None
    """Hears each plan the command reads, so that what it prints names runs as that plan does."""

    def read_project(
        self, project_dir: Path, selectors: Sequence[str] = (), *, variants: Collection[str] | None = None,
        status: Callable[[str], None] = lambda text: None,
    ) -> ProjectPlanRead:
        """The settled plan of the project at or above ``project_dir``, opened in this backend: of the steps
        ``selectors`` name, as a step or by an element it holds, in every variant that has them (in ``variants`` only,
        when given) and the steps they read, or of every step when there are none. A selector that does not parse
        names no step. ``status`` hears what the read waits for."""
        project = self.open_project(project_dir)
        revision, steps = self._asked_steps(project, selectors, variants, status)
        view = self.state.project_plan.read(project, revision=revision, steps=steps, exact=True, status=status)
        self.planned(view.settled.plan)
        return view

    def compile_steps(
        self, project_dir: Path, selectors: Sequence[str] = (), *, variants: Collection[str] | None = None,
        status: Callable[[str], None] = lambda text: None,
    ) -> SettledProjectPlan:
        """The compiled plan of the project at or above ``project_dir``, of the steps `read_project` would read: no
        saved result or job is read. The plan may hold other steps, already compiled."""
        project = self.open_project(project_dir)
        revision, steps = self._asked_steps(project, selectors, variants, status)
        settled = self.state.project_folders.read_plan(project, revision=revision, steps=steps)
        self.planned(settled.plan)
        return settled

    def captured_plan(
        self, project_dir: Path, *, status: Callable[[str], None] = lambda text: None,
    ) -> CapturedPlan:
        """The plan of every step of the project at or above ``project_dir``, with the source of each value."""
        project = self.open_project(project_dir)
        status("Compiling every step with the sources of its values")
        return self.state.project_folders.captured_plan(project)

    def _asked_steps(
        self, project: str, selectors: Sequence[str], variants: Collection[str] | None, status: Callable[[str], None],
    ) -> tuple[str, set[tuple[str, str]] | None]:
        """The saved revision, and the steps `read_project` reads of it: None for every step. ``status`` hears which."""
        from feedbax.jobs import counted, listed
        from feedbax.phases import mark

        before = self.state.project_folders.read_plan(project, revision=None, steps=())
        mark("open")
        authored_variants = {
            variant: authored for variant, authored in before.plan.variant_projects.items()
            if variants is None or variant in variants
        }
        if not selectors and variants is None:
            status(f"Compiling every step ({len({name for authored in authored_variants.values() for name in authored.steps})})")
            return before.revision, None
        steps = self._named_steps(authored_variants, selectors) if selectors else {
            (variant, name) for variant, authored in authored_variants.items() for name in authored.steps
        }
        if steps:
            asked = sorted({name for _, name in steps})
            read = len({name for at in steps for _, name in before.plan.closure(at)} - set(asked))
            reads = f" and the {counted(read, 'step')} {'it reads' if len(asked) == 1 else 'they read'}" if read else ""
            status(f"Compiling {listed(asked)}{reads}")
        return before.revision, steps

    def _named_steps(self, authored_variants: Mapping[str, Project], selectors: Sequence[str]) -> set[tuple[str, str]]:
        """The steps ``selectors`` name, as a step or by an element it holds, in every variant that has them. A selector
        that does not parse names no step."""
        from feedbax.contracts.result_address import AddressProblem, ResultAddress, project_holders

        steps = set()
        for selector in selectors:
            try:
                address = ResultAddress.parse(selector)
            except ValueError:
                continue
            for variant, authored in authored_variants.items():
                if not isinstance(found := project_holders(
                    authored, regions=self.state.project_folders.regions,
                ).resolve(address, authored.steps), AddressProblem):
                    steps.add((variant, found.card))
        return steps

    def open_project(self, project_dir: Path) -> str:
        """The id of the project at or above ``project_dir``, opened in this backend."""
        from feedbax.contracts.project_io import locate_text_project

        folders = self.state.project_folders
        root, declaration = locate_text_project(self.cwd / project_dir)
        location = folders.locations.folder(root)
        folders.open_native_selection(location, declaration=declaration, exact=True)
        self.using.enter_context(self.state.project_uses.held((location.project_id,)))
        return location.project_id


def file_unavailable(error: OSError, path: str | Path) -> Refused:
    """A command's read of its project that could not use a file, as the refusal it is."""
    from feedbax.contracts.refusal import Place, ProjectFileUnavailable, Refused
    from feedbax.persistence.trash import InTrash

    if isinstance(error, InTrash):
        return Refused(error.refusal())
    return Refused(ProjectFileUnavailable(at=Place(file=error.filename or str(path))))


def loaded_application(backend: CommandBackend) -> BootstrapState:
    """The packages this backend loaded, refused by name when one failed to import: a backend serves without such a
    package, and a command that reads the declarations must not answer as if it were absent."""
    from feedbax.contracts.refusal import PackagesUnloadable, Refused

    state = backend.state.bootstrap_state
    if state.failures:
        raise Refused(PackagesUnloadable(detail=str(state.failures[0].bootstrap_error())))
    return state


def answered(output: CommandOutput, command: Callable[[], int]) -> int:
    """``command``'s exit code, or 2 once what refused it is written; anything else it raises is a defect, raised."""
    from feedbax.contracts.refusal import Refused

    try:
        return command()
    except Refused as refused:
        return output.refused(*refused.refusals)
    except Exception as error:
        from feedbax.web.families import family_refused

        if (refused := family_refused(error)) is None:
            raise
        return output.refused(*refused.refusals)


class CommandOutput:
    def __init__(
        self, command: str, *, json: bool, stdout: TextIO | None = None, stderr: TextIO | None = None,
    ) -> None:
        self.command = command
        self.json = json
        self.stdout = stdout if stdout is not None else sys.stdout
        self.stderr = stderr if stderr is not None else sys.stderr
        self.namer: RunNamer | None = None
        """How a refusal's runs are named: as `feedbax status` names them in the plan the command last read."""

    def name_runs(self, namer: RunNamer) -> None:
        """Name each run a refusal names from now on by ``namer``."""
        self.namer = namer

    def write(self, line: str) -> None:
        if not self.json:
            print(line, file=self.stdout)

    def status(self, text: str) -> None:
        """Say what the command waits for now, on standard error, unless it writes JSON."""
        if not self.json:
            print(f"feedbax {self.command}: {text}", file=self.stderr, flush=True)

    def response(self, result: BaseModel, *, exclude_unset: bool = True) -> None:
        print(result.model_dump_json(by_alias=True, exclude_unset=exclude_unset), file=self.stdout)

    def refused(self, *refusals: Refusal) -> int:
        """Write why the command cannot be carried out, each refusal as its record with ``--json``, and return 2."""
        for refusal in refusals:
            print(
                refusal.model_dump_json() if self.json else f"feedbax {self.command}: {refusal.line(self.namer)}",
                file=self.stderr,
            )
        return 2

    def defect(self, ref: str) -> int:
        """Write that the command failed in its backend, its traceback in Studio's log under ``ref``, and
        return 1."""
        import json

        print(
            json.dumps({"defect": ref}) if self.json
            else f"feedbax {self.command}: the command failed in Studio's backend; Studio's log has {ref}.",
            file=self.stderr,
        )
        return 1

    def diagnostic(self, problem: ProjectDiagnostic, *, declaration: str) -> None:
        from feedbax.contracts.project_resolution import diagnostic_refusal

        self.row_problem(diagnostic_refusal(problem, declaration=declaration))

    def row_problem(self, problem: Refusal) -> None:
        """Write a Problem: its line, or its record with ``--json``."""
        print(problem.model_dump_json() if self.json else problem.line(self.namer), file=self.stderr)


def add_home_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--home", type=Path,
        help="Address the Studio of this home (default: the home FEEDBAX_HOME names, else the installed Studio).",
    )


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


def configure_selection(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "project_dir",
        nargs="?",
        type=Path,
        default=Path("."),
        help="Project declaration file or directory to search upward (default: current directory).",
    )
    parser.add_argument(
        "addresses", nargs="*", metavar="[card/]element[@row][:label=value,...]",
        help="Show only these results. Use . before addresses for the current project.",
    )
    parser.add_argument(
        "--variant", action="append", help="Show this variant. Repeat to select more."
    )


def configure_plan_parser(parser: argparse.ArgumentParser) -> None:
    configure_selection(parser)
    review = parser.add_mutually_exclusive_group()
    review.add_argument("--out", type=Path, metavar="FILE", help="Write a JSON review Plan.")
    review.add_argument(
        "--check",
        type=Path,
        metavar="FILE",
        help="Compare a saved Plan. Request drift exits 1.",
    )
    add_home_argument(parser)


def configure_status_parser(parser: argparse.ArgumentParser) -> None:
    configure_selection(parser)
    add_home_argument(parser)


def configure_describe_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "selector", nargs="?",
        help="Family, step kind or registry. Qualify with family:, step: or registry: as needed.",
    )
    parser.add_argument(
        "--project-dir", type=Path, default=Path("."),
        help="Project declaration file or directory whose backend's packages are described (default: search from "
        "current directory).",
    )
    add_home_argument(parser)


def configure_help_parser(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="help_command", required=True)

    def common(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--json", action="store_true", default=argparse.SUPPRESS, help="Write the result as a JSON array.",
        )
        add_home_argument(command)

    for name, summary in (
        ("missing", "Print each declared help id with no help, one per line."),
        ("stale", "Print each catalogue entry that names no loaded declaration, port or parameter; exit 1 if any."),
    ):
        command = commands.add_parser(name, help=summary, description=summary)
        command.add_argument("--package", help="Only this root package's catalogue, such as feedbax or rlrmp3.")
        command.add_argument(
            "--project-dir", type=Path, default=Path("."),
            help="Project declaration file or directory whose backend's packages are read (default: search from "
            "current directory).",
        )
        common(command)
    summary = (
        "Write the help edited in the addressed Studio into the catalogues of checkouts, and empty its pending edits. "
        "Only a Studio started for editing help (dev.sh) has any."
    )
    apply = commands.add_parser("apply", help=summary, description=summary)
    apply.add_argument("checkouts", type=Path, nargs="+", help="The checkouts whose catalogues take the edits.")
    apply.set_defaults(project_dir=None)
    common(apply)


def configure_run_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "project_dir", nargs="?", type=Path, default=Path("."),
        help="Project declaration file or directory. Use . before selectors for the current project.",
    )
    parser.add_argument("runs", nargs="*", metavar="step[@row][:axis=value,...]")
    parser.add_argument(
        "--start-long", action="store_true",
        help="Confirm starting every long run without a current result, including those no selector names: a Train, "
        "or a run whose last success took more than a minute.",
    )
    parser.add_argument(
        "--again", action="store_true",
        help="Run the selected rows again even if their results are current; the rows they read are reused.",
    )
    parser.add_argument(
        "--set", dest="changes", action="append", default=[], metavar="PATH=VALUE",
        help="Run the one selected row with this change as a side run, which the project does not record. VALUE is "
        "JSON, or else text.",
    )
    parser.add_argument("--note", help="Note the side run that --set launches.")
    add_until_argument(parser)
    parser.add_argument("--label", help="Label the submission (default: FEEDBAX_ACTOR_LABEL).")
    add_home_argument(parser)


def configure_side_run_parser(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="side_run_command", required=True)

    def project_argument(command: argparse.ArgumentParser) -> None:
        command.add_argument("--project-dir", type=Path, default=Path("."), help=_PROJECT_DIR_HELP)
        command.add_argument(
            "--json", action="store_true", default=argparse.SUPPRESS, help="Write the shared response contract as JSON.",
        )
        add_home_argument(command)

    listed = commands.add_parser("list", help="List the side runs, of one step when it is named.")
    listed.add_argument("step", nargs="?")
    project_argument(listed)
    for name, summary in (
        ("promote", "Make the side run a copy of the run it was launched from."),
        ("dismiss", "Remove the side run from the list; its result stays in the Store."),
    ):
        command = commands.add_parser(name, help=summary)
        command.add_argument("id", help="The side run's id or a prefix of it.")
        project_argument(command)


class _InProject(argparse.Action):
    """An argument that names something of one project, which is the one in the working directory unless
    ``--project-dir`` names another."""

    def __call__(self, parser, namespace, values, option_string=None) -> None:
        setattr(namespace, self.dest, values)
        if values is not None and namespace.project_dir is None:
            namespace.project_dir = Path(".")


def configure_jobs_parser(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="jobs_command", required=True)
    dismiss = commands.add_parser(
        "dismiss",
        help="Dismiss a finished job, or every finished job of the project, as Activity does, or a run whose machine "
        "opening failed.",
    )
    dismissed = dismiss.add_mutually_exclusive_group(required=True)
    dismissed.add_argument("id", nargs="?", action=_InProject, help="The job's id.")
    dismissed.add_argument(
        "--all", action="store_true",
        help="Dismiss every finished job not yet dismissed, of every project or of the one --project-dir names "
        "(Dismiss All Runs).",
    )
    dismissed.add_argument(
        "--run", action=_InProject, help="The run's name, as `feedbax run` takes it, whose machine opening failed.",
    )
    dismiss.add_argument("--project-dir", type=Path, default=None, help=_PROJECT_DIR_HELP)
    dismiss.add_argument(
        "--json", action="store_true", default=argparse.SUPPRESS, help="Write the shared response contract as JSON.",
    )
    add_home_argument(dismiss)


def configure_analysis_parser(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="analysis_command", required=True)
    for name, summary, element in (
        ("group", "Move operations of an Analyze step into one composite; no request changes.", "operations"),
        ("ungroup", "Replace a composite of an Analyze step by the operations it holds; no request changes.", "composite"),
        ("save-as", "Save an Analyze step's inline composite as a new Analysis document; no request changes.", "composite"),
    ):
        command = commands.add_parser(name, help=summary, description=summary)
        command.add_argument("step", help="The Analyze step.")
        command.add_argument(
            element, nargs="+" if name == "group" else None,
            help="The operations to group, each as a path of keys (first/align inside the composite first)."
            if name == "group" else "The composite, as a path of keys.",
        )
        if name != "ungroup":
            command.add_argument("--label", help="Title the composite (group) or the document (save-as).")
        command.add_argument("--project-dir", type=Path, default=Path("."), help=_PROJECT_DIR_HELP)
        command.add_argument(
            "--json", action="store_true", default=argparse.SUPPRESS, help="Write the shared response contract as JSON.",
        )
        add_home_argument(command)


def configure_result_parser(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="result_command", required=True)

    def common(command: argparse.ArgumentParser) -> None:
        command.add_argument("--project-dir", type=Path, default=Path("."), help=_PROJECT_DIR_HELP)
        command.add_argument(
            "--json", action="store_true", default=argparse.SUPPRESS, help="Write the shared response contract as JSON.",
        )
        add_home_argument(command)

    for name, summary in (
        (
            "keep",
            "Keep the outputs of these Analyze operations or Evaluate steps, or of a step's, in the Store, with those "
            "the Host holds.",
        ),
        (
            "stop-keeping",
            "Stop keeping the outputs of these Analyze operations or Evaluate steps, or of a step's, from their next "
            "run.",
        ),
        ("recompute", "Make again the outputs of these results that were not kept, and hold them for ten minutes."),
    ):
        command = commands.add_parser(name, help=summary)
        command.add_argument("addresses", nargs="+", metavar="[card/]element[@row][:label=value,...]")
        if name != "recompute":
            command.add_argument(
                "--output", metavar="NAME",
                help="One output of each addressed Evaluate step, by its name as `feedbax result outputs` lists it "
                "after the role, or the outputs under a name prefix ending in /.",
            )
        if name == "stop-keeping":
            command.add_argument(
                "--remove-kept", action="store_true",
                help="Also remove from the Store the kept outputs it marks, and record the removal.",
            )
        common(command)
    outputs = commands.add_parser(
        "outputs", help="List each output of these results with its size, whether it is kept, and the steps that read it.",
    )
    outputs.add_argument("addresses", nargs="+", metavar="[card/]element[@row][:label=value,...]")
    common(outputs)
    listed = commands.add_parser("list", help="List results.")
    listed.add_argument(
        "--marked-not-kept", action="store_true", required=True,
        help="Each output the Store keeps that is now marked not kept, with its result's request and its size.",
    )
    common(listed)


def _renaming(text: str) -> tuple[str, str]:
    old, separator, new = text.partition("=")
    if not separator or not old or not new:
        raise argparse.ArgumentTypeError(f"{text!r} is not of the form old=new")
    return old, new


def configure_compare_parser(parser: argparse.ArgumentParser) -> None:
    from feedbax.contracts.comparison import DEFAULT_TOLERANCE

    parser.add_argument(
        "outputs", nargs=2, metavar="[card/]element[@row][:label=value,...]#role/name",
        help="The two outputs, each a result's address and an output as `feedbax result outputs` lists it, joined by #.",
    )
    parser.add_argument(
        "--map", action="append", default=[], type=_renaming, metavar="OLD=NEW",
        help="The name in the first output of a dimension, variable or coordinate, and its name in the second.",
    )
    parser.add_argument(
        "--ignore", action="append", default=[], metavar="NAME",
        help="Leave out a variable or coordinate, by its name in either output.",
    )
    parser.add_argument(
        "--tolerance", type=float, default=DEFAULT_TOLERANCE,
        help="The largest relative difference, to the largest absolute value of either output, that agrees "
        "(default: %(default)g).",
    )
    parser.add_argument("--project-dir", type=Path, default=Path("."), help=_PROJECT_DIR_HELP)
    add_home_argument(parser)


def configure_resume_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "project_dir", nargs="?", type=Path, default=Path("."),
        help="Project declaration file or directory. Use . before selectors for the current project.",
    )
    parser.add_argument("runs", nargs="+", metavar="step[@row][:axis=value,...]")
    add_until_argument(parser)
    parser.add_argument("--label", help="Label the attempts (default: FEEDBAX_ACTOR_LABEL).")
    add_home_argument(parser)


def configure_stop_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "project_dir", nargs="?", type=Path, default=Path("."),
        help="Project declaration file or directory. Use . before selectors for the current project.",
    )
    parser.add_argument("runs", nargs="+", metavar="step[@row][:axis=value,...]")
    parser.add_argument(
        "--force", action="store_true", help="Stop at once, without saving a checkpoint (default: save one first).",
    )
    add_home_argument(parser)


def _update(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("an update is a positive whole number")
    return value


def add_until_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--until", type=_update, metavar="N",
        help="Stop each Train at update N with a checkpoint, as Stop (checkpoint) does; resume it to go on.",
    )


_PROJECT_DIR_HELP = "Project declaration file or directory (default: search from current directory)."


def configure_check_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "project_dir", nargs="?", type=Path, default=Path("."),
        help="Project declaration file or directory to search upward (default: current directory).",
    )
    add_home_argument(parser)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--store", action="store_true",
        help="Also verify every object in the Store, every closure its references reach, and every tensor.",
    )
    action.add_argument("--attempt", help="Verify only this committed result and its bound inputs.")
    action.add_argument("--fix-declaration", action="store_true", help="Re-save the project declaration in canonical form.")
    parser.description = (
        "Check the project's files and advise on them, and report damage already recorded in its Store. "
        "Store objects are read only with --store or --attempt."
    )
    parser.epilog = (
        "Exit codes:\n"
        "  0  Success. The requested scope checked.\n"
        "  1  Damaged objects: recorded in the Store, or found by --store or --attempt.\n"
        "  2  Invalid project, selection, or incomplete check scope."
    )


def configure_store_parser(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="store_command", required=True)

    def project_argument(command: argparse.ArgumentParser, *, option: bool = False) -> None:
        if option:
            command.add_argument("--project-dir", type=Path, default=Path("."), help=_PROJECT_DIR_HELP)
        else:
            command.add_argument("project_dir", nargs="?", type=Path, default=Path("."), help=_PROJECT_DIR_HELP)
        add_home_argument(command)

    def json_argument(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--json", action="store_true", default=argparse.SUPPRESS,
            help="List every path with its size and kind, as JSON.",
        )

    gc = commands.add_parser(
        "gc",
        help=(
            "Show the collection plan: past results due, those not yet due, unreferenced objects, crash leftovers and "
            "the removals the trash has held for its period. What a plan removes goes to the trash and frees nothing "
            "until the trash is deleted: by --apply of a plan made once the project's Keep Removed period has passed, "
            "or at once by --empty."
        ),
    )
    gc.add_argument(
        "--keep", metavar="DAYS", help="Keep past results this many days (or none) instead of the project's setting.",
    )
    gc.add_argument(
        "--apply", metavar="PLAN_ID",
        help=(
            "Move what the plan with this id lists and is still removable to the trash, which holds it for the "
            "project's Keep Removed period (none deletes it at once), and delete the earlier removals it lists. "
            "Nothing else is removed: what it lists and leaves is printed with why, and what became removable since "
            "waits for a new plan. A plan can be applied for seven days, at the --keep it was made with, until an "
            "apply removes something on it. Only deleting frees space."
        ),
    )
    gc.add_argument(
        "--empty", action="store_true", help="Delete everything the trash holds now, whatever its age, freeing its space.",
    )
    json_argument(gc)
    project_argument(gc)

    restore = commands.add_parser(
        "restore", help="Put back what a removal took out of the Store, while the trash holds it.",
    )
    restore.add_argument(
        "record", metavar="ID", nargs="?",
        help="The removal's retirement record id or its prefix; the newest removal the trash holds when omitted.",
    )
    json_argument(restore)
    project_argument(restore, option=True)

    retire = commands.add_parser(
        "retire",
        help=(
            "Remove chosen attempts and what only they reach from the Store, into the trash; without --apply, show "
            "the plan. What it removes frees nothing until the trash is deleted: by gc --apply of a plan made once the "
            "project's Keep Removed period has passed, or at once by gc --empty."
        ),
    )
    retire.add_argument("--attempt", action="append", default=[], metavar="ID", help="Retire this attempt.")
    retire.add_argument(
        "--request", action="append", default=[], metavar="ID", help="Retire every attempt of this request.",
    )
    retire.add_argument(
        "--host-db", type=Path, metavar="PATH", help="Retire the jobs this Host database ran against the Store.",
    )
    retire.add_argument("--since", metavar="TIME", help="With --host-db, jobs queued at or after this ISO time.")
    retire.add_argument("--until", metavar="TIME", help="With --host-db, jobs queued at or before this ISO time.")
    retire.add_argument(
        "--not-kept", nargs="?", const="", metavar="ADDRESS",
        help="Release each kept output now marked not kept, or those of ADDRESS.",
    )
    retire.add_argument("--apply", metavar="PLAN_ID", help="Remove what the plan with this id lists.")
    retire.add_argument("--reason", help="Why the results are retired; required with --apply.")
    json_argument(retire)
    project_argument(retire)

    retired = commands.add_parser("retired", help="List the Store's retirements, or show one.")
    retired.add_argument("record", nargs="?", metavar="ID", help="A retirement record id or its prefix.")
    json_argument(retired)
    project_argument(retired, option=True)

    export = commands.add_parser("export", help="Export an exact committed receipt to a same-volume packet.")
    export.add_argument("attempt", metavar="ATTEMPT", help="Committed receipt attempt ID.")
    export.add_argument("--dest", dest="packet_dir", type=Path, required=True, help="Destination packet directory.")
    export.add_argument(
        "--product", metavar="ROLE", help="Select a product role (add --member for multi-member roles).",
    )
    export.add_argument("--member", metavar="NAME", help="Select a named member of that role.")
    export.add_argument(
        "--include-ancestry", action="store_true", help="Include exact bound inputs transitively.",
    )
    project_argument(export, option=True)
    receive = commands.add_parser("import", help="Import a local receipt packet into a project Store.")
    receive.add_argument("packet_dir", type=Path, metavar="PACKET", help="Source packet directory.")
    receive.add_argument("--name", required=True, help="Destination ref name under packets/.")
    project_argument(receive, option=True)


def _configure(parser: argparse.ArgumentParser, command: ProjectCommand) -> None:
    parser.add_argument("--json", action="store_true", help="Write the shared response contract as JSON.")
    globals()[command.configure](parser)


def register_engine_commands(subparsers) -> None:
    for name, command in PROJECT_COMMANDS.items():
        parser = subparsers.add_parser(
            name, prog=f"feedbax {name}", help=command.summary,
            allow_abbrev=False, epilog=EXIT_CODES,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        _configure(parser, command)


def _parse(
    name: str, argv: Sequence[str], *, stdout: TextIO | None = None, stderr: TextIO | None = None,
) -> argparse.Namespace | int:
    """``argv``'s arguments to the command ``name``, or 2 after reporting a usage error."""
    command = PROJECT_COMMANDS[name]
    parser = ProjectArgumentParser(
        prog=f"feedbax {name}", description=command.summary,
        exit_on_error=False, allow_abbrev=False, epilog=EXIT_CODES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _configure(parser, command)
    parse = parser.parse_known_intermixed_args if command.intermixed else parser.parse_known_args
    try:
        args, extras = parse(argv)
    except (argparse.ArgumentError, UsageError) as error:
        address = getattr(error, "argument_name", None) or name
        return _usage_error(parser, argv, str(error), address, stderr=stderr)
    if extras:
        return _usage_error(
            parser, argv, f"unrecognized arguments: {' '.join(extras)}", extras[0], stderr=stderr,
        )
    return args


def invoke(name: str, argv: Sequence[str]) -> int:
    """Run the command ``name`` from this process, as a client of the backend it runs in."""
    args = _parse(name, argv)
    if isinstance(args, int):
        return args
    from feedbax.bin.client import forward

    return forward(name, argv, home=args.home, project=args.project_dir, json=args.json)


def run_project_command(
    state: State, argv: Sequence[str], *, cwd: Path, environment: Mapping[str, str], stdout: TextIO, stderr: TextIO,
) -> int:
    """Run a client's command line ``argv`` in the backend whose state is ``state``, writing to the given streams.

    ``environment`` holds the client's values of `CLIENT_VARIABLES`."""
    name = argv[0] if argv else ""
    command = PROJECT_COMMANDS.get(name)
    if command is None:
        from feedbax.contracts.refusal import UnknownCommand

        output = CommandOutput(name, json=wants_json(argv), stdout=stdout, stderr=stderr)
        return output.refused(UnknownCommand(command=name))
    args = _parse(name, argv[1:], stdout=stdout, stderr=stderr)
    if isinstance(args, int):
        return args
    import shlex

    from feedbax import phases
    from feedbax.bin.project_plan import run_namer
    from feedbax.planner.compile_session import answering

    output = CommandOutput(name, json=args.json, stdout=stdout, stderr=stderr)
    with answering(), phases.logged(f"Command {shlex.join(argv)}", last="answer"):
        execute = getattr(import_module(f"feedbax.bin.{command.module}"), command.execute)
        with ExitStack() as using:
            return answered(output, lambda: execute(
                args, output, CommandBackend(
                    state, cwd, environment, using, planned=lambda plan: output.name_runs(run_namer(plan)),
                ),
            ))


def _usage_error(
    parser: ProjectArgumentParser, argv: Sequence[str], detail: str, address: str, *, stderr: TextIO | None,
) -> int:
    from feedbax.contracts.refusal import InvalidArguments, Place

    output = CommandOutput(parser.prog.removeprefix("feedbax "), json=wants_json(argv), stderr=stderr)
    if not output.json:
        parser.print_usage(output.stderr)
    return output.refused(InvalidArguments(detail=detail, at=Place(path=address)))
