"""Admit saved project runs."""

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

from feedbax._secure_fs import directory_operation
from feedbax.application.composition import load_application

from .project_commands import CommandOutput, add_home_argument, reached, run_project_command, studio_host


def configure_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "project_dir", nargs="?", type=Path, default=Path("."),
        help="Project declaration file or directory. Use . before selectors for the current project.",
    )
    parser.add_argument("runs", nargs="*", metavar="step[@row][:axis=value,...]")
    parser.add_argument("--start-trains", action="store_true", help="Confirm starting upstream Trains.")
    parser.add_argument(
        "--label", default=os.environ.get("FEEDBAX_ACTOR_LABEL"),
        help="Label the submission (default: FEEDBAX_ACTOR_LABEL).",
    )
    add_home_argument(parser)


def _enter_project_environment(root: Path, args: argparse.Namespace, output: CommandOutput) -> int | None:
    """Continue in the environment of the uv project around ``root``, replacing this process to get there.

    Returns the exit code of a refusal: an environment that cannot be made, or that holds another Feedbax.
    """
    import shutil

    from feedbax.host.python import python_argv
    from feedbax.host.source import host_source
    from feedbax.project_environment import (
        ENVIRONMENT_VARIABLE, EnvironmentFailure, StudioRuntime, environment_root, project_environment,
        running_environment,
    )

    folder = environment_root(root.resolve())
    if folder is None or running_environment() == folder:
        return None
    environment = project_environment(root, uv=shutil.which("uv"), feedbax=host_source())
    if isinstance(environment, EnvironmentFailure):
        declaration = str(environment.root / "pyproject.toml")
        output.error(f"environment_{environment.fault}", str(environment), path=declaration, address=declaration)
        return 2
    assert not isinstance(environment, StudioRuntime)
    argv = [
        "run", str(args.project_dir), *args.runs, *(("--label", args.label) if args.label is not None else ()),
        *(("--start-trains",) if args.start_trains else ()), *(("--json",) if args.json else ()),
        *(("--home", str(args.home)) if args.home is not None else ()),
    ]
    interpreter = str(environment.interpreter)
    os.execve(
        interpreter, python_argv(interpreter, "-m", "feedbax.cli", *argv),
        os.environ | {ENVIRONMENT_VARIABLE: str(environment.root)},
    )


def run_saved_project(args: argparse.Namespace, output: CommandOutput) -> int:
    from feedbax.contracts.jobs import StudioSubmissionActor
    from feedbax.contracts.project_io import ProjectReadError, locate_text_project, project_declaration_name
    from feedbax.planner.project_plan import PlannedAnalyzeRun, PlannedRun
    from feedbax.contracts.result_address import ResultAddress, row_names, selects
    from feedbax.host import HostError, require_matching_host
    from feedbax.jobs import JobConflict, JobService, TrainsUnconfirmed
    from feedbax.plugins.bootstrap import BootstrapError
    from feedbax.project_folder import ProjectFolder, ProjectFolderInvalid, ProjectFolderLocation
    from feedbax.web.services.project_plan import admit_run_selection, read_settled_project_plan

    try:
        root, declaration = locate_text_project(args.project_dir)
        if (refused := _enter_project_environment(root, args, output)) is not None:
            return refused
        location = ProjectFolderLocation.selected(root)
        registries = load_application().bundle
        folders = ProjectFolder(
            root.parent, operations=registries.operations, components=registries.components,
            functions=registries.expression_functions, python_tasks=registries.python_tasks,
            figure_templates=registries.figure_templates, training_methods=registries.training_methods,
            synthesis_methods=registries.synthesis_methods, local_folder=location,
        )
        reviewed = folders.read_plan(location.project_id, revision=None, declaration=declaration)
        plan = reviewed.plan
        keys = [row.key for row in plan.rows if isinstance(row, (PlannedAnalyzeRun, PlannedRun))]
        rows = {row.key: row for row in plan.rows}
        selected = dict.fromkeys(keys) if not args.runs else {}
        refused_steps: set[str] = set()
        for selector in args.runs:
            try:
                address = ResultAddress.parse(selector)
            except ValueError as error:
                output.error("unknown_run", str(error), path=selector, address=selector)
                return 2
            matches = [
                key for key in keys
                if address.card is None and key.step == address.name
                and (address.row is None or key.row == address.row)
                and selects(address.labels, row_names(rows[key].axis_keys, rows[key].coordinates))
            ]
            if not matches and address.card is None and any(
                problem.step == address.name for problem in plan.diagnostics
            ):
                refused_steps.add(address.name)
                continue
            if not matches:
                output.error(
                    "unknown_run", f"No runnable saved rows match {selector!r}.",
                    path=selector, address=selector,
                )
                return 2
            selected.update(dict.fromkeys(matches))
        named = {key.step for key in selected} | refused_steps
        problems = [
            problem for problem in plan.diagnostics
            if not args.runs or problem.step is None or problem.step in named
        ]
        for problem in problems:
            output.diagnostic(problem, declaration=project_declaration_name(reviewed.configuration.project))
        if not selected:
            return 2
        host = reached(studio_host(args.home, start=True))
        require_matching_host(host)
        jobs = JobService(host, registries)
        view = read_settled_project_plan(reviewed, jobs)
        confirmed = [row.key for row in reviewed.plan.runs if row.kind == "train"] if args.start_trains else []
        submission = admit_run_selection(
            view, tuple(selected), folders, jobs, token=uuid4().hex, start_trains=confirmed,
            rerun_targets=bool(args.runs), actor=StudioSubmissionActor(client="cli", label=args.label),
        )
    except TrainsUnconfirmed as error:
        output.error("trains_unconfirmed", f"{error}. Pass --start-trains to start them.", path="/runs", address="/runs")
        return 2
    except (BootstrapError, HostError, JobConflict, OSError, ProjectFolderInvalid, ProjectReadError) as error:
        output.failure(error, path=args.project_dir)
        return 2
    if output.json:
        output.response(submission)
        for item in submission.items:
            if item.disposition == "rejected":
                output.error(
                    "admission_rejected", item.reason or "Admission rejected.",
                    path="/runs", address=item.run_key,
                )
    else:
        output.write(f"Submission {submission.id}")
        for item in submission.items:
            detail = item.job_id or item.reason or ""
            output.write(f"{item.run_key} {item.disposition} {detail}".rstrip())
    return int(bool(problems) or any(item.disposition == "rejected" for item in submission.items))


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    with directory_operation():
        return run_project_command("run", args)


if __name__ == "__main__":
    raise SystemExit(main())
