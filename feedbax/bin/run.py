"""Admit saved project runs, in the project's backend."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from uuid import uuid4

from .project_commands import CommandBackend, CommandOutput, invoke


def select_runs(plan, selectors: Sequence[str], output: CommandOutput) -> tuple[list, set[str]] | int:
    """The runnable rows ``selectors`` name, every one when there are none, and the steps named whose rows have
    Problems; or 2 after reporting a selector that names nothing."""
    from feedbax.contracts.result_address import ResultAddress, row_names, selects
    from feedbax.planner.project_plan import PlannedAnalyzeRun, PlannedRun

    keys = [row.key for row in plan.rows if isinstance(row, (PlannedAnalyzeRun, PlannedRun))]
    rows = {row.key: row for row in plan.rows}
    selected = dict.fromkeys(keys) if not selectors else {}
    refused_steps: set[str] = set()
    for selector in selectors:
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
    return list(selected), refused_steps


def stated_change(text: str) -> tuple[str, object]:
    """``PATH=VALUE`` as a path and its value: the first ``=`` outside a Model address ends the path, and a value that
    is not JSON is text."""
    import json

    depth = 0
    for index, character in enumerate(text):
        depth += {"{": 1, "}": -1}.get(character, 0)
        if character == "=" and depth == 0 and index:
            path, value = text[:index], text[index + 1:]
            try:
                return path, json.loads(value)
            except ValueError:
                return path, value
    raise ValueError(f"{text!r} is not PATH=VALUE")


def _submitted(submission, output: CommandOutput) -> None:
    output.write(f"Submission {submission.id}")
    for item in submission.items:
        detail = item.job_id or item.reason or ""
        output.write(f"{item.run_key} {item.disposition} {detail}".rstrip())


def _rejections(submission, output: CommandOutput) -> None:
    for item in submission.items:
        if item.disposition == "rejected":
            output.error(
                "admission_rejected", item.reason or "Admission rejected.", path="/runs", address=item.run_key,
            )


def launch_side_run(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from pydantic import TypeAdapter, ValidationError

    from feedbax.contracts.jobs import StudioSubmissionActor
    from feedbax.contracts.project_io import ProjectReadError
    from feedbax.contracts.side_run import SideRunPatches, StudioSideRunLaunched
    from feedbax.host import HostError
    from feedbax.jobs import JobConflict, RunsUnconfirmed
    from feedbax.project_folder import ProjectFolderInvalid
    from feedbax.web.services.side_runs import SideRunRefused

    if len(args.runs) != 1:
        output.error(
            "ambiguous_run", "--set changes one row; changes over several rows are a sweep.", path="/runs", address="/runs",
        )
        return 2
    try:
        patches = TypeAdapter(SideRunPatches).validate_python({
            path: {"value": value} for path, value in map(stated_change, args.changes)
        })
    except (ValueError, ValidationError) as error:
        output.error("side_run_path", str(error), path="--set", address="--set")
        return 2
    folders = backend.state.project_folders
    try:
        project = backend.open_project(args.project_dir)
        # A side run is of the default variant's row; the plan may also hold the step's rows in other variants.
        variant = folders.read_plan(project, revision=None, steps=()).plan.variants[0]
        step = args.runs[0].partition("@")[0].partition(":")[0].rpartition("/")[2]
        plan = folders.read_plan(project, revision=None, steps={(variant, step)}).plan
        chosen = select_runs(plan, args.runs, output)
        if isinstance(chosen, int):
            return chosen
        selected = [key for key in chosen[0] if key.variant == variant]
        if len(selected) != 1:
            output.error(
                "ambiguous_run", f"{args.runs[0]} selects {len(selected)} runs; --set changes one row.",
                path=args.runs[0], address=args.runs[0],
            )
            return 2
        key, = selected
        confirmed = [row.key for row in plan.runs] if args.start_long else []
        record, submission = backend.state.side_runs.launch(
            project, key, patches, note=args.note, token=uuid4().hex, until=args.until, confirmed=confirmed,
            actor=StudioSubmissionActor(
                client="cli", label=args.label if args.label is not None else backend.environment.get("FEEDBAX_ACTOR_LABEL"),
            ),
        )
    except SideRunRefused as error:
        output.error(error.code, error.detail, path=error.path, address=error.path)
        return 2
    except RunsUnconfirmed as error:
        output.error("runs_unconfirmed", f"{error}. Pass --start-long to start them.", path="/runs", address="/runs")
        return 2
    except (HostError, JobConflict, OSError, ProjectFolderInvalid, ProjectReadError) as error:
        output.failure(error, path=args.project_dir)
        return 2
    backend.state.job_activity.advance()
    if output.json:
        output.response(StudioSideRunLaunched(id=record.id, record=record, submission=submission))
        _rejections(submission, output)
    else:
        _submitted(submission, output)
        output.write(f"side run {record.id[:12]}")
    return int(any(item.disposition == "rejected" for item in submission.items))


def run_saved_project(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    if args.note is not None and not args.changes:
        output.error("note_without_set", "--note notes a side run, which --set launches.", path="--note", address="--note")
        return 2
    if args.again and not args.runs:
        output.error("again_without_runs", "--again runs the selected rows again; select them.", path="--again", address="--again")
        return 2
    if args.changes:
        return launch_side_run(args, output, backend)
    from feedbax.contracts.jobs import StudioSubmissionActor
    from feedbax.contracts.project_io import ProjectReadError, project_declaration_name
    from feedbax.host import HostError
    from feedbax.jobs import JobConflict, RunsUnconfirmed
    from feedbax.project_folder import ProjectFolderInvalid
    from feedbax.web.services.project_plan import admit_run_selection

    try:
        view = backend.read_project(args.project_dir, args.runs, status=output.status)
        plan = view.settled.plan
        chosen = select_runs(plan, args.runs, output)
        if isinstance(chosen, int):
            return chosen
        selected, refused_steps = chosen
        named = {key.step for key in selected} | refused_steps
        problems = [
            problem for problem in plan.diagnostics
            if not args.runs or problem.step is None or problem.step in named
        ]
        for problem in problems:
            output.diagnostic(problem, declaration=project_declaration_name(view.settled.configuration.project))
        if not selected:
            return 2
        confirmed = [row.key for row in plan.runs] if args.start_long else []
        submission = admit_run_selection(
            view, tuple(selected), backend.state.project_folders, backend.state.job_service, token=uuid4().hex,
            named=selected if args.runs else (), confirmed=confirmed, again=selected if args.again else (), until=args.until,
            actor=StudioSubmissionActor(
                client="cli", label=args.label if args.label is not None else backend.environment.get("FEEDBAX_ACTOR_LABEL"),
            ),
            status=output.status,
        )
    except RunsUnconfirmed as error:
        output.error("runs_unconfirmed", f"{error}. Pass --start-long to start them.", path="/runs", address="/runs")
        return 2
    except (HostError, JobConflict, OSError, ProjectFolderInvalid, ProjectReadError) as error:
        output.failure(error, path=args.project_dir)
        return 2
    backend.state.job_activity.advance()
    if output.json:
        output.response(submission)
        _rejections(submission, output)
    else:
        _submitted(submission, output)
    return int(bool(problems) or any(item.disposition == "rejected" for item in submission.items))


def main(argv: Sequence[str] | None = None) -> int:
    return invoke("run", list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    raise SystemExit(main())
