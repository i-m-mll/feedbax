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


def run_saved_project(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from feedbax.contracts.jobs import StudioSubmissionActor
    from feedbax.contracts.project_io import ProjectReadError, project_declaration_name
    from feedbax.host import HostError
    from feedbax.jobs import JobConflict, TrainsUnconfirmed
    from feedbax.project_folder import ProjectFolderInvalid
    from feedbax.web.services.project_plan import admit_run_selection

    try:
        view = backend.read_project(args.project_dir)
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
        confirmed = [row.key for row in plan.runs if row.kind == "train"] if args.start_trains else []
        submission = admit_run_selection(
            view, tuple(selected), backend.state.project_folders, backend.state.job_service, token=uuid4().hex,
            start_trains=confirmed, rerun_targets=bool(args.runs), until=args.until,
            actor=StudioSubmissionActor(
                client="cli", label=args.label if args.label is not None else backend.environment.get("FEEDBAX_ACTOR_LABEL"),
            ),
        )
    except TrainsUnconfirmed as error:
        output.error("trains_unconfirmed", f"{error}. Pass --start-trains to start them.", path="/runs", address="/runs")
        return 2
    except (HostError, JobConflict, OSError, ProjectFolderInvalid, ProjectReadError) as error:
        output.failure(error, path=args.project_dir)
        return 2
    backend.state.job_activity.advance()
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
    return invoke("run", list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    raise SystemExit(main())
