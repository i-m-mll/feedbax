"""Admit saved project runs, in the project's backend."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from uuid import uuid4

from .project_commands import CommandBackend, CommandOutput, file_unavailable


def select_runs(plan, selectors: Sequence[str]) -> tuple[list, set[str]]:
    """The runnable rows ``selectors`` name, every one when there are none, and the steps named whose rows have
    Problems; refused when a selector names nothing."""
    from feedbax.contracts.refusal import Place, Refused, UnknownRun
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
            raise Refused(UnknownRun(detail=str(error), at=Place(path=selector))) from error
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
            raise Refused(UnknownRun(detail=f"No runnable saved rows match {selector!r}.", at=Place(path=selector)))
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
    from feedbax.contracts.refusal import Refusal

    output.write(f"Submission {submission.id}")
    for item in submission.items:
        detail = item.job_id or (item.reason.line(output.namer) if isinstance(item.reason, Refusal) else item.reason) or ""
        output.write(f"{item.run_key} {item.disposition} {detail}".rstrip())


def _rejections(submission, output: CommandOutput) -> None:
    from feedbax.contracts.refusal import AdmissionRejected, Place, Refusal

    rejected = [
        item.reason if isinstance(item.reason, Refusal)
        else AdmissionRejected(run=item.run_key, detail=item.reason or "Admission rejected.", at=Place(path="/runs"))
        for item in submission.items if item.disposition == "rejected"
    ]
    if rejected:
        output.refused(*dict.fromkeys(rejected))


def _unconfirmed(refused, output: CommandOutput) -> int:
    """A Run refused for long runs nobody confirmed, with the flag that starts them; any other refusal, raised."""
    from feedbax.contracts.refusal import RunsUnconfirmed

    if not any(isinstance(refusal, RunsUnconfirmed) for refusal in refused.refusals):
        raise refused
    code = output.refused(*refused.refusals)
    if not output.json:
        print("Pass --start-long to start them.", file=output.stderr)
    return code


def launch_side_run(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from pydantic import TypeAdapter, ValidationError

    from feedbax.contracts.jobs import StudioSubmissionActor
    from feedbax.contracts.refusal import AmbiguousRun, Place, Refused, SideRunPath
    from feedbax.contracts.side_run import SideRunPatches, StudioSideRunLaunched

    if len(args.runs) != 1:
        raise Refused(AmbiguousRun(
            detail="--set changes one row; changes over several rows are a sweep.", at=Place(path="/runs"),
        ))
    try:
        patches = TypeAdapter(SideRunPatches).validate_python({
            path: {"value": value} for path, value in map(stated_change, args.changes)
        })
    except (ValueError, ValidationError) as error:
        raise Refused(SideRunPath(detail=str(error), at=Place(path="--set"))) from error
    folders = backend.state.project_folders
    try:
        project = backend.open_project(args.project_dir)
        # A side run is of the default variant's row; the plan may also hold the step's rows in other variants.
        variant = folders.read_plan(project, revision=None, steps=()).plan.variants[0]
        step = args.runs[0].partition("@")[0].partition(":")[0].rpartition("/")[2]
        plan = folders.read_plan(project, revision=None, steps={(variant, step)}).plan
        output.name_runs(plan)
        selected = [key for key in select_runs(plan, args.runs)[0] if key.variant == variant]
        if len(selected) != 1:
            raise Refused(AmbiguousRun(
                detail=f"{args.runs[0]} selects {len(selected)} runs; --set changes one row.", at=Place(path=args.runs[0]),
            ))
        key, = selected
        confirmed = [row.key for row in plan.runs] if args.start_long else []
        record, submission = backend.state.side_runs.launch(
            project, key, patches, note=args.note, token=uuid4().hex, until=args.until, confirmed=confirmed,
            actor=StudioSubmissionActor(
                client="cli", label=args.label if args.label is not None else backend.environment.get("FEEDBAX_ACTOR_LABEL"),
            ),
        )
    except Refused as refused:
        return _unconfirmed(refused, output)
    except OSError as error:
        raise file_unavailable(error, args.project_dir) from error
    backend.state.job_activity.advance()
    if output.json:
        output.response(StudioSideRunLaunched(id=record.id, record=record, submission=submission))
        _rejections(submission, output)
    else:
        _submitted(submission, output)
        output.write(f"side run {record.id[:12]}")
    return int(any(item.disposition == "rejected" for item in submission.items))


def run_saved_project(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from feedbax.contracts.refusal import AgainWithoutRuns, NoteWithoutSet, Place, Refused

    if args.note is not None and not args.changes:
        raise Refused(NoteWithoutSet(at=Place(path="--note")))
    if args.again and not args.runs:
        raise Refused(AgainWithoutRuns(at=Place(path="--again")))
    if args.changes:
        return launch_side_run(args, output, backend)
    from feedbax.contracts.jobs import StudioSubmissionActor
    from feedbax.contracts.project_io import project_declaration_name
    from feedbax.contracts.refusal import Refused
    from feedbax.web.services.project_plan import admit_run_selection

    try:
        view = backend.read_project(args.project_dir, args.runs, status=output.status)
        plan = view.settled.plan
        selected, refused_steps = select_runs(plan, args.runs)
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
            long_run=backend.state.long_run_threshold(), named=selected if args.runs else (), confirmed=confirmed,
            again=selected if args.again else (), until=args.until,
            actor=StudioSubmissionActor(
                client="cli", label=args.label if args.label is not None else backend.environment.get("FEEDBAX_ACTOR_LABEL"),
            ),
            status=output.status,
        )
    except Refused as refused:
        return _unconfirmed(refused, output)
    except OSError as error:
        raise file_unavailable(error, args.project_dir) from error
    backend.state.job_activity.advance()
    if output.json:
        output.response(submission)
        _rejections(submission, output)
    else:
        _submitted(submission, output)
    return int(bool(problems) or any(item.disposition == "rejected" for item in submission.items))
