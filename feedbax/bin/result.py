"""Keep, stop keeping and recompute Analyze results, and list the kept results marked not kept, in the project's
backend."""

from __future__ import annotations

import argparse
from uuid import uuid4

from .project_commands import CommandBackend, CommandOutput


def run(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from feedbax.contracts.project_io import ProjectReadError
    from feedbax.host import HostError
    from feedbax.jobs import JobConflict, RunsUnconfirmed
    from feedbax.project_folder import ProjectFolderInvalid, ProjectRevisionConflict
    from feedbax.web.services.result_keeping import ResultKeepingRefused

    try:
        if args.result_command == "list":
            return _list(args, output, backend)
        if args.result_command == "recompute":
            return _recompute(args, output, backend)
        return _keep(args, output, backend, keep=args.result_command == "keep")
    except ResultKeepingRefused as error:
        output.error(error.code, error.detail, path=error.path, address=error.path)
        return 2
    except RunsUnconfirmed as error:
        output.error("runs_unconfirmed", str(error), path="/runs", address="/runs")
        return 2
    except ProjectRevisionConflict as error:
        output.error("project_changed", f"{error} Run the command again.", path=args.project_dir, address=args.project_dir)
        return 2
    except (HostError, JobConflict, OSError, ProjectFolderInvalid, ProjectReadError) as error:
        output.failure(error, path=args.project_dir)
        return 2


def _keep(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend, *, keep: bool) -> int:
    from feedbax.contracts.result_address import AddressProblem, ResultAddress, project_holders
    from feedbax.contracts.jobs import StudioSubmissionActor
    from feedbax.contracts.result_keeping import StudioKeptRemoved, StudioResultKeepSaved
    from feedbax.web.services.result_keeping import KeptResults, MarkedNotKept, kept_results

    project_id = backend.open_project(args.project_dir)
    keeping = backend.state.result_keeping
    project = backend.state.project_folders.read_authored_snapshot(project_id, revision=None).project
    targets = []
    for text in args.addresses:
        try:
            target = project_holders(
                project, regions=backend.state.project_folders.regions,
            ).resolve(ResultAddress.parse(text), project.steps)
        except ValueError as error:
            output.error("unknown_address", str(error), path=text, address=text)
            return 2
        if isinstance(target, AddressProblem):
            output.error("unknown_address", target.detail, path=text, address=text)
            return 2
        if target.row is not None or target.labels:
            output.error(
                "unknown_address", "Whether a result is kept is set for an operation or a step, not for a row.",
                path=text, address=text,
            )
            return 2
        targets.append(target)
    reached: dict[str, None] = {}
    kept: list[str] = []
    left: dict[str, MarkedNotKept] = {}
    removed: list[StudioKeptRemoved] = []
    actor = StudioSubmissionActor(client="cli", label=backend.environment.get("FEEDBAX_ACTOR_LABEL"))
    for target in targets:
        _, stored, made = keeping.set_keep(project_id, target.card, target.element, keep)
        reached |= dict.fromkeys(sorted(stored.reached))
        kept.extend(made)
        if keep:
            continue
        if not args.remove_kept:
            left |= {item.request: item for item in stored.kept.results}
            continue
        released, record = keeping.remove_kept(  # Also the results of a node marked before.
            project_id, [target.card, *sorted(stored.reached)], target.element,
            plan=stored.kept.plan if stored.kept.results else None, command="stopKeepingResult", actor=actor,
        )
        if record is not None:
            removed.append(StudioKeptRemoved(record=record.id, count=len(released.results), size_bytes=released.size))
    shown_left = kept_results(KeptResults(tuple(left.values())))
    if output.json:
        output.response(StudioResultKeepSaved(reached=list(reached), kept=kept, left=shown_left, removed=removed))
    for step in reached:
        output.write(f"changed {step}")
    for request in kept:
        output.write(f"kept {request}")
    if shown_left is not None:
        output.write(f"left {shown_left.count} kept results ({shown_left.size_bytes} bytes)")
    for item in removed:
        output.write(f"removed {item.count} kept results ({item.size_bytes} bytes), record {item.record}")
    return 0


def _recompute(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from feedbax.contracts.jobs import StudioSubmissionActor
    from feedbax.contracts.result_keeping import StudioResultRecomputed

    from .project_plan import _addressed, _targets
    from .run import _rejections, _submitted

    view = backend.read_project(args.project_dir, args.addresses, status=output.status)
    plan = view.settled.plan
    targets = _targets(output, plan, args.addresses, None, backend.state.project_folders.regions)
    if isinstance(targets, int):
        return targets
    runs: dict = {}
    named = {(variant, target.card) for variant, listed in (targets or {}).items() for target in listed}
    for node in plan.elements_of(named):
        if node.kind == "analyze" and _addressed(node.key, targets, plan):
            runs.setdefault(node.key.run, []).append(node.request_id)
    if not runs:
        output.error("unknown_address", "The addresses name no Analyze operation.", path="/results", address="/results")
        return 2
    actor = StudioSubmissionActor(client="cli", label=backend.environment.get("FEEDBAX_ACTOR_LABEL"))
    submissions = []
    for run, requests in runs.items():
        submission = backend.state.result_keeping.recompute(
            view.settled.project_id, view.settled.revision, run, requests, token=uuid4().hex, actor=actor,
        )
        if submission is not None:
            submissions.append(submission)
    if submissions:
        backend.state.job_activity.advance()
    if output.json:
        output.response(StudioResultRecomputed(submissions=submissions))
    for submission in submissions:
        if output.json:
            _rejections(submission, output)
        else:
            _submitted(submission, output)
    if not submissions:
        output.write("Nothing to recompute: each output is held or kept.")
    return int(any(item.disposition == "rejected" for submission in submissions for item in submission.items))


def _list(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from feedbax.contracts.result_keeping import StudioMarkedNotKept, StudioMarkedNotKeptResult

    from .project_plan import _address

    plan, marked = backend.state.result_keeping.marked_not_kept(backend.open_project(args.project_dir))
    found = [
        StudioMarkedNotKeptResult(address=_address(item.key, plan), request_id=item.request, size_bytes=item.size)
        for item in marked
    ]
    if output.json:
        output.response(StudioMarkedNotKept(results=found))
        return 0
    output.write("ADDRESS\tREQUEST\tBYTES")
    for result in found:
        output.write(f"{result.address}\t{result.request_id}\t{result.size_bytes}")
    return 0
