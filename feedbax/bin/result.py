"""Keep and stop keeping the outputs of Analyze operations and Evaluates, recompute their results, list the kept
outputs marked not kept, and list the outputs of results, in the project's backend."""

from __future__ import annotations

import argparse
from uuid import uuid4

from .project_commands import CommandBackend, CommandOutput, file_unavailable


def run(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    try:
        if args.result_command == "list":
            return _list(args, output, backend)
        if args.result_command == "outputs":
            return _outputs(args, output, backend)
        if args.result_command == "recompute":
            return _recompute(args, output, backend)
        return _keep(args, output, backend, keep=args.result_command == "keep")
    except OSError as error:
        raise file_unavailable(error, args.project_dir) from error


def _keep(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend, *, keep: bool) -> int:
    from feedbax.contracts.result_address import AddressProblem, ResultAddress, ResultTarget, project_holders
    from feedbax.contracts.jobs import StudioSubmissionActor
    from feedbax.contracts.refusal import KeepOfRow, Place, Refused, UnknownAddress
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
            raise Refused(UnknownAddress(detail=str(error), at=Place(path=text))) from error
        if isinstance(target, AddressProblem):
            raise Refused(UnknownAddress(detail=target.detail, at=Place(path=text)))
        if target.row is not None or target.labels:
            raise Refused(KeepOfRow(at=Place(path=text)))
        if args.output is not None:
            if target.element is not None:
                raise Refused(UnknownAddress(
                    detail="--output names an output of an Evaluate step; this address names an operation.",
                    at=Place(path=text),
                ))
            target = ResultTarget(target.card, args.output)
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
    from feedbax.contracts.refusal import NothingToRecompute, Place, Refused
    from feedbax.contracts.result_keeping import StudioResultRecomputed

    from .project_plan import _addressed, _targets
    from .run import _rejections, _submitted

    view = backend.read_project(args.project_dir, args.addresses, status=output.status)
    plan = view.settled.plan
    targets = _targets(plan, args.addresses, None, backend.state.project_folders.regions)
    runs: dict = {}
    named = {(variant, target.card) for variant, listed in (targets or {}).items() for target in listed}
    for node in plan.elements_of(named):
        if node.kind == "analyze" and _addressed(node.key, targets, plan):
            runs.setdefault(node.key.run, []).append(node.request_id)
    for row in plan.runs_of(named):
        if row.kind == "evaluate" and _addressed(row.key, targets, plan):
            runs[row.key] = [row.request_id]
    if not runs:
        raise Refused(NothingToRecompute(at=Place(path="/results")))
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
    from feedbax.contracts.result_keeping import (
        StudioMarkedNotKept, StudioMarkedNotKeptOutput, StudioMarkedNotKeptResult,
    )

    from .project_plan import _address

    plan, marked = backend.state.result_keeping.marked_not_kept(backend.open_project(args.project_dir))
    found = [
        StudioMarkedNotKeptResult(
            address=_address(item.key, plan), request_id=item.request, size_bytes=item.size,
            outputs=[StudioMarkedNotKeptOutput(name=name, size_bytes=size) for name, size in sorted(item.outputs.items())],
        )
        for item in marked
    ]
    if output.json:
        output.response(StudioMarkedNotKept(results=found))
        return 0
    output.write("ADDRESS\tOUTPUT\tREQUEST\tBYTES")
    for result in found:
        for item in result.outputs:
            output.write(f"{result.address}\t{item.name}\t{result.request_id}\t{item.size_bytes}")
    return 0


def _outputs(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from feedbax.contracts.result_keeping import StudioResultOutputList, StudioResultOutputs

    from .project_plan import _address, _addressed, _targets

    settled = backend.compile_steps(args.project_dir, args.addresses)
    targets = _targets(settled.plan, args.addresses, None, backend.state.project_folders.regions)
    at = {(variant, target.card) for variant, listed in (targets or {}).items() for target in listed}
    keys = [
        node.key for node in (*settled.plan.runs_of(at), *settled.plan.elements_of(at))
        if _addressed(node.key, targets, settled.plan)
    ]
    plan, results = backend.state.result_keeping.outputs(settled.project_id, keys)
    found = [
        StudioResultOutputs(address=_address(result.key, plan), request_id=result.request, outputs=list(result.outputs))
        for result in results
    ]
    if output.json:
        output.response(StudioResultOutputList(results=found))
        return 0
    output.write("ADDRESS\tOUTPUT\tBYTES\tSTATE\tREAD BY")
    for result in found:
        if not result.outputs:
            output.write(f"{result.address}\t-\t\tno result\t")
        for item in result.outputs:
            output.write(
                f"{result.address}\t{item.role}/{item.name}\t{item.size_bytes}\t{item.custody.replace('_', ' ')}"
                f"\t{','.join(item.read_by)}"
            )
    return 0
