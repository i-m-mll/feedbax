"""Resume the newest attempt with a publication of saved Train rows, in the project's backend."""

from __future__ import annotations

import argparse
from functools import partial
from uuid import uuid4

from .project_commands import CommandBackend, CommandOutput, file_unavailable


def resume_saved_project(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from feedbax.contracts.jobs import StudioSubmissionActor
    from feedbax.contracts.model_origin import ModelProductKey
    from feedbax.contracts.refusal import CannotResume, NoAttemptToResume, NotATrainRun, Place, Refused
    from feedbax.job_requests import JobConflict
    from feedbax.jobs import attempt_to_resume, resumed_run
    from feedbax.web.services.project_plan import saved_step_guards
    from .project_plan import _address
    from .run import select_runs

    jobs = backend.state.job_service
    remote = backend.state.remote_runs
    resume = partial(remote.resume, jobs) if remote is not None else jobs.resume
    actor = StudioSubmissionActor(
        client="cli", label=args.label if args.label is not None else backend.environment.get("FEEDBAX_ACTOR_LABEL"),
    )
    try:
        view = backend.read_project(args.project_dir, args.runs, status=output.status)
    except OSError as error:
        raise file_unavailable(error, args.project_dir) from error
    plan = view.settled.plan
    chosen = select_runs(plan, args.runs)
    trains = {run.key for run in plan.runs if run.kind == "train"}
    guards = saved_step_guards(backend.state.project_folders)
    refused = False
    at = Place(path="/runs")
    for key in chosen[0]:
        address = _address(key, plan)
        run = ModelProductKey.model_validate(key, from_attributes=True)
        attempts = view.attempts_by_run.get(key, ())
        if key not in trains or not attempts:
            refused = True
            output.refused(NoAttemptToResume(run=run, at=at) if key in trains else NotATrainRun(run=run, at=at))
            continue
        try:
            resumed = resume(
                resumed_run(view.settled, key), attempt_to_resume(attempts).job_id, uuid4().hex,
                guards=guards(view.settled.project_id, key.step), until=args.until, actor=actor,
            )
        except Refused as error:
            refused = True
            output.refused(*(refusal.within(at) for refusal in error.refusals))
            continue
        except JobConflict as error:
            refused = True
            output.refused(CannotResume(run=run, detail=str(error), at=at))
            continue
        if output.json:
            output.response(resumed)
        else:
            output.write(f"{address} resumed {resumed.job_id}")
    backend.state.job_activity.advance()
    return int(refused)
