"""Stop the live attempts of saved project rows, in the project's backend."""

from __future__ import annotations

import argparse

from .project_commands import CommandBackend, CommandOutput, file_unavailable


def stop_saved_project(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from feedbax.contracts.jobs import JobDefect, StudioJobStopItem
    from feedbax.contracts.model_origin import ModelProductKey
    from feedbax.contracts.refusal import NothingToStop, Place
    from feedbax.jobs import active_plan_attempt
    from feedbax.web.api.jobs import stopped_jobs
    from .project_plan import _address
    from .run import select_runs

    try:
        view = backend.read_project(args.project_dir, args.runs, status=output.status)
    except OSError as error:
        raise file_unavailable(error, args.project_dir) from error
    plan = view.settled.plan
    at = Place(path="/runs")
    refused = False
    live: dict[str, str] = {}
    for key in select_runs(plan, args.runs)[0]:
        attempt = active_plan_attempt(view.attempts_by_run.get(key, ()))
        if attempt is None:
            refused = True
            output.refused(NothingToStop(run=ModelProductKey.model_validate(key, from_attributes=True), at=at))
        else:
            live[attempt.job_id] = _address(key, plan)
    if live:
        items: list[StudioJobStopItem] = stopped_jobs(backend.state, list(live), "force" if args.force else "checkpoint")
        for item in items:
            if isinstance(item.error, JobDefect):
                refused = True
                output.defect(item.error.defect)
            elif item.error is not None:
                refused = True
                output.refused(item.error.within(at))
            elif output.json:
                output.response(item)
            else:
                output.write(f"{live[item.job_id]} {item.job.status.value if item.job else 'stopping'} {item.job_id}")
    return int(refused)
