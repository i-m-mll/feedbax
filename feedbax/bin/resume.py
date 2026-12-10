"""Resume the latest attempt of saved Train rows, in the project's backend."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from uuid import uuid4

from .project_commands import CommandBackend, CommandOutput, invoke


def resume_saved_project(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from feedbax.contracts.jobs import StudioSubmissionActor
    from feedbax.contracts.project_io import ProjectReadError
    from feedbax.host import HostError
    from feedbax.jobs import JobConflict, JobNotFound
    from feedbax.project_folder import ProjectFolderInvalid
    from feedbax.web.services.project_plan import saved_step_guards
    from .project_plan import _address
    from .run import select_runs

    jobs = backend.state.job_service
    actor = StudioSubmissionActor(
        client="cli", label=args.label if args.label is not None else backend.environment.get("FEEDBAX_ACTOR_LABEL"),
    )
    try:
        view = backend.read_project(args.project_dir, args.runs, status=output.status)
    except (HostError, OSError, ProjectFolderInvalid, ProjectReadError) as error:
        output.failure(error, path=args.project_dir)
        return 2
    plan = view.settled.plan
    chosen = select_runs(plan, args.runs, output)
    if isinstance(chosen, int):
        return chosen
    trains = {run.key for run in plan.runs if run.kind == "train"}
    guards = saved_step_guards(backend.state.project_folders)
    refused = False
    for key in chosen[0]:
        address = _address(key, plan)
        attempts = view.attempts_by_run.get(key, ())
        if key not in trains or not attempts:
            refused = True
            detail = "has no Train attempt to resume." if key in trains else "is not a Train run."
            output.error("cannot_resume", f"{address} {detail}", path="/runs", address=address)
            continue
        try:
            resumed = jobs.resume(attempts[-1].job_id, uuid4().hex, guards=guards, until=args.until, actor=actor)
        except (JobConflict, JobNotFound) as error:
            refused = True
            output.error("cannot_resume", f"{address}: {error}", path="/runs", address=address)
            continue
        except HostError as error:
            output.failure(error, path=args.project_dir)
            return 2
        if output.json:
            output.response(resumed)
        else:
            output.write(f"{address} resumed {resumed.job_id}")
    backend.state.job_activity.advance()
    return int(refused)


def main(argv: Sequence[str] | None = None) -> int:
    return invoke("resume", list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    raise SystemExit(main())
