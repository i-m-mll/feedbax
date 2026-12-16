"""Dismiss a finished job, every finished job of a project or of every project, or a run whose machine opening failed,
in the backend of the project it names."""

from __future__ import annotations

import argparse

from .project_commands import CommandBackend, CommandOutput


def run(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from feedbax.web.api.jobs import dismissed_all, dismissed_job, dismissed_opening

    if args.run is not None:
        from .run import select_runs
        from feedbax.contracts.refusal import Place, Refused, UnknownRun

        (keys, _) = select_runs(backend.compile_steps(args.project_dir, [args.run]).plan, [args.run])
        if len(keys) != 1:
            raise Refused(UnknownRun(detail=f"{args.run!r} names {len(keys)} runs, not one.", at=Place(path=args.run)))
        dismissed_opening(backend.state, backend.open_project(args.project_dir), keys[0])
        output.write(f"{args.run}\tdismissed")
        return 0
    if args.all:
        state = backend.state
        dismissed = dismissed_all(
            state,
            None if args.project_dir is None
            else state.project_folders.project_id(backend.open_project(args.project_dir)),
        )
        if output.json:
            output.response(dismissed)
        else:
            for job_id in dismissed.job_ids:
                output.write(f"{job_id}\tdismissed")
        return 0
    seen = dismissed_job(backend.state, args.id)
    if output.json:
        output.response(seen)
    else:
        output.write(f"{seen.job_id}\t{seen.status.value}")
    return 0
