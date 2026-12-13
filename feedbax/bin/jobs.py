"""Dismiss a finished job, in the project's backend."""

from __future__ import annotations

import argparse

from .project_commands import CommandBackend, CommandOutput


def run(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from feedbax.web.api.jobs import dismissed_job

    seen = dismissed_job(backend.state, args.id)
    if output.json:
        output.response(seen)
    else:
        output.write(f"{seen.job_id}\t{seen.status.value}")
    return 0
