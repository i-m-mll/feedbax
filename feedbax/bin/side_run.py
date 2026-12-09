"""List, promote and dismiss a project's side runs, in the project's backend."""

from __future__ import annotations

import argparse
import json

from .project_commands import CommandBackend, CommandOutput


def _changes(patches) -> str:
    return ", ".join(
        f"{path} removed" if patch.op == "remove" else f"{path}={json.dumps(patch.value)}"
        for path, patch in patches.items()
    )


def run(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from feedbax.contracts.project_io import ProjectReadError
    from feedbax.contracts.side_run import StudioSideRuns
    from feedbax.host import HostError
    from feedbax.project_folder import ProjectFolderInvalid
    from feedbax.web.services.side_runs import SideRunRefused

    side_runs = backend.state.side_runs
    try:
        project = backend.open_project(args.project_dir)
        if args.side_run_command == "list":
            listed = side_runs.listing(project, args.step)
            if output.json:
                output.response(StudioSideRuns(side_runs=listed))
            for side_run in listed:
                note = f"\t{side_run.note}" if side_run.note else ""
                output.write(
                    f"{side_run.id[:12]}\t{side_run.step}@{side_run.row}\t{side_run.status.value}"
                    f"\t{_changes(side_run.patches)}{note}"
                )
            return 0
        if args.side_run_command == "promote":
            promoted = side_runs.promote(project, args.id)
            if output.json:
                output.response(promoted)
            else:
                kept = " (the step changed since launch; the side run stays listed)" if promoted.kept else ""
                output.write(f"{promoted.run.step}@{promoted.run.row}{kept}")
            return 0
        side_runs.dismiss(project, args.id)
        return 0
    except SideRunRefused as error:
        output.error(error.code, error.detail, path=error.path, address=error.path)
        return 2
    except (HostError, OSError, ProjectFolderInvalid, ProjectReadError) as error:
        output.failure(error, path=args.project_dir)
        return 2
