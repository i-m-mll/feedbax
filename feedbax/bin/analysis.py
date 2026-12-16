"""Group, Ungroup and Save As Document on an Analyze step's document, in the project's backend."""

from __future__ import annotations

import argparse

from .project_commands import CommandBackend, CommandOutput


def run(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from feedbax.contracts.studio_analyze import StudioAnalyzeGroup, StudioAnalyzeSaveAsDocument, StudioAnalyzeUngroup
    from feedbax.web.services.analysis_groups import regroup

    if args.analysis_command == "group":
        change = StudioAnalyzeGroup(kind="group", elements=args.operations, label=args.label)
    elif args.analysis_command == "ungroup":
        change = StudioAnalyzeUngroup(kind="ungroup", element=args.composite)
    else:
        change = StudioAnalyzeSaveAsDocument(kind="save_as_document", element=args.composite, label=args.label)
    project_id = backend.open_project(args.project_dir)
    regrouped = regroup(backend.state.project_folders, project_id, args.step, change)
    if output.json:
        output.response(regrouped)
    elif args.analysis_command == "group":
        output.write(f"grouped {args.step}/{regrouped.element}")
    elif args.analysis_command == "ungroup":
        output.write(f"ungrouped {args.step}/{regrouped.element}")
    else:
        output.write(f"saved {args.step}/{regrouped.element} as document {regrouped.document}")
    return 0
