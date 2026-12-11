"""Check a saved project's files and advise on them, or verify its Store."""

import argparse
from pathlib import Path

from feedbax.bin.project_commands import CommandOutput, file_unavailable


_FINDING_WORDS = {
    "damaged_object": "Damaged", "check_incomplete": "Incomplete", "uncommitted_supersession_time": "Uncommitted",
}


def _absent(path: Path) -> bool:
    """Distinguish an absent Store path from an existing path with broken contents."""
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    return False


def configure_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "project_dir", nargs="?", type=Path, default=Path("."),
        help="Project declaration file or directory to search upward (default: current directory).",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--store", action="store_true",
        help="Also verify every object in the Store, every closure its references reach, and every tensor.",
    )
    action.add_argument("--attempt", help="Verify only this committed result and its bound inputs.")
    action.add_argument("--fix-declaration", action="store_true", help="Re-save the project declaration in canonical form.")
    parser.description = (
        "Check the project's files and advise on them, and report damage already recorded in its Store. "
        "Store objects are read only with --store or --attempt."
    )
    parser.epilog = (
        "Exit codes:\n"
        "  0  Success. The requested scope checked.\n"
        "  1  Damaged objects: recorded in the Store, or found by --store or --attempt.\n"
        "  2  Invalid project, selection, or incomplete check scope."
    )


def run(args: argparse.Namespace, output: CommandOutput) -> int:
    from feedbax.application.composition import load_application
    from feedbax.application.project_parsimony import restated_default_advice
    from feedbax.application.stored_regions import StoredRegionRegistries
    from feedbax.bin.family_advice import step_family_advice, unrolled_family_advice
    from feedbax.bin.label_advice import redundant_label_advice
    from feedbax.contracts.project_io import locate_text_project, read_text_project_snapshot
    from feedbax.contracts.store_check import AttemptScope, CheckResult, ProjectScope, StoreScope
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.contracts.refusal import Refused, RevisionChanged, StoreCheckRefused
    from feedbax.persistence.store_check import check_store, recorded_damage
    from feedbax.web.families import family_refused

    try:
        root, declaration = locate_text_project(args.project_dir)
        project = read_text_project_snapshot(root, declaration=declaration)
        store = ImmutableArtifactBlobProvider(project.store_path)
        if not args.store and args.attempt is None:
            report = CheckResult(store=str(store.root), scope=ProjectScope(kind="project"), findings=recorded_damage(store))
        elif args.attempt is None and _absent(project.root / project.configuration.store):
            report = CheckResult(
                store=str(store.root), scope=StoreScope(kind="store", verified_objects=0, verified_bytes=0), findings=(),
            )
        else:
            report = check_store(store, attempt=args.attempt)
    except OSError as error:
        raise file_unavailable(error, args.project_dir) from error
    except ValueError as error:
        raise (family_refused(error) or Refused(StoreCheckRefused(detail=str(error)))) from error

    if args.fix_declaration:
        from feedbax.project_folder import ProjectRevisionConflict, resave_project_declaration

        try:
            updated = resave_project_declaration(project)
        except OSError as error:
            raise file_unavailable(error, project.root / project.declaration) from error
        except ProjectRevisionConflict as error:
            raise Refused(RevisionChanged(current=error.current, resource=error.resource)) from error
        if updated is not project:
            output.write(f"Re-saved {project.declaration}")
        project = updated

    if args.attempt is None:
        regions = StoredRegionRegistries(load_application().bundle)
        advice = (
            *unrolled_family_advice(project.project, regions), *step_family_advice(project.project, regions),
            *redundant_label_advice(project.project), *restated_default_advice(project, regions),
        )
        report = report.model_copy(update={"advice": advice})
    if output.json:
        output.response(report)
    else:
        match report.scope:
            case ProjectScope():
                pass
            case StoreScope(verified_objects=objects, verified_bytes=size):
                output.write(f"{report.store}: verified {objects} objects, {size} bytes")
            case AttemptScope(attempt=attempt, verified_objects=objects, verified_bytes=size):
                output.write(f"{attempt}: verified {objects} objects, {size} bytes")
        for item in report.advice:
            output.write(f"Advice {item.address}:{item.path} {item.detail}")
    if not output.json:
        for finding in report.findings:
            print(
                f"{_FINDING_WORDS[finding.code]} {finding.address} ({finding.path}): {finding.detail}", file=output.stderr,
            )
    if any(finding.code == "damaged_object" for finding in report.findings):
        return 1
    return 2 if report.findings else 0
