"""Check a saved project's files and advise on them, or verify its Store."""

import argparse
from pathlib import Path

from feedbax.bin.project_commands import CommandBackend, CommandOutput, file_unavailable


_FINDING_WORDS = {
    "damaged_object": "Damaged", "check_incomplete": "Incomplete",
}


def _absent(path: Path) -> bool:
    """Distinguish an absent Store path from an existing path with broken contents."""
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    return False


def run(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from feedbax.application.project_parsimony import restated_default_advice
    from feedbax.bin.family_advice import step_family_advice, unrolled_family_advice
    from feedbax.bin.label_advice import redundant_label_advice
    from feedbax.contracts.project_io import locate_text_project
    from feedbax.contracts.store_check import AttemptScope, CheckResult, ProjectScope, StoreScope
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.contracts.refusal import Refused, StoreCheckRefused
    from feedbax.persistence.store_check import check_store, recorded_damage
    from feedbax.web.families import family_refused

    folders = backend.state.project_folders
    try:
        root, declaration = locate_text_project(backend.cwd / args.project_dir)
        project = folders.read_native(root, declaration=declaration)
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
        try:
            updated = folders.resave_declaration(project)
        except OSError as error:
            raise file_unavailable(error, project.root / project.declaration) from error
        if updated is not project:
            output.write(f"Re-saved {project.declaration}")
        project = updated

    if args.attempt is None:
        regions = folders.regions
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
