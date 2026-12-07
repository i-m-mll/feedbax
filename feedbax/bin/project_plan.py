"""Plan an authored text project and read its saved status."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING

from feedbax.application.stored_regions import project_holders
from feedbax.bin.project_commands import CommandOutput, add_home_argument, not_running, studio_host

from feedbax._atomic import write_bytes_atomic
from feedbax.contracts.project_io import (
    PROJECT_DECLARATION_SUFFIX,
    PROJECT_FILE_FAMILIES,
    STUDIO_PATCH_JOURNAL_FILENAME,
    STUDIO_PRESENTATION_FILENAME,
    STUDIO_WRITE_LOCK_FILENAME,
    ProjectReadError,
    TextProject,
    TextProjectExternalInputs,
    locate_text_project,
    read_text_project_snapshot,
)
from feedbax.planner.project_plan import (
    ElementChange,
    ElementKey,
    PlanRequests,
    ProjectPlan,
    RunKey,
    compile_project,
    diff_plan_requests,
)
from feedbax.planner.project_plan_io import (
    dump_plan_requests,
    load_plan_requests,
    run_key,
    select_plan_requests,
)
from feedbax.contracts.project_resolution import BaseReaders, ProjectDiagnostic
from feedbax.contracts.project_sweep import DEFAULT_SWEEP_ROW
from feedbax.contracts.result_address import (
    AddressProblem, ResultAddress, ResultTarget, parse_labels, row_names, row_selector, selects,
)
from feedbax.persistence.project_subject import terminal_train_reader

if TYPE_CHECKING:
    from feedbax.project_folder import ProjectFolderLocation


def configure_status_parser(parser: argparse.ArgumentParser) -> None:
    _configure_selection(parser)
    add_home_argument(parser)


def _configure_selection(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "project_dir",
        nargs="?",
        type=Path,
        default=Path("."),
        help="Project declaration file or directory to search upward (default: current directory).",
    )
    parser.add_argument(
        "addresses", nargs="*", metavar="[card/]element[@row][:label=value,...]",
        help="Show only these results. Use . before addresses for the current project.",
    )
    parser.add_argument(
        "--variant", action="append", help="Show this variant. Repeat to select more."
    )


def configure_parser(parser: argparse.ArgumentParser) -> None:
    _configure_selection(parser)
    review = parser.add_mutually_exclusive_group()
    review.add_argument("--out", type=Path, metavar="FILE", help="Write a JSON review Plan.")
    review.add_argument(
        "--check",
        type=Path,
        metavar="FILE",
        help="Compare a saved Plan. Request drift exits 1.",
    )


def _address(key: RunKey | ElementKey, plan: ProjectPlan) -> str:
    """The result's address as the commands take it: `card[/element][@row][:selector]`, then the variant when not the
    default. A row whose id is not plain is named by its coordinates in the selector, and a mapped request by its
    member id."""
    run = run_key(key)
    row = plan.row(run)
    selector = row_selector(run.row, row.axis_keys, row.coordinates) if row is not None else None
    address = str(ResultTarget(
        run.step, key.name if isinstance(key, ElementKey) else None,
        None if run.row == DEFAULT_SWEEP_ROW or selector is not None else run.row,
        (*(selector or ()), *(parse_labels(key.member) if isinstance(key, ElementKey) and key.member else ())),
    ))
    return address if run.variant == DEFAULT_SWEEP_ROW else f"{address} --variant {run.variant}"


type _Targets = Mapping[str, tuple[ResultTarget, ...]] | None


def _targets(
    output: CommandOutput, plan: ProjectPlan, addresses: list[str], variants: tuple[str, ...] | None,
) -> _Targets | int:
    """Each variant's resolved targets of ``addresses``, None when none are given, or 2 after reporting a refusal."""
    if not addresses:
        return None
    scope = [variant for variant in variants or plan.variants if variant in plan.variant_projects]
    targets: dict[str, list[ResultTarget]] = {}
    for text in addresses:
        try:
            address = ResultAddress.parse(text)
        except ValueError as error:
            output.error("unknown_address", str(error), path=text, address=text)
            return 2
        problems = []
        for variant in scope:
            project = plan.variant_projects[variant]
            resolved = project_holders(project).resolve(address, project.steps)
            if isinstance(resolved, AddressProblem):
                problems.append(resolved)
            else:
                targets.setdefault(variant, []).append(resolved)
        if len(problems) == len(scope):
            output.error("unknown_address", problems[0].detail, path=text, address=text)
            return 2
    return {variant: tuple(found) for variant, found in targets.items()}


def _names(key: RunKey | ElementKey, plan: ProjectPlan) -> dict[str, set[str]]:
    """What a selector may name a result by: its row's coordinates, and a request's label values by name (all it maps
    over when it is planned, its member id's when it was removed)."""
    run = run_key(key)
    row = plan.row(run)
    names = row_names(row.axis_keys, row.coordinates) if row is not None else {}
    if isinstance(key, ElementKey):
        element = plan.elements.get(key)
        labels = element.member_labels if element is not None else dict(parse_labels(key.member or ""))
        for label, name in labels.items():
            names.setdefault(label, set()).add(name)
    return names


def _addressed(key: RunKey | ElementKey, targets: _Targets, plan: ProjectPlan) -> tuple[ResultTarget, ...] | None:
    """The targets that name ``key``: all of them when no address is given, else those whose card, row, element and
    selector match it."""
    if targets is None:
        return ()
    run = run_key(key)
    named = tuple(
        target for target in targets.get(run.variant, ())
        if run.step == target.card
        and (target.row is None or run.row == target.row)
        and (target.element is None or isinstance(key, ElementKey) and key.name == target.element)
        and (not target.labels or selects(target.labels, _names(key, plan)))
    )
    return named or None


def _output_path(path: Path, text: TextProject, external_paths: set[Path]) -> Path:
    root = text.root
    destination = path.parent.resolve() / path.name
    resolved = destination.resolve()
    owned = {
        root / name
        for name in (
            *text.file_revisions,
            "models",
            STUDIO_PATCH_JOURNAL_FILENAME,
            STUDIO_PRESENTATION_FILENAME,
            STUDIO_WRITE_LOCK_FILENAME,
        )
    }
    owned.update(external_paths)
    owned.update(path.resolve() for path in tuple(owned))
    families = {root / name for name in PROJECT_FILE_FAMILIES}
    families.update(path.resolve() for path in tuple(families))
    store = text.store_path
    for candidate in (Path(os.path.abspath(path)), destination, resolved):
        if candidate.is_relative_to(store):
            raise ProjectReadError(path, "the review file cannot be written in the declared Store")
        if candidate.parent == root and candidate.name.endswith(PROJECT_DECLARATION_SUFFIX):
            raise ProjectReadError(path, "the review file overlaps the project's declaration namespace")
        if any(candidate.is_relative_to(file) for file in owned):
            raise ProjectReadError(path, "the review file overlaps an authored project file")
        for family in families:
            if candidate.is_relative_to(family):
                parts = candidate.relative_to(family).parts
                if not parts or Path(parts[0]).suffix == ".json":
                    raise ProjectReadError(
                        path, "the review file overlaps the project's authored files"
                    )
    return destination


def _write_review(
    output: CommandOutput,
    changes: Mapping[RunKey | ElementKey, ElementChange],
    current: PlanRequests,
    before: PlanRequests,
    plan: ProjectPlan,
) -> None:
    for key, change in changes.items():
        request = current.entries.get(key) or before.entries[key]
        status = f"changed({change.path})" if change.state == "changed" else change.state
        upstream = f" upstream={_address(change.upstream, plan)}" if change.upstream else ""
        sources = "".join(
            f" {side}={source.kind}:{source.name}{source.path}" + "".join(
                f",{name}={value}" for name in ("step", "axis", "value", "variant", "row")
                if (value := getattr(source, name)) is not None
            )
            for side, source in (("before", change.before_source), ("after", change.after_source))
            if source is not None
        )
        output.write(f"{_address(key, plan)} {status} {request.request_id}{sources}{upstream}")


def _read_baseline(path: Path) -> tuple[PlanRequests, tuple[str, ...] | None]:
    from feedbax.application.composition import load_application

    try:
        return load_plan_requests(path.read_bytes(), load_application().bundle)
    except (ValueError, RecursionError) as error:
        raise ProjectReadError(path, str(error)) from error


def _read_plan(
    project_dir: Path, *, capture_sources: bool = False,
) -> tuple[ProjectFolderLocation, TextProject, ProjectPlan, set[Path], dict[str, bytes]]:
    from feedbax.application.composition import load_application
    from feedbax.project_folder import ProjectFolderInvalid, ProjectFolderLocation, ProjectFolderNotFound
    from feedbax.project_model_assets import portable_model_reader

    root, declaration = locate_text_project(project_dir)
    try:
        location = ProjectFolderLocation.selected(root)
        text = read_text_project_snapshot(location.path, declaration=declaration)
        if ProjectFolderLocation.selected(location.path) != location:
            raise ProjectReadError(root, "project folder changed while it was being read")
    except (ProjectFolderInvalid, ProjectFolderNotFound) as error:
        raise ProjectReadError(root, str(error)) from error

    registry = load_application().bundle
    external = TextProjectExternalInputs(text)
    observed: dict[str, bytes] = {}

    def read_pin(name: str) -> bytes:
        observed[name] = data = external.read(name)
        return data

    read = read_pin if capture_sources else external.read
    store = text.store_path
    readers = BaseReaders(
        external=read, figure_external=read, terminal_train=terminal_train_reader(store),
        imported_model=portable_model_reader(text.root, store, registry.components),
    )
    return location, text, compile_project(
        text.project, operations=registry.operations, components=registry.components,
        functions=registry.expression_functions, python_tasks=registry.python_tasks,
        figure_templates=registry.figure_templates,
        readers=readers, capture_sources=capture_sources,
    ), external.paths, observed


def _variants(selected: list[str] | None) -> tuple[str, ...] | None:
    return tuple(sorted(set(selected))) if selected else None


def _validate_variants(
    root: Path,
    variants: tuple[str, ...] | None,
    known_variants: set[str],
) -> None:
    unknown = set(variants or ()) - known_variants
    if unknown:
        candidates = ", ".join(sorted(known_variants)) or "(none)"
        raise ProjectReadError(
            root,
            f"unknown variant {', '.join(sorted(unknown))}. Available variants: {candidates}",
        )


def write_diagnostics(
    output: CommandOutput,
    plan: ProjectPlan,
    variants: tuple[str, ...] | None,
    *,
    declaration: str,
) -> list[ProjectDiagnostic]:
    problems = [
        problem
        for problem in plan.diagnostics
        if variants is None or problem.variant is None or problem.variant in variants
    ]
    for problem in problems:
        output.diagnostic(problem, declaration=declaration)
    return problems


def write_row_problems(output: CommandOutput, plan: ProjectPlan, variants: tuple[str, ...] | None) -> None:
    """Write each Problem that keeps a planned row from running, as the window map lists it."""
    from feedbax.web.services.project_plan import row_problems

    for problem in row_problems(plan, variants):
        assert problem.variant is not None and problem.step is not None and problem.row is not None
        output.row_problem(problem, run=_address(RunKey(problem.variant, problem.step, problem.row), plan))


def _plan(args: argparse.Namespace, output: CommandOutput) -> int:
    location, text, plan, external_paths, observed = _read_plan(
        args.project_dir, capture_sources=args.out is not None or args.check is not None,
    )
    current = PlanRequests.from_plan(plan)
    if current.source_index is not None:
        current = replace(current, source_index=replace(current.source_index, externals=observed))
    known_variants = set(plan.variants)
    variants = _variants(args.variant)
    before = None
    if args.check is not None:
        before, saved_variants = _read_baseline(args.check)
        if (
            saved_variants is not None
            and variants is not None
            and set(variants) - set(saved_variants)
        ):
            raise ProjectReadError(args.check, "the saved Plan excludes a requested variant")
        variants = variants if variants is not None else saved_variants
        known_variants.update(saved_variants or ())
        known_variants.update(run_key(key).variant for key in before.entries)
    _validate_variants(text.root, variants, known_variants)
    targets = _targets(output, plan, args.addresses, variants)
    if isinstance(targets, int):
        return targets
    scoped = select_plan_requests(current, variants)
    problems = write_diagnostics(output, plan, variants, declaration=text.declaration)
    write_row_problems(output, plan, variants)
    changes: Mapping[RunKey | ElementKey, ElementChange] = {}
    if before is not None:
        before = select_plan_requests(before, variants)
        try:
            changes = diff_plan_requests(before, scoped)
        except ValueError as error:
            raise ProjectReadError(args.check, str(error)) from error
    elif not output.json:
        for key, request in scoped.entries.items():
            if _addressed(key, targets, plan) is not None:
                output.write(f"{_address(key, plan)} {request.request_id}")

    if args.out is not None and not problems:
        destination = _output_path(args.out, text, external_paths)
        write_bytes_atomic(destination, dump_plan_requests(current, variants))

    if output.json:
        from feedbax.contracts.jobs import StudioPlanReviewEntry
        from feedbax.project_folder import SettledProjectPlan
        from feedbax.web.services.project_plan import ProjectPlanRead, plan_request_address
        from feedbax.web.services.value_sources import PlanSourceNames

        view = ProjectPlanRead.without_history(SettledProjectPlan.from_text(location, text, plan))
        result = view.response(include_window_map=True, variants=variants)
        if before is not None:
            before_names = PlanSourceNames(before.source_index) if before.source_index is not None else None
            after_names = PlanSourceNames(plan)
            result.review = [
                StudioPlanReviewEntry(
                    **plan_request_address(key),
                    request_id=(scoped.entries.get(key) or before.entries[key]).request_id,
                    state=change.state, path=change.path,
                    upstream=plan_request_address(change.upstream) if change.upstream else None,
                    before_source=before_names.project(change.before_source, run_key(key))
                    if before_names is not None and change.before_source is not None else None,
                    after_source=after_names.project(change.after_source, run_key(key))
                    if change.after_source is not None else None,
                )
                for key, change in changes.items()
            ]
        output.response(result)
    elif before is not None:
        _write_review(output, {key: change for key, change in changes.items() if _addressed(key, targets, plan) is not None}, scoped, before, plan)
    return 2 if problems else int(any(change.state != "unchanged" for change in changes.values()))


def run(args: argparse.Namespace, output: CommandOutput) -> int:
    try:
        return _plan(args, output)
    except (ProjectReadError, OSError) as error:
        output.failure(error, path=args.project_dir)
        return 2


def _status_cell(text: str) -> str:
    return text.replace("\r", r"\r").replace("\n", r"\n").replace("\t", r"\t")


def run_status(args: argparse.Namespace, output: CommandOutput) -> int:
    from feedbax.host import HostError
    from feedbax.jobs import PlanJobReader
    from feedbax.application.composition import load_application
    from feedbax.project_folder import ProjectFolderInvalid, SettledProjectPlan
    from feedbax.contracts.jobs import JobStatus
    from feedbax.web.services.project_plan import TrainRowHistory, read_settled_project_plan

    try:
        location, text, plan, _, _ = _read_plan(args.project_dir)
        variants = _variants(args.variant)
        _validate_variants(text.root, variants, set(plan.variants))
        targets = _targets(output, plan, args.addresses, variants)
        if isinstance(targets, int):
            return targets
        problems = write_diagnostics(output, plan, variants, declaration=text.declaration)
        settled = SettledProjectPlan.from_text(location, text, plan)
        view = read_settled_project_plan(
            settled,
            PlanJobReader(host := studio_host(args.home, start=False), registries=load_application().bundle),
        )
    except HostError as error:
        output.failure(
            error, path=args.project_dir, detail=f"saved result history is unavailable: {error}",
        )
        return 2
    except (ProjectReadError, ProjectFolderInvalid, OSError) as error:
        output.failure(error, path=args.project_dir)
        return 2

    if output.json:
        output.response(view.response(include_window_map=True, variants=variants))
        return 2 if problems else 0

    if not view.jobs.host_answered:
        print(f"feedbax status: {not_running(host)} Only results in the Store are shown.", file=sys.stderr)
    named_problems: dict[tuple[str | None, str | None, str | None], list[str]] = defaultdict(list)
    for problem in view.window_map(variants=variants).problems:
        named_problems[problem.variant, problem.step, problem.row].append(problem.detail)
    output.write("ADDRESS\tROW\tSTATE\tREASON")
    selected: set[ResultTarget] = set()
    for row in view.status_rows():
        for item in row.requests or (row,):
            key = run_key(item.key)
            if variants is not None and key.variant not in variants:
                continue
            if (named := _addressed(item.key, targets, plan)) is None:
                continue
            selected.update(named)
            history = view.history.get(item.key) or view.light.get(item.key)
            change = history and (history.change if isinstance(history, TrainRowHistory) else history.changed)
            reason = item.reason or (f"Definition changed at {change.path}." if change and item.status is JobStatus.STALE
                                     else " | ".join(named_problems[key.variant, key.step, key.row]))
            output.write("\t".join((_address(item.key, plan), _status_cell(item.label), item.status.value, _status_cell(reason))))
    if unselected := [target for found in (targets or {}).values() for target in found
                      if target.labels and target not in selected]:
        output.error("unknown_address", f"{unselected[0]} names nothing.", path=str(unselected[0]),
                     address=str(unselected[0]))
        return 2
    return 2 if problems else 0
