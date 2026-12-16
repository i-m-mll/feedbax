"""Plan an authored text project and read its saved status."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Collection, Mapping
from dataclasses import replace
import os
from pathlib import Path
from typing import TYPE_CHECKING

from feedbax.bin.project_commands import CommandBackend, CommandOutput, file_unavailable

from feedbax._atomic import write_bytes_atomic
from feedbax.contracts.project_io import (
    PROJECT_DECLARATION_SUFFIX,
    PROJECT_FILE_FAMILIES,
    STUDIO_PATCH_JOURNAL_FILENAME,
    STUDIO_PRESENTATION_FILENAME,
    STUDIO_WRITE_LOCK_FILENAME,
    ProjectReadError,
    TextProject,
    project_declaration_name,
)
from feedbax.planner.project_plan import (
    ElementChange,
    ElementKey,
    PlanRequests,
    ProjectPlan,
    RunKey,
    diff_plan_requests,
)
from feedbax.planner.plan_requests import (
    dump_plan_requests,
    load_plan_requests,
    run_key,
    select_plan_requests,
)
from feedbax.contracts.project_resolution import ProjectDiagnostic
from feedbax.contracts.project_sweep import DEFAULT_SWEEP_ROW
from feedbax.contracts.result_address import (
    AddressProblem, ResultAddress, ResultTarget, parse_labels, plain_row, project_holders, row_names, row_selector,
    selects,
)
from feedbax.contracts.stored_regions import StoredRegionResolver

if TYPE_CHECKING:
    from feedbax.application.bundle import ApplicationRegistryBundle
    from feedbax.contracts.refusal import RunNamer


def _address(key: RunKey | ElementKey, plan: ProjectPlan) -> str:
    """The result's address as the commands take it: `card[/element][@row][:selector]`, then the variant when not the
    default. A row whose id is not plain is named by its coordinates in the selector, and a mapped request by its
    member id; one the plan no longer has, by its step alone."""
    run = run_key(key)
    row = plan.row(run)
    selector = row_selector(run.row, row.axis_keys, row.coordinates) if row is not None else None
    address = str(ResultTarget(
        run.step, key.name if isinstance(key, ElementKey) else None,
        None if run.row == DEFAULT_SWEEP_ROW or selector is not None or not plain_row(run.row) else run.row,
        (*(selector or ()), *(parse_labels(key.member) if isinstance(key, ElementKey) and key.member else ())),
    ))
    return address if run.variant == DEFAULT_SWEEP_ROW else f"{address} --variant {run.variant}"


def run_namer(plan: ProjectPlan) -> RunNamer:
    """Each run named as `feedbax status` names it in ``plan``, which the command already holds: nothing compiles."""
    return lambda place: _address(RunKey(place.variant or plan.variants[0], place.step or "", place.row or ""), plan)


type _Targets = Mapping[str, tuple[ResultTarget, ...]] | None


def _targets(
    plan: ProjectPlan, addresses: list[str], variants: tuple[str, ...] | None, regions: StoredRegionResolver,
) -> _Targets:
    """Each variant's resolved targets of ``addresses``, None when none are given; refused when one names nothing."""
    from feedbax.contracts.refusal import Place, Refused, UnknownAddress

    if not addresses:
        return None
    scope = [variant for variant in variants or plan.variants if variant in plan.variant_projects]
    targets: dict[str, list[ResultTarget]] = {}
    for text in addresses:
        try:
            address = ResultAddress.parse(text)
        except ValueError as error:
            raise Refused(UnknownAddress(detail=str(error), at=Place(path=text))) from error
        problems = []
        for variant in scope:
            project = plan.variant_projects[variant]
            resolved = project_holders(project, regions=regions).resolve(address, project.steps)
            if isinstance(resolved, AddressProblem):
                problems.append(resolved)
            else:
                targets.setdefault(variant, []).append(resolved)
        if len(problems) == len(scope):
            raise Refused(UnknownAddress(detail=problems[0].detail, at=Place(path=text)))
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


def _read_baseline(
    path: Path, registries: ApplicationRegistryBundle,
) -> tuple[PlanRequests, tuple[str, ...] | None]:
    try:
        return load_plan_requests(path.read_bytes(), registries)
    except (ValueError, RecursionError) as error:
        raise ProjectReadError(path, str(error)) from error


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
    steps: Collection[tuple[str, str]] | None = None,
) -> list[ProjectDiagnostic]:
    """Write, and return, the Problems of ``variants`` and of ``steps``, or of every step, and those of no step."""
    problems = [
        problem
        for problem in plan.diagnostics
        if (variants is None or problem.variant is None or problem.variant in variants)
        and (steps is None or problem.step is None or any(
            problem.step == step and problem.variant in (None, variant) for variant, step in steps
        ))
    ]
    for problem in problems:
        output.diagnostic(problem, declaration=declaration)
    return problems


def write_row_problems(
    output: CommandOutput, plan: ProjectPlan, variants: tuple[str, ...] | None,
    steps: Collection[tuple[str, str]] | None = None,
) -> None:
    """Write each Problem that keeps a planned row from running, as the window map lists it."""
    from feedbax.web.services.project_plan import row_problems

    for problem in row_problems(plan, variants, steps):
        output.row_problem(problem)


def run_plan(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    try:
        return _plan(args, output, backend)
    except OSError as error:
        raise file_unavailable(error, args.project_dir) from error


def _plan(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    folders = backend.state.project_folders
    variants = _variants(args.variant)
    out, check = (backend.cwd / path if path is not None else None for path in (args.out, args.check))
    captured = None
    if out is not None or check is not None:
        captured = backend.captured_plan(args.project_dir, status=output.status)
        settled = captured.settled
    else:
        settled = backend.compile_steps(args.project_dir, args.addresses, variants=variants, status=output.status)
    plan = settled.plan
    current = PlanRequests.from_plan(plan)
    if captured is not None and current.source_index is not None:
        current = replace(current, source_index=replace(current.source_index, externals=captured.externals))
    known_variants = set(plan.variants)
    before = None
    if check is not None:
        before, saved_variants = _read_baseline(check, folders.registries)
        if (
            saved_variants is not None
            and variants is not None
            and set(variants) - set(saved_variants)
        ):
            raise ProjectReadError(check, "the saved Plan excludes a requested variant")
        variants = variants if variants is not None else saved_variants
        known_variants.update(saved_variants or ())
        known_variants.update(run_key(key).variant for key in before.entries)
    _validate_variants(settled.project_root, variants, known_variants)
    targets = _targets(plan, args.addresses, variants, folders.regions)
    steps = None if captured is not None or targets is None else frozenset(
        at for variant, found in targets.items() for target in found for at in plan.closure((variant, target.card))
    )
    scoped = select_plan_requests(current, variants)
    problems = write_diagnostics(
        output, plan, variants, declaration=project_declaration_name(settled.configuration.project), steps=steps,
    )
    write_row_problems(output, plan, variants, steps)
    changes: Mapping[RunKey | ElementKey, ElementChange] = {}
    if before is not None:
        before = select_plan_requests(before, variants)
        try:
            changes = diff_plan_requests(before, scoped)
        except ValueError as error:
            raise ProjectReadError(check, str(error)) from error
    elif not output.json:
        for key, request in scoped.entries.items():
            if _addressed(key, targets, plan) is not None:
                output.write(f"{_address(key, plan)} {request.request_id}")

    if out is not None and captured is not None and not problems:
        destination = _output_path(
            out, captured.text, {settled.project_root / name for name in captured.externals},
        )
        write_bytes_atomic(destination, dump_plan_requests(current, variants))

    if output.json:
        from feedbax.contracts.jobs import StudioPlanReviewEntry
        from feedbax.web.services.project_plan import ProjectPlanRead, plan_request_address
        from feedbax.web.services.value_sources import PlanSourceNames

        result = ProjectPlanRead.without_history(settled).response(
            include_window_map=True, variants=variants, steps=steps,
        )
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


def _status_cell(text: str) -> str:
    return text.replace("\r", r"\r").replace("\n", r"\n").replace("\t", r"\t")


def run_status(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from feedbax.contracts.jobs import JobStatus
    from feedbax.contracts.refusal import AddressNamesNothing, Place, Refused
    from feedbax.web.services.project_plan import TrainRowHistory

    jobs = backend.state.job_service
    variants = _variants(args.variant)
    try:
        view = backend.read_project(args.project_dir, args.addresses, variants=variants, status=output.status)
        plan = view.settled.plan
        _validate_variants(view.settled.project_root, variants, set(plan.variants))
        targets = _targets(plan, args.addresses, variants, backend.state.project_folders.regions)
        problems = write_diagnostics(
            output, plan, variants, declaration=project_declaration_name(view.settled.configuration.project),
            steps=view.steps,
        )
    except OSError as error:
        raise file_unavailable(error, args.project_dir) from error

    if output.json:
        output.response(view.response(
            include_window_map=True, variants=variants, evaluation_tasks=jobs.registries.python_tasks,
        ))
        return 2 if problems else 0

    if not view.jobs.host_answered:
        print(f"feedbax status: no Host answers at {jobs.host.root}. Only results in the Store are shown.", file=output.stderr)
    named_problems: dict[tuple[str | None, str | None, str | None], list[str]] = defaultdict(list)
    for problem in view.window_map(variants=variants).problems:
        named_problems[problem.at.variant, problem.at.step, problem.at.row].append(problem.text(output.namer))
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
        raise Refused(AddressNamesNothing(address=str(unselected[0]), at=Place(path=str(unselected[0]))))
    return 2 if problems else 0
