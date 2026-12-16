"""Compare two outputs of the project's results, variable by variable, in the project's backend."""

from __future__ import annotations

import argparse
from contextlib import ExitStack

from feedbax.contracts.comparison import Comparison
from feedbax.planner.project_plan import ElementKey, RunKey

from .project_commands import CommandBackend, CommandOutput

type Key = RunKey | ElementKey


def _resolved(backend: CommandBackend, args: argparse.Namespace) -> tuple[str, list[tuple[Key, str, str, str]]]:
    """The project's id, and the result, output role and output name each argument names, with the argument."""
    from feedbax.contracts.refusal import AddressNamesNothing, Place, Refused, UnknownAddress

    from .project_plan import _addressed, _targets

    parsed = []
    for text in args.outputs:
        address, _, output = text.partition("#")
        role, _, name = output.partition("/")
        if not address or not role or not name:
            raise Refused(UnknownAddress(
                detail=f"{text!r} is not of the form address#role/name, as `feedbax result outputs` lists an output.",
                at=Place(path=text),
            ))
        parsed.append((text, address, role, name))
    settled = backend.compile_steps(args.project_dir, [address for _, address, _, _ in parsed])
    resolved = []
    for text, address, role, name in parsed:
        targets = _targets(settled.plan, [address], None, backend.state.project_folders.regions)
        at = {(variant, target.card) for variant, listed in (targets or {}).items() for target in listed}
        keys = [
            node.key for node in (*settled.plan.runs_of(at), *settled.plan.elements_of(at))
            if _addressed(node.key, targets, settled.plan)
        ]
        if not keys:
            raise Refused(AddressNamesNothing(address=address, at=Place(path=text)))
        if len(keys) > 1:
            raise Refused(UnknownAddress(
                detail=f"{address} names {len(keys)} results; name one with @row or :label=value.", at=Place(path=text),
            ))
        resolved.append((keys[0], role, name, text))
    return settled.project_id, resolved


def run(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from feedbax.comparison import compare

    project_id, outputs = _resolved(backend, args)
    with ExitStack() as opened:
        datasets = [
            opened.enter_context(backend.state.result_keeping.open_output(project_id, key, role, name, address=text))
            for key, role, name, text in outputs
        ]
        comparison = compare(
            *datasets, rename=dict(args.map), ignore=args.ignore, tolerance=args.tolerance, bounds=args.bounds,
        )
    if output.json:
        output.response(comparison, exclude_unset=False)
    else:
        _write(comparison, output)
    return int(not comparison.passed)


def _number(value: float | None) -> str:
    return "" if value is None else f"{value:.3e}"


def _write(comparison: Comparison, output: CommandOutput) -> None:
    for item in comparison.dimensions:
        how = f"by {', '.join(item.coordinates)}" if item.by == "coordinates" else "by position"
        output.write(f"dimension {item.name}: {item.members} members matched {how}")
    for item in comparison.dropped:
        output.write(f"dimension {item.name}: size one in the {item.side} output only, dropped")
    for problem in comparison.problems:
        output.write(f"problem: {problem}")
    output.write("FIELD\tKIND\tCELLS\tMAX ABSOLUTE\tSCALE\tRELATIVE\tTOLERANCE\tSCALED BY\tAT\tRESULT")
    for item in comparison.fields:
        at = ",".join(f"{dim}={member}" for dim, member in item.cell.items())
        output.write(
            f"{item.label}\t{item.kind or ''}\t{item.cells}\t{_number(item.max_absolute)}\t{_number(item.scale)}"
            f"\t{_number(item.relative)}\t{_number(item.tolerance)}\t{item.scaled_by or ''}\t{at}"
            f"\t{'ok' if item.passed else 'differs'}"
        )
        for problem in item.problems:
            output.write(f"  {item.label}: {problem}")
    verdict = "agree" if comparison.passed else "differ"
    output.write(f"The outputs {verdict} at a relative tolerance of {comparison.tolerance:g}.")
