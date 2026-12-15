"""List the help ids that have no help text or the catalogue entries that name nothing, or apply help edited in Studio."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from feedbax.bin.project_commands import CommandBackend, CommandOutput


def _written(output: CommandOutput, lines: Sequence[str]) -> None:
    """``lines``, one per line, or with ``--json`` as one JSON array."""
    if output.json:
        print(json.dumps(list(lines)), file=output.stdout)
        return
    for line in lines:
        output.write(line)


def run(args: argparse.Namespace, output: CommandOutput, backend: CommandBackend) -> int:
    from feedbax.bin.project_commands import loaded_application
    from feedbax.contracts.refusal import HelpEditRefused, HelpNotEditable, Place, Refused, UnknownSelector
    from feedbax.help import HelpApplyError, apply_pending_help, catalogue_status, pending_path

    if args.help_command == "apply":
        if (pending := pending_path()) is None:
            raise Refused(HelpNotEditable())
        try:
            written = apply_pending_help(pending, [(backend.cwd / checkout.expanduser()).resolve() for checkout in args.checkouts])
        except HelpApplyError as error:
            raise Refused(HelpEditRefused(detail=str(error))) from error
        _written(output, [str(path) for path in written])
        return 0

    status = catalogue_status(loaded_application(backend).bundle)
    if args.package is not None and args.package not in status:
        raise Refused(UnknownSelector(
            detail=f"no loaded package {args.package!r}; loaded: {', '.join(status)}", at=Place(path=args.package),
        ))
    roots = [args.package] if args.package is not None else list(status)
    ids = sorted(id for root in roots for id in status[root][0 if args.help_command == "missing" else 1])
    _written(output, ids)
    return int(args.help_command == "stale" and bool(ids))
