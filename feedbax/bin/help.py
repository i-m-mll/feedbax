"""List the help ids that have no help text or the catalogue entries that name nothing, or apply help edited in Studio."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="feedbax help", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, summary in (
        ("missing", "Print each declared help id with no help, one per line."),
        ("stale", "Print each catalogue entry that names no loaded declaration, port or parameter; exit 1 if any."),
    ):
        command = commands.add_parser(name, help=summary, description=summary)
        command.add_argument("--package", help="only this root package's catalogue, such as feedbax or rlrmp3")
    summary = "Write the help edited in a Studio home into the catalogues of checkouts, and empty its pending edits."
    apply = commands.add_parser("apply", help=summary, description=summary)
    apply.add_argument("--home", type=Path, required=True, help="the Studio home the edits were saved in (dev.sh --home)")
    apply.add_argument("checkouts", type=Path, nargs="+", help="the checkouts whose catalogues take the edits")
    args = parser.parse_args(argv)

    if args.command == "apply":
        from feedbax.desktop.release import AppPaths
        from feedbax.help import PENDING_FILE, HelpApplyError, apply_pending_help

        pending = AppPaths.resolve(instance_root=args.home.expanduser().resolve()).state / PENDING_FILE
        try:
            written = apply_pending_help(pending, [checkout.expanduser().resolve() for checkout in args.checkouts])
        except HelpApplyError as error:
            print(f"feedbax help apply: {error}", file=sys.stderr)
            return 1
        for path in written:
            print(path)
        return 0

    from feedbax.application.composition import load_application
    from feedbax.help import catalogue_status

    status = catalogue_status(load_application().bundle)
    if args.package is not None and args.package not in status:
        parser.error(f"no loaded package {args.package!r}; loaded: {', '.join(status)}")
    roots = [args.package] if args.package is not None else list(status)
    ids = sorted(id for root in roots for id in status[root][0 if args.command == "missing" else 1])
    for id in ids:
        print(id)
    return int(args.command == "stale" and bool(ids))
