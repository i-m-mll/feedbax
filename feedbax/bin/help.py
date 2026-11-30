"""List the help ids that have no help text, or the catalogue entries that name nothing."""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="feedbax help", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, summary in (
        ("missing", "Print each declared help id with no help, one per line."),
        ("stale", "Print each catalogue entry that names no loaded declaration, port or parameter; exit 1 if any."),
    ):
        command = commands.add_parser(name, help=summary, description=summary)
        command.add_argument("--package", help="only this root package's catalogue, such as feedbax or rlrmp3")
    args = parser.parse_args(argv)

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
