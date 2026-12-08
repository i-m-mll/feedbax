"""Accept saved results that are out of date only because code changed, through the project's running backend.

A client of Studio, as a window is: it asks the Service for the project's backend and makes the calls a window makes.
It lives outside the `feedbax` package so that it does not change the source the installed Studio matches projects
against. Run it from a Feedbax checkout: `uv run python scripts/accept.py <project> <selector>... --reason <text>`.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from pydantic import JsonValue

from feedbax.bin.project_commands import CommandOutput, ProjectArgumentParser, UsageError
from feedbax.contracts.base import StrictModel

CLIENT = "cli"
"""The judgement's author. The CLI has no user identity, so it records the client, as Studio records ``Studio``."""


class Acceptance(StrictModel):
    variant: str
    step: str
    row: str
    label: str
    request_id: str | None
    disposition: Literal["accepted", "acceptable", "skipped", "refused"]
    """``acceptable`` is what a dry run reports for a result it would accept."""
    state: str | None
    """The result's validity: as read, or as the backend answered the Accept."""
    detail: str | None
    differences: list[JsonValue]


class AcceptanceReport(StrictModel):
    project_id: str
    revision: str
    items: list[Acceptance]


def configure_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", help="Write the report as JSON.")
    parser.add_argument("project_dir", type=Path, help="Project declaration file or directory.")
    parser.add_argument("runs", nargs="+", metavar="step[@row][:axis=value,...]")
    parser.add_argument("--reason", help="Why the code differences leave the results valid (required to accept).")
    parser.add_argument("--dry-run", action="store_true", help="List each selected result and what Accept would do.")
    parser.add_argument("--home", type=Path, help="Address the Studio of this home (default: the installed Studio).")
    parser.epilog = (
        "Exit codes:\n"
        "  0  Every acceptable selected result was accepted (or, with --dry-run, listed).\n"
        "  1  The backend refused an Accept, or a result is still out of date after it.\n"
        "  2  Invalid arguments or project, Studio is not running, or a selector matches no run."
    )


class _Refused(Exception):
    def __init__(self, code: str, detail: str, path: str) -> None:
        super().__init__(detail)
        self.code, self.detail, self.path = code, detail, path


@dataclass(frozen=True)
class _Backend:
    """The project's backend, as a window holds it: a client carrying the window's session."""

    project_id: str
    client: Any

    def call(self, method: str, route: str, **request: Any) -> Any:
        import httpx

        path = f"/api/projects/{quote(self.project_id, safe='')}{route}"
        try:
            response = self.client.request(method, path, **request)
        except httpx.HTTPError as error:
            raise _Refused("backend_failed", f"{method} {path}: {error!r}", path) from error
        if response.status_code != 200:
            raise _Refused("backend_refused", f"{method} {path}: HTTP {response.status_code} {response.text}", path)
        return response.json()


@contextmanager
def _backend(home: Path | None, root: Path, declaration: str | None) -> Iterator[_Backend]:
    """Open the project at ``root`` as a scripted window of the Studio at ``home``, held until the block exits."""
    import httpx

    from feedbax.desktop.control import TicketRefused, held_ticket
    from feedbax.desktop.release import addressed_home

    service = addressed_home(home).control / "service.sock"
    selected = {"project_folder": str(root)} if declaration is None else {"project_file": str(root / declaration)}
    try:
        with held_ticket(service, selected, client="feedbax accept", timeout=600) as ready:
            origin = ready["origin"]
            with httpx.Client(base_url=origin, headers={"Origin": origin}, timeout=120) as client:
                exchanged = client.post("/_desktop/exchange", headers={"X-Feedbax-Ticket": ready["ticket"]})
                if exchanged.status_code != 204:
                    raise _Refused(
                        "backend_refused", f"Studio refused the window session: HTTP {exchanged.status_code}",
                        str(root),
                    )
                yield _Backend(ready["project"]["id"], client)
    except (FileNotFoundError, ConnectionRefusedError) as error:
        raise _Refused("studio_not_running", f"Studio is not running at {addressed_home(home).state}.", str(service)) from error
    except TicketRefused as error:
        raise _Refused(f"ticket_{error.fault}", f"Studio refused to open the project: {error.fault}", str(root)) from error


def _kind(reason: dict) -> str:
    """A validity reason's kind; the wire leaves out a ``kind`` that has its default."""
    if "kind" in reason:
        return reason["kind"]
    if "basis" in reason:
        return "code"
    if "differences" in reason:
        return "environment"
    return "input" if "role" in reason else "file"


def _tagged(difference: dict) -> dict:
    return {"kind": "source" if "path" in difference else "registry", **difference}


def _code_differences(validity: dict) -> list[dict]:
    """The code differences an Accept must name: every one the result's current reasons list, as Studio's Accept."""
    if validity["state"] == "current":
        return []
    return [
        _tagged(difference) for reason in validity.get("reasons", ()) if "basis" in reason
        for difference in reason["differences"]
    ]


def _run_id(key: dict) -> tuple[str, str, str]:
    return key["variant"], key["step"], key["row"]


def _results(runs: dict) -> dict[tuple[str, str, str], dict[str, dict]]:
    """The saved results of each run, by request id: its Train result, evaluation, analysis and element results."""
    found: dict[tuple[str, str, str], dict[str, dict]] = {}

    def add(key: dict, result: dict | None, request_id: str | None = None) -> None:
        if result and result.get("validity"):
            request = request_id or result["request_id"]
            found.setdefault(_run_id(key), {})[request] = {"request_id": request, "validity": result["validity"]}

    window_map = runs.get("window_map") or {}
    for row in runs.get("rows", ()):
        add(row["key"], row.get("result"))
    for row in window_map.get("evaluations", ()):
        add(row["key"], row.get("result"), row["request_id"])
    for row in window_map.get("rows", ()):
        add(row["key"], (row.get("light") or {}).get("result"))
    for element in window_map.get("analysis_elements", ()):
        for request in element["requests"]:
            add(element["key"], request.get("result"))
    return found


def _names(row: dict) -> dict[str, set[str]]:
    """Each axis of a run and the values a selector may name it by, as ``feedbax run`` reads them."""
    from feedbax.contracts.project_sweep import SweepCoordinate, coordinate_text

    return {
        axis: {
            coordinate["axis_value"], coordinate["value_id"],
            coordinate_text(SweepCoordinate(coordinate["value_id"], coordinate.get("label"), coordinate.get("value"))),
        }
        for axis, coordinate in row.get("coordinates", {}).items()
    }


def _judged(
    backend: _Backend, revision: str, run: dict, result: dict, reason: str | None,
) -> Acceptance:
    variant, step, row = _run_id(run["key"])
    label = run.get("label") or run["name"]
    validity = result["validity"]
    differences = _code_differences(validity)
    item = dict(
        variant=variant, step=step, row=row, label=label, request_id=result["request_id"],
        state=validity["state"], differences=differences,
    )
    if validity["state"] == "current":
        return Acceptance(**item, disposition="skipped", detail="current")
    if not differences:
        kinds = sorted({_kind(reason) for reason in validity.get("reasons", ())})
        detail = f"out of date for {', '.join(kinds)}, not code" if kinds else "out of date; check it, not accept"
        return Acceptance(**item, disposition="skipped", detail=detail)
    if reason is None:
        return Acceptance(**item, disposition="acceptable", detail=None)
    body = {
        "revision": revision, "request_id": result["request_id"], "receipt": validity["receipt"],
        "differences": differences, "who": CLIENT, "why": reason,
    }
    try:
        answered = backend.call("POST", "/result-validity/accept", json=body)
    except _Refused as error:
        return Acceptance(**item, disposition="refused", detail=error.detail)
    return Acceptance(**item | {"state": answered["state"]}, disposition="accepted", detail=None)


def _accept(backend: _Backend, selectors: list, reason: str | None) -> AcceptanceReport:
    from feedbax.contracts.result_address import selects

    revision = backend.call("GET", "")["revision"]
    structure = backend.call("GET", "/plan-structure", params={"revision": revision})
    addresses = [*structure["window_map"]["steps"], *structure.get("pending", ())]
    steps = {address.name for _, address in selectors}
    runs_of: dict[str, list[tuple[dict, dict]]] = {}
    for variant, step in dict.fromkeys((a["variant"], a["step_id"]) for a in addresses if a["step_id"] in steps):
        runs = backend.call("GET", "/step-runs", params={"revision": revision, "variant": variant, "step": step})
        results = _results(runs)
        runs_of.setdefault(step, []).extend(
            (row, results.get(_run_id(row["key"]), {})) for row in runs["window_map"]["rows"]
            if row["key"]["step"] == step
        )
    chosen: dict[tuple[str, str, str], tuple[dict, dict]] = {}
    for text, address in selectors:
        matches = [
            (run, results) for run, results in runs_of.get(address.name, ())
            if (address.row is None or run["key"]["row"] == address.row) and selects(address.labels, _names(run))
        ]
        if not matches:
            raise _Refused("unknown_run", f"No saved runs match {text!r}.", text)
        chosen.update((_run_id(run["key"]), (run, results)) for run, results in matches)
    items = []
    for run, results in chosen.values():
        if not results:
            variant, step, row = _run_id(run["key"])
            items.append(Acceptance(
                variant=variant, step=step, row=row, label=run.get("label") or run["name"], request_id=None,
                disposition="skipped", state=None, detail="no saved result", differences=[],
            ))
        items.extend(_judged(backend, revision, run, result, reason) for result in results.values())
    return AcceptanceReport(project_id=backend.project_id, revision=revision, items=items)


def _difference_text(difference: dict) -> str:
    if difference["kind"] == "source":
        return f"{difference['path']['scope']}:{difference['path']['path']} {difference['status']}"
    return f"{difference['before']['family']}:{difference['before']['key']} registry"


def run(args: argparse.Namespace, output: CommandOutput) -> int:
    from feedbax.contracts.project_io import locate_text_project
    from feedbax.contracts.result_address import ResultAddress

    if args.reason is None and not args.dry_run:
        output.error("invalid_arguments", "--reason is required to accept.", path="--reason", address="--reason")
        return 2
    selectors = []
    for text in args.runs:
        try:
            address = ResultAddress.parse(text)
        except ValueError as error:
            output.error("unknown_run", str(error), path=text, address=text)
            return 2
        if address.card is not None:
            output.error("unknown_run", f"{text!r} names an element; select a step's runs.", path=text, address=text)
            return 2
        selectors.append((text, address))
    try:
        root, declaration = locate_text_project(args.project_dir)
        with _backend(args.home, root, declaration) as backend:
            report = _accept(backend, selectors, None if args.dry_run else args.reason)
    except _Refused as error:
        output.error(error.code, error.detail, path=error.path, address=error.path)
        return 2
    except (OSError, ValueError) as error:
        output.failure(error, path=args.project_dir)
        return 2
    if output.json:
        output.response(report, exclude_unset=False)
    for item in report.items:
        place = f"{item.step}@{item.row}" + (f" ({item.label})" if item.label != item.row else "")
        if item.variant != "default":
            place = f"{item.variant}/{place}"
        output.write(f"{place} {item.request_id or '-'} {item.disposition}"
                     + (f" {item.state}" if item.disposition == "accepted" else "")
                     + (f": {item.detail}" if item.detail else ""))
        for difference in item.differences if item.disposition in ("accepted", "acceptable") else ():
            output.write(f"  {_difference_text(difference)}")
    return int(any(
        item.disposition == "refused" or (item.disposition == "accepted" and item.state != "current")
        for item in report.items
    ))


def main(argv: Sequence[str] | None = None) -> int:
    parser = ProjectArgumentParser(
        prog="scripts/accept.py", description=__doc__.splitlines()[0], exit_on_error=False, allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    configure_parser(parser)
    try:
        args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    except (argparse.ArgumentError, UsageError) as error:
        parser.print_usage(sys.stderr)
        print(f"{parser.prog}: error: {error}", file=sys.stderr)
        return 2
    return run(args, CommandOutput("accept", json=args.json))


if __name__ == "__main__":
    raise SystemExit(main())
