"""Connect, show or disconnect Studio's RunPod account, through the running Studio service."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from getpass import getpass
from pathlib import Path
import sys
from typing import TYPE_CHECKING

from pydantic import SecretStr

from feedbax.contracts.jobs import (
    RunPodAccount, RunPodAccountFacts, RunPodAccountProblem, RunPodKeyMethod, RunPodMachine, RunPodMachineOffer,
)

if TYPE_CHECKING:
    from feedbax.desktop.remote_control import RemoteRunsClient

CONSOLE_KEYS = "https://console.runpod.io/user/settings"

_ROUTES = {"account": "the account (GET /v2/account)", "balance": "the balance (GET /v2/billing/balance)"}


def _problem(problem: RunPodAccountProblem) -> str:
    match problem.problem:
        case "rejected":
            return "RunPod does not accept this key."
        case "refused":
            return f"The key lacks the permission to read {_ROUTES[problem.route or 'account']}."
        case "unreachable":
            return "RunPod did not answer. Try again."
        case "unexpected":
            return "RunPod answered in a form Studio does not read."
        case "expired":
            return "The checked key is no longer held. Connect again."
        case "keychain":
            return "The Keychain refused Studio's RunPod key."
        case "machines_open":
            return "A machine on this account is not yet off. Close it first."


def _usd(microusd: int) -> str:
    return f"US${microusd / 1_000_000:,.2f}"


def _account_lines(facts: RunPodAccountFacts) -> list[str]:
    return [f"Account  {facts.email or 'no email on file'}", f"Balance  {_usd(facts.balance_microusd)}"]


def _status_lines(account: RunPodAccount) -> list[str]:
    if account.state == "none":
        return ["Not connected"] + ([_problem(account.problem)] if account.problem else [])
    lines = ["Connected"]
    if account.account is not None:
        lines += _account_lines(account.account)
    if account.problem is not None:
        lines.append(_problem(account.problem))
    return lines


def _read_key() -> str:
    if sys.stdin.isatty():
        print(f"Create an API key at {CONSOLE_KEYS} and paste it.", file=sys.stderr)
        return getpass("RunPod API key: ")
    return sys.stdin.read()


def _confirm() -> bool:
    try:
        with open("/dev/tty") as terminal:
            print("Connect this account? [y/N] ", end="", file=sys.stderr, flush=True)
            return terminal.readline().strip().lower() in ("y", "yes")
    except OSError:
        return False


def _dollars(text: str) -> int:
    try:
        value = Decimal(text.removeprefix("$"))
    except InvalidOperation:
        raise argparse.ArgumentTypeError(f"{text} is not an amount in US dollars.") from None
    microusd = value * 1_000_000
    if not value.is_finite() or microusd <= 0 or microusd != microusd.to_integral_value():
        raise argparse.ArgumentTypeError(f"{text} is not a positive amount in US dollars.")
    return int(microusd)


def _offer_lines(offers: Sequence[RunPodMachineOffer]) -> list[str]:
    rows = [(offer.name, f"{offer.memory_gb} GB", f"{_usd(offer.hourly_microusd)}/h", offer.stock.title(), offer.gpu)
            for offer in offers]
    widths = [max(len(row[column]) for row in rows) for column in range(4)] if rows else []
    return ["  ".join([*(cell.ljust(width) for cell, width in zip(row[:4], widths)), row[4]]) for row in rows]


def _machines(client: RemoteRunsClient, args: argparse.Namespace) -> int:
    from feedbax.jobs import JobConflict
    from feedbax.orchestration.session import ProviderUnreachable

    try:
        offers = client.runpod_machine_offers().offers
    except JobConflict as error:
        print(error, file=sys.stderr)
        return 1
    except ProviderUnreachable:
        print("RunPod did not answer. Try again.", file=sys.stderr)
        return 1
    if args.add is None:
        if args.hourly is not None or args.maximum is not None or args.label is not None:
            print("--hourly, --maximum and --label describe a machine to --add.", file=sys.stderr)
            return 1
        print("\n".join(_offer_lines(offers)) if offers else "RunPod offers no machine on this release's CUDA version.")
        return 0
    offer = next((offer for offer in offers if args.add in (offer.gpu, offer.name)), None)
    if offer is None:
        print(f"RunPod offers no {args.add} machine on this release's CUDA version.", file=sys.stderr)
        return 1
    if args.hourly is not None and args.hourly < offer.hourly_microusd:
        print(f"RunPod lists {offer.name} at {_usd(offer.hourly_microusd)} an hour, above --hourly.", file=sys.stderr)
        return 1
    added = client.add_runpod_machine(RunPodMachine(
        label=args.label or offer.name, gpu=offer.gpu, hourly_microusd=args.hourly or offer.hourly_microusd,
        maximum_microusd=args.maximum,
    ))
    print(f"Added {added.machine}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="feedbax runpod", description=__doc__)
    instance = argparse.ArgumentParser(add_help=False)
    instance.add_argument("--home", type=Path, help="the Studio instance root of a fixture install")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", parents=[instance], help="Show the connected account.")
    connect = commands.add_parser(
        "connect", parents=[instance], help="Check a pasted API key, show its account and keep it.",
        description="Read an API key from a hidden prompt, or from stdin when it is not a terminal.",
    )
    connect.add_argument("--yes", action="store_true", help="keep the checked key without asking")
    commands.add_parser("disconnect", parents=[instance], help="Forget the key and stop offering RunPod machines.")
    machines = commands.add_parser(
        "machines", parents=[instance], help="List the GPU types RunPod offers for a machine, or add one.",
        description="List the GPU types RunPod offers on the release's CUDA version, with memory, price and stock.",
    )
    machines.add_argument("--add", metavar="GPU", help="add a machine of this GPU type, by name or RunPod identifier")
    machines.add_argument("--hourly", type=_dollars, metavar="USD", help="the most an hour may cost; the listed price by default")
    machines.add_argument("--maximum", type=_dollars, metavar="USD", help="the most one approval may spend; one hour by default")
    machines.add_argument("--label", help="the machine's name; the GPU's name by default")
    args = parser.parse_args(argv)

    from feedbax.desktop.release import AppPaths
    from feedbax.desktop.remote_control import RemoteRunsClient
    from feedbax.jobs import JobConflict
    from feedbax.orchestration.session import SessionError

    paths = AppPaths.resolve(instance_root=args.home.expanduser().resolve() if args.home else None)
    client = RemoteRunsClient(paths.control / "service.sock")
    try:
        if args.command == "status":
            account = client.runpod_account()
            if account is None:
                print("This Studio cannot connect a RunPod account.", file=sys.stderr)
                return 1
            print("\n".join(_status_lines(account)))
            return 0
        if args.command == "machines":
            return _machines(client, args)
        if args.command == "disconnect":
            outcome = client.disconnect_runpod_account()
            if outcome.problem is not None:
                print(_problem(outcome.problem), file=sys.stderr)
                return 1
            print("Not connected")
            return 0
        key = _read_key().strip()
        if not key:
            print("No key was given.", file=sys.stderr)
            return 1
        checked = client.check_runpod_account(RunPodKeyMethod(method="api_key", key=SecretStr(key)))
        del key
        if isinstance(checked, RunPodAccountProblem):
            print(_problem(checked), file=sys.stderr)
            return 1
        print("\n".join(_account_lines(checked.account)))
        if not args.yes and not _confirm():
            print("Not connected", file=sys.stderr)
            return 1
        outcome = client.connect_runpod_account(checked.candidate)
        if outcome.problem is not None:
            print(_problem(outcome.problem), file=sys.stderr)
            return 1
        print("Connected")
        return 0
    except JobConflict:
        print("This Studio cannot connect a RunPod account.", file=sys.stderr)
        return 1
    except SessionError:
        print("Studio is not running.", file=sys.stderr)
        return 1
