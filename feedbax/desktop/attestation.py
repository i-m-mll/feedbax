"""Challenge the installed native authenticator, and approve machine spending per quote or within a budget."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import subprocess
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import Field

from feedbax.contracts.base import StrictModel
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.jobs import (
    StudioMachineQuote, StudioSpending, StudioSpendingBudget, StudioSpendingChange, StudioSpendingEveryRun,
    StudioSpendingGrant,
)
from feedbax._private_json import read_private_json, write_private_json
from feedbax.job_requests import JobConflict
from feedbax.orchestration.session import SessionAuthorization, SessionError, SessionRequest
from feedbax.web.services.remote_runs import SessionSpend, SpendSettled

_METHOD = "macos-touch-id"
_BUDGET_METHOD = "macos-touch-id-budget"
_EVIDENCE_VERSION = "feedbax.studio.machine.v1"
_GRANT_VERSION = "feedbax.studio.spending-grant.v1"
_LEDGER_BYTES = 1 << 20

Hex64 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


def _native_proof(launcher: Path, challenge: str, reason: str) -> str:
    try:
        result = subprocess.run(
            [launcher, "service", "attest-machine"],
            input=json.dumps({"challenge": challenge, "reason": reason}),
            text=True, capture_output=True, check=True, timeout=50,
            env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin"},
        )
        evidence = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        raise SessionError("Touch ID was cancelled or is unavailable.") from error
    if not isinstance(evidence, dict) or set(evidence) != {"challenge"} or not isinstance(
        proof := evidence["challenge"], str
    ):
        raise SessionError("Studio received invalid Touch ID evidence.")
    return proof


def _usd(microusd: int) -> str:
    dollars, fraction = divmod(microusd, 1_000_000)
    cents = f"{fraction:06d}".rstrip("0").ljust(2, "0")
    return f"US${dollars}.{cents}"


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


class _Grant(StrictModel):
    id: UUID
    budget_microusd: int = Field(gt=0)
    expires_at_ms: int = Field(gt=0)
    challenge: Hex64
    signature: Hex64


def _grant_fields(grant_id: UUID, budget_microusd: int, expires_at_ms: int, operator: str) -> dict[str, object]:
    return {
        "id": str(grant_id), "operator": operator, "method": _METHOD,
        "budget_microusd": budget_microusd, "expires_at_ms": expires_at_ms,
    }


class _Charge(StrictModel):
    """A machine admitted under the budget: its ceiling is held until it finishes, then its cost counts."""

    session_id: UUID
    ceiling_microusd: int = Field(ge=0)
    spent_microusd: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    source: Literal["billed", "estimated"] | None = Field(default=None, exclude_if=lambda value: value is None)


class _Ledger(StrictModel):
    schema_id: Literal["feedbax.studio.spending.v1"] = "feedbax.studio.spending.v1"
    grant: _Grant | None = Field(default=None, exclude_if=lambda value: value is None)
    """The budget the owner approved with Touch ID; without one, every quote needs Touch ID."""
    charges: tuple[_Charge, ...] = Field(default=(), exclude_if=lambda value: not value)


def _unbound(_session: UUID) -> SessionSpend:
    raise SessionError("Studio cannot read machine spending.")


class DesktopApproval:
    """Approve machine quotes with Touch ID, one by one or within a budget the owner granted with Touch ID.

    ``spend`` reports what an admitted machine has spent; the app binds it to its owner of remote runs.
    """

    quote_seconds = 300
    """How long a machine quote may wait for approval, which can include the owner's Touch ID."""

    def __init__(
        self, key_path: Path, launcher: Path, *,
        native_proof: Callable[[Path, str, str], str] = _native_proof,
        clock_ms: Callable[[], int] = _now_ms,
    ) -> None:
        try:
            record = read_private_json(key_path)
        except FileNotFoundError:
            record = {"key": secrets.token_hex(32)}
            write_private_json(key_path, record)
        encoded = record.get("key")
        if not isinstance(encoded, str) or len(encoded) != 64:
            raise ValueError("Invalid Studio machine authorization key.")
        self._key = bytes.fromhex(encoded)
        if len(self._key) != 32:
            raise ValueError("Invalid Studio machine authorization key.")
        self._ledger_path = key_path.with_name("studio-spending.json")
        self._operator = f"macos-user:{os.getuid()}"
        self._launcher = launcher
        self._native_proof = native_proof
        self._clock_ms = clock_ms
        self._prompt = Lock()
        self._ledger_lock = Lock()
        self.spend: Callable[[UUID], SessionSpend] = _unbound

    def _signature(self, fields: dict[str, object], challenge: str, *, schema: str = _EVIDENCE_VERSION) -> str:
        message = canonical_json_v2_bytes({"schema": schema, "challenge": challenge, "authorization": fields})
        return hmac.digest(self._key, message, "sha256").hex()

    def _touch_id(self, subject: dict[str, object], reason: str) -> str:
        """Ask for Touch ID over ``subject``; return the challenge the owner approved."""
        challenge = hashlib.sha256(canonical_json_v2_bytes({
            "nonce": secrets.token_hex(32), "subject": subject,
        })).hexdigest()
        if not self._prompt.acquire(blocking=False):
            raise SessionError("Another machine approval is waiting for Touch ID.")
        try:
            proof = self._native_proof(self._launcher, challenge, reason)
        finally:
            self._prompt.release()
        if not proof.isascii() or not hmac.compare_digest(proof, challenge):
            raise SessionError("Touch ID evidence belongs to a different approval.")
        return challenge

    def _authorization(self, fields: dict[str, object], challenge: str) -> SessionAuthorization:
        return SessionAuthorization.model_validate(fields | {
            "evidence": f"{_EVIDENCE_VERSION}:{challenge}:{self._signature(fields, challenge)}",
        })

    def _granted(self, grant: _Grant) -> bool:
        return hmac.compare_digest(grant.signature, self._signature(
            _grant_fields(grant.id, grant.budget_microusd, grant.expires_at_ms, self._operator),
            grant.challenge, schema=_GRANT_VERSION,
        ))

    def _read(self, *, verify: bool = True) -> _Ledger:
        try:
            ledger = _Ledger.model_validate(read_private_json(self._ledger_path, max_bytes=_LEDGER_BYTES))
        except FileNotFoundError:
            return _Ledger()
        if verify and ledger.grant is not None and not self._granted(ledger.grant):
            raise SessionError("Studio's machine budget has no matching Touch ID evidence.")
        return ledger

    def _write(self, ledger: _Ledger) -> None:
        write_private_json(self._ledger_path, ledger.model_dump(mode="json"))

    def _settle(self, ledger: _Ledger) -> _Ledger:
        """Count each finished machine's cost in place of its ceiling, and forget machines that never opened."""
        charges = []
        for charge in ledger.charges:
            if charge.spent_microusd is not None:
                charges.append(charge)
                continue
            match self.spend(charge.session_id):
                case "held":
                    charges.append(charge)
                case "unused":
                    pass
                case SpendSettled(microusd=microusd, source=source):
                    charges.append(charge.model_copy(update={"spent_microusd": microusd, "source": source}))
        settled = ledger.model_copy(update={"charges": tuple(charges)})
        if settled != ledger:
            self._write(settled)
        return settled

    @staticmethod
    def _totals(ledger: _Ledger) -> tuple[int, int]:
        spent = sum(charge.spent_microusd for charge in ledger.charges if charge.spent_microusd is not None)
        held = sum(charge.ceiling_microusd for charge in ledger.charges if charge.spent_microusd is None)
        return spent, held

    def __call__(self, quote: StudioMachineQuote, request: SessionRequest) -> SessionAuthorization:
        fields: dict[str, object] = {
            "request_digest": request.digest, "operator": self._operator, "method": _METHOD,
            "expires_at_ms": quote.expires_at_ms, "ceiling_microusd": quote.ceiling_microusd,
        }
        with self._ledger_lock:
            ledger = self._settle(self._read())
            grant = ledger.grant
            if grant is not None and self._clock_ms() < grant.expires_at_ms:
                spent, held = self._totals(ledger)
                others = sum(
                    charge.ceiling_microusd for charge in ledger.charges
                    if charge.session_id == request.id and charge.spent_microusd is None
                )
                if spent + held - others + quote.ceiling_microusd <= grant.budget_microusd:
                    charge = _Charge(session_id=request.id, ceiling_microusd=quote.ceiling_microusd)
                    self._write(ledger.model_copy(update={"charges": (
                        *(item for item in ledger.charges if item.session_id != request.id), charge,
                    )}))
                    return self._authorization(fields | {"method": _BUDGET_METHOD}, grant.challenge)
        count = len(quote.rows)
        reason = f"Approve {count} {'run' if count == 1 else 'runs'} up to {_usd(quote.ceiling_microusd)}"
        challenge = self._touch_id({"authorization": fields, "quote": quote.model_dump(mode="json")}, reason)
        return self._authorization(fields, challenge)

    def spending(self) -> StudioSpending:
        with self._ledger_lock:
            ledger = self._settle(self._read())
        grant = ledger.grant
        if grant is None:
            return StudioSpendingEveryRun(mode="every_run")
        spent, held = self._totals(ledger)
        return StudioSpendingGrant(
            mode="budget", budget_microusd=grant.budget_microusd, expires_at_ms=grant.expires_at_ms,
            spent_microusd=spent, held_microusd=held,
        )

    def change_spending(self, change: StudioSpendingChange) -> None:
        """Change how spending is approved; each change needs Touch ID.

        A change to an unexpired budget keeps what it has spent. A new budget counts only machines still running.
        """
        now = self._clock_ms()
        match change:
            case StudioSpendingEveryRun():
                reason = "Approve each machine run with Touch ID"
            case StudioSpendingBudget(budget_microusd=budget, expires_at_ms=expiry):
                if expiry <= now:
                    raise JobConflict("The budget must end in the future.")
                until = datetime.fromtimestamp(expiry / 1000).strftime("%-d %b %Y %H:%M")
                reason = f"Allow machine spending up to {_usd(budget)} until {until}"
        current = self._current_grant(now)
        grant_id = current if current is not None else uuid4()
        subject = {"id": str(grant_id), "change": change.model_dump(mode="json"), "operator": self._operator}
        challenge = self._touch_id(subject, reason)
        with self._ledger_lock:
            if self._current_grant(now) != current:
                raise JobConflict("Machine spending changed while Touch ID was open.")
            ledger = self._read(verify=False)
            ongoing = tuple(charge for charge in ledger.charges if charge.spent_microusd is None)
            if isinstance(change, StudioSpendingEveryRun):
                self._write(_Ledger(charges=ongoing))
                return
            fields = _grant_fields(grant_id, change.budget_microusd, change.expires_at_ms, self._operator)
            grant = _Grant(
                id=grant_id, budget_microusd=change.budget_microusd, expires_at_ms=change.expires_at_ms,
                challenge=challenge, signature=self._signature(fields, challenge, schema=_GRANT_VERSION),
            )
            self._write(_Ledger(grant=grant, charges=ledger.charges if current is not None else ongoing))

    def _current_grant(self, now: int) -> UUID | None:
        """The unexpired, Touch ID-approved budget a change revises."""
        grant = self._read(verify=False).grant
        return grant.id if grant is not None and now < grant.expires_at_ms and self._granted(grant) else None

    def verify(self, authorization: SessionAuthorization) -> None:
        version, _, evidence = authorization.evidence.partition(":")
        challenge, _, signature = evidence.partition(":")
        if (
            version != _EVIDENCE_VERSION
            or authorization.operator != self._operator
            or authorization.method not in (_METHOD, _BUDGET_METHOD)
            or len(challenge) != 64 or not challenge.isascii()
            or len(signature) != 64 or not signature.isascii()
            or not hmac.compare_digest(signature, self._signature(
                authorization.model_dump(exclude={"evidence"}), challenge,
            ))
        ):
            raise SessionError("Machine authorization has no matching Studio Touch ID evidence.")
