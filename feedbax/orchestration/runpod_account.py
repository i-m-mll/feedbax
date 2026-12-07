"""Check a RunPod API key by reading the account it belongs to and its balance, and obtain one by an emailed code."""

from __future__ import annotations

from base64 import urlsafe_b64encode
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from typing import Literal
from urllib.parse import quote

from feedbax.contracts.jobs import RunPodAccountFacts, RunPodAccountProblem, RunPodRoute
from feedbax.orchestration.runpod import RunPodDriverError, RunPodTransport

_ROUTES: tuple[tuple[RunPodRoute, str], ...] = (("account", "/v2/account"), ("balance", "/v2/billing/balance"))


def check_runpod_account(transport: RunPodTransport, key: str) -> RunPodAccountFacts | RunPodAccountProblem:
    """The account ``key`` belongs to, or the first route RunPod refused it."""
    bodies = {}
    for route, path in _ROUTES:
        try:
            reply = transport.api_request("GET", path, api_key=key, timeout_seconds=10)
        except RunPodDriverError:
            return RunPodAccountProblem(problem="unreachable")
        if reply.status == 401:
            return RunPodAccountProblem(problem="rejected")
        if reply.status == 403:
            return RunPodAccountProblem(problem="refused", route=route)
        if reply.status == 429 or reply.status >= 500:
            return RunPodAccountProblem(problem="unreachable")
        if reply.status != 200 or reply.body is None:
            return RunPodAccountProblem(problem="unexpected", route=route)
        bodies[route] = reply.body
    email = bodies["account"].get("email")
    balance = bodies["balance"].get("balanceAmount")
    if email is not None and not isinstance(email, str) or isinstance(balance, bool) or not isinstance(
        balance, int | float,
    ):
        return RunPodAccountProblem(problem="unexpected")
    return RunPodAccountFacts(email=email, balance_microusd=round(balance * 1_000_000))


@dataclass(frozen=True)
class EmailCodeAttempt:
    """An attempt RunPod emailed a code for: its id and when it stops accepting codes (epoch seconds)."""

    id: str
    expires_at: float


EmailCodeProblem = Literal["email_rejected", "unreachable", "unexpected"]
VerifyProblem = Literal["sign_in_refused", "wrong_code", "code_expired", "unreachable", "unexpected"]


def code_challenge(verifier: str) -> str:
    """The unpadded base64url SHA-256 of ``verifier``, as RunPod's ``codeChallenge`` takes it."""
    return urlsafe_b64encode(sha256(verifier.encode()).digest()).rstrip(b"=").decode()


@dataclass(frozen=True)
class RunPodEmailCodes:
    """RunPod's email-code exchange (``/v2/signup/authentication-attempts``), issuing keys named ``key_name``."""

    transport: RunPodTransport
    key_name: str

    def start(self, email: str, verifier: str, idempotency: str) -> EmailCodeAttempt | EmailCodeProblem:
        """Ask RunPod to email a code to ``email``."""
        return _start(self.transport, email, self.key_name, verifier, idempotency)

    def verify(self, attempt: str, code: str, verifier: str) -> str | VerifyProblem:
        """The new API key RunPod issues for ``attempt`` in exchange for ``code``."""
        return _verify(self.transport, attempt, code, verifier)


def _start(
    transport: RunPodTransport, email: str, key_name: str, verifier: str, idempotency: str,
) -> EmailCodeAttempt | EmailCodeProblem:
    try:
        reply = transport.api_request(
            "POST", "/v2/signup/authentication-attempts", api_key=None,
            body={"email": email, "keyName": key_name, "codeChallenge": code_challenge(verifier)},
            headers={"Idempotency-Key": idempotency}, timeout_seconds=15,
        )
    except RunPodDriverError:
        return "unreachable"
    if reply.status == 422:
        return "email_rejected"
    if reply.status == 429 or reply.status >= 500:
        return "unreachable"
    if reply.status != 201 or reply.body is None:
        return "unexpected"
    attempt, expires = reply.body.get("attemptId"), reply.body.get("expiresAt")
    if not isinstance(attempt, str) or not attempt or len(attempt) > 64 or not isinstance(expires, str):
        return "unexpected"
    try:
        expires_at = datetime.fromisoformat(expires)
    except ValueError:
        return "unexpected"
    if expires_at.tzinfo is None:
        return "unexpected"
    return EmailCodeAttempt(attempt, expires_at.timestamp())


def _verify(transport: RunPodTransport, attempt: str, code: str, verifier: str) -> str | VerifyProblem:
    try:
        reply = transport.api_request(
            "POST", f"/v2/signup/authentication-attempts/{quote(attempt, safe='')}/verify", api_key=None,
            body={"code": code, "codeVerifier": verifier}, timeout_seconds=15,
        )
    except RunPodDriverError:
        return "unreachable"
    match reply.status:
        case 403:
            return "sign_in_refused"
        case 422:
            return "wrong_code"
        case 404:
            return "code_expired"
        case 200 if reply.body is not None:
            credential = reply.body.get("credential")
            key = credential.get("apiKey") if isinstance(credential, Mapping) else None
            return key if isinstance(key, str) and key and not any(c.isspace() for c in key) else "unexpected"
        case status if status == 429 or status >= 500:
            return "unreachable"
    return "unexpected"
