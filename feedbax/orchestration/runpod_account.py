"""Check a RunPod API key by reading the account it belongs to and its balance."""

from __future__ import annotations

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
