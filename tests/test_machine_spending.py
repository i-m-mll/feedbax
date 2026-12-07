"""Touch ID once for a machine budget: runs inside it start without a prompt; anything past it prompts again."""

from __future__ import annotations

import json
from uuid import UUID, uuid4

import pytest

from feedbax.contracts.execution_target import KeepOpen
from feedbax.contracts.jobs import StudioMachineQuote, StudioSpendingBudget, StudioSpendingEveryRun
from feedbax.desktop.attestation import DesktopApproval
from feedbax._private_json import read_private_json, write_private_json
from feedbax.orchestration.session import SessionError, SessionRequest
from feedbax.web.services.remote_runs import SessionSpend, SpendSettled

DOLLAR = 1_000_000
HOUR_MS = 3_600_000
NOW_MS = 1_800_000_000_000


class _Owner:
    def __init__(self, tmp_path, *, refuse: bool = False):
        self.prompts: list[str] = []
        self.refuse = refuse
        self.now = NOW_MS
        self.spent: dict[UUID, SessionSpend] = {}
        self.approval = DesktopApproval(
            tmp_path / "studio-approval.json", tmp_path / "launcher",
            native_proof=self._proof, clock_ms=lambda: self.now,
        )
        self.approval.spend = lambda session: self.spent.get(session, "held")

    def _proof(self, _launcher, challenge: str, reason: str) -> str:
        self.prompts.append(reason)
        if self.refuse:
            raise SessionError("Touch ID was cancelled or is unavailable.")
        return challenge

    def run(self, ceiling_microusd: int):
        session = uuid4()
        request = SessionRequest(
            id=session, target="runpod", profile="gpu", resources={}, environment="0" * 64,
            lifecycle=KeepOpen(), maximum_microusd=ceiling_microusd,
        )
        quote = StudioMachineQuote(
            id=session, machine="GPU", resources={}, hourly_microusd=DOLLAR, ceiling_microusd=ceiling_microusd,
            expires_at_ms=self.now + HOUR_MS, idle_timeout_seconds=None, idle_with_results="on",
            status="awaiting_authorization", rows=[{"key": {"variant": "v", "step": "train", "row": "r"}, "label": "Train", "axes": {}}],
        )
        authorization = self.approval(quote, request)
        self.approval.verify(authorization)
        return session, authorization


def test_a_budget_admits_runs_without_prompts_until_their_ceilings_would_exceed_it(tmp_path):
    owner = _Owner(tmp_path)
    owner.run(DOLLAR // 2)
    assert len(owner.prompts) == 1

    owner.approval.change_spending(StudioSpendingBudget(
        mode="budget", budget_microusd=DOLLAR, expires_at_ms=NOW_MS + 24 * HOUR_MS,
    ))
    assert len(owner.prompts) == 2
    first, _ = owner.run(DOLLAR * 3 // 10)
    owner.run(DOLLAR * 3 // 10)
    owner.run(DOLLAR * 3 // 10)
    assert len(owner.prompts) == 2
    shown = owner.approval.spending()
    assert (shown.spent_microusd, shown.held_microusd) == (0, DOLLAR * 9 // 10)

    owner.run(DOLLAR * 3 // 10)
    assert len(owner.prompts) == 3, "a quote over the remaining budget must prompt"

    owner.spent[first] = SpendSettled(DOLLAR // 10, "billed")
    owner.run(DOLLAR * 3 // 10)
    assert len(owner.prompts) == 3, "a finished machine frees its ceiling down to what it cost"
    shown = owner.approval.spending()
    assert (shown.spent_microusd, shown.held_microusd) == (DOLLAR // 10, DOLLAR * 9 // 10)

    owner.spent[first] = "held"
    assert owner.approval.spending().spent_microusd == DOLLAR // 10, "a settled cost is recorded once"

    owner.now = NOW_MS + 24 * HOUR_MS
    owner.run(1)
    assert len(owner.prompts) == 4, "a run after the budget ends must prompt"


def test_raising_a_budget_keeps_its_spending_and_a_new_budget_counts_only_running_machines(tmp_path):
    owner = _Owner(tmp_path)
    budget = StudioSpendingBudget(mode="budget", budget_microusd=DOLLAR, expires_at_ms=NOW_MS + HOUR_MS)
    owner.approval.change_spending(budget)
    finished, _ = owner.run(DOLLAR // 2)
    owner.run(DOLLAR // 2)
    owner.spent[finished] = SpendSettled(DOLLAR // 4, "estimated")
    owner.approval.change_spending(budget.model_copy(update={"budget_microusd": 2 * DOLLAR}))
    shown = owner.approval.spending()
    assert (shown.budget_microusd, shown.spent_microusd, shown.held_microusd) == (2 * DOLLAR, DOLLAR // 4, DOLLAR // 2)

    owner.approval.change_spending(StudioSpendingEveryRun(mode="every_run"))
    assert owner.approval.spending().mode == "every_run"
    prompts = len(owner.prompts)
    owner.run(1)
    assert len(owner.prompts) == prompts + 1

    owner.now += 2 * HOUR_MS
    owner.approval.change_spending(budget.model_copy(update={"expires_at_ms": owner.now + HOUR_MS}))
    shown = owner.approval.spending()
    assert (shown.spent_microusd, shown.held_microusd) == (0, DOLLAR // 2)


def test_only_touch_id_changes_the_budget(tmp_path):
    owner = _Owner(tmp_path)
    budget = StudioSpendingBudget(mode="budget", budget_microusd=DOLLAR, expires_at_ms=NOW_MS + HOUR_MS)
    owner.approval.change_spending(budget)
    ledger = tmp_path / "studio-spending.json"
    record = read_private_json(ledger, max_bytes=1 << 20)
    record["grant"]["budget_microusd"] = 100 * DOLLAR
    write_private_json(ledger, record)
    with pytest.raises(SessionError, match="Touch ID"):
        owner.run(2 * DOLLAR)

    owner.approval.change_spending(budget)
    owner.refuse = True
    with pytest.raises(SessionError, match="cancelled"):
        owner.approval.change_spending(budget.model_copy(update={"budget_microusd": 100 * DOLLAR}))
    assert owner.approval.spending().budget_microusd == DOLLAR
    with pytest.raises(SessionError, match="cancelled"):
        owner.run(2 * DOLLAR)
    assert json.loads(ledger.read_text())["grant"]["budget_microusd"] == DOLLAR
