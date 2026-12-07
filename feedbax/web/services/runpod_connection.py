"""The app's connection to one RunPod account: a key in the owner's credential store, checked before it is kept,
and the RunPod venue composed from it while it is connected."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
from threading import Lock, Thread
from time import monotonic
from typing import TYPE_CHECKING, Protocol
from uuid import UUID, uuid4

from pydantic import SecretStr

from feedbax.contracts.jobs import (
    RunPodAccount, RunPodAccountCandidate, RunPodAccountConnected, RunPodAccountFacts, RunPodAccountNone,
    RunPodAccountOutcome, RunPodAccountProblem, RunPodConnectMethod,
)

if TYPE_CHECKING:
    from feedbax.web.services.remote_runs import StudioVenue

log = logging.getLogger("uvicorn.error")

RUNPOD_TARGET = "runpod"


class CredentialRefused(Exception):
    """The credential store could not read, keep or remove the key."""


class CredentialStore(Protocol):
    def read(self) -> str | None: ...

    def write(self, secret: str) -> None: ...

    def delete(self) -> None: ...


AccountCheck = Callable[[str], RunPodAccountFacts | RunPodAccountProblem]
VenueComposition = Callable[[str], "tuple[StudioVenue, ...]"]


@dataclass(frozen=True)
class _Candidate:
    key: SecretStr
    account: RunPodAccountFacts
    expires_at: float


class RunPodConnection:
    """Connect, check and disconnect the app's RunPod account; the owner of remote runs binds it to its venues."""

    target = RUNPOD_TARGET

    def __init__(
        self, credentials: CredentialStore, check: AccountCheck, compose: VenueComposition,
        *, candidate_seconds: float = 600,
    ) -> None:
        self._credentials = credentials
        self._check = check
        self._compose = compose
        self._candidate_seconds = candidate_seconds
        self._lock = Lock()
        self._change = Lock()
        self._candidates: dict[UUID, _Candidate] = {}
        self._state: RunPodAccount = RunPodAccountNone(state="none")
        self._generation = 0
        self._apply: Callable[[tuple[StudioVenue, ...]], None] = lambda _venues: None
        self._changed: Callable[[], None] = lambda: None

    def bind(self, apply: Callable[[tuple[StudioVenue, ...]], None], changed: Callable[[], None]) -> None:
        """``apply`` replaces the account's venues; ``changed`` publishes a new state."""
        self._apply, self._changed = apply, changed

    def start(self) -> None:
        """Compose the venue from a stored key, then check the key in the background."""
        with self._change:
            try:
                key = self._credentials.read()
            except CredentialRefused as error:
                log.warning("Studio could not read its RunPod key: %s", error)
                self._set(RunPodAccountNone(state="none", problem=RunPodAccountProblem(problem="keychain")))
                return
            if key is None:
                return
            self._apply(self._compose(key))
            generation = self._set(RunPodAccountConnected(state="connected"))
        Thread(target=self._recheck, args=(SecretStr(key), generation), name="runpod-account-check", daemon=True).start()

    def _recheck(self, key: SecretStr, generation: int) -> None:
        checked = self._check(key.get_secret_value())
        state = (
            RunPodAccountConnected(state="connected", account=checked) if isinstance(checked, RunPodAccountFacts)
            else RunPodAccountConnected(state="connected", problem=checked)
        )
        with self._lock:
            if self._generation != generation:
                return
            self._state = state
        self._changed()

    def _set(self, state: RunPodAccount) -> int:
        with self._lock:
            self._state = state
            self._generation += 1
            generation = self._generation
        self._changed()
        return generation

    def state(self) -> RunPodAccount:
        with self._lock:
            return self._state

    def connected(self) -> bool:
        return self.state().state == "connected"

    def check(self, method: RunPodConnectMethod) -> RunPodAccountCandidate | RunPodAccountProblem:
        """Read the account ``method`` reaches; keep its key as a candidate until it is connected or expires."""
        key = method.key.get_secret_value().strip()
        if not key or any(character.isspace() for character in key):
            return RunPodAccountProblem(problem="rejected")
        checked = self._check(key)
        if isinstance(checked, RunPodAccountProblem):
            return checked
        candidate = uuid4()
        now = monotonic()
        with self._lock:
            self._candidates = {
                id: entry for id, entry in self._candidates.items() if entry.expires_at > now
            } | {candidate: _Candidate(SecretStr(key), checked, now + self._candidate_seconds)}
        return RunPodAccountCandidate(candidate=candidate, account=checked)

    def connect(self, candidate: UUID) -> RunPodAccountOutcome:
        """Keep the checked key and compose the venue from it, replacing any connected account."""
        with self._lock:
            entry = self._candidates.pop(candidate, None)
        if entry is None or entry.expires_at <= monotonic():
            return RunPodAccountOutcome(problem=RunPodAccountProblem(problem="expired"))
        key = entry.key.get_secret_value()
        with self._change:
            try:
                self._credentials.write(key)
            except CredentialRefused as error:
                log.warning("Studio could not keep its RunPod key: %s", error)
                return RunPodAccountOutcome(problem=RunPodAccountProblem(problem="keychain"))
            self._apply(self._compose(key))
            self._set(RunPodAccountConnected(state="connected", account=entry.account))
        return RunPodAccountOutcome()

    def disconnect(self, in_use: Callable[[], bool]) -> RunPodAccountOutcome:
        """Forget the key and drop the venue, unless ``in_use`` says a machine on the account is not yet off."""
        with self._change:
            if in_use():
                return RunPodAccountOutcome(problem=RunPodAccountProblem(problem="machines_open"))
            try:
                self._credentials.delete()
            except CredentialRefused as error:
                log.warning("Studio could not remove its RunPod key: %s", error)
                return RunPodAccountOutcome(problem=RunPodAccountProblem(problem="keychain"))
            self._apply(())
            self._set(RunPodAccountNone(state="none"))
        return RunPodAccountOutcome()
