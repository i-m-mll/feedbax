"""A controller whose approved openings fail before a machine opens, and the home backend as a project backend
reaches it."""

from functools import partial
from pathlib import Path
from threading import Thread
import time
from uuid import UUID, uuid4

import pytest

from feedbax.contracts.execution_target import ExecutionTargets, SessionTargetProfile
from feedbax.contracts.jobs import RemoteRunsState
from feedbax.contracts.project_resolution import RunKey
from feedbax.orchestration.session import KeepOpen, SessionDriver
from feedbax.orchestration.delegation import Delegation
from feedbax.orchestration.session_jobs import ApprovedRunClosed, ApprovedSessionRuns
from feedbax.orchestration.targets import TargetRegistry
from feedbax.orchestration.venue_history import VenueHistory
from tests.support.held import REQUEST
from tests.support.journey_machines import ISSUER_KEY, _authorization
from tests.support.session_venue import ENVIRONMENT, LocalVenueProvider, verify_authorization


class FailedOpenings:
    """A controller's records and the approved openings it stages, which fail before a machine opens."""

    def __init__(self, root: Path) -> None:
        self.provider = LocalVenueProvider(root.with_name(f"{root.name}-provider"))
        self.driver = SessionDriver(
            root, self.provider, verify_authorization=partial(verify_authorization, key=ISSUER_KEY),
        )
        self.history = VenueHistory(self.driver)
        self.openings = ApprovedSessionRuns(self.driver, lambda driver, session: None)
        self.profile = SessionTargetProfile(
            kind="session", id="cpu", label="CPU", driver=self.provider.target, resources={"compute": 1},
            lifecycle=KeepOpen(kind="keep-open"), maximum_microusd=720_000,
        )

    def failed(self, project: str, store: Path, row: str, *, variant: str = "main", step: str = "train") -> UUID:
        """Approve an opening of ``row`` of ``project`` for ``store`` that fails before its machine opens."""
        request = TargetRegistry((self.profile,), (self.provider,)).session_request(
            self.profile.id, session_id=uuid4(), environment=ENVIRONMENT,
        )
        self.openings.stage(
            Delegation(
                project=project, revision="0" * 64, semantic_root="0" * 64, run_keys=(RunKey(variant, step, row),),
                request_ids=(REQUEST,), files={}, local_store=str(store), project_root=str(store.parent),
            ),
            request=request, authorization=_authorization(request, expires_at_ms=time.time_ns() // 1_000_000 + 600_000),
            hourly_microusd=self.provider.rate,
        )
        with pytest.raises(ApprovedRunClosed):
            self.openings._reject(request.id, "No machine of this kind is free.")
        return request.id


class CountedOwner:
    """The home backend as a project backend reaches it, counting each time it is asked."""

    def __init__(self, controllers: tuple[Path, ...], openings: ApprovedSessionRuns | None = None) -> None:
        self.controllers = controllers
        self.openings = openings
        self.document = RemoteRunsState(
            version=0, catalog_version=0, catalog=ExecutionTargets(default="local", targets=()),
            machines=[], queued=[], openings=[], cursors=[],
        )
        self.asked = 0
        self.followers: list = []

    def state(self, after: int | None = None, wait: float = 0):
        self.asked += 1
        return self.document

    def follow(self, receive):
        self.asked += 1
        self.followers.append(receive)
        Thread(target=receive, args=(self.document,), daemon=True).start()
        return lambda: self.followers.remove(receive)

    def dismiss_opening(self, project: str, store: Path, key: RunKey) -> tuple[str, ...]:
        assert self.openings is not None
        return self.openings.dismiss(project, store, key)

    def move(self) -> None:
        self.document = self.document.model_copy(update={"version": self.document.version + 1})
        for receive in tuple(self.followers):
            receive(self.document)
