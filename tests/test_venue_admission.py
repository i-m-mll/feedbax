"""A machine's admission is started by one call and read by its token, however long it takes."""

from dataclasses import dataclass, field
import sys
import time
from pathlib import Path

import pytest

from feedbax.orchestration.session_jobs import SessionJobs
from feedbax.orchestration.venue_jobs import VenueJobs
from feedbax.persistence.ssh_store import SSHStoreConnection
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.application_registry import application_registries
from tests.support.canonical_train_admission import saved_chain
from tests.support.session_rehearsal import _authorization, _driver, _request
from tests.support.session_venue import LocalVenueProvider, open_approved
from tests.support.store_transport import loopback_store

LIMIT = 1.0
"""Each call's limit: shorter than the admission, which starts an interpreter that imports Feedbax and compiles."""


@dataclass(frozen=True)
class _Timed(SSHStoreConnection):
    calls: list[tuple[float, float]] = field(default_factory=list, compare=False)

    def run(self, argv: list[str], payload: bytes) -> bytes:
        started = time.monotonic()
        try:
            return super().run(argv, payload)
        finally:
            self.calls.append((started, time.monotonic()))


@pytest.mark.real_process("A venue's admission process must really outlast the limit of the call that starts it.")
def test_an_admission_longer_than_a_call_is_admitted_once_and_read_by_its_token(tmp_path):
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    reviewed, prefix, _ = saved_chain(folders, updates=4, every=2)
    provider = LocalVenueProvider(tmp_path / "venues")
    driver = _driver(tmp_path / "controller", provider)
    opening = _request(provider)
    loopback = loopback_store(tmp_path / "transfer", tmp_path / "ssh").endpoint.connection
    connection = _Timed(loopback.host, loopback.ssh_argv, timeout_seconds=LIMIT)

    def attach(driver, session_id):
        venue = provider.directory(driver.record(session_id).venue)
        return SessionJobs(driver, session_id, VenueJobs(
            connection, python=sys.executable, cwd=Path.cwd(), host_root=venue / "host",
            projects_root=venue / "projects", stores_root=venue / "stores",
        ))

    try:
        session, submission = open_approved(
            driver, attach, folders, reviewed, (prefix,), request=opening, authorization=_authorization(opening),
        )
        (item,) = submission.items
        assert item.disposition == "admitted", item.reason
        assert connection.calls[-1][1] - connection.calls[0][0] > LIMIT, connection.calls
        (record,) = session.host.submissions(token=str(opening.id))
        assert record["id"] == submission.id
        assert [row["id"] for row in session.host.jobs()] == [item.job_id]
    finally:
        for resource in provider.inventory():
            provider.remove(resource)
