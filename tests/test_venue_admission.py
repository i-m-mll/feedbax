"""A machine's admission is started by one call and read by its token, however long it takes."""

from dataclasses import dataclass, field
import sys
import time
from pathlib import Path

import pytest

from feedbax.contracts.refusal import AdmissionLost
from feedbax.orchestration.session_jobs import ApprovedRunClosed, SessionJobs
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


def _venue(tmp_path, connection, python=sys.executable):
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    reviewed, prefix, _ = saved_chain(folders, updates=4, every=2)
    provider = LocalVenueProvider(tmp_path / "venues")
    driver = _driver(tmp_path / "controller", provider)
    opening = _request(provider)

    def attach(driver, session_id):
        venue = provider.directory(driver.record(session_id).venue)
        return SessionJobs(driver, session_id, VenueJobs(
            connection, python=python, cwd=Path.cwd(), host_root=venue / "host",
            projects_root=venue / "projects", stores_root=venue / "stores",
        ))

    def deliver():
        return open_approved(
            driver, attach, folders, reviewed, (prefix,), request=opening, authorization=_authorization(opening),
        )

    return provider, opening, deliver


@pytest.mark.real_process("A venue's admission process must really outlast the limit of the call that starts it.")
def test_an_admission_longer_than_a_call_is_admitted_once_and_read_by_its_token(tmp_path):
    loopback = loopback_store(tmp_path / "transfer", tmp_path / "ssh").endpoint.connection
    connection = _Timed(loopback.host, loopback.ssh_argv, timeout_seconds=LIMIT)
    provider, opening, deliver = _venue(tmp_path, connection)
    try:
        session, submission = deliver()
        (item,) = submission.items
        assert item.disposition == "admitted", item.reason
        assert connection.calls[-1][1] - connection.calls[0][0] > LIMIT, connection.calls
        (record,) = session.host.submissions(token=str(opening.id))
        assert record["id"] == submission.id
        assert [row["id"] for row in session.host.jobs()] == [item.job_id]
        (venue,) = provider.inventory()
        assert not list((provider.directory(venue) / "projects" / ".admissions").iterdir())
    finally:
        for resource in provider.inventory():
            provider.remove(resource)


@pytest.mark.real_process("A venue's admission process must really exit without writing its reply.")
def test_an_admission_that_ends_without_a_reply_twice_is_refused_and_not_started_again(tmp_path):
    started = tmp_path / "admissions-started"
    python = tmp_path / "python"
    python.write_text(
        f"#!{sys.executable}\nimport os, sys\n"
        "if sys.argv[1:4] == ['-B', '-m', 'feedbax.orchestration.venue_jobs']:\n"
        f"    open({str(started)!r}, 'a').write('started\\n')\n"
        "    sys.exit(1)\n"
        f"os.execv({sys.executable!r}, [{sys.executable!r}, *sys.argv[1:]])\n"
    )
    python.chmod(0o700)
    connection = loopback_store(tmp_path / "transfer", tmp_path / "ssh").endpoint.connection
    provider, _, deliver = _venue(tmp_path, connection, python=python)
    try:
        with pytest.raises(ApprovedRunClosed, match=AdmissionLost().text()):
            deliver()
        assert started.read_text().splitlines() == ["started", "started"]
        assert not provider.inventory()
    finally:
        for resource in provider.inventory():
            provider.remove(resource)
