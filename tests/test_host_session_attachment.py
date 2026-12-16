"""A venue uses the detached Host's normal RPCs with durable controller ownership."""

import asyncio
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from feedbax.contracts.refusal import Refused
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.host import AdmissionItem, HostClient, Job, Launch
from feedbax.host import session
from feedbax.host.client import StdioAttachment
from feedbax.process_state import Launched
from feedbax.host.daemon import Host
from feedbax.host.protocol import VERSION, SessionAccess
from feedbax.host.session import SessionFence, initialize_session
from tests.support.hang import HANG_SECONDS
from tests.support.host import held_until_released, host_identity, restart, wait_until
from tests.support.inline_host import InlineHost, inline_host_at

SESSION = "venue-session"
OPERATOR = "operator"
ADOPTION = "adoption-" * 5
INITIAL = "initial-" * 5
NEXT = "next-" * 9
OTHER = "other-" * 8


def initialize(root: Path) -> float:
    expiry = time.time() + 120
    initialize_session(
        root, session_id=SESSION, operator=OPERATOR, expires_at=expiry,
        adoption_token=ADOPTION, controller_token=INITIAL,
    )
    return expiry


def attached(root: Path, access: SessionAccess | None = None) -> HostClient:
    def command(start_host: bool) -> list[str]:
        argv = [sys.executable, "-m", "feedbax.host", "--root", str(root), "attach"]
        return argv if start_host else [*argv, "--no-start"]

    return HostClient(root, interpreter=None, attachment=StdioAttachment(command), session=access)


def scoped(root: Path, access: SessionAccess | None = None) -> HostClient:
    client = HostClient(root, interpreter=None, session=access)
    client.prohibit_start()
    return client


def expect_code(code: str, call, /, *args, **kwargs):
    with pytest.raises(Refused) as raised:
        call(*args, **kwargs)
    assert raised.value.refusals[0].code == code


def stop_daemon(client: HostClient, pid: int) -> None:
    os.kill(pid, signal.SIGTERM)
    wait_until(lambda: not client.address.exists())


def held_job(release: Path) -> Job:
    return Job("held", "project", {"request": "kept"}, Launch((sys.executable, "-c", held_until_released(release))))


@pytest.mark.real_process(
    "Stdio attachments start one real Host process for a venue, share it, and start a successor on the same"
    " stream after it exits."
)
def test_real_attachments_share_one_host_and_start_its_successor(tmp_path):
    root = tmp_path / "venue"
    access = SessionAccess(SESSION, 0, INITIAL)
    first = attached(root, access)
    expect_code("session_uninitialized", first.ping)
    assert not root.exists()
    initialize(root)
    expect_code("host_disconnected", first.jobs_snapshot, start_host=False)
    started = first.ping()
    pid = started["pid"]
    try:
        assert type(pid) is int and pid != os.getpid()
        assert host_identity(attached(root, access).ping()) == host_identity(started)
        stop_daemon(first, pid)
        reopened = attached(root, access).ping()
        pid = reopened["pid"]
        assert reopened != started and reopened["stream_id"] == started["stream_id"]
    finally:
        if first.address.exists():
            stop_daemon(first, pid)


@pytest.mark.real_process("The session's job runs in a real worker while a new controller adopts the session and the Host restarts.")
def test_adoption_fences_the_old_controller_and_its_close_survives_a_restart(tmp_path):
    root = tmp_path / "venue"
    initialize(root)
    release = tmp_path / "release"
    try:
        with inline_host_at(root, executor=None) as admin:
            old = scoped(root, SessionAccess(SESSION, 0, INITIAL))
            unscoped = scoped(root)
            old_ping = old.ping()
            assert unscoped.ping() == {"stopping": False}
            expect_code("session_fenced", admin.record_put, "direct", {})
            expect_code("session_fenced", unscoped.session_epoch, SESSION, OPERATOR, INITIAL)
            expect_code("session_not_closing", unscoped.recover_session_close, SESSION, OPERATOR, ADOPTION)
            job = held_job(release)
            admission = old.admit("token", [AdmissionItem("key", job)], record={})
            assert admission["items"][0]["job_id"] == job.id
            running = wait_until(lambda: next(
                (row for row in old.jobs(job_id=job.id) if row["state"] == "running"), None,
            ))
            expect_code("session_busy", old.claim_session_close)

            def adopt(token):
                try:
                    return unscoped.adopt_session(SESSION, OPERATOR, 0, ADOPTION, token), token
                except Refused as error:
                    assert error.refusals[0].code == "session_fenced"
                    return None

            with ThreadPoolExecutor(max_workers=2) as pool:
                winners = [result for result in pool.map(adopt, [NEXT, OTHER]) if result is not None]
            assert len(winners) == 1
            epoch, token = winners[0]
            assert epoch == unscoped.session_epoch(SESSION, OPERATOR, ADOPTION) == 1
            expect_code("session_fenced", old.stop, [job.id], "force")
            expect_code("session_fenced", old.acknowledge_collection, job.id, "a" * 64)
            expect_code("session_fenced", old.claim_session_close)
            current = scoped(root, SessionAccess(SESSION, epoch, token))
            assert host_identity(current.ping()) == host_identity(old_ping)
            assert current.jobs(job_id=job.id)[0]["worker_pid"] == running["worker_pid"]
            release.touch()
            wait_until(lambda: not current.session_status()["live_jobs"])
            claim = current.claim_session_close()
            assert claim == {"session_id": SESSION, "operator": OPERATOR, "epoch": 1}
            expect_code("session_closing", current.policy, compute=1)
            expect_code("session_closing", unscoped.adopt_session, SESSION, OPERATOR, epoch, ADOPTION, INITIAL)
            expect_code("session_fenced", unscoped.recover_session_close, SESSION, OPERATOR, token)
            assert unscoped.recover_session_close(SESSION, OPERATOR, ADOPTION) == claim
            restart(admin)
            assert current.ping()["stream_id"] == old_ping["stream_id"]
            assert current.claim_session_close() == claim
            assert unscoped.recover_session_close(SESSION, OPERATOR, ADOPTION) == claim
    finally:
        release.touch()


def test_adoption_and_close_recovery_start_the_host_of_a_venue_whose_host_ended(tmp_path):
    """Caught: a client with no session could not start a venue's Host, because the Host it started refused its
    `ping`, so adoption and close recovery failed once the venue's Host had ended."""
    root = tmp_path / "venue"
    initialize(root)
    served: list[InlineHost] = []

    def start(lock: int) -> Launched:
        served.append(InlineHost(root, executor=None, lock=os.dup(lock)))
        return Launched(lambda: None, root / "host.log")

    unscoped = HostClient(root, interpreter=Path(sys.executable))
    unscoped._start = start
    try:
        epoch = unscoped.adopt_session(SESSION, OPERATOR, 0, ADOPTION, NEXT)
        served[-1].stop()
        current = scoped(root, SessionAccess(SESSION, epoch, NEXT))
        unscoped.session_epoch(SESSION, OPERATOR, ADOPTION)
        claim = current.claim_session_close()
        served[-1].stop()
        assert unscoped.recover_session_close(SESSION, OPERATOR, ADOPTION) == claim
        assert len(served) == 3
    finally:
        for host in served:
            host.stop()


def test_a_controller_is_answered_while_its_fence_is_saved_and_no_write_of_it_runs_after_an_adoption(
    tmp_path, monkeypatch,
):
    """Caught: a request that arrived while the venue's Host saved its fence, as it does for every acknowledged
    collection, was refused as if the record could not be read; and a write that waited behind an adoption ran for the
    controller the adoption had replaced."""
    root = tmp_path / "venue"
    initialize(root)
    saving, saved, waiting = threading.Event(), threading.Event(), threading.Event()
    write, save = Host._write, session.write_json

    def held(*args, **kwargs):
        saving.set()
        assert saved.wait(HANG_SECONDS)
        return save(*args, **kwargs)

    async def arrived(host, name, operation, /, *args, **kwargs):
        if name == "record_put":
            waiting.set()
        return await write(host, name, operation, *args, **kwargs)

    monkeypatch.setattr(session, "write_json", held)
    monkeypatch.setattr(Host, "_write", arrived)
    with inline_host_at(root), ThreadPoolExecutor(max_workers=2) as pool:
        old = scoped(root, SessionAccess(SESSION, 0, INITIAL))
        try:
            adoption = pool.submit(scoped(root).adopt_session, SESSION, OPERATOR, 0, ADOPTION, NEXT)
            assert saving.wait(HANG_SECONDS)
            assert old.session_status()["epoch"] == 0
            late = pool.submit(old.record_put, "late", {})
            assert waiting.wait(HANG_SECONDS)
        finally:
            saved.set()
        assert adoption.result() == 1
        expect_code("session_fenced", late.result)
        expect_code("session_fenced", old.session_status)
        assert scoped(root, SessionAccess(SESSION, 1, NEXT)).record_get_many(["late"]) == {}


def test_close_requires_exact_acknowledgements_and_retains_evidence(tmp_path, monkeypatch):
    root = tmp_path / "venue"
    expires_at = initialize(root)
    access = asdict(SessionAccess(SESSION, 0, INITIAL))

    async def exchange():
        host = Host(root)

        async def call(op, **params):
            return await host._call({"op": op, "version": VERSION, "session": access, **params})

        def written(operation, *args, **kwargs):
            """Run `operation` on the Host's writer thread, which alone uses its database connection."""
            return host.writer.submit(operation, *args, **kwargs).result()

        def finish(row, outcome, answers):
            with host.store.db:
                host.store.finished(row, outcome, answers=answers)

        try:
            digest = "a" * 64
            ref = ContentObjectRef((digest, 1)).model_dump(mode="json")
            job = held_job(tmp_path / "release")
            await call("admit", token="seed", items=[asdict(AdmissionItem("key", job))], record={})
            row = written(host.store.get, job.id)
            assert row is not None
            # Supply the approved publication at the Store/Host boundary. The
            # managed worker's artifact verification is tested by its own suite.
            written(finish, row, {"outcome": "succeeded"}, {next(iter(job.requests)): {"receipt": ref}})
            with pytest.raises(Refused) as busy:
                await call("claim_session_close")
            assert busy.value.refusals[0].code == "session_busy"
            assert (await call("session_status"))["pending"] == {job.id: digest}
            with pytest.raises(Refused) as mismatch:
                await call("acknowledge_collection", job_id=job.id, sha256="b" * 64)
            assert mismatch.value.refusals[0].code == "collection_conflict"
            await call("acknowledge_collection", job_id=job.id, sha256=digest)
            await call("acknowledge_collection", job_id=job.id, sha256=digest)
            assert (await call("session_status"))["collections"] == {job.id: digest}
            persisted = SessionFence.load(root)
            assert persisted is not None and persisted.state.collections == {job.id: digest}

            queued = Job("queued", "project", {"later": "kept"}, job.launch)
            await call("admit", token="later", items=[asdict(AdmissionItem("key", queued))], record={})
            monkeypatch.setattr("feedbax.host.session.time", SimpleNamespace(time=lambda: expires_at))
            written(host._tick)
            assert written(host.store.get, queued.id)["state"] == "queued"
            assert host.workers == {}
            with pytest.raises(Refused) as expired:
                await call("stop", job_ids=[queued.id], mode="force")
            assert expired.value.refusals[0].code == "session_expired"
        finally:
            host.file_changes.close()
            host.readers.shutdown()
            host.keyed_readers.shutdown()
            written(host.store.db.close)
            host.writer.shutdown()
            host.lock.close()

    asyncio.run(exchange())

    persisted = SessionFence.load(root)
    assert persisted is not None
    persisted.path.unlink()

    async def reopen_without_fence():
        expect_code("session_unavailable", Host, root)

    asyncio.run(reopen_without_fence())


@pytest.mark.real_process(
    "A venue session really expires, 4 s after it opens, between a job's assignment and the end of its worker's"
    " import."
)
def test_worker_that_finishes_cold_import_after_expiry_never_invokes_job(tmp_path):
    root = tmp_path / "venue"
    release = tmp_path / "release"
    invoked = tmp_path / "invoked"
    (tmp_path / "delayed_worker.py").write_text(f"""
from pathlib import Path
{held_until_released(release)}
def main(args):
    Path({str(invoked)!r}).touch()
""")
    expires_at = time.time() + 4
    initialize_session(
        root, session_id=SESSION, operator=OPERATOR, expires_at=expires_at,
        adoption_token=ADOPTION, controller_token=INITIAL,
    )
    client = attached(root, SessionAccess(SESSION, 0, INITIAL))
    pid = client.ping()["pid"]
    assert type(pid) is int
    try:
        launch = Launch((sys.executable,), cwd=str(tmp_path), warm_entrypoint="delayed_worker:main")
        job = Job("delayed", "project", {"request": "kept"}, launch)
        client.admit("token", [AdmissionItem("key", job)], record={})
        wait_until(lambda: client.jobs(job_id=job.id)[0]["state"] == "assigned")
        wait_until(lambda: time.time() >= expires_at)  # real clock: the session's 4 s have passed
        release.touch()
        outcome = wait_until(lambda: client.jobs(job_id=job.id)[0]["outcome"])
        assert outcome["error"]["code"] == "session_expired"
        assert not invoked.exists()
    finally:
        release.touch()
        if client.address.exists():
            stop_daemon(client, pid)
