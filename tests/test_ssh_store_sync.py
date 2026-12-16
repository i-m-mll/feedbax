from dataclasses import replace
import os
from pathlib import Path, PurePosixPath
import shutil
import time
from uuid import uuid4

import pytest

from feedbax.contracts.artifact_custody import ArtifactBlobIntegrityError
from feedbax.contracts.effective_success import success_content_ref
from feedbax.contracts.execution_target import LOCAL_TARGET, SessionTarget, TargetRealization
from feedbax.contracts.request_identity import encode_request
from feedbax.contracts.store_closure import StoreClosureRef
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider, content_object_relative_path
from feedbax.persistence.committed import CommittedResults
from feedbax.persistence.effective_success import SuccessView, store_request
from feedbax.persistence.ssh_store import SSHStoreConnection, TransferStalled
from feedbax.persistence.store_sync import collect_success, sync_store
from scripts.proofs.effective_binding_witness import document_product, report_request
from tests.support.hang import HANG_SECONDS
from tests.support.store_transport import LoopbackStore, loopback_store


@pytest.mark.real_process("Each Store operation runs `store_sync` as a real process over the loopback connection.")
def test_rsync_retry_sends_only_missing_objects_and_publishes_after_verification(tmp_path):
    source = ImmutableArtifactBlobProvider(tmp_path / "source with spaces")
    venue = ImmutableArtifactBlobProvider(tmp_path / "venue with spaces")
    connection = loopback_store(venue.root, tmp_path / "connection")
    payload = b"large immutable object" * 400_000
    large = source.store_object(payload)
    early_payload = b"small immutable object 20"
    early = source.store_object(early_payload)
    assert early.sha256 < large.sha256
    already = venue.store_object(b"already present")
    assert source.store_object(b"already present") == already
    closure = StoreClosureRef(roots=(large, early, already))
    name = "transfer/witness"

    connection.disconnect.write_text("524288")
    with pytest.raises(OSError, match="Store transport rsync exited"):
        sync_store(source, connection.endpoint, closure, destination_ref=name)
    assert venue.read_ref(name) is None
    assert not venue.object_path(early).exists()
    assert not venue.object_path(large).exists()
    staging = Path(venue.root) / ".incoming"
    assert (staging / content_object_relative_path(early.sha256)).read_bytes() == early_payload
    assert not (staging / content_object_relative_path(large.sha256)).exists()
    assert not (staging / content_object_relative_path(already.sha256)).exists()

    result = sync_store(source, connection.endpoint, closure, destination_ref=name)
    assert (result.cloned, result.reused) == (1, 2)
    assert venue.read_ref(name) == closure.model_dump(mode="json")
    assert venue.get_object(large) == payload and venue.get_object(early) == early_payload
    assert not (venue.object_path(large).stat().st_mode & 0o222)
    assert sync_store(source, connection.endpoint, closure, destination_ref=name).cloned == 0
    assert len(connection.rsync_calls()) == 2

    pulled = ImmutableArtifactBlobProvider(tmp_path / "pulled")
    assert pulled.store_object(early_payload) == early
    assert sync_store(connection.endpoint, pulled, name, destination_ref=name).cloned == 2
    assert pulled.get_object(large) == payload
    assert pulled.read_ref(name) == closure.model_dump(mode="json")


@pytest.mark.real_process("Each Store operation runs `store_sync` as a real process over the loopback connection.")
def test_ssh_collection_verifies_the_bytes_before_admitting_success(tmp_path):
    venue = ImmutableArtifactBlobProvider(tmp_path / "venue")
    connection = loopback_store(venue.root, tmp_path / "connection")
    local = ImmutableArtifactBlobProvider(tmp_path / "local")
    request = store_request(venue, encode_request(report_request("ssh"), {}))
    product = document_product(venue, "report", b'{"kind":"report"}')
    original = SuccessView(venue).publish(request, attempt="first", products={"reports": (product,)})
    target = SessionTarget(
        kind="session", profile="fixture-gpu", driver="runpod", session_id=uuid4(),
        realization=TargetRealization(environment="a" * 64, placement={"device": "fixture"}),
    )
    newer = SuccessView(venue).publish_bound(
        request, attempt="second", products={"reports": (product,)}, bindings={}, target=target,
    )
    assert newer.receipt.effective == original.receipt.effective
    ref = success_content_ref(product.content)
    staged = Path(local.root) / ".incoming" / content_object_relative_path(ref.sha256)
    staged.parent.mkdir(parents=True)
    staged.write_bytes(b"x" * ref.size_bytes)

    with pytest.raises(ArtifactBlobIntegrityError, match="SHA-256 mismatch"):
        collect_success(connection.endpoint, local, newer.ref, attempt="second", request_id=request.id)
    assert not CommittedResults(local).attempt_refs()
    assert not local.object_path(ref).exists()
    assert not staged.exists()
    assert not connection.rsync_calls()

    with pytest.raises(OSError, match="expected execution target"):
        collect_success(connection.endpoint, local, newer.ref, attempt="second", request_id=request.id,
                        expected_target=LOCAL_TARGET)
    assert not connection.rsync_calls()

    def reject_observation(success):
        assert success == newer.receipt
        raise ValueError("terminal observation differs")

    with pytest.raises(ValueError, match="terminal observation differs"):
        collect_success(connection.endpoint, local, newer.ref, attempt="second", request_id=request.id,
                        expected_target=target, verify=reject_observation)
    assert not CommittedResults(local).attempt_refs()

    assert collect_success(
        connection.endpoint, local, newer.ref, attempt="second", request_id=request.id, expected_target=target,
    ) == newer
    assert SuccessView(local).read_attempt("first") is None
    assert SuccessView(local).authored(request.id) == newer
    assert collect_success(connection.endpoint, local, newer.ref, attempt="second", request_id=request.id) == newer
    assert len(connection.rsync_calls()) == 1
    assert local.get_object(newer.ref) == venue.get_object(newer.ref)


RSYNCS = sorted({path for path in (shutil.which("rsync"), "/usr/bin/rsync") if path and os.access(path, os.X_OK)})
PACED = "2000000"
"""Bytes per second, so the 8 MB payload below moves for about 4 s."""


def _paced_send(tmp_path: Path, rsync: str, pace: str) -> tuple[LoopbackStore, SSHStoreConnection, Path, Path]:
    store = loopback_store(tmp_path / "venue", tmp_path / "connection")
    store.pace.write_text(pace)
    source = tmp_path / "payload"
    source.mkdir()
    (source / "data").write_bytes(os.urandom(8_000_000))
    connection = replace(store.endpoint.connection, rsync_executable=rsync, timeout_seconds=2)
    return store, connection, source, tmp_path / "venue" / "payload"


@pytest.mark.real_process("rsync must keep a slow copy alive and detect a stall on the real clock.")
@pytest.mark.parametrize("rsync", RSYNCS)
def test_a_copy_that_keeps_moving_outlasts_its_stall_limit(tmp_path, rsync):
    _, connection, source, destination = _paced_send(tmp_path, rsync, PACED)
    destination.parent.mkdir()
    started = time.monotonic()
    connection.send(source, PurePosixPath(destination), limit_seconds=HANG_SECONDS)
    assert time.monotonic() - started > connection.timeout_seconds  # real clock: the paced copy outlasts the stall limit
    assert (destination / "data").read_bytes() == (source / "data").read_bytes()


@pytest.mark.real_process("rsync must notice on the real clock that its transport passes no bytes.")
@pytest.mark.parametrize("rsync", RSYNCS)
def test_a_copy_whose_transport_stops_fails_as_a_stall(tmp_path, rsync):
    _, connection, source, destination = _paced_send(tmp_path, rsync, "stall")
    started = time.monotonic()
    with pytest.raises(TransferStalled):
        connection.send(source, PurePosixPath(destination), limit_seconds=HANG_SECONDS)
    assert time.monotonic() - started < 3 * connection.timeout_seconds  # real clock: a stall ends near its limit


@pytest.mark.real_process("A copy that is still moving must be ended by its deadline on the real clock.")
@pytest.mark.parametrize("rsync", RSYNCS)
def test_a_copy_still_moving_at_its_deadline_fails_as_out_of_time(tmp_path, rsync):
    _, connection, source, destination = _paced_send(tmp_path, rsync, PACED)
    destination.parent.mkdir()
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        connection.send(source, PurePosixPath(destination), limit_seconds=3)
    assert time.monotonic() - started < 3 * connection.timeout_seconds  # real clock: the deadline ends the copy


def _lock_is_free(store: ImmutableArtifactBlobProvider) -> bool:
    import fcntl

    with open(Path(store.root) / ".content-store.lock", "rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(lock, fcntl.LOCK_UN)
        return True


@pytest.mark.real_process("Each Store operation runs `store_sync` as a real process over the loopback connection.")
def test_collections_download_at_once_without_the_store_lock(tmp_path, monkeypatch):
    """Caught: each collection held the project Store's lock across its download, so collections ran in turn and
    every reader waited for them."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Lock

    venue = ImmutableArtifactBlobProvider(tmp_path / "venue")
    connection = loopback_store(venue.root, tmp_path / "connection")
    local = ImmutableArtifactBlobProvider(tmp_path / "local")
    _ = local.store_id
    product = document_product(venue, "report", b'{"kind":"report"}')
    published = []
    for name in ("left", "right"):
        request = store_request(venue, encode_request(report_request(name), {}))
        published.append((request, SuccessView(venue).publish(request, attempt=name, products={"reports": (product,)})))
    together = Barrier(len(published), timeout=HANG_SECONDS)
    copy = SSHStoreConnection.copy_objects
    free = []
    probing = Lock()  # Two probes at once would each find the other's flock held.

    def copy_beside_the_other(self, *args, **kwargs):
        together.wait()
        with probing:
            free.append(_lock_is_free(local))
        together.wait()
        copy(self, *args, **kwargs)

    monkeypatch.setattr(SSHStoreConnection, "copy_objects", copy_beside_the_other)

    def collect(item):
        request, success = item
        return collect_success(connection.endpoint, local, success.ref, attempt=success.receipt.attempt,
                               request_id=request.id)

    with ThreadPoolExecutor(max_workers=len(published)) as executor:
        collected = list(executor.map(collect, published))
    assert collected == [success for _, success in published]
    assert free == [True, True]
    assert [SuccessView(local).authored(request.id) for request, _ in published] == collected
    assert not [path for path in (Path(local.root) / ".incoming").rglob("*") if path.is_file()]


@pytest.mark.real_process("Each Store operation runs `store_sync` as a real process over the loopback connection.")
def test_a_ref_changed_during_a_download_is_refused_at_admission(tmp_path, monkeypatch):
    venue = ImmutableArtifactBlobProvider(tmp_path / "venue")
    connection = loopback_store(venue.root, tmp_path / "connection")
    local = ImmutableArtifactBlobProvider(tmp_path / "local")
    closure = StoreClosureRef(roots=(venue.store_object(b"transferred"),))
    assert venue.compare_and_swap_ref("packets/x", expected=None, replacement=closure.model_dump(mode="json"))
    elsewhere = StoreClosureRef(roots=(local.store_object(b"written meanwhile"),)).model_dump(mode="json")
    copy = SSHStoreConnection.copy_objects

    def copy_while_the_ref_changes(self, *args, **kwargs):
        assert local.compare_and_swap_ref("packets/x", expected=None, replacement=elsewhere)
        copy(self, *args, **kwargs)

    monkeypatch.setattr(SSHStoreConnection, "copy_objects", copy_while_the_ref_changes)
    with pytest.raises(ValueError, match="Destination closure ref changed"):
        sync_store(connection.endpoint, local, "packets/x", destination_ref="packets/x")
    assert local.read_ref("packets/x") == elsewhere
