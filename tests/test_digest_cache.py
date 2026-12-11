"""The digest cache: a data file's digest is kept by path and stamp for later processes, and never outlives a write."""

from hashlib import sha256
import os

from feedbax.persistence.receipt_summaries import ReceiptSummaries
from feedbax.validity import occurrence
from feedbax.validity.occurrence import stamped_sha256

SECOND = 1_000_000_000


def _fresh_process() -> None:
    occurrence._digests.clear()


def test_a_restarted_backend_hashes_no_unchanged_file(tmp_path, monkeypatch):
    path = tmp_path / "data.bin"
    path.write_bytes(b"first")
    info = path.stat()
    table = ReceiptSummaries(tmp_path / "cache")
    assert stamped_sha256(path, info, table, clock=lambda: info.st_mtime_ns + 2 * SECOND) == sha256(b"first").hexdigest()
    table.close()
    _fresh_process()

    hashed = []
    monkeypatch.setattr(occurrence, "file_digest", lambda *args: hashed.append(args))
    restarted = ReceiptSummaries(tmp_path / "cache")
    assert stamped_sha256(path, path.stat(), restarted) == sha256(b"first").hexdigest()
    assert hashed == []

    path.write_bytes(b"second, and longer")
    monkeypatch.undo()
    assert stamped_sha256(path, path.stat(), restarted) == sha256(b"second, and longer").hexdigest()


def test_a_file_rewritten_to_the_same_size_within_the_recording_second_is_hashed_again(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"aaaa")
    info = path.stat()
    during = (info.st_mtime_ns // SECOND) * SECOND + SECOND // 2
    table = ReceiptSummaries(None)

    assert stamped_sha256(path, info, table, clock=lambda: during) == sha256(b"aaaa").hexdigest()
    path.write_bytes(b"bbbb")
    # A filesystem with coarse times leaves the stamp unchanged by the rewrite; `info` is the same stat.
    assert stamped_sha256(path, info, table, clock=lambda: during) == sha256(b"bbbb").hexdigest()
    _fresh_process()
    assert stamped_sha256(path, info, table, clock=lambda: during) == sha256(b"bbbb").hexdigest()
