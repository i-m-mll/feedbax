from __future__ import annotations

import os
from collections import Counter
from functools import partial
from pathlib import Path

import pytest

import feedbax._secure_fs as secure_fs
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider


class _CallerSecurityError(ValueError):
    pass


def test_directory_chain_refuses_a_symlink_component(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)

    with pytest.raises(_CallerSecurityError):
        secure_fs.open_directory_chain(
            alias / "nested",
            create=True,
            error_factory=_CallerSecurityError,
            context="test directory",
        )
    assert not (real / "nested").exists()


def test_file_rigor_makes_hard_link_policy_explicit(tmp_path: Path) -> None:
    original = tmp_path / "original"
    original.write_bytes(b"payload")
    alias = tmp_path / "alias"
    os.link(original, alias)
    root_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        descriptor, _ = secure_fs.open_existing_file(
            "original",
            rigor=secure_fs.SecurePathRigor.REGULAR_FILE_IDENTITY,
            error_factory=_CallerSecurityError,
            context="checkpoint blob",
            dir_fd=root_fd,
        )
        os.close(descriptor)
        with pytest.raises(_CallerSecurityError, match="hard-link"):
            secure_fs.open_existing_file(
                "original",
                rigor=secure_fs.SecurePathRigor.SINGLE_LINK_FILE_IDENTITY,
                error_factory=_CallerSecurityError,
                context="immutable artifact",
                dir_fd=root_fd,
            )
    finally:
        os.close(root_fd)


def test_capability_loss_fails_closed_with_the_caller_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(secure_fs.os, "O_NOFOLLOW", 0)
    with pytest.raises(_CallerSecurityError, match="O_NOFOLLOW"):
        secure_fs.require_secure_path_capabilities(
            secure_fs.SecurePathRigor.DIRECTORY_IDENTITY,
            error_factory=_CallerSecurityError,
        )


def test_cleanup_attempts_every_descriptor(monkeypatch: pytest.MonkeyPatch) -> None:
    closed: list[int] = []

    def close(descriptor: int) -> None:
        closed.append(descriptor)
        if descriptor == 2:
            raise OSError("close failed")

    monkeypatch.setattr(secure_fs.os, "close", close)
    with pytest.raises(OSError, match="close failed"):
        secure_fs.close_descriptors((3, 2, 1))
    assert closed == [3, 2, 1]


def test_blobs_in_one_operation_open_each_directory_once_and_none_stays_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    opens: Counter[str] = Counter()
    descriptors: list[int] = []
    original = secure_fs.open_existing_path

    def counted(path, **options):
        opened = original(path, **options)
        if options["context"].startswith("immutable blob custody directory"):
            opens[options["context"]] += 1
            descriptors.append(opened[0])
        return opened

    monkeypatch.setattr(secure_fs, "open_existing_path", counted)
    with secure_fs.directory_operation():
        store = ImmutableArtifactBlobProvider(tmp_path / "store")
        refs = [store.store_object(bytes([index]) * 64) for index in range(8)]
        for ref in refs:
            assert store.get_object(ref) == bytes([refs.index(ref)]) * 64
            store.verify_object(ref)

    assert opens and max(opens.values()) == 1
    for descriptor in descriptors:
        with pytest.raises(OSError):
            os.fstat(descriptor)


def test_a_held_chain_is_not_reused_through_a_swapped_component(tmp_path: Path) -> None:
    real = tmp_path / "real"
    (real / "nested").mkdir(parents=True)
    chain = partial(
        secure_fs.directory_chain, create=False, error_factory=_CallerSecurityError,
        context="test directory",
    )
    with secure_fs.directory_operation():
        with chain(real / "nested"):
            pass
        moved = tmp_path / "moved"
        real.rename(moved)
        real.symlink_to(moved, target_is_directory=True)

        with pytest.raises(_CallerSecurityError):
            with chain(real / "nested"):
                pass
