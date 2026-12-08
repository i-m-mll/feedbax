"""Content-addressed snapshots of governed Git working-tree bytes."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
import shutil
import stat
import tempfile
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from subprocess import CalledProcessError, PIPE, run as subprocess_run
from typing import Any, Literal

from pydantic import Field, model_validator

from feedbax.contracts.base import StrictModel
from feedbax.contracts.execution_schema import (
    REPO_SNAPSHOT_MANIFEST_SCHEMA_ID,
    REPO_SNAPSHOT_MANIFEST_SCHEMA_VERSION,
    REPO_SNAPSHOT_MANIFEST_SCHEMA_VERSION_V1 as REPO_SNAPSHOT_MANIFEST_SCHEMA_VERSION_V1,
    REPO_SNAPSHOT_MANIFEST_SCHEMA_VERSION_V2 as REPO_SNAPSHOT_MANIFEST_SCHEMA_VERSION_V2,
)
from feedbax.orchestration.repo_tree import RepoSnapshotError, hash_field, snapshot_tree_identity
from feedbax._distribution_provenance import (
    PROVENANCE_PATH,
    DistributionProvenanceError,
    build_provenance_from_git,
    verify_provenance_bytes,
)


REPO_SNAPSHOT_CACHE_DIR_ENV = "FEEDBAX_REPO_SNAPSHOT_CACHE_DIR"


class RepoSnapshotSourceFault(RepoSnapshotError):
    """Raised when the tracked working tree cannot provide stable source provenance."""


class RepoSnapshotCacheFault(RepoSnapshotError):
    """Raised when sealed cache bytes disagree with the content address holding them.

    A content-addressed cache path asserts the digest of the bytes stored under it, so
    disagreement there means the cache entry is damaged — truncated, emptied by an
    operating-system temporary-file reaper, or otherwise mutated. It is never evidence
    that the caller's own content differs, which is what `RepoSnapshotError` reports for
    a tree verified against a recorded manifest authority. Source-state failures use
    `RepoSnapshotSourceFault` instead.
    """


class RepoSnapshotRecord(StrictModel):
    """Durable identity of one sealed source snapshot."""

    commit: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    dirty: bool
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    file_count: int = Field(ge=0)
    distribution_provenance_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )


class RepoSnapshotManifest(StrictModel):
    """Versioned transfer authority for all configured local repositories."""

    schema_id: Literal["feedbax.orchestration.repo_snapshot_manifest"] = (
        REPO_SNAPSHOT_MANIFEST_SCHEMA_ID
    )
    schema_version: Literal["feedbax.orchestration.repo_snapshot_manifest.v3"] = (
        REPO_SNAPSHOT_MANIFEST_SCHEMA_VERSION
    )
    repos: dict[str, RepoSnapshotRecord] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _reject_unsupported_version(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            version = value.get("schema_version", REPO_SNAPSHOT_MANIFEST_SCHEMA_VERSION)
            if version != REPO_SNAPSHOT_MANIFEST_SCHEMA_VERSION:
                raise ValueError(
                    "unsupported repo snapshot manifest schema_version "
                    f"{version!r}; older manifests cannot prove stable working-tree "
                    "source provenance and are intentionally not migrated"
                )
        return value


@dataclass(frozen=True)
class SealedRepoSnapshot:
    """Local immutable bytes plus their durable transfer record."""

    name: str
    source_root: Path
    staging_root: Path
    record: RepoSnapshotRecord


@dataclass(frozen=True)
class SealedRepoSnapshots:
    """One producer result shared by orchestration and execution planning."""

    manifest: RepoSnapshotManifest
    snapshots: Mapping[str, SealedRepoSnapshot]


@dataclass(frozen=True)
class _TrackedEntry:
    mode: bytes
    object_id: bytes
    path_bytes: bytes

    @property
    def path(self) -> Path:
        return Path(os.fsdecode(self.path_bytes))


def default_repo_snapshot_cache_dir() -> Path:
    """Return the per-checkout parent directory for sealed repo-snapshot bytes.

    The sealed cache is a durable content-addressed store, so it must not live in the
    machine-global temporary directory: every checkout, worktree, test worker, and
    unrelated process on the host would share one tree, and the operating system's
    periodic temporary-file reaper is entitled to delete files out of it while leaving
    the read-only entry directories behind.

    Resolution follows the persistent JAX compilation cache: an explicit
    `FEEDBAX_REPO_SNAPSHOT_CACHE_DIR` override first, then the Git common directory of
    the running Feedbax checkout, which keeps sibling checkouts apart while letting
    worktrees of one checkout share. When Feedbax is not installed from a Git checkout
    there is no common directory, so the fall-back is a per-installation namespace under
    the user cache directory.
    """
    override = os.environ.get(REPO_SNAPSHOT_CACHE_DIR_ENV)
    if override:
        return Path(override).expanduser()
    package_root = Path(__file__).resolve().parents[2]
    common_dir = git_common_dir(package_root)
    if common_dir is not None:
        return common_dir / "feedbax_repo_snapshots"
    cache_home = Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache").expanduser()
    namespace = hashlib.sha256(os.fsencode(package_root)).hexdigest()[:16]
    return cache_home / "feedbax" / "repo-snapshots" / namespace


def seal_repo_snapshots(
    repos: Mapping[str, Path | str],
    *,
    snapshot_parent: Path | str,
) -> SealedRepoSnapshots:
    """Seal exactly the tracked working-tree bytes for configured Git roots."""
    snapshots = {
        name: seal_repo_snapshot(name, root, snapshot_parent=snapshot_parent)
        for name, root in sorted(repos.items())
    }
    return SealedRepoSnapshots(
        manifest=RepoSnapshotManifest(
            repos={name: snapshot.record for name, snapshot in snapshots.items()}
        ),
        snapshots=snapshots,
    )


def seal_repo_snapshot(
    name: str,
    root: Path | str,
    *,
    snapshot_parent: Path | str,
    exclude_gitlinks: Sequence[str] = (),
) -> SealedRepoSnapshot:
    """Seal the tracked entries of one Git top-level, excluding explicitly out-of-scope submodules."""
    source_root = Path(root).expanduser().resolve()
    if _git(source_root, "rev-parse", "--show-cdup") != b"\n":
        raise RepoSnapshotSourceFault(
            f"configured repo root must equal the Git top level: {source_root}"
        )

    commit = _head_commit(source_root)
    dirty = _is_dirty(source_root)
    tracked = _tracked_entries(source_root)
    gitlinks = {entry.path.as_posix() for entry in tracked if entry.mode == b"160000"}
    if gitlinks != set(exclude_gitlinks):
        raise RepoSnapshotSourceFault(
            f"configured repo {name!r} has unaccounted gitlink/submodule paths: "
            f"{sorted(gitlinks.symmetric_difference(exclude_gitlinks))!r}"
        )
    entries = [entry for entry in tracked if entry.mode != b"160000"]

    parent = Path(snapshot_parent).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    build_root = Path(tempfile.mkdtemp(prefix=".repo-snapshot-", dir=parent))
    try:
        source_state_sha256 = _observe_source_state(
            source_root,
            commit=commit,
            entries=entries,
            destination_root=build_root,
        )
        _assert_git_state_unchanged(
            source_root,
            expected_commit=commit,
            expected_entries=tracked,
            expected_dirty=dirty,
        )
        verified_source_state_sha256 = _observe_source_state(
            source_root,
            commit=commit,
            entries=entries,
        )
        if verified_source_state_sha256 != source_state_sha256:
            raise RepoSnapshotSourceFault(
                f"tracked working-tree state changed while sealing configured repo {name!r}"
            )
        _assert_git_state_unchanged(
            source_root,
            expected_commit=commit,
            expected_entries=tracked,
            expected_dirty=dirty,
        )
        distribution_provenance_sha256 = _add_distribution_provenance(
            source_root=source_root,
            snapshot_root=build_root,
            commit=commit,
        )
        _assert_git_state_unchanged(
            source_root,
            expected_commit=commit,
            expected_entries=tracked,
            expected_dirty=dirty,
        )
        content_sha256, file_count = snapshot_tree_identity(build_root)
        staging_root = repo_snapshot_path(parent, name, content_sha256)
        staging_root.parent.mkdir(parents=True, exist_ok=True)
        _publish_sealed_snapshot(build_root, staging_root, content_sha256, file_count)
        record = RepoSnapshotRecord(
            commit=commit,
            dirty=dirty,
            content_sha256=content_sha256,
            source_state_sha256=source_state_sha256,
            file_count=file_count,
            distribution_provenance_sha256=distribution_provenance_sha256,
        )
        return SealedRepoSnapshot(
            name=name,
            source_root=source_root,
            staging_root=staging_root,
            record=record,
        )
    except Exception:
        if build_root.exists():
            _remove_tree(build_root)
        raise


def tracked_object_ids(root: Path | str) -> frozenset[str]:
    """The Git object ids of the files tracked at the Git top-level ``root``."""
    return frozenset(
        os.fsdecode(entry.object_id) for entry in _tracked_entries(Path(root)) if entry.mode != b"160000"
    )


def seal_tracked_files(
    name: str,
    root: Path | str,
    paths: Sequence[str],
    *,
    commit: str,
    generated: Mapping[str, Path],
    snapshot_parent: Path | str,
) -> SealedRepoSnapshot:
    """Seal the tracked files ``paths`` of the clean Git top-level ``root`` at ``commit``, with the files ``generated``
    maps to their paths in the sealed tree.

    The record's source state covers only ``paths``.
    """
    source_root = Path(root).expanduser().resolve()
    if _git(source_root, "rev-parse", "--show-cdup") != b"\n":
        raise RepoSnapshotSourceFault(f"configured repo root must equal the Git top level: {source_root}")
    if _head_commit(source_root) != commit:
        raise RepoSnapshotSourceFault("Git HEAD changed while sealing the project.")
    if _is_dirty(source_root):
        raise RepoSnapshotSourceFault("Commit the project's uncommitted changes before running remotely.")
    tracked = _tracked_entries(source_root)
    by_path = {entry.path.as_posix(): entry for entry in tracked}
    entries = []
    for path in sorted(paths):
        entry = by_path.get(path)
        if entry is None or entry.mode not in (b"100644", b"100755"):
            raise RepoSnapshotSourceFault(f"{source_root / path} is not a file committed to the project.")
        entries.append(entry)

    parent = Path(snapshot_parent).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    build_root = Path(tempfile.mkdtemp(prefix=".repo-snapshot-", dir=parent))
    try:
        source_state_sha256 = _observe_source_state(
            source_root, commit=commit, entries=entries, destination_root=build_root,
        )
        _assert_git_state_unchanged(source_root, expected_commit=commit, expected_entries=tracked, expected_dirty=False)
        if _observe_source_state(source_root, commit=commit, entries=entries) != source_state_sha256:
            raise RepoSnapshotSourceFault(f"tracked working-tree state changed while sealing {name!r}")
        for destination, source in generated.items():
            relative = _validated_relative_path(Path(destination))
            target = build_root / relative
            if target.exists() or target.is_symlink():
                raise RepoSnapshotSourceFault(f"generated file collides with a sealed file: {destination}")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        content_sha256, file_count = snapshot_tree_identity(build_root)
        staging_root = repo_snapshot_path(parent, name, content_sha256)
        staging_root.parent.mkdir(parents=True, exist_ok=True)
        _publish_sealed_snapshot(build_root, staging_root, content_sha256, file_count)
        return SealedRepoSnapshot(
            name=name,
            source_root=source_root,
            staging_root=staging_root,
            record=RepoSnapshotRecord(
                commit=commit, dirty=False, content_sha256=content_sha256,
                source_state_sha256=source_state_sha256, file_count=file_count,
            ),
        )
    except Exception:
        if build_root.exists():
            _remove_tree(build_root)
        raise


def repo_snapshot_path(parent: Path, name: str, content_sha256: str) -> Path:
    name_key = hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]
    return parent / name_key / content_sha256


def restore_repo_snapshots(
    repos: Mapping[str, Path | str],
    manifest: RepoSnapshotManifest,
    *,
    snapshot_parent: Path | str,
) -> SealedRepoSnapshots:
    """Restore and verify sealed local snapshot authority from durable state."""
    if set(repos) != set(manifest.repos):
        raise RepoSnapshotError("persisted repo snapshot names do not match configured repos")
    parent = Path(snapshot_parent).expanduser().resolve()
    snapshots: dict[str, SealedRepoSnapshot] = {}
    for name, root in sorted(repos.items()):
        record = manifest.repos[name]
        staging_root = repo_snapshot_path(parent, name, record.content_sha256)
        if not staging_root.is_dir():
            raise RepoSnapshotCacheFault(f"sealed repo snapshot is unavailable: {staging_root}")
        if not _cache_entry_matches(staging_root, record.content_sha256, record.file_count):
            raise RepoSnapshotCacheFault(
                "sealed snapshot cache entry is damaged: its bytes no longer match the "
                f"content address holding them: {staging_root}"
            )
        _verify_distribution_provenance(staging_root, record)
        _seal_tree_modes(staging_root)
        snapshots[name] = SealedRepoSnapshot(
            name=name,
            source_root=Path(root).expanduser().resolve(),
            staging_root=staging_root,
            record=record,
        )
    return SealedRepoSnapshots(manifest=manifest, snapshots=snapshots)


def snapshot_manifest_digest(manifest: RepoSnapshotManifest) -> str:
    """Return the stable identity used to bind snapshot bytes into reuse keys."""
    payload = manifest.model_dump_json(exclude_none=True, by_alias=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_repo_snapshot(
    root: Path | str,
    *,
    content_sha256: str,
    file_count: int,
) -> None:
    """Fail closed unless a transferred tree still matches its recorded sealed identity.

    This checks arbitrary bytes — typically a transfer destination — against a recorded
    manifest authority, so a mismatch is a genuine content mismatch and never a local
    cache fault. Sealed cache entries are checked against the content address holding
    them instead, and report `RepoSnapshotCacheFault`.
    """
    observed_sha256, observed_count = snapshot_tree_identity(Path(root))
    if observed_sha256 != content_sha256 or observed_count != file_count:
        raise RepoSnapshotError(f"sealed repo snapshot digest mismatch: {root}")


def _add_distribution_provenance(
    *,
    source_root: Path,
    snapshot_root: Path,
    commit: str,
) -> str | None:
    """Add Feedbax's canonical generated provenance to a sealed Feedbax source."""
    pyproject = snapshot_root / "pyproject.toml"
    try:
        metadata = pyproject.lstat()
        if not stat.S_ISREG(metadata.st_mode):
            return None
        document = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return None
    project = document.get("project")
    if not isinstance(project, Mapping) or project.get("name") != "feedbax":
        return None

    try:
        encoded = build_provenance_from_git(source_root)
        revision = verify_provenance_bytes(snapshot_root / "feedbax", encoded)
    except DistributionProvenanceError as exc:
        raise RepoSnapshotSourceFault(
            f"cannot seal a distribution-buildable Feedbax snapshot: {exc}"
        ) from exc
    if revision != commit:
        raise RepoSnapshotSourceFault(
            "generated Feedbax distribution provenance does not match the sealed commit"
        )
    destination = snapshot_root.joinpath(*PurePosixPath(PROVENANCE_PATH).parts)
    if destination.exists() or destination.is_symlink():
        raise RepoSnapshotSourceFault(
            f"generated Feedbax distribution provenance path is already tracked: {PROVENANCE_PATH}"
        )
    destination.write_bytes(encoded)
    return hashlib.sha256(encoded).hexdigest()


def _verify_distribution_provenance(root: Path, record: RepoSnapshotRecord) -> None:
    if record.distribution_provenance_sha256 is None:
        return
    path = root.joinpath(*PurePosixPath(PROVENANCE_PATH).parts)
    try:
        metadata = path.lstat()
        if not stat.S_ISREG(metadata.st_mode):
            raise OSError("not a regular file")
        encoded = path.read_bytes()
    except OSError as exc:
        raise RepoSnapshotCacheFault(
            f"sealed snapshot distribution provenance is unavailable: {path}"
        ) from exc
    if hashlib.sha256(encoded).hexdigest() != record.distribution_provenance_sha256:
        raise RepoSnapshotCacheFault(
            f"sealed snapshot distribution provenance digest mismatch: {path}"
        )
    try:
        revision = verify_provenance_bytes(root / "feedbax", encoded)
    except DistributionProvenanceError as exc:
        raise RepoSnapshotCacheFault(
            f"sealed Feedbax distribution provenance is invalid: {exc}"
        ) from exc
    if revision != record.commit:
        raise RepoSnapshotCacheFault(
            "sealed Feedbax distribution provenance does not match its recorded commit"
        )


def git_common_dir(root: Path) -> Path | None:
    """Return the Git common directory of a checkout, or None when there is no checkout."""
    try:
        result = subprocess_run(
            [
                "git",
                "-C",
                os.fspath(root),
                "rev-parse",
                "--path-format=absolute",
                "--git-common-dir",
            ],
            check=False,
            stdout=PIPE,
            stderr=PIPE,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    common_dir = os.fsdecode(result.stdout).strip()
    return Path(common_dir).resolve() if common_dir else None


def _git(root: Path, *args: str) -> bytes:
    try:
        return subprocess_run(
            ["git", "-C", os.fspath(root), *args],
            check=True,
            stdout=PIPE,
            stderr=PIPE,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        ).stdout
    except CalledProcessError as exc:
        detail = os.fsdecode(exc.stderr).strip() or f"exit={exc.returncode}"
        raise RepoSnapshotSourceFault(f"Git snapshot query failed for {root}: {detail}") from exc


def _tracked_entries(root: Path) -> list[_TrackedEntry]:
    records = _git(root, "ls-files", "--stage", "-z").split(b"\0")
    entries: list[_TrackedEntry] = []
    for record in records:
        if not record:
            continue
        metadata, separator, path_bytes = record.partition(b"\t")
        parts = metadata.split(b" ")
        if not separator or len(parts) != 3:
            raise RepoSnapshotSourceFault("git ls-files returned an invalid tracked-path record")
        mode, object_id, stage = parts
        if stage != b"0":
            raise RepoSnapshotSourceFault(
                f"unmerged tracked path cannot be sealed: {os.fsdecode(path_bytes)!r}"
            )
        entries.append(_TrackedEntry(mode=mode, object_id=object_id, path_bytes=path_bytes))
    return sorted(entries, key=lambda entry: entry.path_bytes)


def _head_commit(root: Path) -> str:
    return os.fsdecode(_git(root, "rev-parse", "HEAD").strip())


def _is_dirty(root: Path) -> bool:
    return bool(_git(root, "status", "--porcelain=v1", "-z"))


def _assert_git_state_unchanged(
    root: Path,
    *,
    expected_commit: str,
    expected_entries: list[_TrackedEntry],
    expected_dirty: bool,
) -> None:
    if _head_commit(root) != expected_commit:
        raise RepoSnapshotSourceFault("Git HEAD changed while sealing the working-tree snapshot")
    if _tracked_entries(root) != expected_entries:
        raise RepoSnapshotSourceFault("Git index changed while sealing the working-tree snapshot")
    if _is_dirty(root) != expected_dirty:
        raise RepoSnapshotSourceFault(
            "Git working-tree dirty state changed while sealing the snapshot"
        )


def _observe_source_state(
    root: Path,
    *,
    commit: str,
    entries: list[_TrackedEntry],
    destination_root: Path | None = None,
) -> str:
    """Observe tracked source entries without following links.

    When ``destination_root`` is present, the same opened descriptors that establish
    source identity provide the copied bytes and executable modes. A second observation
    without a destination proves that no tracked source fact changed across the copy.
    """
    nofollow = getattr(os, "O_NOFOLLOW", None)
    directory = getattr(os, "O_DIRECTORY", None)
    if nofollow is None or directory is None:
        raise RepoSnapshotSourceFault(
            "safe repo snapshot sealing requires O_NOFOLLOW and O_DIRECTORY support"
        )
    try:
        root_descriptor = os.open(root, os.O_RDONLY | directory | nofollow)
    except OSError as exc:
        raise RepoSnapshotSourceFault(
            f"cannot open repo root without following links: {root}: {exc}"
        ) from exc
    digest = hashlib.sha256()
    hash_field(digest, b"feedbax.repo-snapshot-source-state.v1")
    hash_field(digest, commit.encode("ascii"))
    try:
        for entry in entries:
            relative = _validated_relative_path(entry.path)
            hash_field(digest, entry.path_bytes)
            hash_field(digest, entry.mode)
            hash_field(digest, entry.object_id)
            parent_descriptor = _open_parent_descriptor(
                root_descriptor,
                relative,
                nofollow=nofollow,
                directory=directory,
            )
            if parent_descriptor is None:
                hash_field(digest, b"missing")
                continue
            try:
                _observe_source_entry(
                    parent_descriptor,
                    relative,
                    digest=digest,
                    destination_root=destination_root,
                    nofollow=nofollow,
                )
            finally:
                os.close(parent_descriptor)
    finally:
        os.close(root_descriptor)
    return digest.hexdigest()


def _open_parent_descriptor(
    root_descriptor: int,
    relative: Path,
    *,
    nofollow: int,
    directory: int,
) -> int | None:
    descriptor = os.dup(root_descriptor)
    try:
        for part in relative.parts[:-1]:
            try:
                child = os.open(
                    part,
                    os.O_RDONLY | directory | nofollow,
                    dir_fd=descriptor,
                )
            except FileNotFoundError:
                os.close(descriptor)
                return None
            except OSError as exc:
                raise RepoSnapshotSourceFault(
                    f"cannot traverse tracked path without following links: {relative}: {exc}"
                ) from exc
            os.close(descriptor)
            descriptor = child
        return descriptor
    except Exception:
        try:
            os.close(descriptor)
        except OSError:
            pass
        raise


def _observe_source_entry(
    parent_descriptor: int,
    relative: Path,
    *,
    digest: Any,
    destination_root: Path | None,
    nofollow: int,
) -> None:
    leaf = relative.name
    try:
        before = os.stat(leaf, dir_fd=parent_descriptor, follow_symlinks=False)
    except FileNotFoundError:
        hash_field(digest, b"missing")
        return
    except OSError as exc:
        raise RepoSnapshotSourceFault(
            f"cannot inspect tracked source path {relative}: {exc}"
        ) from exc

    if stat.S_ISLNK(before.st_mode):
        _observe_symlink_source(
            parent_descriptor,
            leaf,
            relative,
            before=before,
            digest=digest,
            destination_root=destination_root,
        )
        return
    if not stat.S_ISREG(before.st_mode):
        raise RepoSnapshotSourceFault(f"tracked source path has unsafe file type: {relative}")
    _observe_regular_source(
        parent_descriptor,
        leaf,
        relative,
        before=before,
        digest=digest,
        destination_root=destination_root,
        nofollow=nofollow,
    )


def _observe_symlink_source(
    parent_descriptor: int,
    leaf: str,
    relative: Path,
    *,
    before: os.stat_result,
    digest: Any,
    destination_root: Path | None,
) -> None:
    try:
        target = os.readlink(leaf, dir_fd=parent_descriptor)
        after = os.stat(leaf, dir_fd=parent_descriptor, follow_symlinks=False)
    except OSError as exc:
        raise RepoSnapshotSourceFault(
            f"tracked symlink changed while being read: {relative}"
        ) from exc
    if not stat.S_ISLNK(after.st_mode) or _stat_identity(before) != _stat_identity(after):
        raise RepoSnapshotSourceFault(f"tracked symlink changed while being read: {relative}")
    hash_field(digest, b"120000")
    hash_field(digest, os.fsencode(target))
    if destination_root is not None:
        destination = destination_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(target, destination)


def _observe_regular_source(
    parent_descriptor: int,
    leaf: str,
    relative: Path,
    *,
    before: os.stat_result,
    digest: Any,
    destination_root: Path | None,
    nofollow: int,
) -> None:
    try:
        descriptor = os.open(leaf, os.O_RDONLY | nofollow, dir_fd=parent_descriptor)
    except OSError as exc:
        raise RepoSnapshotSourceFault(
            f"cannot open tracked file without following links: {relative}: {exc}"
        ) from exc
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or not _same_opened_object(before, opened):
            raise RepoSnapshotSourceFault(
                f"tracked file changed before it could be read: {relative}"
            )
        mode = b"100755" if opened.st_mode & 0o111 else b"100644"
        hash_field(digest, mode)
        destination = destination_root / relative if destination_root is not None else None
        output = None
        if destination is not None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            output = destination.open("wb")
        try:
            _stream_regular_source(descriptor, output, digest)
        finally:
            if output is not None:
                output.close()
        after = os.fstat(descriptor)
        if _stat_identity(opened) != _stat_identity(after):
            raise RepoSnapshotSourceFault(f"tracked file changed while being read: {relative}")
        if destination is not None:
            destination.chmod(0o755 if mode == b"100755" else 0o644)
    finally:
        os.close(descriptor)


def _stream_regular_source(descriptor: int, output: Any, digest: Any) -> None:
    while chunk := os.read(descriptor, 1024 * 1024):
        if output is not None:
            output.write(chunk)
        digest.update(len(chunk).to_bytes(8, "big"))
        digest.update(chunk)
    digest.update((0).to_bytes(8, "big"))


def _same_opened_object(before: os.stat_result, opened: os.stat_result) -> bool:
    return (
        before.st_dev,
        before.st_ino,
        stat.S_IFMT(before.st_mode),
    ) == (
        opened.st_dev,
        opened.st_ino,
        stat.S_IFMT(opened.st_mode),
    )


def _stat_identity(metadata: os.stat_result) -> tuple[int, ...]:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _validated_relative_path(path: Path) -> Path:
    pure = PurePosixPath(path.as_posix())
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
        raise RepoSnapshotSourceFault(f"unsafe tracked path: {path!s}")
    return Path(*pure.parts)


def _publish_sealed_snapshot(
    build_root: Path,
    staging_root: Path,
    content_sha256: str,
    file_count: int,
) -> None:
    """Publish a verified build tree atomically at its content-addressed path.

    The tree is sealed read-only before it is published, so the rename makes an already
    final tree visible in one step and a concurrent reader can never observe a tree
    mid-seal. Sealing the top-level directory is the one exception: a directory whose own
    mode lacks write permission cannot be renamed, so it is sealed immediately after
    publication. That trailing chmod changes neither the tree digest, which encodes only
    the executable bit, nor its readability.

    Hold the cache namespace lock from inspection through publication so a stale damage
    check cannot quarantine a valid replacement published by another sealer.
    """
    _seal_tree_modes(build_root, include_root=False)
    build_root.chmod(0o755)
    with (staging_root.parent / ".publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if staging_root.exists():
            if _cache_entry_matches(staging_root, content_sha256, file_count):
                _seal_tree_modes(staging_root)
                _remove_tree(build_root)
                return
            _quarantine_cache_entry(staging_root)
        os.replace(build_root, staging_root)
        staging_root.chmod(0o555)


def _cache_entry_matches(root: Path, content_sha256: str, file_count: int) -> bool:
    """Report whether a cache entry still holds the bytes its path claims."""
    try:
        observed_sha256, observed_count = snapshot_tree_identity(root)
    except (OSError, RepoSnapshotError):
        return False
    return observed_sha256 == content_sha256 and observed_count == file_count


def _quarantine_cache_entry(staging_root: Path) -> None:
    """Move a damaged cache entry aside so a verified tree can take its place."""
    quarantine = Path(
        tempfile.mkdtemp(prefix=f".damaged-{staging_root.name}-", dir=staging_root.parent)
    )
    try:
        staging_root.chmod(0o755)
        os.replace(staging_root, quarantine)
    except OSError as exc:
        quarantine.rmdir()
        raise RepoSnapshotCacheFault(
            f"damaged sealed snapshot cache entry cannot be quarantined: {staging_root}"
        ) from exc
    try:
        _remove_tree(quarantine)
    except OSError:
        # The entry is already out of the content-addressed namespace and inert; leaving
        # the quarantined bytes behind must not fail the run that repaired the cache.
        pass


def _seal_tree_modes(root: Path, *, include_root: bool = True) -> None:
    """Remove write permission from the content-addressed authority tree."""
    root_key = os.path.normpath(os.fspath(root))
    for directory, _subdirs, files in os.walk(root):
        directory_path = Path(directory)
        for filename in files:
            path = directory_path / filename
            if not path.is_symlink():
                path.chmod(0o555 if path.stat().st_mode & 0o111 else 0o444)
        if include_root or os.path.normpath(directory) != root_key:
            directory_path.chmod(0o555)


def _remove_tree(root: Path) -> None:
    for directory, subdirs, files in os.walk(root):
        directory_path = Path(directory)
        directory_path.chmod(0o755)
        for name in [*subdirs, *files]:
            path = directory_path / name
            if not path.is_symlink():
                path.chmod(0o755 if path.is_dir() else 0o644)
    shutil.rmtree(root)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Verify a sealed Feedbax repo snapshot")
    parser.add_argument("command", choices=("verify",))
    parser.add_argument("--root", required=True)
    parser.add_argument("--content-sha256", required=True)
    parser.add_argument("--file-count", required=True, type=int)
    args = parser.parse_args()
    verify_repo_snapshot(
        args.root,
        content_sha256=args.content_sha256,
        file_count=args.file_count,
    )


if __name__ == "__main__":
    _main()
