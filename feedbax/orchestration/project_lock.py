"""The uv project a remote session syncs as locked."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import subprocess
import tomllib
from urllib.parse import urlsplit

from pydantic import ConfigDict, Field, field_validator, model_validator

from feedbax.contracts.base import StrictModel
from feedbax.orchestration.repo_snapshot import RepoSnapshotRecord, RepoSnapshotSourceFault, seal_repo_snapshot
from feedbax.revision import FeedbaxRevisionError, resolve_feedbax_provenance


class ProjectLock(StrictModel):
    """A uv project in one clean, sealed Git snapshot, and the Feedbax commit its lock names."""

    model_config = ConfigDict(frozen=True)

    project_dir: str
    """The directory of the ``pyproject.toml`` and ``uv.lock``, relative to the sealed repository."""
    snapshot: RepoSnapshotRecord
    feedbax: str = Field(pattern=r"^[0-9a-f]{40}$")

    @field_validator("project_dir")
    @classmethod
    def _relative_directory(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or path.as_posix() != value or "\x00" in value or "\\" in value:
            raise ValueError("The project directory must be relative to the sealed repository.")
        return value

    @model_validator(mode="after")
    def _clean(self) -> ProjectLock:
        if self.snapshot.dirty:
            raise ValueError("Remote projects require a clean Git commit.")
        return self


REMOTE_GROUP = "remote"
"""The dependency group a venue syncs; its Feedbax source names a commit, while local syncs may name a checkout."""


def locked_feedbax_commit(root: Path) -> str:
    """The Feedbax commit that the lock in ``root`` names for a venue."""
    lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
    commits = {
        urlsplit(package["source"]["git"]).fragment for package in lock.get("package", ())
        if package.get("name") == "feedbax" and "git" in package.get("source", {})
    }
    if len(commits) != 1:
        raise RepoSnapshotSourceFault(
            f"{root / 'uv.lock'} must lock Feedbax at exactly one commit, the source of its "
            f"{REMOTE_GROUP!r} dependency group; it locks {len(commits)}."
        )
    (commit,) = commits
    return commit


def seal_project_lock(root: Path, snapshot_parent: Path) -> ProjectLock:
    """Seal the clean repository holding the uv project at ``root``, whose lock names this Feedbax's commit."""
    root = root.resolve(strict=True)
    groups = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8")).get("dependency-groups", {})
    if REMOTE_GROUP not in groups:
        raise RepoSnapshotSourceFault(
            f"{root / 'pyproject.toml'} has no {REMOTE_GROUP!r} dependency group, which a machine installs."
        )
    feedbax = locked_feedbax_commit(root)
    try:
        studio = resolve_feedbax_provenance()
    except FeedbaxRevisionError as error:
        raise RepoSnapshotSourceFault(f"This Studio's Feedbax has no commit a machine can install: {error}") from error
    if studio.dirty:
        raise RepoSnapshotSourceFault(
            f"This Studio runs Feedbax from {studio.source_path} with uncommitted changes; a machine needs a commit."
        )
    running = studio.revision
    if feedbax != running:
        raise RepoSnapshotSourceFault(
            f"{root / 'uv.lock'} locks Feedbax {feedbax[:12]}, and this Studio runs Feedbax {running[:12]}. "
            "Lock the project to this commit, or launch Studio from the locked one."
        )
    try:
        top = Path(os.fsdecode(subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel"], stderr=subprocess.DEVNULL, timeout=5,
        )).strip()).resolve(strict=True)
    except (OSError, subprocess.SubprocessError) as error:
        raise RepoSnapshotSourceFault(f"{root} is not in a Git checkout.") from error
    sealed = seal_repo_snapshot("project", top, snapshot_parent=snapshot_parent, require_clean=True)
    for path in sealed.staging_root.rglob("*"):
        if path.is_symlink() and (
            Path(os.readlink(path)).is_absolute() or not path.resolve().is_relative_to(sealed.staging_root)
        ):
            raise RepoSnapshotSourceFault("The project contains a link outside its sealed Git checkout.")
    return ProjectLock(
        project_dir=root.relative_to(top).as_posix(), snapshot=sealed.record, feedbax=feedbax,
    )
