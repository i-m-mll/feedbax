"""The uv project a remote session syncs as locked."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import subprocess
import tomllib

from pydantic import ConfigDict, Field, field_validator, model_validator

from feedbax.contracts.base import StrictModel
from feedbax.orchestration.repo_snapshot import RepoSnapshotRecord, RepoSnapshotSourceFault, seal_repo_snapshot
from feedbax.revision import FeedbaxRevisionError, resolve_feedbax_provenance


class ProjectLock(StrictModel):
    """A uv project in one clean, sealed Git snapshot, and the commit of the Feedbax that Studio runs and a venue
    installs beside it."""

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
"""The dependency group a venue syncs, without Feedbax, which the venue installs from Studio's own wheel. A venue syncs
with ``--frozen``, which installs from the lock without reading its sources; the seal checks on This Mac that the lock
is current."""


def _require_current(root: Path, uv: Path) -> None:
    """Refuse a lock that ``uv lock --check`` finds out of date with ``root``'s ``pyproject.toml``."""
    environment = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    try:
        checked = subprocess.run(
            [str(uv), "lock", "--check", "--project", str(root)],
            env=environment, capture_output=True, text=True, check=False, timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RepoSnapshotSourceFault(f"Could not check {root / 'uv.lock'}: {type(error).__name__}.") from error
    if checked.returncode:
        raise RepoSnapshotSourceFault(
            f"{root / 'uv.lock'} is out of date with {root / 'pyproject.toml'}. Run `uv lock` there and commit it."
        )


def seal_project_lock(root: Path, snapshot_parent: Path, *, uv: Path) -> ProjectLock:
    """Seal the clean repository holding the uv project at ``root``, whose lock is current by ``uv`` on This Mac, with
    the commit of the Feedbax this Studio runs; a venue installs that Feedbax's wheel, whatever the lock names."""
    root = root.resolve(strict=True)
    groups = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8")).get("dependency-groups", {})
    if REMOTE_GROUP not in groups:
        raise RepoSnapshotSourceFault(
            f"{root / 'pyproject.toml'} has no {REMOTE_GROUP!r} dependency group, which a machine installs."
        )
    try:
        studio = resolve_feedbax_provenance()
    except FeedbaxRevisionError as error:
        raise RepoSnapshotSourceFault(f"This Studio's Feedbax has no commit a machine can install: {error}") from error
    if studio.dirty:
        raise RepoSnapshotSourceFault(
            f"This Studio runs Feedbax from {studio.source_path} with uncommitted changes; a machine needs a commit."
        )
    _require_current(root, uv)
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
        project_dir=root.relative_to(top).as_posix(), snapshot=sealed.record, feedbax=studio.revision,
    )
