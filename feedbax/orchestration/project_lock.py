"""The uv project a remote session syncs as locked."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import subprocess
import tomllib
from urllib.parse import urlsplit, urlunsplit

from pydantic import ConfigDict, Field, field_validator, model_validator

from feedbax.contracts.base import StrictModel
from feedbax.orchestration.repo_snapshot import RepoSnapshotRecord, RepoSnapshotSourceFault, seal_repo_snapshot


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
"""The dependency group a venue syncs; its Feedbax source names a Git commit, while other groups may name a checkout
on This Mac. A venue syncs with ``--frozen``, which installs from the lock without reading the other groups' sources;
the seal checks on This Mac that the lock is current."""


def locked_feedbax_source(root: Path) -> tuple[str, str]:
    """The Git URL and commit that the lock in ``root`` names for Feedbax on a venue."""
    lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
    sources = {
        urlsplit(package["source"]["git"]) for package in lock.get("package", ())
        if package.get("name") == "feedbax" and "git" in package.get("source", {})
    }
    if len(sources) != 1:
        raise RepoSnapshotSourceFault(
            f"{root / 'uv.lock'} must lock Feedbax at exactly one commit, the source of its "
            f"{REMOTE_GROUP!r} dependency group; it locks {len(sources)}."
        )
    (source,) = sources
    return urlunsplit((source.scheme, source.netloc, source.path, "", "")), source.fragment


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
    """Seal the clean repository holding the uv project at ``root``, whose lock is current by ``uv`` on This Mac.

    Hotwire (issue 5808c93): the machine installs Studio's own Feedbax build in place of the commit the lock names,
    so the lock's commit need not equal Studio's nor be published."""
    root = root.resolve(strict=True)
    groups = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8")).get("dependency-groups", {})
    if REMOTE_GROUP not in groups:
        raise RepoSnapshotSourceFault(
            f"{root / 'pyproject.toml'} has no {REMOTE_GROUP!r} dependency group, which a machine installs."
        )
    _url, feedbax = locked_feedbax_source(root)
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
        project_dir=root.relative_to(top).as_posix(), snapshot=sealed.record, feedbax=feedbax,
    )
