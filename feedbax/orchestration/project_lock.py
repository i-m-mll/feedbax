"""The uv project a remote session syncs as locked."""

from __future__ import annotations

from functools import cache
import os
from pathlib import Path, PurePosixPath
import subprocess
from tempfile import TemporaryDirectory
import tomllib
from urllib.parse import urlsplit, urlunsplit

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


@cache
def _require_published(url: str, commit: str) -> None:
    """Refuse a Feedbax commit that a machine cannot fetch from ``url``; a commit once found there is not fetched
    again."""
    with TemporaryDirectory(prefix="feedbax-published-") as scratch:
        try:
            subprocess.run(["git", "init", "--quiet", scratch], check=True, capture_output=True, timeout=10)
            fetched = subprocess.run(
                ["git", "-C", scratch, "fetch", "--quiet", "--depth=1", "--filter=tree:0", url, commit],
                capture_output=True, check=False, timeout=60,
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise RepoSnapshotSourceFault(f"Could not reach {url}: {type(error).__name__}.") from error
    if fetched.returncode:
        raise RepoSnapshotSourceFault(
            f"Feedbax {commit[:12]} is not on {url}, where a machine fetches it. Push it, then quote again."
        )


def seal_project_lock(root: Path, snapshot_parent: Path, *, uv: Path) -> ProjectLock:
    """Seal the clean repository holding the uv project at ``root``, whose lock is current by ``uv`` on This Mac and
    names this Feedbax's commit, on a Git URL a machine can fetch it from."""
    root = root.resolve(strict=True)
    groups = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8")).get("dependency-groups", {})
    if REMOTE_GROUP not in groups:
        raise RepoSnapshotSourceFault(
            f"{root / 'pyproject.toml'} has no {REMOTE_GROUP!r} dependency group, which a machine installs."
        )
    url, feedbax = locked_feedbax_source(root)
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
    _require_current(root, uv)
    _require_published(url, feedbax)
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
