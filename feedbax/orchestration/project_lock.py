"""The uv project a remote session syncs as locked."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path, PurePosixPath
import subprocess
import tempfile
import tomllib
import zipfile

from pydantic import ConfigDict, Field, field_validator, model_validator

from feedbax.contracts.base import StrictModel
from feedbax.orchestration.repo_snapshot import (
    RepoSnapshotError, RepoSnapshotRecord, RepoSnapshotSourceFault, repo_snapshot_path, seal_tracked_files,
    tracked_object_ids, verify_repo_snapshot,
)
from feedbax.revision import FeedbaxRevisionError, resolve_feedbax_provenance


class ProjectLock(StrictModel):
    """A uv project at one clean Git commit, sealed as its ``pyproject.toml``, its ``uv.lock`` and the wheel built from
    it, and the commit of the Feedbax that Studio runs and a venue installs beside it."""

    model_config = ConfigDict(frozen=True)

    project_dir: str
    """The directory of the ``pyproject.toml``, ``uv.lock`` and wheel, relative to the repository and the sealed tree."""
    snapshot: RepoSnapshotRecord
    """The sealed tree; its source state covers the two tracked files."""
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


def _build_wheel(root: Path, uv: Path, out: Path) -> Path:
    """The pure-Python wheel that the project's build backend makes from ``root`` with This Mac's ``uv``."""
    environment = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    try:
        built = subprocess.run(
            [str(uv), "build", "--wheel", "--out-dir", str(out), str(root)],
            env=environment, capture_output=True, check=False, timeout=300,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RepoSnapshotSourceFault(f"Could not build the package of {root / 'pyproject.toml'}.") from error
    wheels = list(out.glob("*.whl"))
    if built.returncode or len(wheels) != 1:
        raise RepoSnapshotSourceFault(
            f"The package of {root / 'pyproject.toml'} did not build. Run `uv build --wheel` there to see why."
        )
    (wheel,) = wheels
    if wheel.name.removesuffix(".whl").split("-")[-3:] != ["py3", "none", "any"]:
        raise RepoSnapshotSourceFault(
            f"The package of {root / 'pyproject.toml'} builds for This Mac only ({wheel.name}); "
            "a machine installs only a pure-Python py3-none-any wheel."
        )
    return wheel


def _require_tracked_members(wheel: Path, top: Path) -> None:
    """Refuse a wheel holding a file, outside its ``.dist-info``, whose bytes are not those of a tracked file."""
    tracked = tracked_object_ids(top)
    algorithm = "sha1" if len(next(iter(tracked), "0" * 40)) == 40 else "sha256"
    with zipfile.ZipFile(wheel) as archive:
        for member in archive.infolist():
            top_level = member.filename.split("/", 1)[0]
            if member.is_dir() or top_level.endswith(".dist-info"):
                continue
            data = archive.read(member)
            if hashlib.new(algorithm, b"blob %d\0" % len(data) + data).hexdigest() not in tracked:
                raise RepoSnapshotSourceFault(
                    f"The package of {top} holds {member.filename}, which is not a file committed to the project."
                )


def _cached(cache: Path, parent: Path) -> RepoSnapshotRecord | None:
    """The record of the sealed tree in ``cache``, while that tree is intact."""
    try:
        record = RepoSnapshotRecord.model_validate_json(cache.read_bytes())
        verify_repo_snapshot(
            repo_snapshot_path(parent, "project", record.content_sha256),
            content_sha256=record.content_sha256, file_count=record.file_count,
        )
    except (OSError, ValueError, RepoSnapshotError):
        return None
    return record


def seal_project_lock(root: Path, snapshot_parent: Path, *, uv: Path) -> ProjectLock:
    """Seal the uv project at ``root`` in a clean checkout, whose lock is current by ``uv`` on This Mac, as its
    ``pyproject.toml``, its ``uv.lock`` and the wheel that ``uv`` builds from it, with the commit of the Feedbax this
    Studio runs; a venue installs that Feedbax's wheel, whatever the lock names.

    The sealed tree is built once for a commit and project directory, and reused while it is intact."""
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
        commit = os.fsdecode(subprocess.check_output(
            ["git", "-C", str(top), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, timeout=5,
        )).strip()
        dirty = bool(subprocess.check_output(
            ["git", "-C", str(top), "status", "--porcelain=v1", "-z"], stderr=subprocess.DEVNULL, timeout=30,
        ))
    except (OSError, subprocess.SubprocessError) as error:
        raise RepoSnapshotSourceFault(f"{root} is not in a Git checkout.") from error
    if dirty:
        raise RepoSnapshotSourceFault("Commit the project's uncommitted changes before running remotely.")
    project_dir = PurePosixPath(root.relative_to(top).as_posix())
    parent = Path(snapshot_parent).resolve()
    key = hashlib.sha256(b"\0".join((commit.encode(), os.fsencode(root)))).hexdigest()
    cache = parent / "locks" / f"{key}.json"
    record = _cached(cache, parent)
    if record is None:
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".wheel-", dir=parent) as out:
            wheel = _build_wheel(root, uv, Path(out))
            _require_tracked_members(wheel, top)
            record = seal_tracked_files(
                "project", top, [(project_dir / name).as_posix() for name in ("pyproject.toml", "uv.lock")],
                commit=commit, generated={(project_dir / wheel.name).as_posix(): wheel}, snapshot_parent=parent,
            ).record
        cache.parent.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as stream:
            stream.write(record.model_dump_json().encode())
        os.replace(stream.name, cache)
    return ProjectLock(project_dir=project_dir.as_posix(), snapshot=record, feedbax=studio.revision)
