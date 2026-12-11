"""The uv project a remote session syncs as locked, with the Feedbax it imports."""

from __future__ import annotations

from collections.abc import Callable, Collection
import hashlib
import os
from pathlib import Path, PurePosixPath
import subprocess
import tempfile
import tomllib
import zipfile

from pydantic import ConfigDict, Field, field_validator, model_validator

from feedbax.host import cache as caches
from feedbax._atomic import write_bytes_atomic
from feedbax._distribution_provenance import DistributionProvenanceError, load_and_verify_provenance
from feedbax.contracts.base import StrictModel
from feedbax.contracts.strict_json import strict_model_validate_json
from feedbax.orchestration.repo_snapshot import (
    RepoSnapshotError, RepoSnapshotRecord, RepoSnapshotSourceFault, repo_snapshot_path, seal_tracked_files,
    tracked_object_ids, verify_repo_snapshot,
)


class ProjectLock(StrictModel):
    """A uv project at one clean Git commit, sealed as its ``pyproject.toml``, its ``uv.lock`` and the wheel built from
    it, beside the wheel of the Feedbax project the project imports when that is a local directory."""

    model_config = ConfigDict(frozen=True)

    project_dir: str
    """The directory of the ``pyproject.toml``, ``uv.lock`` and wheels, relative to the repository and the sealed tree."""
    snapshot: RepoSnapshotRecord
    """The sealed tree; its source state covers the two tracked files."""
    feedbax: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$", exclude_if=lambda value: value is None)
    """The commit of the local Feedbax project whose wheel the sealed tree holds, or None when a venue installs the
    Feedbax the lock names."""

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
"""The dependency group a venue syncs. A venue syncs with ``--frozen``, which installs from the lock without reading its
sources; the seal checks on This Mac that the lock is current."""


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


def _build_wheel(root: Path, uv: Path, out: Path, package: Path) -> Path:
    """The pure-Python wheel that the build backend makes from ``root`` with This Mac's ``uv``; refusals name
    ``package``, the ``pyproject.toml`` a person would build."""
    environment = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    try:
        built = subprocess.run(
            [str(uv), "build", "--wheel", "--out-dir", str(out), str(root)],
            env=environment, capture_output=True, check=False, timeout=300,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RepoSnapshotSourceFault(f"Could not build the package of {package}.") from error
    wheels = list(out.glob("*.whl"))
    if built.returncode or len(wheels) != 1:
        raise RepoSnapshotSourceFault(
            f"The package of {package} did not build. Run `uv build --wheel` there to see why."
        )
    (wheel,) = wheels
    if wheel.name.removesuffix(".whl").split("-")[-3:] != ["py3", "none", "any"]:
        raise RepoSnapshotSourceFault(
            f"The package of {package} builds for This Mac only ({wheel.name}); "
            "a machine installs only a pure-Python py3-none-any wheel."
        )
    return wheel


def _git(directory: Path, *arguments: str, timeout: float = 5) -> str:
    return os.fsdecode(subprocess.check_output(
        ["git", "-C", str(directory), *arguments], stderr=subprocess.DEVNULL, timeout=timeout,
    )).strip()


def _local_feedbax(root: Path) -> Path | None:
    """The directory of the Feedbax that ``root``'s lock names, or None when the lock names it from elsewhere."""
    packages = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8")).get("package", [])
    sources = [package.get("source", {}) for package in packages if package.get("name") == "feedbax"]
    if len(sources) != 1:
        raise RepoSnapshotSourceFault(
            f"{root / 'uv.lock'} must name one Feedbax for a machine to install; it names {len(sources)}."
        )
    (source,) = sources
    directory = source.get("editable", source.get("directory"))
    return None if directory is None else (root / directory).resolve()


def _feedbax_commit(source: Path) -> tuple[str, bool]:
    """The commit of the Feedbax project at ``source``, and whether it is a Git checkout. A project that is not, such as
    the one a Studio release carries, is identified by the provenance its ``feedbax`` package carries, which must match
    every byte of that package."""
    try:
        top = Path(_git(source, "rev-parse", "--show-toplevel")).resolve()
    except (OSError, subprocess.SubprocessError):
        top = None
    if top != source:
        try:
            return load_and_verify_provenance(source / "feedbax")[1], False
        except DistributionProvenanceError as error:
            raise RepoSnapshotSourceFault(
                f"The Feedbax at {source} is neither a Git checkout nor a Studio release's Feedbax project."
            ) from error
    try:
        commit = _git(source, "rev-parse", "--verify", "HEAD^{commit}")
        dirty = bool(_git(source, "status", "--porcelain=v1", timeout=30))
    except (OSError, subprocess.SubprocessError) as error:
        raise RepoSnapshotSourceFault(f"Could not read the Git status of the Feedbax at {source}.") from error
    if dirty:
        raise RepoSnapshotSourceFault(f"Commit the changes to Feedbax at {source} before running remotely.")
    return commit, True


def _feedbax_wheel(source: Path, snapshots: caches.Cache, uv: Path) -> tuple[str, Path]:
    """The commit of the Feedbax project at ``source`` and the wheel built from it, kept in ``snapshots`` by that
    commit. A Git checkout is built from a clone of its ``HEAD``; any other project is built as it is."""
    commit, checkout = _feedbax_commit(source)
    cache = snapshots.directory / "feedbax"
    kept = cache / commit
    if kept.is_dir():
        caches.touch(kept)
    else:
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".feedbax-", dir=cache) as work:
            root, out = (Path(work) / "feedbax" if checkout else source), Path(work) / "wheel"
            if checkout:
                try:
                    subprocess.run(
                        ["git", "clone", "--quiet", "--shared", "--no-checkout", str(source), str(root)],
                        capture_output=True, check=True, timeout=60,
                    )
                    _git(root, "checkout", "--quiet", "--detach", commit, timeout=60)
                except (OSError, subprocess.SubprocessError) as error:
                    raise RepoSnapshotSourceFault(f"Could not copy the Feedbax at {source} to build it.") from error
            _build_wheel(root, uv, out, source / "pyproject.toml")
            out.rename(kept)
        snapshots.wrote(caches.size(kept))
    (wheel,) = kept.glob("*.whl")
    return commit, wheel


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
    """The record of the sealed tree in ``cache``, while that tree is intact; a read of both."""
    try:
        record = strict_model_validate_json(RepoSnapshotRecord, cache.read_bytes())
        tree = repo_snapshot_path(parent, "project", record.content_sha256)
        verify_repo_snapshot(tree, content_sha256=record.content_sha256, file_count=record.file_count)
    except (OSError, ValueError, RepoSnapshotError):
        return None
    caches.touch(cache)
    caches.touch(tree)
    return record


def sealed_entries(parent: Path, lock: ProjectLock) -> tuple[Path, ...]:
    """The entries of the snapshot cache at ``parent`` that ``lock`` names."""
    tree = repo_snapshot_path(parent, "project", lock.snapshot.content_sha256)
    return (tree,) if lock.feedbax is None else (tree, parent / "feedbax" / lock.feedbax)


def seal_project_lock(
    root: Path, snapshot_parent: Path, *, uv: Path, held: Callable[[], Collection[Path]] = lambda: (),
) -> ProjectLock:
    """Seal the uv project at ``root`` in a clean checkout, whose lock is current by ``uv`` on This Mac, as its
    ``pyproject.toml``, its ``uv.lock`` and the wheel that ``uv`` builds from it. When the lock names Feedbax from a
    local directory, that directory must be a clean checkout or a Studio release's Feedbax project, and the wheel built
    from its commit is sealed beside the project's; otherwise a venue installs the Feedbax the lock names.

    The sealed tree is built once for a commit, project directory and Feedbax commit, and reused while it is intact.
    ``snapshot_parent`` is a `feedbax.host.cache.SNAPSHOTS` cache; ``held`` names the entries an open session holds."""
    root = root.resolve(strict=True)
    groups = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8")).get("dependency-groups", {})
    if REMOTE_GROUP not in groups:
        raise RepoSnapshotSourceFault(
            f"{root / 'pyproject.toml'} has no {REMOTE_GROUP!r} dependency group, which a machine installs."
        )
    _require_current(root, uv)
    try:
        top = Path(_git(root, "rev-parse", "--show-toplevel")).resolve(strict=True)
        commit = _git(top, "rev-parse", "HEAD")
        dirty = bool(_git(top, "status", "--porcelain=v1", "-z", timeout=30))
    except (OSError, subprocess.SubprocessError) as error:
        raise RepoSnapshotSourceFault(f"{root} is not in a Git checkout.") from error
    if dirty:
        raise RepoSnapshotSourceFault("Commit the project's uncommitted changes before running remotely.")
    project_dir = PurePosixPath(root.relative_to(top).as_posix())
    parent = Path(snapshot_parent).resolve()
    snapshots = caches.Cache(parent, caches.SNAPSHOTS, held)
    source = _local_feedbax(root)
    feedbax = None if source is None else _feedbax_wheel(source, snapshots, uv)
    key = hashlib.sha256(b"\0".join((
        commit.encode(), os.fsencode(root), (feedbax[0] if feedbax is not None else "lock").encode(),
    ))).hexdigest()
    cache = parent / "locks" / f"{key}.json"
    record = _cached(cache, parent)
    if record is None:
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".wheel-", dir=parent) as out:
            wheel = _build_wheel(root, uv, Path(out), root / "pyproject.toml")
            _require_tracked_members(wheel, top)
            wheels = (wheel,) if feedbax is None else (wheel, feedbax[1])
            record = seal_tracked_files(
                "project", top, [(project_dir / name).as_posix() for name in ("pyproject.toml", "uv.lock")],
                commit=commit, generated={(project_dir / path.name).as_posix(): path for path in wheels},
                snapshot_parent=parent,
            ).record
        write_bytes_atomic(cache, record.model_dump_json().encode())
        snapshots.wrote(caches.size(repo_snapshot_path(parent, "project", record.content_sha256)))
    return ProjectLock(
        project_dir=project_dir.as_posix(), snapshot=record, feedbax=feedbax[0] if feedbax is not None else None,
    )
