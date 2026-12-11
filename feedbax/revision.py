"""Resolve and verify the revision of the imported Feedbax package.

Use `assert_feedbax_revision_exact` at an execution boundary with a known
revision, and `resolve_feedbax_provenance` to record the revision together with
the state of the working tree.

The checkout revision is cached per package directory for the life of the
process. The cache records which revision supplied the code already loaded into
this interpreter. Working-tree status and wheel provenance are read when
requested because they can change independently of the loaded code.
"""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import feedbax
from feedbax._distribution_provenance import (
    PROVENANCE_FILENAME,
    DistributionProvenanceError,
    load_and_verify_provenance,
)
from feedbax._real_path import real_path

_GIT_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")

_GIT_ENVIRONMENT = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_OPTIONAL_LOCKS": "0",
    "LC_ALL": "C",
    "PATH": os.defpath,
}


class FeedbaxRevisionError(RuntimeError):
    """The loaded Feedbax package cannot satisfy a locked revision pin."""


def _feedbax_package_root() -> Path:
    """Return the resolved directory that supplied the imported Feedbax package."""
    source = getattr(feedbax, "__file__", None)
    if source is None:
        raise FeedbaxRevisionError("the imported Feedbax module has no source path")
    return real_path(source).parent


_CHECKOUT_REVISION_CACHE: dict[Path, str | None] = {}


def _resolve_checkout_revision(package_root: Path) -> str | None:
    """Return the memoized revision of the checkout that owns this package directory.

    Memoized per ``package_root`` for the life of the process; see the module
    docstring for why the imported package's commit identity cannot change once
    the interpreter has loaded it. A failure to resolve is not cached, so an
    unresolvable checkout raises identically on every call.

    A concurrent first call may compute the answer twice, which is harmless: the
    query is pure, and dictionary read/write is atomic under the GIL.
    """
    try:
        return _CHECKOUT_REVISION_CACHE[package_root]
    except KeyError:
        pass
    revision = _query_checkout_revision(package_root)
    _CHECKOUT_REVISION_CACHE[package_root] = revision
    return revision


def _reset_checkout_revision_cache() -> None:
    """Discard memoized checkout revisions so the next call re-queries Git.

    Only a host that knows the imported package's identity may legitimately have
    changed should call this — principally the test suite, where each test stands
    in for a fresh process over its own throwaway checkout.
    """
    _CHECKOUT_REVISION_CACHE.clear()


def _query_checkout_revision(package_root: Path) -> str | None:
    """Return a revision only when Git owns this exact package directory."""
    top_level = _run_git(package_root, ["rev-parse", "--show-toplevel"])
    if top_level is None or top_level.returncode != 0:
        return None
    checkout_root = Path(top_level.stdout.strip()).resolve()
    if package_root != checkout_root / "feedbax":
        return None
    tracked = _run_git(checkout_root, ["ls-files", "--error-unmatch", "feedbax/__init__.py"])
    if tracked is None or tracked.returncode != 0:
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(package_root), "rev-parse", "--verify", "HEAD^{commit}"],
            capture_output=True,
            check=True,
            env=_GIT_ENVIRONMENT,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise FeedbaxRevisionError(
            "cannot resolve the revision of the imported Feedbax module source"
        ) from exc
    revision = result.stdout.strip().lower()
    if not _GIT_REVISION_RE.fullmatch(revision):
        raise FeedbaxRevisionError(
            "the imported Feedbax module source did not resolve to a full lowercase Git commit"
        )
    return revision


def _load_distribution_revision(package_root: Path) -> str | None:
    """Load and verify the versioned provenance embedded in an installed wheel."""
    provenance_path = package_root / PROVENANCE_FILENAME
    if not provenance_path.exists():
        return None
    try:
        _encoded, revision = load_and_verify_provenance(package_root)
    except DistributionProvenanceError as exc:
        raise FeedbaxRevisionError(f"installed {exc}") from exc
    return revision


def resolve_feedbax_revision() -> str:
    """Return the verified commit identity of the imported checkout or wheel."""
    package_root = _feedbax_package_root()
    checkout_revision = _resolve_checkout_revision(package_root)
    distribution_revision = _load_distribution_revision(package_root)
    if checkout_revision is not None and distribution_revision is not None:
        if checkout_revision != distribution_revision:
            raise FeedbaxRevisionError(
                "conflicting Feedbax revision identities: "
                f"checkout={checkout_revision} distribution={distribution_revision}"
            )
        return checkout_revision
    if checkout_revision is not None:
        return checkout_revision
    if distribution_revision is not None:
        return distribution_revision
    raise FeedbaxRevisionError(
        "cannot resolve a verified revision identity for the imported Feedbax package; "
        "it is neither a Git-owned checkout nor a provenance-bearing wheel"
    )


def assert_feedbax_revision_exact(locked_revision: str) -> str:
    """Fail closed unless the imported Feedbax package matches ``locked_revision``.

    Callers use this when execution requires the exact recorded revision.
    """
    if not _GIT_REVISION_RE.fullmatch(locked_revision):
        raise FeedbaxRevisionError(
            "locked Feedbax revision pin must be a full lowercase Git commit"
        )
    actual_revision = resolve_feedbax_revision()
    if actual_revision != locked_revision:
        raise FeedbaxRevisionError(
            f"Feedbax revision pin mismatch: locked={locked_revision} loaded={actual_revision}"
        )
    return actual_revision


def _run_git(root: Path, args: Sequence[str]) -> subprocess.CompletedProcess[str] | None:
    """Run a Git command in ``root``, returning ``None`` if Git cannot be invoked."""
    try:
        return subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            check=False,
            env=_GIT_ENVIRONMENT,
            text=True,
        )
    except OSError:
        return None


@dataclass(frozen=True)
class FeedbaxProvenance:
    """The resolved identity of the Feedbax package currently imported."""

    source_path: Path
    revision: str
    dirty: bool


def _feedbax_tree_is_dirty(package_root: Path) -> bool:
    """Return whether the checkout supplying ``package_root`` has uncommitted changes."""
    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(package_root),
                "status",
                "--porcelain=v1",
                "--untracked-files=normal",
                "--",
                ".",
            ],
            capture_output=True,
            check=True,
            env=_GIT_ENVIRONMENT,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise FeedbaxRevisionError(
            "cannot resolve the working-tree cleanliness of the imported Feedbax module source"
        ) from exc
    return bool(result.stdout.strip())


def resolve_feedbax_provenance() -> FeedbaxProvenance:
    """Resolve the full identity (revision and dirty state) of the imported package.

    Raises ``FeedbaxRevisionError`` when either the revision or the working-tree
    cleanliness of the supplying checkout cannot be resolved. Unverifiable
    provenance is never silently treated as clean or matching.
    """
    package_root = _feedbax_package_root()
    revision = resolve_feedbax_revision()
    dirty = (
        _feedbax_tree_is_dirty(package_root)
        if _resolve_checkout_revision(package_root) is not None
        else False
    )
    return FeedbaxProvenance(source_path=package_root, revision=revision, dirty=dirty)


