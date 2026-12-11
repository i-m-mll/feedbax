"""Tests for the revision and provenance of the imported Feedbax package.

They run against isolated ``tmp_path`` Git checkouts (never the real ``feedbax``
package source) by monkeypatching ``revision.feedbax.__file__``, so each test is
pytest-xdist-safe and leaves no process or module state behind.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from feedbax import revision
from feedbax.revision import (
    FeedbaxProvenance,
    FeedbaxRevisionError,
    assert_feedbax_revision_exact,
    resolve_feedbax_provenance,
)

pytestmark = pytest.mark.usefixtures("fresh_checkout_revisions")

# A syntactically valid commit that no test repository can contain.
FABRICATED_REVISION = "0123456789abcdef0123456789abcdef01234567"


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
        env={**revision._GIT_ENVIRONMENT, "HOME": str(root)},
    )


def _init_clean_repo(tmp_path: Path) -> tuple[Path, str]:
    """Create a tmp Git checkout with one committed package file and return its HEAD."""
    package_root = tmp_path / "checkout" / "feedbax"
    package_root.mkdir(parents=True)
    (package_root / "__init__.py").write_text("# stub package\n")
    repo_root = package_root.parent
    _git(repo_root, "init", "--quiet")
    _git(repo_root, "config", "user.email", "test@example.com")
    _git(repo_root, "config", "user.name", "Test")
    _git(repo_root, "add", "-A")
    _git(repo_root, "commit", "--quiet", "-m", "initial")
    head = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        env={**revision._GIT_ENVIRONMENT, "HOME": str(repo_root)},
    ).stdout.strip()
    return package_root, head


@pytest.fixture(scope="module")
def clean_repo_seed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    return _init_clean_repo(tmp_path_factory.mktemp("clean-provenance-seed"))


def _copy_checkout(package_root: Path, tmp_path: Path) -> Path:
    root = shutil.copytree(package_root.parent, tmp_path / "checkout")
    return root / package_root.name


@pytest.fixture
def clean_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    clean_repo_seed: tuple[Path, str],
) -> tuple[Path, str]:
    seed, head = clean_repo_seed
    package_root = _copy_checkout(seed, tmp_path)
    monkeypatch.setattr(revision.feedbax, "__file__", str(package_root / "__init__.py"))
    return package_root, head


def test_checkout_revision_is_resolved_once_per_process(
    clean_checkout: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Re-asserting the pin at every gate must not re-fork Git at every gate."""
    _package_root, head = clean_checkout
    queried: list[Path] = []
    uncached_query = revision._query_checkout_revision

    def counting_query(package_root: Path) -> str | None:
        queried.append(package_root)
        return uncached_query(package_root)

    monkeypatch.setattr(revision, "_query_checkout_revision", counting_query)

    assert resolve_feedbax_provenance().revision == head
    assert assert_feedbax_revision_exact(head) == head
    assert len(queried) == 1

    revision._reset_checkout_revision_cache()

    assert assert_feedbax_revision_exact(head) == head
    assert len(queried) == 2


def test_working_tree_cleanliness_is_never_memoized(
    clean_checkout: tuple[Path, str],
) -> None:
    """An edit made after a clean resolution is still reported as dirty."""
    package_root, head = clean_checkout
    clean = FeedbaxProvenance(source_path=package_root, revision=head, dirty=False)
    assert resolve_feedbax_provenance() == clean

    (package_root / "__init__.py").write_text("# uncommitted edit\n")

    assert resolve_feedbax_provenance().dirty is True


def test_resolve_feedbax_provenance_detects_untracked_files(
    clean_checkout: tuple[Path, str],
) -> None:
    package_root, _head = clean_checkout
    (package_root / "new_file.py").write_text("# untracked\n")

    assert resolve_feedbax_provenance().dirty is True


def _git_stdout(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        env={**revision._GIT_ENVIRONMENT, "HOME": str(root)},
    ).stdout.strip()


def _init_history_repo(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Build a checkout with a base commit and an advance; return both commits."""
    package_root = tmp_path / "checkout" / "feedbax"
    package_root.mkdir(parents=True)
    repo_root = package_root.parent
    _git(repo_root, "init", "--quiet", "--initial-branch=develop")
    _git(repo_root, "config", "user.email", "test@example.com")
    _git(repo_root, "config", "user.name", "Test")
    (package_root / "__init__.py").write_text("# base\n")
    _git(repo_root, "add", "-A")
    _git(repo_root, "commit", "--quiet", "-m", "base")
    base = _git_stdout(repo_root, "rev-parse", "HEAD")
    (package_root / "__init__.py").write_text("# advanced\n")
    _git(repo_root, "commit", "--quiet", "-am", "advance")
    head = _git_stdout(repo_root, "rev-parse", "HEAD")
    return package_root, {"base": base, "head": head}


@pytest.fixture(scope="module")
def history_repo_seed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, str]]:
    return _init_history_repo(tmp_path_factory.mktemp("history-provenance-seed"))


@pytest.fixture
def history_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    history_repo_seed: tuple[Path, dict[str, str]],
) -> tuple[Path, dict[str, str]]:
    seed, revisions = history_repo_seed
    package_root = _copy_checkout(seed, tmp_path)
    monkeypatch.setattr(revision.feedbax, "__file__", str(package_root / "__init__.py"))
    return package_root, revisions.copy()


def test_launch_exact_check_still_refuses_an_ancestor(
    history_checkout: tuple[Path, dict[str, str]],
) -> None:
    """The split must not leak ancestry tolerance into the launch boundary."""
    _package_root, revisions = history_checkout

    with pytest.raises(FeedbaxRevisionError, match="mismatch") as excinfo:
        assert_feedbax_revision_exact(revisions["base"])

    assert revisions["base"] in str(excinfo.value) and revisions["head"] in str(excinfo.value)


def test_launch_exact_check_accepts_and_returns_the_loaded_revision(
    history_checkout: tuple[Path, dict[str, str]],
) -> None:
    _package_root, revisions = history_checkout

    assert assert_feedbax_revision_exact(revisions["head"]) == revisions["head"]


def test_launch_exact_check_refuses_a_malformed_pin(
    history_checkout: tuple[Path, dict[str, str]],
) -> None:
    with pytest.raises(FeedbaxRevisionError, match="full lowercase Git commit"):
        assert_feedbax_revision_exact("not-a-commit")


def test_launch_exact_check_fails_closed_without_git_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package_root = tmp_path / "site-packages" / "feedbax"
    package_root.mkdir(parents=True)
    monkeypatch.setattr(revision.feedbax, "__file__", str(package_root / "__init__.py"))

    with pytest.raises(FeedbaxRevisionError, match="cannot resolve"):
        assert_feedbax_revision_exact(FABRICATED_REVISION)
