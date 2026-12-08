"""A machine is quoted only for a uv project whose lock is current and names Feedbax at one Git commit.

Hotwire (issue 5808c93): the machine installs Studio's own Feedbax build, so the seal no longer compares the locked
commit with Studio's or fetches it."""

from __future__ import annotations

from pathlib import Path

import pytest

from feedbax.orchestration.project_lock import seal_project_lock
from feedbax.orchestration.repo_snapshot import RepoSnapshotSourceFault
from tests.support.git_fixtures import run_fixture_git

STUDIO = "1" * 40
PYPROJECT = """[project]
name = "fixture-science"
version = "0.1"

[dependency-groups]
remote = ["feedbax"]
"""


def _lock(*sources: str) -> str:
    entries = "".join(f'[[package]]\nname = "feedbax"\nversion = "0.2.0"\nsource = {source}\n\n' for source in sources)
    return f"version = 1\n\n{entries}"


def _project(tmp_path: Path, pyproject: str, lock: str) -> Path:
    repository = tmp_path / "science"
    root = repository / "project"
    root.mkdir(parents=True)
    (root / "pyproject.toml").write_text(pyproject)
    (root / "uv.lock").write_text(lock)
    run_fixture_git(repository, "init")
    run_fixture_git(repository, "add", ".")
    run_fixture_git(repository, "commit", "-m", "fixture")
    return root


def _uv(tmp_path: Path, *, current: bool = True) -> Path:
    """A uv whose ``lock --check`` passes when ``current``."""
    uv = tmp_path / "uv"
    uv.write_text(f"#!/bin/sh\n[ \"$1 $2\" = \"lock --check\" ] || exit 2\nexit {0 if current else 1}\n")
    uv.chmod(0o755)
    return uv


GIT = '{{ git = "https://example.invalid/feedbax?rev={0}#{0}" }}'
LOCAL = '{ editable = "/checkout/feedbax" }'


def test_a_lock_with_the_local_checkout_and_a_git_commit_seals_the_project(tmp_path):
    root = _project(tmp_path, PYPROJECT, _lock(LOCAL, GIT.format(STUDIO)))
    commit = run_fixture_git(root, "rev-parse", "HEAD").strip()
    sealed = seal_project_lock(root, tmp_path / "snapshots", uv=_uv(tmp_path))
    assert (sealed.project_dir, sealed.snapshot.commit, sealed.feedbax) == ("project", commit, STUDIO)


def test_a_machine_is_refused_a_lock_it_could_not_install(tmp_path):
    root = _project(tmp_path, PYPROJECT, _lock(LOCAL, GIT.format(STUDIO)))
    with pytest.raises(RepoSnapshotSourceFault, match="out of date"):
        seal_project_lock(root, tmp_path / "snapshots", uv=_uv(tmp_path, current=False))
    assert not (tmp_path / "snapshots").exists()


@pytest.mark.parametrize(("pyproject", "lock"), [
    pytest.param(PYPROJECT.replace("remote", "cluster"), _lock(GIT.format(STUDIO)), id="no remote group"),
    pytest.param(PYPROJECT, _lock(LOCAL), id="feedbax only by path"),
])
def test_a_machine_is_refused_a_project_its_feedbax_could_not_serve(tmp_path, pyproject, lock):
    root = _project(tmp_path, pyproject, lock)
    with pytest.raises(RepoSnapshotSourceFault):
        seal_project_lock(root, tmp_path / "snapshots", uv=_uv(tmp_path))
    assert not (tmp_path / "snapshots").exists()

