"""A machine is quoted for a uv project whose lock is current, and installs the Feedbax that Studio runs beside it."""

from __future__ import annotations

from pathlib import Path

import pytest

from feedbax.orchestration import project_lock
from feedbax.orchestration.project_lock import seal_project_lock
from feedbax.orchestration.repo_snapshot import RepoSnapshotSourceFault
from feedbax.revision import FeedbaxProvenance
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


def _studio(monkeypatch, *, dirty: bool = False) -> None:
    monkeypatch.setattr(
        project_lock, "resolve_feedbax_provenance", lambda: FeedbaxProvenance(Path("/feedbax"), STUDIO, dirty),
    )


GIT = '{{ git = "https://example.invalid/feedbax?rev={0}#{0}" }}'
LOCAL = '{ editable = "/checkout/feedbax" }'


@pytest.mark.parametrize("lock", [
    pytest.param(_lock(LOCAL, GIT.format("2" * 40)), id="another commit"),
    pytest.param(_lock(LOCAL), id="only a checkout on This Mac"),
    pytest.param(_lock(GIT.format("3" * 40), GIT.format("4" * 40)), id="two commits"),
])
def test_a_project_seals_with_studios_feedbax_whatever_its_lock_names(tmp_path, monkeypatch, lock):
    _studio(monkeypatch)
    root = _project(tmp_path, PYPROJECT, lock)
    commit = run_fixture_git(root, "rev-parse", "HEAD").strip()
    sealed = seal_project_lock(root, tmp_path / "snapshots", uv=_uv(tmp_path))
    assert (sealed.project_dir, sealed.snapshot.commit, sealed.feedbax) == ("project", commit, STUDIO)


@pytest.mark.parametrize(("pyproject", "current", "dirty"), [
    pytest.param(PYPROJECT, False, False, id="lock out of date"),
    pytest.param(PYPROJECT.replace("remote", "cluster"), True, False, id="no remote group"),
    pytest.param(PYPROJECT, True, True, id="studio feedbax uncommitted"),
])
def test_a_machine_is_refused_a_project_it_could_not_install(tmp_path, monkeypatch, pyproject, current, dirty):
    _studio(monkeypatch, dirty=dirty)
    root = _project(tmp_path, pyproject, _lock(LOCAL, GIT.format(STUDIO)))
    with pytest.raises(RepoSnapshotSourceFault):
        seal_project_lock(root, tmp_path / "snapshots", uv=_uv(tmp_path, current=current))
    assert not (tmp_path / "snapshots").exists()
