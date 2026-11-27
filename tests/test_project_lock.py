"""A machine is quoted only for a uv project whose remote Feedbax is this Studio's own commit."""

from __future__ import annotations

from pathlib import Path

import pytest

from feedbax.orchestration import project_lock
from feedbax.orchestration.project_lock import seal_project_lock
from feedbax.orchestration.repo_snapshot import RepoSnapshotSourceFault
from feedbax.revision import FeedbaxProvenance
from tests.support.git_fixtures import run_fixture_git

STUDIO = "1" * 40
OTHER = "2" * 40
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


def _studio(monkeypatch, *, dirty: bool = False) -> None:
    monkeypatch.setattr(
        project_lock, "resolve_feedbax_provenance", lambda: FeedbaxProvenance(Path("/feedbax"), STUDIO, dirty),
    )


GIT = '{{ git = "https://example.invalid/feedbax?rev={0}#{0}" }}'
LOCAL = '{ editable = "/checkout/feedbax" }'


def test_a_lock_with_the_local_checkout_and_studios_commit_seals_the_project(tmp_path, monkeypatch):
    _studio(monkeypatch)
    root = _project(tmp_path, PYPROJECT, _lock(LOCAL, GIT.format(STUDIO)))
    commit = run_fixture_git(root, "rev-parse", "HEAD").strip()
    sealed = seal_project_lock(root, tmp_path / "snapshots")
    assert (sealed.project_dir, sealed.snapshot.commit, sealed.feedbax) == ("project", commit, STUDIO)


@pytest.mark.parametrize(("pyproject", "lock", "dirty"), [
    pytest.param(PYPROJECT.replace("remote", "cluster"), _lock(GIT.format(STUDIO)), False, id="no remote group"),
    pytest.param(PYPROJECT, _lock(LOCAL), False, id="feedbax only by path"),
    pytest.param(PYPROJECT, _lock(GIT.format(OTHER)), False, id="another feedbax commit"),
    pytest.param(PYPROJECT, _lock(GIT.format(STUDIO)), True, id="studio feedbax uncommitted"),
])
def test_a_machine_is_refused_a_project_its_feedbax_could_not_serve(tmp_path, monkeypatch, pyproject, lock, dirty):
    _studio(monkeypatch, dirty=dirty)
    root = _project(tmp_path, pyproject, lock)
    with pytest.raises(RepoSnapshotSourceFault):
        seal_project_lock(root, tmp_path / "snapshots")
    assert not (tmp_path / "snapshots").exists()
