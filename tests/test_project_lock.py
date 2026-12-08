"""A machine is quoted only for a uv project whose lock is current and whose remote Feedbax is this Studio's own
commit, on a Git URL the machine can fetch it from."""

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


def _studio(monkeypatch, *, dirty: bool = False, published: bool = True) -> list[tuple[str, str]]:
    """This Studio at ``STUDIO``; the fetches of Feedbax the seal makes, each refused unless ``published``."""
    monkeypatch.setattr(
        project_lock, "resolve_feedbax_provenance", lambda: FeedbaxProvenance(Path("/feedbax"), STUDIO, dirty),
    )
    fetched: list[tuple[str, str]] = []

    def fetch(url: str, commit: str) -> None:
        fetched.append((url, commit))
        if not published:
            raise RepoSnapshotSourceFault(f"Feedbax {commit[:12]} is not on {url}.")

    monkeypatch.setattr(project_lock, "_require_published", fetch)
    return fetched


def _uv(tmp_path: Path, *, current: bool = True) -> Path:
    """A uv whose ``lock --check`` passes when ``current``."""
    uv = tmp_path / "uv"
    uv.write_text(f"#!/bin/sh\n[ \"$1 $2\" = \"lock --check\" ] || exit 2\nexit {0 if current else 1}\n")
    uv.chmod(0o755)
    return uv


GIT = '{{ git = "https://example.invalid/feedbax?rev={0}#{0}" }}'
LOCAL = '{ editable = "/checkout/feedbax" }'


def test_a_lock_with_the_local_checkout_and_studios_commit_seals_the_project(tmp_path, monkeypatch):
    fetched = _studio(monkeypatch)
    root = _project(tmp_path, PYPROJECT, _lock(LOCAL, GIT.format(STUDIO)))
    commit = run_fixture_git(root, "rev-parse", "HEAD").strip()
    sealed = seal_project_lock(root, tmp_path / "snapshots", uv=_uv(tmp_path))
    assert (sealed.project_dir, sealed.snapshot.commit, sealed.feedbax) == ("project", commit, STUDIO)
    assert fetched == [("https://example.invalid/feedbax", STUDIO)]


@pytest.mark.parametrize(("current", "published", "reason"), [
    pytest.param(False, True, "out of date", id="stale lock"),
    pytest.param(True, False, "is not on", id="commit not pushed"),
])
def test_a_machine_is_refused_a_lock_it_could_not_install(tmp_path, monkeypatch, current, published, reason):
    _studio(monkeypatch, published=published)
    root = _project(tmp_path, PYPROJECT, _lock(LOCAL, GIT.format(STUDIO)))
    with pytest.raises(RepoSnapshotSourceFault, match=reason):
        seal_project_lock(root, tmp_path / "snapshots", uv=_uv(tmp_path, current=current))
    assert not (tmp_path / "snapshots").exists()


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
        seal_project_lock(root, tmp_path / "snapshots", uv=_uv(tmp_path))
    assert not (tmp_path / "snapshots").exists()


def test_a_commit_is_published_when_a_machine_can_fetch_it_from_the_locked_url(tmp_path):
    origin = tmp_path / "origin"
    origin.mkdir()
    run_fixture_git(origin, "init")
    (origin / "file").write_text("one")
    run_fixture_git(origin, "add", ".")
    run_fixture_git(origin, "commit", "-m", "one")
    commit = run_fixture_git(origin, "rev-parse", "HEAD").strip()
    project_lock._require_published(origin.as_uri(), commit)
    with pytest.raises(RepoSnapshotSourceFault, match="is not on"):
        project_lock._require_published(origin.as_uri(), OTHER)
