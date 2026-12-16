"""A machine is quoted for a uv project whose lock is current, sealed as its lock and the wheel built from it, beside
the wheel of the Feedbax checkout the lock names, or installs the Feedbax the lock names from elsewhere."""

from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

from feedbax._distribution_provenance import PROVENANCE_PATH, build_provenance_from_git
from feedbax.orchestration.project_lock import ProjectLock, seal_project_lock
from feedbax.orchestration.repo_snapshot import RepoSnapshotSourceFault
from tests.support.git_fixtures import git_repository, run_fixture_git

PYPROJECT = """[project]
name = "fixture-science"
version = "0.1"

[build-system]
requires = ["uv_build>=0.7,<1"]
build-backend = "uv_build"

[dependency-groups]
remote = ["feedbax"]
"""
PACKAGE = {"fixture_science/__init__.py": "", "fixture_science/model.py": "WIDTH = 3\n"}
REGISTRY = """version = 1

[[package]]
name = "feedbax"
version = "0.2.0"
source = { registry = "https://pypi.org/simple" }
"""
LOCAL = """version = 1

[[package]]
name = "feedbax"
version = "0.2.0"
source = { editable = "../../feedbax" }
"""
FEEDBAX = """[project]
name = "feedbax"
version = "0.2.0"

[build-system]
requires = ["uv_build>=0.7,<1"]
build-backend = "uv_build"

[tool.uv.build-backend]
module-root = ""
"""
NATIVE = "fixture_science-0.1-cp312-cp312-macosx_14_0_arm64.whl"


def _feedbax(tmp_path: Path) -> Path:
    """A Feedbax checkout beside the project's repository, where ``LOCAL`` names it."""
    checkout = tmp_path / "feedbax"
    git_repository(checkout, {"pyproject.toml": FEEDBAX, "feedbax/__init__.py": ""})
    return checkout


def _project(tmp_path: Path, pyproject: str = PYPROJECT, lock: str = REGISTRY) -> Path:
    repository = tmp_path / "science"
    root = repository / "project"
    files = {
        ".gitignore": "*.secret\n",
        "tests/reference/large.dat": "reference\n" * 100_000,
        "project/pyproject.toml": pyproject,
        "project/uv.lock": lock,
        **{f"project/src/{path}": text for path, text in PACKAGE.items()},
    }
    git_repository(repository, files)
    return root


def _uv(tmp_path: Path, *, current: bool = True, build: str = "real") -> Path:
    """A uv whose ``lock --check`` passes when ``current``, and whose ``build`` runs This Mac's uv offline (``real``),
    makes a wheel for This Mac only (``native``), or fails (``fail``). It appends each command to ``calls``."""
    real = shutil.which("uv")
    if real is None:
        pytest.skip("uv builds the project's wheel")
    uv = tmp_path / "uv"
    uv.write_text(f"""#!{sys.executable}
import os, sys, zipfile
from pathlib import Path
with open({str(tmp_path / "calls")!r}, "a") as calls:
    calls.write(sys.argv[1] + "\\n")
if sys.argv[1:3] == ["lock", "--check"]:
    sys.exit({0 if current else 1})
if sys.argv[1] != "build":
    sys.exit(2)
mode = {build!r}
if mode == "fail":
    print("traceback from the backend", file=sys.stderr)
    sys.exit(1)
if mode == "native":
    out = Path(sys.argv[sys.argv.index("--out-dir") + 1])
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out / {NATIVE!r}, "w") as wheel:
        wheel.writestr("fixture_science/__init__.py", "")
    sys.exit(0)
os.environ.update(UV_OFFLINE="1", UV_CACHE_DIR={str(tmp_path / "uv-cache")!r})
os.execv({real!r}, [{real!r}, *sys.argv[1:]])
""")
    uv.chmod(0o755)
    return uv


def _builds(tmp_path: Path) -> int:
    calls = tmp_path / "calls"
    return calls.read_text().split().count("build") if calls.exists() else 0


def _sealed_files(snapshots: Path, lock: ProjectLock) -> set[str]:
    (tree,) = (path for path in snapshots.glob(f"*/{lock.snapshot.content_sha256}"))
    return {path.relative_to(tree).as_posix() for path in tree.rglob("*") if path.is_file()}


@pytest.mark.real_process("The seal runs uv, here a Python stand-in, as a real process to build the wheel.")
def test_a_project_seals_as_its_lock_and_the_wheel_of_its_tracked_package(tmp_path):
    root = _project(tmp_path)
    commit = run_fixture_git(root, "rev-parse", "HEAD").strip()

    sealed = seal_project_lock(root, tmp_path / "snapshots", uv=_uv(tmp_path))

    assert (sealed.project_dir, sealed.snapshot.commit, sealed.feedbax) == ("project", commit, None)
    wheel = "project/fixture_science-0.1-py3-none-any.whl"
    assert _sealed_files(tmp_path / "snapshots", sealed) == {"project/pyproject.toml", "project/uv.lock", wheel}
    assert sealed.snapshot.file_count == 3
    (tree,) = (tmp_path / "snapshots").glob(f"*/{sealed.snapshot.content_sha256}")
    with zipfile.ZipFile(tree / wheel) as archive:
        members = {name for name in archive.namelist() if not name.endswith("/") and ".dist-info/" not in name}
    assert members == set(PACKAGE)


@pytest.mark.real_process("The seal runs uv, here a Python stand-in, as a real process to build the wheel.")
def test_a_project_is_built_once_per_commit(tmp_path):
    root = _project(tmp_path)
    uv = _uv(tmp_path)
    first = seal_project_lock(root, tmp_path / "snapshots", uv=uv)
    assert seal_project_lock(root, tmp_path / "snapshots", uv=uv) == first
    assert _builds(tmp_path) == 1

    (root / "src" / "fixture_science" / "model.py").write_text("WIDTH = 4\n")
    run_fixture_git(root, "commit", "-am", "wider")
    second = seal_project_lock(root, tmp_path / "snapshots", uv=uv)
    assert _builds(tmp_path) == 2
    assert second.snapshot.content_sha256 != first.snapshot.content_sha256


@pytest.mark.real_process("The seal runs uv, here a Python stand-in, as a real process to build the wheels.")
def test_a_project_ships_the_wheel_of_the_feedbax_checkout_its_lock_names(tmp_path):
    checkout = _feedbax(tmp_path)
    root = _project(tmp_path, lock=LOCAL)
    uv = _uv(tmp_path)
    head = run_fixture_git(checkout, "rev-parse", "HEAD").strip()

    sealed = seal_project_lock(root, tmp_path / "snapshots", uv=uv)
    assert sealed.feedbax == head
    assert "project/feedbax-0.2.0-py3-none-any.whl" in _sealed_files(tmp_path / "snapshots", sealed)
    assert _builds(tmp_path) == 2

    (root / "src" / "fixture_science" / "model.py").write_text("WIDTH = 4\n")
    run_fixture_git(root, "commit", "-am", "wider")
    assert seal_project_lock(root, tmp_path / "snapshots", uv=uv).feedbax == head
    assert _builds(tmp_path) == 3

    (checkout / "feedbax" / "__init__.py").write_text("WIDTH = 5\n")
    with pytest.raises(RepoSnapshotSourceFault, match=f"Commit the changes to Feedbax at {checkout}"):
        seal_project_lock(root, tmp_path / "snapshots", uv=uv)
    run_fixture_git(checkout, "commit", "-am", "edited")
    assert seal_project_lock(root, tmp_path / "snapshots", uv=uv).feedbax != head
    assert _builds(tmp_path) == 5


@pytest.mark.real_process("The seal runs uv, here a Python stand-in, as a real process to build the wheels.")
def test_a_project_ships_the_wheel_of_a_release_feedbax_project_its_lock_names(tmp_path):
    """Caught: a project that locks a Studio release's Feedbax project, which is not a Git checkout, refused a machine,
    or a release project whose package differs from its provenance shipped as that commit."""
    checkout = _feedbax(tmp_path)
    head = run_fixture_git(checkout, "rev-parse", "HEAD").strip()
    release = tmp_path / "release" / "feedbax-project"
    shutil.copytree(checkout, release, ignore=shutil.ignore_patterns(".git"))
    (release / PROVENANCE_PATH).write_bytes(build_provenance_from_git(checkout))
    shutil.rmtree(checkout)
    root = _project(tmp_path, lock=LOCAL.replace("../../feedbax", "../../release/feedbax-project"))
    uv = _uv(tmp_path)
    for directory in (release, release / "feedbax"):
        directory.chmod(0o555)
    try:
        sealed = seal_project_lock(root, tmp_path / "snapshots", uv=uv)
        assert sealed.feedbax == head
        assert "project/feedbax-0.2.0-py3-none-any.whl" in _sealed_files(tmp_path / "snapshots", sealed)
    finally:
        for directory in (release, release / "feedbax"):
            directory.chmod(0o755)

    (release / "feedbax" / "__init__.py").write_text("WIDTH = 5\n")
    with pytest.raises(RepoSnapshotSourceFault, match="neither a Git checkout nor a Studio release"):
        seal_project_lock(root, tmp_path / "other-snapshots", uv=uv)


@pytest.mark.real_process("The seal runs uv, here a Python stand-in, as a real process.")
@pytest.mark.parametrize(("pyproject", "lock", "current"), [
    pytest.param(PYPROJECT, REGISTRY, False, id="lock out of date"),
    pytest.param(PYPROJECT.replace("remote", "cluster"), REGISTRY, True, id="no remote group"),
    pytest.param(PYPROJECT, LOCAL + REGISTRY.removeprefix("version = 1\n"), True, id="two feedbax"),
])
def test_a_machine_is_refused_a_project_it_could_not_install(tmp_path, pyproject, lock, current):
    root = _project(tmp_path, pyproject, lock)
    with pytest.raises(RepoSnapshotSourceFault):
        seal_project_lock(root, tmp_path / "snapshots", uv=_uv(tmp_path, current=current))
    assert not (tmp_path / "snapshots").exists()


@pytest.mark.real_process("The seal runs uv, here a Python stand-in, as a real process to build the wheel.")
def test_a_wheel_holding_an_uncommitted_file_is_refused(tmp_path):
    root = _project(tmp_path)
    (root / "src" / "fixture_science" / "token.secret").write_text("not committed\n")
    with pytest.raises(RepoSnapshotSourceFault, match="token.secret, which is not a file committed"):
        seal_project_lock(root, tmp_path / "snapshots", uv=_uv(tmp_path))
    assert not list((tmp_path / "snapshots").glob("*/*"))


@pytest.mark.real_process("The seal runs uv, here a Python stand-in, as a real process to build the wheel.")
@pytest.mark.parametrize(("build", "message"), [
    pytest.param("native", "builds for This Mac only", id="not py3-none-any"),
    pytest.param("fail", "did not build", id="failed build"),
])
def test_a_project_whose_wheel_a_machine_cannot_install_is_refused(tmp_path, build, message):
    root = _project(tmp_path)
    with pytest.raises(RepoSnapshotSourceFault, match=message) as refused:
        seal_project_lock(root, tmp_path / "snapshots", uv=_uv(tmp_path, build=build))
    assert str(root / "pyproject.toml") in str(refused.value)
    assert "traceback" not in str(refused.value)


def test_a_saved_project_lock_still_validates():
    saved = {
        "project_dir": ".", "feedbax": "1" * 40,
        "snapshot": {
            "commit": "2" * 40, "dirty": False, "content_sha256": "3" * 64, "source_state_sha256": "4" * 64,
            "file_count": 1953,
        },
    }
    assert ProjectLock.model_validate_json(json.dumps(saved)).model_dump(mode="json", exclude_none=True) == saved
