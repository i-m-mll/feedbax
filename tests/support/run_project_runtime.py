"""Builders shared by the tests of run project runtime."""

import json
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from feedbax.host.source import host_source
from feedbax.project_environment import StudioFeedbax
from tests.support.hang import HANG_SECONDS
from tests.support.managed_train_fixture import managed_train_project
from tests.support.saved_project import save_project

REPO = Path(__file__).resolve().parents[2]


STUDIO = StudioFeedbax(host_source(), REPO)


SITE_PACKAGES = sysconfig.get_paths()["purelib"]


def uv_project(root: Path) -> Path:
    """A uv project whose lock is this checkout's, holding the managed Train project in ``project/``."""
    root.mkdir(parents=True)
    for name in ("pyproject.toml", "uv.lock"):
        shutil.copy(REPO / name, root / name)
    folder = root / "project"
    save_project(folder, managed_train_project(), name="managed")
    return folder


def _fake_uv(directory: Path, interpreter: Path, *, calls: Path | None = None) -> Path:
    """A `uv` that reports a successful sync unless the test places a `sync-error` beside it."""
    directory.mkdir()
    uv = directory / "uv"
    report = json.dumps({"sync": {"environment": {"python": {"path": str(interpreter)}}}})
    workspace = shlex.quote(str(interpreter.parent.parent.parent))
    failure = shlex.quote(str(directory / "sync-error"))
    log = f'echo "$1" >> {shlex.quote(str(calls))}\n' if calls is not None else ""
    uv.write_text(
        f'#!/bin/sh\n{log}case "$1" in workspace) echo {workspace};; sync)\n'
        f'if [ -f {failure} ]; then cat {failure} >&2; exit 1; fi\n'
        f'echo {shlex.quote(report)};; esac\n'
    )
    uv.chmod(0o755)
    return directory


def _interpreter(root: Path, *paths: Path) -> Path:
    """A virtual environment at ``root`` that imports ``paths`` first, then this checkout's packages."""
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(root)], check=True, timeout=HANG_SECONDS)
    (site,) = (root / "lib").glob("python*/site-packages")
    lines = [f"import site; site.addsitedir({SITE_PACKAGES!r})", *(f"import sys; sys.path.insert(0, {str(path)!r})" for path in paths)]
    (site / "checkout.pth").write_text("\n".join(lines) + "\n")
    return root / "bin" / "python"


def install_package(repository: Path) -> None:
    """Record the environment's editable install of the repository's package, which supplies declarations."""
    (site,) = (repository / ".venv/lib").glob("python*/site-packages")
    metadata = site / "environment_fixture-1.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: environment-fixture\nVersion: 1\n")
    (metadata / "entry_points.txt").write_text("[feedbax.plugins]\nenvironment_fixture = environment_fixture\n")
    (metadata / "direct_url.json").write_text(json.dumps({"url": repository.as_uri(), "dir_info": {"editable": True}}))
