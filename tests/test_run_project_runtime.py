"""`feedbax run` plans, admits and computes a project with the Feedbax of the project's environment."""

import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
import sysconfig

import psutil

from feedbax.application.project_writer import dump_text_project
from feedbax.cli import main
from feedbax.contracts.jobs import StudioJobSubmission
from feedbax.contracts.project_io import ProjectConfiguration
from feedbax.host import HostClient
from feedbax.project_folder import ProjectFolderLocation
from tests.support.hang import HANG_SECONDS
from tests.support.host import wait_until
from tests.support.managed_train_fixture import managed_train_project

REPO = Path(__file__).resolve().parents[1]
SITE_PACKAGES = sysconfig.get_paths()["purelib"]


def _uv_project(root: Path) -> Path:
    """A uv project whose lock is this checkout's, holding the managed Train project in ``project/``."""
    root.mkdir(parents=True)
    for name in ("pyproject.toml", "uv.lock"):
        shutil.copy(REPO / name, root / name)
    folder = root / "project"
    for relative, data in dump_text_project(
        managed_train_project(), ProjectConfiguration(project="managed", store="results"),
    ).items():
        (folder / relative).parent.mkdir(parents=True, exist_ok=True)
        (folder / relative).write_bytes(data)
    return folder


def _fake_uv(directory: Path, interpreter: Path, *, calls: Path | None = None) -> Path:
    """A `uv` that reports a successful sync unless the test places a `sync-error` beside it."""
    directory.mkdir()
    uv = directory / "uv"
    report = json.dumps({"sync": {"environment": {"python": {"path": str(interpreter)}}}})
    failure = shlex.quote(str(directory / "sync-error"))
    log = f'echo "$1" >> {shlex.quote(str(calls))}\n' if calls is not None else ""
    uv.write_text(
        f'#!/bin/sh\n{log}case "$1" in sync)\n'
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


def test_a_submitter_of_another_feedbax_is_refused_before_anything_is_admitted(host, tmp_path, monkeypatch, capsys):
    """Caught: the plan compiled by the submitter's Feedbax and computed by the environment's, which differs."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    folder = _uv_project(tmp_path / "repository")
    other = tmp_path / "other"
    shutil.copytree(REPO / "feedbax", other / "feedbax", ignore=shutil.ignore_patterns("__pycache__"))
    (other / "feedbax" / "jobs.py").write_text((other / "feedbax" / "jobs.py").read_text() + "\n# another Feedbax\n")
    path = _fake_uv(tmp_path / "bin", _interpreter(tmp_path / "environment", other))
    monkeypatch.setenv("PATH", f"{path}{os.pathsep}{os.environ['PATH']}")

    assert main(["run", str(folder / "managed.feedbax"), "train", "--json"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert [json.loads(line)["code"] for line in captured.err.splitlines()] == ["environment_feedbax_differs"]
    assert host.jobs(project=ProjectFolderLocation.selected(folder).project_id) == []


def test_a_run_submitted_from_a_temporary_interpreter_leaves_a_host_and_job_that_outlive_it(private_hosts, tmp_path):
    """Caught: the Host or the Job started with the submitter's `uv run --with` interpreter, which uv deletes when the
    submitter exits, so the Host dies with it or the Job fails with "No such file or directory"."""
    folder = _uv_project(tmp_path / "repository")
    path = _fake_uv(tmp_path / "bin", Path(sys.executable))
    temporary = _interpreter(tmp_path / "temporary")
    root = private_hosts / "host"
    submitted = subprocess.run(
        [str(temporary), "-B", "-m", "feedbax.cli", "run", str(folder / "managed.feedbax"), "train", "--json"],
        capture_output=True, text=True, timeout=HANG_SECONDS, cwd=tmp_path,
        env=os.environ | {"FEEDBAX_HOST_ROOT": str(root), "PATH": f"{path}{os.pathsep}{os.environ['PATH']}"},
    )
    shutil.rmtree(tmp_path / "temporary")
    host = HostClient(root, interpreter=None)
    try:
        assert submitted.returncode == 0, submitted.stderr
        (item,) = StudioJobSubmission.model_validate_json(submitted.stdout).items
        settled = wait_until(lambda: (rows := host.jobs(job_id=item.job_id)) and rows[0]["state"] in {"succeeded", "failed"} and rows[0])
        assert settled["state"] == "succeeded", settled
        assert Path(psutil.Process(host.ping()["pid"]).cmdline()[0]) == Path(sys.executable)
    finally:
        host.shutdown()
