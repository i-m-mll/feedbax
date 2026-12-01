"""`feedbax run` plans, admits and computes a project with the Feedbax of the project's environment."""

from hashlib import sha256
import json
import os
from pathlib import Path
import py_compile
import shutil
import shlex
import subprocess
import sys
import sysconfig

import numpy as np
import psutil

from feedbax.application.project_writer import dump_text_project
from feedbax.cli import main
from feedbax.contracts.jobs import StudioJobSubmission
from feedbax.contracts.project_io import ProjectConfiguration
from feedbax.host import HostClient
from feedbax.host.light_jobs import dataset_member
from feedbax.host.plan_history import plan_run_key
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import open_stored_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.evidence import read_result_evidence
from feedbax.project_folder import ProjectFolderLocation
from tests.support.environment_project import OPERATION, PACKAGE_SOURCE, rollout_project, write_project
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


def _install_package(repository: Path) -> None:
    """Record the environment's editable install of the repository's package, which supplies declarations."""
    (site,) = (repository / ".venv/lib").glob("python*/site-packages")
    metadata = site / "environment_fixture-1.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: environment-fixture\nVersion: 1\n")
    (metadata / "entry_points.txt").write_text("[feedbax.plugins]\nenvironment_fixture = environment_fixture\n")
    (metadata / "direct_url.json").write_text(json.dumps({"url": repository.as_uri(), "dir_info": {"editable": True}}))


def test_a_submitter_of_another_feedbax_is_refused_before_anything_is_admitted(host, tmp_path, monkeypatch, capsys):
    """Caught: the plan compiled by the submitter's Feedbax and computed by the environment's, which differs."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    folder = _uv_project(tmp_path / "repository")
    other = tmp_path / "other"
    shutil.copytree(REPO / "feedbax", other / "feedbax", ignore=shutil.ignore_patterns("__pycache__"))
    (other / "feedbax" / "jobs.py").write_text((other / "feedbax" / "jobs.py").read_text() + "\n# another Feedbax\n")
    path = _fake_uv(tmp_path / "bin", _interpreter(folder.parent / ".venv", other))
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
    interpreter = _interpreter(folder.parent / ".venv")
    path = _fake_uv(tmp_path / "bin", interpreter)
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
        assert Path(psutil.Process(host.ping()["pid"]).cmdline()[0]) == interpreter
    finally:
        host.shutdown()


def test_a_project_job_executes_and_records_current_editable_source(host, tmp_path):
    repository = tmp_path / "repository"
    folder = write_project(repository / "project", rollout_project(OPERATION))
    (repository / "pyproject.toml").write_text('[project]\nname = "bytecode-fixture"\nversion = "1"\n')
    extension = repository / PACKAGE_SOURCE
    extension.mkdir(parents=True)
    (extension / "__init__.py").write_text(
        "from typing import Annotated\n"
        "import numpy as np\n"
        "from feedbax.analysis.operation_inputs import verify_dataset\n"
        "from feedbax.analysis.operations import DatasetOutput, operation\n"
        "from feedbax.builtins.operations import _SPEED, _SPEED_STATES, TrialSpeedParameters, _product\n"
        "from feedbax.dataset import Dataset\n"
        "from .recorded_value import value\n"
        "@operation(settings=TrialSpeedParameters)\n"
        "def speed(states: Annotated[Dataset, _SPEED_STATES], params: TrialSpeedParameters) "
        "-> Annotated[Dataset, DatasetOutput('speed', _SPEED, label='Trial speed')]:\n"
        "    stacking = verify_dataset(states, _SPEED_STATES, params)\n"
        "    speed = np.full(states.data(params.velocity).shape[:-1], value(), dtype=float)\n"
        "    return _product(_SPEED, states, stacking, {'speed': speed})\n"
    )
    source = extension / "recorded_value.py"
    source.write_text("def value(): return 0\n")
    stamp = source.stat()
    adjacent = extension / "__pycache__" / f"{source.stem}.{sys.implementation.cache_tag}.pyc"
    py_compile.compile(str(source), cfile=str(adjacent), invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)

    interpreter = _interpreter(repository / ".venv", extension.parent)
    _install_package(repository)
    uv = _fake_uv(tmp_path / "bin", interpreter)
    store = ImmutableArtifactBlobProvider(folder / "results")
    speed_key = plan_run_key("default", "analysis-0", "default") + "/elements/speed"

    for current in (1, 2):
        data = f"def value(): return {current}\n".encode()
        source.write_bytes(data)
        os.utime(source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        run = subprocess.run(
            [sys.executable, "-B", "-m", "feedbax.cli", "run", str(folder), "analysis-0", "--json"],
            env=os.environ | {"FEEDBAX_HOST_ROOT": str(host.root), "PATH": f"{uv}{os.pathsep}{os.environ['PATH']}"},
            cwd=repository, capture_output=True, text=True, timeout=HANG_SECONDS,
        )
        assert run.returncode == 0, run.stderr
        submission = StudioJobSubmission.model_validate_json(run.stdout)
        (item,) = [item for item in submission.items if item.run_key == speed_key]
        settled = wait_until(lambda: (rows := host.jobs(job_id=item.job_id)) and rows[0]["outcome"] and rows[0])
        assert settled["state"] == "succeeded", settled
        published = SuccessView(store).read_attempt(item.job_id)
        assert published is not None
        receipt = published.receipt
        (speed,) = receipt.products["speed"]
        with open_stored_dataset(store, dataset_member(speed)) as result:
            assert np.all(result.data("speed") == current)
        evidence = read_result_evidence(store, receipt)
        assert evidence is not None
        (recorded,) = [entry for entry in evidence.trace.sources if entry.path.path == source.name]
        assert recorded.content.sha256 == sha256(data).hexdigest()
