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
import pytest

from feedbax.application.project_writer import dump_text_project
from feedbax.contracts.jobs import StudioJobSubmission
from feedbax.contracts.project_io import ProjectConfiguration
from feedbax.desktop.release import AppPaths
from feedbax.host import HostClient
from feedbax.host.source import host_source
from feedbax.host.light_jobs import dataset_member
from feedbax.host.plan_history import plan_run_key
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import open_stored_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.evidence import read_result_evidence
from feedbax.project_environment import EnvironmentFailure, EnvironmentFault, StudioFeedbax, project_environment
from tests.support.device_number import boot
from tests.support.environment_project import OPERATION, PACKAGE_SOURCE, rollout_project, write_project
from tests.support.hang import HANG_SECONDS
from tests.support.host import wait_until
from tests.support.managed_train_fixture import managed_train_project

REPO = Path(__file__).resolve().parents[1]
STUDIO = StudioFeedbax(host_source(), REPO)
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


def test_an_environment_holding_another_feedbax_is_refused(tmp_path, monkeypatch):
    """Caught: a backend prepared in an environment whose Feedbax differs from the Service's, which would plan with
    one Feedbax and compute with another."""
    folder = _uv_project(tmp_path / "repository")
    other = tmp_path / "other"
    shutil.copytree(REPO / "feedbax", other / "feedbax", ignore=shutil.ignore_patterns("__pycache__"))
    (other / "feedbax" / "jobs.py").write_text((other / "feedbax" / "jobs.py").read_text() + "\n# another Feedbax\n")
    uv = _fake_uv(tmp_path / "bin", _interpreter(folder.parent / ".venv", other)) / "uv"

    environment = project_environment(folder, uv=str(uv), feedbax=STUDIO)
    assert isinstance(environment, EnvironmentFailure)
    assert (environment.fault, environment.feedbax) == (EnvironmentFault.FEEDBAX_DIFFERS, REPO)


def test_a_change_to_a_locked_path_projects_requirements_checks_the_lock_again(tmp_path):
    """Caught: a reused sync after the Feedbax project a lock names by path changed its requirements, which the
    backend would meet as an import error rather than as a stale lock."""
    folder = _uv_project(tmp_path / "repository")
    locked = tmp_path / "feedbax-project"
    locked.mkdir()
    (locked / "pyproject.toml").write_text('[project]\nname = "locked"\nversion = "1"\n')
    pyproject = folder.parent / "pyproject.toml"
    pyproject.write_text(pyproject.read_text() + '\n[tool.uv.sources]\nlocked = { path = "../feedbax-project", editable = true }\n')
    calls = tmp_path / "calls"
    uv = _fake_uv(tmp_path / "bin", _interpreter(folder.parent / ".venv"), calls=calls) / "uv"

    def checks() -> int:
        assert not isinstance(project_environment(folder, uv=str(uv), feedbax=STUDIO, preparing=lambda: None), EnvironmentFailure)
        return calls.read_text().split().count("lock")

    assert checks() == 1
    assert checks() == 1
    (locked / "pyproject.toml").write_text('[project]\nname = "locked"\nversion = "1"\ndependencies = ["numpy"]\n')
    assert checks() == 2


def test_a_synced_environment_stays_synced_when_device_numbers_change(tmp_path, monkeypatch):
    """Caught: the sync record keeping the interpreter's device number, which macOS assigns at boot, so every project's
    first open after a reboot ran `uv sync` again."""
    folder = _uv_project(tmp_path / "repository")
    calls = tmp_path / "calls"
    uv = _fake_uv(tmp_path / "bin", _interpreter(folder.parent / ".venv"), calls=calls) / "uv"
    booted = boot(monkeypatch, tmp_path)
    assert not isinstance(project_environment(folder, uv=str(uv), feedbax=STUDIO, preparing=lambda: None), EnvironmentFailure)
    synced = calls.read_text()

    booted.reboot()
    assert not isinstance(project_environment(folder, uv=str(uv), feedbax=STUDIO, preparing=lambda: None), EnvironmentFailure)
    assert calls.read_text() == synced


@pytest.mark.real_process(
    "`feedbax run` from an interpreter that is deleted after it exits must start a Host and a warm worker that outlive"
    " it, and each run must compute and record the project's current editable source."
)
def test_runs_from_temporary_interpreters_compute_with_a_host_that_outlives_them_and_current_source(
    tmp_path,
):
    """Caught: the Host or its worker started with the submitter's `uv run --with` interpreter, which uv deletes when
    the submitter exits; or the warm worker computing with stale bytecode or recording another source."""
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
    home = tmp_path / "home"
    host = HostClient(AppPaths.resolve(instance_root=home).host, interpreter=None)

    try:
        for current in (1, 2):
            data = f"def value(): return {current}\n".encode()
            source.write_bytes(data)
            os.utime(source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            temporary = _interpreter(tmp_path / "temporary")
            run = subprocess.run(
                [str(temporary), "-B", "-m", "feedbax.cli", "run", str(folder), "analysis-0", "--again", "--json"],
                env=os.environ | {"FEEDBAX_HOME": str(home), "PATH": f"{uv}{os.pathsep}{os.environ['PATH']}"},
                cwd=repository, capture_output=True, text=True, timeout=HANG_SECONDS,
            )
            shutil.rmtree(tmp_path / "temporary")
            assert run.returncode == 0, run.stderr
            submission = StudioJobSubmission.model_validate_json(run.stdout)
            (item,) = [item for item in submission.items if item.run_key == speed_key]
            settled = wait_until(lambda: (rows := host.jobs(job_id=item.job_id)) and rows[0]["outcome"] and rows[0])
            assert settled["state"] == "succeeded", settled
            assert Path(psutil.Process(host.ping()["pid"]).cmdline()[0]) == interpreter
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
    finally:
        host.shutdown()
