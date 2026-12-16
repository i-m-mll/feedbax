"""`feedbax run` plans, admits and computes a project with the Feedbax of the project's environment."""

import builtins
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys

import numpy as np
import psutil
import pytest

from feedbax.contracts.jobs import StudioJobSubmission
from feedbax.desktop.release import AppPaths
from feedbax.host import HostClient
from feedbax.persistence.dataset import dataset_member
from feedbax.host.python import BYTECODE_DIRECTORY, python_argv
from feedbax.host.plan_history import plan_run_key
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import open_stored_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.evidence import read_result_evidence
from feedbax.project_environment import EnvironmentFailure, EnvironmentFault, UvProject, project_environment
from tests.support.device_number import boot
from tests.support.environment_project import OPERATION, PACKAGE_SOURCE, environment_project, rollout_project
from tests.support.saved_project import save_project
from tests.support.hang import HANG_SECONDS
from tests.support.home_service import end_service
from tests.support.host import ended
from tests.support.run_project_runtime import REPO, STUDIO, _fake_uv, install_package, _interpreter, uv_project


@pytest.mark.real_process("Preparing the environment runs uv and the environment's interpreter as real processes.")
def test_an_environment_whose_feedbax_changes_is_refused_and_an_unchanged_one_is_not_read_again(tmp_path, monkeypatch):
    """Caught: every ticket reading each file of the environment's Feedbax though none changed, or a kept identity that
    misses an edit to an editable Feedbax, so that a backend would plan with one Feedbax and compute with another."""
    folder = uv_project(tmp_path / "repository")
    other = tmp_path / "other"
    shutil.copytree(REPO / "feedbax", other / "feedbax", ignore=shutil.ignore_patterns("__pycache__"))
    uv = _fake_uv(tmp_path / "bin", _interpreter(folder.parent / ".venv", other)) / "uv"

    def ticket():
        return project_environment(folder, uv=str(uv), feedbax=STUDIO, store=tmp_path / "bytecode", preparing=lambda: None)

    assert isinstance(ticket(), UvProject)
    opened = []
    real_open = io.open

    def counting(file, *args, **kwargs):
        if isinstance(file, (str, bytes, os.PathLike)) and Path(os.fsdecode(file)).is_relative_to(other):
            opened.append(file)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", counting)
    monkeypatch.setattr(builtins, "open", counting)
    assert isinstance(ticket(), UvProject)
    assert opened == []

    jobs = other / "feedbax" / "jobs.py"
    jobs.write_text(jobs.read_text() + "\n# another Feedbax\n")
    opened.clear()
    environment = ticket()
    assert isinstance(environment, EnvironmentFailure)
    assert (environment.fault, environment.feedbax) == (EnvironmentFault.FEEDBAX_DIFFERS, REPO)
    assert opened == [jobs]


@pytest.mark.real_process("Preparing the environment runs uv and the environment's interpreter as real processes.")
def test_a_change_to_a_locked_path_projects_requirements_checks_the_lock_again(tmp_path):
    """Caught: a reused sync after the Feedbax project a lock names by path changed its requirements, which the
    backend would meet as an import error rather than as a stale lock."""
    folder = uv_project(tmp_path / "repository")
    locked = tmp_path / "feedbax-project"
    locked.mkdir()
    (locked / "pyproject.toml").write_text('[project]\nname = "locked"\nversion = "1"\n')
    pyproject = folder.parent / "pyproject.toml"
    pyproject.write_text(pyproject.read_text() + '\n[tool.uv.sources]\nlocked = { path = "../feedbax-project", editable = true }\n')
    calls = tmp_path / "calls"
    uv = _fake_uv(tmp_path / "bin", _interpreter(folder.parent / ".venv"), calls=calls) / "uv"

    def checks() -> int:
        assert not isinstance(project_environment(folder, uv=str(uv), feedbax=STUDIO, store=tmp_path / "bytecode", preparing=lambda: None), EnvironmentFailure)
        return calls.read_text().split().count("lock")

    assert checks() == 1
    assert checks() == 1
    (locked / "pyproject.toml").write_text('[project]\nname = "locked"\nversion = "1"\ndependencies = ["numpy"]\n')
    assert checks() == 2


@pytest.mark.real_process("Preparing the environment runs uv and the environment's interpreter as real processes.")
def test_a_synced_environment_stays_synced_when_device_numbers_change(tmp_path, tmp_path_factory, monkeypatch):
    """Caught: the sync record keeping the interpreter's device number, which macOS assigns at boot, so every project's
    first open after a reboot ran `uv sync` again."""
    folder = uv_project(tmp_path / "repository")
    calls = tmp_path / "calls"
    uv = _fake_uv(tmp_path / "bin", _interpreter(folder.parent / ".venv"), calls=calls) / "uv"
    booted = boot(monkeypatch, tmp_path)
    # The store is outside the booted folder: `shutil.rmtree` reads entries' device numbers through `os.scandir`, which
    # the stand-in does not renumber.
    store = tmp_path_factory.mktemp("bytecode")
    assert not isinstance(project_environment(folder, uv=str(uv), feedbax=STUDIO, store=store, preparing=lambda: None), EnvironmentFailure)
    synced = calls.read_text()

    booted.reboot()
    assert not isinstance(project_environment(folder, uv=str(uv), feedbax=STUDIO, store=store, preparing=lambda: None), EnvironmentFailure)
    assert calls.read_text() == synced


_IMPORTED = """
import importlib.util as u, json, os, fastapi.routing as module
cached = u.cache_from_source(module.__file__)
with open(module.__file__, "rb") as source, open(cached, "rb") as bytecode:
    checked = u.MAGIC_NUMBER + (0b11).to_bytes(4, "little") + u.source_hash(source.read())
    header = bytecode.read(16)
print(json.dumps({
    "cached": os.path.realpath(cached), "current": header == checked,
    "compiled_for": module.APIRouter.__init__.__code__.co_filename,
}))
"""


@pytest.mark.real_process(
    "two copies of a project sync real uv environments against one bytecode store, and the second copy's Python "
    "imports an installed package through it"
)
def test_a_second_copy_of_an_environment_compiles_nothing_the_first_compiled(tmp_path, monkeypatch):
    """Caught: each copy of a project's environment compiling and keeping its installed packages' bytecode again, a
    shared file that names the first copy's source, or a deleted store that leaves an environment without bytecode."""
    store = tmp_path / "bytecode"
    first = environment_project(tmp_path / "first")
    shutil.copytree(tmp_path / "first", tmp_path / "second", ignore=shutil.ignore_patterns(".venv"))
    second = tmp_path / "second" / first.name
    calls = tmp_path / "calls"
    uv = tmp_path / "bin" / "uv"
    uv.parent.mkdir()
    uv.write_text(f'#!/bin/sh\necho "$*" >> {calls}\nexec {shutil.which("uv")} "$@"\n')
    uv.chmod(0o755)
    monkeypatch.setenv("UV_OFFLINE", "1")

    def synced(folder: Path) -> UvProject:
        environment = project_environment(folder, uv=str(uv), feedbax=STUDIO, store=store, preparing=lambda: None)
        assert isinstance(environment, UvProject), environment
        return environment

    def stored() -> dict[str, int]:
        return {str(path.relative_to(store)): path.stat().st_size for path in store.rglob("*") if path.is_file()}

    def compiles() -> int:
        return sum("--compile-bytecode" in line for line in calls.read_text().splitlines())

    def imported(environment: UvProject) -> dict:
        run = subprocess.run(
            python_argv(str(environment.interpreter), "-I", "-c", _IMPORTED),
            capture_output=True, text=True, timeout=HANG_SECONDS,
        )
        assert run.returncode == 0, run.stderr
        return json.loads(run.stdout)

    synced(first)
    assert len(list((store / "installed").iterdir())) == 1
    kept = stored()
    environment = synced(second)
    assert (stored(), compiles()) == (kept, 1)
    bytecode = environment.root / ".venv" / BYTECODE_DIRECTORY
    assert [name for _, _, names in os.walk(bytecode) for name in names] == []

    def imports_through_the_store() -> None:
        found = imported(environment)
        assert Path(found["cached"]).is_relative_to(store.resolve()), found
        assert found["current"], found
        assert Path(found["compiled_for"]).is_relative_to(environment.root), found

    imports_through_the_store()
    shutil.rmtree(store)
    environment = synced(second)
    assert compiles() == 2
    imports_through_the_store()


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
    folder = save_project(repository / "project", rollout_project(OPERATION))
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
    install_package(repository)
    uv = _fake_uv(tmp_path / "bin", interpreter)
    store = ImmutableArtifactBlobProvider(folder / "results")
    speed_key = plan_run_key("default", "analysis-0", "default") + "/elements/speed"
    home = tmp_path / "home"
    paths = AppPaths.resolve(instance_root=home)
    host = HostClient(paths.host, interpreter=None)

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
            settled = ended(host, item.job_id)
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
        end_service(paths)
        host.shutdown()
