"""Only the installed Studio starts a process or writes state in the owner's home; a process that names no home
reaches none, and a Host a backend starts ends with it."""

import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest

from feedbax.application.project_writer import dump_text_project
from feedbax.cli import main
from feedbax.contracts.project_io import ProjectConfiguration
from feedbax.desktop.control import call_control
from feedbax.desktop.release import AppPaths, addressed_home
from feedbax.desktop.service import StudioNotRunning, service_at
from feedbax.home import HOME_VARIABLE
from feedbax.host import HostClient, HostError
from tests.support.hang import HANG_SECONDS
from tests.support.host import wait_until
from tests.support.managed_train_fixture import managed_train_project


def _write_project(root: Path) -> Path:
    for relative, data in dump_text_project(
        managed_train_project(), ProjectConfiguration(project="managed", store="results"),
    ).items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root / "managed.feedbax"


def _answering(root: Path) -> bool:
    try:
        HostClient(root, interpreter=None).ping()
    except HostError as error:
        if error.code != "disconnected":
            raise
        return False
    return True


def test_commands_without_a_home_address_the_installed_studio_and_start_nothing(tmp_path, monkeypatch, capsys):
    owner = tmp_path / "owner"
    owner.mkdir()
    monkeypatch.setenv("HOME", str(owner))
    monkeypatch.delenv(HOME_VARIABLE)
    declaration = _write_project(tmp_path / "project")

    assert main(["run", str(declaration), "train"]) == 2
    assert main(["store", "gc", "--dry-run", str(declaration)]) == 2
    errors = capsys.readouterr().err
    assert errors.count("Studio is not running at") == 2, errors
    assert not (owner / ".feedbax").exists()


def test_a_silent_installed_service_is_reported_and_nothing_is_started(tmp_path, monkeypatch):
    owner = tmp_path / "owner"
    owner.mkdir()
    monkeypatch.setenv("HOME", str(owner))
    monkeypatch.delenv(HOME_VARIABLE)
    with pytest.raises(StudioNotRunning, match="Studio is not running at"), service_at(addressed_home(None)):
        pass
    assert not (owner / ".feedbax").exists()


_BACKEND = """
import sys
from fastapi.testclient import TestClient
from feedbax.desktop.control import call_control
from feedbax.desktop.release import AppPaths, addressed_home
from feedbax.desktop.service import StudioNotRunning, service_at
from feedbax.web.app import create_app

paths = AppPaths.resolve(instance_root=__import__("pathlib").Path(sys.argv[1]))
paths.configure_studio()
with TestClient(create_app(projects_dir=paths.web / "projects")) as studio:
    print(studio.app.state.job_service.host.ping()["pid"], flush=True)
    sys.stdin.read()
"""


@pytest.mark.real_process("A Host process started by a backend process must exit when that backend is killed.")
def test_a_host_a_backend_starts_ends_when_the_backend_is_killed(tmp_path):
    home = tmp_path / "home"
    backend = subprocess.Popen(
        [sys.executable, "-c", _BACKEND, str(home)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert backend.stdout is not None
        int(backend.stdout.readline())
        root = AppPaths.resolve(instance_root=home).host
        assert _answering(root)
    finally:
        backend.send_signal(signal.SIGKILL)
        backend.wait(HANG_SECONDS)
    wait_until(lambda: not HostClient(root, interpreter=None)._host_lock_held())


@pytest.mark.real_process("`feedbax run` must start a real Host in a named home that keeps running after it exits.")
def test_run_starts_a_host_in_a_named_home_that_outlives_it(tmp_path, short_root):
    home = short_root / "home"
    declaration = _write_project(tmp_path / "project")
    env = {key: value for key, value in os.environ.items() if key != HOME_VARIABLE}
    result = subprocess.run(
        [sys.executable, "-m", "feedbax.cli", "run", str(declaration), "train", "--home", str(home)],
        env=env, capture_output=True, text=True, timeout=HANG_SECONDS,
    )
    paths = AppPaths.resolve(instance_root=home)
    root = paths.host
    try:
        assert result.returncode == 0, result.stderr
        with pytest.raises(OSError):
            call_control(paths.control / "service.sock", "health", timeout=HANG_SECONDS)
        host = HostClient(root, interpreter=None)
        assert host.jobs(), "the Host that outlived the command holds its jobs"
    finally:
        if _answering(root):
            HostClient(root, interpreter=None).shutdown("force")
