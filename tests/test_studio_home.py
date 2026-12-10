"""Only the installed Studio starts a process or writes state in the owner's home; a process that names no home
reaches none, and a Host a backend starts ends with it."""

import fcntl
import io
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading

import pytest

from feedbax.application.project_writer import dump_text_project
from feedbax.cli import main
from feedbax.contracts.project_io import ProjectConfiguration
from feedbax.desktop import control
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


def _owner_home(tmp_path, monkeypatch) -> Path:
    owner = tmp_path / "owner"
    owner.mkdir()
    monkeypatch.setenv("HOME", str(owner))
    monkeypatch.delenv(HOME_VARIABLE)
    return owner


def test_a_refused_installed_service_socket_is_reported_as_not_running(tmp_path, monkeypatch, capsys):
    _owner_home(tmp_path, monkeypatch)
    declaration = _write_project(tmp_path / "project")
    address = addressed_home(None).paths.service_socket
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as unlistened:
        unlistened.bind(str(address))
        try:
            assert main(["store", "gc", "--dry-run", str(declaration)]) == 2
        finally:
            address.unlink()
    assert "Studio is not running at" in capsys.readouterr().err


class _Stderr(io.StringIO):
    def __init__(self, busy: threading.Event) -> None:
        super().__init__()
        self.busy = busy

    def write(self, text: str) -> int:
        if "busy" in text:
            self.busy.set()
        return super().write(text)


def test_a_busy_installed_service_is_waited_for_and_reported_once(tmp_path, monkeypatch):
    _owner_home(tmp_path, monkeypatch)
    declaration = _write_project(tmp_path / "project")
    address = addressed_home(None).paths.service_socket
    busy, done = threading.Event(), threading.Event()
    stderr = _Stderr(busy)
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setattr(control, "WAIT_NOTICE_SECONDS", 0)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(address))
    listener.listen()

    def answer_once_told_busy() -> None:
        while True:
            connection, _ = listener.accept()
            if done.is_set():
                connection.close()
                return
            with connection:
                connection.recv(65536)
                busy.wait()
                body = b'{"protocol": -1}'
                connection.sendall(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                    + str(len(body)).encode() + b"\r\n\r\n" + body,
                )

    service = threading.Thread(target=answer_once_told_busy, daemon=True)
    service.start()
    try:
        assert main(["store", "gc", "--dry-run", str(declaration)]) == 2
    finally:
        busy.set()
        done.set()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as wake:
            wake.connect(str(address))
        service.join()
        listener.close()
        address.unlink()
    errors = stderr.getvalue()
    assert errors.count("Studio is busy; waiting") == 1, errors
    assert "speaks protocol -1" in errors, errors


class _Notices(io.StringIO):
    """Standard error that sets ``seen`` once a line containing ``marker`` is written."""

    def __init__(self, marker: str) -> None:
        super().__init__()
        self.marker, self.seen = marker, threading.Event()

    def write(self, text: str) -> int:
        if self.marker in text:
            self.seen.set()
        return super().write(text)


def _answer_health_once(listener: socket.socket) -> None:
    connection, _ = listener.accept()
    with connection:
        connection.recv(65536)
        body = b'{"protocol": -1}'
        connection.sendall(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
            + str(len(body)).encode() + b"\r\n\r\n" + body,
        )


def test_a_command_that_finds_studio_installing_waits_for_the_new_service(tmp_path, monkeypatch):
    """Mistake: a command sent while an install has the installed Service down fails as not running, instead of waiting
    for the installer to release ``installing.lock`` and then reaching the new Service."""
    _owner_home(tmp_path, monkeypatch)
    declaration = _write_project(tmp_path / "project")
    paths = addressed_home(None).paths
    paths.control.mkdir(parents=True)
    stderr = _Notices("installing an update")
    monkeypatch.setattr(sys, "stderr", stderr)
    installer = os.open(paths.control / "installing.lock", os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(installer, fcntl.LOCK_EX)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listening = threading.Event()

    def finish_install() -> None:
        stderr.seen.wait()
        listener.bind(str(paths.service_socket))
        listener.listen()
        listening.set()
        os.close(installer)
        _answer_health_once(listener)

    service = threading.Thread(target=finish_install, daemon=True)
    service.start()
    try:
        assert main(["store", "gc", "--dry-run", str(declaration)]) == 2
    finally:
        stderr.seen.set()
        listening.wait()
        if service.is_alive():
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as wake:
                wake.connect(str(paths.service_socket))
        service.join()
        listener.close()
        paths.service_socket.unlink()
    errors = stderr.getvalue()
    assert errors.count("Studio is installing an update; waiting.") == 1, errors
    assert "speaks protocol -1" in errors, "the command reached the Service started by the install"

    fcntl.flock(os.open(paths.control / "installing.lock", os.O_RDONLY), fcntl.LOCK_SH | fcntl.LOCK_NB)
    stderr.truncate(0)
    assert main(["store", "gc", "--dry-run", str(declaration)]) == 2
    assert "Studio is not running at" in stderr.getvalue() and "installing" not in stderr.getvalue()


def test_a_missing_installed_service_is_reported_and_nothing_is_started(tmp_path, monkeypatch):
    owner = _owner_home(tmp_path, monkeypatch)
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
def test_run_starts_a_host_in_a_named_home_that_outlives_it(tmp_path):
    home = tmp_path / "home"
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
            call_control(paths.service_socket, "health", timeout=HANG_SECONDS)
        host = HostClient(root, interpreter=None)
        assert host.jobs(), "the Host that outlived the command holds its jobs"
    finally:
        if _answering(root):
            HostClient(root, interpreter=None).shutdown("force")
