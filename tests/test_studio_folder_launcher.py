"""The launcher's side of Open Folder, reached over its private channel as the backend reaches it."""

import os
import signal
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Lock
from urllib.error import URLError
from urllib.request import urlopen

import pytest

from feedbax.backends import BackendProcess
from feedbax.desktop.release import AppPaths
from feedbax.project_environment import ENVIRONMENT_VARIABLE
from feedbax.web.launcher import BrowserBackendRecord, Chosen, LauncherChannel, Opened, Refused
from scripts.studio_dev import STUDIO_RUNTIME, BrowserBackend, BrowserBackends, FolderLauncher, Runtime
from tests.support.hang import HANG_SECONDS
from tests.support.host import wait_until


@pytest.fixture
def scope():
    with ExitStack() as stack:
        yield stack


def _launcher(scope, picker) -> LauncherChannel:
    return LauncherChannel(FolderLauncher(picker).serve(scope))


def _project(folder: Path) -> Path:
    folder.mkdir(parents=True)
    (folder / f"{folder.name}.feedbax").write_text('{"schema_version":"feedbax.project.v1","store":"results"}')
    return folder


def test_a_cancelled_dialog_chooses_nothing_and_a_chosen_folder_is_returned(scope, tmp_path):
    choice = tmp_path / "choice"
    channel = _launcher(scope, [sys.executable, "tests/support/folder_picker.py", str(choice)])
    assert channel.choose() == Chosen(folder=None)
    choice.write_text(f"{tmp_path}/chosen/\n")
    assert channel.choose() == Chosen(folder=tmp_path / "chosen")


def test_one_folder_dialog_at_a_time(scope, tmp_path):
    held = tmp_path / "held"
    os.mkfifo(held)
    channel = _launcher(scope, ["cat", str(held)])
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(channel.choose)
        with held.open("w") as dialog:
            second = channel.choose()
            dialog.write(str(tmp_path))
    assert isinstance(second, Refused) and second.busy
    assert first.result() == Chosen(folder=tmp_path)


def test_a_failed_dialog_is_refused_with_its_reason(scope):
    channel = _launcher(scope, [sys.executable, "-c", "import sys; sys.exit('no window server')"])
    refused = channel.choose()
    assert isinstance(refused, Refused) and not refused.busy and "no window server" in refused.reason


def test_an_opened_folder_has_a_stable_or_separate_origin_and_is_listed_until_removed(scope, tmp_path, monkeypatch):
    """Caught: opening a second environment changes the first window's origin or opens without listing it."""
    paths = AppPaths.resolve(instance_root=tmp_path / "home")
    paths.config.mkdir(parents=True)
    folders = FolderLauncher(None)
    socket_path = folders.serve(scope)
    backends = BrowserBackends(paths, None, "fixture", socket_path)
    scope.callback(backends.supervisor.close)
    folders.backends = backends
    channel = LauncherChannel(socket_path)
    folder = _project(tmp_path / "opened")
    other = _project(tmp_path / "other")
    nested = _project(other / "nested")
    runtime = Runtime(Path(sys.executable), other, {ENVIRONMENT_VARIABLE: str(other)})
    (other / "pyproject.toml").touch()
    monkeypatch.setattr("scripts.studio_dev.backend_runtime", lambda path, _paths: runtime if path.is_relative_to(other) else STUDIO_RUNTIME)
    starts = []

    def start(root, _runtime, _ports):
        port = 3108 + len(starts)
        starts.append(root)
        record = BrowserBackendRecord(root=root, port=port, backend_port=port, folders=(), frontend=None)
        return BrowserBackend(ExitStack(), paths.config / f"{port}.json", record, Lock())

    monkeypatch.setattr(backends, "_start", start)
    assert channel.folders().folders == [] and not channel.folders().dialog

    opened = channel.add(folder, listed=True)
    assert isinstance(opened, Opened) and opened.location.startswith("http://127.0.0.1:3108/?project=external-")
    assert channel.folders().folders == [folder]
    one, two = channel.add(other, listed=True), channel.add(nested, listed=False)
    assert isinstance(one, Opened) and one.location.startswith("http://127.0.0.1:3109/")
    assert isinstance(two, Opened) and two.location.startswith("http://127.0.0.1:3109/")
    assert channel.add(folder, listed=True) == opened
    assert starts == [None, other]
    assert channel.folders().folders == [folder, other]
    assert set(channel.folders().locations.values()) == {opened.location, one.location, two.location}

    channel.remove(folder)
    assert channel.folders().folders == [other]
    assert folder.is_dir()


_SERVES_ITS_PID = """
import os, socket, sys
listener = socket.socket(fileno=int(sys.argv[1]))
while True:
    connection, _ = listener.accept()
    connection.recv(65536)
    body = str(os.getpid()).encode()
    connection.sendall(b"HTTP/1.0 200 OK\\r\\nContent-Length: %d\\r\\n\\r\\n%s" % (len(body), body))
    connection.close()
"""


def _backend(scope, tmp_path, source: str) -> tuple[BackendProcess, int]:
    """A backend that runs `source` with the listener's descriptor, as Studio's launcher runs its backend."""
    listener = scope.enter_context(socket.socket())
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    fd = listener.fileno()

    def spawn():
        process = subprocess.Popen([sys.executable, "-c", source, str(fd)], pass_fds=(fd,), process_group=0)
        (tmp_path / "backend.pid").write_text(f"{process.pid}\n")
        return process

    backend = BackendProcess(spawn, "test")
    scope.callback(backend.close)
    return backend, listener.getsockname()[1]


def _serving_pid(port: int) -> int | None:
    try:
        with urlopen(f"http://127.0.0.1:{port}/api/health", timeout=HANG_SECONDS) as response:
            return int(response.read())
    except (URLError, OSError):
        return None


def test_a_backend_killed_by_a_signal_is_started_again_on_the_same_socket(scope, tmp_path):
    """Caught: a crashed backend leaves the page at Service unreachable for good, while the launcher lives."""
    backend, port = _backend(scope, tmp_path, _SERVES_ITS_PID)
    supervising = ThreadPoolExecutor(1)
    scope.callback(supervising.shutdown, wait=False)
    supervising.submit(backend.wait)
    killed = wait_until(lambda: _serving_pid(port))
    os.kill(killed, signal.SIGKILL)

    restarted = wait_until(lambda: _serving_pid(port) not in {None, killed} and _serving_pid(port))
    assert (tmp_path / "backend.pid").read_text().strip() == str(restarted)


def test_a_backend_that_exits_by_itself_ends_the_launcher_with_its_code(scope, tmp_path):
    """Caught: a backend that cannot start is restarted forever, or leaves a frontend serving nothing."""
    backend, _ = _backend(scope, tmp_path, "raise SystemExit(1)")
    with ThreadPoolExecutor(1) as supervising:
        assert supervising.submit(backend.wait).result(timeout=HANG_SECONDS) == 1
