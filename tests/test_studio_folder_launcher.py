"""The launcher's side of Open Folder, reached over its private channel as the backend reaches it."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import pytest

from feedbax.web.launcher import Chosen, LauncherChannel, Opened, Refused
from scripts.studio_dev import STUDIO_RUNTIME, FolderLauncher, Runtime


class _Backend:
    def __init__(self, runtime: Runtime) -> None:
        self.runtime = runtime
        self.replaced: list[Runtime] = []

    def replace(self, runtime: Runtime) -> None:
        self.replaced.append(runtime)
        self.runtime = runtime


@pytest.fixture
def scope():
    with ExitStack() as stack:
        yield stack


def _launcher(scope, picker, runtime: Runtime = STUDIO_RUNTIME) -> tuple[LauncherChannel, _Backend]:
    folders = FolderLauncher(3108, set(), picker)
    folders.backend = backend = _Backend(runtime)
    return LauncherChannel(folders.serve(scope)), backend


def _project(folder: Path) -> Path:
    folder.mkdir(parents=True)
    return folder


def test_a_cancelled_dialog_chooses_nothing_and_a_chosen_folder_is_returned(scope, tmp_path):
    choice = tmp_path / "choice"
    channel, _ = _launcher(scope, [sys.executable, "tests/support/folder_picker.py", str(choice)])
    assert channel.choose() == Chosen(folder=None)
    choice.write_text(f"{tmp_path}/chosen/\n")
    assert channel.choose() == Chosen(folder=tmp_path / "chosen")


def test_one_folder_dialog_at_a_time(scope, tmp_path):
    held = tmp_path / "held"
    os.mkfifo(held)
    channel, _ = _launcher(scope, ["cat", str(held)])
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(channel.choose)
        with held.open("w") as dialog:
            second = channel.choose()
            dialog.write(str(tmp_path))
    assert isinstance(second, Refused) and second.busy
    assert first.result() == Chosen(folder=tmp_path)


def test_a_failed_dialog_is_refused_with_its_reason(scope):
    channel, _ = _launcher(scope, [sys.executable, "-c", "import sys; sys.exit('no window server')"])
    refused = channel.choose()
    assert isinstance(refused, Refused) and not refused.busy and "no window server" in refused.reason


def test_an_opened_folder_is_listed_until_removed_and_another_environment_replaces_the_backend(scope, tmp_path):
    other = Runtime(Path("/elsewhere/bin/python"), Path("/elsewhere"), {})
    channel, backend = _launcher(scope, None, runtime=other)
    folder = _project(tmp_path / "opened")
    assert channel.folders().folders == [] and not channel.folders().dialog

    opened = channel.add(folder, listed=True)
    assert isinstance(opened, Opened) and opened.location.startswith("http://127.0.0.1:3108/?project=external-")
    assert channel.folders().folders == [folder]
    assert backend.replaced == [STUDIO_RUNTIME], "a folder of Studio's own runtime opened in another environment"

    assert isinstance(channel.add(_project(tmp_path / "home-project"), listed=False), Opened)
    assert channel.folders().folders == [folder]
    assert backend.replaced == [STUDIO_RUNTIME], "an open in the running environment replaced the backend"

    channel.remove(folder)
    assert channel.folders().folders == []
    assert folder.is_dir()
