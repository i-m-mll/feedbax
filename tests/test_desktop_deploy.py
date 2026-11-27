"""Reconcile the owner's installed Studio toward develop with fake build and install steps."""

import importlib
from pathlib import Path
import subprocess
import sys
import threading

import pytest
from tests.support.hang import HANG_SECONDS


@pytest.fixture
def deploy(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "desktop"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return importlib.import_module("deploy")


def test_installed_build_is_current_until_an_app_input_changes(deploy, tmp_path):
    repo = tmp_path / "repo"
    (repo / "feedbax").mkdir(parents=True)
    (repo / "docs").mkdir()

    def commit(path, text):
        (repo / path).write_text(text)
        subprocess.run(["git", "add", "-A"], cwd=repo, check=True, timeout=HANG_SECONDS)
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
             "commit", "-qm", path], cwd=repo, check=True, timeout=HANG_SECONDS,
        )
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    subprocess.run(["git", "init", "-q"], cwd=repo, check=True, timeout=HANG_SECONDS)
    installed = commit("feedbax/model.py", "one")
    documentation = commit("docs/notes.md", "notes")
    program = commit("feedbax/model.py", "two")
    effects = deploy.Effects(repo, tmp_path / "cache")
    assert effects.current(installed, documentation)
    assert not effects.current(installed, program)
    assert not effects.current("0" * 40, documentation)


@pytest.mark.skipif(sys.platform != "darwin", reason="kqueue process and directory events")
def test_a_deploy_requested_while_one_waits_installs_only_the_newest_develop(deploy, tmp_path):
    cache = tmp_path / "cache"
    window = subprocess.Popen(["/bin/sleep", str(HANG_SECONDS)])
    waiting = threading.Event()

    class Machine(deploy.Effects):
        def __init__(self):
            self.develop = "first"
            self.builds, self.installs, self.notices = [], [], []

        def target(self):
            return self.develop

        def installed(self):
            return self.installs[-1] if self.installs else None

        def current(self, installed, target):
            return installed == target

        def build(self, target):
            self.builds.append(target)
            return deploy.Release(target, cache / target)

        def gui(self):
            if window.poll() is None:
                waiting.set()
                return [window.pid]
            return []

        def install(self, release):
            self.installs.append(release.commit)
            return {"status": "installed"}

        def notify(self, message):
            self.notices.append(message)

    machine = Machine()
    result = {}
    first = threading.Thread(target=lambda: result.update(commit=deploy.deploy(machine, cache)))
    first.start()
    try:
        assert waiting.wait(HANG_SECONDS)
        waiting.clear()
        machine.develop = "second"
        assert deploy.deploy(machine, cache) is None
        assert waiting.wait(HANG_SECONDS)
        assert machine.builds[-1] == "second"
    finally:
        window.terminate()
        window.wait(HANG_SECONDS)
        first.join(HANG_SECONDS)
    assert result == {"commit": "second"}
    assert machine.builds == ["first", "second"] and machine.installs == ["second"]


@pytest.mark.parametrize("branch, deploys", [("develop", True), ("feature/lane", False)])
def test_only_a_merge_into_the_root_develop_checkout_starts_a_deploy(deploy, tmp_path, monkeypatch, branch, deploys):
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q", "-b", branch, str(root)], check=True)
    started = []
    monkeypatch.setattr(deploy, "repository", lambda: root)
    popen = subprocess.Popen

    def launch(command, *args, **kwargs):
        if "--report" in command:
            started.append(command)
            return None
        return popen(command, *args, **kwargs)

    monkeypatch.setattr(deploy.subprocess, "Popen", launch)
    monkeypatch.setattr(sys, "argv", ["deploy.py", "detach"])
    monkeypatch.chdir(root)
    deploy.main()
    assert bool(started) is deploys
