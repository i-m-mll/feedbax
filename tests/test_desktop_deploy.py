"""Deploy develop's newest merge: by component keys, newest request first, installing only when Studio is idle."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from tests.support.hang import HANG_SECONDS
from tests.support.git_fixtures import commit_files

pytest_plugins = ["tests.support.desktop_deploy"]

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="kqueue process and directory events")

KEYS = {"launcher": "l", "runtime": "r", "studio": "s", "uv": "u", "installer": "i", "feedbax": "f", "venue": "f",
        "release": "commit-1"}


@pytest.fixture
def deploy(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "desktop"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return importlib.import_module("deploy")


@pytest.fixture
def restarts(deploy, monkeypatch):
    """The jobs `serve` started again for a request that arrived during a run."""
    started = []
    monkeypatch.setattr(deploy.post_merge, "_start", lambda job, root: started.append(job.title))
    return started


def merge(root: Path, name: str) -> str:
    return commit_files(root, {name: name}, message=name)


@dataclass
class Ledger:
    filed: list[str] = field(default_factory=list)

    def file(self, title: str, body: str) -> None:
        self.filed.append(f"{title}: {body}")


@dataclass
class Machine:
    """Studio and the build as `reconcile` sees them; a build or an install may be held by the test."""

    folder: Path
    exited: type
    keys_of: dict[str, dict[str, str]] = field(default_factory=dict)
    installed_keys: dict[str, str] | None = None
    statuses: list[str] = field(default_factory=list)
    windows: list[dict] = field(default_factory=list)
    """The windows scripts hold while an install is deferred."""
    builds: list[tuple[str, str | None]] = field(default_factory=list)
    installs: list[str] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)
    hold_build: bool = False
    in_install: threading.Event = field(default_factory=threading.Event)
    finish_install: threading.Event | None = None

    def prepare(self, run):
        return run.commit

    def keys(self, source):
        return self.keys_of.get(source, KEYS | {"feedbax": source, "venue": source, "release": source})

    def installed(self):
        return self.installed_keys

    def staged(self):
        found = [path for path in (self.folder / "releases").glob("*") if path.is_dir()]
        return Release(found[0]) if found else None

    def build(self, run, source, base):
        self.builds.append((run.commit, base.commit if base else None))
        if self.hold_build:
            result = run.command(["/bin/sleep", str(HANG_SECONDS)])
            if not isinstance(result, self.exited):
                return None
        if base is not None:
            base.directory.rename(base.directory.with_name(run.commit))
        else:
            (self.folder / "releases" / run.commit).mkdir(parents=True)
        return Release(self.folder / "releases" / run.commit)

    def gui(self):
        return []

    def install(self, release):
        self.installs.append(release.commit)
        self.in_install.set()
        if self.finish_install is not None:
            assert self.finish_install.wait(HANG_SECONDS)
        status = self.statuses.pop(0) if self.statuses else "installed"
        if status == "installed":
            self.installed_keys = self.keys(release.commit)
        outcome = {"status": status, "seconds": {}, "jobs": {"hosted": ["job"], "remote": []}}
        return outcome | {"windows": self.windows} if status == "deferred" and self.windows else outcome

    def notify(self, message):
        self.notices.append(message)


@dataclass(frozen=True)
class Release:
    directory: Path

    @property
    def commit(self) -> str:
        return self.directory.name

    @property
    def build(self) -> dict:
        return {"built": ["feedbax"], "seconds": {}}


def timings(machine: Machine) -> list[dict]:
    return [json.loads(line) for line in (machine.folder / "timings.jsonl").read_text().splitlines()]


def serve(deploy, job, root, machine):
    return deploy.post_merge.serve(job, root, lambda run: deploy.reconcile(run, machine))


def make_job(deploy, tmp_path, ledger):
    return deploy.post_merge.Job("Test deploy", tmp_path / "state", ("/usr/bin/false",), ledger)


def test_a_merge_that_changes_no_component_key_builds_nothing(deploy, root, tmp_path, restarts):
    job = make_job(deploy, tmp_path, Ledger())
    first = merge(root, "one")
    machine = Machine(job.state, deploy.post_merge.Exited)
    assert isinstance(serve(deploy, job, root, machine), deploy.post_merge.Done)
    assert machine.installs == [first]
    second = merge(root, "docs")
    machine.keys_of[second] = machine.keys(first) | {"release": second}
    serve(deploy, job, root, machine)
    assert machine.builds == [(first, None)] and machine.installs == [first]
    assert [line["outcome"] for line in timings(machine)] == ["installed", "current"]


def test_a_request_during_a_build_ends_it_and_starts_a_new_process(deploy, root, tmp_path, restarts):
    job = make_job(deploy, tmp_path, Ledger())
    merge(root, "one")
    machine = Machine(job.state, deploy.post_merge.Exited, hold_build=True)
    result = {}
    running = threading.Thread(target=lambda: result.update(outcome=serve(deploy, job, root, machine)))
    running.start()
    try:
        sleeper = None
        while sleeper is None:
            rows = subprocess.check_output(["/bin/ps", "-axo", "pid=,ppid=,command="], text=True, timeout=HANG_SECONDS)
            sleeper = next((int(row.split()[0]) for row in rows.splitlines()
                            if row.split()[1] == str(os.getpid()) and f"sleep {HANG_SECONDS}" in row), None)
        merge(root, "two")
        job.request.touch()
    finally:
        running.join(HANG_SECONDS)
    assert isinstance(result["outcome"], deploy.post_merge.Done)
    with pytest.raises(ProcessLookupError):
        os.kill(sleeper, 0)
    assert machine.installs == []
    assert timings(machine)[-1]["outcome"] == "superseded"
    assert restarts == [job.title]


def test_a_request_during_an_install_waits_for_it_and_the_newest_deploys_after(deploy, root, tmp_path, restarts):
    job = make_job(deploy, tmp_path, Ledger())
    first = merge(root, "one")
    machine = Machine(job.state, deploy.post_merge.Exited, finish_install=threading.Event())
    running = threading.Thread(target=serve, args=(deploy, job, root, machine))
    running.start()
    try:
        assert machine.in_install.wait(HANG_SECONDS)
        newest = merge(root, "two")
        job.request.touch()
    finally:
        machine.finish_install.set()
        running.join(HANG_SECONDS)
    assert machine.installs == [first] and timings(machine)[-1]["outcome"] == "installed"
    assert restarts == [job.title]
    machine.finish_install = None
    serve(deploy, job, root, machine)
    assert machine.installs == [first, newest]
    assert machine.builds == [(first, None), (newest, first)]


def test_a_deferred_deploy_installs_the_newest_staged_release_once_idle(deploy, root, tmp_path, restarts):
    job = make_job(deploy, tmp_path, Ledger())
    first = merge(root, "one")
    machine = Machine(job.state, deploy.post_merge.Exited, statuses=["deferred"])
    running = threading.Thread(target=serve, args=(deploy, job, root, machine))
    running.start()
    try:
        assert machine.in_install.wait(HANG_SECONDS)
        newest = merge(root, "two")
        job.request.touch()
    finally:
        running.join(HANG_SECONDS)
    assert machine.installs == [first] and machine.installed_keys is None
    assert machine.notices == [f"Build {first[:8]} of develop installs when the active runs finish."]
    assert timings(machine)[-1]["outcome"] == "superseded"
    serve(deploy, job, root, machine)
    assert machine.builds == [(first, None), (newest, first)]
    assert machine.installs == [first, newest] and machine.installed_keys == machine.keys(newest)
    assert [path.name for path in (job.state / "releases").iterdir()] == [newest]


def test_a_deploy_deferred_by_a_scripts_window_names_it_and_installs_when_the_script_exits(
    deploy, root, tmp_path, restarts, monkeypatch,
):
    """Mistake: the owner is not told which script holds Studio, the deploy's record does not say what it waited for, or
    the install waits out a recheck after the script has exited."""
    monkeypatch.setattr(deploy, "JOB_RECHECK_SECONDS", 10 * HANG_SECONDS)
    job = make_job(deploy, tmp_path, Ledger())
    first = merge(root, "one")
    with subprocess.Popen(["/bin/sleep", str(HANG_SECONDS)]) as script:
        window = {"client": "remote_resume_smoke.py", "pid": script.pid, "project": "Point-mass reaching"}
        machine = Machine(job.state, deploy.post_merge.Exited, statuses=["deferred"], windows=[window])
        running = threading.Thread(target=serve, args=(deploy, job, root, machine), daemon=True)
        running.start()
        try:
            assert machine.in_install.wait(HANG_SECONDS)
        finally:
            script.kill()
        running.join(HANG_SECONDS)
    assert not running.is_alive(), "the install waited for the recheck after the script exited"
    assert machine.notices == [
        f"Build {first[:8]} of develop installs when remote_resume_smoke.py (pid {script.pid}) closes Point-mass reaching.",
    ]
    assert machine.installs == [first, first] and machine.installed_keys == machine.keys(first)
    waited = f"when remote_resume_smoke.py (pid {script.pid}) closes Point-mass reaching"
    assert [wait["for"] for wait in timings(machine)[-1]["waits"]] == [waited], "the record says what the wait was for"


def test_a_production_deploy_removes_fixture_state_unused_for_a_day_unless_its_fixture_is_installed(deploy):
    seal = importlib.import_module("seal")
    day_ago = deploy.time.time() - deploy.UNUSED_FIXTURE_STATE_SECONDS - 60
    for name in ("stale", "installed"):
        (deploy.fixture_state(name) / "checkout").mkdir()
        os.utime(deploy.state(name), (day_ago, day_ago))
    (seal.fixtures() / "installed").mkdir(parents=True)
    deploy.fixture_state("used")
    deploy.remove_unused_fixture_states()
    assert sorted(entry.name for entry in (deploy.state() / "fixtures").iterdir()) == ["installed", "used"]


def test_resolving_the_uv_binary_removes_other_versions(deploy, tmp_path):
    cache, target = tmp_path / "inputs", "aarch64-apple-darwin"
    for version in ("0.1.0", "0.2.0"):
        binary = cache / "uv" / version / target / "uv"
        binary.parent.mkdir(parents=True)
        binary.write_bytes(version.encode())
    current = cache / "uv" / "0.2.0" / target / "uv"
    pins = {"UV_VERSION": "0.2.0", "UV_URL": "unused"}
    assert deploy._uv_binary(cache, pins, target, deploy.sha256(current)) == current
    assert [entry.name for entry in (cache / "uv").iterdir()] == ["0.2.0"]
