"""Deploy develop's newest merge: by component keys, newest request first, installing only when Studio is idle."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from tests.support.hang import HANG_SECONDS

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


def git(root: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    return subprocess.run(
        ["git", "-c", "commit.gpgsign=false", *args], cwd=root, env=env, check=True, capture_output=True, text=True,
        timeout=HANG_SECONDS,
    ).stdout.strip()


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "develop")
    return root


def merge(root: Path, name: str) -> str:
    (root / name).write_text(name)
    git(root, "add", "-A")
    git(root, "commit", "-qm", name)
    return git(root, "rev-parse", "HEAD")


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
        return {"status": status, "seconds": {}, "jobs": {"hosted": ["job"], "remote": []}}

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


FIXTURE = "deploy"
ROOT = Path(__file__).resolve().parents[1]
CHANGED = {
    "python": "feedbax/desktop/__init__.py",
    "web": "web/src/App.tsx",
    "no-op": "docs/deploy-acceptance.md",
}
COMMENT = {"python": "# deploy acceptance {}\n", "web": "// deploy acceptance {}\n", "no-op": "deploy acceptance {}\n"}
CREDENTIAL = "runpod"


@dataclass
class Fixture:
    """The deploy of fixture `deploy`, following the develop branch of a clone of this checkout."""

    deploy: object
    seal: object
    repository: Path
    app: Path
    counter: int = 0

    @property
    def state(self) -> Path:
        return self.deploy.state(FIXTURE)

    def lines(self, name: str) -> list[dict]:
        path = self.state / name
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def commit(self, kind: str) -> str:
        self.counter += 1
        path = self.repository / CHANGED[kind]
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as changed:
            changed.write(COMMENT[kind].format(f"{time.time():.0f}-{self.counter}"))
        git(self.repository, "add", "-A")
        git(self.repository, "commit", "-qm", f"Deploy acceptance: {kind} change")
        return git(self.repository, "rev-parse", "HEAD")

    def trigger(self, hook: bool = True) -> None:
        """Run the post-merge hook's entries for this deploy, or with `hook` False, request a deploy by hand."""
        if hook:
            assert self.deploy.post_merge.record(self.repository, self.state / "hooks.jsonl")
        subprocess.run(
            ["uv", "run", "--offline", "--no-project", "python", "desktop/deploy.py", "detach", "--fixture", FIXTURE],
            cwd=self.repository, check=True, timeout=HANG_SECONDS,
        )

    def outcome(self, commit: str, outcomes: tuple[str, ...] = ("installed", "current")) -> dict:
        """Wait for the run of `commit` to end in one of `outcomes`; fail on a filing."""
        deadline = time.monotonic() + self.deploy.BUILD_LIMIT + self.deploy.INSTALL_LIMIT
        while time.monotonic() < deadline:
            if filed := self.lines("ledger.jsonl"):
                pytest.fail(f"the fixture deploy filed: {filed}")
            for line in self.lines("timings.jsonl"):
                if line["commit"] == commit and line["outcome"] in outcomes:
                    return line
            time.sleep(0.2)  # real clock: the deploy is a detached process that reports only through its files
        pytest.fail(f"no deploy of {commit[:8]} ended")

    def deploy_change(self, kind: str) -> dict:
        commit = self.commit(kind)
        before = len(self.lines("timings.jsonl"))
        started = time.monotonic()
        self.trigger()
        line = self.outcome(commit)
        line["trigger_to_ready_seconds"] = round(time.monotonic() - started, 1)
        assert len(self.lines("timings.jsonl")) == before + 1, "one run per merge"
        print(f"\ndeploy {kind}: " + json.dumps(line, sort_keys=True), flush=True)
        return line

    def service(self, *args: str, stdin: str | None = None) -> dict:
        return json.loads(subprocess.run(
            [self.app / "Contents" / self.seal.LAUNCHER, "service", *args], input=stdin, capture_output=True,
            text=True, check=True, timeout=self.deploy.COMMAND_GUARD,
        ).stdout)

    def service_pid(self) -> int:
        label = self.seal.background_identifier(self.seal.FIXTURE_PREFIX + FIXTURE)
        listing = subprocess.check_output(
            ["/bin/launchctl", "print", f"gui/{os.getuid()}/{label}"], text=True, timeout=HANG_SECONDS,
        )
        return int(next(line.split("=")[1] for line in listing.splitlines() if line.strip().startswith("pid =")))

    def installed_commit(self) -> str:
        return json.loads((self.app / "Contents" / self.seal.MANIFEST).read_bytes())["source_commit"]


def _clone(source: Path, checkout: Path, commit: str) -> None:
    """A clone of `source` at `commit`, with the window shell taken from `source`'s copy."""
    if not (checkout / ".git").exists():
        git(checkout.parent, "clone", "--quiet", "--shared", "--no-checkout", str(source), str(checkout))
    git(checkout, "fetch", "--quiet", str(source), commit)
    git(checkout, "checkout", "--quiet", "--force", "-B", "develop", commit)
    git(checkout, "config", "submodule.window-shell.url", str(source / "vendor" / "window-shell"))
    git(checkout, "-c", "protocol.file.allow=always", "submodule", "update", "--quiet", "--init", "--force")


def _install_old_flow(deploy, seal, folder: Path) -> None:
    """Build develop as fixture `deploy` with develop's own packaging, and install it from its archive.

    A release built so is kept and reused: it stands for any release of the earlier schema.
    """
    commit = subprocess.check_output(["git", "rev-parse", "refs/heads/develop"], cwd=ROOT, text=True).strip()
    checkout, release = folder / "checkout", folder / "release"
    receipt = release / "receipt.json"
    if not receipt.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        _clone(ROOT, checkout, commit)
        for environment in ("web", "desktop"):
            subprocess.run(["bun", "install", "--frozen-lockfile", "--silent"], cwd=checkout / environment,
                           check=True, timeout=deploy.ENVIRONMENT_LIMIT)
        inputs = deploy.Inputs.resolve(checkout, deploy.state(FIXTURE))
        package = [*deploy.PACKAGER, checkout / "desktop" / "package.py"]
        subprocess.run([*package, "native", "--timeout", "3600"], cwd=checkout, check=True, timeout=deploy.BUILD_LIMIT)
        if release.exists():
            deploy.discard(release)
        subprocess.run(
            [*package, "bundle", "--output", release, "--build-number", "1", "--fixture-name", FIXTURE,
             *inputs.arguments()],
            cwd=checkout, check=True, timeout=deploy.BUILD_LIMIT,
        )
    unpacked = folder / "unpacked"
    if unpacked.exists():
        deploy.discard(unpacked)
    archive = release / "Feedbax-Studio-macos-arm64.zip"
    subprocess.run(["/usr/bin/ditto", "-x", "-k", archive, unpacked], check=True, timeout=deploy.BUILD_LIMIT)
    launcher = (unpacked / seal.APP_NAME).rename(unpacked / "Feedbax Studio") / "Contents" / seal.LAUNCHER
    subprocess.run(
        [launcher, "install", "--archive", archive, "--receipt", receipt, "--jobs", "defer"],
        check=True, capture_output=True, timeout=deploy.INSTALL_LIMIT + deploy.COMMAND_GUARD,
    )
    deploy.discard(unpacked)


def _remove_fixture() -> None:
    if not (importlib.import_module("seal").fixtures() / FIXTURE).exists():
        return
    subprocess.run(
        [sys.executable, ROOT / "desktop" / "fixture.py", "remove", FIXTURE], cwd=ROOT / "desktop",
        check=True, capture_output=True,
        timeout=importlib.import_module("install").UNINSTALL_LIMIT + importlib.import_module("install").COMMAND_GUARD,
    )


@pytest.fixture
def fixture(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "desktop"))
    deploy, seal = importlib.import_module("deploy"), importlib.import_module("seal")
    state = deploy.state(FIXTURE)
    repository = state.parent / f"{FIXTURE}-repository"
    _remove_fixture()
    for record in ("timings.jsonl", "ledger.jsonl", "notices.jsonl", "hooks.jsonl", "reconciled"):
        (state / record).unlink(missing_ok=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    repository.parent.mkdir(parents=True, exist_ok=True)
    _clone(ROOT, repository, head)
    _install_old_flow(deploy, seal, state.parent / f"{FIXTURE}-old")
    yield Fixture(deploy, seal, repository, seal.installation_path(seal.FIXTURE_PREFIX + FIXTURE))
    _remove_fixture()


@pytest.mark.distribution(
    "The deploy of a fixture installs this branch over develop's release, then deploys Python-only and web-only "
    "merges in under a minute each and a merge that changes no component without building, keeps the Keychain "
    "item readable, installs the second of two merges 10 s apart, and waits for a recorded open remote session."
)
def test_deploys_follow_develop_on_a_fixture(fixture):
    head = git(fixture.repository, "rev-parse", "HEAD")
    started = time.monotonic()
    fixture.trigger()
    first = fixture.outcome(head)
    first["trigger_to_ready_seconds"] = round(time.monotonic() - started, 1)
    print("\ndeploy over develop's release: " + json.dumps(first, sort_keys=True), flush=True)
    assert first["outcome"] == "installed" and fixture.installed_commit() == head

    secret = json.dumps({"secret": f"rpa_deploy_acceptance_{time.time():.0f}"})
    assert fixture.service("credential", "write", CREDENTIAL, stdin=secret)["status"] == "stored"
    try:
        python = fixture.deploy_change("python")
        assert python["built"] == ["feedbax", "venue", "release"]
        assert python["trigger_to_ready_seconds"] < 60
        assert fixture.service("credential", "read", CREDENTIAL) == json.loads(secret)
    finally:
        fixture.service("credential", "delete", CREDENTIAL)

    web = fixture.deploy_change("web")
    assert web["built"] == ["studio", "feedbax", "venue", "release"]
    assert web["trigger_to_ready_seconds"] < 60

    installed = fixture.installed_commit()
    nothing = fixture.deploy_change("no-op")
    assert nothing["outcome"] == "current" and "build" not in nothing["seconds"]
    assert fixture.installed_commit() == installed

    earlier = fixture.commit("python")
    fixture.trigger()
    time.sleep(10)  # real clock: the second merge lands 10 s after the first
    later = fixture.commit("python")
    fixture.trigger()
    fixture.outcome(later, ("installed",))
    assert fixture.installed_commit() == later
    assert earlier not in {line["commit"] for line in fixture.lines("timings.jsonl") if line["outcome"] == "installed"}

    from tests.test_desktop_idle_remote import Controller

    controller = Controller(fixture.app.parent / "state" / "jobs" / "runpod" / "controller")
    session = controller.record("open")
    pid = fixture.service_pid()
    waiting = fixture.commit("python")
    fixture.trigger()
    notice = f"Build {waiting[:8]} of develop installs when remote sessions {str(session)[:8]} close."
    deadline = time.monotonic() + fixture.deploy.BUILD_LIMIT
    while notice not in {line["message"] for line in fixture.lines("notices.jsonl")}:
        assert time.monotonic() < deadline, "the deploy did not wait for the open session"
        time.sleep(0.2)  # real clock: the deploy is a detached process that reports only through its files
    assert fixture.service_pid() == pid and fixture.installed_commit() == later
    controller.close(session)
    fixture.trigger(hook=False)
    fixture.outcome(waiting, ("installed",))
    assert fixture.installed_commit() == waiting
