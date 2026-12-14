"""Deploy a repository's develop to a fixture with the real build and installer, and time each deploy.

The fixture repository is a clone of this checkout. Its first deploy goes over a release that develop's own earlier
packaging built and installed. Run with `-s` to see each deploy's timings line.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pytest
from tests.support.hang import HANG_SECONDS
from tests.support.git_fixtures import commit_files, run_fixture_git

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="a macOS app bundle")

POLL_SECONDS = 0.2


def _until(read, seconds: float | None, what: str):
    """Return the first truthy value of `read`, read every `POLL_SECONDS` for at most `seconds`, or with None for as
    long as the suite's guard on the test allows."""
    began = time.monotonic()
    while seconds is None or time.monotonic() - began < seconds:  # real clock: a deploy step's stated limit
        if value := read():
            return value
        time.sleep(POLL_SECONDS)  # real clock: the deploy is a detached process that reports only through its files
    pytest.fail(f"{what} did not happen within {seconds:g} s")


FIXTURE = "deploy"
"""`deploy.ACCEPTANCE_FIXTURE`, whose state folders a deploy keeps."""
ROOT = Path(__file__).resolve().parents[1]
CHANGED = {
    "python": "feedbax/desktop/__init__.py",
    "web": "web/src/App.tsx",
    "launcher": "desktop/src-tauri/src/main.rs",
    "no-op": "docs/deploy-acceptance.md",
}
COMMENT = {
    "python": "# deploy acceptance {}\n", "web": "// deploy acceptance {}\n", "launcher": "// deploy acceptance {}\n",
    "no-op": "deploy acceptance {}\n",
}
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
        return commit_files(self.repository, message=f"Deploy acceptance: {kind} change")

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
        def ended() -> dict | None:
            if filed := self.lines("ledger.jsonl"):
                pytest.fail(f"the fixture deploy filed: {filed}")
            return next((line for line in self.lines("timings.jsonl")
                         if line["commit"] == commit and line["outcome"] in outcomes), None)

        return _until(ended, None, f"a deploy of {commit[:8]}")

    def deploy_over_old(self) -> dict:
        """Deploy the clone's head over the release `_install_old_flow` installed, whose launcher prints nothing until
        its stop's result; the run's line records that stop's seconds."""
        head = run_fixture_git(self.repository, "rev-parse", "HEAD")
        started = time.monotonic()
        self.trigger()
        line = self.outcome(head)
        line["trigger_to_ready_seconds"] = round(time.monotonic() - started, 1)
        print("\ndeploy over develop's release: " + json.dumps(line, sort_keys=True), flush=True)
        print(f"stop of develop's release: {line['install']['stop']} s", flush=True)
        assert line["outcome"] == "installed" and self.installed_commit() == head
        return line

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
        run_fixture_git(checkout.parent, "clone", "--quiet", "--shared", "--no-checkout", str(source), str(checkout))
    run_fixture_git(checkout, "fetch", "--quiet", str(source), commit)
    run_fixture_git(checkout, "checkout", "--quiet", "--force", "-B", "develop", commit)
    run_fixture_git(checkout, "config", "submodule.window-shell.url", str(source / "vendor" / "window-shell"))
    run_fixture_git(checkout, "-c", "protocol.file.allow=always", "submodule", "update", "--quiet", "--init", "--force")


def _install_old_flow(deploy, seal, folder: Path) -> None:
    """Build develop as fixture `deploy` with develop's own packaging, and install it from its archive.

    A release built so is kept and reused: it stands for any release of the earlier schema. The checkout it was built
    from is removed once it is built.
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
        deploy.discard(checkout)
    unpacked = folder / "unpacked"
    if unpacked.exists():
        deploy.discard(unpacked)
    archive = release / "Feedbax-Studio-macos-arm64.zip"
    subprocess.run(["/usr/bin/ditto", "-x", "-k", archive, unpacked], check=True, timeout=deploy.BUILD_LIMIT)
    contents = (unpacked / seal.APP_NAME).rename(unpacked / "Feedbax Studio") / "Contents"
    subprocess.run(
        [contents / seal.LAUNCHER, "install", "--archive", archive, "--receipt", receipt, "--jobs", "defer"],
        check=True, capture_output=True, timeout=_own_install_limit(contents) + deploy.COMMAND_GUARD,
    )
    deploy.discard(unpacked)


def _own_install_limit(contents: Path) -> float:
    """The limit that a release from before lane E4d of issue dad0e56 sets on its own install, whose installer prints
    only its result, so that `install.follow` cannot read it.

    Transition code, deleted with issue eaa4ac3 once the cached release in `deploy-old` is one whose installer says it
    is alive: run under `follow` then, as a release without `INSTALL_LIMIT` fails here to say.
    """
    manifest = json.loads((contents / "Resources" / "release.json").read_bytes())
    return float(subprocess.check_output(
        [contents / manifest["resources"]["python"], "-I", "-c",
         "import sys; sys.path.insert(0, sys.argv[1]); import install; print(install.INSTALL_LIMIT)",
         contents / manifest["resources"]["installer"]],
        text=True, timeout=HANG_SECONDS,
    ))


def _remove_fixture() -> None:
    if not (importlib.import_module("seal").fixtures() / FIXTURE).exists():
        return
    subprocess.run(
        [sys.executable, ROOT / "desktop" / "fixture.py", "remove", FIXTURE], cwd=ROOT / "desktop",
        check=True, capture_output=True,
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


@pytest.mark.xdist_group(FIXTURE)
@pytest.mark.distribution(
    "The deploy of a fixture installs this branch over develop's release, then deploys Python-only and web-only "
    "merges in under a minute each, a launcher change with a warm Cargo target and a merge that changes no component without building, keeps the Keychain "
    "item readable, installs the second of two merges 10 s apart, and waits for a recorded open remote session."
)
def test_deploys_follow_develop_on_a_fixture(fixture):
    fixture.deploy_over_old()

    secret = json.dumps({"secret": f"rpa_deploy_acceptance_{time.time():.0f}"})
    assert fixture.service("credential", "write", CREDENTIAL, stdin=secret)["status"] == "stored"
    try:
        python = fixture.deploy_change("python")
        assert python["built"] == ["feedbax", "venue", "release"]
        assert python["trigger_to_ready_seconds"] < 60  # real clock: a Python-only merge deploys within a minute
        assert fixture.service("credential", "read", CREDENTIAL) == json.loads(secret)
    finally:
        fixture.service("credential", "delete", CREDENTIAL)

    web = fixture.deploy_change("web")
    assert web["built"] == ["studio", "feedbax", "venue", "release"]
    assert web["trigger_to_ready_seconds"] < 60  # real clock: a web-only merge deploys within a minute

    launcher = fixture.deploy_change("launcher")
    assert launcher["built"] == ["launcher", "feedbax", "venue", "release"]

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

    from tests.support.desktop_idle_remote import Controller

    controller = Controller(fixture.app.parent / "state" / "jobs" / "runpod" / "controller")
    session = controller.record("open")
    pid = fixture.service_pid()
    waiting = fixture.commit("python")
    fixture.trigger()
    notice = f"Build {waiting[:8]} of develop installs when remote sessions {str(session)[:8]} close."
    _until(lambda: notice in {line["message"] for line in fixture.lines("notices.jsonl")}, fixture.deploy.BUILD_LIMIT,
           "a notice of the wait for the open session")
    assert fixture.service_pid() == pid and fixture.installed_commit() == later
    controller.close(session)
    fixture.trigger(hook=False)
    fixture.outcome(waiting, ("installed",))
    assert fixture.installed_commit() == waiting


def _ticket(paths, folder: Path) -> dict:
    from feedbax.desktop.control import call_ticket

    return call_ticket(paths.service_socket, {"project_folder": str(folder)}, timeout=HANG_SECONDS)


def _start_runs(ticket: dict) -> str:
    """Exchange the ticket for a browser session and start every run of the project's plan; return the project's id."""
    from http.cookiejar import CookieJar
    from urllib.request import HTTPCookieProcessor, Request, build_opener

    from tests.support.checked_runs import checked_train_runs

    client = build_opener(HTTPCookieProcessor(CookieJar()))
    origin = ticket["origin"]
    exchange = Request(f"{origin}/_desktop/exchange", method="POST",
                       headers={"Origin": origin, "X-Feedbax-Ticket": ticket["ticket"]})
    with client.open(exchange, timeout=HANG_SECONDS) as response:
        project_id = response.headers["X-Feedbax-Project"]
    project = f"{origin}/api/projects/{project_id}"
    with client.open(project, timeout=HANG_SECONDS) as response:
        revision = json.load(response)["revision"]
    plan = checked_train_runs(lambda path: client.open(f"{origin}/api{path}", timeout=HANG_SECONDS), project_id, revision)
    assert plan["window_map"]["problems"] == []
    run = json.dumps({
        "revision": revision, "token": "release-feedbax", "run_keys": [row["key"] for row in plan["window_map"]["rows"]],
    }).encode()
    with client.open(Request(
        f"{project}/train-runs", data=run, headers={"Origin": origin, "content-type": "application/json"},
    ), timeout=HANG_SECONDS) as response:
        assert response.status == 202
    return project_id


@pytest.mark.xdist_group(FIXTURE)
@pytest.mark.distribution(
    "A project that locks the fixture release's Feedbax project is granted a ticket while its jobs run after a merge"
    " to the checkout the fixture was built from, its jobs finish, and after the next install it is granted one with"
    " no edit, while the release stays as sealed."
)
def test_a_project_locking_the_release_feedbax_opens_through_merges_and_installs(fixture, tmp_path):
    """Caught: a project environment that reads a checkout which merges move, refused as `feedbax_differs` until the
    install; a release whose Feedbax project differs from the Feedbax its Service runs; or importing the release's
    Feedbax project writing into the bundle."""
    from feedbax.desktop.release import AppPaths
    from feedbax.host import HostClient
    from tests.support.environment_project import environment_project
    from tests.support.host import wait_until

    fixture.deploy_over_old()
    paths = AppPaths.resolve(instance_root=fixture.app.parent)
    folder = environment_project(
        tmp_path / "repository", feedbax=fixture.app / "Contents" / "Resources" / "feedbax-project",
    )
    host = HostClient(paths.host, interpreter=None)

    project_id = _start_runs(_ticket(paths, folder))
    fixture.commit("python")
    assert fixture.deploy.post_merge.record(fixture.repository, fixture.state / "hooks.jsonl")
    assert _ticket(paths, folder)["ticket"]
    jobs = wait_until(lambda: (rows := host.jobs(project=project_id)) and all(row["outcome"] for row in rows) and rows)
    assert {row["state"] for row in jobs} == {"succeeded"}, jobs

    subprocess.run(
        [folder.parent / ".venv" / "bin" / "python", "-c", "import feedbax.web.app"], check=True, timeout=HANG_SECONDS,
    )
    installed = fixture.installed_commit()
    assert fixture.deploy_change("python")["outcome"] == "installed" and fixture.installed_commit() != installed
    assert _ticket(paths, folder)["ticket"]
    fixture.seal.verify(fixture.app)
