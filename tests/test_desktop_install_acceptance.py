"""Install one real fixture build over another, under the conditions that broke the deploys of [issue:ebf2414].

Both releases are fixture `accept`, staged from HEAD with build numbers 1 and 2, the second from the first.
`FEEDBAX_ACCEPTANCE_FIRST_RELEASE` names a staged release to install first instead, such as a build of the commit
before a change to the installer, so that the test also retires a launcher from before the change. Builds are kept
in `~/.cache/feedbax-acceptance` by build number and reused while HEAD is the commit they were built at; nothing else
is kept beside them. Releases are signed with deploy's Apple Development identity: an ad-hoc release's designated
requirement is its code hash, so the installer refuses one ad-hoc release over another. Run with `-s` to see the
measured times.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import importlib
import json
import os
from pathlib import Path
import plistlib
import signal
import subprocess
import sys
import threading
import time

import pytest

from tests.support.hang import HANG_SECONDS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "desktop"))
install = importlib.import_module("install")
seal = importlib.import_module("seal")

FIXTURE = "accept"
CACHE = Path.home() / ".cache" / "feedbax-acceptance"
BUILDS = (1, 2)
HOLD_SECONDS = 25.0
"""How long the new `serve` is held stopped; beyond the 20 s health wait that failed aab74387."""
POLL_SECONDS = 0.05
PLAIN_PATH = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin"}


@dataclass(frozen=True)
class Release:
    directory: Path

    @property
    def launcher(self) -> Path:
        return self.directory / seal.STAGED_BUNDLE / "Contents" / seal.LAUNCHER

    @property
    def receipt(self) -> dict:
        return json.loads((self.directory / "receipt.json").read_bytes())

    @property
    def name(self) -> str:
        return f"{self.receipt['source_commit'][:8]} build {self.receipt['build_number']}"


def _build(build_number: int, base: Release | None = None) -> Release:
    """Stage fixture `accept` from HEAD, or reuse the staged release of HEAD with this build number."""
    deploy = importlib.import_module("deploy")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, timeout=HANG_SECONDS).strip()
    release = Release(CACHE / "releases" / str(build_number))
    if (release.directory / "build.json").is_file() and release.receipt["source_commit"] == head:
        return release
    if release.directory.exists():
        seal.discard(release.directory)
    subprocess.run(
        [*deploy.PACKAGER, ROOT / "desktop" / "package.py", "build", "--output", release.directory,
         "--build-number", str(build_number), "--fixture-name", FIXTURE, "--runtime-cache", CACHE / "runtime",
         *(("--base", base.directory) if base is not None else ()),
         *deploy.Inputs.resolve(ROOT, CACHE / "inputs").arguments()],
        cwd=ROOT, check=True, timeout=deploy.BUILD_LIMIT,
    )
    return release


@pytest.fixture(scope="module")
def releases() -> tuple[Release, Release]:
    folder = CACHE / "releases"
    for entry in folder.iterdir() if folder.is_dir() else ():
        if entry.name not in {str(build) for build in BUILDS}:
            seal.discard(entry)
    given = os.environ.get("FEEDBAX_ACCEPTANCE_FIRST_RELEASE")
    first = Release(Path(given)) if given else _build(1)
    second = _build(2, first)
    for release in (first, second):
        assert release.receipt["bundle_id"] == seal.FIXTURE_PREFIX + FIXTURE, release.directory
    return first, second


APP = seal.installation_path(seal.FIXTURE_PREFIX + FIXTURE)


def _launcher(app: Path = APP) -> Path:
    return app / "Contents" / seal.LAUNCHER


def _service(*args: str) -> dict:
    return json.loads(subprocess.check_output(
        [_launcher(), "service", *args], text=True, timeout=install.HEALTH_LIMIT,
    ))


def _remove_fixture() -> None:
    subprocess.run(
        [sys.executable, ROOT / "desktop" / "fixture.py", "remove", FIXTURE], cwd=ROOT / "desktop",
        capture_output=True,
    )
    assert not APP.parent.exists(), f"fixture {FIXTURE} was not removed"


@dataclass
class Installed:
    returncode: int
    stdout: str
    stderr: str
    seconds: float


def _install(release: Release, installer: Release) -> Installed:
    """Install `release` with `installer`'s installer, run from its staged bundle, for as long as it says it is
    alive."""
    started = time.monotonic()
    try:
        result = install.follow([installer.launcher, "install", "--release", release.directory, "--jobs", "defer"])
    except subprocess.CalledProcessError as failed:
        return Installed(failed.returncode, "", failed.stderr, time.monotonic() - started)
    return Installed(0, json.dumps(result), "", time.monotonic() - started)


@contextmanager
def _first_installed(first: Release, second: Release) -> Iterator[Installed]:
    """Install `first` with `second`'s installer, which waits for a start however long it takes."""
    _remove_fixture()
    try:
        installed = _install(first, second)
        assert installed.returncode == 0, installed.stderr
        yield installed
    finally:
        _remove_fixture()


def _python_inode(app: Path) -> int:
    manifest = json.loads((app / "Contents" / seal.MANIFEST).read_bytes())
    return (app / "Contents" / manifest["resources"]["python"]).resolve(strict=True).stat().st_ino


def _mapped_inodes(pid: int) -> set[int]:
    rows = subprocess.run(
        ["/usr/sbin/lsof", "-a", "-p", str(pid), "-d", "txt", "-Fi"], capture_output=True, text=True, timeout=HANG_SECONDS,
    ).stdout
    return {int(row[1:]) for row in rows.splitlines() if row.startswith("i") and row[1:].isdigit()}


@dataclass
class ServeWatch:
    """Act on each `serve` of the release that replaces `old_python`, as soon as it appears."""

    old_python: int
    act: Callable[[int], None]
    seen: dict[int, bool] = field(default_factory=dict)
    acted: list[tuple[int, float]] = field(default_factory=list)
    done: threading.Event = field(default_factory=threading.Event)

    def run(self) -> None:
        marker = f" -m feedbax.desktop --contents {APP / 'Contents'} serve"
        while not self.done.is_set():
            rows = subprocess.check_output(["/bin/ps", "-axww", "-o", "pid=,command="], text=True, timeout=HANG_SECONDS)
            for row in rows.splitlines():
                pid_text, _, command = row.strip().partition(" ")
                pid = int(pid_text)
                if pid in self.seen or not (command.endswith(marker) or f"{marker} --owner-fd " in command):
                    continue
                inodes = _mapped_inodes(pid)
                if not inodes:
                    continue
                self.seen[pid] = new = self.old_python not in inodes
                if new:
                    self.act(pid)
                    self.acted.append((pid, time.monotonic()))
            self.done.wait(POLL_SECONDS)


@contextmanager
def _watching(watch: ServeWatch) -> Iterator[ServeWatch]:
    thread = threading.Thread(target=watch.run, daemon=True)
    thread.start()
    try:
        yield watch
    finally:
        watch.done.set()
        thread.join(HANG_SECONDS)
        assert not thread.is_alive(), "the serve watch did not stop"


def _ready_as(release: Release) -> dict:
    health = _service("health", "--wait", f"{install.START_GUARD:g}")
    assert health["status"] == "ready", health
    assert health["release"] == release.receipt["manifest_sha256"], health
    return health


def _no_journal() -> None:
    control = Path(_service("paths")["control"])
    assert not (control / "installation.json").exists()


def _report(scenario: str, **measured: object) -> None:
    print(f"\nacceptance {scenario}: " + json.dumps(measured), flush=True)


def _start_idle_host(app: Path) -> int:
    """Start a detached Host on the release's runtime as its service would, and leave it idle."""
    manifest = json.loads((app / "Contents" / seal.MANIFEST).read_bytes())
    python = app / "Contents" / manifest["resources"]["python"]
    starter = (
        "import os\n"
        "from pathlib import Path\n"
        "from feedbax.desktop.release import AppPaths, Release\n"
        "from feedbax.host import HostClient\n"
        f"release = Release.load(Path({str(app / 'Contents')!r}))\n"
        "paths = AppPaths.resolve(instance_root=release.fixture_root)\n"
        "paths.configure_studio()\n"
        "os.environ['FEEDBAX_DESKTOP_RELEASE_ROOT'] = str(release.contents)\n"
        "HostClient(paths.host, interpreter=release.resource('python')).ping()\n"
    )
    subprocess.run([python, "-I", "-B", "-c", starter], env=PLAIN_PATH, check=True, timeout=HANG_SECONDS)
    hosts = install._bundle_hosts(app)
    assert len(hosts) == 1, hosts
    return next(iter(hosts))


@pytest.mark.distribution("The launch agent of a built app asks launchd not to throttle the service and what it starts.")
def test_the_built_app_runs_as_ordinary_processes(releases):
    _, built = releases
    contents = built.directory / seal.STAGED_BUNDLE / "Contents"
    agent = json.loads((contents / seal.MANIFEST).read_bytes())["resources"]["launch_agent"]
    assert plistlib.loads((contents / agent).read_bytes())["ProcessType"] == "Interactive"


@pytest.mark.distribution(
    "Two real fixture releases install one over the other: past an idle detached Host of the first, past a new "
    "service held stopped for longer than the old 20 s health wait, and back to a ready first release with no "
    "journal, its error stating what the service wrote, when every start of the new service is killed."
)
def test_installing_a_fixture_release_over_another(releases):
    first, second = releases

    with _first_installed(first, second) as initial:
        _report("first install", seconds=round(initial.seconds, 1), release=first.name)
        host = _start_idle_host(APP)
        installed = _install(second, second)
        assert installed.returncode == 0, installed.stderr
        _ready_as(second)
        _no_journal()
        assert not install._await_exit({host}, 0), f"the first release's Host {host} is still running"
        # The install's wait for the home backend starts the new release's own Host, which ends by its idle rule.
        remaining = install._bundle_hosts(APP)
        assert host not in remaining and len(remaining) <= 1, remaining
        _report("idle Host", seconds=round(installed.seconds, 1), release=second.name)

    with _first_installed(first, second):
        continued = threading.Event()

        def hold(pid: int) -> None:
            if continued.is_set() or watch.acted:
                return
            os.kill(pid, signal.SIGSTOP)

            def resume() -> None:
                time.sleep(HOLD_SECONDS)  # real clock: the new serve stays stopped past the old 20 s health wait
                os.kill(pid, signal.SIGCONT)
                continued.set()

            threading.Thread(target=resume, daemon=True).start()

        watch = ServeWatch(_python_inode(APP), hold)
        with _watching(watch):
            started = time.monotonic()
            installed = _install(second, second)
            finished = time.monotonic()
            held_through = continued.is_set()
        assert installed.returncode == 0, installed.stderr
        assert watch.acted, "no serve of the new release was seen"
        assert held_through, "the install returned while the new serve was still held stopped"
        stopped_at = watch.acted[0][1]
        _ready_as(second)
        _no_journal()
        _report(
            "held serve", seconds=round(installed.seconds, 1), held=HOLD_SECONDS,
            stopped_after=round(stopped_at - started, 1),
            ready_after_continue=round(finished - stopped_at - HOLD_SECONDS, 1),
        )

    with _first_installed(first, second):
        logs = Path(_service("paths")["logs"])
        watch = ServeWatch(_python_inode(APP), lambda pid: os.kill(pid, signal.SIGKILL))
        with _watching(watch):
            installed = _install(second, second)
        assert installed.returncode != 0
        assert watch.acted, "no serve of the new release was seen"
        assert "failed to install" in installed.stderr and "restored" in installed.stderr, installed.stderr
        written = installed.stderr.partition("its service wrote:\n")[2].partition("; restored")[0].strip()
        if written:
            log = (logs / "studio.stderr.log").read_text(errors="replace")
            assert written.splitlines()[-1] in log, installed.stderr
        else:
            assert "its service wrote nothing to stderr" in installed.stderr, installed.stderr
        _ready_as(first)
        _no_journal()
        _report(
            "killed serve", seconds=round(installed.seconds, 1), kills=len(watch.acted),
            error=next(line for line in installed.stderr.splitlines() if "failed to install" in line)[:600],
        )
