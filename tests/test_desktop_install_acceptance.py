"""Install one real fixture build over another, under the conditions that broke the deploys of [issue:ebf2414].

Both releases are fixture `accept`, built from HEAD with build numbers 1 and 2. `FEEDBAX_ACCEPTANCE_FIRST_RELEASE`
names a release directory (archive and receipt) to install first instead, such as a build of the commit before a
change to the installer, so that the test also retires a launcher from before the change. Builds are kept in
`~/.cache/feedbax-acceptance` by commit and build number, and reused while the app's inputs are unchanged. Releases are signed with deploy's identity: launchd
refuses to start an ad-hoc signed background item registered again over an earlier one. Run with `-s` to see the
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
import signal
import subprocess
import sys
import tempfile
import threading
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "desktop"))
install = importlib.import_module("install")
seal = importlib.import_module("seal")

FIXTURE = "accept"
CACHE = Path.home() / ".cache" / "feedbax-acceptance"
HOLD_SECONDS = 25.0
"""How long the new `serve` is held stopped; beyond the 20 s health wait that failed aab74387."""
POLL_SECONDS = 0.05
PLAIN_PATH = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin"}


@dataclass(frozen=True)
class Release:
    directory: Path

    @property
    def archive(self) -> Path:
        return self.directory / "Feedbax-Studio-macos-arm64.zip"

    @property
    def receipt(self) -> dict:
        return json.loads((self.directory / "receipt.json").read_bytes())

    @property
    def name(self) -> str:
        return f"{self.receipt['source_commit'][:8]} build {self.directory.name.rpartition('-')[2]}"


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, timeout=30).strip()


def _build(build_number: int) -> Release:
    """Build fixture `accept` from HEAD, or reuse a build of a commit with the same app inputs."""
    deploy = importlib.import_module("deploy")
    if _git("status", "--porcelain"):
        pytest.fail("the acceptance builds its releases from HEAD and needs a clean checkout")
    for built in sorted((CACHE / "releases").glob(f"*-{build_number}")):
        commit = built.name.rpartition("-")[0]
        same = subprocess.run(
            ["git", "diff", "--quiet", commit, "HEAD", "--", *deploy.APP_INPUTS], cwd=ROOT, timeout=30,
        ).returncode == 0
        if same and (built / "receipt.json").is_file():
            return Release(built)
    release = Release(CACHE / "releases" / f"{_git('rev-parse', 'HEAD')}-{build_number}")
    if release.directory.exists():
        install._discard_stage(release.directory)
    inputs = deploy.Inputs.resolve(ROOT, CACHE / "inputs")
    package = ROOT / "desktop" / "package.py"
    subprocess.run([*deploy.PACKAGER, package, "native", "--timeout", "3600"], cwd=ROOT, check=True, timeout=3700)
    subprocess.run(
        [*deploy.PACKAGER, package, "bundle", "--output", release.directory, "--build-number", str(build_number),
         "--fixture-name", FIXTURE, "--numerical-manifest", inputs.numerical_manifest,
         "--runpod-uv", inputs.runpod_uv, "--studio-uv", inputs.studio_uv,
         "--signing-identity", inputs.signing_identity],
        cwd=ROOT, check=True, timeout=1800,
    )
    return release


@pytest.fixture(scope="module")
def releases() -> tuple[Release, Release]:
    given = os.environ.get("FEEDBAX_ACCEPTANCE_FIRST_RELEASE")
    first = Release(Path(given)) if given else _build(1)
    second = _build(2)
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
        capture_output=True, timeout=install.UNINSTALL_LIMIT,
    )
    assert not APP.parent.exists(), f"fixture {FIXTURE} was not removed"


@dataclass
class Installed:
    returncode: int
    stdout: str
    stderr: str
    seconds: float


def _install(release: Release, installer: Release) -> Installed:
    """Install with `installer`'s installer, from an unpacked copy that Launch Services never sees."""
    with tempfile.TemporaryDirectory(prefix="feedbax-acceptance-") as directory:
        unpack = Path(directory)
        subprocess.run(
            ["/usr/bin/ditto", "-x", "-k", installer.archive, unpack], check=True, timeout=install.UNPACK_GUARD,
        )
        launcher = (unpack / seal.APP_NAME).rename(unpack / "Feedbax Studio") / "Contents" / seal.LAUNCHER
        started = time.monotonic()
        result = subprocess.run(
            [launcher, "install", "--archive", release.archive, "--receipt", release.directory / "receipt.json",
             "--jobs", "defer"],
            capture_output=True, text=True, timeout=install.INSTALL_LIMIT + install.COMMAND_GUARD,
        )
        seconds = time.monotonic() - started
        install._discard_stage(unpack)
    return Installed(result.returncode, result.stdout, result.stderr, seconds)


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
        ["/usr/sbin/lsof", "-a", "-p", str(pid), "-d", "txt", "-Fi"], capture_output=True, text=True, timeout=30,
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
            rows = subprocess.check_output(["/bin/ps", "-axww", "-o", "pid=,command="], text=True, timeout=30)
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
        thread.join(30)


def _ready_as(release: Release) -> dict:
    health = _service("health", "--wait", "30")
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
    subprocess.run([python, "-I", "-B", "-c", starter], env=PLAIN_PATH, check=True, timeout=120)
    hosts = install._bundle_hosts(app)
    assert len(hosts) == 1, hosts
    return next(iter(hosts))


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
        assert not install._bundle_hosts(APP)
        _report("idle Host", seconds=round(installed.seconds, 1), release=second.name)

    with _first_installed(first, second):
        continued = threading.Event()

        def hold(pid: int) -> None:
            if continued.is_set() or watch.acted:
                return
            os.kill(pid, signal.SIGSTOP)

            def resume() -> None:
                time.sleep(HOLD_SECONDS)
                os.kill(pid, signal.SIGCONT)
                continued.set()

            threading.Thread(target=resume, daemon=True).start()

        watch = ServeWatch(_python_inode(APP), hold)
        with _watching(watch):
            started = time.monotonic()
            installed = _install(second, second)
            finished = time.monotonic()
        assert installed.returncode == 0, installed.stderr
        assert watch.acted, "no serve of the new release was seen"
        stopped_at = watch.acted[0][1]
        assert continued.is_set() and finished > stopped_at + HOLD_SECONDS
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
