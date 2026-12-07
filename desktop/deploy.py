"""Keep ~/Applications/Feedbax Studio.app the build of develop.

`deploy.py` reconciles once in the foreground. `deploy.py detach` starts the same reconciliation
in its own session, logging to the deploy cache and filing failures in the ledger; the post-merge
hook runs it. `deploy.py inputs` prints the build inputs for a fixture build of its own checkout.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import select
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from fixture import installed as installed_fixtures
from install import COMMAND_GUARD, INSTALL_LIMIT, UNPACK_GUARD, _discard_stage, gui_processes
from seal import APP_NAME, LAUNCHER, MANIFEST, PRODUCTION_BUNDLE_ID, installation_path, sha256

BRANCH = "refs/heads/develop"
APP_INPUTS = ("feedbax", "web", "desktop", "vendor/window-shell", "pyproject.toml", "uv.lock", ".python-version")
SIGNING_TEAM = "5N6K6Y3R5N"
UV_URL = "https://github.com/astral-sh/uv/releases/download/{version}/uv-{target}.tar.gz"
JOB_RECHECK_SECONDS = 60
STALE_FIXTURE_SECONDS = 86400
FAILURE_TITLE = "Studio deploy of develop failed"
PACKAGER = ("uv", "run", "--no-project", "--with", "packaging==26.3", "python")
UNPACKED = "Feedbax Studio"


def state() -> Path:
    return Path.home() / ".cache" / "feedbax-deploy"


def repository() -> Path:
    common = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=Path(__file__).resolve().parent, text=True, timeout=10,
    )
    return Path(common.strip()).parent


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=root, text=True, timeout=30).strip()


@dataclass(frozen=True)
class Release:
    commit: str
    directory: Path

    @property
    def archive(self) -> Path:
        return self.directory / "Feedbax-Studio-macos-arm64.zip"

    @property
    def receipt(self) -> Path:
        return self.directory / "receipt.json"


@dataclass(frozen=True)
class Inputs:
    signing_identity: str
    numerical_manifest: Path
    runpod_uv: Path
    studio_uv: Path

    @classmethod
    def resolve(cls, root: Path, cache: Path) -> Inputs:
        from feedbax.desktop.venue_release import UV_MACOS_SHA256, UV_SHA256

        return cls(
            _signing_identity(), _numerical_manifest(root, cache),
            _uv_binary(cache, "x86_64-unknown-linux-gnu", UV_SHA256),
            _uv_binary(cache, "aarch64-apple-darwin", UV_MACOS_SHA256),
        )


def package(root: Path, output: Path, inputs: Inputs, build_number: str, fixture: str | None = None) -> None:
    """Build the native resources and bundle the release of `root`'s checkout into `output`."""
    packager = root / "desktop" / "package.py"
    subprocess.run([*PACKAGER, packager, "native", "--timeout", "3600"], cwd=root, check=True, timeout=3700)
    subprocess.run(
        [*PACKAGER, packager, "bundle", "--output", output, "--build-number", build_number,
         *(("--fixture-name", fixture) if fixture else ()),
         "--numerical-manifest", inputs.numerical_manifest, "--runpod-uv", inputs.runpod_uv,
         "--studio-uv", inputs.studio_uv, "--signing-identity", inputs.signing_identity],
        cwd=root, check=True, timeout=1800,
    )


def _signing_identity() -> str:
    """Return the fingerprint of the one valid Apple Development identity of the declared team."""
    valid = dict(re.findall(
        r'^\s*\d+\) ([0-9A-F]{40}) "(Apple Development: [^"\n]+)"',
        subprocess.check_output(["security", "find-identity", "-v", "-p", "codesigning"], text=True, timeout=10),
        re.M,
    ))
    certificates = subprocess.check_output(
        ["security", "find-certificate", "-a", "-Z", "-p", "-c", "Apple Development:"], text=True, timeout=10,
    )
    matches = set()
    for fingerprint, pem in re.findall(
        r"^SHA-1 hash: ([0-9A-F]{40})\n(-----BEGIN CERTIFICATE-----.+?-----END CERTIFICATE-----)",
        certificates, re.M | re.S,
    ):
        if fingerprint not in valid:
            continue
        subject = subprocess.run(
            ["openssl", "x509", "-noout", "-subject"], input=pem, capture_output=True, text=True,
            check=True, timeout=10,
        ).stdout
        if re.search(rf"\bOU\s*=\s*{SIGNING_TEAM}\b", subject):
            matches.add(fingerprint)
    if len(matches) != 1:
        raise RuntimeError(
            f"expected one valid Apple Development identity for team {SIGNING_TEAM}, found {len(matches)}",
        )
    return matches.pop()


def _numerical_manifest(root: Path, cache: Path) -> Path:
    output = subprocess.check_output(
        [*PACKAGER, root / "desktop" / "package.py", "wheels", "--cache", cache / "wheels"],
        cwd=root, text=True, timeout=900,
    )
    return Path(output.strip().splitlines()[-1])


def _uv_binary(cache: Path, target: str, digest: str) -> Path:
    from feedbax.desktop.venue_release import UV_VERSION

    binary = cache / "uv" / UV_VERSION / target / "uv"
    if binary.is_file() and sha256(binary) == digest:
        return binary
    binary.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=binary.parent) as directory:
        archive = Path(directory) / "uv.tar.gz"
        subprocess.run(
            ["/usr/bin/curl", "--fail", "--location", "--silent", "--show-error", "--output", archive,
             UV_URL.format(version=UV_VERSION, target=target)],
            check=True, timeout=600,
        )
        with tarfile.open(archive) as package:
            package.extract(f"uv-{target}/uv", directory, filter="data")
        extracted = Path(directory) / f"uv-{target}" / "uv"
        if sha256(extracted) != digest:
            raise RuntimeError(f"the uv {UV_VERSION} release does not match the qualified {target} binary")
        extracted.replace(binary)
    return binary


class Effects:
    """The machine-facing steps of a deployment."""

    def __init__(self, root: Path, cache: Path) -> None:
        self.root = root
        self.cache = cache
        self.app = installation_path(PRODUCTION_BUNDLE_ID)

    def target(self) -> str:
        return git(self.root, "rev-parse", f"{BRANCH}^{{commit}}")

    def installed(self) -> str | None:
        manifest = self.app / "Contents" / MANIFEST
        return json.loads(manifest.read_bytes())["source_commit"] if manifest.is_file() else None

    def current(self, installed: str, target: str) -> bool:
        known = subprocess.run(
            ["git", "cat-file", "-e", f"{installed}^{{commit}}"], cwd=self.root, capture_output=True, timeout=10,
        )
        if known.returncode != 0:
            return False
        changed = subprocess.run(
            ["git", "diff", "--quiet", installed, target, "--", *APP_INPUTS], cwd=self.root, timeout=30,
        )
        if changed.returncode not in (0, 1):
            changed.check_returncode()
        return changed.returncode == 0

    def build(self, target: str) -> Release:
        head = git(self.root, "rev-parse", "HEAD")
        if head != target:
            raise RuntimeError(f"the repository root {self.root} is at {head[:8]}, not develop's {target[:8]}")
        release = Release(target, self.cache / "releases" / target)
        if release.receipt.is_file():
            return release
        if release.directory.exists():
            _discard_stage(release.directory)
        package(
            self.root, release.directory, Inputs.resolve(self.root, self.cache),
            git(self.root, "rev-list", "--count", target),
        )
        return release

    def gui(self) -> list[int]:
        return gui_processes(self.app) if self.app.exists() else []

    def install(self, release: Release) -> dict:
        """Run the release's own installer from an unpacked copy that Launch Services never sees."""
        unpack = self.cache / "unpack"
        if unpack.exists():
            _discard_stage(unpack)
        unpack.mkdir(parents=True)
        try:
            subprocess.run(["/usr/bin/ditto", "-x", "-k", release.archive, unpack], check=True, timeout=UNPACK_GUARD)
            # Executing a program inside a folder named *.app registers that folder with Launch Services.
            launcher = (unpack / APP_NAME).rename(unpack / UNPACKED) / "Contents" / LAUNCHER
            output = subprocess.run(
                [launcher, "install", "--archive", release.archive, "--receipt", release.receipt, "--jobs", "defer"],
                check=True, capture_output=True, text=True, timeout=INSTALL_LIMIT + COMMAND_GUARD,
            )
        finally:
            _discard_stage(unpack)
        outcome = json.loads(output.stdout.strip().splitlines()[-1])
        if outcome["status"] == "installed":
            for retired in (self.cache / "releases").iterdir():
                if retired != release.directory:
                    _discard_stage(retired)
        return outcome

    def notify(self, message: str) -> None:
        script = f"display notification {json.dumps(message)} with title \"Feedbax Studio\""
        subprocess.run(["/usr/bin/osascript", "-e", script], check=False, timeout=10)


def _await(cache: Path, pids: Sequence[int], timeout: float | None) -> None:
    """Return when a process exits, a newer deploy is requested, or the timeout passes."""
    queue = select.kqueue()
    directory = os.open(cache, os.O_RDONLY)
    try:
        events = [select.kevent(directory, select.KQ_FILTER_VNODE, select.KQ_EV_ADD | select.KQ_EV_CLEAR,
                                select.KQ_NOTE_WRITE)]
        queue.control(events, 0, 0)
        for pid in pids:
            try:
                queue.control([select.kevent(pid, select.KQ_FILTER_PROC, select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                                             select.KQ_NOTE_EXIT)], 0, 0)
            except ProcessLookupError:
                return
        if (cache / "pending").exists():
            return
        queue.control(None, 1, timeout)
    finally:
        os.close(directory)
        queue.close()


def _install_when_settled(effects: Effects, release: Release, cache: Path) -> bool:
    """Install the release once Studio is closed and no runs are active; False if superseded."""
    notified = False
    while True:
        if (cache / "pending").exists():
            return False
        if windows := effects.gui():
            if not notified:
                effects.notify(f"Build {release.commit[:8]} of develop installs when you quit Studio.")
                notified = True
            _await(cache, windows, None)
            continue
        try:
            outcome = effects.install(release)
        except subprocess.CalledProcessError:
            if effects.gui():
                continue
            raise
        if outcome["status"] == "installed":
            return True
        if outcome["status"] != "deferred":
            raise RuntimeError(f"the Studio installer returned {outcome}")
        if not notified:
            effects.notify(f"Build {release.commit[:8]} of develop installs when the active runs finish.")
            notified = True
        _await(cache, (), JOB_RECHECK_SECONDS)


def _reconcile(effects: Effects, cache: Path) -> str:
    while True:
        (cache / "pending").unlink(missing_ok=True)
        target = effects.target()
        installed = effects.installed()
        if installed is not None and effects.current(installed, target):
            return installed
        try:
            release = effects.build(target)
        except subprocess.CalledProcessError:
            if effects.target() != target:
                continue
            raise
        if _install_when_settled(effects, release, cache):
            return target


@contextmanager
def _lock(cache: Path) -> Iterator[bool]:
    descriptor = os.open(cache / "deploy.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True
    finally:
        os.close(descriptor)


def deploy(effects: Effects, cache: Path) -> str | None:
    """Reconcile the installed app toward develop; None when a running deploy takes over the request."""
    cache.mkdir(parents=True, exist_ok=True)
    while True:
        with _lock(cache) as held:
            if not held:
                (cache / "pending").touch()
                return None
            commit = _reconcile(effects, cache)
        if not (cache / "pending").exists():
            return commit


def _report_failure(error: BaseException, log: Path) -> None:
    mandible = shutil.which("mandible") or str(Path.home() / ".local" / "bin" / "mandible")
    detail = getattr(error, "stderr", None) or ""
    body = f"`desktop/deploy.py` failed: `{error}`\n\n{detail[-3000:]}\n\nLog: `{log}`".strip()
    found = json.loads(subprocess.check_output(
        [mandible, "issue", "search", "Studio", "deploy", "develop", "failed", "--repo", "feedbax",
         "--status", "open", "--json"], text=True, timeout=30,
    ))
    existing = [row["display_id"] for row in found if row["title"] == FAILURE_TITLE]
    if existing:
        subprocess.run([mandible, "issue", "comment", "add", existing[0], "-m", body], check=True, timeout=30)
    else:
        subprocess.run(
            [mandible, "issue", "new", "-t", FAILURE_TITLE, "-m", body, "--kind", "bug", "--project", "feedbax"],
            check=True, timeout=30,
        )


def _warn_stale_fixtures() -> None:
    stale = [fixture for fixture in installed_fixtures() if fixture.age_seconds > STALE_FIXTURE_SECONDS]
    for fixture in stale:
        print(f"warning: fixture {fixture.name} has been installed for {fixture.age_seconds / 3600:.0f} h; "
              f"its session removes it with `desktop/fixture.py remove {fixture.name}`", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", nargs="?", choices=("run", "detach", "inputs"), default="run")
    parser.add_argument("--report", action="store_true", help="file a failure in the ledger instead of raising")
    args = parser.parse_args()
    root, cache = repository(), state()
    cache.mkdir(parents=True, exist_ok=True)
    if args.action == "inputs":
        inputs = Inputs.resolve(Path(__file__).resolve().parents[1], cache)
        for name, value in (
            ("STUDIO_SIGNING_IDENTITY", inputs.signing_identity),
            ("STUDIO_NUMERICAL_MANIFEST", inputs.numerical_manifest),
            ("STUDIO_RUNPOD_UV", inputs.runpod_uv),
            ("STUDIO_MACOS_UV", inputs.studio_uv),
        ):
            print(f"export {name}={shlex.quote(str(value))}")
        return
    if args.action == "detach":
        merged = subprocess.run(
            ["git", "symbolic-ref", "-q", "HEAD"], cwd=Path.cwd(), capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        if merged != BRANCH or Path.cwd().resolve() != root.resolve():
            return
        log = cache / "deploy.log"
        with log.open("ab") as output:
            subprocess.Popen(
                ["uv", "run", "--offline", "--project", root, "python", root / "desktop" / "deploy.py", "run",
                 "--report"],
                cwd=root, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
                env={name: value for name, value in os.environ.items() if not name.startswith("GIT_")},
            )
        return
    _warn_stale_fixtures()
    try:
        commit = deploy(Effects(root, cache), cache)
    except Exception as error:
        if not args.report:
            raise
        print(f"deploy failed: {error!r}\n{getattr(error, 'stderr', None) or ''}", file=sys.stderr, flush=True)
        _report_failure(error, cache / "deploy.log")
        Effects(root, cache).notify("Installing the develop build failed; see the ledger.")
        sys.exit(1)
    if commit is None:
        print("a running deploy will install the newest develop", flush=True)
    else:
        print(f"{installation_path(PRODUCTION_BUNDLE_ID)} is the build of {commit[:8]}", flush=True)


if __name__ == "__main__":
    main()
