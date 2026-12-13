"""Keep ~/Applications/Feedbax Studio.app the build of develop.

The post-merge hook runs `deploy.py detach`, which starts `deploy.py run` in its own session through
`scripts/post_merge.py`. A run sets the deploy's own checkout to develop's head and compares the key of each component
there with the installed release's. When one differs it builds a staged release from the last one it staged, keeping
the unchanged components, and installs it with `--jobs defer` once Studio is idle: no native window is open, no script
holds a window through the control socket, no job runs and no remote session is live. A later merge ends a build or a
wait for idle and starts a new run of the newest code; an installation in progress finishes first. Each run appends its
stages' seconds, and what each wait for idle was for, to `timings.jsonl` in the deploy's state folder.

`deploy.py run` is the same run in the foreground. `deploy.py inputs` prints the build inputs for a fixture build of
its own checkout. `--fixture <name>` deploys to that fixture, with its own state folder, and records failures, notices and
the hook runs it counts there instead of in the ledger, Notification Center and the shared hook record.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import post_merge  # noqa: E402
from fixture import installed as installed_fixtures  # noqa: E402
from install import COMMAND_GUARD, INSTALL_LIMIT, gui_processes  # noqa: E402
from seal import (  # noqa: E402
    FIXTURE_PREFIX, MANIFEST, PRODUCTION_BUNDLE_ID, RELEASE_SCHEMA, RUNTIME_BUNDLE, STAGED_BUNDLE, discard,
    installation_path, sha256,
)

TITLE = "Studio deploy of develop"
COMMAND = ("uv", "run", "--offline", "--no-project", "python", "desktop/deploy.py", "run")
SIGNING_TEAM = "5N6K6Y3R5N"
UV_PINS = "feedbax/desktop/venue_release.py"
JOB_RECHECK_SECONDS = 60
STALE_FIXTURE_SECONDS = 86400
UNUSED_FIXTURE_STATE_SECONDS = 86400
"""How long a fixture's state folder in the deploy's cache stays after its last use while no fixture of its name is
installed."""
BUILD_LIMIT = 5400
"""A build without a base and with a cold Cargo target; measured 200 s."""
ENVIRONMENT_LIMIT = 600
"""Installing a checkout's Bun environment, which may download packages."""
PACKAGER = ("uv", "run", "--no-project", "--with", "packaging==26.3", "python")
INSTALLER = "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); runpy.run_module('install', run_name='__main__')"
"""How the launcher's `install` runs a release's installer (`service.rs`)."""
BUILDING = ".studio-package-"
"""The prefix of `package.py build`'s unfinished stage beside its output."""


def state(fixture: str | None = None) -> Path:
    root = Path.home() / ".cache" / "feedbax-deploy"
    return root if fixture is None else root / "fixtures" / fixture


def fixture_state(name: str) -> Path:
    """The state folder `name` in the deploy's fixture cache, created if missing and marked used now."""
    folder = state(name)
    folder.mkdir(parents=True, exist_ok=True)
    os.utime(folder)
    return folder


def remove_unused_fixture_states() -> None:
    """Remove each fixture state folder unused for `UNUSED_FIXTURE_STATE_SECONDS` whose fixture is not installed."""
    folder = state() / "fixtures"
    if not folder.is_dir():
        return
    installed = {fixture.name for fixture in installed_fixtures()}
    now = time.time()
    for entry in folder.iterdir():
        if entry.name not in installed and now - entry.stat().st_mtime > UNUSED_FIXTURE_STATE_SECONDS:
            discard(entry)


@dataclass(frozen=True)
class FileLedger:
    """A fixture deploy's ledger: one JSON line per filing in its state folder."""

    path: Path

    def file(self, title: str, body: str) -> None:
        with self.path.open("a") as ledger:
            ledger.write(json.dumps({"title": title, "body": body, "time": time.time()}) + "\n")


def job(fixture: str | None = None) -> post_merge.Job:
    if fixture is None:
        return post_merge.Job(TITLE, state(), COMMAND)
    folder = fixture_state(fixture)
    return post_merge.Job(
        f"{TITLE} to fixture {fixture}", folder, (*COMMAND, "--fixture", fixture), FileLedger(folder / "ledger.jsonl"),
        folder / "hooks.jsonl",
    )


@dataclass(frozen=True)
class Inputs:
    """What a build takes from outside its checkout."""

    signing_identity: str
    numerical_manifest: Path
    studio_uv: Path

    @classmethod
    def resolve(cls, checkout: Path, cache: Path) -> Inputs:
        pins = _uv_pins(checkout)
        return cls(
            _signing_identity(), _numerical_manifest(checkout, cache),
            _uv_binary(cache, pins, "aarch64-apple-darwin", pins["UV_MACOS_SHA256"]),
        )

    def arguments(self) -> tuple[str | Path, ...]:
        return (
            "--numerical-manifest", self.numerical_manifest, "--studio-uv", self.studio_uv, "--signing-identity", self.signing_identity,
        )


def _uv_pins(checkout: Path) -> dict[str, str]:
    """The pinned uv version, release URL and macOS digest, read from their module without importing Feedbax."""
    module = ast.parse((checkout / UV_PINS).read_text())
    return {
        statement.targets[0].id: statement.value.value for statement in module.body
        if isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Name)
        and statement.targets[0].id in ("UV_VERSION", "UV_URL", "UV_MACOS_SHA256")
    }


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


def _numerical_manifest(checkout: Path, cache: Path) -> Path:
    output = subprocess.check_output(
        [*PACKAGER, checkout / "desktop" / "package.py", "wheels", "--cache", cache / "wheels"],
        cwd=checkout, text=True, timeout=900,
    )
    return Path(output.strip().splitlines()[-1])


def _uv_binary(cache: Path, pins: dict[str, str], target: str, digest: str) -> Path:
    version = pins["UV_VERSION"]
    binary = cache / "uv" / version / target / "uv"
    if not (binary.is_file() and sha256(binary) == digest):
        _download_uv(binary, pins["UV_URL"].format(version=version, target=target), version, target, digest)
    for other in (cache / "uv").iterdir():
        if other.name != version:
            discard(other)
    return binary


def _download_uv(binary: Path, url: str, version: str, target: str, digest: str) -> None:
    binary.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=binary.parent) as directory:
        archive = Path(directory) / "uv.tar.gz"
        subprocess.run(
            ["/usr/bin/curl", "--fail", "--location", "--silent", "--show-error", "--output", archive, url],
            check=True, timeout=600,
        )
        with tarfile.open(archive) as package:
            package.extract(f"uv-{target}/uv", directory, filter="data")
        extracted = Path(directory) / f"uv-{target}" / "uv"
        if sha256(extracted) != digest:
            raise RuntimeError(f"the uv {version} release does not match the qualified {target} binary")
        extracted.replace(binary)


@dataclass(frozen=True)
class Source:
    """The deploy's checkout at a run's commit, with what a build of it takes."""

    checkout: Path
    inputs: Inputs
    build_number: str


@dataclass(frozen=True)
class Release:
    """A staged release: the signed bundle, its receipt and its build record."""

    directory: Path

    @property
    def bundle(self) -> Path:
        return self.directory / STAGED_BUNDLE

    @property
    def receipt(self) -> dict:
        return json.loads((self.directory / "receipt.json").read_bytes())

    @property
    def build(self) -> dict:
        return json.loads((self.directory / "build.json").read_bytes())

    @property
    def commit(self) -> str:
        return self.build["commit"]


class Machine(Protocol):
    """The machine-facing steps of a deploy."""

    def prepare(self, run: post_merge.Run) -> Source: ...

    def keys(self, source: Source) -> dict[str, str]: ...

    def installed(self) -> dict[str, str] | None:
        """The key of each component of the installed release; None without one of this schema."""
        ...

    def staged(self) -> Release | None:
        """The last release this deploy staged."""
        ...

    def build(self, run: post_merge.Run, source: Source, base: Release | None) -> Release | None:
        """Stage the release of `source`, keeping what `base` shares with it; None when a later request ended it."""
        ...

    def gui(self) -> list[int]: ...

    def install(self, release: Release) -> dict: ...

    def notify(self, message: str) -> None: ...


class Effects:
    """The deploy's machine: its state folder, its checkout and the installed release it replaces."""

    def __init__(self, folder: Path, fixture: str | None = None) -> None:
        self.folder = folder
        self.fixture = fixture
        self.releases = folder / "releases"
        self.runtime = folder / "runtime"
        """The build's copy of the runtime at a fixed path, one per runtime key."""
        self.app = installation_path(PRODUCTION_BUNDLE_ID if fixture is None else FIXTURE_PREFIX + fixture)

    def prepare(self, run: post_merge.Run) -> Source:
        checkout = run.checkout(self.folder / "checkout")
        for environment in ("web", "desktop"):
            subprocess.run(
                ["bun", "install", "--frozen-lockfile", "--silent"], cwd=checkout / environment, check=True,
                timeout=ENVIRONMENT_LIMIT,
            )
        count = subprocess.check_output(["git", "rev-list", "--count", run.commit], cwd=checkout, text=True, timeout=30)
        return Source(checkout, Inputs.resolve(checkout, self.folder), count.strip())

    def _package(self, source: Source, action: str, *arguments: str | Path) -> list[str | Path]:
        return [
            *PACKAGER, source.checkout / "desktop" / "package.py", action, "--build-number", source.build_number,
            *(("--fixture-name", self.fixture) if self.fixture else ()), *source.inputs.arguments(), *arguments,
        ]

    def keys(self, source: Source) -> dict[str, str]:
        return json.loads(subprocess.check_output(
            self._package(source, "keys"), cwd=source.checkout, text=True, timeout=COMMAND_GUARD,
        ))

    def installed(self) -> dict[str, str] | None:
        path = self.app / "Contents" / MANIFEST
        if not path.is_file():
            return None
        manifest = json.loads(path.read_bytes())
        if manifest.get("schema") != RELEASE_SCHEMA:
            return None
        return {name: component["key"] for name, component in manifest["components"].items()}

    def staged(self) -> Release | None:
        found = [Release(entry) for entry in self.releases.iterdir() if (entry / "build.json").is_file()] \
            if self.releases.is_dir() else []
        return max(found, key=lambda release: (release.directory / "build.json").stat().st_mtime, default=None)

    def build(self, run: post_merge.Run, source: Source, base: Release | None) -> Release | None:
        self.releases.mkdir(parents=True, exist_ok=True)
        keep = base.directory if base is not None else None
        for entry in self.releases.iterdir():
            if entry != keep:
                discard(entry)
        output = self.releases / run.commit
        result = run.command(
            self._package(
                source, "build", "--output", output, "--native-timeout", "3600", "--runtime-cache", self.runtime,
                *(("--base", base.directory) if base is not None else ()),
            ),
            timeout=BUILD_LIMIT, cwd=source.checkout,
        )
        if isinstance(result, post_merge.Superseded):
            for entry in self.releases.iterdir():
                if entry.name.startswith(BUILDING):
                    discard(entry)
            return None
        if isinstance(result, post_merge.TimedOut):
            raise RuntimeError(f"the build of {run.commit[:8]} did not finish within {BUILD_LIMIT} s")
        if result.returncode != 0:
            raise RuntimeError(f"the build of {run.commit[:8]} exited with {result.returncode}; see the log")
        if keep is not None:
            discard(keep)
        return Release(output)

    def gui(self) -> list[int]:
        return gui_processes(self.app) if self.app.exists() else []

    def install(self, release: Release) -> dict:
        """Run the staged release's own installer, which never moves it, as its launcher's `install` runs it.

        The installer runs on the build's copy of the release's runtime instead of the staged bundle's: macOS scans
        the runtime the first time its Python runs at a new path, and every staged release has a new path.
        """
        contents = release.bundle / "Contents"
        manifest = json.loads((contents / MANIFEST).read_bytes())
        python = self.runtime / manifest["components"]["runtime"]["key"] / Path(
            manifest["resources"]["python"],
        ).relative_to(RUNTIME_BUNDLE)
        output = subprocess.run(
            [python, "-I", "-B", "-c", INSTALLER, contents / manifest["resources"]["installer"],
             "install", "--release", release.directory, "--jobs", "defer"],
            env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin"}, check=True, capture_output=True, text=True,
            timeout=INSTALL_LIMIT + COMMAND_GUARD,
        )
        return json.loads(output.stdout.strip().splitlines()[-1])

    def notify(self, message: str) -> None:
        if self.fixture is not None:
            with (self.folder / "notices.jsonl").open("a") as notices:
                notices.write(json.dumps({"message": message, "time": time.time()}) + "\n")
            return
        script = f"display notification {json.dumps(message)} with title \"Feedbax Studio\""
        subprocess.run(["/usr/bin/osascript", "-e", script], check=False, timeout=10)


@dataclass
class Timings:
    """One line of `timings.jsonl`: what a run did, the seconds of each stage, and what each wait was for."""

    commit: str
    seconds: dict[str, float] = field(default_factory=dict)
    waits: list[dict[str, object]] = field(default_factory=list)
    start: float = field(default_factory=time.monotonic)

    @contextmanager
    def __call__(self, stage: str) -> Iterator[None]:
        start = time.monotonic()
        try:
            yield
        finally:
            self.seconds[stage] = round(self.seconds.get(stage, 0.0) + time.monotonic() - start, 2)

    @contextmanager
    def wait(self, subject: str) -> Iterator[None]:
        """Time a wait for `subject`, a phrase such as "when you quit Studio", as a stage and on its own."""
        start = time.monotonic()
        try:
            with self("wait"):
                yield
        finally:
            self.waits.append({"for": subject, "seconds": round(time.monotonic() - start, 2)})

    def write(self, folder: Path, outcome: str, **record: object) -> None:
        line = {
            "commit": self.commit, "time": time.time(), "outcome": outcome, "seconds": self.seconds,
            "total_seconds": round(time.monotonic() - self.start, 2), **record,
        }
        if self.waits:
            line["waits"] = self.waits
        with (folder / "timings.jsonl").open("a") as timings:
            timings.write(json.dumps(line, sort_keys=True) + "\n")


def current(installed: dict[str, str] | None, keys: dict[str, str]) -> bool:
    """Whether the installed release has every component of `keys`; the release component carries the commit."""
    return installed is not None and all(
        installed.get(name) == key for name, key in keys.items() if name != "release"
    )


def reconcile(run: post_merge.Run, machine: Machine) -> None:
    """Install the build of the run's commit unless the installed release has its components."""
    timings = Timings(run.commit)
    folder = run.job.state
    with timings("prepare"):
        source = machine.prepare(run)
    with timings("keys"):
        keys = machine.keys(source)
    if current(machine.installed(), keys):
        timings.write(folder, "current")
        return
    release = machine.staged()
    if release is None or release.commit != run.commit:
        with timings("build"):
            release = machine.build(run, source, release)
        if release is None:
            timings.write(folder, "superseded")
            return
    record = release.build
    built = {"built": record["built"], "build": record["seconds"]}
    outcome = _install_when_idle(run, machine, release, timings)
    if outcome is None:
        timings.write(folder, "superseded", **built)
        return
    timings.write(folder, "installed", install=outcome["seconds"], **built)


def _install_when_idle(run: post_merge.Run, machine: Machine, release: Release, timings: Timings) -> dict | None:
    """Install `release` once no window is open, native or held by a script, and no job or remote session is live; None
    if a request ends the wait. A wait on a script's window ends early when its process exits."""
    notified = None
    while not run.requested():
        if windows := machine.gui():
            subject = "when you quit Studio"
            message = f"Build {release.commit[:8]} of develop installs {subject}."
            if notified != message:
                machine.notify(message)
                notified = message
            with timings.wait(subject):
                run.wait(None, windows)
            continue
        try:
            with timings("install"):
                outcome = machine.install(release)
        except subprocess.CalledProcessError:
            if machine.gui():
                continue
            raise
        if outcome["status"] == "installed":
            return outcome
        if outcome["status"] != "deferred":
            raise RuntimeError(f"the Studio installer returned {outcome}")
        subject = _awaited(outcome)
        message = f"Build {release.commit[:8]} of develop installs {subject}."
        if notified != message:
            machine.notify(message)
            notified = message
        with timings.wait(subject):
            run.wait(JOB_RECHECK_SECONDS, [window["pid"] for window in outcome.get("windows", ())])
    return None


def _awaited(outcome: dict) -> str:
    """What a deferred install waits for: the scripts holding windows, the remote sessions by the start of their ids,
    or the active runs."""
    if windows := outcome.get("windows"):
        return "when " + " and ".join(
            f"{window['client']} (pid {window['pid']}) closes {window['project'] or 'its window'}" for window in windows
        )
    if sessions := outcome["jobs"].get("remote"):
        return "when remote sessions " + ", ".join(session[:8] for session in sessions) + " close"
    return "when the active runs finish"


def _notifying(machine: Machine, work: Callable[[post_merge.Run], None]) -> Callable[[post_merge.Run], None]:
    def run(run: post_merge.Run) -> None:
        try:
            work(run)
        except Exception:
            machine.notify("Installing the develop build failed; see the ledger.")
            raise

    return run


def _warn_stale_fixtures() -> None:
    for fixture in installed_fixtures():
        if fixture.age_seconds > STALE_FIXTURE_SECONDS:
            print(f"warning: fixture {fixture.name} has been installed for {fixture.age_seconds / 3600:.0f} h; "
                  f"its session removes it with `desktop/fixture.py remove {fixture.name}`", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", nargs="?", choices=("run", "detach", "inputs"), default="run")
    parser.add_argument("--fixture", help="deploy to this fixture instead of the installed app")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    if args.action == "inputs":
        inputs = Inputs.resolve(here.parent, state())
        for name, value in (
            ("STUDIO_SIGNING_IDENTITY", inputs.signing_identity),
            ("STUDIO_NUMERICAL_MANIFEST", inputs.numerical_manifest),
            ("STUDIO_MACOS_UV", inputs.studio_uv),
        ):
            print(f"export {name}={shlex.quote(str(value))}")
        return
    deploy = job(args.fixture)
    if args.action == "detach":
        post_merge.trigger(deploy, Path.cwd())
        return
    if args.fixture is None:
        _warn_stale_fixtures()
        remove_unused_fixture_states()
    machine = Effects(deploy.state, args.fixture)
    outcome = post_merge.serve(
        deploy, post_merge.repository(here), _notifying(machine, lambda run: reconcile(run, machine)),
    )
    print(outcome, flush=True)
    if isinstance(outcome, post_merge.Failed):
        sys.exit(1)


if __name__ == "__main__":
    main()
