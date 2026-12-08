"""Build a signed, relocatable macOS Studio release from a clean commit, starting from an earlier staged release.

A staged release is a directory holding the signed bundle, named `Feedbax Studio` rather than `*.app`, beside its
`receipt.json` and the `build.json` that records the seconds of each stage. The bundle is a set of components (see
`seal.COMPONENTS`); a build clones its base and rebuilds only the components whose keys differ from the base's, and
feedbax, venue and release, which carry the commit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import plistlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from email.parser import BytesParser
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

from packaging.markers import Marker
from packaging.requirements import Requirement
from packaging.tags import compatible_tags, cpython_tags, mac_platforms
from packaging.utils import canonicalize_name, parse_wheel_filename

from seal import (
    APP_NAME,
    BACKGROUND_APP,
    BACKGROUND_EXECUTABLE,
    BACKGROUND_NAME,
    BACKGROUND_PROGRAM,
    COMPONENTS,
    CONTROL_SOCKET,
    FIXTURE_PREFIX,
    LAUNCHER,
    MANIFEST,
    PACKAGES,
    PRODUCTION_BUNDLE_ID,
    RELEASE_SCHEMA,
    RUNTIME_BUNDLE,
    RUNTIME_IDENTIFIER,
    RUNTIME_PYTHON,
    SOCKET_ADDRESS_LIMIT,
    STAGED_BUNDLE,
    allow_owner_write,
    background_identifier,
    clone,
    components_records,
    component_roots,
    discard,
    fixture_root,
    json_bytes,
    resolve_identity,
    seal,
    sha256,
    verify,
)

ROOT = Path(__file__).resolve().parents[1]
STUDIO_SOURCE = "web"
TARGET = "aarch64-apple-darwin"
MINIMUM_MACOS = "14.0"
PYTHON_VERSION = (ROOT / ".python-version").read_text().strip()
PYTHON_MINOR_VERSION = PYTHON_VERSION.rpartition(".")[0]
PYTHON = f"{RUNTIME_PYTHON}/bin/python{PYTHON_MINOR_VERSION}"
PYTHON_ARCHIVE = f"cpython-{PYTHON_VERSION}+20250311-{TARGET}-install_only.tar.gz"
PYTHON_URL = f"https://github.com/astral-sh/python-build-standalone/releases/download/20250311/{PYTHON_ARCHIVE}"
PYTHON_SHA256 = "652e90aeaef68e9c726f883a4c160bbbff205403de68ab2c56fced267c9a652d"
TAURI = ("bun", "run", "tauri")
EXTRAS = ("web", "analysis", "training", "mjx")
MJX_WHEELS = frozenset({"jax", "jaxlib", "mujoco-core", "mujoco-mjx"})
LOCKED_BUILD_INPUTS = (
    "desktop/src-tauri", "desktop/shell", "desktop/bun.lock", "desktop/package.json",
    "web/public/icon.svg",
)
WINDOW_SHELL = "vendor/window-shell"
WHEEL_SCHEMA = "feedbax.desktop.wheels.v1"
BUILD_SCHEMA = "feedbax.desktop.build.v1"
BUILD_CODE = ("desktop/package.py", "desktop/seal.py")
"""The build's own code, an input of every component."""
FEEDBAX_INPUTS = ("feedbax", "pyproject.toml", "hatch_build.py", "README.md", "LICENSE", "desktop/build-requirements.txt")
INSTALLER_SCRIPTS = ("install.py", "seal.py")
STUDIO_ENVIRONMENT = {"VITE_FEEDBAX_DESKTOP": "1"}
COMMIT_BOUND = frozenset({"feedbax", "venue", "release"})
"""Components that record the commit they were built at, and so are built for every release."""
UV_CACHE = "uv_cache.json"
"""uv's record of when it installed a local wheel; removed so that identical installations are identical."""


def scratch() -> Path:
    return ROOT / ".desktop-build"


def native_binary() -> Path:
    return scratch() / "native" / TARGET / "release" / "feedbax-studio"


def background_binary() -> Path:
    return native_binary().with_name(BACKGROUND_EXECUTABLE)


def run(*arguments: str | Path, cwd: Path | None = None, env: dict | None = None,
        capture: bool = False, timeout: int = 55) -> str:
    result = subprocess.run(
        [str(argument) for argument in arguments], cwd=cwd or ROOT, env=env, check=True,
        text=True, stdout=subprocess.PIPE if capture else None, timeout=timeout,
    )
    return result.stdout or ""


def git(*arguments: str) -> str:
    return run("git", *arguments, capture=True).strip()


def clean_revision() -> str:
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("desktop releases require a clean, committed input checkout")
    return git("rev-parse", "HEAD^{commit}")


def source_remote() -> str:
    """The checkout's origin; for a clone of a local repository, such as deploy's checkout, that repository's origin."""
    remote = git("remote", "get-url", "origin")
    while Path(remote).is_dir():
        remote = run("git", "remote", "get-url", "origin", cwd=Path(remote), capture=True).strip()
    return remote


def objects(revision: str, paths: tuple[str, ...]) -> dict[str, str]:
    """The Git object of each path at a revision."""
    return dict(zip(paths, git("rev-parse", *(f"{revision}:{path}" for path in paths)).split()))


ICON_CANVAS = 1024
ICON_BODY = 824
ICON_BODY_RADIUS = 185.4
ICON_ARTWORK = 700


def desktop_icon_source() -> bytes:
    """The app icon: the artwork centred on a white body on the macOS icon grid."""
    svg = "{http://www.w3.org/2000/svg}"
    icon = ElementTree.Element(
        f"{svg}svg", width=str(ICON_CANVAS), height=str(ICON_CANVAS), viewBox=f"0 0 {ICON_CANVAS} {ICON_CANVAS}",
    )
    body = (ICON_CANVAS - ICON_BODY) / 2
    ElementTree.SubElement(
        icon, f"{svg}rect", x=str(body), y=str(body), width=str(ICON_BODY), height=str(ICON_BODY),
        rx=str(ICON_BODY_RADIUS), fill="white",
    )
    artwork = ElementTree.parse(ROOT / "web/public/icon.svg").getroot()
    inset = (ICON_CANVAS - ICON_ARTWORK) / 2
    artwork.attrib.update(x=str(inset), y=str(inset), width=str(ICON_ARTWORK), height=str(ICON_ARTWORK))
    icon.append(artwork)
    return ElementTree.tostring(icon)


def checked_window_shell(revision: str) -> str:
    entry = git("ls-tree", revision, "--", WINDOW_SHELL)
    match = re.fullmatch(rf"160000 commit ([0-9a-f]{{40}})\t{re.escape(WINDOW_SHELL)}", entry)
    if match is None:
        raise ValueError("The shared window shell must be pinned as one Git submodule")
    pin = match[1]
    source = ROOT / WINDOW_SHELL
    if not source.is_dir() or source.resolve() != source:
        raise ValueError("Initialize the pinned shared window shell submodule before building")

    def shell_git(*args: str) -> str:
        return run("git", *args, cwd=source, capture=True).strip()

    if shell_git("rev-parse", "--show-toplevel") != str(source):
        raise ValueError("Initialize the pinned shared window shell submodule before building")
    if shell_git("rev-parse", "HEAD") != pin or shell_git(
        "status", "--porcelain", "--untracked-files=all", "--ignore-submodules=none",
    ):
        raise ValueError("The shared window shell checkout must be clean and match the pinned commit")
    return pin


def native_inputs(revision: str) -> dict:
    inputs = objects(revision, LOCKED_BUILD_INPUTS)
    inputs[WINDOW_SHELL] = checked_window_shell(revision)
    return {
        "target": TARGET,
        "minimum_macos": MINIMUM_MACOS,
        "inputs": inputs,
        "desktop_icon_sha256": hashlib.sha256(desktop_icon_source()).hexdigest(),
        "rustc": run("rustc", "-vV", capture=True).strip(),
        "xcode_sdk": run("xcrun", "--sdk", "macosx", "--show-sdk-version", capture=True).strip(),
        "tauri": run(*TAURI, "--version", cwd=ROOT / "desktop", capture=True).strip(),
    }


def native_environment() -> dict:
    return dict(
        os.environ, CARGO_TARGET_DIR=str(scratch() / "native"), CARGO_BUILD_JOBS="2",
        CARGO_INCREMENTAL="0", MACOSX_DEPLOYMENT_TARGET=MINIMUM_MACOS,
    )


def ensure_icons() -> None:
    """Generate the gitignored app icons from `web/public/icon.svg` unless they are current."""
    icons = ROOT / "desktop" / "src-tauri" / "icons"
    stamp = icons / "source.txt"
    icon_source = hashlib.sha256(desktop_icon_source()).hexdigest() + "\n"
    if all((icons / name).is_file() for name in ("icon.png", "icon.icns", "source.txt")) and stamp.read_text() == icon_source:
        return
    icons.mkdir(parents=True, exist_ok=True)
    source = icons / "source.svg"
    source.write_bytes(desktop_icon_source())
    run(*TAURI, "icon", source, "--output", icons, cwd=ROOT / "desktop")
    stamp.write_text(icon_source)


MARKER_ENVIRONMENT = {
    "implementation_name": "cpython", "implementation_version": PYTHON_VERSION,
    "os_name": "posix", "platform_machine": "arm64", "platform_python_implementation": "CPython",
    "platform_release": "23.0.0", "platform_system": "Darwin", "platform_version": "",
    "python_full_version": PYTHON_VERSION, "python_version": PYTHON_MINOR_VERSION, "sys_platform": "darwin",
}
"""The bundled runtime, for environment markers."""


def _locked_wheels(path: Path) -> dict[str, dict]:
    platform_version = tuple(map(int, MINIMUM_MACOS.split(".")))
    platforms = list(mac_platforms(platform_version, "arm64"))
    python = tuple(map(int, PYTHON_MINOR_VERSION.split(".")))
    supported = [
        *cpython_tags(python, platforms=platforms),
        *compatible_tags(python, interpreter="cp{}{}".format(*python), platforms=platforms),
    ]
    preference = {tag: index for index, tag in enumerate(supported)}
    result = {}
    for package in tomllib.loads(path.read_text())["packages"]:
        marker = package.get("marker")
        if marker and not Marker(marker).evaluate(MARKER_ENVIRONMENT):
            continue
        candidates = []
        for wheel in package.get("wheels", ()):
            filename = unquote(Path(urlsplit(wheel["url"]).path).name)
            name, version, _, tags = parse_wheel_filename(filename)
            if name != package["name"] or str(version) != package["version"]:
                raise ValueError(f"wheel identity disagrees with lock entry: {filename}")
            ranks = tags.intersection(preference)
            if ranks:
                candidates.append((min(preference[tag] for tag in ranks), filename, wheel))
        if not candidates:
            raise ValueError(f"no macOS arm64 Python {PYTHON_VERSION} wheel for {package['name']}")
        _, filename, wheel = min(candidates, key=lambda item: item[:2])
        if package["name"] in result:
            raise ValueError(f"ambiguous lock entries for {package['name']}")
        result[package["name"]] = {
            "version": package["version"], "filename": filename, "url": wheel["url"],
            "sha256": wheel["hashes"]["sha256"],
        }
    return result


def _numerical_wheels(path: Path, locked: dict[str, dict]) -> dict[str, str]:
    data = path.read_bytes()
    document = json.loads(data)
    if document["schema"] != WHEEL_SCHEMA or document["target"] != TARGET or "runtime" not in document:
        raise ValueError("unsupported numerical wheel manifest")
    provided = set()
    for item in document["wheels"]:
        wheel = (path.parent / item["filename"]).resolve(strict=True)
        if wheel.parent != path.parent or sha256(wheel) != item["sha256"]:
            raise ValueError(f"numerical wheel digest or path mismatch: {wheel.name}")
        name, _, _, _ = parse_wheel_filename(wheel.name)
        if name in provided:
            raise ValueError(f"duplicate numerical wheel for {name}")
        provided.add(name)
        if (
            name not in locked
            or wheel.name != locked[name]["filename"]
            or item["sha256"] != locked[name]["sha256"]
        ):
            raise ValueError(f"numerical wheel differs from the locked macOS CPU profile: {wheel.name}")
        locked[name]["url"] = wheel.as_uri()
    if not MJX_WHEELS <= provided:
        raise ValueError(f"numerical manifest lacks locked MJX CPU wheels: {sorted(MJX_WHEELS - provided)}")
    return {"sha256": hashlib.sha256(data).hexdigest(), "runtime": "mjx-jax-cpu"}


def _exported_wheels(stage: Path) -> dict[str, dict]:
    lock = stage / "pylock.toml"
    run("uv", "export", "--quiet", "--locked", "--no-dev", "--no-emit-project", "--format", "pylock.toml",
        *(argument for extra in EXTRAS for argument in ("--extra", extra)), "--output-file", lock)
    return _locked_wheels(lock)


def stage_numerical_wheels(cache: Path) -> Path:
    """Download the locked MJX CPU wheels once per `uv.lock` and return their manifest."""
    lock_sha256 = sha256(ROOT / "uv.lock")
    directory = cache / lock_sha256
    if (directory / "manifest.json").is_file():
        return directory / "manifest.json"
    cache.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".stage-", dir=cache))
    try:
        wheels = _exported_wheels(stage)
        (stage / "pylock.toml").unlink()
        entries = []
        for name in sorted(MJX_WHEELS):
            wheel = wheels[name]
            path = stage / wheel["filename"]
            run("/usr/bin/curl", "--fail", "--location", "--silent", "--show-error",
                "--output", path, wheel["url"], timeout=600)
            if sha256(path) != wheel["sha256"]:
                raise ValueError(f"downloaded wheel does not match uv.lock: {path.name}")
            entries.append({key: wheel[key] for key in ("filename", "sha256", "url", "version")})
        (stage / "manifest.json").write_bytes(json_bytes({
            "schema": WHEEL_SCHEMA, "target": TARGET, "runtime": "mjx-jax-cpu",
            "lock_sha256": lock_sha256, "wheels": entries,
        }))
        stage.rename(directory)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return directory / "manifest.json"


def _unpack_python(destination: Path) -> None:
    archive = scratch() / PYTHON_ARCHIVE
    if not archive.exists():
        temporary = archive.with_suffix(".part")
        try:
            run("/usr/bin/curl", "--fail", "--location", "--silent", "--show-error",
                "--output", temporary, PYTHON_URL)
            if sha256(temporary) != PYTHON_SHA256:
                raise ValueError("upstream Python archive SHA-256 mismatch")
            temporary.replace(archive)
        finally:
            temporary.unlink(missing_ok=True)
    if sha256(archive) != PYTHON_SHA256:
        raise ValueError("cached Python archive SHA-256 mismatch")
    with tarfile.open(archive) as package:
        package.extractall(destination, filter="data")


def _rust_notices(resources: Path) -> None:
    metadata = json.loads(run(
        "cargo", "metadata", "--manifest-path", ROOT / "desktop/src-tauri/Cargo.toml",
        "--locked", "--filter-platform", TARGET, "--format-version", "1",
        "--features", "custom-protocol", capture=True,
    ))
    packages = {package["id"]: package for package in metadata["packages"]}
    nodes = {node["id"]: node for node in metadata["resolve"]["nodes"]}
    root = metadata["resolve"]["root"]
    visited = {root}
    pending = [root]
    inventory = {}
    while pending:
        node = nodes[pending.pop()]
        for dep in node["deps"]:
            identity = dep["pkg"]
            if identity in visited or not any(kind["kind"] is None for kind in dep["dep_kinds"]):
                continue
            visited.add(identity)
            package = packages[identity]
            if any("proc-macro" in target["kind"] for target in package["targets"]):
                continue
            pending.append(identity)
            name = f"{package['name']}@{package['version']}"
            directory = Path(package["manifest_path"]).parent
            files = {
                path for path in directory.iterdir()
                if path.is_file() and re.match(r"^(licen[cs]e|notice|copying)([-._]|$)", path.name, re.I)
            }
            if package["license_file"]:
                files.add(directory / package["license_file"])
            inventory[name] = {
                "license": package["license"],
                "notices": {path.name: path.read_text(errors="replace") for path in sorted(files)},
            }
    (resources / "rust-notices.json").write_bytes(json_bytes(inventory))
    sysroot = Path(run("rustc", "--print", "sysroot", capture=True).strip())
    toolchain = _rust_standard_library_notice_directory(sysroot)
    notices = resources / "rust-standard-library-notices"
    shutil.copytree(toolchain / "licenses", notices / "licenses")
    shutil.copyfile(toolchain / "COPYRIGHT-library.html", notices / "COPYRIGHT-library.html")


def _rust_standard_library_notice_directory(sysroot: Path) -> Path:
    docs = sysroot / "share" / "doc"
    sources = {
        notice.parent.resolve(strict=True)
        for notice in docs.glob("*/COPYRIGHT-library.html")
        if notice.is_file() and (notice.parent / "licenses").is_dir()
    }
    if len(sources) != 1:
        raise ValueError(f"expected one Rust standard library notice directory beneath {docs}, found {len(sources)}")
    return sources.pop()


def compile_library(python: Path, library: Path, target: Path | None = None) -> None:
    """Compile every module beneath `target` (all of `library` by default) to bytecode loaded without checking source.

    Moving an app changes file times, so timestamp-checked bytecode would be ignored. The sealed inventory pairs each
    bytecode file with its source. Forcing replaces any timestamp-checked files that earlier build steps wrote, and
    stripping `library` keeps the build path out of them, so a module compiles alike alone or with the whole library.
    """
    run(python, "-I", "-B", "-m", "compileall", "-q", "-f", "-j", "0",
        "--invalidation-mode", "unchecked-hash", "-s", library, target or library)


@dataclass(frozen=True)
class Identity:
    """What the release is, beyond its commit."""

    bundle_id: str
    version: str
    build_number: str
    fixture_name: str | None
    signing_identity: str
    """The resolved certificate fingerprint, or `-` for ad-hoc signing."""

    @classmethod
    def resolve(cls, build_number: str, signing_identity: str, fixture_name: str | None) -> Identity:
        if not re.fullmatch(r"[1-9][0-9]*(?:\.[0-9]+){0,2}", build_number):
            raise ValueError("macOS bundle build number must be a positive numeric version")
        bundle_id = PRODUCTION_BUNDLE_ID
        if fixture_name is not None:
            bundle_id = FIXTURE_PREFIX + fixture_name
            if len(os.fsencode(fixture_root(fixture_name) / CONTROL_SOCKET)) > SOCKET_ADDRESS_LIMIT:
                raise ValueError(f"fixture name {fixture_name!r} makes its control socket path exceed the macOS limit")
        version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
        return cls(bundle_id, version, build_number, fixture_name, resolve_identity(signing_identity)[0])


@dataclass(frozen=True)
class Toolchain:
    """Inputs fetched outside the checkout."""

    numerical_manifest: Path
    runpod_uv: Path
    studio_uv: Path


@dataclass(frozen=True)
class Target:
    """The commit a pass builds and the key of each component at it."""

    revision: str
    wheels: dict[str, dict]
    keys: dict[str, str]


def resolve_target(work: Path, identity: Identity, toolchain: Toolchain) -> Target:
    revision = clean_revision()
    wheels = _exported_wheels(work)
    if "warp-lang" in wheels:
        raise ValueError("the macOS MJX CPU profile cannot include warp-lang")
    sources = objects(revision, (*BUILD_CODE, *FEEDBAX_INPUTS, STUDIO_SOURCE, "desktop/install.py"))
    feedbax = {path: sources[path] for path in FEEDBAX_INPUTS}
    inputs = {
        "launcher": {"native": native_inputs(revision), "version": identity.version},
        "runtime": {
            "python": PYTHON_SHA256, "minimum_macos": MINIMUM_MACOS, "signing": identity.signing_identity,
            "wheels": {name: wheel["sha256"] for name, wheel in sorted(wheels.items())},
        },
        "studio": {
            "source": sources[STUDIO_SOURCE], "environment": STUDIO_ENVIRONMENT,
            "bun": run("bun", "--version", capture=True).strip(),
        },
        "uv": {
            "runpod": sha256(toolchain.runpod_uv), "macos": sha256(toolchain.studio_uv),
            "signing": identity.signing_identity,
        },
        "installer": {path: sources[f"desktop/{path}"] for path in INSTALLER_SCRIPTS},
        "feedbax": feedbax,
        "venue": feedbax,
        "release": {"commit": revision, "build_number": identity.build_number, "bundle_id": identity.bundle_id},
    }
    code = {path: sources[path] for path in BUILD_CODE}
    keys = {name: hashlib.sha256(json_bytes({"code": code, "inputs": inputs[name]})).hexdigest() for name in COMPONENTS}
    return Target(revision, wheels, keys)


@dataclass
class Build:
    """One build of a staged release; builders fill in what the release files record."""

    contents: Path
    work: Path
    identity: Identity
    toolchain: Toolchain
    target: Target
    numerical: dict[str, str]
    runtime_cache: Path
    """One copy of the runtime per key, outside the bundle, whose Python runs the build's steps."""
    native_build: dict | None = None
    feedbax_wheel: dict[str, dict] = field(default_factory=dict)


def build_python(build: Build) -> Path:
    """The Python of the cached copy of the bundle's runtime, made once per runtime key.

    macOS scans a bundle when a program inside it first runs at a new path, so the build runs Python at one fixed path
    per runtime key instead of in each bundle it assembles. Copies for other keys are removed.
    """
    entry = build.runtime_cache / build.target.keys["runtime"]
    if not entry.exists():
        build.runtime_cache.mkdir(parents=True, exist_ok=True)
        partial = build.runtime_cache / f".{entry.name}.{os.getpid()}"
        clone(build.contents / RUNTIME_BUNDLE, partial)
        partial.rename(entry)
    for other in build.runtime_cache.iterdir():
        if other != entry:
            discard(other)
    return entry / Path(PYTHON).relative_to(RUNTIME_BUNDLE)


def _site(python: Path, runtime: Path) -> Path:
    site = Path(run(python, "-I", "-B", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))",
                    capture=True).strip())
    if not site.resolve().is_relative_to(runtime.resolve()):
        raise ValueError(f"Python package installation would leave the runtime: {site}")
    return site


def _install_wheels(python: Path, site: Path, requirements: Path, *links: Path) -> None:
    run("uv", "pip", "install", "--python", python, "--target", site, "--no-deps", "--only-binary", ":all:",
        "--no-index", *(argument for link in links for argument in ("--find-links", link)), "--link-mode", "copy",
        "--require-hashes", "-r", requirements)
    if (site / "bin").exists():
        shutil.rmtree(site / "bin")
    for record in site.glob(f"*.dist-info/{UV_CACHE}"):
        _forget(record)


def _forget(path: Path) -> None:
    """Remove an installed file whose contents vary between identical installations, and its line in RECORD."""
    listing = path.parent / "RECORD"
    entry = f"{path.parent.name}/{path.name},"
    listing.write_text("".join(
        line for line in listing.read_text().splitlines(keepends=True) if not line.startswith(entry)
    ))
    path.unlink()


def _requirements(path: Path, wheels: dict[str, dict]) -> Path:
    lines = []
    for name, wheel in sorted(wheels.items()):
        requirement = f"{name}=={wheel['version']}" if wheel["url"].startswith("file:") else f"{name} @ {wheel['url']}"
        lines.append(f"{requirement} --hash=sha256:{wheel['sha256']}\n")
    path.write_text("".join(lines))
    return path


def build_launcher(build: Build, native_timeout: int) -> None:
    """Compile the launcher and Background Activity, and lay out Tauri's bundle with them."""
    ensure_icons()
    inputs = native_inputs(build.target.revision)
    environment = native_environment()
    run(*TAURI, "build", "--target", TARGET, "--no-bundle", "--ci", "--", "--locked",
        cwd=ROOT / "desktop", env=environment, timeout=native_timeout)
    run("cargo", "build", "--release", "--locked", "--target", TARGET,
        "--bin", BACKGROUND_EXECUTABLE, "--features", "background-activity-executable,custom-protocol",
        cwd=ROOT / "desktop" / "src-tauri", env=environment, timeout=native_timeout)
    build.native_build = inputs | {
        "sha256": sha256(native_binary()), "background_activity_sha256": sha256(background_binary()),
    }
    config = json.dumps({
        "identifier": build.identity.bundle_id, "version": build.identity.version,
        "bundle": {"macOS": {"bundleVersion": build.identity.build_number}},
    })
    run(*TAURI, "bundle", "--target", TARGET, "--bundles", "app", "--no-sign", "--ci",
        "--config", config, cwd=ROOT / "desktop", env=environment)
    bundled = native_binary().parent / "bundle" / "macos" / APP_NAME
    try:
        for directory, _, files in os.walk(bundled / "Contents"):
            for name in files:
                source = Path(directory) / name
                destination = build.contents / source.relative_to(bundled / "Contents")
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
    finally:
        discard(bundled)
    program = build.contents / BACKGROUND_PROGRAM
    program.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(background_binary(), program)
    icon = plistlib.loads((build.contents / "Info.plist").read_bytes())["CFBundleIconFile"]
    helper_resources = build.contents / BACKGROUND_APP / "Contents" / "Resources"
    helper_resources.mkdir(parents=True)
    shutil.copyfile(build.contents / "Resources" / icon, helper_resources / icon)
    _rust_notices(build.contents / "Resources")


def build_runtime(build: Build) -> None:
    """Lay out the runtime bundle: Python, the locked third-party wheels, and the path file that finds Feedbax."""
    bundle = build.contents / RUNTIME_BUNDLE
    (bundle / "Contents" / "Resources").mkdir(parents=True)
    (bundle / "Contents" / "Info.plist").write_bytes(plistlib.dumps({
        "CFBundleIdentifier": RUNTIME_IDENTIFIER,
        "CFBundleName": Path(RUNTIME_BUNDLE).stem,
        "CFBundlePackageType": "BNDL",
        "CFBundleInfoDictionaryVersion": "6.0",
    }))
    python_root = build.contents / RUNTIME_PYTHON
    _unpack_python(python_root.parent)
    python = build.contents / PYTHON
    site = _site(python, python_root)
    requirements = _requirements(build.work / "runtime.txt", build.target.wheels)
    _install_wheels(python, site, requirements, build.toolchain.numerical_manifest.parent)
    run("uv", "pip", "check", "--python", python)
    (site / "feedbax.pth").write_text(os.path.relpath(build.contents / PACKAGES, site) + "\n")
    compile_library(python, site.parent)


def build_feedbax(build: Build) -> None:
    """Build the Feedbax wheel of the commit and install it beside the runtime, which its requirements must match."""
    python = build_python(build)
    dist = build.work / "wheel"
    if dist.exists():
        discard(dist)
    run("uv", "build", "--wheel", "--python", python, "--require-hashes",
        "--build-constraints", ROOT / "desktop" / "build-requirements.txt", "--out-dir", dist)
    (wheel,) = dist.glob("feedbax-*.whl")
    name, version, _, _ = parse_wheel_filename(wheel.name)
    build.feedbax_wheel = {name: {
        "version": str(version), "filename": wheel.name, "url": wheel.as_uri(), "sha256": sha256(wheel),
    }}
    packages = build.contents / PACKAGES
    _install_wheels(python, packages, _requirements(build.work / "feedbax.txt", build.feedbax_wheel), dist)
    (metadata,) = packages.glob("feedbax-*.dist-info")
    _check_requirements(metadata / "METADATA", build.target.wheels)
    compile_library(python, packages)


def _check_requirements(metadata: Path, wheels: dict[str, dict]) -> None:
    """Refuse a Feedbax whose requirements, with the bundled extras, the runtime's wheels do not satisfy."""
    installed = {canonicalize_name(name): wheel["version"] for name, wheel in wheels.items()}
    for line in BytesParser().parsebytes(metadata.read_bytes(), headersonly=True).get_all("Requires-Dist", ()):
        requirement = Requirement(line)
        if requirement.marker is not None and not any(
            requirement.marker.evaluate(MARKER_ENVIRONMENT | {"extra": extra}) for extra in ("", *EXTRAS)
        ):
            continue
        version = installed.get(canonicalize_name(requirement.name))
        if version is None or not requirement.specifier.contains(version, prereleases=True):
            raise ValueError(f"the runtime does not satisfy Feedbax's requirement {line}")


def build_studio(build: Build) -> None:
    run("bun", "--bun", "vite", "build", "--outDir", build.contents / "Resources" / "studio",
        cwd=ROOT / STUDIO_SOURCE, env=dict(os.environ, **STUDIO_ENVIRONMENT))


def build_installer(build: Build) -> None:
    installer = build.contents / "Resources" / "installer"
    installer.mkdir(parents=True)
    for script in INSTALLER_SCRIPTS:
        shutil.copyfile(ROOT / "desktop" / script, installer / script)


def build_uv(build: Build) -> None:
    """Stage the uv binaries; the venue build checks them, or the macOS one before signing, against their pins."""
    runpod = build.contents / "Resources" / "runpod"
    runpod.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(build.toolchain.runpod_uv, runpod / "uv")
    shutil.copy(build.toolchain.studio_uv, build.contents / "Resources" / "uv").chmod(0o755)


def build_venue(build: Build) -> None:
    """Stage the release's Feedbax wheel, which a machine installs beside a project, and the venue's source."""
    (wheel,) = build.feedbax_wheel.values()
    folder = build.contents / "Resources" / "runpod" / "wheel"
    folder.mkdir(parents=True)
    shutil.copyfile(build.work / "wheel" / wheel["filename"], folder / wheel["filename"])
    run(
        build_python(build), "-I", "-B", "-c",
        "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); "
        "runpy.run_module('feedbax.desktop.venue_release', run_name='__main__', alter_sys=True)",
        build.contents / PACKAGES, ROOT, build.contents / "Resources" / "runpod", build.target.revision,
        build.toolchain.studio_uv,
    )


def build_release(build: Build) -> None:
    """Write the files that identify this build: bundle and helper property lists, launch agent and records."""
    identity = build.identity
    contents = build.contents
    info = contents / "Info.plist"
    document = plistlib.loads(info.read_bytes())
    document["CFBundleVersion"] = identity.build_number
    if identity.fixture_name is not None:
        document["CFBundleName"] = f"Feedbax Studio Fixture {identity.fixture_name}"
        document["CFBundleDisplayName"] = document["CFBundleName"]
    info.write_bytes(plistlib.dumps(document))
    _write_background_activity(contents, identity.bundle_id, identity.version, identity.build_number)
    resources = contents / "Resources"
    (resources / "mandible-source.json").write_bytes(json_bytes({
        "remote": source_remote(), "commit": build.target.revision, "path": STUDIO_SOURCE,
    }))
    wheels = build.target.wheels | build.feedbax_wheel
    (resources / "dependencies.json").write_bytes(json_bytes({
        "schema": "feedbax.desktop.dependencies.v1",
        "profile": "mjx-cpu",
        "python": {"version": PYTHON_VERSION, "url": PYTHON_URL, "sha256": PYTHON_SHA256},
        "provider": build.numerical,
        "uv_lock_sha256": sha256(ROOT / "uv.lock"),
        "wheels": {
            canonicalize_name(name): {k: v for k, v in item.items() if k != "url" or v.startswith("https:")}
            for name, item in sorted(wheels.items())
        },
    }))
    shutil.copyfile(ROOT / "LICENSE", resources / "Feedbax-LICENSE")


def _write_background_activity(contents: Path, identifier: str, version: str, build: str) -> str:
    """Write the helper's property list and the launch agent that runs it; the launcher build supplies its files."""
    helper_contents = contents / BACKGROUND_APP / "Contents"
    icon = plistlib.loads((contents / "Info.plist").read_bytes())["CFBundleIconFile"]
    (helper_contents / "Info.plist").write_bytes(plistlib.dumps({
        "CFBundleIdentifier": background_identifier(identifier),
        "CFBundleExecutable": BACKGROUND_EXECUTABLE,
        "CFBundleName": BACKGROUND_NAME,
        "CFBundleDisplayName": BACKGROUND_NAME,
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": version,
        "CFBundleVersion": build,
        "CFBundleIconFile": icon,
        "LSMinimumSystemVersion": MINIMUM_MACOS,
        "LSUIElement": True,
    }))
    label = background_identifier(identifier)
    relative = f"Library/LaunchAgents/{label}.plist"
    path = contents / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(plistlib.dumps({
        "Label": label,
        "BundleProgram": f"Contents/{BACKGROUND_PROGRAM}",
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ExitTimeOut": 45,
    }))
    return relative


class Stages:
    """Seconds spent in each named stage of a build."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}
        self.start = time.monotonic()

    @contextmanager
    def __call__(self, name: str) -> Iterator[None]:
        start = time.monotonic()
        try:
            yield
        finally:
            self.seconds[name] = round(self.seconds.get(name, 0.0) + time.monotonic() - start, 2)

    def total(self) -> float:
        return round(time.monotonic() - self.start, 2)


@dataclass(frozen=True)
class Base:
    """A staged release whose components a build may keep."""

    bundle: Path
    manifest: dict[str, Any]

    @classmethod
    def load(cls, directory: Path | None, bundle_id: str, keys: dict[str, str]) -> Base | None:
        """The staged release at `directory`, if this build can keep any of its components.

        The build's own code is an input of every key, so a base laid out by other code shares no key with the build.
        """
        if directory is None:
            return None
        bundle = directory / STAGED_BUNDLE
        path = bundle / "Contents" / MANIFEST
        if not path.is_file():
            return None
        manifest = json.loads(path.read_bytes())
        if manifest.get("schema") != RELEASE_SCHEMA or manifest.get("bundle_id") != bundle_id or not any(
            component["key"] == keys[name]
            for name, component in manifest["components"].items() if name not in COMMIT_BOUND
        ):
            return None
        return cls(bundle, manifest)


def _unsign(contents: Path) -> None:
    for signed in (MANIFEST, "_CodeSignature", f"{BACKGROUND_APP}/Contents/_CodeSignature"):
        if (contents / signed).exists():
            discard(contents / signed)


def package(
    output: Path, base_directory: Path | None, identity: Identity, toolchain: Toolchain, native_timeout: int,
    runtime_cache: Path,
) -> dict[str, Any]:
    """Build the staged release of the checkout's commit into `output` and return its build record."""
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stages = Stages()
    stage = Path(tempfile.mkdtemp(prefix=".studio-package-", dir=output.parent))
    try:
        work = stage / "work"
        work.mkdir()
        app = stage / STAGED_BUNDLE
        contents = app / "Contents"
        with stages("keys"):
            target = resolve_target(work, identity, toolchain)
        base = Base.load(base_directory, identity.bundle_id, target.keys)
        present: dict[str, str] = {}
        with stages("clone"):
            if base is None:
                contents.mkdir(parents=True)
            else:
                clone(base.bundle, app)
                _unsign(contents)
                present = {name: component["key"] for name, component in base.manifest["components"].items()}
        kept = set(present)
        build = Build(
            contents, work, identity, toolchain, target,
            _numerical_wheels(toolchain.numerical_manifest, target.wheels), runtime_cache.resolve(),
        )
        builders: dict[str, Callable[[Build], None]] = {
            "launcher": lambda build: build_launcher(build, native_timeout),
            "runtime": build_runtime, "feedbax": build_feedbax, "studio": build_studio,
            "installer": build_installer, "uv": build_uv, "venue": build_venue, "release": build_release,
        }
        built: set[str] = set()
        passes = 0
        while True:
            passes += 1
            for name in builders:
                if name not in COMMIT_BOUND and present.get(name) == build.target.keys[name]:
                    continue
                if name != "release":
                    for root in component_roots(contents, name):
                        discard(root)
                kept.discard(name)
                with stages(name):
                    builders[name](build)
                present[name] = build.target.keys[name]
                built.add(name)
            # A component is kept only if its inputs still have the key it was built for; otherwise another pass
            # builds it and the commit-bound components for the checkout's new commit.
            with stages("keys"):
                after = resolve_target(work, identity, toolchain)
            if after.revision == build.target.revision and after.keys == build.target.keys:
                break
            build.target = after
            build.numerical = _numerical_wheels(toolchain.numerical_manifest, after.wheels)
        native_build = build.native_build if "launcher" not in kept else base.manifest["native_build"]
        (feedbax_wheel,) = build.feedbax_wheel.values()
        manifest = {
            "schema": RELEASE_SCHEMA, "service_protocol": 1, "bundle_id": identity.bundle_id,
            "version": identity.version, "build_number": identity.build_number,
            "source_commit": build.target.revision,
            "platform": {"architecture": "arm64", "minimum_macos": MINIMUM_MACOS},
            "native_build": native_build,
            "tooling": {
                "bun": run("bun", "--version", capture=True).strip(),
                "uv": run("uv", "--version", capture=True).strip(),
            },
            "dependency_manifest_sha256": sha256(contents / "Resources" / "dependencies.json"),
            "resources": {
                "launcher": LAUNCHER, "python": PYTHON, "studio": "Resources/studio",
                "dependencies": "Resources/dependencies.json",
                "launch_agent": f"Library/LaunchAgents/{background_identifier(identity.bundle_id)}.plist",
                "background_activity": BACKGROUND_PROGRAM,
                "installer": "Resources/installer",
                "runpod_environment": "Resources/runpod/environment.json",
                "runpod_source": "Resources/runpod/source",
                "runpod_feedbax_wheel": f"Resources/runpod/wheel/{feedbax_wheel['filename']}",
                "runpod_uv": "Resources/runpod/uv",
                "uv": "Resources/uv",
            },
        }
        if identity.fixture_name is not None:
            manifest["fixture_root"] = str(fixture_root(identity.fixture_name))
            # A fixture is removed with its folder, including the read-only venue snapshot.
            for directory, _, _ in os.walk(app, followlinks=False):
                allow_owner_write(Path(directory))
        with stages("seal"):
            records = components_records(base.manifest) if kept else {}
            seal(app, manifest, identity.signing_identity, build.target.keys, {name: records[name] for name in kept})
        with stages("verify"):
            receipt = verify(app, built)
        discard(work)
        record = {
            "schema": BUILD_SCHEMA, "commit": build.target.revision,
            "base": base.manifest["source_commit"] if base is not None else None,
            "built": [name for name in COMPONENTS if name in built],
            "kept": [name for name in COMPONENTS if name in kept],
            "passes": passes, "seconds": stages.seconds, "total_seconds": stages.total(),
        }
        (stage / "receipt.json").write_bytes(json_bytes(receipt))
        (stage / "build.json").write_bytes(json_bytes(record))
        stage.rename(output)
        return record
    finally:
        if stage.exists():
            discard(stage)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("icons")
    wheels = sub.add_parser("wheels")
    wheels.add_argument("--cache", type=Path, required=True)
    keys = sub.add_parser("keys", help="print the key of each component of the checkout's commit")
    bundle = sub.add_parser("build")
    bundle.add_argument("--output", type=Path, required=True)
    bundle.add_argument("--base", type=Path, help="a staged release whose unchanged components are kept")
    bundle.add_argument("--native-timeout", type=int, default=180)
    bundle.add_argument(
        "--runtime-cache", type=Path, required=True,
        help="a directory outside the checkout holding the one copy of the runtime whose Python runs build steps",
    )
    for command in (keys, bundle):
        command.add_argument("--build-number", required=True)
        command.add_argument("--signing-identity", required=True)
        command.add_argument("--fixture-name")
        command.add_argument("--numerical-manifest", type=Path, required=True)
        command.add_argument("--runpod-uv", type=Path, required=True)
        command.add_argument("--studio-uv", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "icons":
        ensure_icons()
        return
    if args.action == "wheels":
        print(stage_numerical_wheels(args.cache.resolve()))
        return
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.error("packaging requires macOS on Apple Silicon")
    identity = Identity.resolve(args.build_number, args.signing_identity, args.fixture_name)
    toolchain = Toolchain(
        args.numerical_manifest.resolve(strict=True), args.runpod_uv.resolve(strict=True),
        args.studio_uv.resolve(strict=True),
    )
    if args.action == "keys":
        with tempfile.TemporaryDirectory() as work:
            print(json.dumps(resolve_target(Path(work), identity, toolchain).keys, sort_keys=True))
        return
    scratch().mkdir(exist_ok=True)
    print(json.dumps(package(
        args.output, args.base, identity, toolchain, args.native_timeout, args.runtime_cache,
    ), sort_keys=True))


if __name__ == "__main__":
    main()
