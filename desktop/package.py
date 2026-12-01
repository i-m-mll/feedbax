"""Assemble a signed, relocatable macOS Studio release from a clean commit."""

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
import tomllib
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

from packaging.markers import Marker
from packaging.tags import compatible_tags, cpython_tags, mac_platforms
from packaging.utils import canonicalize_name, parse_wheel_filename

from seal import (
    APP_NAME,
    BACKGROUND_APP,
    BACKGROUND_EXECUTABLE,
    BACKGROUND_NAME,
    BACKGROUND_PROGRAM,
    CONTROL_SOCKET,
    FIXTURE_PREFIX,
    LAUNCHER,
    PRODUCTION_BUNDLE_ID,
    RELEASE_SCHEMA,
    SOCKET_ADDRESS_LIMIT,
    allow_owner_write,
    background_identifier,
    fixture_root,
    json_bytes,
    seal,
    sha256,
)

ROOT = Path(__file__).resolve().parents[1]
DESKTOP = ROOT / "desktop"
STUDIO_SOURCE = "web"
SCRATCH = ROOT / ".desktop-build"
TARGET = "aarch64-apple-darwin"
MINIMUM_MACOS = "14.0"
PYTHON_VERSION = (ROOT / ".python-version").read_text().strip()
PYTHON_MINOR_VERSION = PYTHON_VERSION.rpartition(".")[0]
PYTHON = f"Resources/python/bin/python{PYTHON_MINOR_VERSION}"
PYTHON_ARCHIVE = f"cpython-{PYTHON_VERSION}+20250311-{TARGET}-install_only.tar.gz"
PYTHON_URL = f"https://github.com/astral-sh/python-build-standalone/releases/download/20250311/{PYTHON_ARCHIVE}"
PYTHON_SHA256 = "652e90aeaef68e9c726f883a4c160bbbff205403de68ab2c56fced267c9a652d"
NATIVE_TARGET = SCRATCH / "native"
NATIVE_BINARY = NATIVE_TARGET / TARGET / "release" / "feedbax-studio"
BACKGROUND_BINARY = NATIVE_BINARY.with_name(BACKGROUND_EXECUTABLE)
NATIVE_RECEIPT = SCRATCH / "native.json"
TAURI = ("bun", "run", "tauri")
EXTRAS = ("web", "analysis", "training", "mjx")
MJX_WHEELS = frozenset({"jax", "jaxlib", "mujoco-core", "mujoco-mjx"})
LOCKED_BUILD_INPUTS = (
    "desktop/src-tauri", "desktop/shell", "desktop/bun.lock", "desktop/package.json",
    "web/public/icon.svg",
)
WINDOW_SHELL = "vendor/window-shell"
WHEEL_SCHEMA = "feedbax.desktop.wheels.v1"


def run(*arguments: str | Path, cwd: Path = ROOT, env: dict | None = None,
        capture: bool = False, timeout: int = 55) -> str:
    result = subprocess.run(
        [str(argument) for argument in arguments], cwd=cwd, env=env, check=True,
        text=True, stdout=subprocess.PIPE if capture else None, timeout=timeout,
    )
    return result.stdout or ""


def git(*arguments: str) -> str:
    return run("git", *arguments, capture=True).strip()


def clean_revision() -> str:
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("desktop releases require a clean, committed input checkout")
    return git("rev-parse", "HEAD^{commit}")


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


def checked_window_shell() -> str:
    entry = git("ls-tree", "HEAD", "--", WINDOW_SHELL)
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


def native_inputs() -> dict:
    inputs = {path: git("rev-parse", f"HEAD:{path}") for path in LOCKED_BUILD_INPUTS}
    inputs[WINDOW_SHELL] = checked_window_shell()
    return {
        "target": TARGET,
        "minimum_macos": MINIMUM_MACOS,
        "inputs": inputs,
        "desktop_icon_sha256": hashlib.sha256(desktop_icon_source()).hexdigest(),
        "rustc": run("rustc", "-vV", capture=True).strip(),
        "xcode_sdk": run("xcrun", "--sdk", "macosx", "--show-sdk-version", capture=True).strip(),
        "tauri": run(*TAURI, "--version", cwd=DESKTOP, capture=True).strip(),
    }


def native_environment() -> dict:
    return dict(
        os.environ, CARGO_TARGET_DIR=str(NATIVE_TARGET), CARGO_BUILD_JOBS="2",
        CARGO_INCREMENTAL="0", MACOSX_DEPLOYMENT_TARGET=MINIMUM_MACOS,
    )


def native_binary_hashes() -> dict[str, str]:
    return {
        "sha256": sha256(NATIVE_BINARY),
        "background_activity_sha256": sha256(BACKGROUND_BINARY),
    }


def ensure_icons() -> None:
    """Generate the gitignored app icons from `web/public/icon.svg` unless they are current."""
    icons = DESKTOP / "src-tauri" / "icons"
    stamp = icons / "source.txt"
    icon_source = hashlib.sha256(desktop_icon_source()).hexdigest() + "\n"
    if all((icons / name).is_file() for name in ("icon.png", "icon.icns", "source.txt")) and stamp.read_text() == icon_source:
        return
    icons.mkdir(parents=True, exist_ok=True)
    source = icons / "source.svg"
    source.write_bytes(desktop_icon_source())
    run(*TAURI, "icon", source, "--output", icons, cwd=DESKTOP)
    stamp.write_text(icon_source)


def build_native(timeout: int) -> None:
    clean_revision()
    ensure_icons()
    inputs = native_inputs()
    run(*TAURI, "build", "--target", TARGET, "--no-bundle", "--ci", "--", "--locked",
        cwd=DESKTOP, env=native_environment(), timeout=timeout)
    run("cargo", "build", "--release", "--locked", "--target", TARGET,
        "--bin", BACKGROUND_EXECUTABLE, "--features", "background-activity-executable,custom-protocol",
        cwd=DESKTOP / "src-tauri", env=native_environment(), timeout=timeout)
    if checked_window_shell() != inputs["inputs"][WINDOW_SHELL]:
        raise ValueError("shared window shell pin changed during the native build")
    (SCRATCH / "native.json.tmp").write_bytes(json_bytes(inputs | native_binary_hashes()))
    (SCRATCH / "native.json.tmp").replace(NATIVE_RECEIPT)


def _locked_wheels(path: Path) -> dict[str, dict]:
    platform_version = tuple(map(int, MINIMUM_MACOS.split(".")))
    platforms = list(mac_platforms(platform_version, "arm64"))
    python = tuple(map(int, PYTHON_MINOR_VERSION.split(".")))
    supported = [
        *cpython_tags(python, platforms=platforms),
        *compatible_tags(python, interpreter="cp{}{}".format(*python), platforms=platforms),
    ]
    preference = {tag: index for index, tag in enumerate(supported)}
    marker_env = {
        "implementation_name": "cpython", "implementation_version": PYTHON_VERSION,
        "os_name": "posix", "platform_machine": "arm64", "platform_python_implementation": "CPython",
        "platform_release": "23.0.0", "platform_system": "Darwin", "platform_version": "",
        "python_full_version": PYTHON_VERSION, "python_version": PYTHON_MINOR_VERSION, "sys_platform": "darwin",
    }
    result = {}
    for package in tomllib.loads(path.read_text())["packages"]:
        marker = package.get("marker")
        if marker and not Marker(marker).evaluate(marker_env):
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


def _release_wheels(stage: Path, manifest: Path) -> tuple[dict[str, dict], dict[str, str]]:
    wheels = _exported_wheels(stage)
    if "warp-lang" in wheels:
        raise ValueError("the macOS MJX CPU profile cannot include warp-lang")
    return wheels, _numerical_wheels(manifest, wheels)


def _unpack_python(resources: Path) -> Path:
    archive = SCRATCH / PYTHON_ARCHIVE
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
        package.extractall(resources, filter="data")
    return resources.parent / PYTHON


def compile_library(python: Path, library: Path) -> None:
    """Compile every module to bytecode that Python loads without checking its source.

    Unpacking an app changes file times, so timestamp-checked bytecode would be ignored. The sealed
    inventory pairs each bytecode file with its source. Forcing replaces any timestamp-checked files
    that earlier build steps wrote, and stripping keeps the build path out of them.
    """
    run(python, "-I", "-B", "-m", "compileall", "-q", "-f", "-j", "0",
        "--invalidation-mode", "unchecked-hash", "-s", library, library)


def _package_python(
    resources: Path, stage: Path, wheel_dir: Path, wheels: dict[str, dict], numerical: dict[str, str],
) -> dict:
    python = _unpack_python(resources)
    dist = stage / "wheel"
    run("uv", "build", "--wheel", "--python", python, "--require-hashes",
        "--build-constraints", DESKTOP / "build-requirements.txt", "--out-dir", dist)
    (feedbax,) = dist.glob("feedbax-*.whl")
    name, version, _, _ = parse_wheel_filename(feedbax.name)
    wheels[name] = {
        "version": str(version), "filename": feedbax.name, "url": feedbax.as_uri(),
        "sha256": sha256(feedbax),
    }
    requirements = stage / "wheels.txt"
    lines = []
    for name, wheel in sorted(wheels.items()):
        if wheel["url"].startswith("file:"):
            requirement = f"{name}=={wheel['version']}"
        else:
            requirement = f"{name} @ {wheel['url']}"
        lines.append(f"{requirement} --hash=sha256:{wheel['sha256']}\n")
    requirements.write_text("".join(lines))
    site = Path(run(python, "-I", "-B", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))",
                    capture=True).strip())
    if not site.resolve().is_relative_to(resources):
        raise ValueError(f"Python package installation would leave the release: {site}")
    run("uv", "pip", "install", "--python", python, "--target", site, "--no-deps", "--only-binary", ":all:",
        "--no-index", "--find-links", dist, "--find-links", wheel_dir, "--link-mode", "copy",
        "--require-hashes", "-r", requirements)
    run("uv", "pip", "check", "--python", python)
    if (site / "bin").exists():
        shutil.rmtree(site / "bin")
    compile_library(python, site.parent)
    return {
        "schema": "feedbax.desktop.dependencies.v1",
        "profile": "mjx-cpu",
        "python": {"version": PYTHON_VERSION, "url": PYTHON_URL, "sha256": PYTHON_SHA256},
        "provider": numerical,
        "uv_lock_sha256": sha256(ROOT / "uv.lock"),
        "wheels": {
            canonicalize_name(name): {k: v for k, v in item.items() if k != "url" or v.startswith("https:")}
            for name, item in sorted(wheels.items())
        },
    }


def _write_background_activity(contents: Path, identifier: str, version: str, build: str) -> str:
    helper_contents = contents / BACKGROUND_APP / "Contents"
    program = contents / BACKGROUND_PROGRAM
    program.parent.mkdir(parents=True)
    shutil.copy2(BACKGROUND_BINARY, program)
    resources = helper_contents / "Resources"
    resources.mkdir()
    icon = plistlib.loads((contents / "Info.plist").read_bytes())["CFBundleIconFile"]
    shutil.copyfile(contents / "Resources" / icon, resources / icon)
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
    path.parent.mkdir(parents=True)
    path.write_bytes(plistlib.dumps({
        "Label": label,
        "BundleProgram": f"Contents/{BACKGROUND_PROGRAM}",
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ExitTimeOut": 45,
    }))
    return relative


def _rust_notices(resources: Path) -> None:
    metadata = json.loads(run(
        "cargo", "metadata", "--manifest-path", DESKTOP / "src-tauri/Cargo.toml",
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


def _write_release_archive(
    app: Path, archive: Path, manifest: dict, signing_identity: str,
) -> dict:
    if manifest["bundle_id"].startswith(FIXTURE_PREFIX):
        for directory, _, _ in os.walk(app, followlinks=False):
            allow_owner_write(Path(directory))
    receipt = seal(app, manifest, signing_identity)
    run("/usr/bin/ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", app, archive,
        timeout=120)
    receipt["archive"] = {"name": archive.name, "sha256": sha256(archive), "bytes": archive.stat().st_size}
    return receipt


def package(args: argparse.Namespace) -> None:
    revision = clean_revision()
    manifest_path = args.numerical_manifest.resolve(strict=True)
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    if not re.fullmatch(r"[1-9][0-9]*(?:\.[0-9]+){0,2}", args.build_number):
        raise ValueError("macOS bundle build number must be a positive numeric version")
    identifier = PRODUCTION_BUNDLE_ID
    fixture = {}
    if args.fixture_name is not None:
        identifier = FIXTURE_PREFIX + args.fixture_name
        root = fixture_root(args.fixture_name)
        if len(os.fsencode(root / CONTROL_SOCKET)) > SOCKET_ADDRESS_LIMIT:
            raise ValueError(f"fixture name {args.fixture_name!r} makes its control socket path exceed the macOS limit")
        fixture["fixture_root"] = str(root)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".studio-package-", dir=output.parent) as temporary:
        stage = Path(temporary)
        wheels, numerical = _release_wheels(stage, manifest_path)
        expected = native_inputs() | native_binary_hashes()
        if json.loads(NATIVE_RECEIPT.read_bytes()) != expected:
            raise ValueError("native input or binary changed; run the native build phase")
        config = json.dumps({
            "identifier": identifier, "version": version,
            "bundle": {"macOS": {"bundleVersion": args.build_number}},
        })
        run(*TAURI, "bundle", "--target", TARGET, "--bundles", "app", "--no-sign", "--ci",
            "--config", config, cwd=DESKTOP, env=native_environment())
        app = stage / APP_NAME
        (NATIVE_BINARY.parent / "bundle" / "macos" / APP_NAME).rename(app)
        contents = app / "Contents"
        if fixture:
            info = contents / "Info.plist"
            document = plistlib.loads(info.read_bytes())
            document["CFBundleName"] = f"Feedbax Studio Fixture {args.fixture_name}"
            document["CFBundleDisplayName"] = document["CFBundleName"]
            info.write_bytes(plistlib.dumps(document))
        resources = contents / "Resources"
        resources.mkdir(exist_ok=True)
        installer = resources / "installer"
        installer.mkdir()
        for script in ("install.py", "seal.py"):
            shutil.copyfile(DESKTOP / script, installer / script)
        studio = resources / "studio"
        run("bun", "--bun", "vite", "build", "--outDir", studio, cwd=ROOT / STUDIO_SOURCE,
            env=dict(os.environ, VITE_FEEDBAX_DESKTOP="1"))
        (resources / "mandible-source.json").write_bytes(json_bytes({
            "remote": git("remote", "get-url", "origin"), "commit": revision, "path": STUDIO_SOURCE,
        }))
        dependencies = _package_python(resources, stage, manifest_path.parent, wheels, numerical)
        (resources / "dependencies.json").write_bytes(json_bytes(dependencies))
        run(
            contents / PYTHON, "-I", "-B", "-m", "feedbax.desktop.venue_release",
            ROOT, resources / "runpod", revision, args.runpod_uv.resolve(strict=True),
            args.studio_uv.resolve(strict=True),
        )
        _rust_notices(resources)
        launch_agent = _write_background_activity(contents, identifier, version, args.build_number)
        shutil.copyfile(ROOT / "LICENSE", resources / "Feedbax-LICENSE")
        manifest = {
            "schema": RELEASE_SCHEMA, "service_protocol": 1, "bundle_id": identifier,
            "version": version, "build_number": args.build_number, "source_commit": revision,
            "platform": {"architecture": "arm64", "minimum_macos": MINIMUM_MACOS},
            "native_build": expected,
            "tooling": {
                "bun": run("bun", "--version", capture=True).strip(),
                "uv": run("uv", "--version", capture=True).strip(),
            },
            "dependency_manifest_sha256": sha256(resources / "dependencies.json"),
            "resources": {
                "launcher": LAUNCHER, "python": PYTHON, "studio": "Resources/studio",
                "dependencies": "Resources/dependencies.json", "launch_agent": launch_agent,
                "background_activity": BACKGROUND_PROGRAM,
                "installer": "Resources/installer",
                "runpod_environment": "Resources/runpod/environment.json",
                "runpod_source": "Resources/runpod/source",
                "runpod_uv": "Resources/runpod/uv",
                "uv": "Resources/uv",
            },
        } | fixture
        if clean_revision() != revision:
            raise ValueError("source revision changed during packaging")
        if checked_window_shell() != expected["inputs"][WINDOW_SHELL]:
            raise ValueError("shared window shell pin changed during packaging")
        archive = stage / "Feedbax-Studio-macos-arm64.zip"
        receipt = _write_release_archive(app, archive, manifest, args.signing_identity)
        result = stage / "release"
        result.mkdir()
        archive.rename(result / archive.name)
        (result / "receipt.json").write_bytes(json_bytes(receipt))
        result.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("icons")
    wheels = sub.add_parser("wheels")
    wheels.add_argument("--cache", type=Path, required=True)
    native = sub.add_parser("native")
    native.add_argument("--timeout", type=int, default=180)
    bundle = sub.add_parser("bundle")
    bundle.add_argument("--output", type=Path, required=True)
    bundle.add_argument("--build-number", required=True)
    bundle.add_argument("--signing-identity", required=True)
    bundle.add_argument("--fixture-name")
    bundle.add_argument("--numerical-manifest", type=Path, required=True)
    bundle.add_argument("--runpod-uv", type=Path, required=True)
    bundle.add_argument("--studio-uv", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "icons":
        ensure_icons()
        return
    if args.action == "wheels":
        print(stage_numerical_wheels(args.cache.resolve()))
        return
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.error("packaging requires macOS on Apple Silicon")
    SCRATCH.mkdir(exist_ok=True)
    if args.action == "native":
        build_native(args.timeout)
    else:
        package(args)


if __name__ == "__main__":
    main()
