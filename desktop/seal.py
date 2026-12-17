"""Sign and verify the exact macOS Studio app payload."""

from __future__ import annotations

import ctypes
import functools
import hashlib
import json
import os
import plistlib
import re
import shutil
import stat
import subprocess
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

APP_NAME = "Feedbax Studio.app"
STAGED_BUNDLE = "Feedbax Studio"
"""The bundle's name in a staged release: executing a program inside a folder named *.app registers it with Launch
Services."""
RELEASE_SCHEMA = "feedbax.desktop.release.v2"
RECEIPT_SCHEMA = "feedbax.desktop.receipt.v2"
SERVICE_PROTOCOL = 3
"""`feedbax.desktop.release.SERVICE_PROTOCOL`."""
PRODUCTION_BUNDLE_ID = "org.feedbax.studio"
FIXTURE_PREFIX = f"{PRODUCTION_BUNDLE_ID}.fixture."
LAUNCHER = "MacOS/feedbax-studio"
BACKGROUND_NAME = "Feedbax Background Activity"
BACKGROUND_EXECUTABLE = "feedbax-background-activity"
BACKGROUND_APP = f"Helpers/{BACKGROUND_NAME}.app"
BACKGROUND_PROGRAM = f"{BACKGROUND_APP}/Contents/MacOS/{BACKGROUND_EXECUTABLE}"
MANIFEST = "Resources/release.json"
FIXTURE_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_HELPER = (*BACKGROUND_APP.split("/"), "Contents")
RUNTIME_BUNDLE = "Frameworks/Feedbax Runtime.bundle"
"""Python and the third-party packages, signed as nested code so that the outer signature records it by its hash."""
RUNTIME_IDENTIFIER = f"{PRODUCTION_BUNDLE_ID}.runtime"
RUNTIME_PYTHON = f"{RUNTIME_BUNDLE}/Contents/Resources/python"
PACKAGES = "Resources/feedbax"
"""The Feedbax package and its dist-info, outside the runtime so that a new Feedbax does not re-sign the runtime; a
path file in the runtime's site-packages adds it to `sys.path`."""
FEEDBAX_PROJECT = "Resources/feedbax-project"
"""The Feedbax project of the release's commit, read-only: the one copy of Feedbax that a project tracking the release
locks and that the RunPod venue ships. Its `feedbax` package is the one at `PACKAGES`."""
RUNPOD_ENVIRONMENT = "Resources/runpod/environment.json"
COMPONENTS = ("launcher", "runtime", "studio", "uv", "installer", "feedbax", "venue", "release")
_ROOTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("feedbax", tuple(PACKAGES.split("/"))),
    ("runtime", tuple(RUNTIME_BUNDLE.split("/"))),
    ("studio", ("Resources", "studio")),
    ("uv", ("Resources", "uv")),
    ("installer", ("Resources", "installer")),
    ("venue", tuple(FEEDBAX_PROJECT.split("/"))),
    ("venue", tuple(RUNPOD_ENVIRONMENT.split("/"))),
    ("launcher", ("Resources", "icon.icns")),
    ("launcher", ("Resources", "rust-notices.json")),
    ("launcher", ("Resources", "rust-standard-library-notices")),
    ("launcher", (*_HELPER, "Resources")),
    ("release", ("Info.plist",)),
    ("release", ("MacOS",)),
    ("release", ("_CodeSignature",)),
    ("release", ("Library",)),
    ("release", (*_HELPER, "Info.plist")),
    ("release", (*_HELPER, "MacOS")),
    ("release", (*_HELPER, "_CodeSignature")),
    ("release", ("Resources", "release.json")),
    ("release", ("Resources", "mandible-source.json")),
    ("release", ("Resources", "dependencies.json")),
    ("release", ("Resources", "Feedbax-LICENSE")),
)
"""Each component's roots beneath `Contents`, most specific first. A directory root owns everything beneath it except a
deeper root of another component."""
_RUNTIME_PYTHON_PARTS = tuple(RUNTIME_PYTHON.split("/"))
_SEALED_RELEASE_ROOTS = ("Resources/release.json", "_CodeSignature")
"""Release roots written by sealing itself, after the component table is."""
SEAL_GUARD = 180
"""Signing or verifying the whole bundle, which reads every file; measured 6.8 s idle, 22 s at load 88, over 45 s at
load 130."""
_MACH_O_MAGIC = {
    bytes.fromhex(value) for value in ("cffaedfe", "feedfacf", "cafebabe", "cafebabf")
}
_BUILD_RPATHS = {
    "scipy": frozenset({
        "/opt/homebrew/Cellar/gcc@13/13.4.0/lib/gcc/13",
        "/opt/homebrew/Cellar/gcc@13/13.4.0/lib/gcc/13/gcc",
        "/opt/homebrew/Cellar/gcc@13/13.4.0/lib/gcc/13/gcc/aarch64-apple-darwin23/13",
    }),
    "sklearn": frozenset({"/Users/runner/miniconda3/envs/build/lib"}),
    "mujoco": frozenset({"/Volumes/BuildData/foundry_bot/w/src/release"}),
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(document: object) -> bytes:
    return (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()


def command(*args: str | Path, timeout: int = 45) -> str:
    result = subprocess.run(
        [str(arg) for arg in args],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    return result.stdout


def _entries(root: Path) -> Iterator[tuple[str, Path]]:
    for path in sorted(root.rglob("*")):
        yield path.relative_to(root).as_posix(), path


_DEPTH = max(len(pattern) for _, pattern in _ROOTS)


def component_root(relative: str) -> tuple[str, str]:
    """Return the component that owns a path beneath `Contents`, and the root through which it owns it."""
    return _owner("/".join(relative.split("/", _DEPTH)[:_DEPTH]))


@functools.cache
def _owner(prefix: str) -> tuple[str, str]:
    parts = prefix.split("/")
    for name, pattern in _ROOTS:
        if len(parts) >= len(pattern) and all(map(fnmatchcase, parts, pattern)):
            return name, "/".join(parts[:len(pattern)])
    raise ValueError(f"no release component owns {prefix}")


def component_roots(contents: Path, name: str) -> list[Path]:
    """The roots of one component present in a bundle."""
    found = []
    for owner, pattern in _ROOTS:
        if owner == name:
            found.extend(sorted(contents.glob("/".join(pattern))))
    return found


def components_records(manifest: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The inventory and native records, digest and paths of each component of a sealed manifest."""
    return {
        name: records | {key: manifest["components"][name][key] for key in ("digest", "paths")}
        for name, records in _grouped(manifest["inventory"], manifest["native"]).items()
    }


def _grouped(inventory: Mapping[str, Any], native: Mapping[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = {name: {"inventory": {}, "native": {}} for name in COMPONENTS}
    for kind, records in (("inventory", inventory), ("native", native)):
        for path, record in records.items():
            grouped[component_root(path)[0]][kind][path] = record
    return grouped


def _component_digests(
    inventory: Mapping[str, Any], native: Mapping[str, Any], names: Iterable[str] = COMPONENTS,
) -> dict[str, str]:
    grouped = _grouped(inventory, native)
    return {name: hashlib.sha256(json_bytes(grouped[name])).hexdigest() for name in names}


def _component_files(contents: Path, names: Iterable[str]) -> list[tuple[str, Path]]:
    """Every non-directory entry of the named components, found by walking only their roots."""
    names = frozenset(names)
    found: dict[str, Path] = {}
    for name in names:
        for root in component_roots(contents, name):
            relative = root.relative_to(contents).as_posix()
            entries = [(relative, root)] if root.is_symlink() or not root.is_dir() else [
                (f"{relative}/{inner}", path) for inner, path in _files(root)
            ]
            found.update((path, entry) for path, entry in entries if component_root(path)[0] in names)
    return list(found.items())


_CLONE_NOFOLLOW = 0x0001
_CLONE_NOOWNERCOPY = 0x0002
_libc = ctypes.CDLL(None, use_errno=True)


def clone(source: Path, destination: Path) -> None:
    """Clone a file or a whole directory tree with one APFS `clonefile` call."""
    if _libc.clonefile(os.fsencode(source), os.fsencode(destination), _CLONE_NOFOLLOW | _CLONE_NOOWNERCOPY):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))


def discard(path: Path) -> None:
    """Remove a file or tree, including read-only directories such as the bundled venue snapshot."""
    if path.is_symlink() or not path.is_dir():
        path.unlink()
        return
    for directory, _, _ in os.walk(path, followlinks=False):
        allow_owner_write(Path(directory))
    shutil.rmtree(path)


def allow_owner_write(path: Path) -> int | None:
    """Make an owned staging entry writable and return its previous mode if changed."""
    original = path.lstat().st_mode
    if stat.S_ISLNK(original) or original & stat.S_IWUSR:
        return None
    mode = stat.S_IMODE(original)
    path.chmod(mode | stat.S_IWUSR)
    return mode


def clear_bundle_attributes(roots: Iterable[Path]) -> None:
    """Clear extended attributes beneath each root without following links."""
    roots = [root for root in roots if root.exists() or root.is_symlink()]
    changed: list[tuple[Path, int]] = []
    try:
        for root in roots:
            for path in (root, *(path for _, path in _entries(root))):
                if (mode := allow_owner_write(path)) is not None:
                    changed.append((path, mode))
        if roots:
            command("xattr", "-crs", *roots)
    finally:
        for path, mode in reversed(changed):
            path.chmod(mode)


def _unsealed(relative: str) -> bool:
    return relative in (MANIFEST, LAUNCHER) or relative == "_CodeSignature" or relative.startswith("_CodeSignature/")


def _files(contents: Path) -> list[tuple[str, Path]]:
    """Every non-directory entry beneath `contents`, by relative path."""
    entries: list[tuple[str, Path]] = []

    def walk(directory: str, prefix: str) -> None:
        with os.scandir(directory) as found:
            for entry in found:
                relative = prefix + entry.name
                if entry.is_dir(follow_symlinks=False):
                    walk(entry.path, relative + "/")
                else:
                    entries.append((relative, Path(entry.path)))

    walk(str(contents), "")
    return entries


def _record(contents: Path, relative: str, path: Path) -> dict[str, Any]:
    info = os.lstat(path)
    if stat.S_ISLNK(info.st_mode):
        target = os.readlink(path)
        if Path(target).is_absolute() or not path.resolve(strict=True).is_relative_to(contents):
            raise ValueError(f"payload symlink leaves the installed release: {relative}")
        return {"link": target}
    if stat.S_ISREG(info.st_mode):
        digest = hashlib.sha256()
        with open(path, "rb", buffering=0) as stream:
            while block := stream.read(1 << 20):
                digest.update(block)
        return {"sha256": digest.hexdigest(), "size": info.st_size, "mode": stat.S_IMODE(info.st_mode)}
    raise ValueError(f"unsupported payload entry {relative}")


def _inventory(
    contents: Path, *, sealed: bool, entries: list[tuple[str, Path]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Hash entries (all of `contents` by default) in parallel; unsealed, omit what signing writes."""
    selected = [
        (relative, path) for relative, path in (_files(contents) if entries is None else entries)
        if sealed or not _unsealed(relative)
    ]
    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 1)) as pool:
        records = pool.map(lambda entry: _record(contents, *entry), selected)
        return dict(zip((relative for relative, _ in selected), records))


def _macho_files(entries: Iterable[tuple[str, Path]]) -> list[Path]:
    result = []
    for _, path in entries:
        if path.is_symlink() or not path.is_file():
            continue
        with path.open("rb") as stream:
            if stream.read(4) in _MACH_O_MAGIC:
                result.append(path)
    return result


def _loader_references(block: str) -> set[tuple[str, str]]:
    references = set()
    for load_command in re.split(r"^Load command \d+\n", block, flags=re.M):
        operation = re.search(r"^\s*cmd (LC_\w+)$", load_command, re.M)
        reference = re.search(r"^\s*(?:name|path) (.+?) \(offset", load_command, re.M)
        if operation is None or reference is None:
            continue
        kind = operation[1]
        if kind == "LC_RPATH" or (kind.endswith("_DYLIB") and kind != "LC_ID_DYLIB"):
            references.add((kind, reference[1]))
    return references


def relocate_and_inventory_native(
    contents: Path, minimum: str, entries: Iterable[tuple[str, Path]],
) -> dict[str, dict[str, Any]]:
    """Record arm64 deployment targets of the given entries and reject external developer dylib paths."""
    files = _macho_files(entries)
    records = {}
    for start in range(0, len(files), 50):
        batch = files[start:start + 50]
        output = command("xcrun", "otool", "-arch", "arm64", "-l", *batch)
        for index, path in enumerate(batch):
            marker = f"{path}:\n"
            if marker not in output:
                raise ValueError(f"missing arm64 load commands for {path}")
            block = output.split(marker, 1)[1]
            if index + 1 < len(batch):
                block = block.split(f"{batch[index + 1]}:\n", 1)[0]
            versions = re.findall(r"\bminos ([0-9.]+)", block)
            if not versions and "LC_VERSION_MIN_MACOSX" in block:
                versions = re.findall(
                    r"LC_VERSION_MIN_MACOSX\s+cmdsize \d+\s+version ([0-9.]+)", block
                )
            if len(versions) != 1:
                raise ValueError(f"cannot prove a single macOS deployment target for {path}")
            def version_parts(value: str) -> tuple[int, ...]:
                return tuple(int(part) for part in (value + ".0.0").split(".")[:3])
            if version_parts(versions[0]) > version_parts(minimum):
                raise ValueError(f"{path} requires macOS {versions[0]}, above declared {minimum}")
            relative = path.relative_to(contents)
            parts = relative.parts
            runtime = len(_RUNTIME_PYTHON_PARTS)
            in_site_packages = (
                len(parts) > runtime + 3 and parts[:runtime + 1] == (*_RUNTIME_PYTHON_PARTS, "lib")
                and parts[runtime + 2] == "site-packages"
            )
            package = parts[runtime + 3] if in_site_packages else ""
            references = _loader_references(block)
            removed = sorted(
                reference for kind, reference in references
                if kind == "LC_RPATH" and reference in _BUILD_RPATHS.get(package, ())
            )
            if removed:
                command(
                    "xcrun", "install_name_tool",
                    *(argument for reference in removed for argument in ("-delete_rpath", reference)),
                    path,
                )
                actual = _loader_references(command("xcrun", "otool", "-arch", "arm64", "-l", path))
                if actual != references - {("LC_RPATH", reference) for reference in removed}:
                    raise ValueError(f"unexpected loader changes while relocating {relative}")
                references = actual
            for _, reference in references:
                if not reference.startswith((
                    "/System/Library/", "/usr/lib/", "@loader_path/", "@executable_path/", "@rpath/"
                )) and reference not in ("@loader_path", "@executable_path"):
                    raise ValueError(f"{path} loads a library outside the app or OS: {reference}")
            records[relative.as_posix()] = {
                "architecture": "arm64",
                "minimum_macos": versions[0],
                "load_references": sorted({reference for _, reference in references}),
                **({"removed_build_rpaths": removed} if removed else {}),
            }
    return records


def resolve_identity(value: str) -> tuple[str, str]:
    if value == "-":
        return value, "ad-hoc"
    matches = []
    for fingerprint, name in re.findall(
        r'^\s*\d+\) ([0-9A-F]{40}) "([^"\n]+)"',
        command("security", "find-identity", "-v", "-p", "codesigning"),
        re.M,
    ):
        if value in (fingerprint, name):
            matches.append((fingerprint, name))
    if len(matches) != 1:
        raise ValueError("configured signing identity must select exactly one valid certificate")
    fingerprint, name = matches[0]
    if name.startswith("Apple Development: "):
        return fingerprint, "apple-development"
    raise ValueError("local packaging supports an Apple Development identity or explicit ad-hoc")


def background_identifier(bundle_id: str) -> str:
    return f"{bundle_id}.background-activity"


def fixtures() -> Path:
    return Path.home() / ".feedbax-fixtures"


def fixture_root(name: str) -> Path:
    """Return the one folder that holds a fixture's app and its state."""
    if not FIXTURE_NAME.fullmatch(name):
        raise ValueError(f"fixture names are lowercase words joined by hyphens: {name!r}")
    return fixtures() / name


def installation_path(bundle_id: str) -> Path:
    """Return the only path at which a release with this identifier is installed."""
    if bundle_id == PRODUCTION_BUNDLE_ID:
        return Path.home() / "Applications" / APP_NAME
    if bundle_id.startswith(FIXTURE_PREFIX):
        return fixture_root(bundle_id.removeprefix(FIXTURE_PREFIX)) / APP_NAME
    raise ValueError(f"unsupported Studio bundle identifier {bundle_id!r}")


def _verify_background_layout(contents: Path, manifest: dict[str, Any]) -> Path | None:
    bundle_id = manifest["bundle_id"]
    resources = manifest["resources"]
    program = resources.get("background_activity")
    # The shared executable was registered under a requirement for the outer app.
    label = background_identifier(bundle_id) if program is not None else f"{bundle_id}.runtime"
    if resources["launch_agent"] != f"Library/LaunchAgents/{label}.plist":
        raise ValueError("Studio LaunchAgent does not match the application identity")
    agent = plistlib.loads((contents / resources["launch_agent"]).read_bytes())
    if agent.get("Label") != label or agent.get("BundleProgram") != f"Contents/{program or LAUNCHER}":
        raise ValueError("Studio LaunchAgent does not match the declared background executable")
    if program is None:
        if agent.get("ProgramArguments") != [Path(LAUNCHER).name, "service", "serve"]:
            raise ValueError("unsupported earlier Studio background executable")
        return None
    if program != BACKGROUND_PROGRAM or "ProgramArguments" in agent:
        raise ValueError("invalid Studio background executable location or arguments")
    helper = contents / BACKGROUND_APP
    info = plistlib.loads((helper / "Contents" / "Info.plist").read_bytes())
    if (
        info.get("CFBundleIdentifier") != background_identifier(bundle_id)
        or info.get("CFBundleExecutable") != BACKGROUND_EXECUTABLE
        or info.get("CFBundlePackageType") != "APPL"
        or info.get("CFBundleShortVersionString") != manifest["version"]
        or info.get("CFBundleVersion") != manifest["build_number"]
        or info.get("LSMinimumSystemVersion") != manifest["platform"]["minimum_macos"]
        or info.get("LSUIElement") is not True
        or {"CFBundleDocumentTypes", "CFBundleURLTypes", "UTExportedTypeDeclarations",
            "UTImportedTypeDeclarations"}.intersection(info)
    ):
        raise ValueError("Background Activity does not match the declared helper identity")
    return helper


def seal(
    app: Path, manifest: dict[str, Any], signing_identity: str, keys: Mapping[str, str],
    kept: Mapping[str, Mapping[str, Any]],
) -> None:
    """Sign the bundle and write its manifest, taking the records of each kept component as given.

    A kept component's files are neither hashed, inspected nor signed: they are the files its records describe, which
    the verification that follows sealing checks with everything else.
    """
    contents = app / "Contents"
    identity, classification = resolve_identity(signing_identity)
    if (
        (contents / MANIFEST).exists() or (contents / "_CodeSignature").exists()
        or (contents / BACKGROUND_APP / "Contents" / "_CodeSignature").exists()
    ):
        raise ValueError("sealing requires an unsigned bundle")
    if set(keys) != set(COMPONENTS) or not set(kept) <= set(COMPONENTS) - {"release"}:
        raise ValueError("sealing requires a key for every component and cannot keep the release")
    helper = _verify_background_layout(contents, manifest)
    if helper is None:
        raise ValueError("sealing requires a dedicated Background Activity app")
    built = [name for name in COMPONENTS if name not in kept]
    fresh = _component_files(contents, built)
    clear_bundle_attributes(
        contents / root for root in sorted({component_root(relative)[1] for relative, _ in fresh})
    )
    native = relocate_and_inventory_native(contents, manifest["platform"]["minimum_macos"], fresh)
    if LAUNCHER not in native or BACKGROUND_PROGRAM not in native:
        raise ValueError("the launcher and Background Activity must be native arm64 executables")
    for relative in native:
        if relative not in (LAUNCHER, BACKGROUND_PROGRAM):
            command("codesign", "--force", "--sign", identity, "--timestamp=none", contents / relative)
    if "runtime" not in kept:
        command("codesign", "--force", "--sign", identity, "--timestamp=none", contents / RUNTIME_BUNDLE,
                timeout=SEAL_GUARD)
    command("codesign", "--force", "--sign", identity, "--timestamp=none", helper)
    files = _component_files(contents, built)
    inventory = _inventory(contents, sealed=False, entries=files)
    digests = _component_digests(inventory, native, built)
    paths: dict[str, set[str]] = {name: set() for name in COMPONENTS}
    for name, records in kept.items():
        native |= records["native"]
        inventory |= records["inventory"]
        digests[name] = records["digest"]
        paths[name].update(records["paths"])
    for relative, _ in files:
        name, root = component_root(relative)
        paths[name].add(root)
    paths["release"].update(_SEALED_RELEASE_ROOTS)
    manifest["native"] = native
    manifest["inventory"] = inventory
    manifest["components"] = {
        name: {"key": keys[name], "digest": digests[name], "paths": sorted(paths[name])} for name in COMPONENTS
    }
    manifest["signing"] = {
        "classification": classification,
        "identity": identity,
        "hardened_runtime": False,
        "notarization": "not-requested",
    }
    (contents / MANIFEST).write_bytes(json_bytes(manifest))
    command("codesign", "--force", "--sign", identity, "--timestamp=none", app, timeout=SEAL_GUARD)


def _verify_components(
    contents: Path, manifest: Mapping[str, Any], files: Iterable[str], built: frozenset[str],
) -> None:
    declared = manifest["components"]
    if set(declared) != set(COMPONENTS):
        raise ValueError("the release does not declare exactly the known components")
    digests = _component_digests(manifest["inventory"], manifest["native"], built)
    for name, component in declared.items():
        if name in digests and component["digest"] != digests[name]:
            raise ValueError(f"the {name} component does not match its records")
        for root in component["paths"]:
            if component_root(root) != (name, root) or not (contents / root).exists():
                raise ValueError(f"the {name} component declares a path it does not own: {root}")
    for relative in files:
        name, root = component_root(relative)
        if root not in declared[name]["paths"]:
            raise ValueError(f"{relative} lies outside the paths of its component {name}")


def verify(app: Path, built: Iterable[str] = COMPONENTS) -> dict[str, Any]:
    """Validate the Apple seal and the manifest inventory of the components in `built`, and return the receipt.

    The other components are taken as their records describe them: their files must be the ones recorded, but are not
    hashed, and nested code among them is checked only by the hash the outer signature records for it. Verifying every
    component checks every nested signature in depth.
    """
    built = frozenset(built)
    if not built <= set(COMPONENTS):
        raise ValueError(f"unknown release components: {sorted(built - set(COMPONENTS))}")
    contents = app.resolve(strict=True) / "Contents"
    manifest_path = contents / MANIFEST
    manifest = json.loads(manifest_path.read_bytes())
    if manifest.get("schema") != RELEASE_SCHEMA or manifest.get("service_protocol") != SERVICE_PROTOCOL:
        raise ValueError("unsupported desktop release manifest")
    info = plistlib.loads((contents / "Info.plist").read_bytes())
    bundle_id = manifest["bundle_id"]
    if (
        info.get("CFBundleIdentifier") != bundle_id
        or info.get("CFBundleExecutable") != Path(LAUNCHER).name
        or info.get("CFBundleVersion") != manifest["build_number"]
    ):
        raise ValueError("Info.plist does not identify the declared release")
    if bundle_id == PRODUCTION_BUNDLE_ID:
        if "fixture_root" in manifest:
            raise ValueError("production release cannot declare a fixture root")
    elif installation_path(bundle_id).parent != Path(manifest["fixture_root"]):
        raise ValueError("fixture release must keep its state in its own fixture folder")
    for role, relative in manifest["resources"].items():
        resource = contents / relative
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError(f"invalid installed resource role {role}")
        if not resource.resolve(strict=True).is_relative_to(contents):
            raise ValueError(f"installed resource leaves the release: {role}")
    if sha256(contents / manifest["resources"]["dependencies"]) != manifest["dependency_manifest_sha256"]:
        raise ValueError("installed dependency manifest does not match its declared identity")
    helper = _verify_background_layout(contents, manifest)
    if "runtime" in built:
        command("codesign", "--verify", "--deep", "--strict", app, timeout=SEAL_GUARD)
    else:
        command("codesign", "--verify", "--strict", app, *(() if helper is None else (helper,)), timeout=SEAL_GUARD)
    # Code-signing verification alone does not account for mode or extra files.
    files = _files(contents)
    fresh = [(relative, path) for relative, path in files if component_root(relative)[0] in built]
    inventory = _inventory(contents, sealed=True, entries=fresh)
    recorded = manifest["inventory"]
    for relative, _ in files:
        if component_root(relative)[0] not in built:
            if relative not in recorded:
                raise ValueError("sealed payload does not match the release inventory")
            inventory[relative] = recorded[relative]
    payload = {path: value for path, value in inventory.items() if not _unsealed(path)}
    if payload != recorded:
        raise ValueError("sealed payload does not match the release inventory")
    _verify_components(contents, manifest, inventory, built)
    description = command("codesign", "--display", "--verbose=4", app)
    cdhash = re.search(r"^CDHash=([a-f0-9]+)$", description, re.M)
    team = re.search(r"^TeamIdentifier=(.+)$", description, re.M)
    authorities = re.findall(r"^Authority=(.+)$", description, re.M)
    classification = (
        "apple-development" if authorities and authorities[0].startswith("Apple Development: ")
        else "ad-hoc" if "Signature=adhoc" in description else "unrecognized"
    )
    if cdhash is None or classification != manifest["signing"]["classification"]:
        raise ValueError("outer signature class or CDHash does not match the release policy")
    if helper is not None:
        helper_signature = command("codesign", "--display", "--verbose=4", helper)
        helper_team = re.search(r"^TeamIdentifier=(.+)$", helper_signature, re.M)
        if (
            f"Identifier={background_identifier(bundle_id)}" not in helper_signature.splitlines()
            or (helper_team[1] if helper_team else None) != (team[1] if team else None)
            or re.findall(r"^Authority=(.+)$", helper_signature, re.M) != authorities
        ):
            raise ValueError("Background Activity code signature does not match the Studio release")
    return {
        "schema": RECEIPT_SCHEMA,
        "bundle_id": bundle_id,
        "version": manifest["version"],
        "build_number": manifest["build_number"],
        "source_commit": manifest["source_commit"],
        "manifest_sha256": inventory[MANIFEST]["sha256"],
        "dependency_manifest_sha256": manifest["dependency_manifest_sha256"],
        "sealed_tree_sha256": hashlib.sha256(json_bytes(inventory)).hexdigest(),
        "sealed_file_bytes": sum(item.get("size", 0) for item in inventory.values()),
        "signing": {
            "classification": classification,
            "cdhash": cdhash[1],
            "team": team[1] if team else None,
            "notarization": "not-requested",
        },
    }
