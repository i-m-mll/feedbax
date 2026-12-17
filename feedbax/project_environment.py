"""The Python environment a Studio project's code runs in: the uv project that contains its folder."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import csv
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from importlib import metadata
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
import time
import tomllib
from urllib.parse import urlsplit
from urllib.request import url2pathname

from feedbax._private_json import read_private_json, write_private_json
from feedbax import __version__
from feedbax.contracts.strict_json import strict_json_loads
from feedbax.host.python import BYTECODE_DIRECTORY, python_argv
from feedbax.contracts.service import HostSource
from feedbax.host.source import host_source
from feedbax.plugins.bootstrap import PackageLoadFailure
from feedbax.plugins.declarations import DistributionSource, declaration_package
from feedbax.validity.environment import EnvironmentSnapshot, installed_versions
from feedbax.validity.source import SourceCatalog, source_catalog

ENVIRONMENT_VARIABLE = "FEEDBAX_STUDIO_ENVIRONMENT"
"""Names the uv project whose environment a Studio backend was started in; unset in Studio's own runtime."""

_FEEDBAX_PROBE = (
    "import json, sysconfig, importlib.util as u, importlib.metadata as m; "
    "spec = u.find_spec('feedbax'); "
    "print(json.dumps(None if spec is None or any(u.find_spec(name) is None for name in ('fastapi', 'uvicorn')) "
    "else {'package': spec.submodule_search_locations[0], 'version': m.version('feedbax'), "
    "'magic': u.MAGIC_NUMBER.hex(), 'site_packages': sysconfig.get_path('purelib'), "
    "'stdlib': sysconfig.get_path('stdlib')}))"
)
_LOG = logging.getLogger("uvicorn.error")
_PREPARE_SECONDS = 520


@dataclass(frozen=True)
class StudioRuntime:
    """No ``pyproject.toml`` lies at or above the folder: the project uses Studio's own runtime and its built-ins."""


@dataclass(frozen=True)
class UvProject:
    root: Path
    """The directory holding the ``pyproject.toml`` and ``uv.lock`` that define the environment."""
    interpreter: Path
    """The environment's Python, after ``uv sync --locked``."""
    feedbax: Path
    """The ``feedbax`` package directory that interpreter imports."""
    source: HostSource
    """The bytes of that package when the environment was last checked."""


type ProjectEnvironment = StudioRuntime | UvProject


class EnvironmentFault(StrEnum):
    LOCK_STALE = "lock_stale"
    SYNC_FAILED = "sync_failed"
    NO_FEEDBAX = "no_feedbax"
    NO_UV = "no_uv"
    FEEDBAX_DIFFERS = "feedbax_differs"


@dataclass(frozen=True)
class EnvironmentFailure:
    fault: EnvironmentFault
    root: Path
    reason: str
    """uv's own message, or what the environment lacks."""
    feedbax: Path | None = None
    """For ``FEEDBAX_DIFFERS``, the Feedbax project the environment must lock: the one Studio runs."""

    def __str__(self) -> str:
        fix = {
            EnvironmentFault.LOCK_STALE: f"Run `uv lock --project {self.root}` to update the lock.",
            EnvironmentFault.SYNC_FAILED: f"Fix {self.root / 'pyproject.toml'} until `uv sync --locked` succeeds there.",
            EnvironmentFault.NO_FEEDBAX: f"Add `feedbax[web]` to the dependencies in {self.root / 'pyproject.toml'}.",
            EnvironmentFault.NO_UV: "Install uv: https://docs.astral.sh/uv/",
            EnvironmentFault.FEEDBAX_DIFFERS: (
                f"Lock Feedbax in {self.root / 'pyproject.toml'} to the Feedbax project at {self.feedbax}, "
                "which Studio runs."
            ),
        }[self.fault]
        return f"Studio cannot make the environment of {self.root / 'pyproject.toml'}.\n{self.reason}\n{fix}"


def environment_root(folder: Path) -> Path | None:
    """The nearest directory at or above ``folder`` that holds a ``pyproject.toml``."""
    for directory in (folder, *folder.parents):
        if (directory / "pyproject.toml").is_file():
            return directory
    return None


_SYNC_RECORD = ".feedbax-studio-sync.json"
_BYTECODE_RULE = "store-v1"
_UNUSED_SECONDS = 30 * 24 * 60 * 60
"""How long a store entry that no environment check has linked is kept."""


def _path_sources(pyproject: bytes, directory: Path) -> list[Path]:
    """The local directories that a ``pyproject.toml`` in ``directory`` names as ``[tool.uv.sources]`` paths."""
    try:
        sources = tomllib.loads(pyproject.decode()).get("tool", {}).get("uv", {}).get("sources", {})
    except (UnicodeDecodeError, tomllib.TOMLDecodeError):
        return []
    if not isinstance(sources, dict):
        return []
    entries = [entry for value in sources.values() for entry in (value if isinstance(value, list) else [value])]
    return [directory / entry["path"] for entry in entries if isinstance(entry, dict) and isinstance(entry.get("path"), str)]


def _uv_inputs(root: Path) -> dict[str, str]:
    """What a sync of ``root`` depends on: the ``pyproject.toml`` files up to the ``uv.lock``, the lock, and the
    ``pyproject.toml`` of each local project they name as a path source, whose requirements the lock records."""
    inputs = {"root": str(root)}

    def add(path: Path) -> bytes | None:
        try:
            data = path.read_bytes()
        except (FileNotFoundError, NotADirectoryError):
            return None
        inputs[str(path)] = sha256(data).hexdigest()
        return data

    for directory in (root, *root.parents):
        if (pyproject := add(directory / "pyproject.toml")) is not None:
            for source in _path_sources(pyproject, directory):
                add(source / "pyproject.toml")
        if add(directory / "uv.lock") is not None:
            break
    return inputs


def _environment_state(interpreter: Path, package: Path) -> dict:
    info = interpreter.stat()
    site = interpreter.parent.parent / "lib"
    site_packages = sorted(site.glob("python*/site-packages"))
    return {
        "interpreter": str(interpreter),
        "python": [info.st_ino, info.st_mtime_ns],  # no device number: macOS assigns those at boot
        "package": str(package),
        "site_packages": {
            str(directory): [
                directory.stat().st_mtime_ns,
                {entry.name: sha256(entry.read_bytes()).hexdigest() for entry in sorted(directory.glob("*.pth"))},
            ]
            for directory in site_packages
        },
    }


def _synced_environment(root: Path, inputs: dict[str, str], store: Path) -> tuple[Path, Path, str] | None:
    configured = Path(os.environ.get("UV_PROJECT_ENVIRONMENT", ".venv"))
    directories = (root, *root.parents) if not configured.is_absolute() else (root,)
    for directory in directories:
        environment = directory / configured
        try:
            record = read_private_json(environment / _SYNC_RECORD)
            if record.get("bytecode") != _BYTECODE_RULE or record["inputs"] != inputs or record["store"] != str(store):
                continue
            state = record["environment"]
            interpreter, package = Path(state["interpreter"]), Path(state["package"])
            bytecode = interpreter.parent.parent / BYTECODE_DIRECTORY
            links = {Path(place): Path(entry) for place, entry in record["links"].items()}
            if (
                bytecode.is_dir() and not bytecode.is_symlink() and package.is_dir()
                and all(place.is_dir() for place in links)
                and state == _environment_state(interpreter, package)
            ):
                _used(links.values())
                return interpreter, package, record["version"]
        except (OSError, KeyError, TypeError, ValueError, AttributeError):
            continue
    return None


def _installed_key(site_packages: Path, magic: str) -> str:
    """The identity of the installed sources a compile of ``site_packages`` reads: the ``.py`` lines of every
    distribution's ``RECORD``, under the bytecode format of the environment's Python."""
    sources = []
    for record in site_packages.glob("*.dist-info/RECORD"):
        with record.open(newline="") as lines:
            sources.extend((row[0], row[1]) for row in csv.reader(lines) if len(row) > 1 and row[0].endswith(".py"))
    return sha256(json.dumps([magic, "checked-hash", sorted(sources)]).encode()).hexdigest()


def _path_entry(store: Path, magic: str, folder: Path) -> Path:
    """The store's bytecode folder for sources that every environment of one Python finds at ``folder``."""
    return store / "paths" / magic / sha256(str(folder).encode()).hexdigest()


def _used(entries) -> None:
    for entry in entries:
        os.utime(entry)


def _remove_unused(store: Path) -> None:
    """Delete each store entry that no environment check has linked for ``_UNUSED_SECONDS``."""
    unused = time.time() - _UNUSED_SECONDS
    for entry in (*(store / "installed").iterdir(), *(store / "paths").glob("*/*")):
        try:
            if entry.stat().st_mtime < unused:
                shutil.rmtree(entry)
        except FileNotFoundError:
            continue  # another sync removed it


@dataclass(frozen=True)
class StudioFeedbax:
    """The Feedbax a Studio Service runs, which a project's environment must import byte for byte."""

    source: HostSource
    """The bytes of the ``feedbax`` package the Service imports."""
    project: Path
    """The Feedbax project a project environment locks to import that package: the release's own, or the checkout
    a Service outside a release runs from."""


def _matching_environment(
    root: Path, interpreter: Path, package: Path, version: str, feedbax: StudioFeedbax,
) -> UvProject | EnvironmentFailure:
    source = host_source(package)
    if source["sha256"] != feedbax.source["sha256"]:
        return EnvironmentFailure(
            EnvironmentFault.FEEDBAX_DIFFERS, root,
            f"The project's environment uses Feedbax {version} at {package}. "
            f"Studio uses Feedbax {__version__} at {feedbax.source['package']}.",
            feedbax.project,
        )
    return UvProject(root, interpreter, package, source)


def project_environment(
    folder: Path, *, uv: str | None, feedbax: StudioFeedbax, store: Path,
    preparing: Callable[[], None] | None = None,
) -> ProjectEnvironment | EnvironmentFailure:
    """Sync the folder's uv project as locked and find its interpreter. Studio reuses a successful sync.

    ``store`` keeps bytecode for every environment: the environment's bytecode folder links each folder of sources
    that is not the project's own into it, so that environments with the same installed packages compile them once.
    """
    folder = folder.resolve()
    root = environment_root(folder)
    if root is None:
        return StudioRuntime()
    if preparing is not None:
        inputs = _uv_inputs(root)
        if synced := _synced_environment(root, inputs, store):
            return _matching_environment(root, *synced, feedbax)
    if uv is None:
        return EnvironmentFailure(EnvironmentFault.NO_UV, root, "No `uv` command is on PATH.")
    if preparing is not None:
        preparing()
    environment = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    environment.setdefault("HOME", str(Path.home()))
    # Either uv command can download Python. Together they leave time for the probe and the desktop ticket.
    deadline = time.monotonic() + _PREPARE_SECONDS

    def run(*arguments: str) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(
            [uv, *arguments, "--project", str(root)], env=environment, capture_output=True, text=True,
            check=False, timeout=max(0, deadline - time.monotonic()),
        )
        if result.stderr:
            _LOG.info("uv %s in %s\n%s", arguments[0], root, result.stderr.rstrip())
        return result

    try:
        checked = run("lock", "--check")
    except (OSError, subprocess.TimeoutExpired) as error:
        return EnvironmentFailure(EnvironmentFault.SYNC_FAILED, root, f"Could not check the uv lock: {error}.")
    if checked.returncode:
        return EnvironmentFailure(EnvironmentFault.LOCK_STALE, root, checked.stderr.strip())
    try:
        workspace = run("workspace", "dir")
        if workspace.returncode:
            return EnvironmentFailure(EnvironmentFault.SYNC_FAILED, root, workspace.stderr.strip())
        workspace_path = Path(workspace.stdout.removesuffix("\n"))
        if not workspace_path.is_absolute():
            return EnvironmentFailure(EnvironmentFault.SYNC_FAILED, root, "uv did not report a workspace path.")
        venv = (workspace_path / environment.get("UV_PROJECT_ENVIRONMENT", ".venv")).resolve()
        bytecode = venv / BYTECODE_DIRECTORY
        (venv / _SYNC_RECORD).unlink(missing_ok=True)
        if bytecode.is_symlink():
            raise OSError(f"Project bytecode path is a symlink: {bytecode}")
        if bytecode.is_dir():
            # A running backend may be saving bytecode here, which would make removing a folder in place fail.
            with TemporaryDirectory(prefix=f"{BYTECODE_DIRECTORY}-", dir=venv) as cleared:
                for entry in bytecode.iterdir():
                    entry.rename(Path(cleared) / entry.name)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        synced = run("sync", "--locked", "--output-format", "json")
    except (OSError, subprocess.TimeoutExpired) as error:
        return EnvironmentFailure(EnvironmentFault.SYNC_FAILED, root, f"Could not sync the uv environment: {error}.")
    if synced.returncode:
        return EnvironmentFailure(EnvironmentFault.SYNC_FAILED, root, synced.stderr.strip())
    try:
        interpreter = Path(json.loads(synced.stdout)["sync"]["environment"]["python"]["path"])
    except (KeyError, TypeError, ValueError):
        return EnvironmentFailure(EnvironmentFault.SYNC_FAILED, root, "uv did not report an interpreter.")
    try:
        if interpreter.parent.parent.resolve() != venv:
            return EnvironmentFailure(EnvironmentFault.SYNC_FAILED, root, "uv used a different project environment.")
        bytecode.mkdir(exist_ok=True)
    except OSError as error:
        return EnvironmentFailure(EnvironmentFault.SYNC_FAILED, root, f"Could not prepare project bytecode: {error}.")
    try:
        probe = subprocess.run(
            python_argv(str(interpreter), "-I", "-c", _FEEDBAX_PROBE),
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return EnvironmentFailure(EnvironmentFault.NO_FEEDBAX, root, f"Could not run {interpreter}: {error}.")
    try:
        found = json.loads(probe.stdout) if probe.returncode == 0 else None
        package, version, magic = Path(found["package"]), found["version"], found["magic"]
        site_packages, stdlib = Path(found["site_packages"]), Path(found["stdlib"])
    except (TypeError, ValueError, KeyError):
        return EnvironmentFailure(
            EnvironmentFault.NO_FEEDBAX, root, f"{interpreter} cannot import feedbax with its web dependencies.",
        )
    installed = store / "installed" / _installed_key(site_packages, magic)
    try:
        added = not installed.is_dir()
        if added:
            (store / "installed").mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix="compiling-", dir=store) as compiling:
                environment.update(PYTHONPYCACHEPREFIX=compiling, PYC_INVALIDATION_MODE="CHECKED_HASH")
                compiled = run("sync", "--locked", "--compile-bytecode")
                if compiled.returncode:
                    return EnvironmentFailure(EnvironmentFault.SYNC_FAILED, root, compiled.stderr.strip())
                written = Path(compiling) / site_packages.relative_to(site_packages.anchor)
                written.mkdir(parents=True, exist_ok=True)
                try:
                    written.rename(installed)
                except OSError:
                    if not installed.is_dir():
                        raise
        sources = [stdlib] if package.resolve().is_relative_to(venv) else [stdlib, package]
        links = {site_packages: installed} | {folder: _path_entry(store, magic, folder) for folder in sources}
        for folder, entry in links.items():
            if not entry.is_dir():
                entry.mkdir(parents=True, exist_ok=True)
                added = True
            place = bytecode / folder.relative_to(folder.anchor)
            place.parent.mkdir(parents=True, exist_ok=True)
            place.symlink_to(entry, target_is_directory=True)
        _used(links.values())
        if added:
            _remove_unused(store)
    except (OSError, subprocess.TimeoutExpired) as error:
        return EnvironmentFailure(EnvironmentFault.SYNC_FAILED, root, f"Could not prepare project bytecode: {error}.")
    if preparing is not None and inputs == _uv_inputs(root):
        write_private_json(interpreter.parent.parent / _SYNC_RECORD, {
            "inputs": inputs, "environment": _environment_state(interpreter, package), "version": version,
            "bytecode": _BYTECODE_RULE, "store": str(store),
            "links": {str(bytecode / folder.relative_to(folder.anchor)): str(entry) for folder, entry in links.items()},
        })
    return _matching_environment(root, interpreter, package, version, feedbax)


class CompileCode:
    """The key of the code that compiles a project, which names the compile work kept for it.

    The key is the digest of every first-party source file (Feedbax and each plug-in package, under `source_catalog`'s
    roots), the installed distributions and the project's lock (an `EnvironmentSnapshot`), the Python version and the
    x64 setting. The source digest is taken once, at the first key, as the code the process loaded: a file edited later
    changes the key of later processes only. A module first imported after that digest, from a file edited in between,
    is not seen; neither is an editable third-party package edited in place, as for receipts.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._sources: str | None = None

    def key(self, project: Path) -> str:
        """The key for the project at ``project``."""
        import jax

        with self._lock:
            if self._sources is None:
                self._sources = source_digest(source_catalog(None))
        environment = EnvironmentSnapshot(installed_versions(), _lock_digest(project))
        return sha256(repr((
            self._sources, sorted(environment.versions.items()), environment.lock_sha256, sys.version,
            jax.config.jax_enable_x64,
        )).encode()).hexdigest()


def source_digest(catalog: SourceCatalog) -> str:
    """The digest of every file under the catalog's roots but bytecode."""
    hasher = sha256()
    for scope, root in sorted(catalog.roots.items()):
        for folder, folders, files in os.walk(root):
            folders[:] = sorted(name for name in folders if name != "__pycache__")
            for name in sorted(files):
                path = Path(folder, name)
                source = catalog.locate(path)
                digest = catalog.file_digest(source) if source is not None else None
                hasher.update(f"{scope}\0{path.relative_to(root).as_posix()}\0{digest}\n".encode())
    return hasher.hexdigest()


def _lock_digest(project: Path) -> str | None:
    root = environment_root(project)
    try:
        return sha256((root / "uv.lock").read_bytes()).hexdigest() if root is not None else None
    except FileNotFoundError:
        return None


def running_environment() -> Path | None:
    """The uv project whose environment this process was started in, as the Studio launcher named it."""
    named = os.environ.get(ENVIRONMENT_VARIABLE)
    return Path(named) if named else None


@dataclass(frozen=True)
class WorkerRuntime:
    """What a Job's worker runs in: the interpreter its launch names and the uv project that environment is."""

    interpreter: Path
    """A path that lasts as long as the environment, never a resolved or temporary one."""
    environment_root: Path | None
    """The uv project whose lock governs the environment; None for Studio's own runtime."""

    @classmethod
    def running(cls) -> WorkerRuntime:
        """This process's environment, for a process its launcher started in the environment its jobs run in."""
        return cls(Path(sys.executable), running_environment())


def editable_source(distribution: str) -> Path | None:
    """The local directory an editable install of ``distribution`` was made from, if it was made so.

    Raises ``ValueError`` when the install's ``direct_url.json`` is not strict JSON.
    """
    try:
        found = metadata.distribution(distribution)
    except metadata.PackageNotFoundError:
        return None
    installed = strict_json_loads(found.read_text("direct_url.json") or "{}", ref=f"{distribution} direct_url.json")
    url = urlsplit(installed.get("url", "")) if isinstance(installed, dict) else None
    editable = isinstance(installed, dict) and isinstance(installed.get("dir_info"), dict) and (
        installed["dir_info"].get("editable") is True
    )
    if url is None or not editable or url.scheme != "file" or url.netloc not in ("", "localhost") or url.query or url.fragment:
        return None
    return Path(url2pathname(url.path))


@dataclass(frozen=True)
class PackageAvailability:
    """Which packages' declarations this process registered, and why any other one is missing."""

    loaded: frozenset[str]
    """The packages, as declaration keys name them, whose declarations are registered."""
    failures: Mapping[str, PackageLoadFailure]
    environment: Path | None
    """The uv project this process runs in; None for Studio's own runtime."""

    @classmethod
    def of(
        cls, sources: tuple[DistributionSource, ...], failures: tuple[PackageLoadFailure, ...], environment: Path | None,
    ) -> PackageAvailability:
        return cls(
            frozenset(declaration_package(source.package) for source in sources),
            {declaration_package(failure.source.package): failure for failure in failures},
            environment,
        )

    def unavailable(self, package: str, folder: Path) -> str | None:
        """Why the project in ``folder`` cannot use ``package``, or None when it can."""
        if package in self.loaded:
            return None
        if (failure := self.failures.get(package)) is not None:
            return (
                f"Package {package!r} ({failure.source.distribution} {failure.source.version}) failed to import: "
                f"module {failure.module} raised {failure.error}"
            )
        root = environment_root(folder)
        if root is None:
            return (
                f"Package {package!r} is not available: no uv project holds {folder.name}, "
                "so it uses Studio's own runtime, which does not include it."
            )
        if root != self.environment:
            running = f"the environment of {self.environment.name}" if self.environment is not None else "Studio's own runtime"
            return f"Package {package!r} is not available: Studio runs in {running}, not in the project's environment {root.name}."
        return f"Package {package!r} is not installed in the project's environment {root.name}."
