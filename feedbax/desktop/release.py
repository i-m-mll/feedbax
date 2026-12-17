"""Read the immutable release manifest and resolve per-user storage for Studio."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from feedbax.home import (
    CACHE_VARIABLE, HOME_VARIABLE, HOST_ROOT_VARIABLE, KEPT_PROJECT_IDS_VARIABLE,
    WEB_DATA_VARIABLE,
)
from feedbax.host.io import socket_path

RELEASE_SCHEMA = "feedbax.desktop.release.v2"
SERVICE_PROTOCOL = 3
"""3 since the Service serves its operations at `/_desktop/op/<id>` from one table; 2 since its `/stop` and the
launcher's `service stop` stream lines while they wait (lane E4d)."""
PRODUCTION_BUNDLE_ID = "org.feedbax.studio"
FIXTURE_BUNDLE_PREFIX = f"{PRODUCTION_BUNDLE_ID}.fixture."


@dataclass(frozen=True)
class Release:
    contents: Path
    document: dict[str, Any]
    digest: str

    @classmethod
    def load(cls, contents: Path) -> Release:
        contents = contents.resolve(strict=True)
        data = (contents / "Resources/release.json").read_bytes()
        document = json.loads(data)
        if document.get("schema") != RELEASE_SCHEMA:
            raise ValueError("unsupported desktop release manifest")
        if document.get("service_protocol") != SERVICE_PROTOCOL:
            raise ValueError("unsupported desktop service protocol")
        bundle = document.get("bundle_id")
        if not isinstance(bundle, str) or not (
            bundle == PRODUCTION_BUNDLE_ID or bundle.startswith(FIXTURE_BUNDLE_PREFIX)
        ):
            raise ValueError("unsupported desktop bundle identity")
        return cls(contents, document, hashlib.sha256(data).hexdigest())

    def resource(self, role: str) -> Path:
        relative = Path(self.document["resources"][role])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"release resource {role!r} must be relative to Contents")
        path = (self.contents / relative).resolve(strict=True)
        if not path.is_relative_to(self.contents):
            raise ValueError(f"release resource {role!r} leaves the installed program")
        return path

    @property
    def fixture_root(self) -> Path | None:
        raw = self.document.get("fixture_root")
        is_fixture = self.document["bundle_id"].startswith(FIXTURE_BUNDLE_PREFIX)
        if is_fixture and isinstance(raw, str) and Path(raw).is_absolute():
            return Path(raw)
        if is_fixture or raw is not None:
            raise ValueError("desktop fixtures require an explicit isolated absolute root")
        return None


@dataclass(frozen=True)
class ServiceRuntime:
    """What a Service runs with: the interpreter it starts its Host with, ``uv``, the frontend it serves, the root
    the Host knows its jobs' runtime by, and the installed release it came from, if any."""

    python: Path
    uv: Path
    frontend: Path | None
    root: Path
    release: Release | None

    @property
    def owns_runtime(self) -> bool:
        """Whether this is an installed release, which owns its runtime: the Host is bound to it, and it is retired
        when the release goes. A Service at any other home owns none."""
        return self.release is not None

    @property
    def feedbax_project(self) -> Path:
        """The Feedbax project whose ``feedbax`` package this Service imports, which a project's environment locks: the
        installed release's own, or the checkout a Service outside a release runs from."""
        if self.release is not None:
            return self.release.resource("feedbax_project")
        return Path(__file__).resolve().parents[2]

    def host_interpreter(self, environment: Path) -> Path:
        """What starts the home's Host for a project whose environment's interpreter is ``environment``: the release's
        own when it owns its runtime, else the environment's, which lasts as long as the jobs that need the Host."""
        return self.python if self.owns_runtime else environment

    @classmethod
    def installed(cls, release: Release) -> ServiceRuntime:
        return cls(
            release.resource("python"), release.resource("uv"), release.resource("studio"), release.contents, release,
        )

    @classmethod
    def checkout(cls, frontend: Path | None) -> ServiceRuntime:
        """This interpreter's own resources; ``frontend`` is a built Studio, or None for a Service without windows."""
        uv = shutil.which("uv")
        if uv is None:
            raise RuntimeError("A Studio Service outside an installed release needs uv on PATH.")
        if frontend is not None and not (frontend / "index.html").is_file():
            raise ValueError(f"No Studio frontend is built at {frontend}")
        return cls(Path(sys.executable), Path(uv), frontend, Path(os.path.realpath(sys.executable)).parent.parent, None)


@dataclass(frozen=True)
class AppPaths:
    state: Path
    instance_root: Path | None
    """The root an isolated home was made from; None for the installed home."""
    config: Path
    settings: Path
    cache: Path
    web: Path
    workspace: Path

    @classmethod
    def resolve(cls, *, instance_root: Path | None) -> AppPaths:
        home = Path.home()
        if instance_root is not None:
            if not instance_root.is_absolute():
                raise ValueError("desktop instance root must be absolute")
            state, cache = instance_root / "state", instance_root / "cache"
        elif sys.platform == "win32":
            state = _windows_local_app_data() / "Feedbax"
            cache = state / "Cache"
        else:
            state = home / ".feedbax"
            xdg_cache = Path(os.environ.get("XDG_CACHE_HOME", ""))
            cache_home = (
                xdg_cache if sys.platform == "linux" and xdg_cache.is_absolute() else home / ".cache"
            )
            cache = cache_home / "feedbax"
        return cls(
            state=state,
            instance_root=instance_root,
            config=state / "config",
            settings=state / "settings",
            cache=cache,
            web=state / "web",
            workspace=state / "workspace",
        )

    @property
    def control(self) -> Path:
        return self.config / "desktop-service"

    @property
    def service_socket(self) -> Path:
        """The Service's control socket."""
        return socket_path(self.control / "service.sock")

    def backend_socket(self, port: int) -> Path:
        """The control socket of the Service's backend whose Studio listens on ``port``."""
        return socket_path(self.control / f"b{port}.sock")

    @property
    def logs(self) -> Path:
        return self.cache / "logs"

    @property
    def last_seen(self) -> Path:
        return self.cache / "last-seen"

    @property
    def last_use(self) -> Path:
        """The Service's record of when each project was last used."""
        return self.cache / "last-use.json"

    @property
    def host(self) -> Path:
        return self.state / "host"

    @property
    def runpod(self) -> Path:
        """The RunPod venue's state: its provider records and its sessions' controller."""
        return self.state / "jobs" / "runpod"

    @property
    def runpod_controller(self) -> Path:
        """Where the RunPod venue's session driver records its sessions."""
        return self.runpod / "controller"

    def configure_studio(self) -> None:
        """Bind the existing Studio authorities before loading its Python modules."""
        os.environ.update(
            **{
                WEB_DATA_VARIABLE: str(self.web),
                HOST_ROOT_VARIABLE: str(self.host),
                CACHE_VARIABLE: str(self.cache),
                KEPT_PROJECT_IDS_VARIABLE: str(self.settings / "studio-projects.json"),
            },
            FEEDBAX_EXPERIMENTS_CONFIG_DIR=str(self.config),
            FEEDBAX_RUNS_DIR=str(self.workspace / "runs"),
            JAX_PLATFORMS="cpu",
            TMPDIR=str(self.cache / "tmp"),
            PYTHONDONTWRITEBYTECODE="1",
        )
        if self.instance_root is not None:
            os.environ[HOME_VARIABLE] = str(self.instance_root)
        else:
            os.environ.pop(HOME_VARIABLE, None)
        for directory in (self.control, self.settings, self.workspace, self.cache / "tmp"):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        control_stat = self.control.stat(follow_symlinks=False)
        if not self.control.is_dir() or self.control.is_symlink():
            raise ValueError(f"desktop control path is not a private directory: {self.control}")
        if hasattr(os, "getuid") and (
            control_stat.st_uid != os.getuid() or control_stat.st_mode & 0o077
        ):
            raise PermissionError(f"desktop control directory must be owner-only: {self.control}")


@dataclass(frozen=True)
class AddressedHome:
    """The Studio home a command addresses, and whether it is the installed one, where only launchd starts a
    Service."""

    paths: AppPaths
    installed: bool


def addressed_home(home: Path | None) -> AddressedHome:
    """The home ``home`` names, else the one ``FEEDBAX_HOME`` names, else the installed Studio's."""
    if home is None and (named := os.environ.get(HOME_VARIABLE)):
        home = Path(named)
    if home is None:
        return AddressedHome(AppPaths.resolve(instance_root=None), installed=True)
    return AddressedHome(AppPaths.resolve(instance_root=home.expanduser().resolve()), installed=False)


def _windows_local_app_data() -> Path:
    import ctypes
    import uuid
    from ctypes import wintypes

    # FOLDERID_LocalAppData from KnownFolders.h.
    folder_id = (ctypes.c_ubyte * 16).from_buffer_copy(
        uuid.UUID("F1B32785-6FBA-4FCF-9D55-7B8E7F157091").bytes_le
    )
    result = ctypes.c_wchar_p()
    lookup = ctypes.windll.shell32.SHGetKnownFolderPath
    lookup.argtypes = [
        ctypes.POINTER(ctypes.c_ubyte),
        wintypes.DWORD,
        wintypes.HANDLE,
        ctypes.POINTER(ctypes.c_wchar_p),
    ]
    if lookup(folder_id, 0, None, ctypes.byref(result)) != 0:
        raise OSError("could not resolve the LocalAppData Known Folder")
    try:
        return Path(result.value)
    finally:
        ctypes.windll.ole32.CoTaskMemFree(result)
