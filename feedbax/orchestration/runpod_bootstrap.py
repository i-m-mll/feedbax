"""Standard-library bootstrap sent over a pinned venue connection before import."""

import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from collections.abc import Callable
from typing import Protocol


UV_STALL_SECONDS = 30
"""How long fetching uv may receive nothing before it fails."""
FEEDBAX_WHEEL = "feedbax-wheel"
"""The folder under the session root to which a project session copies the release's Feedbax wheel."""


class _JsonReader(Protocol):
    def __call__(self, data: bytes, *, ref: str) -> dict: ...


def _private(path: Path) -> None:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError(f"Expected a private RunPod session directory: {path}")


def _publish(path: Path, payload: bytes) -> None:
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"RunPod session already published different bytes at {path.name}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            _link_staged(staged, path)
        finally:
            staged.unlink()


def _link_staged(staged: Path, path: Path) -> None:
    os.link(staged, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _uv_path(root: Path) -> Path:
    toolbox = root / "tools"
    _private(toolbox)
    return toolbox / "uv"


def _verified_uv(root: Path, digest: str) -> Path:
    path = _uv_path(root)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o500:
            raise PermissionError("Expected a private staged uv executable.")
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("Staged uv differs from the authorized SHA-256.")
    return path


class _Deadline(io.RawIOBase):
    """A response that fails once ``deadline`` passes."""

    def __init__(self, stream, deadline: float):
        super().__init__()
        self._stream, self._deadline = stream, deadline

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        if time.monotonic() > self._deadline:
            raise TimeoutError("Fetching uv exceeded the install's time.")
        data = self._stream.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def _fetch_uv(root: Path, url: str, digest: str, deadline: float) -> None:
    """Stage the ``uv`` member of the release archive at ``url`` if its bytes have the authorized SHA-256."""
    path = _uv_path(root)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            received = hashlib.sha256()
            try:
                seconds = deadline - time.monotonic()
                if seconds <= 0:
                    raise TimeoutError("No time is left to fetch uv.")
                with urllib.request.urlopen(url, timeout=min(UV_STALL_SECONDS, seconds)) as response:
                    with tarfile.open(fileobj=_Deadline(response, deadline), mode="r|gz") as archive:
                        for member in archive:
                            parts = member.name.split("/")
                            if member.isfile() and len(parts) == 2 and parts[1] == "uv":
                                source = archive.extractfile(member)
                                assert source is not None
                                while chunk := source.read(1024 * 1024):
                                    received.update(chunk)
                                    stream.write(chunk)
                                break
                        else:
                            raise ValueError("The uv release archive holds no uv.")
            except (OSError, tarfile.TarError, ValueError) as error:
                raise ValueError(f"The machine could not fetch uv from {url}: {error}") from None
            if received.hexdigest() != digest:
                raise ValueError("The fetched uv differs from the authorized SHA-256.")
            stream.flush()
            os.fchmod(stream.fileno(), 0o500)
            os.fsync(stream.fileno())
            _link_staged(staged, path)
        finally:
            staged.unlink()


def _staged_uv(root: Path, url: str, digest: str, deadline: float) -> Path:
    """The staged uv with the authorized SHA-256, fetched from ``url`` once."""
    try:
        return _verified_uv(root, digest)
    except FileNotFoundError:
        _fetch_uv(root, url, digest, deadline)
    return _verified_uv(root, digest)


def _verified_wheel(folder: Path, wheel: dict) -> Path:
    """The copied Feedbax wheel, refused unless it is the only file in ``folder`` and has the authorized bytes."""
    name = wheel["filename"]
    if not re.fullmatch(r"feedbax-[A-Za-z0-9_.+!-]+\.whl", name) or os.listdir(folder) != [name]:
        raise ValueError("Transferred Feedbax wheel differs from the authorized one.")
    with os.fdopen(os.open(folder / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("Transferred Feedbax wheel is not a regular file.")
        if hashlib.file_digest(stream, "sha256").hexdigest() != wheel["sha256"]:
            raise ValueError("Transferred Feedbax wheel differs from the authorized SHA-256.")
    return folder / name


def _prepare(root: Path, settings: dict) -> None:
    _private(root / "incoming")
    _private(root / FEEDBAX_WHEEL)
    if "watchdog" not in settings:
        return
    watchdog = root / "watchdog.py"
    config = root / "watchdog.json"
    _publish(watchdog, settings["watchdog"].encode())
    _publish(config, json.dumps(settings["policy"], sort_keys=True).encode())
    subprocess.run(
        [sys.executable, "-I", str(watchdog), "--config", str(config), "--detach"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, check=True,
        env=os.environ | settings["worker_env"], timeout=5,
    )


_PROBE = """
import json
import jax
import sys
from feedbax.revision import assert_feedbax_revision_exact

assert_feedbax_revision_exact(sys.argv[1])
backend = jax.default_backend()
if backend != sys.argv[2]:
    raise ValueError(f"Expected JAX backend {sys.argv[2]!r}, observed {backend!r}")
devices = [device.device_kind for device in jax.devices()]
proof = int(jax.jit(lambda x: x * x + 1)(2).block_until_ready())
if not devices or proof != 5:
    raise ValueError("The JAX device probe did not complete")
print(json.dumps({"jax": jax.__version__, "backend": backend, "devices": devices,
                  "python": sys.executable, "probe_result": proof}))
"""


def _install(
    root: Path, settings: dict, verify_tree: Callable[[Path], tuple[str, int]], read_json: _JsonReader,
) -> None:
    cached_probe = root / "probe.json"
    project = settings.get("project")
    if cached_probe.exists():
        probe = cached_probe.read_bytes()
        if read_json(probe, ref=str(cached_probe)).get("project") != project:
            raise ValueError("The completed install identifies a different project.")
        sys.stdout.buffer.write(probe)
        return

    incoming, repo = root / "incoming", root / "repo"
    expected = settings["content_sha256"], settings["file_count"]
    wheel = settings.get("feedbax_wheel")
    feedbax_wheel = _verified_wheel(root / FEEDBAX_WHEEL, wheel) if wheel is not None else None
    if not repo.exists():
        if verify_tree(incoming) != expected:
            raise ValueError("Transferred repository differs from the approved snapshot")
        os.rename(incoming, repo)
    env = {key: value for key, value in os.environ.items() if key not in ("VIRTUAL_ENV", "PYTHONPATH")}
    env.update(settings["worker_env"])
    env.update(
        UV_PROJECT_ENVIRONMENT=str(root / "venv"), UV_PYTHON_DOWNLOADS="never", PYTHONDONTWRITEBYTECODE="1",
    )
    deadline = time.monotonic() + settings["timeout"]
    digest = settings.get("uv_sha256")
    uv = str(_staged_uv(root, settings["uv_url"], digest, deadline)) if digest is not None else settings["uv"]
    version = subprocess.check_output([uv, "--version"], env=env, timeout=5).decode().split()
    if version[:2] != ["uv", settings["uv_version"]]:
        raise ValueError(f"Expected uv {settings['uv_version']!r}")
    project_dir = repo / settings["directory"]
    command = [uv, "sync", "--frozen", "--no-default-groups", "--python", sys.executable, *settings["sync_options"]]
    subprocess.run(
        command, cwd=project_dir, env=env, stdout=sys.stderr, check=True, timeout=max(1, deadline - time.monotonic()),
    )
    python = root / "venv" / "bin" / "python"
    if feedbax_wheel is not None:
        project_wheels = [entry for entry in project_dir.iterdir() if entry.suffix == ".whl"]
        if len(project_wheels) != 1:
            raise ValueError("The project's sealed tree holds no single wheel.")
        subprocess.run(
            [uv, "pip", "install", "--no-deps", "--offline", "--python", str(python), *map(str, project_wheels),
             str(feedbax_wheel)],
            cwd=root, env=env, stdout=sys.stderr, check=True, timeout=max(1, deadline - time.monotonic()),
        )
    probe = subprocess.check_output(
        [str(python), "-I", "-B", "-c", _PROBE, settings["feedbax"], settings["backend"]],
        cwd=project_dir, env=env, timeout=min(120, max(0, deadline - time.monotonic())),
    )
    if project is not None:
        probe = json.dumps(read_json(probe, ref="RunPod environment probe") | {"project": project}).encode()
    _publish(cached_probe, probe)
    sys.stdout.buffer.write(probe)


def _complete(root: Path, settings: dict) -> None:
    _publish(root / "completion-requested", b"")
    realized = root / "realization.json"
    if not realized.exists():
        python = root / "venv" / "bin" / "python"
        subprocess.run(
            [str(python), "-I", "-B", "-m", "feedbax.host", "--root", str(root / "host"), "init-session"],
            input=json.dumps(settings["fence"]).encode(), stdout=sys.stderr, check=True, timeout=10,
        )
    _publish(realized, settings["realization"].encode())
    _publish(root / "ready", b"")


def bootstrap(verify_tree: Callable[[Path], tuple[str, int]], read_json: _JsonReader) -> None:
    action, location, *arguments = sys.argv[1:]
    if arguments:
        raise ValueError("Unexpected RunPod bootstrap arguments.")
    root = Path(location)
    if action == "read":
        try:
            sys.stdout.buffer.write((root / "realization.json").read_bytes())
        except FileNotFoundError:
            pass
        return
    _private(root)
    settings = read_json(sys.stdin.buffer.read(), ref="RunPod bootstrap settings")
    with (root / "setup.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if action == "close-opening":
            unopened = not any(
                (root / name).exists() for name in ("completion-requested", "realization.json", "host")
            )
            if unopened:
                _publish(root / "opening-aborted", b"")
            print(json.dumps(unopened))
            return
        if (root / "opening-aborted").exists():
            raise ValueError("RunPod session setup was closed before publication.")
        if action == "prepare":
            _prepare(root, settings)
            print(json.dumps({"send": not (root / "repo").exists()}))
        elif action == "install":
            _install(root, settings, verify_tree, read_json)
        elif action == "complete":
            _complete(root, settings)
        else:
            raise ValueError(f"Unknown RunPod bootstrap operation: {action!r}")
