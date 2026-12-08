from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest

from feedbax.contracts import strict_json
from feedbax.orchestration import runpod_bootstrap
from feedbax.orchestration.repo_snapshot import RepoSnapshotRecord
from feedbax.orchestration.runpod_session import RunPodEnvironment
from tests.support.hang import HANG_SECONDS
from tests.support.runpod_session import runpod_platform


def _environment(root: Path, **uv_source) -> RunPodEnvironment:
    return RunPodEnvironment(
        platform=runpod_platform(), workspace=str(root), bootstrap_python=sys.executable, uv_version="0.13.8",
        snapshot=RepoSnapshotRecord(
            commit="a" * 40, dirty=False, content_sha256="b" * 64,
            source_state_sha256="c" * 64, file_count=1,
        ),
        feedbax_wheel_sha256="e" * 64, backend="cpu", **uv_source,
    )


def _archive(path: Path, binary: bytes) -> str:
    """A uv release archive at ``path`` holding ``binary`` as its uv, and its URL."""
    with tarfile.open(path, "w:gz", compresslevel=1) as archive:
        for name, data in (("uv-x86_64-unknown-linux-gnu/uvx", b"uvx"), ("uv-x86_64-unknown-linux-gnu/uv", binary)):
            member = tarfile.TarInfo(name)
            member.size, member.mode = len(data), 0o755
            archive.addfile(member, io.BytesIO(data))
    return path.as_uri()


@pytest.mark.parametrize("uv_source", [
    pytest.param({"uv": "/usr/bin/uv", "uv_url": "https://example.invalid/uv.tar.gz", "uv_sha256": "d" * 64},
                 id="both"),
    pytest.param({"uv_url": "https://example.invalid/uv.tar.gz"}, id="no digest"),
    pytest.param({"uv_sha256": "d" * 64}, id="no url"),
])
def test_environment_declares_one_uv(tmp_path, uv_source):
    with pytest.raises(ValueError, match="Declare an image uv path, or a uv release URL"):
        _environment(tmp_path, **uv_source)


def test_venue_fetches_and_runs_exact_uv(tmp_path):
    executable = shutil.which("uv")
    if executable is None:
        pytest.skip("uv is needed to exercise local RunPod staging")
    binary = Path(executable).resolve().read_bytes()
    digest = hashlib.sha256(binary).hexdigest()
    root = tmp_path / "session"
    env = {**os.environ, "UV_OFFLINE": "1", "UV_CACHE_DIR": str(tmp_path / "uv-cache")}
    uv_version = subprocess.check_output([executable, "--version"], timeout=HANG_SECONDS).decode().split()[1]
    # The CUDA probe is independent of staging and requires JAX in the venue venv.
    script = "\n".join((
        Path(strict_json.__file__).read_text(),
        Path(runpod_bootstrap.__file__).read_text(),
        "_PROBE = 'print(\"{}\")'",
        'bootstrap(lambda _: ("repo-digest", 1), strict_json_loads)',
    ))

    def call(action: str, settings: dict, check: bool = True):
        return subprocess.run(
            [sys.executable, "-I", "-c", script, action, str(root)],
            input=json.dumps(settings).encode(), check=check, capture_output=True, env=env, timeout=HANG_SECONDS,
        )

    assert json.loads(call("prepare", {}).stdout) == {"send": True}
    incoming = root / "incoming"
    (incoming / "pyproject.toml").write_text(
        '[project]\nname = "venue-fixture"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n'
    )
    subprocess.run(
        [executable, "lock", "--offline", "--python", sys.executable],
        cwd=incoming, env=env, timeout=HANG_SECONDS, capture_output=True, check=True,
    )
    archive = tmp_path / "uv.tar.gz"
    install = {
        "uv_url": _archive(archive, binary), "uv_sha256": digest, "uv_version": uv_version,
        "content_sha256": "repo-digest", "file_count": 1, "timeout": 30, "directory": ".", "sync_options": [],
        "feedbax": "a" * 40, "backend": "cpu", "worker_env": {},
    }
    staged = root / "tools" / "uv"

    wheel = root / runpod_bootstrap.FEEDBAX_WHEEL / "feedbax-0.2.0-py3-none-any.whl"
    wheel.write_bytes(b"other wheel bytes")
    authorized = {"filename": wheel.name, "sha256": hashlib.sha256(b"release wheel bytes").hexdigest()}
    result = call("install", install | {"feedbax_wheel": authorized}, check=False)
    assert b"Transferred Feedbax wheel differs from the authorized SHA-256" in result.stderr
    assert not (root / "venv").exists() and incoming.exists()
    wheel.unlink()

    unreachable = call("install", install | {"uv_url": (tmp_path / "missing.tar.gz").as_uri()}, check=False)
    assert b"The machine could not fetch uv" in unreachable.stderr
    assert not staged.exists()

    other = call("install", install | {"uv_url": _archive(tmp_path / "other.tar.gz", binary[:32])}, check=False)
    assert b"The fetched uv differs from the authorized SHA-256" in other.stderr
    assert not staged.exists() and not (root / "venv").exists()

    assert call("install", install).stdout.strip() == b"{}"
    assert staged.stat().st_mode & 0o777 == 0o500
    assert (root / "venv" / "bin" / "python").exists()

    archive.unlink()
    (root / "probe.json").unlink()
    assert call("install", install).stdout.strip() == b"{}"

    (root / "probe.json").unlink()
    staged.chmod(0o700)
    staged.write_bytes(b"wrong approved bytes")
    staged.chmod(0o500)
    result = call("install", install, check=False)
    assert b"Staged uv differs from the authorized SHA-256" in result.stderr

    (root / "probe.json").write_bytes(b'{"project":{},"project":null}')
    duplicate_probe = call("install", install, check=False)
    assert duplicate_probe.returncode != 0
    assert b"duplicate JSON object key 'project'" in duplicate_probe.stderr
