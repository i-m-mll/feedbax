import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from feedbax.host import jax_cache
from tests.support.hang import HANG_SECONDS


_COMPILE = r"""
import sys
from pathlib import Path

from feedbax.host.jax_cache import install_when_imported

directory, order = Path(sys.argv[1]), sys.argv[2]
if order == "late":
    install_when_imported(directory)
import jax
import jax.monitoring
if order == "early":
    install_when_imported(directory)

events = []
jax.monitoring.register_event_listener(lambda name, **kwargs: events.append(name))
jax.jit(lambda x: x * 17.0 - 3.0).lower(2.0).compile()
print(sum(name == "/jax/compilation_cache/cache_hits" for name in events))
"""


def _compile(directory: Path, order: str) -> int:
    env = {key: value for key, value in os.environ.items() if not key.startswith("JAX_COMPILATION_CACHE")}
    result = subprocess.run(
        [sys.executable, "-c", _COMPILE, str(directory), order],
        env=env, capture_output=True, text=True, timeout=HANG_SECONDS, check=True,
    )
    return int(result.stdout)


_TRAIN = r"""
import json
import os
from pathlib import Path
import sys

import jax
import jax.monitoring

from feedbax.host import jax_cache
from feedbax.host.io import JAX_CACHE_ENV, private_directory

counts = {"hits": 0, "misses": 0}

def count(name, **kwargs):
    for kind in counts:
        if name == f"/jax/compilation_cache/cache_{kind}":
            counts[kind] += 1

jax.monitoring.register_event_listener(count)
jax_cache.install(private_directory(Path(os.environ[JAX_CACHE_ENV])))

from feedbax.jobs import JobService
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.application_registry import new_application_registry_bundle
from tests.support.host import job_row, wait_until
from tests.support.inline_host import inline_host_at

projects, root = map(Path, sys.argv[1:])
registries = new_application_registry_bundle()
folders = ProjectFolderService(projects, registries)
plan = folders.read_plan("reach", revision=None)
(run,) = plan.plan.runs
with inline_host_at(root) as host:
    (item,) = JobService(host, registries).admit_plan(
        folders, plan, run_keys=(run.key,), token="train"
    ).items
    wait_until(lambda: job_row(host, item.job_id, "succeeded"))
print(json.dumps(counts))
"""


@pytest.mark.distribution(
    "Two fresh processes train the same project on one compile cache; the second reads what the first compiled."
)
def test_a_train_reading_the_compile_cache_saves_the_checkpoints_of_a_cold_compile(tmp_path):
    from tests.support.desktop_background_activity import _project

    repo = Path(__file__).resolve().parents[1]
    cache = tmp_path / "cache"
    env = {key: value for key, value in os.environ.items() if not key.startswith(("FEEDBAX_", "JAX_"))}
    env.update({"FEEDBAX_HOST_JAX_CACHE_DIR": str(cache), "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(repo)})

    def train(name: str) -> dict:
        projects = tmp_path / name / "projects"
        _project(projects / "reach", batches=2)
        result = subprocess.run(
            [sys.executable, "-c", _TRAIN, str(projects), str(tmp_path / name / "host")],
            cwd=repo, env=env, capture_output=True, text=True, timeout=HANG_SECONDS, check=False,
        )
        assert result.returncode == 0, result.stderr
        blobs = {path.name for path in (projects / "reach" / "results").glob("**/transactions/*/blobs/*.safetensors")}
        return {**json.loads(result.stdout.splitlines()[-1]), "blobs": blobs}

    cold = train("cold")
    assert cold["misses"] > 0
    warm = train("warm")
    assert warm["hits"] > 0
    assert warm["blobs"] and warm["blobs"] == cold["blobs"]


def test_installed_cache_writes_one_whole_entry_and_another_process_hits_it(tmp_path):
    directory = tmp_path / "cache"
    directory.mkdir()

    assert _compile(directory, "late") == 0
    entries = sorted(path.name for path in directory.iterdir())
    assert len(entries) == 1 and entries[0].endswith("-cache"), entries

    entry = directory / entries[0]
    os.utime(entry, (1_000, 1_000))
    assert _compile(directory, "early") == 1
    assert sorted(path.name for path in directory.iterdir()) == entries
    assert entry.stat().st_mtime > 1_000, "the hit did not go through the Feedbax cache"


def test_entries_are_read_only_by_the_writer_codec(tmp_path):
    zlib = jax_cache._entry_cache(tmp_path, "zlib")
    zstd = jax_cache._entry_cache(tmp_path, "zstd")
    (tmp_path / "key-cache").write_bytes(b"legacy entry")
    zlib.put("key", b"zlib executable")
    assert zstd.get("key") is None
    zstd.put("key", b"zstd executable")
    assert zlib.get("key") == b"zlib executable"
    assert zstd.get("key") == b"zstd executable"


def test_eviction_keeps_recent_entries_across_codecs_and_removes_debris(tmp_path):
    directory = tmp_path / "cache"
    directory.mkdir()
    caches = {codec: jax_cache._entry_cache(directory, codec) for codec in ("zlib", "zstd")}
    for index, codec in enumerate(("zlib", "zstd", "zlib", "zstd")):
        caches[codec].put(f"k{index}", b"x" * 100)
        os.utime(directory / f"k{index}-{codec}-cache", (1_000 + index, 1_000 + index))
    assert caches["zlib"].get("k0") == b"x" * 100
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    (directory / f"k9-cache.{dead.pid}.0000.tmp").write_bytes(b"partial")
    live = directory / f"k8-cache.{os.getpid()}.0000.tmp"
    live.write_bytes(b"writing")
    (directory / "k1-atime").write_bytes(b"t")
    (directory / ".lockfile").write_bytes(b"")

    jax_cache.evict(directory, max_size=250)

    assert sorted(path.name for path in directory.iterdir()) == sorted(["k0-zlib-cache", "k3-zstd-cache", live.name])
