"""The Feedbax-managed persistent JAX compilation cache.

Entries use `<key>-<codec>-cache` names in one directory, a `feedbax.cache.JAX` cache. A write is staged through
`feedbax.cache.stage`, so a reader sees a whole entry or none and neither takes a lock. A hit touches the entry. A
worker only writes; the Host collects the cache after a worker exits.

This module is also loaded from the Host's installation into a project's interpreter, so
it imports only the standard library, `feedbax.cache`, its sibling `io`, and JAX.
"""

import importlib.abc
import importlib.util
import os
from pathlib import Path
import sys

from feedbax import cache
from .io import JAX_CACHE_ENV, private_directory

_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


def directory_for_host(root: Path) -> Path:
    """Open the private compilation cache shared by a Host's workers and Service."""
    return private_directory(Path(os.environ.get(JAX_CACHE_ENV) or root / "jax").expanduser())


def at(directory: Path) -> cache.Cache:
    """The compilation cache in ``directory``."""
    return cache.Cache(directory, cache.JAX)


def _entry_cache(directory: Path, codec: str):
    from jax._src.compilation_cache_interface import CacheInterface

    class EntryCache(CacheInterface):
        def __init__(self, path: Path):
            self._path = path

        def _entry(self, key: str) -> Path:
            return self._path / f"{key}-{codec}{cache.JAX.suffix}"

        def get(self, key: str) -> bytes | None:
            entry = self._entry(key)
            try:
                value = entry.read_bytes()
            except FileNotFoundError:
                return None
            cache.touch(entry)
            return value

        def put(self, key: str, value: bytes) -> None:
            entry = self._entry(key)
            if not entry.exists():
                cache.stage(entry, value)

    return EntryCache(directory)


def install(directory: Path) -> None:
    """Make this process's JAX read and write the managed cache at `directory`."""
    import jax
    from jax._src import compilation_cache

    settings = {
        "jax_enable_compilation_cache": True,
        "jax_compilation_cache_dir": str(directory),
        "jax_persistent_cache_min_compile_time_secs": 0.0,
        "jax_persistent_cache_min_entry_size_bytes": 0,
        "jax_raise_persistent_cache_errors": True,
    }
    for name, value in settings.items():
        jax.config.update(name, value)
    compilation_cache.reset_cache()
    frame = compilation_cache.compress_executable(b"Feedbax")
    codec = "zstd" if frame.startswith(_ZSTD_MAGIC) else "zlib"
    # The one private name: `_get_cache` returns this object instead of building JAX's own.
    # Remove the codec suffix when the pinned JAX keys on the codec it actually uses.
    compilation_cache._cache = _entry_cache(directory, codec)


class _InstallAfterJaxImport(importlib.abc.MetaPathFinder):
    def __init__(self, directory: Path):
        self.directory = directory

    def find_spec(self, fullname, path, target=None):
        if fullname != "jax":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        if spec is None or spec.loader is None:
            return spec
        execute = spec.loader.exec_module

        def execute_then_install(module) -> None:
            execute(module)
            install(self.directory)

        spec.loader.exec_module = execute_then_install
        return spec


def install_when_imported(directory: Path) -> None:
    """Install the cache now if JAX is imported, otherwise as soon as it is."""
    if "jax" in sys.modules:
        install(directory)
    else:
        sys.meta_path.insert(0, _InstallAfterJaxImport(directory))

