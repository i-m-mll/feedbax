"""Test operation modules, each installed as a plugin of this process and the Hosts it starts, for one test."""

import os
from pathlib import Path
import sys

import pytest

from feedbax.application.composition import load_application
from tests.support import budget_input, driven_probe, map_probe


def _install(module, tmp_path, monkeypatch):
    name = module.__name__.rpartition(".")[2]
    plugins = tmp_path / "plugins"
    package = plugins / name
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(Path(module.__file__).read_text())
    metadata = plugins / f"{name}-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(f"Name: {name.replace('_', '-')}\nVersion: 1.0\n")
    (metadata / "entry_points.txt").write_text(f"[feedbax.plugins]\n{name} = {name}\n")
    monkeypatch.syspath_prepend(str(plugins))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (str(plugins), os.environ.get("PYTHONPATH")))))
    yield load_application().bundle
    for loaded in [loaded for loaded in sys.modules if loaded == name or loaded.startswith(f"{name}.")]:
        del sys.modules[loaded]


@pytest.fixture
def probe_operations(tmp_path, monkeypatch):
    """The operations of `tests.support.map_probe`."""
    for bundle in _install(map_probe, tmp_path, monkeypatch):
        yield bundle.operations


@pytest.fixture
def driven_probe_bundle(tmp_path, monkeypatch):
    """The application with `tests.support.driven_probe`'s training method and operations."""
    yield from _install(driven_probe, tmp_path, monkeypatch)


@pytest.fixture
def budget_bundle(tmp_path, monkeypatch):
    """The application with `tests.support.budget_input`'s synthesis method, operation and training method."""
    yield from _install(budget_input, tmp_path, monkeypatch)
