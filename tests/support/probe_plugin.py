"""Test operation modules, each installed as a plugin of this process and the Hosts it starts, for one test."""

import os
from pathlib import Path
import sys

import pytest


def install_plugin(monkeypatch, site: Path, package: str, source: str | bytes, *, entry: str | None = None,
                   distribution: str | None = None) -> None:
    """Install the module ``package`` of ``source`` in ``site`` as a distribution whose Feedbax plugin entry point
    ``entry`` (by default the package's name) names it, for this process and the processes it starts."""
    root = site / package
    root.mkdir(parents=True, exist_ok=True)
    (root / "__init__.py").write_bytes(source.encode() if isinstance(source, str) else source)
    metadata = site / f"{package}-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(f"Name: {distribution or package.replace('_', '-')}\nVersion: 1.0\n")
    (metadata / "entry_points.txt").write_text(f"[feedbax.plugins]\n{entry or package} = {package}\n")
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (str(site), os.environ.get("PYTHONPATH")))))


def _install(package, source, tmp_path, monkeypatch):
    from tests.support.application_registry import application_registries

    install_plugin(monkeypatch, tmp_path / "plugins", package, source)
    yield application_registries()
    for loaded in [loaded for loaded in sys.modules if loaded == package or loaded.startswith(f"{package}.")]:
        del sys.modules[loaded]


def _module(name: str) -> str:
    return Path(__file__).with_name(f"{name}.py").read_text()


@pytest.fixture
def probe_operations(tmp_path, monkeypatch):
    """The operations of `tests.support.map_probe`."""
    for bundle in _install("map_probe", _module("map_probe"), tmp_path, monkeypatch):
        yield bundle.operations


@pytest.fixture
def driven_probe_bundle(tmp_path, monkeypatch):
    """The application with `tests.support.driven_probe`'s training method and operations."""
    yield from _install("driven_probe", _module("driven_probe"), tmp_path, monkeypatch)


@pytest.fixture
def budget_bundle(tmp_path, monkeypatch):
    """The application with `tests.support.budget_input`'s synthesis method, operation and training method."""
    yield from _install("budget_input", _module("budget_input"), tmp_path, monkeypatch)


@pytest.fixture
def modulated_gru_bundle(tmp_path, monkeypatch):
    """The application with `tests.support.modulated_gru`'s recurrent cells."""
    yield from _install("modulated_gru", _module("modulated_gru"), tmp_path, monkeypatch)


@pytest.fixture
def started_gain_bundle(tmp_path, monkeypatch):
    """The application with `tests.support.started_gain`'s component."""
    yield from _install("started_gain", _module("started_gain"), tmp_path, monkeypatch)


@pytest.fixture
def array_metric_bundle(tmp_path, monkeypatch):
    """The application with `tests.support.array_metric_method`'s Train method, whose metric's coordinates are a
    lambda, which pickles by no name, as a method may build its metrics in a function."""
    yield from _install("array_metric_probe", _module("array_metric_method"), tmp_path, monkeypatch)


@pytest.fixture
def trial_variable_bundle(tmp_path, monkeypatch):
    """The application with `tests.support.trial_variable_probe`'s operations."""
    yield from _install("trial_variable_probe", _module("trial_variable_probe"), tmp_path, monkeypatch)
