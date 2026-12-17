"""The Studio bundle that a release installs, built as the release builds it."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.distribution("The release's Studio build, made by the desktop packager's own step, carries no libavoid file or code.")
def test_release_studio_carries_no_libavoid(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "desktop"))
    package = importlib.import_module("package")
    package.build_studio(SimpleNamespace(contents=tmp_path))
    files = [path for path in (tmp_path / "Resources" / "studio").rglob("*") if path.is_file()]
    assert files
    assert [path.name for path in files if "libavoid" in path.name.lower() or path.suffix == ".wasm"] == []
    assert [path.name for path in files if b"AvoidLib" in path.read_bytes()] == []
