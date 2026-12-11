"""Builders shared by the tests of desktop deploy."""

from __future__ import annotations

import pytest

from tests.support.git_fixtures import isolate_git, run_fixture_git


@pytest.fixture
def root(tmp_path, monkeypatch):
    """An empty repository on develop; this test's Git, and Git in every process it starts, read no host configuration."""
    isolate_git(monkeypatch, tmp_path / "home")
    root = tmp_path / "repo"
    root.mkdir()
    run_fixture_git(root, "init", "-q", "-b", "develop")
    return root
