"""Builders shared by the tests of desktop deploy."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from tests.support.hang import HANG_SECONDS


def git(root: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    return subprocess.run(
        ["git", "-c", "commit.gpgsign=false", *args], cwd=root, env=env, check=True, capture_output=True, text=True,
        timeout=HANG_SECONDS,
    ).stdout.strip()


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "develop")
    return root
