"""Synthetic Git repositories that no host Git configuration reaches."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from tests.support.hang import HANG_SECONDS

_SETTINGS = {
    "commit.gpgsign": "false",
    "tag.gpgsign": "false",
    "init.defaultBranch": "main",
    "core.excludesFile": os.devnull,
    "core.attributesFile": os.devnull,
}


def fixture_git_environment() -> dict[str, str]:
    """Return the process environment with every source of host Git configuration replaced.

    Host configuration reaches Git through global and system files, through
    ``GIT_CONFIG_COUNT``/``GIT_CONFIG_KEY_n``/``GIT_CONFIG_PARAMETERS``, and through the
    global ignore and attributes files that Git reads even without a global config; any of
    them can turn on commit signing with a key the fixture cannot use or change what Git
    reports as tracked.
    """
    env = {
        key: value for key, value in os.environ.items()
        if key != "GIT_CONFIG" and not key.startswith(("GIT_CONFIG_", "GIT_AUTHOR_", "GIT_COMMITTER_"))
    }
    env |= {
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Feedbax Test Fixture",
        "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
        "GIT_COMMITTER_NAME": "Feedbax Test Fixture",
        "GIT_COMMITTER_EMAIL": "fixture@example.invalid",
        "GIT_CONFIG_COUNT": str(len(_SETTINGS)),
    }
    for index, (key, value) in enumerate(_SETTINGS.items()):
        env[f"GIT_CONFIG_KEY_{index}"] = key
        env[f"GIT_CONFIG_VALUE_{index}"] = value
    return env


def isolate_git(monkeypatch: pytest.MonkeyPatch, home: Path) -> None:
    """Give this test's own process, and every process it starts, the fixture Git environment and ``home``."""
    home.mkdir(parents=True, exist_ok=True)
    for key in [key for key in os.environ if key.startswith("GIT_") or key == "XDG_CONFIG_HOME"]:
        monkeypatch.delenv(key)
    for key, value in fixture_git_environment().items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("HOME", str(home))


def run_fixture_git(root: Path, *args: str) -> str:
    """Run Git inside a synthetic test repository without host Git configuration."""
    return subprocess.run(
        ["git", "-C", str(root), "--no-optional-locks", *args],
        env=fixture_git_environment(),
        check=True,
        capture_output=True,
        text=True,
        timeout=HANG_SECONDS,
    ).stdout.strip()


def commit_files(
    root: Path,
    files: Mapping[str, str] | None = None,
    *,
    message: str = "fixture",
    paths: Sequence[str] = ("-A",),
) -> str:
    """Write ``files`` under ``root``, commit ``paths`` and return the new commit."""
    for name, text in (files or {}).items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    run_fixture_git(root, "add", *paths)
    run_fixture_git(root, "commit", "-q", "-m", message)
    return run_fixture_git(root, "rev-parse", "HEAD")


def git_repository(
    root: Path,
    files: Mapping[str, str] | None = None,
    *,
    branch: str = "main",
    message: str = "fixture",
    paths: Sequence[str] = ("-A",),
) -> str:
    """Make ``root`` a repository on ``branch`` whose first commit holds ``files`` and the files already there.

    Returns the commit.
    """
    root.mkdir(parents=True, exist_ok=True)
    run_fixture_git(root, "init", "-q", "-b", branch)
    return commit_files(root, files, message=message, paths=paths)
