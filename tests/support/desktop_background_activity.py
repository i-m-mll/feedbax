"""Builders shared by the tests of desktop background activity."""

from __future__ import annotations

from pathlib import Path

from tests.support.managed_train_fixture import managed_train_project
from tests.support.saved_project import save_project


def _project(root: Path, *, batches: int) -> None:
    project = managed_train_project(batches=batches)
    save_project(root, project)
