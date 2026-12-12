"""The keep-result project (an Evaluate whose states an Analyze aligns, then summarizes) with Keep Superseded set to
none, so that a rerun's earlier results are due at once."""

import os
from pathlib import Path

from feedbax.contracts.project import Project
from feedbax.desktop.release import AppPaths
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.application_registry import application_registries
from tests.support.browser_seed_actions import HomeSeed, NonSeed, print_action
from tests.support.held_outputs import _definition
from tests.support.saved_project import save_project


def _folder(home: str, project_id: str) -> Path:
    return AppPaths.resolve(instance_root=Path(home)).web / "projects" / project_id


def seed(home: str, project_id: str):
    folders = ProjectFolderService(_folder(home, project_id).parent, application_registries())
    save_project(
        folders.root / project_id, Project.model_validate(_definition(producer_kept=True)),
        settings={"keep_superseded": "none"},
    )
    return folders.open(project_id).snapshot.project_id


def trash(home: str, project_id: str) -> list[str]:
    """Every path under the project Store's trash."""
    root = _folder(home, project_id) / "results" / "trash"
    return sorted(os.path.relpath(path, root) for path in root.rglob("*")) if root.exists() else []


ACTIONS = {"seed": HomeSeed(seed), "trash": NonSeed(trash, "lists the trash a test emptied")}


if __name__ == "__main__":
    print_action(ACTIONS)
