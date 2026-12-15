"""The project whose edits `edit-profile.spec.ts` times, and those edits."""

from __future__ import annotations

from pathlib import Path

from feedbax.desktop.release import AppPaths
from feedbax.web.services.project_folder import ProjectFolderService
from scripts.compile_memory import project_copy
from scripts.compile_profile import FIXTURE
from tests.support.application_registry import application_registries
from tests.support.browser_seed_actions import HomeSeed, NonSeed, print_action
from tests.support.compile_projects import edited_project
from tests.support.saved_project import save_project


def _projects(home: str) -> Path:
    return AppPaths.resolve(instance_root=Path(home)).web / "projects"


def _seeded(folder: Path) -> dict:
    folders = ProjectFolderService(folder.parent, application_registries())
    project = folders.project_id(folder.name)
    steps = folders.open(folder.name).snapshot.project.steps
    return {"project": project, "folder": str(folder), "steps": {name: step.kind for name, step in steps.items()}}


def seed(home: str, name: str, *size: str) -> dict:
    project, edits = edited_project(*(map(int, size) if size else FIXTURE))
    return _seeded(save_project(_projects(home) / name, project)) | {"edits": edits}


def copy(home: str, source: str) -> dict:
    projects = _projects(home)
    projects.mkdir(parents=True, exist_ok=True)
    return _seeded(project_copy(Path(source), projects))


ACTIONS = {
    "seed": HomeSeed(seed, cases=(("1", "1", "1", "2"),)),
    "copy": NonSeed(copy, "copies a project folder the profile was given"),
}


if __name__ == "__main__":
    print_action(ACTIONS)
