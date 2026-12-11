"""Seed the generated project of `tests.support.populated_project`, and give it its saved results."""

from pathlib import Path

from feedbax.desktop.release import AppPaths
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.browser_seed_actions import HomeSeed, NonSeed, print_action
from tests.support.populated_project import LARGE, SMALL, copy_results, populated_project
from tests.support.saved_project import save_project
from tests.support.application_registry import application_registries


def _folder(home: str, project: str) -> Path:
    return AppPaths.resolve(instance_root=Path(home)).web / "projects" / project


def seed(home: str, project: str, steps: str = str(SMALL)) -> str:
    root = _folder(home, project)
    save_project(root, populated_project(int(steps)))
    return ProjectFolderService(root.parent, application_registries()).open(project).snapshot.project_id


def results(home: str, project: str, steps: str) -> None:
    copy_results(int(steps), _folder(home, project))


ACTIONS = {
    "seed": HomeSeed(seed, cases=((), (str(LARGE),))),
    "results": NonSeed(results, "copies results that a Host of their own computed"),
}


if __name__ == "__main__":
    print_action(ACTIONS)
