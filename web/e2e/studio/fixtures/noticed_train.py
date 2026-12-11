"""A Train and its Evaluate with saved results made under another install: the version of one distribution their
code loaded differs from the present one, which Studio shows as each result's version notice."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import pytest

from feedbax.desktop.release import AppPaths
from feedbax.validity.recording import WorkerRecorder
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.browser_seed_actions import HomeSeed, NonSeed, print_action
from tests.support.inline_host import inline_host_at
from tests.support.trained_pairs import NAME, trained_pairs, write_pairs
from tests.support.application_registry import application_registries

INSTALLED = "0.0.1"
"""The version the results record for the first distribution their code loaded."""


def _folder(home: str, project: str) -> Path:
    return AppPaths.resolve(instance_root=Path(home)).web / "projects" / project


def seed(home: str, project: str) -> str:
    root = _folder(home, project)
    write_pairs(root, 1)
    return ProjectFolderService(root.parent, application_registries()).open(project).snapshot.project_id


def results(home: str, project: str) -> str:
    """Run the project's rows on a Host of its own, recording ``INSTALLED`` as the version of the first distribution
    their code loaded, give the project the results, and name that distribution."""
    loaded = WorkerRecorder._loaded_environment
    changed: list[str] = []

    def elsewhere(self, environment):
        versions = loaded(self, environment)
        if not changed:
            changed.append(min(versions))
        return versions | {changed[0]: INSTALLED}

    with TemporaryDirectory() as built, pytest.MonkeyPatch.context() as patch:
        patch.setattr(WorkerRecorder, "_loaded_environment", elsewhere)
        with inline_host_at(Path(built) / "host") as client:
            trained_pairs(Path(built), client, pairs=1, history=False)
        shutil.copytree(Path(built) / NAME / "results", _folder(home, project) / "results")
    return changed[0]


ACTIONS = {
    "seed": HomeSeed(seed),
    "results": NonSeed(results, "gives the project results that a Host of its own computed"),
}


if __name__ == "__main__":
    print_action(ACTIONS)
