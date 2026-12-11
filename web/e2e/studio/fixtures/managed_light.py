"""Seed a bounded saved pipeline and read its status through the CLI."""

import json
import sys
from functools import partial
from pathlib import Path

from feedbax.desktop.release import AppPaths
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.browser_seed_actions import HomeSeed, NonSeed
from tests.support.saved_project import save_project
from tests.support.application_registry import application_registries


def seed(project: str, root: Path, *, variants: bool = False) -> None:
    from feedbax.contracts.project import Project
    from web.e2e.studio.fixtures.canonical_evaluate import _evaluation_project

    raw = _evaluation_project()
    raw["steps"] = {name: raw["steps"][name] for name in ("train", "conditions")}
    if variants:
        raw["sweep"] = {"rows": {"base": {"label": "Baseline"}, "compare": {"from": "base", "label": "Comparison"}}}
    save_project(root, Project.model_validate(raw), name=project)
    document = ProjectFolderService(root.parent, application_registries()).open(project)
    print(json.dumps(document.snapshot.project_id))


def seed_home(instance: str, project: str, *, variants: bool = False) -> int:
    paths = AppPaths.resolve(instance_root=Path(instance))
    seed(project, paths.web / "projects" / project, variants=variants)
    return 0


def status(instance: str, project: str) -> int:
    from feedbax.cli import main as cli

    paths = AppPaths.resolve(instance_root=Path(instance))
    projects = paths.web / "projects"
    _, location = ProjectFolderService(projects, application_registries()).open_native_id(project)
    return cli(["status", str(location.path), "--json", "--home", instance])


ACTIONS = {
    "seed": HomeSeed(seed_home),
    "seed-variants": HomeSeed(partial(seed_home, variants=True)),
    "status": NonSeed(status, "reads current Host-backed status through the CLI"),
}

if __name__ == "__main__":
    action, *arguments = sys.argv[1:]
    raise SystemExit(ACTIONS[action].command(*arguments))
