"""Open a folder with planned figures and inspect its saved Plan identities."""

from copy import deepcopy
import json
from pathlib import Path

from feedbax.contracts.project import RootDocument, Step
from feedbax.contracts.project_sweep import Sweep
from feedbax.desktop.release import AppPaths
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.documents import editing
from tests.support.browser_seed_actions import HomeSeed, NonSeed, print_action
from tests.support.project_analyze_plan import _operations, _project
from tests.support.saved_project import save_project
from tests.support.application_registry import application_registries

FIXTURES = Path(__file__).parent


def seed(home: str, project_id: str):
    paths = AppPaths.resolve(instance_root=Path(home))
    root = paths.web / "projects" / project_id
    project = _project()
    project.sweep = Sweep.model_validate({"rows": {"base": {"label": "Baseline"}, "compare": {"from": "base", "label": "Comparison"}}})
    with editing(project, "velocity-figure") as figure:
        figure["caption"] = "Reach-aligned velocity"
        comparison = deepcopy(figure)
    comparison["caption"] = "Velocity comparison"
    with editing(project, "velocity-analysis") as analysis:
        views = analysis["views"]
        views["profile"]["label"] = "Velocity profile"
        views["comparison"] = {**views["profile"], "label": "Velocity comparison", "figure": comparison}
    save_project(root, project, name=project_id)
    return ProjectFolderService(root.parent, application_registries()).open(project_id).snapshot.project_id


def seed_labels(home: str, project_id: str):
    """The Analyze project with a Report of its figure."""
    paths = AppPaths.resolve(instance_root=Path(home))
    root = paths.web / "projects" / project_id
    project = _project()
    project.documents["velocity-report"] = RootDocument.model_validate({
        "schema": "feedbax.report_document.v1",
        "label": "Velocity report",
        "payload": json.loads((FIXTURES / "velocity-summary.report.json").read_bytes()),
    })
    project.steps["report"] = Step.model_validate(json.loads((FIXTURES / "velocity-report-step.json").read_bytes()))
    save_project(root, project, name=project_id)
    return ProjectFolderService(root.parent, application_registries()).open(project_id).snapshot.project_id


def seed_repeat(home: str, project_id: str):
    """The Analyze project with its step run once per value of `scale`, and a Report of the profile of one of its runs."""
    paths = AppPaths.resolve(instance_root=Path(home))
    root = paths.web / "projects" / project_id
    project = _project()
    project.steps["analyze"] = Step.model_validate(project.steps["analyze"].model_dump(mode="json", exclude_unset=True) | {
        "sweep": {"axes": {"scale": {"label": "Scale", "values": {
            value: {"label": label, "patches": {"operations.summarize.params.bounds_scale": {"op": "add", "value": number}}}
            for number, (value, label) in enumerate((("one", "One"), ("two", "Two")), 1)
        }}}},
    })
    project.documents["report"] = RootDocument.model_validate({
        "schema": "feedbax.report_document.v1", "label": "Profiles",
        "payload": {"title": "Profiles", "blocks": [{"figure": "figure-profile"}]},
    })
    project.steps["report"] = Step.model_validate({
        "kind": "report", "label": "Report", "base": {"document": "report"}, "inputs": {"figure-profile": {
            "step": "analyze", "element": "profile", "product": "figure",
            "where": {"clauses": [{"scale": [{"id": "one", "label": "One"}]}]},
        }},
    })
    save_project(root, project, name=project_id)
    return ProjectFolderService(root.parent, application_registries()).open(project_id).snapshot.project_id


def requests(home: str, project_id: str, revision: str):
    paths = AppPaths.resolve(instance_root=Path(home))
    folders = ProjectFolderService(paths.web / "projects", application_registries(operations=_operations()))
    plan = folders.read_plan(project_id, revision=revision).plan
    return {
        "upstream": sorted([
            *(run.request_id for run in plan.runs if run.kind != "report"),
            *(element.request_id for element in plan.elements.values()),
        ]),
        "report": {run.key.variant: run.request_id for run in plan.runs if run.kind == "report"},
    }


ACTIONS = {
    "seed": HomeSeed(seed),
    "seed_labels": HomeSeed(seed_labels),
    "seed_repeat": HomeSeed(seed_repeat),
    "requests": NonSeed(requests, "reads saved Plan identities"),
}


if __name__ == "__main__":
    print_action(ACTIONS)
