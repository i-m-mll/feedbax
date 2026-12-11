"""A Report bound to a figure that prints the Task signal name."""

from pathlib import Path

from feedbax.contracts.project_io import dump_text_project
from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.project import Project
from feedbax.contracts.project_io import ProjectConfiguration
from feedbax.desktop.release import AppPaths
from feedbax.examples import load_shipped_projects
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.browser_seed_actions import HomeSeed, print_action
from tests.support.application_registry import application_regions, application_registries


def report_task_names_project() -> Project:
    raw = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    task = raw["documents"]["simple-reaches-task"]["payload"]
    task["signals"]["target_pos"]["label"] = "Requested target"
    task["validation_trials"] = {key: task["validation_trials"][key] for key in ("trial-1", "trial-2")}
    raw["steps"] = {
        "rollout": {
            "label": "Rollout",
            "kind": "evaluate",
            "base": {"inline": {"evaluation_type": "feedbax.rollout", "params": {
                "seed": 17, "trial_policy": "paired",
                "trial_set": {"kind": "every_condition"},
                "input_bindings": {"target_pos": "target_pos"},
            }}},
            "inputs": {
                "subject": {"kind": "initial_model", "source": {"document": "point-mass"}},
                "task": {"kind": "task", "source": {"document": "simple-reaches-task"}},
            },
        },
        "plot": {
            "label": "Plot",
            "kind": "analyze",
            "base": {"inline": {
                "inputs": {"states": {"kind": "dataset"}},
                "views": {"target": {
                    "label": "Target",
                    "inputs": {"states": {"input": "states"}},
                    "figure": {
                        "data": ["states"],
                        "layout": {"position": {"row": 1, "col": 1}},
                        "layers": {"target-x": {
                            "role": "states", "panel": "position", "mark": "line", "group": ["trial"],
                            "encode": {
                                "x": "transition_start",
                                "y": {"variable": "/v1/task/output/target_pos", "select": {"xy": "x"}},
                            },
                        }},
                    },
                }},
            }},
            "inputs": {"states": {"step": "rollout"}},
        },
    }
    plot = raw["steps"]["plot"]
    raw["documents"]["targets-analysis"] = {
        "label": "Targets Analysis", "schema": ANALYSIS_SCHEMA, "payload": plot["base"]["inline"],
    }
    plot["base"] = {"document": "targets-analysis"}
    raw["documents"]["targets-report"] = {
        "label": "Targets", "schema": "feedbax.report_document.v1",
        "payload": {"title": "Targets", "blocks": [{"figure": "target"}]},
    }
    raw["steps"]["report"] = {
        "kind": "report", "label": "Report", "base": {"document": "targets-report"},
        "inputs": {"target": {"step": "plot", "element": "target", "product": "figure"}},
    }
    return Project.model_validate(raw)


def seed(home: str, project_id: str) -> str:
    paths = AppPaths.resolve(instance_root=Path(home))
    root = paths.web / "projects" / project_id
    configuration = ProjectConfiguration(project=project_id, store="results")
    for name, data in dump_text_project(report_task_names_project(), configuration, registries=application_regions()).items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return ProjectFolderService(root.parent, application_registries()).open(project_id).snapshot.project_id


ACTIONS = {"seed": HomeSeed(seed)}


if __name__ == "__main__":
    print_action(ACTIONS)
