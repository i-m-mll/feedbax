"""The shipped reaching example trained briefly, evaluated, and analysed into per-condition peak velocities, which the
report-table spec tabulates and places in a Report."""

from itertools import islice

from tests.support.browser_seed_actions import HomeSeed, print_action

from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.examples import load_shipped_projects
from web.e2e.studio.fixtures.canonical_evaluate import _seed


def seed(home: str, project_id: str):
    project = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    task = project["documents"]["simple-reaches-task"]["payload"]
    task["fixed_steps"] = 8
    task["epochs"]["move"]["end"]["length"] = "8 st"
    task["validation_trials"] = dict(islice(task["validation_trials"].items(), 2))
    train = project["steps"]["simple-reaches"]
    train["base"]["inline"]["training_config"].update(batch_size=1, replicates=1)
    project["steps"] = {
        "train": train | {"label": "Train"},
        "reaches": {
            "kind": "evaluate",
            "label": "Reaches",
            "base": {"inline": {"evaluation_type": "feedbax.rollout", "params": {
                "seed": 7, "trial_policy": "paired", "variation": [], "trial_set": {"kind": "every_condition"},
            }}},
            "inputs": {"subject": {"step": "train", "checkpoint": "last"}},
        },
        "peaks": {
            "kind": "analyze",
            "label": "Peaks",
            "base": {"document": "peaks"},
            "inputs": {"states": {"step": "reaches"}},
        },
    }
    project["documents"] |= {"peaks": {"schema": ANALYSIS_SCHEMA, "label": "Peaks", "payload": {
        "inputs": {"states": {"kind": "dataset"}},
        "operations": {
            "align": {
                "label": "Align",
                "operation": "feedbax.aligned_velocity",
                "params": {
                    "position": "/v1/model/state/plant/effector~1position",
                    "velocity": "/v1/model/state/plant/effector~1velocity",
                    "target": "/v1/task/output/target_pos",
                },
                "inputs": {"states": {"input": "states"}},
            },
            "peak": {
                "label": "Peak",
                "operation": "feedbax.peak",
                "params": {"variable": "parallel_velocity", "over": "state_time"},
                "inputs": {"dataset": {"element": "align", "product": "velocity"}},
            },
            "summary": {
                "label": "Peak summary",
                "operation": "feedbax.summarize",
                "params": {"variable": "peak", "over": ["trial"], "ddof": 0},
                "inputs": {"dataset": {"element": "peak", "product": "peak"}},
            },
        },
    }}}
    return _seed(home, project_id, project)


ACTIONS = {"seed": HomeSeed(seed)}


if __name__ == "__main__":
    print_action(ACTIONS)
