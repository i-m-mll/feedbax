"""Builders shared by the tests of saved light run."""

from feedbax.examples import load_shipped_projects
from tests.support.canonical_evaluate_admission import managed_evaluation_definition
from tests.support.project_report_plan import report_project

TRIALS = ["0", "1"]


def saved_light_definition(*, paired=False):
    project = report_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    evaluation = managed_evaluation_definition()
    train = evaluation["steps"]["train"]
    task = load_shipped_projects()["point-mass-reaching"].documents["simple-reaches-task"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    task["payload"]["fixed_steps"] = 8
    del task["payload"]["validation_trials"]
    task["payload"]["epochs"]["move"]["end"]["length"] = "8 st"
    evaluation["documents"]["task"] = task
    project["documents"] = evaluation["documents"] | {
        name: project["documents"][name]
        for name in ("velocity-analysis", "velocity-figure", "velocity-report")
    }
    project["documents"]["velocity-figure"]["payload"]["layers"]["bounds"]["style"] = {"label": "{condition}"}
    project["steps"]["train"] = train
    step = "conditions" if paired else "baseline"
    project["steps"][step] = evaluation["steps"][step]
    for evaluate in project["steps"].values():
        if evaluate.get("kind") == "evaluate":
            evaluate["base"]["inline"]["params"]["trial_set"] = {"kind": "sample", "count": len(TRIALS)}
    project["documents"]["velocity-analysis"]["payload"]["operations"]["align"]["params"]["target"] = (
        "/v1/task/output/target_pos"
    )
    return project
