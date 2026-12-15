"""Builders shared by the tests of asking makes current."""

from feedbax.contracts.project import Project
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.managed_train_fixture import managed_evaluation_step
from tests.support.saved_project import save_project
from tests.support.train_dataset_inputs import _ARMS, budget_project, swept_budget_project


def saved_responses(bundle, tmp_path):
    """Calibrations, the Train arms that read them, and an Evaluate of each arm, saved."""
    raw = budget_project(arms=_ARMS)
    raw["steps"]["responses"] = managed_evaluation_step("campaign") | {"sweep": {"axes": {"trained": {"input": "subject"}}}}
    folders = ProjectFolderService(tmp_path / "projects", bundle)
    save_project(folders.root / "budgets", Project.model_validate(raw))
    review = folders.read_plan("budgets", revision=None)
    assert not review.plan.diagnostics, review.plan.diagnostics
    return folders, review


def saved_calibrations(bundle, tmp_path, *, classes=2, others=0):
    """One Analyze step `calibration` of ``classes`` rows, a Train arm that reads each, and ``others`` Analyze steps
    that nothing reads, saved."""
    raw = swept_budget_project({"first": "low", "last": "high"})
    values = raw["steps"]["calibration"]["sweep"]["axes"]["class"]["values"]
    sweep = raw["steps"]["campaign"]["sweep"]
    for index in range(classes - 2):
        values[f"class-{index}"] = {"patches": {"operations.crossing.params.scale": {"value": 20.0 + index}}}
    rows = [{"calibration": f"class={name}", "arm": f"arm-{name}"} for name in values]
    sweep["axes"]["arm"] = {"values": {row["arm"]: {"label": row["arm"]} for row in rows}}
    sweep["combination"] = {"manual": rows}
    for index in range(others):
        raw["steps"][f"other-{index}"] = {key: raw["steps"]["calibration"][key] for key in ("kind", "base", "inputs")} | {
            "label": f"Other {index}",
        }
    folders = ProjectFolderService(tmp_path / "projects", bundle)
    save_project(folders.root / "budgets", Project.model_validate(raw))
    review = folders.read_plan("budgets", revision=None)
    assert not review.plan.diagnostics, review.plan.diagnostics
    return folders, review
