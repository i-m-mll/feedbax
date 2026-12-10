"""Builders shared by the tests of asking makes current."""

from feedbax.contracts.project import Project
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.managed_train_fixture import managed_evaluation_step
from tests.support.saved_project import save_project
from tests.support.train_dataset_inputs import _ARMS, budget_project


def saved_responses(bundle, tmp_path):
    """Calibrations, the Train arms that read them, and an Evaluate of each arm, saved."""
    raw = budget_project(arms=_ARMS)
    raw["steps"]["responses"] = managed_evaluation_step("campaign") | {"sweep": {"axes": {"trained": {"input": "subject"}}}}
    folders = ProjectFolderService(
        tmp_path / "projects", operations=bundle.operations, training_methods=bundle.training_methods,
    )
    save_project(folders.root / "budgets", Project.model_validate(raw))
    review = folders.read_plan("budgets", revision=None)
    assert not review.plan.diagnostics, review.plan.diagnostics
    return folders, review
