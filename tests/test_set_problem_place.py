"""A Problem about one entry of a Set a step uses is placed on that entry, so the Problems list leads to its row."""

from feedbax.contracts.jobs import StudioProjectWindowMapProblem
from feedbax.contracts.studio_place import StudioSetPlace
from feedbax.web.services.project_plan import row_problems
from tests.support.set_document_plan import _entries, _plan, _project
from tests.support.saved_project import save_project
from tests.support.application_registry import application_registries


def test_an_entry_that_does_not_fit_the_model_is_placed_on_that_entry_of_the_set_used_across_runs():
    entries = _entries()
    entries["heavy"]["differences"] = {"/interior/components/missing/fields/mass": {"value": 2.0}}
    plan = _plan(_project(entries))
    places = [StudioProjectWindowMapProblem.from_diagnostic(problem, declaration="").place for problem in plan.diagnostics]
    assert places and all(place == StudioSetPlace(part="set", set="alterations", entry="heavy") for place in places)


def test_an_entry_that_cannot_be_switched_per_trial_is_placed_on_that_entry_of_the_set_used_in_trials():
    raw = _project()
    raw["steps"]["train"].pop("sweep")
    raw["steps"]["train"]["set_fields"] = {"alteration": {"axis": {"set": "alterations"}, "sampling": {"kind": "weighted"}}}
    problems = [problem for problem in row_problems(_plan(raw)) if problem.step == "train"]
    assert problems
    assert all(
        isinstance(problem.place, StudioSetPlace) and problem.place.set == "alterations" and problem.place.entry in _entries()
        for problem in problems
    ), [problem.place for problem in problems]


def test_an_entry_variable_linked_to_a_model_field_it_does_not_fit_is_placed_on_that_entry_of_the_set_used_in_trials(
    tmp_path,
):
    from feedbax.contracts.project import Project
    from feedbax.web.services.project_folder import ProjectFolderService
    from tests.support.set_view import PROJECT, _raw

    raw = _raw()
    raw["documents"]["bank"]["payload"]["entries"]["nominal"] = {
        "label": "Nominal",
        "task_variables": {"wide": {"label": "Wide", "type": {"base": "real", "shape": [4]}, "value": "[0, 0, 0, 0]"}},
        "task_links": {'component.plant.state."effector/velocity"': "wide"},
    }
    folders = ProjectFolderService(tmp_path, application_registries())
    save_project(folders.root / PROJECT, Project.model_validate(raw))
    problems = [problem for problem in row_problems(folders.read_plan(PROJECT, revision=None).plan) if problem.step == "train"]
    assert [problem.place for problem in problems] == [StudioSetPlace(part="set", set="bank", entry="nominal")]
