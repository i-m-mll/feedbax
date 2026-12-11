"""A group of steps is a label for organizing a project: it changes no run and no request, at any depth, except where a
figure prints it to tell two of its own inputs apart."""

import json
from pathlib import Path

import pytest

from feedbax.contracts.project_io import dump_text_project
from feedbax.application.stored_regions import StoredRegionRegistries
from feedbax.contracts.project_io import ProjectConfiguration, ProjectReadError, parse_text_project_files
from feedbax.contracts.studio_project import PresentationDocument
from feedbax.examples import load_shipped_projects
from feedbax.contracts.project import Project
from feedbax.contracts.request_identity import decode_request
from feedbax.planner.project_plan import RunKey, compile_project
from tests.support.compile_projects import (
    analyzed_model, branching, kept_runs, listed_subjects, repeated_report, set_entries, shared_rows,
)
from tests.support.application_registry import application_registries


def _identities(project):
    """Every request the project's plan makes: each run's, each Analyze element's and render's, and each Report's."""
    plan = compile_project(project, application_registries())
    assert not plan.diagnostics
    return plan, {row.key: row.request_id for row in plan.runs} | {
        key: element.request_id for key, element in plan.elements.items()
    }


def _files():
    project = load_shipped_projects()["point-mass-reaching"]
    files = dump_text_project(
        project, ProjectConfiguration(project="reaching", store="results"),
        registries=StoredRegionRegistries(application_registries()),
    )
    return project, files, sorted(name for name in files if name.startswith("steps/"))


def _edited(files, name: str, edit):
    data = json.loads(files[name])
    edit(data)
    return files | {name: json.dumps(data).encode()}


def _campaign(second_label: str):
    """The set campaign with a second Evaluate of label ``second_label`` beside "Kick check", both read by the
    analysis, whose table prints each run's source step; the Report shows that table."""
    project = load_shipped_projects()["point-mass-set-campaign"]
    files = dump_text_project(
        project, ProjectConfiguration(project="campaign", store="results"),
        registries=StoredRegionRegistries(application_registries()),
    )
    files["steps/kick-check-2.json"] = files["steps/kick-check.json"]
    files = _edited(files, "steps/kick-check-2.json", lambda step: step.update(label=second_label))

    def read_both(step):
        states = step["inputs"]["states"]
        step["inputs"]["states"] = [states, states | {"step": "kick-check-2"}]

    def print_source(document):
        table = document["payload"]["views"]["peak-by-kick"]["table"]
        table["rows"] = ["source", *table["rows"]]
        table["columns"] = [{"value": "source"}, *table["columns"]]

    files = _edited(files, "steps/kick-analysis.json", read_both)
    return _edited(files, "documents/kick-analysis.json", print_source)


def _grouped(files, paths: dict[str, object], root: str = "/reaching"):
    edited = dict(files)
    for path, group in paths.items():
        edited[path] = json.dumps(json.loads(files[path]) | {"group": group}).encode()
    return parse_text_project_files(Path(root), edited).project


def _source_names(plan):
    (render,) = [element for element in plan.elements.values() if element.kind == "render"]
    spec = decode_request(plan.requests[render.request_id], plan.documents.__getitem__).spec
    return set(spec.names["source"].values())


def test_nesting_moving_and_renaming_groups_leave_every_request_unchanged():
    files = _campaign("Kick check, heavy")
    steps = sorted(name for name in files if name.startswith("steps/"))
    plan, before = _identities(_grouped(files, {}, "/campaign"))
    assert _source_names(plan) == {"Kick check", "Kick check, heavy"}
    assert any(key.step == "kick-report" for key in before if isinstance(key, RunKey))

    nested = _grouped(files, {
        steps[0]: ["Imported ensembles"], **{path: ["Hold pilot", "Test bank", "Responses"] for path in steps[1:]},
    }, "/campaign")
    plan, after = _identities(nested)
    assert after == before
    assert {step.group for step in plan.steps.values()} == {
        ("Imported ensembles",), ("Hold pilot", "Test bank", "Responses"),
    }
    _, moved = _identities(_grouped(files, {path: ["Imported ensembles", "Responses"] for path in steps}, "/campaign"))
    assert moved == before
    _, renamed = _identities(_grouped(files, {path: ["Hold pilot, renamed", "Test bank"] for path in steps}, "/campaign"))
    assert renamed == before


def test_a_figure_tells_apart_two_steps_of_one_label_by_their_paths_after_the_prefix_they_share():
    """Caught: a figure prints two inputs of one label alike, prints the groups they share, or a group edit that does
    not tell them apart changes a request."""
    files = _campaign("Kick check")

    def grouped(study: str, train: list[str] | None = None):
        paths: dict[str, object] = {
            "steps/kick-check.json": [study, "Fast"], "steps/kick-check-2.json": [study, "Slow"],
        }
        return _grouped(files, paths | ({"steps/train.json": train} if train else {}), "/campaign")

    plan, before = _identities(grouped("Study"))
    assert _source_names(plan) == {"Fast / Kick check", "Slow / Kick check"}
    assert _identities(grouped("Study, renamed"))[1] == before
    assert _identities(grouped("Study", ["Training"]))[1] == before


def _subjects_from_two_trains():
    """`branching`, with its Evaluate swept over two single-run Trains and its figures drawn per member."""
    raw = branching().model_dump(mode="json", by_alias=True, exclude_unset=True)
    evaluate = raw["steps"]["evaluate"]
    evaluate["inputs"]["subject"] = [evaluate["inputs"]["subject"], {"step": "train-b", "checkpoint": "last"}]
    evaluate["sweep"] = {"axes": {"model": {"input": "subject"}}}
    raw["documents"]["velocity-figure"]["payload"]["layers"]["bounds"]["group"] = ["condition", "member"]
    return Project.model_validate(raw)


_REGROUPED = {
    **load_shipped_projects(),
    "shared rows": shared_rows(2), "analyzed model": analyzed_model(2), "branching": branching(),
    "set entries": set_entries(2, 2), "repeated report": repeated_report(2), "listed subjects": listed_subjects(2),
    "kept runs": kept_runs(2, 1), "subjects from two trains": _subjects_from_two_trains(),
}


@pytest.mark.parametrize("name", list(_REGROUPED))
def test_putting_every_step_in_one_group_and_renaming_it_changes_no_request(name):
    """Caught: any group path in any request, by whatever route a step's name reaches it.

    Every step is put in one group, so no figure has two inputs of one label that a group tells apart."""
    project = _REGROUPED[name]

    def grouped(path):
        return project.model_copy(update={"steps": {
            key: step.model_copy(update={"group": list(path)}) for key, step in project.steps.items()
        }})

    _, before = _identities(project)
    assert _identities(grouped(["Outer", "Inner"]))[1] == before
    assert _identities(grouped(["Renamed"]))[1] == before


def test_a_group_written_as_one_name_is_refused_on_its_step_file():
    _, files, steps = _files()
    with pytest.raises(ProjectReadError) as refused:
        _grouped(files, {steps[0]: "Imported ensembles"})
    assert steps[0] in str(refused.value)
    assert "group:" in str(refused.value)


def test_a_group_name_is_listed_once_among_its_siblings_and_may_recur_under_another_parent():
    under_two = {"groups": [
        {"name": "Hold pilot", "groups": [{"name": "Test bank", "collapsed": True}]},
        {"name": "Conditioning", "groups": [{"name": "Test bank"}]},
    ]}
    assert PresentationDocument.model_validate(under_two).groups[1].groups[0].name == "Test bank"
    with pytest.raises(ValueError):
        PresentationDocument.model_validate({"groups": [
            {"name": "Hold pilot", "groups": [{"name": "Test bank"}, {"name": "Test bank", "hidden": True}]},
        ]})
