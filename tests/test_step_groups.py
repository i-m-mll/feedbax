"""A group of steps is a label for organizing a project: it changes no run and no request, at any depth."""

import json
from pathlib import Path

import pytest

from feedbax.application.project_writer import dump_text_project
from feedbax.contracts.project_io import ProjectConfiguration, ProjectReadError, parse_text_project_files
from feedbax.contracts.studio_project import PresentationDocument
from feedbax.examples import load_shipped_projects
from feedbax.planner.project_plan import compile_project


def _identities(project):
    plan = compile_project(project)
    assert not plan.diagnostics
    return plan, {row.key: row.request_id for row in plan.runs}


def _files():
    project = load_shipped_projects()["point-mass-reaching"]
    files = dump_text_project(project, ProjectConfiguration(project="reaching", store="results"))
    return project, files, sorted(name for name in files if name.startswith("steps/"))


def _grouped(files, paths: dict[str, object]):
    edited = dict(files)
    for path, group in paths.items():
        edited[path] = json.dumps(json.loads(files[path]) | {"group": group}).encode()
    return parse_text_project_files(Path("/reaching"), edited).project


def test_nesting_moving_and_renaming_groups_leave_every_request_unchanged():
    project, files, steps = _files()
    _, before = _identities(project)
    assert len(steps) >= 2

    nested = _grouped(files, {
        steps[0]: ["Imported ensembles"], **{path: ["Hold pilot", "Test bank", "Responses"] for path in steps[1:]},
    })
    plan, after = _identities(nested)
    assert after == before
    assert {step.group for step in plan.steps.values()} == {
        ("Imported ensembles",), ("Hold pilot", "Test bank", "Responses"),
    }
    _, moved = _identities(_grouped(files, {path: ["Imported ensembles", "Responses"] for path in steps}))
    assert moved == before
    _, renamed = _identities(_grouped(files, {path: ["Hold pilot, renamed", "Test bank"] for path in steps}))
    assert renamed == before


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
