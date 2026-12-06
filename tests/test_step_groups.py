"""A group of steps is a label for organizing a project: it changes no run and no request."""

import json
from pathlib import Path

from feedbax.application.project_writer import dump_text_project
from feedbax.contracts.project_io import ProjectConfiguration, parse_text_project_files
from feedbax.examples import load_shipped_projects
from feedbax.planner.project_plan import compile_project


def _identities(project):
    plan = compile_project(project)
    assert not plan.diagnostics
    return plan, {row.key: row.request_id for row in plan.runs}


def test_grouping_and_renaming_a_group_leave_every_request_unchanged():
    project = load_shipped_projects()["point-mass-reaching"]
    _, before = _identities(project)
    files = dump_text_project(project, ProjectConfiguration(project="reaching", store="results"))
    steps = sorted(name for name in files if name.startswith("steps/"))
    assert len(steps) >= 2

    def grouped(names: dict[str, str]):
        edited = dict(files)
        for path, group in names.items():
            edited[path] = json.dumps(json.loads(files[path]) | {"group": group}).encode()
        return parse_text_project_files(Path("/reaching"), edited).project

    first = grouped({steps[0]: "Imported ensembles", **{path: "Controller synthesis" for path in steps[1:]}})
    plan, after = _identities(first)
    assert after == before
    assert {step.group for step in plan.steps.values()} == {"Imported ensembles", "Controller synthesis"}
    _, renamed = _identities(grouped({path: "Synthesis, renamed" for path in steps}))
    assert renamed == before
