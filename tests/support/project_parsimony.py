"""Builders shared by the tests of project parsimony."""

import json
from collections.abc import Callable, Mapping
from pathlib import Path

from feedbax.application.project_parsimony import (
    authored_key_paths,
    project_file_meaning,
    without_authored_key,
)
from feedbax.contracts.project_io import dump_text_project
from feedbax.contracts.project_storage import write_project_file
from tests.support.application_registry import application_regions
from feedbax.contracts.project import Project
from feedbax.contracts.project_io import (
    STUDIO_PRESENTATION_FILENAME,
    ProjectConfiguration,
    parse_text_project_files,
)
from feedbax.contracts.studio_project import PresentationDocument

PRESENTATION = {
    "documents": {"model": {
        "positions": {"component.point": {"x": -0.0, "y": 1.0}},
        "flipped": {"component.point": True},
        "collapsed": {"controller/graph": True},
        "waypoints": {"wire.route": [{"x": 1.0, "y": 2.0}]},
        "camera": {"x": 0, "y": 0, "zoom": 0.5},
    }},
    "steps": {"train": {"sweep_order": ["length"], "model_positions": {"model": {"component.point": {"x": 2, "y": 0}}}}},
    "groups": [
        {"name": "Imported ensembles", "collapsed": True},
        {"name": "Hold pilot", "groups": [{"name": "Test bank", "groups": [{"name": "Responses", "hidden": True}]}]},
    ],
}


type Observe = Callable[[Project], object]


regions = application_regions()


def _meaning(model):
    return project_file_meaning(model, registries=regions)


def read(files: Mapping[str, bytes], root: Path, observe: Observe | None):
    text = parse_text_project_files(root, files)
    presentation = PresentationDocument.model_validate(json.loads(files[STUDIO_PRESENTATION_FILENAME]))
    project = text.project
    meaning = (
        _meaning(text.configuration), _meaning(text.manifest), _meaning(presentation),
        {key: _meaning(value) for key, value in project.documents.items()},
        {key: _meaning(value) for key, value in project.steps.items()},
        _meaning(project.sweep) if project.sweep is not None else None,
        observe(project) if observe is not None else None,
    )
    return text, presentation, meaning


def verify_parsimony(root: Path, project: Project, *, observe: Observe | None = None) -> dict[str, bytes]:
    configuration = ProjectConfiguration(project="fixture", store="results", settings={})
    presentation = PresentationDocument.model_validate(PRESENTATION)
    files = dump_text_project(project, configuration, registries=regions) | {
        STUDIO_PRESENTATION_FILENAME: write_project_file(presentation, registries=regions),
    }
    reopened, shown, expected = read(files, root, observe)
    assert {key: _meaning(value) for key, value in reopened.project.documents.items()} == {
        key: _meaning(value) for key, value in project.documents.items()
    }
    assert {key: _meaning(value) for key, value in reopened.project.steps.items()} == {
        key: _meaning(value) for key, value in project.steps.items()
    }
    if observe is not None:
        assert observe(reopened.project) == observe(project)
    rewritten = dump_text_project(reopened.project, reopened.configuration, registries=regions)
    assert rewritten | {STUDIO_PRESENTATION_FILENAME: write_project_file(shown, registries=regions)} == files

    verify_essential_keys(files, root, observe, expected)
    return files


def verify_essential_keys(files, root, observe, expected):
    for relative, data in files.items():
        original = json.loads(data)
        for path in authored_key_paths(original):
            edited = without_authored_key(original, path)
            candidate = files | {relative: json.dumps(edited).encode()}
            try:
                _, _, changed = read(candidate, root, observe)
            except ValueError:
                continue
            assert changed != expected, f"{relative} repeats a default at {path}"
