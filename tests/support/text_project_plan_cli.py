"""Builders shared by the tests of text project plan cli."""

import json
from pathlib import Path

from feedbax.contracts.project_io import ProjectConfiguration, dump_text_project
from tests.support.application_registry import application_regions
from tests.support.project_report_plan import report_project


def write_walkthrough(root):
    project = report_project()
    files = dump_text_project(project, ProjectConfiguration(project="reaching", store="results"), registries=application_regions())
    for relative, data in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return project, files


def _files(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def _edit(root, files, document, mutate):
    name = f"documents/{document}.json"
    payload = json.loads(files[name])
    mutate(payload["payload"])
    files[name] = (json.dumps(payload, indent=2) + "\n").encode()
    (root / name).write_bytes(files[name])
