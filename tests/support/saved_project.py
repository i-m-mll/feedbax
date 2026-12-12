"""Writing a project to a folder as Studio saves it."""

from pathlib import Path

from feedbax.contracts.project import Payload, Project
from feedbax.contracts.project_io import ProjectConfiguration, dump_text_project
from tests.support.project_files import changing
from tests.support.application_registry import application_regions


def save_project(
    folder: Path, project: Project, *, name: str | None = None, store: str = "results", settings: Payload | None = None,
) -> Path:
    """Write ``project``'s files into ``folder``: the project is named ``name``, by default the folder's name, its
    Store is ``store``, relative to the folder unless absolute, and its settings ``settings``. An open folder hears of
    each file, as of an edit in an editor."""
    configuration = ProjectConfiguration(project=name or folder.name, store=store, settings=settings or {})
    files = dump_text_project(project, configuration, registries=application_regions())
    with changing(*(folder / relative for relative in files)):
        for relative, data in files.items():
            path = folder / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    return folder
