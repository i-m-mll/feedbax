"""Writing a project to a folder as Studio saves it."""

from pathlib import Path

from feedbax.contracts.project import Project
from feedbax.contracts.project_io import ProjectConfiguration, dump_text_project
from tests.support.project_files import changed
from tests.support.application_registry import application_regions


def save_project(folder: Path, project: Project, *, name: str | None = None, store: str = "results") -> Path:
    """Write ``project``'s files into ``folder``: the project is named ``name``, by default the folder's name, and
    its Store is ``store``, relative to the folder unless absolute. An open folder hears of each file, as of an edit
    in an editor."""
    configuration = ProjectConfiguration(project=name or folder.name, store=store)
    written = []
    for relative, data in dump_text_project(project, configuration, registries=application_regions()).items():
        path = folder / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        written.append(path)
    changed(*written)
    return folder
