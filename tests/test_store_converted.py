"""`feedbax store converted` on a Store that no conversion has written a record in."""

import json

from tests.support.application_registry import application_registries
from tests.support.commands import backend, command
from tests.support.project_analyze_plan import _project
from tests.support.saved_project import save_project
from feedbax.web.services.project_folder import ProjectFolderService


def test_a_store_never_converted_says_so_and_lists_nothing(tmp_path):
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    save_project(folders.root / "base", _project(), store=str(tmp_path / "store"))
    with backend(folders.root) as state:
        code, out, err = command(state, "store", "converted", folders.root / "base")
        assert (code, out.strip()) == (0, "The Store has not been converted"), (err, out)
        code, out, err = command(state, "store", "converted", folders.root / "base", "--json")
        assert code == 0, err
        assert json.loads(out) == {"converted": [], "set_aside": []}
