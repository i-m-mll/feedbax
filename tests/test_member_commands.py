import json
from pathlib import Path

import pytest

from feedbax.contracts.studio_project import StudioMemberCommand
from feedbax.project_folder import ProjectFolder
from tests.support.application_registry import application_registries
from tests.support.compile_projects import branching
from tests.support.saved_project import save_project

_COMMANDS = {
    "rename a document": {"kind": "rename", "family": "documents", "member": "velocity-analysis", "label": "Renamed"},
    "rename a step": {"kind": "rename", "family": "steps", "member": "velocity", "label": "Renamed"},
    "duplicate a document": {"kind": "duplicate", "family": "documents", "member": "velocity-analysis", "name": "copied"},
    "duplicate a step": {"kind": "duplicate", "family": "steps", "member": "velocity", "name": "copied"},
}


def _uncanonical(root: Path) -> dict[str, bytes]:
    """Rewrite every authored file in a form the project's writer would not produce, returning the new bytes."""
    written = {}
    for path in sorted(root.glob("documents/*.json")) + sorted(root.glob("steps/*.json")):
        data = json.dumps(json.loads(path.read_bytes()), indent=1, sort_keys=True).encode()
        path.write_bytes(data)
        written[path.relative_to(root).as_posix()] = data
    return written


@pytest.mark.parametrize("command", _COMMANDS.values(), ids=_COMMANDS.keys())
def test_a_member_command_writes_only_the_documents_it_changes(command, tmp_path):
    """Caught: a member command rewrites every file of the project whose bytes are not canonical, so the owner's
    unrelated documents change on disk when one member is renamed or copied."""
    root = save_project(tmp_path / "branching", branching())
    held = _uncanonical(root)
    folders = ProjectFolder(tmp_path, application_registries())
    snapshot = folders.read("branching")
    folders.member_command("branching", StudioMemberCommand.model_validate({
        "revision": snapshot.revision, "presentation_revision": snapshot.presentation_revision, "command": command,
    }))
    changed = {name for name, data in held.items() if (root / name).read_bytes() != data}
    assert changed <= {f"{command['family']}/{command['member']}.json"}
    folders.close()
