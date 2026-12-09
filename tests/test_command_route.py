"""A client's command line runs in the backend through the command route."""

from fastapi.testclient import TestClient

from feedbax.bin.client import COMMAND_ROUTE
from feedbax.bin.command_route import register_command_route
from feedbax.host import HostClient
from feedbax.web.app import create_app
from tests.test_text_project_plan_cli import _write_walkthrough


def test_the_route_runs_argv_from_the_clients_directory_and_returns_its_streams_and_code(tmp_path):
    """Caught: paths resolved against the backend's directory, or output and exit code lost on the way back."""
    root = tmp_path / "saved"
    _write_walkthrough(root)
    app = create_app(projects_dir=tmp_path, automatic_run="off", host=HostClient(tmp_path / "host", interpreter=None))
    register_command_route(app)
    with TestClient(app) as client:
        shown = client.post(COMMAND_ROUTE, json={"argv": ["status", "steps"], "cwd": str(root)})
        assert shown.status_code == 200
        result = shown.json()
        assert result["exit_code"] == 0
        assert result["stdout"].splitlines()[0].split("\t") == ["ADDRESS", "ROW", "STATE", "REASON"]
        assert "Only results in the Store are shown" in result["stderr"]

        unknown = client.post(COMMAND_ROUTE, json={"argv": ["plan", "."], "cwd": str(root)}).json()
        assert unknown["exit_code"] == 2 and "unknown command" in unknown["stderr"]
