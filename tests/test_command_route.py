"""A client's command line runs in the backend through the command route."""

import json

from fastapi.testclient import TestClient

from feedbax.bin.client import COMMAND_ROUTE
from feedbax.bin.command_route import register_command_route
from feedbax.host import HostClient
from feedbax.web.app import create_app
from tests.support.text_project_plan_cli import write_walkthrough


def test_the_route_runs_argv_from_the_clients_directory_and_streams_its_lines_and_code(tmp_path):
    """Caught: paths resolved against the backend's directory, or lines, their stream or the exit code lost on the way
    back."""
    root = tmp_path / "saved"
    write_walkthrough(root)
    app = create_app(projects_dir=tmp_path, automatic_run="off", host=HostClient(tmp_path / "host", interpreter=None))
    register_command_route(app)

    def run(*argv: str) -> tuple[list[dict], dict]:
        with client.stream("POST", COMMAND_ROUTE, json={"argv": list(argv), "cwd": str(root)}) as shown:
            assert shown.status_code == 200
            *lines, end = [json.loads(line) for line in shown.iter_lines() if line]
        return lines, end

    with TestClient(app) as client:
        lines, end = run("status", "steps")
        assert end == {"exit_code": 0}
        stdout = [line["text"] for line in lines if line["stream"] == "stdout"]
        assert stdout[0].rstrip("\n").split("\t") == ["ADDRESS", "ROW", "STATE", "REASON"]
        assert any("Only results in the Store are shown" in line["text"] for line in lines if line["stream"] == "stderr")

        lines, end = run("plan", ".")
        assert end == {"exit_code": 2} and any("unknown command" in line["text"] for line in lines)


def test_a_command_that_raises_ends_with_an_exit_code_and_says_what_it_raised(tmp_path, monkeypatch):
    """Caught: a command that raised in the backend ending its reply with no exit code, and its error nowhere the
    client could read it."""
    from feedbax.bin import command_route

    def raises(*_args, **_kwargs):
        raise RuntimeError("Project changed before this edit.")

    monkeypatch.setattr(command_route, "run_project_command", raises)
    app = create_app(projects_dir=tmp_path, automatic_run="off", host=HostClient(tmp_path / "host", interpreter=None))
    register_command_route(app)
    with TestClient(app) as client, client.stream(
        "POST", COMMAND_ROUTE, json={"argv": ["result", "stop-keeping"], "cwd": str(tmp_path)},
    ) as shown:
        *lines, end = [json.loads(line) for line in shown.iter_lines() if line]

    assert end == {"exit_code": 1}
    assert [line["stream"] for line in lines] == ["stderr"] and "Project changed before this edit." in lines[0]["text"]
