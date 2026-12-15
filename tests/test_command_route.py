"""A client's command line runs in the backend through the command route."""

import json
import logging
import re

import pytest
from fastapi.testclient import TestClient

from feedbax.bin.client import COMMAND_ROUTE
from feedbax.bin.command_route import register_command_route
from feedbax.host import HostClient
from feedbax.web.app import create_app
from tests.support.refusals import written_refusals
from tests.support.text_project_plan_cli import write_walkthrough


@pytest.fixture
def route(tmp_path):
    app = create_app(projects_dir=tmp_path, automatic_run="off", host=HostClient(tmp_path / "host", interpreter=None))
    register_command_route(app)
    with TestClient(app) as client:

        def run(*argv: str, cwd=tmp_path) -> tuple[str, str, dict]:
            with client.stream("POST", COMMAND_ROUTE, json={"argv": list(argv), "cwd": str(cwd)}) as shown:
                assert shown.status_code == 200
                *lines, end = [json.loads(line) for line in shown.iter_lines() if line]
            text = {stream: "".join(line["text"] for line in lines if line["stream"] == stream) for stream in ("stdout", "stderr")}
            return text["stdout"], text["stderr"], end

        yield run


def test_the_route_runs_argv_from_the_clients_directory_and_streams_its_lines_and_code(tmp_path, route):
    """Caught: paths resolved against the backend's directory, or lines, their stream or the exit code lost on the way
    back."""
    root = tmp_path / "saved"
    write_walkthrough(root)
    stdout, stderr, end = route("status", "steps", cwd=root)
    assert end == {"exit_code": 0}
    assert stdout.splitlines()[0].split("\t") == ["ADDRESS", "ROW", "STATE", "REASON"]
    assert "Only results in the Store are shown" in stderr

    _, stderr, end = route("nothing", ".", "--json", cwd=root)
    assert end == {"exit_code": 2} and [refusal.code for refusal in written_refusals(stderr)] == ["unknown_command"]


def test_a_refused_command_writes_its_record_with_json_and_its_text_without(tmp_path, route):
    """Caught: a refusal that reaches the client as a defect, without its code and place for a program to read, or as
    a record where a person reads text; for a code of the command's own and for a family not yet converted."""
    stdout, stderr, end = route("run", ".", "train", "--note", "alone", "--json")
    (refusal,) = written_refusals(stderr)
    assert (stdout, end, refusal.code, refusal.at.path) == ("", {"exit_code": 2}, "note_without_set", "--note")
    _, text, end = route("run", ".", "train", "--note", "alone")
    assert end == {"exit_code": 2} and text == f"feedbax run: {refusal.line()}\n"

    absent = tmp_path / "absent"
    _, stderr, end = route("status", str(absent), "--json")
    (refusal,) = written_refusals(stderr)
    assert (end, refusal.code, refusal.at.file) == ({"exit_code": 2}, "invalid_project_input", str(absent))
    _, text, end = route("status", str(absent))
    assert end == {"exit_code": 2} and text == f"feedbax status: {refusal.line()}\n"


def test_a_command_that_raises_is_a_defect_whose_ref_the_log_has(tmp_path, route, monkeypatch, caplog):
    """Caught: a defect in the backend that ends the reply with no exit code, shows the exception's own text as if it
    were the user's mistake, ignores ``--json``, or leaves the client a ref the log does not have."""
    from feedbax.bin import command_route

    def raises(*_args, **_kwargs):
        raise RuntimeError("an internal sentence")

    monkeypatch.setattr(command_route, "run_project_command", raises)
    with caplog.at_level(logging.ERROR):
        _, stderr, end = route("result", "stop-keeping", "--json")
        _, text, plain_end = route("result", "stop-keeping")
    assert end == plain_end == {"exit_code": 1}
    ref = json.loads(stderr)["defect"]
    assert stderr == json.dumps({"defect": ref}) + "\n"
    shown = re.fullmatch(r"feedbax result: .* ([0-9a-f]{8})\.\n", text)
    assert shown is not None and "an internal sentence" not in text
    for logged in (ref, shown[1]):
        assert any(logged in record.getMessage() and record.exc_info is not None for record in caplog.records)
