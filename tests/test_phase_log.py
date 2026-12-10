"""The backend's log says where a command's time went, and which requests were slow to answer."""

import logging
import re

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from feedbax.desktop import transport as desktop_transport
from feedbax.desktop.control import CONTROL_ROUTE, Endpoint
from feedbax.desktop.transport import DesktopTransport
from tests.support.commands import backend, command
from tests.support.text_project_plan_cli import write_walkthrough


def _parts(line: str) -> list[str]:
    """The names of the parts a phase line lists, without their counts and times."""
    return re.findall(r"(?:^|, )([a-z ]+?)(?: \([^)]*\))? [\d.]+ s \(CPU", line.split(": ", 1)[1])


def test_a_command_logs_one_line_of_its_phases_in_order(tmp_path, caplog):
    """Caught: a command that logs nothing when it ends, or a line that leaves out where a Run waited."""
    root = tmp_path / "saved"
    write_walkthrough(root)
    with backend(tmp_path) as state, caplog.at_level(logging.INFO, logger="uvicorn.error"):
        code, _, _ = command(state, "run", ".", "analyze", cwd=root)
    assert code == 2, "the backend has no Host, so admission fails"
    lines = [record.getMessage() for record in caplog.records if record.getMessage().startswith("Command run")]
    assert len(lines) == 1, lines
    assert _parts(lines[0]) == ["open", "compile", "results host", "results store", "selection", "answer"], lines[0]


def test_a_slow_answer_is_logged_and_an_event_stream_is_not(monkeypatch, caplog):
    """Caught: a request that took long to answer leaves no line, or every open event stream logs one as it closes."""
    monkeypatch.setattr(desktop_transport, "_SLOW_SECONDS", -1.0)
    app = FastAPI()

    @app.get(f"{CONTROL_ROUTE}/answer")
    async def answer():
        return {}

    @app.get(f"{CONTROL_ROUTE}/events")
    async def events():
        async def lines():
            yield "data: 1\n\n"

        return StreamingResponse(lines(), media_type="text/event-stream")

    transport = DesktopTransport(app, Endpoint.create(41236))

    async def unix_socket(scope, receive, send):
        await transport({**scope, "server": None}, receive, send)

    with TestClient(unix_socket, base_url="http://localhost") as client, caplog.at_level(logging.INFO, logger="uvicorn.error"):
        for path in ("answer", "events"):
            assert client.get(f"{CONTROL_ROUTE}/{path}").status_code == 200
    logged = [record.getMessage() for record in caplog.records if record.getMessage().startswith("Slow request")]
    assert len(logged) == 1 and logged[0].startswith(f"Slow request GET {CONTROL_ROUTE}/answer:"), logged


def test_the_results_store_part_of_a_cold_run_says_where_its_cpu_went(tmp_path, monkeypatch, inline_host, caplog):
    """Caught: a `results store` part that gives one number, so a slow Store read cannot be told apart into standings
    by kind, validity, the objects and bytes read and receipts read that no asked row shows; or attributed times that
    count nested work twice and add up to more than the part took."""
    from feedbax import result_accounts
    from tests.support.trained_pairs import NAME, trained_pairs

    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    trained_pairs(tmp_path, inline_host, pairs=2, history=True)
    result_accounts._store_accounts.cache_clear()
    with backend(tmp_path, host=inline_host) as state, caplog.at_level(logging.INFO, logger="uvicorn.error"):
        code, out, _ = command(state, "run", ".", cwd=tmp_path / NAME)
    assert code == 0, out
    (line,) = [record.getMessage() for record in caplog.records if record.getMessage().startswith("Command run")]
    (detail, cpu) = re.findall(r"results store \(([^)]*)\) [\d.]+ s \(CPU ([\d.]+) s", line)[0]
    attributed = dict(re.findall(r"(standing \w+|validity) \d+ ([\d.]+) s", detail))
    amounts = {name: int(amount) for amount, name in re.findall(r"(\d+) (objects|bytes|other receipts)", detail)}
    assert attributed.keys() == {"standing train", "standing evaluate", "validity"}, line
    assert amounts.keys() == {"objects", "bytes", "other receipts"} and amounts["objects"] and amounts["bytes"], line
    assert sum(map(float, attributed.values())) <= float(cpu) + 0.005, line
