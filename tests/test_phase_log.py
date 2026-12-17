"""The backend's log says where a command's time went, and which requests were slow to answer."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import fcntl
import logging
import os
import re
import sys
from threading import Event, Thread
import time

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
import pytest

from feedbax.desktop import transport as desktop_transport
from feedbax.desktop.control import Endpoint
from feedbax.desktop.transport import DesktopTransport
from feedbax.phases import by_request, waiting
from feedbax.web.operations import CONTROL_ROOT
from scripts.window_reads import slow_read
from tests.support.commands import backend, command
from tests.support.hang import HANG_SECONDS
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

    @app.get(f"{CONTROL_ROOT}/answer")
    async def answer():
        return {}

    @app.get(f"{CONTROL_ROOT}/events")
    async def events():
        async def lines():
            yield "data: 1\n\n"

        return StreamingResponse(lines(), media_type="text/event-stream")

    transport = DesktopTransport(app, Endpoint.create(41236))

    async def unix_socket(scope, receive, send):
        await transport({**scope, "server": None}, receive, send)

    with TestClient(unix_socket, base_url="http://localhost") as client, caplog.at_level(logging.INFO, logger="uvicorn.error"):
        for path in ("answer", "events"):
            assert client.get(f"{CONTROL_ROOT}/{path}").status_code == 200
    logged = [record.getMessage() for record in caplog.records if record.getMessage().startswith("Slow request")]
    assert len(logged) == 1 and logged[0].startswith(f"Slow request GET {CONTROL_ROOT}/answer:"), logged


def test_a_slow_request_says_whether_its_handler_worked_or_waited(monkeypatch, caplog):
    """Caught: the work of a handler's thread, of a thread it started or of the event loop is missing from its CPU;
    another request's is in it; a named wait is lost; or `scripts/window_reads.py` no longer reads the line."""
    monkeypatch.setattr(desktop_transport, "_SLOW_SECONDS", 0.0)
    app, work, held, worked_out = FastAPI(), 0.1, Event(), Event()

    def burn() -> None:
        until = time.thread_time() + work
        while time.thread_time() < until:
            pass

    @app.get("/worked")
    def worked():
        held.wait(HANG_SECONDS)
        burn()
        on_thread = Thread(target=by_request(burn))
        on_thread.start()
        on_thread.join()
        worked_out.set()

    @app.get("/looped")
    async def looped():
        await asyncio.sleep(0)
        burn()

    @app.get("/waited")
    def waited():
        with waiting("a compile"):
            held.set()
            worked_out.wait(HANG_SECONDS)

    class Transport(desktop_transport._Transport):
        async def _route(self, scope, receive, send) -> None:
            await self.app(scope, receive, send)

    with TestClient(Transport(app, None)) as client, caplog.at_level(logging.INFO, logger="uvicorn.error"):
        with ThreadPoolExecutor(2) as pool:
            assert {reply.status_code for reply in pool.map(client.get, ("/worked", "/waited"))} == {200}
        assert client.get("/looped").status_code == 200
    reads = {read.path: read for record in caplog.records if (read := slow_read(record.getMessage(), record.created))}
    assert reads.keys() == {"/worked", "/waited", "/looped"}
    assert reads["/worked"].cpu >= 2 * work - 0.01 and reads["/looped"].cpu >= work - 0.01
    assert reads["/waited"].cpu < work and reads["/waited"].waits["a compile"] >= 2 * work - 0.01
    assert reads["/waited"].verdict == "waited: a compile"
    assert "a compile" not in reads["/worked"].waits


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


@pytest.mark.real_process("A wait for a lock has a length, and the disk is read by the process that counts it.")
def test_a_part_says_what_it_waited_for(tmp_path):
    """Caught: a part that took long without using a processor, whose line does not tell a wait for the Store's lock or
    a read from disk from any other."""
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.phases import Phases

    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    size = 8_000_000
    with open(tmp_path / "data", "wb", buffering=0) as data:
        if sys.platform == "darwin":
            fcntl.fcntl(data, fcntl.F_NOCACHE, 1)  # so that the read below finds nothing in memory
        data.write(os.urandom(size))
    held, waiting = Event(), Event()

    def hold() -> None:
        with store._exclusive_lock():
            held.set()
            assert waiting.wait(HANG_SECONDS)
            time.sleep(0.1)  # real clock: how long the part below waits for the lock

    phases = Phases()
    with ThreadPoolExecutor(1) as pool:
        holding = pool.submit(hold)
        assert held.wait(HANG_SECONDS)
        waiting.set()
        with store._shared_lock():
            phases.mark("lock")
        holding.result()
    with open(tmp_path / "data", "rb", buffering=0) as data:
        if sys.platform == "darwin":
            fcntl.fcntl(data, fcntl.F_NOCACHE, 1)
        data.read()
    phases.mark("disk")
    lock, disk = re.findall(r"(?:lock|disk) [\d.]+ s \([^)]*\)", phases.summary("Work").split(": ", 1)[1])

    def amount(part: str, name: str) -> float:
        return float(re.search(rf"{name} ([\d.]+) ", part)[1])

    assert amount(lock, "waited for the Store") >= 0.05 and amount(disk, "waited for the Store") == 0
    if sys.platform == "darwin":
        assert amount(disk, "read from disk") >= size / 1e6 > amount(lock, "read from disk")
        assert amount(disk, "waited for a core") >= 0
