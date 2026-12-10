"""What Studio makes its user wait, on the 40-step project with saved results and on a cold open.

A request's time is the best process CPU time of 5, so the load of a round does not move it. The first structure
reply of a new process is the best of 3 processes. A cold open is spread over several processes, so it is wall time.
rlrmp3's `tests/test_budgets.py` holds the budgets of a project's first plan read and Task view;
`tests/test_studio_costs.py` counts the same requests' work in every run.
"""

import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

from fastapi.testclient import TestClient
import pytest

from feedbax.desktop.release import AppPaths, addressed_home
from feedbax.desktop.service import service_at
from feedbax.host import HostClient
from feedbax.home import WEB_DATA_VARIABLE
from feedbax.web.app import create_app
from tests.support.checked_runs import whole_train_runs
from tests.support.environment_project import environment_project
from tests.support.hang import HANG_SECONDS
from tests.support.populated_project import LARGE, NAME, saved_project

# Floors measured in the timed group alone on ed8af630f, 10 December 2026, best of three sessions.
REPEATED_PLAN_SECONDS = 0.3  # floor 0.010 s
REPORT_FILE_SECONDS = 0.3  # floor 0.005 s (report.html), 0.006 s (plotly.min.js)
FIRST_STRUCTURE_SECONDS = 0.3  # floor 0.006 s
COLD_TICKET_SECONDS = 3.5  # floor 2.12 s

REPEATS = 5
FIRST_READS = 3


def _best(read) -> float:
    times = []
    for _ in range(REPEATS):
        start = process_time()
        read()
        times.append(process_time() - start)
    return min(times)


def _served(response):
    assert response.status_code == 200, response.text
    return response


@pytest.mark.timed("A repeated plan read and a Report's files are read within real processor time.")
def test_a_repeated_plan_and_a_report_file_are_read_within_budget(tmp_path, monkeypatch):
    """Caught: an open project's map, or an open Report, takes seconds to answer."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(tmp_path / "host"))
    monkeypatch.setenv(WEB_DATA_VARIABLE, str(tmp_path / "home"))
    projects = tmp_path / "projects"
    saved_project(LARGE, projects / NAME)
    with TestClient(create_app(projects_dir=projects, automatic_run="off")) as client:
        revision = client.get(f"/api/projects/{NAME}").json()["revision"]

        def plan():
            return whole_train_runs(client, NAME, revision)

        rows = plan()["window_map"]["rows"]
        report = next(row["light"]["result"]["products"]["report"] for row in rows if row["key"]["step"] == "report-0")
        times = {
            "plan": (_best(plan), REPEATED_PLAN_SECONDS),
            **{file: (_best(lambda: _served(client.get(report.replace("report.html", file)))), REPORT_FILE_SECONDS)
               for file in ("report.html", "plotly.min.js")},
        }
    assert all(time <= budget for time, budget in times.values()), times


_FIRST_STRUCTURE = """
import sys
from pathlib import Path
from time import process_time
from fastapi.testclient import TestClient
from feedbax.web.app import create_app
projects, name = Path(sys.argv[1]), sys.argv[2]
with TestClient(create_app(projects_dir=projects, automatic_run="off")) as client:
    revision = client.get(f"/api/projects/{name}").json()["revision"]
    start = process_time()
    response = client.get(f"/api/projects/{name}/plan-structure", params={"revision": revision})
    seconds = process_time() - start
assert response.status_code == 200, response.text
print(seconds)
"""


@pytest.mark.timed("The first structure reply of a new process compiles in real processor time.")
def test_a_new_backend_gives_the_plan_structure_within_budget(tmp_path):
    """Caught: a project opened on a new backend waits longer before its map and runs are drawn."""
    projects = tmp_path / "projects"
    saved_project(LARGE, projects / NAME)
    env = os.environ | {"FEEDBAX_HOST_ROOT": str(tmp_path / "host"), "FEEDBAX_WEB_DATA": str(tmp_path / "home")}
    times = [
        float(subprocess.run(
            [sys.executable, "-B", "-c", _FIRST_STRUCTURE, str(projects), NAME],
            env=env, check=True, capture_output=True, text=True, timeout=HANG_SECONDS,
        ).stdout.splitlines()[-1])
        for _ in range(FIRST_READS)
    ]
    assert min(times) <= FIRST_STRUCTURE_SECONDS, times


def _ticket(control: Path, folder: Path) -> tuple[float, dict]:
    """The seconds until the Service gives the folder's ticket, and the last state it replied."""
    connection = http.client.HTTPConnection("localhost", timeout=HANG_SECONDS)
    connection.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.sock.settimeout(HANG_SECONDS)
    connection.sock.connect(str(control))
    start = perf_counter()
    connection.request(
        "POST", "/_desktop/ticket", json.dumps({"project_folder": str(folder)}), {"Content-Type": "application/json"},
    )
    states = connection.getresponse().read().splitlines()
    elapsed = perf_counter() - start
    connection.close()
    return elapsed, json.loads(states[-1])


@pytest.mark.timed("A real Service starts a real backend in a project's own environment, in real time.")
def test_a_cold_backend_gives_its_window_a_ticket_within_budget(tmp_path):
    """Caught: a project's window waits seconds longer for a backend that is not running."""
    folder = environment_project(tmp_path / "repository")
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as workspace:
        root = Path(workspace).resolve()
        log = AppPaths.resolve(instance_root=root).logs / "service.log"
        try:
            # The first open makes the environment and starts the Host, which the second finds as they are.
            for _ in range(2):
                with service_at(addressed_home(root)) as service:
                    elapsed, ready = _ticket(service.control, folder)
                    assert "ticket" in ready, (ready, log.read_text())
        finally:
            HostClient(AppPaths.resolve(instance_root=root).host, interpreter=None).shutdown()
    assert elapsed <= COLD_TICKET_SECONDS, elapsed  # real clock: the budget for a cold open
