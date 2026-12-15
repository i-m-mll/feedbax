"""What a cold open makes Studio's user wait: a real Service starting a real backend in a project's own environment.

A cold open is spread over several processes and can gain a wait, so it is wall time. The work of Studio's requests,
which take milliseconds, is held by the count tests in `tests/test_studio_costs.py`; rlrmp3's `tests/test_budgets.py`
holds the budgets of a project's first plan read and Task view.
"""

import http.client
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from time import perf_counter

import pytest

from feedbax.desktop.release import AppPaths, addressed_home
from feedbax.desktop.service import service_at
from feedbax.host import HostClient
from tests.support.environment_project import environment_project
from tests.support.hang import HANG_SECONDS
from tests.support.home_service import end_service

COLD_TICKET_SECONDS = 3.0  # set by the owner on a median of 2.74 s: ten runs at a load of 6 to 9, on 5d9e4a138c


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
            # The first open makes the environment and starts the Host, which the second finds as they are; each
            # Service is ended, so that the second's backend is cold.
            for _ in range(2):
                elapsed, ready = _ticket(service_at(addressed_home(root)).control, folder)
                end_service(AppPaths.resolve(instance_root=root))
                assert "ticket" in ready, (ready, log.read_text())
        finally:
            end_service(AppPaths.resolve(instance_root=root))
            HostClient(AppPaths.resolve(instance_root=root).host, interpreter=None).shutdown()
    assert elapsed <= COLD_TICKET_SECONDS, elapsed  # real clock: the budget for a cold open
