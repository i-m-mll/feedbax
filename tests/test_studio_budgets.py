"""What a cold open makes Studio's user wait: a real Service starting a real backend in a project's own environment.

A cold open is judged by the instructions its processes retire, which another program's load does not change. Its idle
seconds and wall time do vary with that load, so they are printed and not judged. The work of Studio's requests,
which take milliseconds, is held by the count tests in `tests/test_studio_costs.py`; rlrmp3's `tests/test_budgets.py`
holds the budgets of a project's first plan read and Task view.
"""

from contextlib import suppress
import http.client
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

import psutil
import pytest

from feedbax.desktop.control import call_operation
from feedbax.desktop.release import AppPaths, addressed_home
from feedbax.desktop.service import service_at
from feedbax.host import HostClient
from tests.support.environment_project import environment_project
from tests.support.hang import HANG_SECONDS
from tests.support.home_service import end_service
from tests.support.spent import Spending, Spent

COLD_TICKET_INSTRUCTIONS = 31.2  # billions: the floor, 30.48, and three standard deviations of 80 runs, 0.26, on c7558ebd3f


def _backend(service: int) -> list[int]:
    """The parent and the worker of the one backend that the process ``service`` runs."""
    found = []
    for process in psutil.Process(service).children(recursive=True):
        with suppress(psutil.NoSuchProcess):  # one that has just ended
            command = process.cmdline()
            if "-m" in command and command[command.index("-m") + 1] in ("feedbax.desktop.serve", "feedbax.web.serve"):
                found.append(process.pid)
    assert len(found) == 2, found
    return found


def _ticket(control: Path, folder: Path) -> tuple[Spent, dict]:
    """What the folder's ticket cost the Service and the parent and worker of the backend it started, from the request
    to the answer, and the last state the Service replied. The rules process runs beside them, and no ticket waits for it."""
    service = call_operation(control, "health", timeout=HANG_SECONDS)["pid"]
    connection = http.client.HTTPConnection("localhost", timeout=HANG_SECONDS)
    connection.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.sock.settimeout(HANG_SECONDS)
    connection.sock.connect(str(control))
    spending = Spending(service)
    connection.request(
        "POST", "/_desktop/ticket", json.dumps({"project_folder": str(folder)}), {"Content-Type": "application/json"},
    )
    states = connection.getresponse().read().splitlines()
    spent = spending.stop(lambda: _backend(service))
    connection.close()
    return spent, json.loads(states[-1])


@pytest.mark.timed("A real Service starts a real backend in a project's own environment, in real time.")
@pytest.mark.skipif(sys.platform != "darwin", reason="macOS alone counts instructions")
def test_a_cold_backend_gives_its_window_a_ticket_within_budget(tmp_path):
    """Caught: a project's window waits longer for a backend that is not running, because its start does more work."""
    folder = environment_project(tmp_path / "repository")
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as workspace:
        root = Path(workspace).resolve()
        log = AppPaths.resolve(instance_root=root).logs / "service.log"
        try:
            # The first open makes the environment and starts the Host, which the second finds as they are; each
            # Service is ended, so that the second's backend is cold.
            for _ in range(2):
                spent, ready = _ticket(service_at(addressed_home(root)).control, folder)
                end_service(AppPaths.resolve(instance_root=root))
                assert "ticket" in ready, (ready, log.read_text())
        finally:
            end_service(AppPaths.resolve(instance_root=root))
            HostClient(AppPaths.resolve(instance_root=root).host, interpreter=None).shutdown()
    print(f"A cold ticket: {spent}")
    assert spent.instructions <= COLD_TICKET_INSTRUCTIONS, str(spent)
