"""Commands at a home other than the installed one share one Service: concurrent starters wait for the one that
starts, and the Service serves them after its starter has exited."""

import fcntl
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import pytest

from feedbax.desktop.release import AppPaths
from tests.support.hang import HANG_SECONDS
from tests.support.host import wait_until

_CLIENT = """
import sys
from pathlib import Path
from feedbax.desktop.control import call_control, held_ticket
from feedbax.desktop.release import addressed_home
from feedbax.desktop.service import service_at

with service_at(addressed_home(Path(sys.argv[1]))) as service, held_ticket(
    service.control, {"activity": True}, client="probe", timeout=None,
):
    print(service.health["pid"], flush=True)
    for _ in sys.stdin:
        print(call_control(service.control, "health")["pid"], flush=True)
"""


def _free(lock: Path) -> bool:
    descriptor = os.open(lock, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(descriptor)


@pytest.mark.real_process(
    "Three real processes must contend for a real Service's owner.lock, and that Service must keep serving after the "
    "process that started it exits."
)
def test_concurrent_starters_share_one_service_that_outlives_its_starter():
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as root:
        paths = AppPaths.resolve(instance_root=Path(root).resolve())
        clients = [
            subprocess.Popen(
                [sys.executable, "-c", _CLIENT, root], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True,
            )
            for _ in range(3)
        ]
        try:
            served = {client.stdout.readline().strip() for client in clients}
            assert len(served) == 1 and served != {""}, [client.stderr.read() for client in clients if client.poll()]
            (service,) = served
            starter = subprocess.run(
                ["ps", "-o", "ppid=", "-p", service], capture_output=True, text=True, check=True,
            ).stdout.strip()
            assert (paths.logs / "service.log").read_text().count("Application startup complete") == 1
            ordered = sorted(clients, key=lambda client: str(client.pid) != starter)
            assert str(ordered[0].pid) == starter, "the Service was started by one of the commands"
            while ordered:
                ordered.pop(0).communicate(timeout=HANG_SECONDS)
                for client in ordered:
                    client.stdin.write("\n")
                    client.stdin.flush()
                    assert client.stdout.readline().strip() == service
            wait_until(lambda: _free(paths.control / "owner.lock"))
        finally:
            for client in clients:
                if client.poll() is None:
                    client.kill()
                    client.wait(HANG_SECONDS)
