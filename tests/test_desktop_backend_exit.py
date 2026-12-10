"""A project backend's exit ends that backend alone."""

from collections.abc import Callable
import os
from pathlib import Path
import signal
from tempfile import TemporaryDirectory

import psutil
import pytest

from feedbax.desktop.control import call, call_ticket
from feedbax.desktop.release import addressed_home
from feedbax.desktop.service import service_at
from feedbax.host import HostClient
from tests.support.environment_project import environment_project
from tests.support.hang import HANG_SECONDS
from tests.support.host import wait_until


def _terminate(pid: int, _repository: Path) -> Callable[[], None]:
    os.kill(pid, signal.SIGTERM)
    return lambda: None


def _kill(pid: int, _repository: Path) -> Callable[[], None]:
    os.killpg(pid, signal.SIGKILL)
    return lambda: None


def _remove(_pid: int, repository: Path) -> Callable[[], None]:
    """Move the repository away, as removing a worktree does, and return what puts it back."""
    away = repository.with_name(repository.name + "-removed")
    repository.rename(away)
    return lambda: away.rename(repository)


@pytest.mark.real_process(
    "A Service starts two real project backends, one of them stops, dies or loses its folder, and the"
    " Service starts another for that project's next ticket while the other backend keeps running."
)
@pytest.mark.parametrize("end", [_terminate, _kill, _remove], ids=["clean exit", "dies", "folder removed"])
def test_a_backends_exit_ends_only_that_backend_and_the_next_ticket_starts_another(tmp_path, end):
    """Caught: a backend's exit stops the Service and every other project's backend, or leaves its project refused
    until the Service restarts."""
    kept_folder = environment_project(tmp_path / "kept")
    ended_repository = tmp_path / "ended"
    ended_folder = environment_project(ended_repository)
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as root:
        home = addressed_home(Path(root))
        paths = home.paths
        with service_at(home) as service:
            try:
                def ticket(folder: Path) -> dict:
                    return call_ticket(service.control, {"project_folder": str(folder)}, timeout=HANG_SECONDS)

                def backend(origin: str) -> psutil.Process:
                    record = paths.control / f"b{origin.rsplit(':', 1)[1]}.json"
                    (process,) = (
                        child for child in psutil.Process(service.health["pid"]).children()
                        if str(record) in child.cmdline()
                    )
                    return process

                kept, ended = ticket(kept_folder), ticket(ended_folder)
                kept_backend, ended_backend = backend(kept["origin"]), backend(ended["origin"])
                restore = end(ended_backend.pid, ended_repository)
                service_process = psutil.Process(service.health["pid"])
                wait_until(lambda: ended_backend.pid not in {child.pid for child in service_process.children()})

                assert call(paths, "health", timeout=HANG_SECONDS)["pid"] == service.health["pid"]
                assert kept_backend.is_running()
                assert ticket(kept_folder)["origin"] == kept["origin"]
                restore()
                again = ticket(ended_folder)
                assert backend(again["origin"]).pid != ended_backend.pid
                assert backend(kept["origin"]).pid == kept_backend.pid
            finally:
                HostClient(paths.host, interpreter=None).shutdown()
