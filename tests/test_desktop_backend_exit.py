"""A project backend's exit ends that backend alone."""

from collections.abc import Callable
import os
from pathlib import Path
import signal
from tempfile import TemporaryDirectory

import psutil
import pytest

from feedbax.contracts.refusal import Refused
from feedbax.desktop.backends import KEPT_LOGS
from feedbax.desktop.control import call_operation, call_ticket
from feedbax.backends import end_group
from feedbax.desktop.release import addressed_home
from feedbax.desktop.service import service_at
from feedbax.host import HostClient
from tests.support.bytecode_store import share_store
from tests.support.environment_project import environment_project
from tests.support.hang import HANG_SECONDS
from tests.support.home_service import end_service
from tests.support.host import wait_until
from tests.support.process_groups import group_with_an_unreaped_member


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


@pytest.mark.real_process("macOS itself must refuse to signal a group that holds only an exited, unreaped process.")
def test_a_backend_whose_last_child_has_exited_and_is_not_reaped_has_ended():
    """Caught: ending a backend failed on the refusal ([issue:41a717d])."""
    with group_with_an_unreaped_member() as leader:
        end_group(leader)
        assert leader.returncode == -signal.SIGTERM


@pytest.mark.real_process(
    "A Service starts two real project backends, one of them stops, dies or loses its folder, and the"
    " Service starts another for that project's next ticket while the other backend keeps running."
)
@pytest.mark.parametrize("end", [_terminate, _kill, _remove], ids=["clean exit", "dies", "folder removed"])
def test_a_backends_exit_ends_only_that_backend_and_the_next_ticket_starts_another(tmp_path, end, shared_bytecode_store):
    """Caught: a backend's exit stops the Service and every other project's backend, or leaves its project refused
    until the Service restarts."""
    kept_folder = environment_project(tmp_path / "kept")
    ended_repository = tmp_path / "ended"
    ended_folder = environment_project(ended_repository)
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as root:
        home = addressed_home(Path(root))
        paths = share_store(home.paths, shared_bytecode_store)
        service = service_at(home)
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

            assert call_operation(paths.service_socket, "health", timeout=HANG_SECONDS)["pid"] == service.health["pid"]
            assert kept_backend.is_running()
            assert ticket(kept_folder)["origin"] == kept["origin"]
            restore()
            again = ticket(ended_folder)
            assert backend(again["origin"]).pid != ended_backend.pid
            assert backend(kept["origin"]).pid == kept_backend.pid
        finally:
            end_service(paths)
            HostClient(paths.host, interpreter=None).shutdown()


@pytest.mark.real_process(
    "A real backend must fail to start: its environment stops it before it answers, and what it wrote is read from"
    " the log the Service's refusal names."
)
def test_a_backend_that_exits_before_it_answers_is_refused_as_failed_with_its_log(tmp_path, shared_bytecode_store):
    """Caught: a backend that never answered is refused as one that stopped, its refusal names no log or one without
    its traceback, or an environment's logs grow without end."""
    repository = tmp_path / "failing"
    folder = environment_project(repository)
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as root:
        home = addressed_home(Path(root))
        paths = share_store(home.paths, shared_bytecode_store)
        service = service_at(home)
        try:
            def ticket() -> dict:
                return call_ticket(service.control, {"project_folder": str(folder)}, timeout=HANG_SECONDS)

            record = str(paths.control / f"b{ticket()['origin'].rsplit(':', 1)[1]}.json")
            service_process = psutil.Process(service.health["pid"])
            (answered,) = (child for child in service_process.children() if record in child.cmdline())
            answered.terminate()
            wait_until(lambda: answered.pid not in {child.pid for child in service_process.children()})
            (site,) = (repository / ".venv" / "lib").glob("python*/site-packages")
            (site / "stop_backend.pth").write_text("import sys; sys.modules['feedbax.web.app'] = None\n")

            refusals = []
            for _ in range(KEPT_LOGS):
                with pytest.raises(Refused) as refused:
                    ticket()
                (refusal,) = refused.value.refusals
                refusals.append(refusal)
            assert {refusal.code for refusal in refusals} == {"backend_failed"}
            logs = [Path(refusal.log) for refusal in refusals]
            for log in logs:
                text = log.read_text()
                assert "Traceback" in text and "feedbax.web.app" in text
            assert sorted(logs[0].parent.iterdir()) == sorted(logs)
        finally:
            end_service(paths)
            HostClient(paths.host, interpreter=None).shutdown()
