"""Commands at a home other than the installed one share one Service, which outlives them: concurrent starters wait
for the one that starts, and the Service ends once nothing uses it or once the Feedbax source it loaded has changed."""

from collections.abc import Iterator
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import psutil
import pytest

from feedbax.desktop.backends import BackendRecord
from feedbax.desktop.control import call_operation, call_ticket
from feedbax.desktop.release import AppPaths, addressed_home
from feedbax.help import PENDING_FILE, PENDING_VARIABLE, save_pending_help
from feedbax.host import HostClient, require_matching_host
from feedbax.host.python import same_python_argv
from feedbax.host.source import host_source
from tests.support.bytecode_store import share_store
from tests.support.environment_project import environment_project
from tests.support.hang import HANG_SECONDS
from tests.support.home_service import end_service
from tests.support.host import wait_until
from tests.support.managed_train_fixture import managed_train_project
from tests.support.saved_project import save_project

_PROBE = """
import sys
from pathlib import Path
from feedbax.desktop.release import addressed_home
from feedbax.desktop.service import service_at

print(service_at(addressed_home(Path(sys.argv[1]))).health["pid"], flush=True)
"""

_SERVICE = """
import runpy
import sys
from pathlib import Path
from feedbax.desktop.backends import Backends
from feedbax.host import source

period, package = sys.argv.pop(1), sys.argv.pop(1)
if period:
    Backends.__init__.__kwdefaults__["idle_seconds"] = float(period)
if package:
    loaded = source.host_source(Path(package))
    Backends.outdated = lambda self: source.host_source(Path(package)) != loaded
runpy.run_module("feedbax.desktop", run_name="__main__", alter_sys=True)
"""


@contextmanager
def _home() -> Iterator[AppPaths]:
    """A private home, short enough for its sockets, whose Service and Host end with the block."""
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as root:
        paths = addressed_home(Path(root)).paths
        try:
            yield paths
        finally:
            end_service(paths)
            HostClient(paths.host, interpreter=None).shutdown()


def _starts(paths: AppPaths) -> int:
    """How many Services have started at the home."""
    return (paths.logs / "service.log").read_text().count("Application startup complete")


def _probe(paths: AppPaths) -> subprocess.Popen:
    """A process that reaches the home's Service, starting one if none runs, and prints its pid."""
    return subprocess.Popen(
        [sys.executable, "-c", _PROBE, str(paths.instance_root)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True,
    )


def _served(probe: subprocess.Popen) -> int:
    out, err = probe.communicate(timeout=HANG_SECONDS)
    assert probe.returncode == 0, err
    return int(out)


def _project(folder: Path) -> Path:
    save_project(folder, managed_train_project(), name="managed")
    return folder / "managed.feedbax"


def _command(paths: AppPaths, declaration: Path) -> None:
    """Run ``feedbax status`` on the project at ``declaration`` at the home, in a process of its own."""
    subprocess.run(
        [sys.executable, "-m", "feedbax.cli", "status", str(declaration), "--home", str(paths.instance_root)],
        check=True, capture_output=True, timeout=HANG_SECONDS,
    )


def _service(paths: AppPaths, *, period: float | None = None, package: Path | None = None) -> subprocess.Popen:
    """The home's Service started directly, with its idle period ``period`` and reading the Feedbax source it compares
    with the one it loaded from ``package``, once it answers."""
    paths.logs.mkdir(parents=True, exist_ok=True)
    with (paths.logs / "service.log").open("ab") as log:
        service = subprocess.Popen(
            same_python_argv(
                "-c", _SERVICE, "" if period is None else str(period), "" if package is None else str(package),
                "--home", str(paths.instance_root), "serve",
            ),
            stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
        )
    wait_until(lambda: _starts(paths) if (paths.logs / "service.log").exists() else 0)
    return service


@pytest.mark.real_process(
    "Real processes started together must contend for a real Service's owner.lock and all reach the one that starts."
)
@pytest.mark.parametrize("together", [1, 3, 8])
def test_commands_started_together_start_one_service(together):
    """Caught: concurrent commands at a home with no Service each start one, or fail having lost ``owner.lock``."""
    with _home() as paths:
        probes = [_probe(paths) for _ in range(together)]
        assert len({_served(probe) for probe in probes}) == 1
        assert _starts(paths) == 1


@pytest.mark.real_process(
    "Twenty real `feedbax` processes must each exit while the Service the first of them started keeps serving the rest."
)
def test_commands_in_sequence_start_one_service_that_outlives_them(tmp_path):
    """Caught: each command at a home other than the installed one starts its own Service, or ends the one it
    started."""
    declaration = _project(tmp_path / "project")
    with _home() as paths:
        for _ in range(20):
            _command(paths, declaration)
        assert _starts(paths) == 1


@pytest.mark.real_process(
    "A real Service must end with its rules process, in real time, once nothing has used it for its idle period, and "
    "leave its home's Host running."
)
def test_a_service_nothing_uses_ends_and_its_host_does_not(tmp_path):
    """Caught: a Service at another home never ends, ends while it is still used, or takes its Host with it."""
    period = 3.0
    declaration = _project(tmp_path / "project")
    with _home() as paths:
        host = HostClient(paths.host, interpreter=Path(sys.executable))
        require_matching_host(host, host_source())
        started = _service(paths, period=period)
        processes = [psutil.Process(started.pid), *psutil.Process(started.pid).children(recursive=True)]
        _command(paths, declaration)
        used = time.monotonic()
        assert _starts(paths) == 1
        _, alive = psutil.wait_procs(processes, timeout=3 * period + 1)
        assert not alive, alive
        assert time.monotonic() - used >= period  # real clock: it waited out the idle period after its last use
        assert host.ping()["pid"]
        started.wait(HANG_SECONDS)


@pytest.mark.real_process(
    "A real Service must compare the Feedbax source on disk with the source it loaded when a real process asks it for "
    "a ticket, and end so that the asker starts another."
)
def test_a_command_after_the_feedbax_source_changes_is_answered_by_another_service(tmp_path):
    """Caught: a Service that outlives its commands answers a command with the code from before an edit."""
    declaration = _project(tmp_path / "project")
    package = tmp_path / "feedbax"
    package.mkdir()
    (package / "module.py").write_text("A = 1\n")
    with _home() as paths:
        loaded = _service(paths, package=package)
        _command(paths, declaration)
        assert _starts(paths) == 1
        (package / "module.py").write_text("A = 2\n")
        _command(paths, declaration)
        loaded.wait(HANG_SECONDS)
        assert _starts(paths) == 2


def _backends(paths: AppPaths) -> dict[Path, BackendRecord]:
    """The records of the Service's backends, once every direct child of the Service is a backend or the home's Host:
    a Service that builds no application starts no rules process."""
    service = psutil.Process(call_operation(paths.service_socket, "health", timeout=HANG_SECONDS)["pid"])
    children = [child.cmdline() for child in service.children()]
    records = [Path(line[line.index("--desktop-record") + 1]) for line in children if "--desktop-record" in line]
    hosts = [line for line in children if "feedbax.host" in line]
    assert len(records) + len(hosts) == len(children), children
    return {record: BackendRecord.read(record) for record in records}


@pytest.mark.real_process(
    "A real Service must start a real backend for each environment a real command's project uses, and start no rules"
    " process or application of its own."
)
def test_the_service_starts_only_the_backend_a_project_needs_and_the_home_backend_serves_the_rest(tmp_path, shared_bytecode_store):
    """Caught: the Service still builds Studio's application or its rules process, a command for an environment project
    also starts the home backend, or the Start window or a project with no environment is served by another process
    than the home backend.

    Measured floor, not a budget: the command for the project with no environment starts the home backend and the Host,
    4.8 s wall and 7.0 processor s at a private home on this Mac (E2c2, [issue:c670e5f]), which is PE's stated cost of
    the first window after the home backend has ended."""
    used = environment_project(tmp_path / "repository")
    declaration = _project(tmp_path / "project")
    with _home() as paths:
        share_store(paths, shared_bytecode_store)
        _command(paths, used)
        (environment,) = _backends(paths).values()
        assert [folder.path for folder in environment.folders] == [used]
        _command(paths, declaration)
        (home,) = (record for record in _backends(paths).values() if record != environment)
        assert [folder.path for folder in home.folders] == [declaration.parent]
        start = call_ticket(paths.service_socket, {}, timeout=HANG_SECONDS)
        assert start["origin"] == f"http://127.0.0.1:{home.port}"


@pytest.mark.real_process(
    "A real Service must route a command that names no project to its home backend, and one that needs a project must "
    "be refused before any backend starts."
)
def test_help_apply_runs_in_the_home_backend_with_no_project_open(tmp_path):
    """Caught: `help apply` that needs a project, opens one or prepares an environment to write its checkouts; or `help
    missing` that answers for the home's packages outside a project."""
    package = tmp_path / "checkout" / "pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    with _home() as paths:
        pending = paths.state / PENDING_FILE
        pending.parent.mkdir(parents=True, exist_ok=True)
        save_pending_help(pending, "pkg.Gain", "Scales its input.")

        def run(*argv: str) -> subprocess.CompletedProcess:
            return subprocess.run(
                [sys.executable, "-m", "feedbax.cli", "help", *argv, "--home", str(paths.instance_root)],
                cwd=tmp_path, env=os.environ | {PENDING_VARIABLE: str(pending)}, capture_output=True, text=True,
                timeout=HANG_SECONDS,
            )

        missing = run("missing")
        assert missing.returncode == 2 and missing.stdout == "", missing.stderr
        assert not list(paths.control.glob("b*.json"))

        applied = run("apply", "checkout")
        assert (applied.returncode, applied.stdout) == (0, f"{package / 'help.json'}\n"), applied.stderr
        assert json.loads((package / "help.json").read_text()) == {"pkg.Gain": {"help": "Scales its input."}}
        assert not pending.exists()
        assert "preparing" not in applied.stderr
        (backend,) = paths.control.glob("b*.json")
        assert BackendRecord.read(backend).folders == ()
