"""A Studio browser test's Service at the test's own home, and the backends it starts.

``python -m <entry> service --home H [--frontend F] [--backend-python P] --jax-cache C --ready-fd D`` claims the new home ``H``, seeds its
JAX cache from ``C`` and serves the Service there, as the native client starts the installed one, with ``entry`` as the
module each backend runs, and ``P``, by default this interpreter, as what runs it. It writes the Service's control socket to ``D`` once the Service answers. Once the Service
ends it ends the home's Host and the Host's workers, adds the home's new JAX cache entries to ``C`` and removes ``H``.
It ends when the test runner named by ``FEEDBAX_OWNER_PID`` exits.

Run with anything else, ``entry`` is a backend that Service started, serving ``<entry>:desktop_app``. The backends put
the test plugins on their path, which their isolated interpreters do not read from ``PYTHONPATH``.
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from threading import Thread
from typing import TYPE_CHECKING

from feedbax.desktop.release import AppPaths
from tests.support.browser_seed_actions import NonSeed

if TYPE_CHECKING:
    from feedbax.desktop.transport import DesktopTransport
    from feedbax.web.services.remote_runs import RemoteRunsOwner

ENTRY = "web.e2e.studio.fixtures.studio_service"
PLUGINS = Path(__file__).resolve().parents[4] / "tests" / "support" / "plugins"


def with_test_plugins() -> None:
    """Install the test plugins in this backend, as ``PYTHONPATH`` installs them in every other test process."""
    if str(PLUGINS) not in sys.path:
        sys.path.insert(0, str(PLUGINS))


def desktop_app(*, remote_runs: RemoteRunsOwner | None = None) -> DesktopTransport:
    """The backend's Studio, with the test plugins installed, and the remote runs a stand-in gives."""
    with_test_plugins()
    from feedbax.desktop.serve import desktop_app

    return desktop_app(remote_runs=remote_runs)


def _seed_jax_cache(shared: Path, host_root: Path) -> None:
    host_root.mkdir(mode=0o700, parents=True)
    subprocess.run(["cp", "-cR", f"{shared}/", str(host_root / "jax")], check=True)
    (host_root / "jax").chmod(0o700)


def _publish_jax_cache(host_root: Path, shared: Path) -> None:
    """Link this home's JAX cache entries, which JAX names by content and Feedbax writes whole, into the shared cache."""
    for entry in (host_root / "jax").glob("*-cache"):
        with suppress(FileExistsError):
            os.link(entry, shared / entry.name)


def _stop_host_workers(host_root: Path) -> None:
    """Stop the workers a stopped Host leaves running, which may still write to the home."""
    found = subprocess.run(["pgrep", "-f", str(host_root / "workers")], capture_output=True, text=True)
    pids = [int(pid) for pid in found.stdout.split()]
    for pid in pids:
        with suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    deadline = time.monotonic() + 5
    while any(_exists(pid) for pid in pids):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Studio workers did not exit in {host_root}")
        time.sleep(0.05)


def _exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@contextmanager
def claimed_home(home: Path, *, jax_cache: Path | None, remove: bool) -> Iterator[AppPaths]:
    """Hold ``home``, new when ``remove``, for one test's Studio, with its Host's JAX cache seeded from ``jax_cache``.
    On leaving, end the home's Service, Host and Host workers, add the new JAX cache entries to ``jax_cache`` and,
    when ``remove``, remove the home."""
    from feedbax.host import HostClient
    from tests.support.home_service import end_service

    paths = AppPaths.resolve(instance_root=home)
    if paths.host.resolve() != paths.host:
        raise ValueError(f"Studio test host must be contained in {home}")
    home.mkdir(mode=0o700, parents=True, exist_ok=not remove)
    with (home / ".studio-test.lock").open("a+b") as lease:
        try:
            fcntl.lockf(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in {errno.EACCES, errno.EAGAIN}:
                raise RuntimeError(f"Another Studio test owns {home}") from error
            raise
        if jax_cache is not None:
            _seed_jax_cache(jax_cache, paths.host)
        try:
            yield paths
        finally:
            end_service(paths)
            if paths.host.exists():
                HostClient(paths.host, interpreter=None).shutdown("force")
            _stop_host_workers(paths.host)
            if jax_cache is not None and (paths.host / "jax").is_dir():
                _publish_jax_cache(paths.host, jax_cache)
    if remove:
        shutil.rmtree(home)


def _service(entry: str, arguments: list[str]) -> None:
    from feedbax.desktop.__main__ import main
    from feedbax.host.io import OWNER_ENV
    from feedbax.host.platform import end_with

    parser = argparse.ArgumentParser(prog=f"{entry} service")
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--frontend", type=Path, help="the built Studio to serve; none when Vite serves it")
    parser.add_argument("--backend-python", help="the interpreter of the backends and the Host")
    parser.add_argument("--jax-cache", type=Path, required=True)
    parser.add_argument("--ready-fd", type=int, required=True, help="where to write the control socket once ready")
    args = parser.parse_args(arguments)

    def stop(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    # The Service handles SIGTERM itself while it serves; before and after, it ends this process through the cleanup.
    signal.signal(signal.SIGTERM, stop)
    end_with(int(os.environ[OWNER_ENV]))
    home = args.home.resolve()
    with claimed_home(home, jax_cache=args.jax_cache, remove=True) as paths:
        # The Service is handed its lock, as launchd hands it, so that the readiness wait reads it as starting.
        paths.control.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock = os.open(paths.control / "owner.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Thread(target=_report_ready, args=(paths, args.ready_fd), name="studio-test-ready", daemon=True).start()
        service = ["--home", str(home), "serve", "--owner-fd", str(lock)]
        if args.frontend is not None:
            service += ["--frontend", str(args.frontend)]
        if args.backend_python is not None:
            # The Service outside a release starts its backends and its Host with its own interpreter.
            sys.executable = args.backend_python
        main(service, backend_entry=entry)


def _report_ready(paths: AppPaths, descriptor: int) -> None:
    """Write ``{"control": <socket>}`` to ``descriptor`` once the Service at ``paths`` answers as ready, then close it;
    close it with nothing written if the Service ends first."""
    from feedbax.desktop.service import service_kind
    from feedbax.process_state import Ready, reach

    with os.fdopen(descriptor, "w") as ready:
        if isinstance(reach(service_kind(paths), start=None), Ready):
            ready.write(json.dumps({"control": str(paths.service_socket)}))


def run(entry: str) -> None:
    """The command line of the backend module ``entry``: its test's Service with ``service``, else the backend."""
    arguments = sys.argv[1:]
    if arguments[:1] == ["service"]:
        _service(entry, arguments[1:])
        return
    from feedbax.desktop.serve import main

    main(arguments, app=f"{entry}:desktop_app")


ACTIONS = {"service": NonSeed(lambda: run(ENTRY), "starts a test's Studio Service, or is a backend it starts")}


if __name__ == "__main__":
    run(ENTRY)
