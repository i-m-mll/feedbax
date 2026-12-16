"""How a Host runs its workers.

The Host decides which worker takes which delivery and talks to each over its control socket; an executor starts
the worker at the other end of that socket and answers for it by the id it returned. The product's executor
starts each worker as a process group of its own. A worker id outlives the Host in its job rows, so a restarted
Host asks the executor about workers an earlier Host started.
"""

import os
import signal
import socket
import subprocess
import sys
from pathlib import Path
from typing import Protocol

from .io import JAX_CACHE_ENV, TOKEN_ENV, write_json
from .launcher import command
from .process import verify


class Executor(Protocol):
    def start(self, profile: dict, directory: Path, token: str, control: socket.socket) -> int:
        """Start a worker for `profile` that serves deliveries on `control`, and return its id.

        The worker owns `control` from the call on. `directory` is the worker's own, and its temporary directory until
        it takes a delivery; the Host removes it once the worker has exited, or when a Host starts. It raises `OSError`
        when no worker can be started for `profile`.
        """
        ...

    def exited(self, worker: int) -> bool:
        """Whether the worker this executor started as `worker` has exited, or is not one it started."""
        ...

    def verify(self, worker: int, token: str) -> tuple[str, str | None]:
        """`verified`, `gone` or `unverifiable` for the worker recorded as `worker` with `token`, and why not verified."""
        ...

    def signal(self, worker: int, token: str, *, escalate: bool) -> tuple[bool, str | None]:
        """Ask the worker to end, or with `escalate` end it; whether a signal was sent, and why not."""
        ...

    def hold_awake(self, active: bool) -> None:
        """Keep the machine from sleeping while `active`."""
        ...


class ProcessExecutor:
    """Each worker is a launcher process leading a process group, with the worker process under it."""

    def __init__(self, cache: Path):
        self.cache = cache
        self.processes: dict[int, subprocess.Popen] = {}
        self.power: subprocess.Popen | None = None

    def start(self, profile: dict, directory: Path, token: str, control: socket.socket) -> int:
        profile_path = directory / "profile.json"
        env = dict(os.environ, **profile["env"])
        env.update({
            TOKEN_ENV: token, "PYTHONUNBUFFERED": "1", JAX_CACHE_ENV: str(self.cache), "TMPDIR": str(directory),
        })
        if sys.platform == "darwin":
            # macOS keeps freed large blocks resident in its large-allocation cache, so a worker would still hold its
            # peak after a delivery and retire; with the cache off it returns them (measured on issue 2f0ce7b).
            env["MallocLargeCache"] = "0"
        try:
            write_json(profile_path, profile)
            with (directory / "startup.log").open("ab") as startup:
                process = subprocess.Popen(
                    command(profile["interpreter"], "launcher", str(control.fileno()), str(profile_path)),
                    cwd=profile["cwd"],
                    env=env,
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    stdout=startup,
                    stderr=startup,
                    pass_fds=(control.fileno(),),
                )
        finally:
            control.close()
        self.processes[process.pid] = process
        return process.pid

    def exited(self, worker: int) -> bool:
        process = self.processes.get(worker)
        if process is None or process.poll() is not None:
            self.processes.pop(worker, None)
            return True
        return False

    def verify(self, worker: int, token: str) -> tuple[str, str | None]:
        return verify(worker, token)

    def signal(self, worker: int, token: str, *, escalate: bool) -> tuple[bool, str | None]:
        verdict, error = verify(worker, token)
        if verdict != "verified":
            return False, error
        try:
            os.killpg(worker, signal.SIGKILL if escalate else signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            # macOS refuses to signal a process group whose members are all exiting or exited and not yet reaped,
            # and the leader cannot be reaped until its exit completes; the group was verified as this worker's.
            return False, None
        return True, None

    def hold_awake(self, active: bool) -> None:
        if sys.platform != "darwin":
            return
        if active and (self.power is None or self.power.poll() is not None):
            self.power = subprocess.Popen(
                ["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())],
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif not active and self.power is not None:
            if self.power.poll() is None:
                self.power.terminate()
                try:
                    self.power.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self.power.kill()
                    self.power.wait(timeout=1)
            self.power = None
