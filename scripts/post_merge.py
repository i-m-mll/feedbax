"""Run a job after every merge to develop: detached, one at a time, on the newest commit.

The post-merge hook's first entry runs `post_merge.py record`, which appends one line to the shared hook
record before the hook syncs dependencies. A consumer declares a `Job` and gives it two entry points. A
later hook entry calls `trigger`, which leaves a request and starts the job's command in its own session.
That command calls `serve` with the job's work: `serve` holds the job's lock for one run at develop's head,
files missed hook runs and failures in the ledger, and when a later request is waiting at its end, starts
the job's command again, so the next run is a new process of the newest code.

A run sees a later request through `Run.requested` and `Run.wait`. `Run.command` runs a command that ends,
with its process group, when a request arrives; a job that must finish what it is doing uses plain
`subprocess` instead. `Run.checkout` keeps a private checkout at the run's commit.

Only the standard library is used, so a job's entry points start without importing feedbax.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import pwd
import select
import shutil
import signal
import subprocess
import time
import traceback
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Protocol

BRANCH = "refs/heads/develop"
RECORD_GRACE_SECONDS = 60
"""How long the newest movement of develop is left out of the count while its hook may not have recorded."""
TERMINATE_SECONDS = 5
GIT_SECONDS = 60
STARTED = "FEEDBAX_POST_MERGE_STARTED"
"""Set for a process `trigger` or `serve` started, which runs only if a request is still waiting."""


class Ledger(Protocol):
    def file(self, title: str, body: str) -> None:
        """Comment on the open issue with this exact title, or open one."""


@dataclass(frozen=True)
class MandibleLedger:
    project: str = "feedbax"

    def file(self, title: str, body: str) -> None:
        mandible = shutil.which("mandible") or str(Path.home() / ".local" / "bin" / "mandible")
        found = json.loads(subprocess.check_output(
            [mandible, "issue", "search", *title.split(), "--repo", self.project, "--status", "open", "--json"],
            text=True, timeout=30,
        ))
        existing = [row["display_id"] for row in found if row["title"] == title]
        if existing:
            subprocess.run([mandible, "issue", "comment", "add", existing[0], "-m", body], check=True, timeout=30)
        else:
            subprocess.run(
                [mandible, "issue", "new", "-t", title, "-m", body, "--kind", "bug", "--project", self.project],
                check=True, timeout=30,
            )


def hook_record() -> Path:
    """The record of post-merge hook runs, shared by every job."""
    return Path.home() / ".cache" / "feedbax-post-merge" / "hooks.jsonl"


@dataclass(frozen=True)
class Job:
    """A job that follows merges to develop.

    `title` names the job in the ledger. `state` is the job's own directory: its lock, request, the
    movement of develop it last reconciled to, and its log. `command` starts the job's process from the
    root checkout; relative paths in it are relative to the root. `hooks` is the shared hook record.
    """

    title: str
    state: Path
    command: tuple[str, ...]
    ledger: Ledger = field(default_factory=MandibleLedger)
    hooks: Path = field(default_factory=hook_record)

    @property
    def log(self) -> Path:
        return self.state / "log"

    @property
    def request(self) -> Path:
        return self.state / "request"

    @property
    def reconciled(self) -> Path:
        return self.state / "reconciled"


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=root, text=True, timeout=GIT_SECONDS).strip()


def repository(path: Path) -> Path:
    """Return the root checkout of the repository that holds `path`."""
    return Path(git(path, "rev-parse", "--path-format=absolute", "--git-common-dir")).parent


def develop(root: Path) -> str:
    return git(root, "rev-parse", f"{BRANCH}^{{commit}}")


def _root_on_develop(cwd: Path) -> Path | None:
    root = repository(cwd)
    head = subprocess.run(
        ["git", "symbolic-ref", "-q", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=GIT_SECONDS,
    ).stdout.strip()
    return root if head == BRANCH and cwd.resolve() == root.resolve() else None


def record(cwd: Path, hooks: Path) -> bool:
    """Record that the post-merge hook ran in the root checkout on develop; False, doing nothing, elsewhere."""
    root = _root_on_develop(cwd)
    if root is None:
        return False
    hooks.parent.mkdir(parents=True, exist_ok=True)
    with hooks.open("a") as output:
        output.write(json.dumps({"time": time.time(), "commit": git(root, "rev-parse", "HEAD")}) + "\n")
    return True


def trigger(job: Job, cwd: Path) -> bool:
    """Leave a request and start the job; False, doing nothing, outside the root checkout on develop."""
    root = _root_on_develop(cwd)
    if root is None:
        return False
    request(job, root)
    return True


def request(job: Job, root: Path) -> None:
    """Leave a request and start the job's command from the root checkout `root`."""
    job.state.mkdir(parents=True, exist_ok=True)
    job.request.touch()
    _start(job, root)


def job_environment() -> dict[str, str]:
    """The environment a job starts with: this process's, without Git's variables, and naming the account the job
    runs as, whatever login the merging process inherited."""
    account = pwd.getpwuid(os.getuid()).pw_name
    inherited = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    return {**inherited, "LOGNAME": account, "USER": account, STARTED: "1"}


def _start(job: Job, root: Path) -> None:
    with job.log.open("ab") as log:
        subprocess.Popen(
            job.command, cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True, env=job_environment(),
        )


class Wake(Enum):
    REQUEST = "request"
    EXIT = "exit"
    TIMEOUT = "timeout"


@dataclass(frozen=True)
class Exited:
    returncode: int


@dataclass(frozen=True)
class Superseded:
    """A later request ended the command."""


@dataclass(frozen=True)
class TimedOut:
    seconds: float


@dataclass(frozen=True)
class Run:
    """One run of a job, at the develop commit read when it started."""

    job: Job
    root: Path
    commit: str

    def requested(self) -> bool:
        return self.job.request.exists()

    def wait(self, timeout: float | None = None, pids: Sequence[int] = ()) -> Wake:
        """Return when a later request arrives, one of `pids` exits, or `timeout` seconds pass."""
        deadline = None if timeout is None else time.monotonic() + timeout
        queue = select.kqueue()
        directory = os.open(self.job.state, os.O_RDONLY)
        try:
            queue.control([select.kevent(directory, select.KQ_FILTER_VNODE, select.KQ_EV_ADD | select.KQ_EV_CLEAR,
                                         select.KQ_NOTE_WRITE)], 0, 0)
            for pid in pids:
                try:
                    queue.control([select.kevent(pid, select.KQ_FILTER_PROC, select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                                                 select.KQ_NOTE_EXIT)], 0, 0)
                except ProcessLookupError:
                    return Wake.EXIT
            while True:
                if self.requested():
                    return Wake.REQUEST
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return Wake.TIMEOUT
                events = queue.control(None, 1, remaining)
                if any(event.filter == select.KQ_FILTER_PROC for event in events):
                    return Wake.REQUEST if self.requested() else Wake.EXIT
        finally:
            os.close(directory)
            queue.close()

    def command(self, argv: Sequence[str | os.PathLike], timeout: float | None = None,
                **popen) -> Exited | Superseded | TimedOut:
        """Run `argv` in its own process group, ending the group when a later request arrives."""
        process = subprocess.Popen(argv, start_new_session=True, **popen)
        try:
            wake = self.wait(timeout, (process.pid,))
        finally:
            if process.poll() is None:
                _end_group(process)
        if wake is Wake.EXIT:
            return Exited(process.wait())
        return Superseded() if wake is Wake.REQUEST else TimedOut(timeout or 0.0)

    def checkout(self, path: Path) -> Path:
        """Set the private checkout at `path`, a clone of the root, to this run's commit and return it.

        Ignored files, such as the checkout's environments, are kept. Submodules are taken from the root
        checkout's copies of them.
        """
        if not (path / ".git").exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            git(path.parent, "clone", "--quiet", "--shared", "--no-checkout", str(self.root), str(path))
        git(path, "fetch", "--quiet", "--no-tags", "origin", f"+{BRANCH}:refs/remotes/origin/develop")
        git(path, "checkout", "--quiet", "--force", "--detach", self.commit)
        git(path, "clean", "-ffdq")
        modules = path / ".gitmodules"
        if modules.is_file():
            for line in git(path, "config", "-f", ".gitmodules", "--get-regexp", r"^submodule\..*\.path$").splitlines():
                key, location = line.split(maxsplit=1)
                name = key.removeprefix("submodule.").removesuffix(".path")
                git(path, "config", f"submodule.{name}.url", str(self.root / location))
            git(path, "-c", "protocol.file.allow=always", "submodule", "update", "--quiet", "--init", "--force")
        return path


def _signal_group(group: int, number: signal.Signals) -> None:
    """Signal what still runs in the process group. macOS refuses a group that holds only exited processes not yet
    reaped, which has ended as one that is gone has."""
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(group, number)


def _end_group(process: subprocess.Popen) -> None:
    _signal_group(process.pid, signal.SIGTERM)
    with suppress(subprocess.TimeoutExpired):
        process.wait(TERMINATE_SECONDS)
    _signal_group(process.pid, signal.SIGKILL)
    process.wait()


@dataclass(frozen=True)
class Busy:
    """Another process of the job holds the lock and will see the request."""


@dataclass(frozen=True)
class Unrequested:
    """A started process found its request already served by another."""


@dataclass(frozen=True)
class Done:
    commit: str


@dataclass(frozen=True)
class Failed:
    commit: str
    error: Exception


@contextmanager
def _lock(job: Job) -> Iterator[bool]:
    descriptor = os.open(job.state / "lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True
    finally:
        os.close(descriptor)


def serve(
    job: Job, root: Path, work: Callable[[Run], None], now: Callable[[], float] = time.time,
) -> Busy | Unrequested | Done | Failed:
    """Run `work` once at develop's head unless another process of the job is running.

    A process started by `trigger` or by an earlier run does nothing when its request was served.

    Missed triggers and an exception from `work` are filed in the ledger. If a request arrived during
    the run, the job's command is started again before this returns.
    """
    job.state.mkdir(parents=True, exist_ok=True)
    started = os.environ.pop(STARTED, None) is not None
    held = False
    try:
        with _lock(job) as held:
            if not held:
                return Busy()
            if started and not job.request.exists():
                return Unrequested()
            return _once(job, root, work, now())
    finally:
        if held and job.request.exists():
            _start(job, root)


def _once(job: Job, root: Path, work: Callable[[Run], None], now: float) -> Done | Failed:
    job.request.unlink(missing_ok=True)
    commit = develop(root)
    try:
        _report_missed(job, root, now)
        work(Run(job, root, commit))
    except Exception as error:
        traceback.print_exc()
        detail = getattr(error, "stderr", None) or ""
        if isinstance(detail, bytes):
            detail = detail.decode(errors="replace")
        job.ledger.file(
            f"{job.title} failed",
            f"{job.title} failed at {commit[:8]}: `{error!r}`\n\n{detail[-3000:]}\n\nLog: `{job.log}`".strip(),
        )
        return Failed(commit, error)
    return Done(commit)


@dataclass(frozen=True)
class Movement:
    """One move of develop, from its reflog, whose times are whole seconds."""

    commit: str
    time: float


def movements(root: Path) -> list[Movement]:
    """Return the moves of develop, oldest first."""
    lines = git(root, "reflog", "show", "--date=unix", "--format=%H %gd", BRANCH).splitlines()
    return [Movement(commit, float(selector.rsplit("@{", 1)[1].rstrip("}")))
            for commit, selector in (line.split(" ", 1) for line in reversed(lines))]


@dataclass(frozen=True)
class Missed:
    since: Movement
    until: Movement
    moves: int
    runs: int


def missed(moves: Sequence[Movement], runs: Sequence[str], since: Movement, now: float,
           ) -> tuple[Missed | None, Movement]:
    """Compare the moves of develop after `since` with the hook runs recorded for them.

    `runs` holds the commit each run recorded, which says its move: several moves can share a second, so
    times cannot. The newest move is left out while it is younger than the grace period, with any run
    already recorded for it. Returns the shortfall, if any, and the move counted up to.
    """
    later = (
        list(moves[moves.index(since) + 1:]) if since in moves
        else [move for move in moves if move.time > since.time]  # The reflog has expired `since`.
    )
    if later and now - later[-1].time < RECORD_GRACE_SECONDS:
        later = later[:-1]
    if not later:
        return None, since
    commits = {move.commit for move in later}
    counted = sum(run in commits for run in runs)
    shortfall = Missed(since, later[-1], len(later), counted) if counted < len(later) else None
    return shortfall, later[-1]


def _report_missed(job: Job, root: Path, now: float) -> None:
    moves = movements(root)
    if not job.reconciled.exists():
        _reconcile(job, moves[-1])
        return
    stored = json.loads(job.reconciled.read_text())
    runs = [json.loads(line)["commit"] for line in job.hooks.read_text().splitlines()] if job.hooks.exists() else []
    shortfall, reached = missed(moves, runs, Movement(stored["commit"], stored["time"]), now)
    if shortfall is not None:
        job.ledger.file(
            f"{job.title} was not triggered by a merge to develop",
            f"develop moved {shortfall.moves} times in {shortfall.since.commit[:9]}..{shortfall.until.commit[:9]}, "
            f"and the post-merge hook recorded {shortfall.runs} runs for them.",
        )
    _reconcile(job, reached)


def _reconcile(job: Job, move: Movement) -> None:
    job.reconciled.write_text(json.dumps({"commit": move.commit, "time": move.time}))


def main() -> None:
    parser = argparse.ArgumentParser(description="Record a run of the post-merge hook.")
    parser.add_argument("action", choices=("record",))
    parser.parse_args()
    record(Path.cwd(), hook_record())


if __name__ == "__main__":
    main()
