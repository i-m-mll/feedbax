"""Run a job after every merge to develop: detached, one at a time, on the newest commit.

A consumer declares a `Job` and gives it two entry points. The post-merge hook calls `trigger`, which
records the merge and a request, then starts the job's command in its own session. That command calls
`serve` with the job's work: `serve` holds the job's lock for one run at develop's head, files missed
triggers and failures in the ledger, and when a later request is waiting at its end, starts the job's
command again, so the next run is a new process of the newest code.

A run sees a later request through `Run.requested` and `Run.wait`. `Run.command` runs a command that ends,
with its process group, when a request arrives; a job that must finish what it is doing uses plain
`subprocess` instead. `Run.checkout` keeps a private checkout at the run's commit.

Only the standard library is used, so a job's entry points start without importing feedbax.
"""

from __future__ import annotations

import fcntl
import json
import os
import select
import shutil
import signal
import subprocess
import time
import traceback
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Protocol

BRANCH = "refs/heads/develop"
TRIGGER_GRACE_SECONDS = 600
"""How long after a merge lands its trigger may still be pending: the hook runs earlier entries first."""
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


@dataclass(frozen=True)
class Job:
    """A job that follows merges to develop.

    `title` names the job in the ledger. `state` is the job's own directory: its lock, request, trigger
    record and log. `command` starts the job's process from the root checkout; relative paths in it are
    relative to the root.
    """

    title: str
    state: Path
    command: tuple[str, ...]
    ledger: Ledger = field(default_factory=MandibleLedger)

    @property
    def log(self) -> Path:
        return self.state / "log"

    @property
    def request(self) -> Path:
        return self.state / "request"

    @property
    def triggers(self) -> Path:
        return self.state / "triggers.jsonl"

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


def trigger(job: Job, cwd: Path) -> bool:
    """Record a merge to develop and start the job; False, doing nothing, outside the root on develop."""
    root = repository(cwd)
    head = subprocess.run(
        ["git", "symbolic-ref", "-q", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=GIT_SECONDS,
    ).stdout.strip()
    if head != BRANCH or cwd.resolve() != root.resolve():
        return False
    job.state.mkdir(parents=True, exist_ok=True)
    record = {"commit": git(root, "rev-parse", "HEAD"), "time": time.time()}
    with job.triggers.open("a") as triggers:
        triggers.write(json.dumps(record) + "\n")
    job.request.touch()
    _start(job, root)
    return True


def _start(job: Job, root: Path) -> None:
    with job.log.open("ab") as log:
        subprocess.Popen(
            job.command, cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**{name: value for name, value in os.environ.items() if not name.startswith("GIT_")}, STARTED: "1"},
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


def _end_group(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(TERMINATE_SECONDS)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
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
class Merge:
    commit: str
    landed: float
    subject: str


def missed(root: Path, since: str, head: str, recorded: set[str], now: float) -> tuple[list[Merge], str]:
    """Return the merges in `since..head` that ran no trigger, and the commit checked up to.

    A merge is checked once its trigger is recorded or it landed more than the grace period ago; the
    check stops at the first merge still within it.
    """
    log = git(root, "log", "--first-parent", "--merges", "--reverse", "--format=%H %ct %s", f"{since}..{head}")
    found, reached = [], since
    for line in log.splitlines():
        commit, landed, subject = line.split(" ", 2)
        merge = Merge(commit, float(landed), subject)
        if commit not in recorded:
            if now - merge.landed < TRIGGER_GRACE_SECONDS:
                break
            found.append(merge)
        reached = commit
    return found, reached


def _report_missed(job: Job, root: Path, now: float) -> None:
    head = develop(root)
    if not job.reconciled.exists():
        job.reconciled.write_text(head)
        return
    recorded = {json.loads(line)["commit"] for line in job.triggers.read_text().splitlines()} \
        if job.triggers.exists() else set()
    found, reached = missed(root, job.reconciled.read_text().strip(), head, recorded, now)
    if found:
        lines = "\n".join(f"- {merge.commit[:9]} {merge.subject}" for merge in found)
        job.ledger.file(
            f"{job.title} was not triggered by a merge to develop",
            f"These merges to develop did not run the post-merge trigger of {job.title}:\n\n{lines}",
        )
    job.reconciled.write_text(reached)

