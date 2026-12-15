"""Run one pytest command to its end, and end it when it has stopped.

The plugin in `pytest_watch_plugin` records what the run has collected, started and finished. `run` reads that
record and the CPU of the run's processes, and ends the run in three states, each a silence and none a limit on
work:

- its session has closed and the process is still there (a test left a thread);
- it has tests left and has had no worker process for a while;
- no test has started or finished for a while and its processes have used almost no CPU.

Before ending a run it takes the stack of every thread of the controller and the workers. The tests that were
running did not finish; those that had not started then run, in a new pytest, for a bounded number of rounds. A run
waiting for admission is not watched: `admit` bounds that wait.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
from typing import TextIO

import psutil

PLUGIN_DIR = Path(__file__).resolve().parent / "pytest_watch_plugin"
PLUGIN = "pytest_watch_record"
FINISHED = {0, 1, 5}
"""Exit codes of a session that ran all it collected: passed, failed, and collected nothing."""


@dataclass(frozen=True)
class Limits:
    """How long each state lasts before the run is ended, in seconds, and how many times a run is started."""

    exit: float = 30
    no_workers: float = 60
    idle: float = 300
    idle_cpu: float = 5
    """CPU seconds in `idle` at or above which the run is working."""
    stacks: float = 5
    poll: float = 3
    rounds: int = 3


@dataclass(frozen=True)
class Ending:
    """Why a run was ended, and what its processes were doing."""

    reason: str
    stacks: str


@dataclass
class Result:
    """What the tests of a command did, over every round.

    `returncode` is pytest's, or the one it would have given when the run was ended with every test settled, or
    None when tests were left that no round ran. `did_not_finish` holds, for each test running when its run was
    ended, how long it had run, why the run was ended, and its stack. `stuck_exit` is set when a run whose tests had
    all finished did not exit.
    """

    returncode: int | None = None
    collected: list[str] = field(default_factory=list)
    failed: set[str] = field(default_factory=set)
    did_not_finish: dict[str, str] = field(default_factory=dict)
    endings: list[Ending] = field(default_factory=list)
    stuck_exit: Ending | None = None

    @property
    def finished(self) -> bool:
        return self.returncode in FINISHED


class _Record:
    """The plugin's record, read as it grows."""

    def __init__(self, path: Path) -> None:
        self.path, self.offset = path, 0
        self.started = False
        self.collected: list[str] | None = None
        self.running: dict[str, float] = {}
        self.done: set[str] = set()
        self.failed: set[str] = set()
        self.closed = False

    def read(self) -> bool:
        """Take in what was added since the last read; whether anything was."""
        if not self.path.exists():
            return False
        with self.path.open("rb") as file:
            file.seek(self.offset)
            added = file.read()
        added = added[: added.rfind(b"\n") + 1]
        self.offset += len(added)
        for line in added.splitlines():
            event, value = json.loads(line)
            match event:
                case "started":
                    self.started = True
                case "collected":
                    self.collected = value
                case "start":
                    self.running[value] = time.monotonic()
                case "finish":
                    self.running.pop(value, None)
                    self.done.add(value)
                case "failed":
                    self.failed.add(value)
                case "closed":
                    self.closed = True
        return bool(added)

    def not_started(self) -> list[str]:
        return [test for test in self.collected or () if test not in self.done and test not in self.running]


class _Tree:
    """The processes a run started, including those that have since left its process tree, and the CPU they used."""

    def __init__(self, pid: int) -> None:
        self.processes: dict[int, psutil.Process] = {pid: psutil.Process(pid)}
        self.seen: dict[int, float] = {}
        self.cpu = 0.0

    def read(self) -> None:
        self.processes = {pid: process for pid, process in self.processes.items() if process.is_running()}
        children: dict[int, list[psutil.Process]] = {}
        for process in psutil.process_iter(["ppid"]):
            children.setdefault(process.info["ppid"], []).append(process)
        reached = list(self.processes)
        while reached:
            for child in children.get(reached.pop(), ()):
                if child.pid not in self.processes:
                    self.processes[child.pid] = child
                    self.seen.pop(child.pid, None)
                    reached.append(child.pid)
        for pid, process in list(self.processes.items()):
            try:
                times = process.cpu_times()
            except psutil.AccessDenied:
                continue
            except psutil.NoSuchProcess:  # A zombie too: it is gone, though its parent has not waited for it.
                del self.processes[pid]
                continue
            used = times.user + times.system
            self.cpu += max(0.0, used - self.seen.get(pid, 0.0))
            self.seen[pid] = used

    def kill(self) -> None:
        for process in self.processes.values():
            try:
                process.kill()
            except psutil.Error:
                pass


def run(
    command: Sequence[str], *, cwd: Path, env: Mapping[str, str], output: TextIO,
    wanted: Iterable[str] | None = None, limits: Limits = Limits(),
) -> Result:
    """Run `command`, a pytest command, writing to `output`, with only the `wanted` node IDs when given.

    The run's own small files go under `env`'s TMPDIR. `output` has a file descriptor, which pytest inherits.
    """
    result = Result()
    for attempt in range(1, limits.rounds + 1):
        with tempfile.TemporaryDirectory(prefix="watch-", dir=env.get("TMPDIR")) as directory:
            record, returncode, ending = _round(command, cwd, env, output, wanted, limits, Path(directory))
        result.failed |= record.failed
        if attempt == 1:
            result.collected = record.collected or []
        if ending is None:
            result.returncode = returncode
            break
        result.endings.append(ending)
        result.did_not_finish |= _did_not_finish(record, ending)
        left = record.not_started()
        if record.collected is None:
            break
        if not left:
            if not record.running:
                result.stuck_exit = ending
            result.returncode = 0
            break
        wanted = left
        print(
            f"pytest watch: tests that had not started: {len(left)}, "
            + ("running them now." if attempt < limits.rounds else f"not run, after {attempt} rounds."),
            file=output, flush=True,
        )
    if result.finished and (result.failed or result.did_not_finish):
        result.returncode = 1
    return result


def _round(
    command: Sequence[str], cwd: Path, env: Mapping[str, str], output: TextIO, wanted: Iterable[str] | None,
    limits: Limits, directory: Path,
) -> tuple[_Record, int, Ending | None]:
    env = {
        **env,
        "PYTHONPATH": os.pathsep.join(filter(None, [str(PLUGIN_DIR), env.get("PYTHONPATH")])),
        "FEEDBAX_PYTEST_WATCH": str(directory),
    }
    env.pop("FEEDBAX_PYTEST_WANTED", None)
    if wanted is not None:
        path = directory / "wanted.json"
        path.write_text(json.dumps(sorted(wanted)), encoding="utf-8")
        env["FEEDBAX_PYTEST_WANTED"] = str(path)
    output.flush()
    process = subprocess.Popen(
        [*command, "-p", PLUGIN], cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
    )
    record, tree = _Record(directory / "record.jsonl"), _Tree(process.pid)
    ending = None
    try:
        reason = _watch(process, record, tree, directory, limits)
        if reason is not None:
            ending = Ending(reason, _stacks(directory, tree, limits))
            print(f"\npytest watch: ended pytest: {reason}.", file=output)
            for test, seconds in _ages(record).items():
                print(f"pytest watch: did not finish, after {seconds:.0f} s: {test}", file=output)
            print(ending.stacks, file=output, flush=True)
    finally:
        if process.poll() is None:
            _end(process, tree)
    record.read()
    return record, process.returncode, ending


def _watch(
    process: subprocess.Popen, record: _Record, tree: _Tree, directory: Path, limits: Limits
) -> str | None:
    """Wait for `process` to exit; or return why it has to be ended."""
    quiet_since, quiet_cpu = time.monotonic(), 0.0
    closed_since = worker_seen = None
    while True:
        try:
            process.wait(limits.poll)
            return None
        except subprocess.TimeoutExpired:
            pass
        changed = record.read()
        if not record.started:
            continue
        tree.read()
        now = time.monotonic()
        if record.closed:
            closed_since = closed_since or now
            if now - closed_since >= limits.exit:
                return f"its session finished {now - closed_since:.0f} s ago and the process did not exit"
            continue
        if changed or tree.cpu - quiet_cpu >= limits.idle_cpu:
            quiet_since, quiet_cpu = now, tree.cpu
        workers = [pid for name, pid in _recorded(directory) if name != "main"]
        if workers and (worker_seen is None or any(pid in tree.processes for pid in workers)):
            worker_seen = now
        if worker_seen is not None and now - worker_seen >= limits.no_workers and (
            record.collected is None or record.running or record.not_started()
        ):
            return f"it has tests left and has had no worker process for {now - worker_seen:.0f} s"
        if now - quiet_since >= limits.idle:
            return (
                f"no test started or finished for {now - quiet_since:.0f} s, "
                f"in which its processes used {tree.cpu - quiet_cpu:.1f} s of CPU"
            )


def _recorded(directory: Path) -> list[tuple[str, int]]:
    """The name and pid of each process that answers SIGUSR1 with its stacks."""
    return [(name, int(pid)) for path in directory.glob("*.stack") for name, _, pid in [path.stem.rpartition("-")]]


def _stacks(directory: Path, tree: _Tree, limits: Limits) -> str:
    """The stacks of the run's live processes, each headed by its name and the test it was running."""
    asked = []
    for name, pid in _recorded(directory):
        if pid in tree.processes and tree.processes[pid].is_running():
            path = directory / f"{name}-{pid}.stack"
            asked.append((name, pid, path, path.stat().st_size))
            os.kill(pid, signal.SIGUSR1)
    deadline, sizes = time.monotonic() + limits.stacks, []
    while time.monotonic() < deadline:
        time.sleep(0.1)
        previous, sizes = sizes, [path.stat().st_size for _, _, path, _ in asked]
        if sizes == previous and all(size > before for size, (*_, before) in zip(sizes, asked)):
            break
    return "\n".join(
        f"--- {name} (pid {pid}) ---\n{path.read_text(encoding='utf-8', errors='replace').strip()}\n"
        for name, pid, path, _ in sorted(asked)
    )


def _ages(record: _Record) -> dict[str, float]:
    now = time.monotonic()
    return {test: now - since for test, since in record.running.items()}


def _did_not_finish(record: _Record, ending: Ending) -> dict[str, str]:
    """What happened to each test `ending` interrupted, with the stacks of the process that was running it."""
    sections = [section.partition(" ---\n")[2] for section in ("\n" + ending.stacks).split("\n--- ")[1:]]
    stacks = {section.partition("\n")[0]: section.partition("\n")[2].strip() for section in sections}
    return {
        test: f"Running for {seconds:.0f} s when pytest was ended: {ending.reason}.\n\n"
        + (f"```\n{_test_thread_first(stacks[test])}\n```" if test in stacks else "Its process was gone.")
        for test, seconds in _ages(record).items()
    }


def _test_thread_first(stacks: str, limit: int = 6000) -> str:
    """`stacks` with the thread that runs the test first, cut to what an issue can hold."""
    threads = sorted(stacks.split("\n\n"), key=lambda thread: "pytest" not in thread)
    text = "\n\n".join(threads)
    return text if len(text) <= limit else text[:limit] + "\n..."


def _end(process: subprocess.Popen, tree: _Tree) -> None:
    """End the run's process group, then whatever its tests started outside it."""
    for signal_number, seconds in ((signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, signal_number)
            process.wait(seconds)
        except (ProcessLookupError, PermissionError):  # macOS refuses a group that holds only zombies.
            break
        except subprocess.TimeoutExpired:
            continue
    tree.kill()
    process.wait()
