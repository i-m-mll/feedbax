"""Opt-in, local pytest timing diagnostics; no public artifact contract.

CPU and memory are counted for each pytest process, for every process that inherits its
`TAG_ENV`, which includes Hosts and job workers that leave the pytest process tree, and for every
descendant of those, which includes children started with an environment that drops the tag. Each
Host and Studio server a test not marked `real_process` or `timed` spawned is listed under the test's `servers`.
Each test's spawned CPU is also split by `process_role`; a role that runs Python or JavaScript (`runtime`) is marked
`runtime`, other than the xdist worker, which is the test process's own image between fork and exec.
"""

from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import resource
import threading
import time
import uuid

import psutil
import pytest

from scripts.full_suite import PROCESS_MARKS, PROFILE_SCHEMA_ID, PROFILE_SCHEMA_VERSION
from scripts.test_costs import COUNT_MARK
from scripts.process_memory import memory_reader
from feedbax.host import launcher

TAG_ENV = "FEEDBAX_SUITE_PROFILE_TAG"
POLL_SECONDS = 0.1


SERVER_ROLES = {"Host", "Studio server"}
MODULE_ROLES = {
    "feedbax.host": "Host",
    "feedbax.web.serve": "Studio server",
    "feedbax.desktop.serve": "Studio server",
    "pytest": "pytest",
}
HOST_CLIENT_COMMANDS = {"attach", "init-session"}
def _starts_processes(item: pytest.Item) -> bool:
    return any(item.get_closest_marker(name) is not None for name in PROCESS_MARKS)


XDIST_BOOTSTRAP = "import sys;exec(eval(sys.stdin.readline()))"
XDIST_ROLE = "pytest worker"
JAVASCRIPT_RUNTIMES = {"bun", "node"}


def runtime(argv: list[str]) -> bool:
    """Whether a process runs Python or JavaScript: its program is a Python interpreter, `bun` or `node`."""
    program = Path(argv[0]).name if argv else ""
    return program.lower().startswith("python") or program in JAVASCRIPT_RUNTIMES


def process_role(argv: list[str]) -> str:
    """What a process is, from its command line: a Host, a Studio server, a Host job role
    (`worker`, `launcher`, ...) by the name the launcher bootstrap runs it under, the module a
    Python process runs with `-m`, or else the program's file name. Only a Python interpreter's
    `-m` and `-c` are read, so `git commit -m <message>` is `git`."""
    if not argv:
        return "unknown"
    program = Path(argv[0]).name
    if not program.lower().startswith("python"):
        return program
    if "-m" in argv[:-1]:
        module, *rest = argv[argv.index("-m") + 1:]
        if module == "feedbax.host" and HOST_CLIENT_COMMANDS & set(rest):
            return "Host client"
        return MODULE_ROLES.get(module, module)
    if "-c" in argv[:-1]:
        code, *rest = argv[argv.index("-c") + 1:]
        if code == launcher.BOOTSTRAP and len(rest) >= 2:
            return f"job {rest[1]}"
        if code == XDIST_BOOTSTRAP:
            return XDIST_ROLE
        return f"{program} -c"
    scripts = [arg for arg in argv[1:] if not arg.startswith("-") and arg.endswith(".py")]
    return Path(scripts[0]).name if scripts else program


def _rusage_seconds(who: int) -> float:
    usage = resource.getrusage(who)
    return usage.ru_utime + usage.ru_stime


class TaggedProcesses:
    """Sampled CPU of the processes, other than this one, whose environment carries `tag` or a tag under it
    or that descend from this process or one of those, and the peak memory (`memory_reader`) of this
    process and those together.

    The environment read is the one a process was started with, so an xdist worker carries its
    controller's tag, and a nested pytest session's tag lies under the tag of the test that ran it.
    A process's CPU after its last sample, at most `POLL_SECONDS` per thread, is not counted, and
    memory is a peak only over samples: a rise and fall within `POLL_SECONDS` is missed.
    """

    def __init__(self, tag: str):
        self.tag = tag
        self.me = os.getpid()
        self.memory = memory_reader()
        self.peak_memory = 0
        self.untagged: set[int] = set()
        self.tracked: dict[int, psutil.Process] = {}
        self.cpu: dict[int, float] = {}
        self.roles: dict[int, str] = {}
        self.runtime_roles: set[str] = set()
        self.ended_cpu: Counter[str] = Counter()
        self.ended: Counter[str] = Counter()
        self.seen = 0
        self.test: str | None = None
        self.servers: dict[str, list[str]] = defaultdict(list)
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._poll, name="feedbax-suite-profile", daemon=True)

    def start(self) -> None:
        self.sample()
        self.thread.start()

    def stop(self) -> None:
        self.stopped.set()
        self.thread.join()
        self.sample()

    def _poll(self) -> None:
        while not self.stopped.wait(POLL_SECONDS):
            self.sample()

    def _carries_tag(self, process: psutil.Process) -> bool:
        try:
            tag = process.environ().get(TAG_ENV, "")
        except (psutil.Error, OSError):
            return False
        return tag == self.tag or tag.startswith((f"{self.tag}:", f"{self.tag}/"))

    def sample(self) -> None:
        with self.lock:
            live = set(psutil.pids())
            live.discard(self.me)
            self.untagged &= live
            new = {}
            for pid in live - self.untagged - self.tracked.keys():
                try:
                    process = psutil.Process(pid)
                    new[pid] = process, process.ppid()
                except (psutil.Error, OSError):
                    continue
            # Descendants of this process or of a tracked one, whatever order their pids come in.
            owners = self.tracked.keys() | {self.me}
            found = {pid for pid, (process, ppid) in new.items() if ppid in owners or self._carries_tag(process)}
            while found:
                for pid in found:
                    self.tracked[pid] = new.pop(pid)[0]
                    self.seen += 1
                owners |= found
                found = {pid for pid, (_, ppid) in new.items() if ppid in owners}
            self.untagged |= new.keys()
            memory = self.memory(self.me)
            for pid, process in list(self.tracked.items()):
                try:
                    # Read every sample: a child forked moments ago may not have exec'd its command yet.
                    argv = process.cmdline()
                    role = process_role(argv)
                    times = process.cpu_times()
                    memory += self.memory(pid)
                except (psutil.Error, OSError):
                    if pid in self.cpu:
                        role = self.roles.pop(pid)
                        self.ended_cpu[role] += self.cpu.pop(pid)
                        self.ended[role] += 1
                    del self.tracked[pid]
                    continue
                if self.test is not None and role in SERVER_ROLES and self.roles.get(pid) != role:
                    self.servers[self.test].append(role)
                self.roles[pid] = role
                if role != XDIST_ROLE and runtime(argv):
                    self.runtime_roles.add(role)
                self.cpu[pid] = times.user + times.system
            self.peak_memory = max(self.peak_memory, memory)

    def by_role(self) -> tuple[Counter[str], Counter[str]]:
        """CPU and count of every process seen so far, by its role."""
        with self.lock:
            cpu, count = Counter(self.ended_cpu), Counter(self.ended)
            for pid, seconds in self.cpu.items():
                cpu[self.roles[pid]] += seconds
                count[self.roles[pid]] += 1
            return cpu, count


class Meter:
    """CPU of this process and its tagged processes, read at instants."""

    def __init__(self, tagged: TaggedProcesses):
        self.tagged = tagged

    def read(self) -> tuple[float, tuple[Counter[str], Counter[str]]]:
        self.tagged.sample()
        return _rusage_seconds(resource.RUSAGE_SELF), self.tagged.by_role()

    @staticmethod
    def between(start, stop) -> dict:
        own = stop[0] - start[0]
        (cpu_before, count_before), (cpu, count) = start[1], stop[1]
        roles = {
            role: {"cpu_seconds": seconds - cpu_before[role], "processes": count[role] - count_before[role]}
            for role, seconds in cpu.items()
        }
        roles = {role: row for role, row in roles.items() if row["cpu_seconds"] > 0 or row["processes"] > 0}
        spawned = sum(row["cpu_seconds"] for row in roles.values())
        return {
            "cpu_seconds": own + spawned,
            "own_cpu_seconds": own,
            "spawned_cpu_seconds": spawned,
            "spawned_by_role": roles,
        }


def _test_name(nodeid: str) -> str:
    file = nodeid.split("::", 1)[0]
    if not file.startswith("tests/") or Path(file).is_absolute():
        return "external"
    return nodeid.replace(str(Path.home()), "~")


class SuiteProfiler:
    def __init__(self, config):
        self.config = config
        self.started = time.perf_counter()
        self.epoch = time.time()
        self.load_started = list(os.getloadavg())
        self.worker_errors = 0
        self.phases = []
        self.tests = {}
        self.fixtures = defaultdict(lambda: {"count": 0, "seconds": 0.0})
        self.workers = set()
        self.worker_ids = set()
        self.worker_cpu = {}
        self.worker_peak_memory = {}
        self.collected = 0
        self.collection_errors = 0
        self.collection_cpu_seconds = None
        self.test_start = None
        inherited = os.environ.get(TAG_ENV)
        if hasattr(config, "workerinput"):
            self.name = config.workerinput["workerid"]
            tag = f"{inherited}:{self.name}"
        else:
            self.name = "main"
            tag = uuid.uuid4().hex if inherited is None else f"{inherited}/{uuid.uuid4().hex}"
        os.environ[TAG_ENV] = tag
        self.runs_tests = hasattr(config, "workerinput") or getattr(
            config.option, "numprocesses", None
        ) in (None, 0)
        self.tagged = TaggedProcesses(tag)
        self.meter = Meter(self.tagged)
        self.tagged.start()

    @pytest.hookimpl(hookwrapper=True)
    def pytest_fixture_setup(self, fixturedef, request):
        start = time.perf_counter()
        yield
        key = f"{fixturedef.scope}:{fixturedef.argname}"
        self.fixtures[key]["count"] += 1
        self.fixtures[key]["seconds"] += time.perf_counter() - start

    def pytest_collection_finish(self, session):
        self.collected = len(session.items)
        self.collection_cpu_seconds = _rusage_seconds(resource.RUSAGE_SELF)

    def pytest_collectreport(self, report):
        self.collection_errors += int(report.failed)

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(self, item, nextitem):
        if self.runs_tests and not _starts_processes(item):
            self.tagged.test = item.nodeid
        try:
            return (yield)
        finally:
            self.tagged.test = None

    def pytest_runtest_logstart(self, nodeid, location):
        if self.runs_tests:
            self.test_start = self.meter.read()

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):
        outcome = yield
        if call.when == "teardown" and _starts_processes(item):
            outcome.get_result().feedbax_real_process = True
        if call.when == "teardown" and item.get_closest_marker(COUNT_MARK) is not None:
            outcome.get_result().feedbax_count = True
        if call.when == "teardown" and self.test_start is not None:
            report = outcome.get_result()
            report.feedbax_cpu = Meter.between(self.test_start, self.meter.read())
            for role, row in report.feedbax_cpu["spawned_by_role"].items():
                if role in self.tagged.runtime_roles:
                    row["runtime"] = True
            if servers := self.tagged.servers.pop(item.nodeid, None):
                report.feedbax_servers = servers
            self.test_start = None

    def pytest_runtest_logreport(self, report):
        if hasattr(self.config, "workerinput"):
            return
        worker = getattr(report, "worker_id", "main")
        self.workers.add(worker)
        # Parameter IDs can contain private paths or values. Occupancy needs only the file.
        file = report.nodeid.split("::", 1)[0]
        if not file.startswith("tests/") or Path(file).is_absolute():
            file = "external"
        self.phases.append(
            {
                "file": file,
                "phase": report.when,
                "seconds": report.duration,
                "outcome": report.outcome,
                "worker": worker,
                "start": report.start - self.epoch,
                "stop": report.stop - self.epoch,
            }
        )
        test = self.tests.setdefault(
            _test_name(report.nodeid), {"seconds": 0.0, "outcome": "passed", "worker": worker}
        )
        test["seconds"] += report.duration
        if report.outcome != "passed":
            test["outcome"] = report.outcome
        if cpu := getattr(report, "feedbax_cpu", None):
            test.update(cpu)
        if servers := getattr(report, "feedbax_servers", None):
            test["servers"] = servers
        if getattr(report, "feedbax_real_process", False):
            test["real_process"] = True
        if getattr(report, "feedbax_count", False):
            test["count"] = True

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node, error):
        self.worker_ids.add(node.gateway.id)
        output = getattr(node, "workeroutput", {}).get("feedbax_profile", {})
        self.collected = max(self.collected, output.get("collected", 0))
        self.collection_errors = max(self.collection_errors, output.get("collection_errors", 0))
        self.worker_errors += int(error is not None)
        if "cpu" in output:
            self.worker_cpu[node.gateway.id] = output["cpu"]
        if "peak_memory_bytes" in output:
            self.worker_peak_memory[node.gateway.id] = output["peak_memory_bytes"]
        for key, value in output.get("fixtures", {}).items():
            self.fixtures[key]["count"] += value["count"]
            self.fixtures[key]["seconds"] += value["seconds"]

    def _own_cpu(self) -> dict:
        """CPU since this process started, with that of its workers, Hosts and job workers."""
        self.tagged.stop()
        return {
            **Meter.between((0.0, (Counter(), Counter())), self.meter.read()),
            "collection_cpu_seconds": self.collection_cpu_seconds,
            "tagged_processes": self.tagged.seen,
        }

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session, exitstatus):
        own = self._own_cpu()
        common = {
            "fixtures": dict(self.fixtures),
            "collected": self.collected,
            "collection_errors": self.collection_errors,
        }
        if hasattr(self.config, "workerinput"):
            self.config.workeroutput["feedbax_profile"] = {
                **common,
                "cpu": own,
                "peak_memory_bytes": self.tagged.peak_memory,
            }
            return
        files = defaultdict(
            lambda: {
                "phases": Counter(),
                "outcomes": Counter(),
                "workers": set(),
                "cpu_seconds": 0.0,
            }
        )
        workers = defaultdict(Counter)
        spans = defaultdict(list)
        for phase in self.phases:
            row = files[phase["file"]]
            row["phases"][phase["phase"]] += phase["seconds"]
            row["workers"].add(phase["worker"])
            workers[phase["worker"]][phase["phase"]] += phase["seconds"]
            spans[phase["worker"]].extend((phase["start"], phase["stop"]))
            if phase["phase"] == "call" or phase["outcome"] != "passed":
                row["outcomes"][phase["outcome"]] += 1
        for name, test in self.tests.items():
            files[name.split("::", 1)[0]]["cpu_seconds"] += test.get("cpu_seconds", 0.0)
        payload = {
            "schema_id": PROFILE_SCHEMA_ID,
            "schema_version": PROFILE_SCHEMA_VERSION,
            "diagnostic_only": True,
            "complete": True,
            "host_load_started": self.load_started,
            "host_load_finished": list(os.getloadavg()),
            "pytest_elapsed_seconds": time.perf_counter() - self.started,
            "exitstatus": int(exitstatus),
            **common,
            "cpu": {**own, "workers": dict(sorted(self.worker_cpu.items()))},
            "memory": {
                "session_peak_memory_bytes": self.tagged.peak_memory,
                "worker_peak_memory_bytes": (
                    dict(sorted(self.worker_peak_memory.items()))
                    if self.worker_ids
                    else {"main": self.tagged.peak_memory}
                ),
            },
            "worker_count": len(self.worker_ids),
            "active_worker_count": len(self.workers),
            "worker_errors": self.worker_errors,
            "workers": {
                name: {
                    "phases": dict(value),
                    "first_phase_seconds": min(spans[name]),
                    "last_phase_seconds": max(spans[name]),
                    "span_seconds": max(spans[name]) - min(spans[name]),
                }
                for name, value in workers.items()
            },
            "scheduler": self.config.getoption("dist", default="no") if self.worker_ids else "no",
            "files": {
                name: {**row, "workers": sorted(row["workers"])}
                for name, row in sorted(files.items())
            },
            "tests": dict(sorted(self.tests.items())),
        }
        Path(os.environ["FEEDBAX_SUITE_PROFILE_RAW"]).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


def pytest_configure(config):
    if os.environ.get("FEEDBAX_SUITE_PROFILE_RAW"):
        config.pluginmanager.register(SuiteProfiler(config), "feedbax-suite-profiler")
