"""Pytest plugin `scripts.pytest_watch` loads into a checkout of any commit, so it imports nothing from Feedbax.

`FEEDBAX_PYTEST_WATCH` names a directory. The controller (or the one process of a run without workers) appends
JSON lines to `record.jsonl` there: `started` once the run is admitted; `collected`;
each test's `start` and `finish`; each `failed` test or file that failed to collect; and `closed` as the session
ends. Every process that runs tests or controls them keeps `<name>-<pid>.stack` there: the test it is running,
followed by the stack of each of its threads when it receives SIGUSR1.

`FEEDBAX_PYTEST_WANTED`, when set, names a JSON list of node IDs; every other collected test is deselected, so a
test that no longer exists is simply absent.
"""

from __future__ import annotations

from collections.abc import Sequence
import faulthandler
import json
import os
from pathlib import Path
import signal

import pytest


def plain(nodeid: str) -> str:
    """`nodeid` without the `@group` that xdist's `loadgroup` appends in its workers, as xdist splits it."""
    at = nodeid.rfind("@")
    return nodeid[:at] if at > nodeid.rfind("]") and "::" in nodeid[:at] else nodeid


class Stacks:
    def __init__(self, directory: Path, name: str, runs_tests: bool) -> None:
        self.runs_tests = runs_tests
        path = directory / f"{name}-{os.getpid()}.stack"
        pending = path.with_suffix(".pending")
        self.descriptor = os.open(pending, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
        faulthandler.register(signal.SIGUSR1, file=self.descriptor, all_threads=True)
        pending.rename(path)

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_logstart(self, nodeid: str) -> None:
        if not self.runs_tests:
            return
        os.ftruncate(self.descriptor, 0)
        os.lseek(self.descriptor, 0, os.SEEK_SET)
        os.write(self.descriptor, f"{plain(nodeid)}\n".encode())


class Record:
    def __init__(self, directory: Path) -> None:
        self.descriptor = os.open(directory / "record.jsonl", os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
        self.collected = False
        self.write("started", None)

    def write(self, event: str, value: object) -> None:
        os.write(self.descriptor, (json.dumps([event, value]) + "\n").encode())

    def collect(self, nodeids: Sequence[str]) -> None:
        if not self.collected:
            self.collected = True
            self.write("collected", [plain(nodeid) for nodeid in nodeids])

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, ids: Sequence[str]) -> None:
        self.collect(ids)

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        self.collect([item.nodeid for item in session.items])

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_logstart(self, nodeid: str) -> None:
        self.write("start", plain(nodeid))

    def pytest_runtest_logfinish(self, nodeid: str) -> None:
        self.write("finish", plain(nodeid))

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.failed:
            self.write("failed", report.nodeid)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.failed:
            self.write("failed", plain(report.nodeid))
        if report.when not in ("setup", "call", "teardown"):
            # xdist's report of a test whose worker died, which no `logfinish` follows.
            self.write("finish", plain(report.nodeid))

    @pytest.hookimpl(trylast=True)
    def pytest_unconfigure(self) -> None:
        self.write("closed", None)


@pytest.hookimpl(trylast=True)
def pytest_configure(config: pytest.Config) -> None:
    directory = Path(os.environ["FEEDBAX_PYTEST_WATCH"])
    worker = getattr(config, "workerinput", {}).get("workerid")
    has_workers = bool(getattr(config.option, "tx", None)) and worker is None
    config.pluginmanager.register(Stacks(directory, worker or "main", not has_workers), "pytest-watch-stacks")
    if worker is None:
        config.pluginmanager.register(Record(directory), "pytest-watch-record")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    wanted_path = os.environ.get("FEEDBAX_PYTEST_WANTED")
    if not wanted_path:
        return
    wanted = {plain(nodeid) for nodeid in json.loads(Path(wanted_path).read_text(encoding="utf-8"))}
    deselected = [item for item in items if plain(item.nodeid) not in wanted]
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = [item for item in items if plain(item.nodeid) in wanted]
