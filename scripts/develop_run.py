"""The develop run: two passes over develop's heads, and one open issue for each cause of failure.

It follows merges to develop as a job of `scripts.post_merge`: the post-merge entry `trigger` leaves a request and
starts `serve` at low CPU priority, and `serve` follows develop one process at a time, starting another when a merge
landed during it. Its state, lock, log, single checkout and findings are under `STATE`; the deploy does not wait for
it.

- The **first pass** runs at every head: the in-process quick tier with the count tests and the tests the merges it
  covers changed (`scripts.test_costs`, as `make test` chooses them), then the Studio iteration tier.
- The **whole pass** runs every Python group whole, then the whole Studio browser suite. A merge never starts one. It
  runs at most once a night, in `WHOLE_WINDOW` local time, once no agent has been active for `IDLE_SECONDS`
  (`agents_active`), at the head of the process that is waiting for it, and only when a test reads something that
  changed since the last one. While an agent is active it is held between suites and before each rerun; what has not
  started when the window closes is recorded as not run. The timed group also waits for a quiet machine
  (`wait_for_quiet`). A merge that lands during a whole pass gets its first pass after it. A night that closes with
  merges no whole pass covered is recorded as not run, and the run keeps one issue open for such nights until a whole
  pass finishes. `python -m scripts.develop_run whole` asks for one whole pass now, at any hour and whoever is active.

A pass covers the merges since the last pass of its kind. Each pass tests one commit, its run's commit. A commit whose
tree already has a green memo of a whole pass is skipped, and so is one that differs from the last pass of its kind
only in files that no test reads, as `scripts.affected_tests.reads_nothing_new` answers; it stands on that pass's
result, green or not, and leaves the findings as they are. Every suite runs in the job's
private checkout, so no merge moves the tree under it, and without bytecode caches, so an edit that keeps a file's
size and second cannot run stale code. Each pytest runs under `scripts.pytest_watch`, which ends one that has stopped:
a test that was running then did not finish, which is a failure like any other, and the tests that had not started
still run. Each suite is admitted by the process that runs it, the Studio browser runner included, and the run itself
holds no `admit` lease, so nothing it runs is booked to it and no lease limit ends it while it waits; the files a
pytest reads from it are in the run's folder for that pytest's attempt. An `admit` refusal is waited out. The
whole in-process run is profiled, and when it finished in one round its tests' costs replace the record of
`scripts.test_costs`, by which `make test` and the first pass choose the quick tier. From that profile the whole pass
reports, as one finding, the in-process tests that spent processor time in processes that run Python or JavaScript;
and it tells the session of each merge it covers which of the tests the merge added cost more than the quick tier's
limit, as information.

The run keeps findings: a finding is one cause, its tests, one issue, and the session that answers for it. A cause is

- a merge: the test failed on it three times of three and passed on its first parent three times of three, the last
  failures after the passes;
- unexplained: the test failed every time back to the end of the walk, or a test session ended without results or did
  not exit;
- one run: the tests that failed in it and passed when rerun, which is evidence about the run and not about them;
- an intermittent test: one that did so in two of the kept runs, or whose reruns had mixed results;
- unmarked tests: the in-process tests the last whole profile found starting Python or JavaScript.

Each pass drops the findings whose issues were closed. From each finding of a merge, unexplained cause or run it
removes the tests that passed in it: in a whole pass, those of a finished suite; in a first pass, those it ran. From
an intermittent finding it removes the tests that failed in none of the last `KEPT_RUNS` finished whole runs of their
group, which the run records say, or are no longer collected. It closes the issues left with none. A failing test that
a merge or unexplained finding knows is not rerun. Every other one is, as `settle` says, whatever else knows it: all of
a group together, without the rest of the suite. A test belongs to the finding its last failure gave it.
An intermittent failure is commented on at the open issue whose title names the test, if there is one, and then files
nothing. A merge or unexplained finding is filed whatever names its tests, and that issue gets a comment too. Issues
carry the load and the swap in use at the start and end of each run they rest on.

A merge finding is sent to the session that answers for the merge's request. A session is started for a finding
nobody answers for: no request, a message that reached no session or is still undelivered at a later run, or a
flaky test that failed again.

Run it as `python -m scripts.develop_run trigger|serve|whole` from the repository; see `main`.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, date, datetime, time as clock_time, timedelta
import functools
import json
import os
from pathlib import Path
import re
import resource
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Literal, Protocol

import psutil
from ruamel.yaml import YAML

from scripts import changed_names, post_merge, pytest_watch, test_costs
from scripts.affected_tests import reads_nothing_new
from scripts.full_suite import (
    ADMIT_REFUSED,
    GROUPS,
    Group,
    SuiteFingerprint,
    build_fingerprint,
    configure_native_threads,
    cost_order_arguments,
    has_green_memo,
    pytest_command,
    shared_cache_root,
    write_green_memo,
    xdist_args,
)
from scripts.post_merge import Job, Run, Wake

WHOLE_WINDOW = (clock_time(1), clock_time(9))
"""The local hours in which a whole pass starts and runs, at most one a night: the owner's rule."""
IDLE_SECONDS = 15 * 60
"""An agent is active when it wrote to its transcript this recently, or while `admit` holds work of its."""
IDLE_POLL_SECONDS = 60
TRANSCRIPTS = tuple(
    Path.home() / folder for folder in (".claude/projects", ".codex/sessions", ".gemini/antigravity/conversations")
)
"""The folders where Claude, Codex and Antigravity sessions append at every message and tool call."""
ADMIT_LEASES = Path(os.environ.get("ADMIT_DIR") or Path.home() / ".cache" / "admit") / "leases.v3.json"
"""`admit`'s ledger of leases and waiters, which it replaces whole on every change."""
QUIET_LOAD_PER_CORE = 0.4
"""The timed group starts once the one-minute load is under this much per core: 5.6 on the 14 cores of the develop
run's machine. Of the timed groups the develop run recorded from 15 to 16 December, every one that failed started at a
load of 4.5 or more and ended at 6.4 or more, and those that started under 6 passed but one."""
QUIET_WAIT_SECONDS = 20 * 60
"""How long the timed group waits for that load before it is recorded as not run."""
QUIET_POLL_SECONDS = 15

WALK_LIMIT = 30
REPEATS = 3
"""Runs without the rest of the suite on each side of a merge before it is blamed. A test that fails with a fixed
chance p on both sides fails three times and then passes three times with chance p³(1-p)³, at most 1 in 64."""
KEPT_RUNS = 30
"""Folders kept, newest first, of runs that tested their commit, and as many of runs that did not: about two days of
merges. An intermittent finding ends when its test failed in none of as many finished runs."""
MERGE_SUBJECT = re.compile(r"^Merge (\S+): ")
STATE = test_costs.RECORD.parent
SERVE = ("/usr/bin/nice", "/bin/zsh", "-c", "exec uv run --offline python -m scripts.develop_run serve")
"""`serve` from the root checkout, niced so a concurrent deploy slows less. zsh reads the host's shell
environment, which admits each pytest run the develop run starts."""
JOB = Job("Develop run", STATE, SERVE)


STACKS_SHOWN = 10000
"""Characters of a process that did not exit's stacks that one issue shows."""
STOPPED_SHOWN = 3
"""Tests that did not finish whose stacks one issue shows; the run's log has them all."""


Pass = Literal["first", "whole"]
Suite = Group | Literal["studio"]
"""A pytest group, or the Studio browser tests."""
SUITES: dict[Pass, tuple[Suite, ...]] = {"first": ("in-process", "studio"), "whole": (*GROUPS, "studio")}
"""The suites of each pass, in order. The first pass runs only the in-process group's quick tier."""
STUDIO_TIERS: dict[Pass, str] = {"first": "iteration", "whole": "all"}
STUDIO_FAILED = {"failed", "timedOut", "interrupted"}
"""The statuses of a Studio browser test that did not pass and was not skipped."""


@dataclass(frozen=True, order=True)
class Failure:
    group: Suite
    nodeid: str
    """A pytest node id, or a Studio browser test as `<file> › <title>`, its spec file relative to `web/e2e/studio`."""

    @property
    def name(self) -> str:
        """The test's function, or the file that failed to collect."""
        return self.nodeid.partition("[")[0].rsplit("::")[-1]


@dataclass(frozen=True)
class Pressure:
    """The machine's one-minute load average and swap in use."""

    load: float
    swap_gib: float

    @classmethod
    def now(cls) -> Pressure:
        return cls(round(os.getloadavg()[0], 1), round(psutil.swap_memory().used / 2**30, 1))


@dataclass(frozen=True)
class SuiteRun:
    """What one run of a suite did at `sha`: over the whole suite when `tests` is None, else over `tests`."""

    sha: str
    group: Suite
    tests: list[str] | None
    returncode: int | None
    failed: list[str]
    did_not_finish: dict[str, str]
    endings: list[str]
    start: Pressure
    end: Pressure


@dataclass(frozen=True)
class Commit:
    sha: str
    tree: str
    parents: tuple[str, ...]
    subject: str
    time: float = 0.0
    """When it was committed, which for a merge to develop is when it landed."""

    @property
    def short(self) -> str:
        return self.sha[:9]


@dataclass(frozen=True)
class Origin:
    """The issues a merge delivered and its merge request."""

    issues: tuple[str, ...]
    request: str | None


@dataclass(frozen=True)
class Told:
    """A message sent to the session that answers for a request: its id, the ref it resolved to, and its reach."""

    message: str
    recipient: str
    reach: str


@dataclass(frozen=True)
class Unanswered:
    """No session answers for the request a message was addressed to."""


@dataclass(frozen=True)
class Started:
    """A session started for a finding, by its agent ref."""

    ref: str


@dataclass(frozen=True)
class Refused:
    """A session start that `agent-spawn` refused, with what it said; no session was started."""

    reason: str


Priority = Literal["normal", "high", "urgent"]
UNREACHED = {"ended", "unknown"}
"""Reaches of a message that no session will read unless something resumes it."""


class Ledger(Protocol):
    """Mandible, and the sessions the develop run starts."""

    def origin(self, commit: Commit) -> Origin | None: ...
    def file_issue(self, title: str, body: str, priority: Priority, caused_by: Sequence[str]) -> str: ...
    def comment(self, issue: str, body: str) -> None: ...
    def naming(self, test: str) -> str | None: ...
    def is_open(self, issue: str) -> bool: ...
    def close(self, issue: str, body: str) -> None: ...
    def tell(self, request: str, text: str) -> Told | Unanswered: ...
    def reach(self, message: str) -> str: ...
    def start_session(self, label: str, prompt: str) -> Started | Refused: ...


def _run(*args: str, timeout: float = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(args), capture_output=True, text=True, check=False, timeout=timeout)


def _failure(args: Sequence[str], result: subprocess.CompletedProcess[str]) -> str:
    return f"{' '.join(args[:4])} failed: {result.stderr.strip() or result.stdout.strip()}"


def _mandible(*args: str) -> str:
    result = _run("mandible", *args)
    if result.returncode != 0:
        raise RuntimeError(_failure(["mandible", *args], result))
    return result.stdout


@dataclass(frozen=True)
class MandibleLedger:
    """Mandible reached through its CLI. A merge commit's subject names its branch; the branch's work units name
    their merge requests, and a request whose merge head is the commit's second parent is the commit's request.
    Sessions are started in the Claude desktop app with `agent-spawn`, in `repository`."""

    project: str
    repository: Path

    def origin(self, commit: Commit) -> Origin | None:
        match = MERGE_SUBJECT.match(commit.subject)
        if len(commit.parents) != 2 or match is None:
            return None
        units = json.loads(_mandible("work-unit", "find", "--repo", self.project, "--branch", match[1]))["work_units"]
        landed = [unit for unit in units if unit.get("request_id") and self._merge_head(unit["request_id"]) == commit.parents[1]]
        if not landed:
            return None
        return Origin(issues=tuple(dict.fromkeys(unit["issue_id"] for unit in landed)), request=landed[0]["request_id"])

    def _merge_head(self, request_id: str) -> str | None:
        shown = json.loads(_mandible("request", "show", request_id, "--json"))
        return shown.get("request", shown).get("merge_head_sha")

    def file_issue(self, title: str, body: str, priority: Priority, caused_by: Sequence[str]) -> str:
        created = json.loads(
            _mandible(
                "issue", "new", "--project", self.project, "--kind", "bug", "--priority", priority,
                "--tag", "develop-run", "--title", title, "--message", body, "--json",
            )
        )
        issue_id = created["display_id"]
        if caused_by:
            _mandible("issue", "link", issue_id, *caused_by, "--type", "caused_by")
        return issue_id

    def comment(self, issue: str, body: str) -> None:
        _mandible("issue", "comment", "add", issue, "--message", body)

    def naming(self, test: str) -> str | None:
        """An open issue whose title names `test`."""
        found = json.loads(
            _mandible("issue", "search", test, "--repo", self.project, "--status", "open", "--limit", "50", "--json")
        )
        named = re.compile(rf"(?<!\w){re.escape(test)}(?!\w)")
        return next((issue["display_id"] for issue in found if named.search(issue["title"])), None)

    def is_open(self, issue: str) -> bool:
        return json.loads(_mandible("issue", "show", issue, "--json"))["status"] == "open"

    def close(self, issue: str, body: str) -> None:
        self.comment(issue, body)
        _mandible("issue", "close", issue, "--resolution", "delivered")

    def tell(self, request: str, text: str) -> Told | Unanswered:
        args = ("mandible", "message", "send", "--to", f"request:{request}", "--message", text, "--json")
        result = _run(*args)
        if result.returncode != 0:
            if "code=unanswered_request" in result.stderr:
                return Unanswered()
            raise RuntimeError(_failure(args, result))
        sent = json.loads(result.stdout)["message"]
        return Told(sent["short_id"], sent["recipient_agent_ref"], sent["reach"]["kind"])

    def reach(self, message: str) -> str:
        return json.loads(_mandible("message", "status", message, "--json"))["message"]["reach"]["kind"]

    def start_session(self, label: str, prompt: str) -> Started | Refused:
        args = (
            "agent-spawn", "create", "--surface", "app", "--provider", "claude", "--agent", "coordinator",
            "--cwd", str(self.repository), "--label", label, prompt,
        )
        result = _run(*args, timeout=180)
        if result.returncode != 0:
            return Refused(result.stderr.strip() or result.stdout.strip())
        refs = [line.split(":", 1)[1].strip() for line in result.stdout.splitlines() if line.startswith("ref:")]
        if len(refs) != 1:
            raise RuntimeError(f"agent-spawn create printed no single ref: line: {result.stdout.strip()}")
        return Started(refs[0])


Prepare = Callable[[Path], Path]


def declared_environment(checkout: Path) -> Path:
    """Run the checkout's own `.worktree.yaml` setup, which installs what a worktree of that commit has, and
    return the interpreter of its environment."""
    setup = YAML(typ="safe").load((checkout / ".worktree.yaml").read_text(encoding="utf-8"))["setup"]
    env = {key: value for key, value in os.environ.items() if key not in {"VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"}}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        ["bash", "-c", setup], cwd=checkout, env=env, capture_output=True, text=True, check=False, timeout=900,
    )
    if result.returncode != 0:
        raise RuntimeError(f"setup failed in {checkout}: {(result.stderr or result.stdout).strip()[-2000:]}")
    return checkout / ".venv" / "bin" / "python"


def _git(cwd: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {cwd}: {result.stderr.strip()}")
    return result.stdout


def first_parent_history(repo: Path, head: str, limit: int) -> list[Commit]:
    out = _git(repo, "log", "--first-parent", f"-n{limit}", "--format=%H%x00%T%x00%P%x00%ct%x00%s%x1e", head)
    commits = []
    for record in out.split("\x1e"):
        if record.strip():
            sha, tree, parents, committed, subject = record.strip("\n").split("\x00")
            commits.append(Commit(sha, tree, tuple(parents.split()), subject, float(committed)))
    return commits


def green_index(history: Sequence[Commit], memo_dir: Path, fingerprint: SuiteFingerprint) -> int | None:
    """The index of the nearest commit before `history`'s first whose whole run was green in this environment."""
    return next(
        (
            index for index, commit in enumerate(history)
            if index > 0 and has_green_memo(memo_dir, at_tree(fingerprint, commit.tree))
        ),
        None,
    )


def at_tree(fingerprint: SuiteFingerprint, tree: str) -> SuiteFingerprint:
    return replace(fingerprint, payload={**fingerprint.payload, "git_tree": tree})


NO_BYTECODE = {"PYTHONDONTWRITEBYTECODE": "1"}
UNCACHED = {".git", ".venv", "node_modules"}
"""Folders of the checkout whose bytecode caches are not the checkout's own sources'."""


def remove_bytecode(checkout: Path) -> None:
    """Remove the checkout's bytecode caches, outside `UNCACHED`."""
    for folder, children, _ in os.walk(checkout):
        if "__pycache__" in children:
            shutil.rmtree(Path(folder) / "__pycache__")
        children[:] = [child for child in children if child not in UNCACHED and child != "__pycache__"]


@dataclass
class Checkout:
    """The job's private checkout, which `Run.checkout` keeps; it reaches every commit of develop."""

    run: Run
    path: Path
    prepare: Prepare
    log: Path
    runs: list[SuiteRun]
    """Every suite run this pass started, which its record and its issues show."""
    costs: Path
    """The cost record the in-process runs are ordered by, which the whole in-process run replaces."""
    prepared: tuple[str, Path] | None = None

    @property
    def profile(self) -> Path:
        return self.log.parent / "profile.json"

    def at(self, sha: str) -> Path:
        """Check out `sha` with its own environment and no bytecode caches, and return that environment's
        interpreter."""
        if self.prepared is None or self.prepared[0] != sha:
            self.prepared = None
            replace(self.run, commit=sha).checkout(self.path)
            remove_bytecode(self.path)
            self.prepared = sha, self.prepare(self.path)
        return self.prepared[1]

    def pytest(
        self, sha: str, group: Group, roots: Sequence[str], wanted: set[str] | None, leave_out: Sequence[str] | None = None,
    ) -> pytest_watch.Result:
        """Run `group` at `sha` over `roots`, only the `wanted` node IDs when given, and leaving out the in-process
        tests `leave_out` names other than count tests. A whole in-process run is profiled, into `profile.json` beside
        the log. A run that `admit` refused is started again."""
        python = self.at(sha)
        configure_native_threads()
        with tempfile.TemporaryDirectory(prefix="pytest-", dir=self.log.parent) as directory:
            scratch = Path(directory)
            command = [
                str(python), *pytest_command(["--continue-on-collection-errors"], collection_roots=roots, group=group)[1:],
            ]
            env = {**os.environ, **NO_BYTECODE}
            if group == "in-process" and wanted is None:
                if leave_out is None:
                    command.extend(["-p", "scripts.pytest_suite_profile"])
                    env["FEEDBAX_SUITE_PROFILE_RAW"] = str(self.profile)
                elif leave_out:
                    listed = scratch / "leave-out.json"
                    listed.write_text(json.dumps(sorted(leave_out)), encoding="utf-8")
                    command.extend(["-p", "tests.support.quick_tier", f"--leave-out={listed}"])
                command.extend(cost_order_arguments(self.costs, scratch))
            with self.log.open("a", encoding="utf-8") as log:
                while True:
                    log.write(f"\n$ {' '.join(command)}\n")
                    start = Pressure.now()
                    result = pytest_watch.run(command, cwd=self.path, env=env, output=log, wanted=wanted)
                    if result.returncode != ADMIT_REFUSED:
                        break
                    log.write("develop run: admit refused the run; asking again.\n")
        self.runs.append(
            SuiteRun(
                sha, group, None if wanted is None else sorted(wanted), result.returncode, sorted(result.failed),
                result.did_not_finish, [ending.reason for ending in result.endings], start, Pressure.now(),
            )
        )
        return result

    def studio(self, sha: str, tier: str, wanted: set[str] | None) -> pytest_watch.Result:
        """Run the Studio browser tests of `tier` at `sha`, only the `wanted` ones when given, and read what they did
        from the run's duration record (`web/e2e/studio/durations.ts`). A run that left no record did not finish."""
        self.at(sha)
        command = ["bun", "scripts/run-browser-tests.ts", "--config", "playwright.studio.config.ts"]
        if wanted is not None:
            titles = [nodeid.partition(" › ")[2] for nodeid in sorted(wanted)]
            command.extend(sorted({_js_pattern(nodeid.partition(" › ")[0]) for nodeid in wanted}))
            command.extend(["--grep", "|".join(" ".join(map(_js_pattern, title.split(" › "))) for title in titles)])
        common = Path(_git(self.path, "rev-parse", "--path-format=absolute", "--git-common-dir").strip())
        latest = common / "feedbax_test_cache" / "studio-browser" / "latest.json"
        latest.unlink(missing_ok=True)
        env = {**os.environ, **NO_BYTECODE, "FEEDBAX_STUDIO_TIER": tier}
        start = Pressure.now()
        with self.log.open("a", encoding="utf-8") as log:
            log.write(f"\n$ FEEDBAX_STUDIO_TIER={tier} {shlex.join(command)}\n")
            log.flush()
            returncode = subprocess.run(
                command, cwd=self.path / "web", env=env, stdout=log, stderr=subprocess.STDOUT, check=False
            ).returncode
        if latest.exists():
            tests = json.loads(latest.read_text(encoding="utf-8"))["tests"]
            result = pytest_watch.Result(
                returncode,
                collected=[f"{test['file']} › {test['title']}" for test in tests],
                failed={f"{test['file']} › {test['title']}" for test in tests if test["status"] in STUDIO_FAILED},
            )
        else:
            result = pytest_watch.Result(None)
        self.runs.append(
            SuiteRun(
                sha, "studio", None if wanted is None else sorted(wanted), result.returncode, sorted(result.failed), {},
                [], start, Pressure.now(),
            )
        )
        return result

    def failing(self, sha: str, failures: Iterable[Failure]) -> set[Failure]:
        """Which of `failures` fail at `sha`, run without the rest of the suite. A test absent at `sha` does not fail
        there; one whose file does not collect does."""
        self.at(sha)
        still = set()
        for suite in SUITES["whole"]:
            wanted = {failure.nodeid for failure in failures if failure.group == suite}
            if suite == "studio":
                present = {
                    nodeid for nodeid in wanted
                    if (self.path / "web" / "e2e" / "studio" / nodeid.partition(" › ")[0]).exists()
                }
                if not present:
                    continue
                result = self.studio(sha, STUDIO_TIERS["whole"], present)
                failed = result.failed
                wanted = present
            else:
                roots = sorted({nodeid.split("::")[0] for nodeid in wanted if (self.path / nodeid.split("::")[0]).exists()})
                if not roots:
                    continue
                result = self.pytest(sha, suite, roots, wanted)
                failed = result.failed | result.did_not_finish.keys()
            still |= {
                Failure(suite, nodeid) for nodeid in wanted
                if not result.finished or nodeid in failed or nodeid.split("::")[0] in failed
            }
        return still


def _js_pattern(text: str) -> str:
    """`text` as a JavaScript regular expression that matches it, which Playwright's filters are."""
    return re.sub(r"[\\^$.*+?()[\]{}|/-]", lambda match: "\\" + match[0], text)


@dataclass(frozen=True)
class Merge:
    """Tests that failed on `commit` and passed on its first parent every time."""

    commit: str
    subject: str
    request: str | None


@dataclass(frozen=True)
class Unexplained:
    """Tests that first failed together on `head` and failed every time back to the end of the walk, or a test
    session that ended without results or did not exit."""

    head: str


@dataclass(frozen=True)
class Flaky:
    """A test that failed and passed when rerun in two of the kept runs, or whose reruns had mixed results."""


@dataclass(frozen=True)
class OneRun:
    """The tests that failed in the whole run on `head` and passed when rerun."""

    head: str


@dataclass(frozen=True)
class Unmarked:
    """The in-process tests that the last whole profile found spending processor time in processes that run Python or
    JavaScript, and that are marked neither `real_process` nor `timed`."""


@dataclass(frozen=True)
class Uncovered:
    """Nights that closed with merges that no whole pass covered."""


Cause = Merge | Unexplained | Flaky | OneRun | Unmarked | Uncovered
CAUSES: dict[str, type[Cause]] = {
    "merge": Merge, "unexplained": Unexplained, "flaky": Flaky, "run": OneRun, "unmarked": Unmarked,
    "uncovered": Uncovered,
}


@dataclass
class Finding:
    """One cause, its tests, its issue, and whom the develop run told: the message sent to the merge's request,
    whether it was delivered, and the session it started, at most one."""

    cause: Cause
    issue: str
    tests: list[Failure]
    message: str | None = None
    delivered: bool = False
    session: str | None = None

    def to_json(self) -> dict:
        kind = next(kind for kind, cause in CAUSES.items() if isinstance(self.cause, cause))
        return {
            "cause": {"kind": kind, **asdict(self.cause)},
            "issue": self.issue,
            "tests": [asdict(test) for test in sorted(self.tests)],
            "message": self.message,
            "delivered": self.delivered,
            "session": self.session,
        }

    @classmethod
    def from_json(cls, data: dict) -> Finding:
        fields = dict(data["cause"])
        cause = CAUSES[fields.pop("kind")](**fields)
        tests = [Failure(test["group"], test["nodeid"]) for test in data["tests"]]
        return cls(cause, data["issue"], tests, data["message"], data["delivered"], data["session"])


@dataclass
class Findings:
    """The findings whose issues the develop run last saw open, kept in the job's state directory."""

    path: Path
    open: list[Finding]

    @classmethod
    def load(cls, path: Path) -> Findings:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        return cls(path, [Finding.from_json(item) for item in data])

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps([finding.to_json() for finding in self.open], indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.path)

    def known(self) -> set[Failure]:
        """The tests whose failure has an explanation that another failure does not change."""
        return {test for finding in self.open if isinstance(finding.cause, Merge | Unexplained) for test in finding.tests}

    def intermittent(self, test: Failure) -> Finding | None:
        return next((finding for finding in self.open if isinstance(finding.cause, Flaky) and test in finding.tests), None)


@dataclass
class RunRecord:
    """What one pass did. Records written before there were two passes have no `pass_kind`, and were whole."""

    head: str
    outcome: str
    started_at: str
    pass_kind: Pass = "whole"
    covers: list[str] = field(default_factory=list)
    """The first-parent commits since the last pass of this kind, newest first."""
    wall_seconds: float = 0.0
    cpu_seconds: float = 0.0
    """Processor seconds of the processes the pass started and waited for."""
    tests: int = 0
    """The tests its suites collected, reruns aside."""
    load: list[float] = field(default_factory=list)
    """The one-minute load average when it started and when it ended."""
    not_run: dict[str, str] = field(default_factory=dict)
    """By suite the pass did not run, why."""
    over_limit: dict[str, dict[str, float]] = field(default_factory=dict)
    """By covered merge, the tests it added whose recorded cost is over `test_costs.QUICK_SECONDS`, and that cost."""
    unmarked: dict[str, float] = field(default_factory=dict)
    """The in-process tests with processor seconds in a process that runs Python or JavaScript, and those seconds."""
    stands_on: str | None = None
    """The last pass of this kind, whose result a skipped run takes."""
    last_green: str | None = None
    group_exit_codes: dict[str, int | None] = field(default_factory=dict)
    known: list[Failure] = field(default_factory=list)
    not_reproduced: list[Failure] = field(default_factory=list)
    """The tests that failed in the whole run and passed the first time they were rerun."""
    intermittent: list[Failure] = field(default_factory=list)
    """The tests whose reruns had mixed results."""
    blamed: dict[str, list[Failure]] = field(default_factory=dict)
    unattributed: list[Failure] = field(default_factory=list)
    filed: list[str] = field(default_factory=list)
    commented: list[str] = field(default_factory=list)
    closed: list[str] = field(default_factory=list)
    sessions: dict[str, str] = field(default_factory=dict)
    runs: list[SuiteRun] = field(default_factory=list)
    stuck_exits: dict[str, str] = field(default_factory=dict)
    """By group whose tests all finished in a process that then did not exit, its stacks."""


@dataclass(frozen=True)
class Past:
    """What an earlier run's record says of its tests; only a whole pass finishes a group."""

    finished: frozenset[str]
    failed: frozenset[Failure]
    not_reproduced: frozenset[Failure]

    @classmethod
    def from_json(cls, data: dict) -> Past:
        def tests(items: Iterable[dict]) -> frozenset[Failure]:
            return frozenset(Failure(item["group"], item["nodeid"]) for item in items)

        lists = [data.get(name, []) for name in ("known", "not_reproduced", "intermittent", "unattributed")]
        whole = data.get("pass_kind", "whole") == "whole"
        return cls(
            frozenset(
                group for group, code in data["group_exit_codes"].items() if whole and code in pytest_watch.FINISHED
            ),
            tests(item for items in (*lists, *data.get("blamed", {}).values()) for item in items),
            tests(data.get("not_reproduced", [])),
        )


def past_runs(runs: Path) -> list[Past]:
    """The kept runs that tested their commit, newest first."""
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(runs.glob("*/record.json"), reverse=True)]
    return [Past.from_json(record) for record in records if record["group_exit_codes"]]


def _failed_lately(test: Failure, past: Sequence[Past], finished_now: bool) -> bool:
    """Whether `test` failed since the last `KEPT_RUNS`th finished run of its group, this run included."""
    finished = int(finished_now)
    for run in past:
        if finished >= KEPT_RUNS:
            return False
        if test in run.failed:
            return True
        finished += test.group in run.finished
    return False


def _test_lines(failures: Iterable[Failure]) -> str:
    return "\n".join(f"- `{failure.nodeid}` ({failure.group})" for failure in sorted(failures))


def _ended(group: Suite) -> Failure:
    return Failure(group, f"<{group} session ended without results>")


def _did_not_exit(group: Suite) -> Failure:
    return Failure(group, f"<{group} session did not exit>")


def _is_session(failure: Failure) -> bool:
    return failure.nodeid.startswith("<")


def _evidence(tests: Iterable[Failure], runs: Iterable[SuiteRun]) -> str:
    """Each run that ran one of `tests`: its commit, how many failed, and the machine's load and swap; then what each
    test that did not finish was doing when it was last ended."""
    tests = set(tests)
    lines, stopped = [], {}
    for run in runs:
        ran = {
            test.nodeid for test in tests
            if test.group == run.group and (run.tests is None or test.nodeid in run.tests)
        }
        if not ran:
            continue
        failed = {nodeid for nodeid in ran if nodeid in run.failed or nodeid in run.did_not_finish or nodeid.startswith("<")}
        stopped |= {nodeid: text for nodeid, text in run.did_not_finish.items() if nodeid in ran}
        lines.append(
            f"- `{run.sha[:9]}`, {'whole ' + run.group + ' group' if run.tests is None else 'without the rest of the suite'}: "
            + (f"{len(failed)} of {len(ran)} failed" if len(ran) > 1 else "failed" if failed else "passed")
            + f"; load {run.start.load} to {run.end.load}, swap {run.start.swap_gib} to {run.end.swap_gib} GiB"
            + (f"; exit code {run.returncode}" if run.tests is None else "")
            + "".join(f"; ended: {reason}" for reason in run.endings)
        )
    shown = list(stopped.items())[:STOPPED_SHOWN]
    return "\n\n".join(
        ["Runs of these tests:\n\n" + "\n".join(lines), *(f"`{nodeid}` did not finish. {text}" for nodeid, text in shown)]
    )


def machine_load() -> float:
    return os.getloadavg()[0]


def wait_for_quiet() -> str | None:
    """Wait until the load is under `QUIET_LOAD_PER_CORE` per core, for at most `QUIET_WAIT_SECONDS`; why the machine
    is not quiet, or None when it is."""
    limit = round(QUIET_LOAD_PER_CORE * (os.cpu_count() or 1), 1)
    deadline = time.monotonic() + QUIET_WAIT_SECONDS
    while (load := machine_load()) >= limit:
        left = deadline - time.monotonic()
        if left <= 0:
            return f"the load stayed at {limit} or over for {QUIET_WAIT_SECONDS // 60} minutes; it was {load:.1f}"
        time.sleep(min(left, QUIET_POLL_SECONDS))
    return None


def agents_active(
    moment: float, transcripts: Iterable[Path] = TRANSCRIPTS, leases: Path = ADMIT_LEASES,
    own: Collection[int] | None = None,
) -> bool:
    """Whether an agent has been active at `moment`: a session wrote to its transcript in the last `IDLE_SECONDS`, or
    `admit` holds a lease or a waiter for a live process that is not one of `own`, by default this process's
    descendants, which are the run's own suites."""
    return _written_since(transcripts, moment - IDLE_SECONDS) or _foreign_admissions(leases, own)


def _written_since(roots: Iterable[Path], since: float) -> bool:
    folders = [str(root) for root in roots]
    while folders:
        try:
            entries = os.scandir(folders.pop())
        except FileNotFoundError:
            continue
        with entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    folders.append(entry.path)
                elif entry.stat(follow_symlinks=False).st_mtime >= since:
                    return True
    return False


def _foreign_admissions(leases: Path, own: Collection[int] | None) -> bool:
    if not leases.exists():
        if others := sorted(leases.parent.glob("leases.v*.json")):
            raise RuntimeError(f"admit keeps its ledger in {others[-1]}, and the develop run reads {leases.name}")
        return False
    data = json.loads(leases.read_text(encoding="utf-8"))
    mine = {child.pid for child in psutil.Process().children(recursive=True)} if own is None else set(own)
    return any(
        holder["pid"] not in mine and psutil.pid_exists(holder["pid"]) for holder in (*data["leases"], *data["waiters"])
    )


def _at(day: date, hour: clock_time) -> float:
    return datetime.combine(day, hour).timestamp()


def window_at(moment: float) -> tuple[float, float] | None:
    """The opening and close of the whole pass's window that holds `moment`, if one does."""
    day = datetime.fromtimestamp(moment).date()
    opens, closes = (_at(day, hour) for hour in WHOLE_WINDOW)
    return (opens, closes) if opens <= moment < closes else None


def last_closed_window(moment: float) -> tuple[float, float]:
    """The opening and close of the newest window that closed by `moment`."""
    day = datetime.fromtimestamp(moment).date()
    if moment < _at(day, WHOLE_WINDOW[1]):
        day -= timedelta(days=1)
    return _at(day, WHOLE_WINDOW[0]), _at(day, WHOLE_WINDOW[1])


def whole_pass_due(last_start: float | None, moment: float) -> float:
    """When a whole pass that a test needs is due, given when the last one started: `moment` within a window in which
    none has started, or else the next window's opening."""
    window = window_at(moment)
    if window is not None and (last_start is None or last_start < window[0]):
        return moment
    day = datetime.fromtimestamp(moment).date()
    opens = _at(day, WHOLE_WINDOW[0])
    return opens if moment < opens else _at(day + timedelta(days=1), WHOLE_WINDOW[0])


STAMP = "%Y%m%dT%H%M%SZ"


def _stamp(moment: float) -> str:
    return datetime.fromtimestamp(moment, UTC).strftime(STAMP)


def _records(runs: Path) -> Iterator[dict]:
    """The kept run records, newest first."""
    for path in sorted(runs.glob("*/record.json"), reverse=True):
        yield json.loads(path.read_text(encoding="utf-8"))


def _kind(record: dict) -> Pass:
    return record.get("pass_kind", "whole")


def last_heads(runs: Path) -> dict[Pass, str]:
    """The head of the newest recorded pass of each kind; a night recorded as not run is no pass."""
    heads: dict[Pass, str] = {}
    for record in _records(runs):
        if record["outcome"] != "not run":
            heads.setdefault(_kind(record), record["head"])
        if len(heads) == len(SUITES):
            break
    return heads


def last_whole_start(runs: Path) -> float | None:
    """When the newest whole pass started; a night recorded as not run counts as its window's opening."""
    started = next((record["started_at"] for record in _records(runs) if _kind(record) == "whole"), None)
    return None if started is None else datetime.strptime(started, STAMP).replace(tzinfo=UTC).timestamp()


def uncovered(history: Sequence[Commit], since: str | None) -> list[Commit]:
    """The commits of `history`, newest first, after `since`: all of them when `since` is not among them, and the
    newest alone when there is no `since`."""
    if since is None:
        return list(history[:1])
    shas = [commit.sha for commit in history]
    return list(history[: shas.index(since)]) if since in shas else list(history)


def whole_asked(job: Job) -> Path:
    """The mark `python -m scripts.develop_run whole` leaves for the next process of the run."""
    return job.state / "whole"


def follow(
    run: Run,
    *,
    ledger: Ledger,
    memo_dir: Path | None = None,
    prepare: Prepare = declared_environment,
    now: Callable[[], float] = time.time,
    wait: Callable[[float], Wake] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    active: Callable[[float], bool] = agents_active,
) -> list[RunRecord]:
    """The passes of `run`'s commit: its first pass, unless a pass has run there, then a whole pass when one was asked
    for, or when a test reads what changed since the last one and it is due. Until the pass starts, a later merge's
    request ends the wait; once it has started, the pass waits out active agents with `sleep` and finishes."""
    wait = run.wait if wait is None else wait
    passes = functools.partial(develop_run, run, ledger=ledger, memo_dir=memo_dir, prepare=prepare, now=now)
    runs = run.job.state / "runs"
    heads = last_heads(runs)
    records = []
    if run.commit not in heads.values():
        records.append(passes("first"))
    asked = whole_asked(run.job)
    if asked.exists():
        asked.unlink()
        records.append(passes("whole"))
        return records
    whole = heads.get("whole")
    if not _reads_new(run, run.commit, whole):
        return records
    history = first_parent_history(run.root, run.commit, WALK_LIMIT + 1)

    def hold() -> str | None:
        while (window := window_at(now())) is not None:
            if not active(now()):
                return None
            sleep(min(IDLE_POLL_SECONDS, window[1] - now()))
        return f"it had not started when the window closed at {WHOLE_WINDOW[1]:%H:%M}"

    while True:
        _record_missed_night(run, history, whole, ledger, now())
        due = whole_pass_due(last_whole_start(runs), now())
        if (left := due - now()) > 0:
            if wait(left) is Wake.REQUEST:
                return records
            continue
        if active(now()):
            window = window_at(now())
            assert window is not None, "a whole pass is due only within its window"
            if wait(min(IDLE_POLL_SECONDS, window[1] - now())) is Wake.REQUEST:
                return records
            continue
        records.append(passes("whole", hold=hold))
        return records


def _reads_new(run: Run, sha: str, base: str | None) -> bool:
    """Whether a test reads something that differs between the pass at `base` and the commit `sha`."""
    if base is None:
        return True
    return not reads_nothing_new(replace(run, commit=sha).checkout(run.job.state / "checkout"), base)


def _record_missed_night(run: Run, history: Sequence[Commit], whole: str | None, ledger: Ledger, moment: float) -> None:
    """Record the newest closed window as not run when no whole pass started in it although merges that a test reads
    had landed before it closed, and keep one issue open for such nights."""
    runs = run.job.state / "runs"
    opens, closes = last_closed_window(moment)
    started = last_whole_start(runs)
    if started is not None and started >= opens:
        return
    waiting = [commit for commit in uncovered(history, whole) if commit.time < closes]
    if not waiting or not _reads_new(run, waiting[0].sha, whole):
        return
    night = datetime.fromtimestamp(opens).date()
    record = RunRecord(
        head=waiting[0].sha, outcome="not run", started_at=_stamp(opens), pass_kind="whole",
        covers=[commit.sha for commit in waiting],
        not_run={"whole": "no whole pass started in the window: an agent was active throughout, or no develop run waited"},
    )
    folder = new_run_folder(runs, f"{record.started_at}-{record.head[:9]}-whole")
    (folder / "record.json").write_text(json.dumps(asdict(record), indent=2) + "\n", encoding="utf-8")
    wholes = [past for past in _records(runs) if _kind(past) == "whole"]
    nights = next((index for index, past in enumerate(wholes) if past["outcome"] != "not run"), len(wholes))
    since = (
        datetime.strptime(wholes[nights]["started_at"], STAMP).replace(tzinfo=UTC).astimezone().date()
        if nights < len(wholes) else datetime.fromtimestamp(waiting[-1].time).date()
    )
    findings = Findings.load(run.job.state / "findings.json")
    findings.open = [finding for finding in findings.open if ledger.is_open(finding.issue)]
    said = (
        f"No whole pass ran on the night of {_day(night)}: {len(waiting)} merges since the last whole pass are not "
        f"covered, the newest {waiting[0].short}, over {nights} night{'s'[: nights > 1]}."
    )
    existing = next((finding for finding in findings.open if isinstance(finding.cause, Uncovered)), None)
    if existing is not None:
        ledger.comment(existing.issue, said)
    else:
        issue = ledger.file_issue(
            f"No whole pass has covered develop since {_day(since)}",
            f"{said}\n\nA whole pass runs only between {WHOLE_WINDOW[0]:%H:%M} and {WHOLE_WINDOW[1]:%H:%M} while no agent is "
            "active. The develop run comments here after each night like it, and closes this issue when a whole pass "
            "finishes. `python -m scripts.develop_run whole` runs one now.",
            "high",
            (),
        )
        findings.open.append(Finding(Uncovered(), issue, []))
    findings.save()


def _day(day: date) -> str:
    return f"{day.day} {day:%B}"


def _processor_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def develop_run(
    run: Run,
    pass_kind: Pass,
    *,
    ledger: Ledger,
    memo_dir: Path | None = None,
    prepare: Prepare = declared_environment,
    now: Callable[[], float] = time.time,
    hold: Callable[[], str | None] | None = None,
) -> RunRecord:
    """Run the pass `pass_kind` at `run`'s commit, and reconcile the findings with what it observed, as the module
    says. `hold` is asked before each suite and each rerun, and returns once they may start, or why they may not.

    State (the checkout, logs, run records, the findings) lives in the job's state directory; green memos are
    full_suite's, and only a whole pass that ran every suite and passed writes one.
    """
    started, processor = time.perf_counter(), _processor_seconds()
    repo, state_dir, head_sha = run.root, run.job.state, run.commit
    whole = pass_kind == "whole"
    memo_dir = memo_dir or Path(
        os.environ.get("FEEDBAX_FULL_SUITE_MEMO_DIR", str(shared_cache_root(repo) / "full_suite_memo"))
    )
    stamp = _stamp(now())
    runs = state_dir / "runs"
    past = past_runs(runs)
    history = first_parent_history(repo, head_sha, WALK_LIMIT + 1)
    last = last_heads(runs).get(pass_kind)
    covers = uncovered(history, last)
    run_dir = new_run_folder(runs, f"{stamp}-{head_sha[:9]}-{pass_kind}")
    record = RunRecord(
        head=head_sha, outcome="green", started_at=stamp, pass_kind=pass_kind, covers=[commit.sha for commit in covers],
        load=[Pressure.now().load],
    )
    checkout = Checkout(
        run, state_dir / "checkout", prepare, run_dir / "pytest.log", record.runs, state_dir / test_costs.RECORD.name
    )
    findings = Findings.load(state_dir / "findings.json")
    findings.open = [finding for finding in findings.open if ledger.is_open(finding.issue)]
    findings.save()

    run.checkout(checkout.path)
    fingerprint = build_fingerprint(checkout.path, suite_profile="core", runner_args=xdist_args())
    green = green_index(history, memo_dir, fingerprint)
    if green is not None:
        record.last_green = history[green].sha
    failures: set[Failure] = set()
    ran: dict[Suite, set[str] | None]
    """By suite that finished, the tests it ran, or None for all of them."""
    collected: dict[Suite, set[str]] = {}
    costs: tuple[dict | None, dict] | None = None
    if has_green_memo(memo_dir, fingerprint):
        record.outcome = "skipped"
        ran = dict.fromkeys(SUITES["whole"])
    elif last is not None and reads_nothing_new(checkout.path, last):
        record.outcome, record.stands_on = "skipped", last
        ran = {}
        stood = next((commit for commit in history if commit.sha == last), None)
        if whole and stood is not None and has_green_memo(memo_dir, at_tree(fingerprint, stood.tree)):
            write_green_memo(memo_dir, fingerprint, [])
    else:
        ran = {}
        for suite in SUITES[pass_kind]:
            if hold is not None and (reason := hold()) is not None:
                record.not_run[suite] = reason
                continue
            if suite == "timed" and (reason := wait_for_quiet()) is not None:
                record.not_run[suite] = reason
                continue
            if suite == "studio":
                result = checkout.studio(head_sha, STUDIO_TIERS[pass_kind], None)
            elif whole:
                result = checkout.pytest(head_sha, suite, ["tests"], None)
            else:
                result = checkout.pytest(head_sha, suite, ["tests"], None, leave_out=_quick_leave_out(repo, checkout.costs, covers))
            record.group_exit_codes[suite] = result.returncode
            record.tests += len(result.collected)
            found = {Failure(suite, nodeid) for nodeid in result.failed | result.did_not_finish.keys()}
            if result.finished:
                ran[suite] = None if whole else set(result.collected)
                if whole:
                    collected[suite] = set(result.collected)
                if whole and suite == "in-process" and not result.endings:
                    costs = _record_costs(repo, checkout.costs, checkout.profile, head_sha)
            elif result.returncode is None or not found:
                found.add(_ended(suite))
            if result.stuck_exit is not None:
                found.add(_did_not_exit(suite))
                record.stuck_exits[suite] = f"{result.stuck_exit.reason}:\n\n```\n{result.stuck_exit.stacks[:STACKS_SHOWN]}\n```"
            failures |= found
        if failures:
            record.outcome = "red"
        elif whole and not record.not_run and fingerprint.memo_allowed:
            write_green_memo(memo_dir, fingerprint, [])
    if record.stands_on is None:
        _leave_passing(findings, failures, ran, head_sha, ledger, record)
        _end_intermittent(findings, failures, past, collected, ledger, record)
    if whole and not record.not_run:
        _close_uncovered(findings, head_sha, ledger, record)
    if failures:
        _follow_up(findings, ledger, record)
        unknown = failures - findings.known()
        record.known = sorted(failures - unknown)
        try:
            if unknown:
                attribute(record, history, green, unknown, _held(checkout.failing, hold), past, findings, ledger)
            file_one_run(record, past, findings, ledger)
        except Held as held:
            record.not_run["reruns"] = held.reason
            record.unattributed = sorted({*record.unattributed, *unknown})
    if costs is not None:
        previous, current = costs
        _tell_over_limit(repo, covers, previous, current, ledger, record)
        _report_unmarked(json.loads(checkout.profile.read_text(encoding="utf-8")), findings, head_sha, ledger, record)
    record.load.append(Pressure.now().load)
    record.cpu_seconds = round(_processor_seconds() - processor, 1)
    record.wall_seconds = round(time.perf_counter() - started, 1)
    (run_dir / "record.json").write_text(json.dumps(asdict(record), indent=2) + "\n", encoding="utf-8")
    return record


class Held(Exception):
    """A rerun that its pass's hold did not let start."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _held(repeat: Repeat, hold: Callable[[], str | None] | None) -> Repeat:
    """`repeat`, asking `hold` before each rerun; one it refuses ends the attribution, which files nothing until
    every rerun is done."""
    if hold is None:
        return repeat

    def held(sha: str, tests: set[Failure]) -> set[Failure]:
        if (reason := hold()) is not None:
            raise Held(reason)
        return repeat(sha, tests)

    return held


def _close_uncovered(findings: Findings, head: str, ledger: Ledger, record: RunRecord) -> None:
    for finding in [finding for finding in findings.open if isinstance(finding.cause, Uncovered)]:
        ledger.close(finding.issue, f"The whole pass on {head} ran every suite.")
        findings.open.remove(finding)
        record.closed.append(finding.issue)
        findings.save()


def _quick_leave_out(repo: Path, costs: Path, covers: Sequence[Commit]) -> list[str]:
    """The in-process tests the first pass leaves out: those `changed_names.left_out` names for what the covered merges
    changed, keeping the tests of the files they changed."""
    record = test_costs.read(costs)
    if record is None:
        return []
    oldest = covers[-1]
    if not oldest.parents:
        return test_costs.left_out(record, [])
    base = oldest.parents[0]
    changed = _git(repo, "diff", "--name-only", base, covers[0].sha, "--", "tests").split()
    return changed_names.left_out(record, changed, repo, base, covers[0].sha)


def _record_costs(repo: Path, destination: Path, profile: Path, head: str) -> tuple[dict | None, dict] | None:
    """Replace the cost record at `destination` with that of the whole in-process run profiled in `profile`, when
    the run wrote a complete profile; the record it replaced, and the new one."""
    data = json.loads(profile.read_text(encoding="utf-8")) if profile.exists() else {}
    if not data.get("complete"):
        return None
    previous = test_costs.read(destination)
    merges = [] if previous is None else [
        subject for subject in _git(repo, "log", "--first-parent", "--format=%s", f"{previous['head']}..{head}").splitlines()
        if MERGE_SUBJECT.match(subject)
    ]
    current = test_costs.from_profile(data, head=head, previous=previous, merges=merges)
    test_costs.write(destination, current)
    return previous, current


def _tell_over_limit(
    repo: Path, covers: Sequence[Commit], previous: dict | None, current: dict, ledger: Ledger, record: RunRecord
) -> None:
    """Tell the session of each covered merge which of the tests it added cost more than the quick tier's limit, so
    that `make test` leaves them out. A test is the merge's when the merge changed its file; with no earlier record,
    no test is new."""
    if previous is None:
        return
    added = {
        test: cost for test, cost in current["tests"].items()
        if cost > test_costs.QUICK_SECONDS and test not in previous["tests"] and test not in current["count"]
    }
    for commit in covers:
        if not added or not commit.parents:
            continue
        changed = set(_git(repo, "diff", "--name-only", commit.parents[0], commit.sha, "--", "tests").split())
        tests = {test: cost for test, cost in added.items() if test.split("::")[0] in changed}
        if not tests:
            continue
        record.over_limit[commit.sha] = tests
        origin = ledger.origin(commit)
        if origin is None or origin.request is None:
            continue
        lines = "\n".join(f"- `{test}`: {cost} s" for test, cost in sorted(tests.items()))
        ledger.tell(
            origin.request,
            f"For information, not a failure: merge {commit.short} (\"{commit.subject}\") added tests that cost more "
            f"than the quick tier's {test_costs.QUICK_SECONDS} processor seconds, so `make test` leaves them out and "
            f"only the develop run's whole pass runs them:\n\n{lines}",
        )


def unmarked_runtime(profile: dict) -> dict[str, float]:
    """The tests of a profile, not marked `real_process` or `timed`, with processor seconds in a role that runs Python
    or JavaScript, and those seconds."""
    seconds = {
        name: sum(row["cpu_seconds"] for row in test.get("spawned_by_role", {}).values() if row.get("runtime"))
        for name, test in profile["tests"].items()
        if name != "external" and not test.get("real_process")
    }
    return {name: round(value, 2) for name, value in sorted(seconds.items()) if value > 0}


def _report_unmarked(profile: dict, findings: Findings, head: str, ledger: Ledger, record: RunRecord) -> None:
    """Keep one finding of the in-process tests that start Python or JavaScript: file it, bring its list up to date,
    or close it when the list is empty."""
    record.unmarked = unmarked_runtime(profile)
    tests = [Failure("in-process", name) for name in record.unmarked]
    lines = "\n".join(f"- `{name}`: {value} s" for name, value in record.unmarked.items())
    finding = next((finding for finding in findings.open if isinstance(finding.cause, Unmarked)), None)
    if finding is None:
        if not tests:
            return
        issue = ledger.file_issue(
            "In-process tests start Python or JavaScript processes",
            f"The profile of the whole in-process run on {head} shows these tests, marked neither `real_process` nor "
            "`timed`, spending processor seconds in processes that run Python or JavaScript (a Python interpreter, "
            "`bun` or `node`). Each takes `real_process` with its sentence, or stops starting the process. The develop "
            "run brings this list up to date after each whole pass and closes this issue when it is empty.\n\n"
            + lines,
            "normal",
            (),
        )
        _file(findings, Finding(Unmarked(), issue, tests), record)
    elif not tests:
        ledger.close(finding.issue, f"The whole in-process run on {head} shows no such test.")
        findings.open.remove(finding)
        record.closed.append(finding.issue)
    elif tests != finding.tests:
        finding.tests = tests
        ledger.comment(finding.issue, f"The whole in-process run on {head} shows these tests:\n\n{lines}")
        record.commented.append(finding.issue)
    findings.save()


Repeat = Callable[[str, set[Failure]], set[Failure]]
"""Runs tests at a commit, without the rest of the suite; which of them failed."""


def new_run_folder(runs: Path, name: str) -> Path:
    """Make run folder `name`, whose names sort by start time and end in their pass, and remove those past
    `KEPT_RUNS` of each kind: first passes that tested their commit, whole passes that did (and runs from before there
    were two passes), and runs that did not."""
    folder = runs / name
    folder.mkdir(parents=True, exist_ok=True)
    tested = {path.parent for path in runs.glob("*/pytest.log")}
    kinds: dict[tuple[bool, bool], list[Path]] = {}
    for old in sorted(runs.iterdir(), reverse=True):
        kinds.setdefault((old in tested, old in tested and old.name.endswith("-first")), []).append(old)
    for kind in kinds.values():
        for old in kind[KEPT_RUNS:]:
            shutil.rmtree(old)
    return folder


def _leave_passing(
    findings: Findings, failures: set[Failure], ran: dict[Suite, set[str] | None], head: str, ledger: Ledger,
    record: RunRecord,
) -> None:
    """Remove from each finding of a merge, unexplained cause or run the tests that passed in a suite that finished
    (`ran` says which tests each ran, None for all), and close the findings left with none."""
    for finding in list(findings.open):
        if isinstance(finding.cause, Flaky | Unmarked | Uncovered):
            continue
        finding.tests = [test for test in finding.tests if test in failures or not _ran(test, ran)]
        if not finding.tests:
            ledger.close(finding.issue, f"The develop run passed this issue's tests on {head}.")
            findings.open.remove(finding)
            record.closed.append(finding.issue)
        findings.save()


def _ran(test: Failure, ran: dict[Suite, set[str] | None]) -> bool:
    if test.group not in ran:
        return False
    tests = ran[test.group]
    return tests is None or test.nodeid in tests


def _end_intermittent(
    findings: Findings, failures: set[Failure], past: Sequence[Past], collected: dict[Suite, set[str]],
    ledger: Ledger, record: RunRecord,
) -> None:
    """Remove from each intermittent finding the tests that have not failed lately or that their group, which finished,
    no longer collects, and close the findings left with none."""
    for finding in list(findings.open):
        if not isinstance(finding.cause, Flaky):
            continue
        said = []
        for test in list(finding.tests):
            file = test.nodeid.split("::")[0]
            group = collected.get(test.group)
            if test in failures or Failure(test.group, file) in failures:
                continue
            if group is not None and test.nodeid not in group and not (test.nodeid == file and any(
                nodeid.startswith(f"{file}::") for nodeid in group
            )):
                said.append(f"`{test.nodeid}` is no longer collected.")
            elif not _failed_lately(test, past, finished_now=group is not None):
                said.append(f"`{test.nodeid}` has not failed in any of the last {KEPT_RUNS} finished runs of its group.")
            else:
                continue
            finding.tests.remove(test)
        if not finding.tests:
            ledger.close(finding.issue, "\n".join(said))
            findings.open.remove(finding)
            record.closed.append(finding.issue)
        if said:
            findings.save()


def _follow_up(findings: Findings, ledger: Ledger, record: RunRecord) -> None:
    """Start a session for a merge or unexplained finding whose message is still undelivered, or that nobody answers
    for and whose session did not start when it was filed."""
    for finding in findings.open:
        match finding.cause:
            case Flaky() | OneRun() | Unmarked() | Uncovered():
                continue
            case _ if finding.session is not None or finding.delivered:
                pass
            case Merge(request=str() as request) as cause:
                if finding.message is None:
                    _tell(finding, cause, request, ledger, record)
                elif ledger.reach(finding.message) == "delivered":
                    finding.delivered = True
                else:
                    _start_session(finding, ledger, record)
            case _:
                _start_session(finding, ledger, record)
        findings.save()


def _start_session(finding: Finding, ledger: Ledger, record: RunRecord) -> None:
    if finding.session is not None:
        return
    match finding.cause:
        case Merge(commit=commit, request=request):
            repair = (
                f"Repair the tests, or revert merge {commit}"
                + (f" (request:{request})" if request else "")
                + " if that is the better fix"
            )
        case _:
            repair = "Repair the tests"
    prompt = (
        f"The develop run filed issue {finding.issue} for tests that fail on develop, and no session answers for it. "
        f"Read it with `mandible issue report {finding.issue}`. {repair}, before other work. "
        "Record on the issue what you could not do."
    )
    match ledger.start_session(f"develop-run {finding.issue}", prompt):
        case Started(ref=ref):
            finding.session = record.sessions[finding.issue] = ref
            ledger.comment(finding.issue, f"The develop run started session `{ref}` for this issue.")
        case Refused(reason=reason):
            ledger.comment(finding.issue, f"The develop run could not start a session for this issue; the next run retries:\n\n```\n{reason}\n```")


def _file(findings: Findings, finding: Finding, record: RunRecord) -> None:
    findings.open.append(finding)
    findings.save()
    record.filed.append(finding.issue)


@dataclass
class Verdicts:
    blamed: dict[str, set[Failure]] = field(default_factory=dict)
    """By commit, the tests that failed on it every time and passed on its first parent every time."""
    not_reproduced: set[Failure] = field(default_factory=set)
    """The tests that passed the first time they were rerun at the head."""
    intermittent: set[Failure] = field(default_factory=set)
    """The tests whose reruns had mixed results."""
    unexplained: set[Failure] = field(default_factory=set)
    """The tests that failed every time back to the end of the walk."""
    reruns: list[tuple[str, set[Failure], set[Failure]]] = field(default_factory=list)
    """Each rerun: its commit, the tests it ran, and those that failed."""

    def counts(self, test: Failure) -> str:
        """How often `test` failed at each commit it was rerun on."""
        outcomes: dict[str, list[bool]] = {}
        for sha, ran, failed in self.reruns:
            if test in ran:
                outcomes.setdefault(sha, []).append(test in failed)
        return ", ".join(f"{sum(failed)} of {len(failed)} at {sha[:9]}" for sha, failed in outcomes.items())


def settle(history: Sequence[Commit], green: int | None, failures: set[Failure], repeat: Repeat) -> Verdicts:
    """Why each of `failures`, which failed in a whole run at `history`'s first commit, fails.

    A test that fails at a commit is run on its first parent. One that fails there too moves the walk on to that
    parent. One that passes is run there until it has passed `REPEATS` times, and then at the commit again until it
    has failed there as often, so a load that drifts one way cannot look like the merge's doing. `green` is the index
    of the last green commit: a test that fails there has passed there, and is intermittent.
    """
    verdicts = Verdicts()

    def rerun(sha: str, tests: set[Failure]) -> set[Failure]:
        failed = repeat(sha, set(tests))
        verdicts.reruns.append((sha, set(tests), failed))
        return failed

    failing = rerun(history[0].sha, failures)
    verdicts.not_reproduced = failures - failing
    last = len(history) - 1 if green is None else green
    for index in range(last):
        if not failing:
            break
        commit, parent = history[index], history[index + 1]
        still = rerun(parent.sha, failing)
        passing = failing - still
        for _ in range(REPEATS - 1):
            if passing:
                passing -= rerun(parent.sha, passing)
        blamed = set(passing)
        for _ in range(REPEATS - 1):
            if blamed:
                blamed &= rerun(commit.sha, blamed)
        verdicts.intermittent |= failing - still - blamed
        if blamed:
            verdicts.blamed[commit.sha] = blamed
        failing = still
    if green is None:
        verdicts.unexplained = failing
    else:
        verdicts.intermittent |= failing
    return verdicts


def attribute(
    record: RunRecord,
    history: Sequence[Commit],
    green: int | None,
    failures: set[Failure],
    repeat: Repeat,
    past: Sequence[Past],
    findings: Findings,
    ledger: Ledger,
) -> None:
    """Settle `failures`, which no merge or unexplained finding knows, and file or extend a finding for each cause but
    the run itself, which `file_one_run` files when all are settled."""
    head = history[0]
    sessions = {failure for failure in failures if _is_session(failure)}
    verdicts = settle(history, green, failures - sessions, repeat) if failures - sessions else Verdicts()
    record.not_reproduced = sorted({*record.not_reproduced, *verdicts.not_reproduced})
    record.intermittent = sorted({*record.intermittent, *verdicts.intermittent})
    before = {test for run in past for test in run.not_reproduced}
    for test in sorted(verdicts.not_reproduced | verdicts.intermittent):
        if test in verdicts.intermittent or test in before or findings.intermittent(test):
            _intermittent(test, verdicts.counts(test), head, findings, ledger, record)
    for commit in history:
        if tests := verdicts.blamed.get(commit.sha):
            record.blamed[commit.sha] = sorted(tests)
            issue = _blame(commit, tests, head, findings, ledger, record)
            _explained(tests, issue, f"fail on merge {commit.sha} and pass on its first parent, every time", head, findings, ledger, record)
    record.unattributed = sorted({*record.unattributed, *verdicts.unexplained, *sessions})
    oldest = history[-1].short
    if tests := sorted(verdicts.unexplained | sessions):
        named = tests[0].nodeid if len(tests) == 1 else None
        if not verdicts.unexplained:
            title = f"The develop run's {tests[0].nodeid.strip('<>')}"
        elif named is not None:
            title = f"Develop fails `{named}`, which no merge since {oldest} explains"
        else:
            title = f"Develop fails tests that no merge since {oldest} explains"
        stacks = "".join(f"\n\n{text}" for text in record.stuck_exits.values()) if sessions else ""
        issue = ledger.file_issue(
            title,
            f"The develop run on {head.sha} found tests that fail on every first-parent commit back to {oldest}, or a "
            f"test session that ended without results or did not exit.\n\n{_test_lines(tests)}\n\n"
            + _evidence(tests, record.runs) + stacks,
            "urgent",
            (),
        )
        finding = Finding(Unexplained(head.sha), issue, tests)
        _file(findings, finding, record)
        _start_session(finding, ledger, record)
        findings.save()
        _explained(
            verdicts.unexplained, issue, f"fail every time on every first-parent commit back to {oldest}", head, findings,
            ledger, record,
        )


def _intermittent(test: Failure, counts: str, head: Commit, findings: Findings, ledger: Ledger, record: RunRecord) -> None:
    """Comment on the issue of `test`'s intermittent finding, or on the open issue whose title names it, or file one."""
    evidence = _evidence([test], record.runs)
    said = f"The develop run on {head.sha} failed `{test.nodeid}`, and its reruns failed {counts}.\n\n{evidence}"
    finding = findings.intermittent(test)
    if finding is not None:
        ledger.comment(finding.issue, said)
        _start_session(finding, ledger, record)
        findings.save()
        return
    _leave_run_findings({test}, findings, ledger, record)
    named = ledger.naming(test.name)
    if named is not None:
        ledger.comment(named, said)
        record.commented.append(named)
        finding = next((finding for finding in findings.open if finding.issue == named), None)
        if finding is not None and isinstance(finding.cause, Flaky):
            finding.tests.append(test)
            findings.save()
        return
    issue = ledger.file_issue(
        f"`{test.nodeid}` fails intermittently in the develop run",
        f"{said}\n\nNo merge is blamed. Whoever fixes the test closes this issue; each later failure is commented here, "
        f"and the develop run closes it once the test has not failed in {KEPT_RUNS} finished runs.",
        "high",
        (),
    )
    _file(findings, Finding(Flaky(), issue, [test]), record)


def _explained(
    tests: set[Failure], issue: str, said: str, head: Commit, findings: Findings, ledger: Ledger, record: RunRecord
) -> None:
    """Move `tests`, for which `issue` was filed, out of the findings that did not explain them, and comment once on
    each of those and on each other open issue whose title names one."""
    commented = {issue}
    _leave_run_findings(tests, findings, ledger, record)
    for finding in list(findings.open):
        leaving = tests & set(finding.tests)
        if not leaving or not isinstance(finding.cause, Flaky):
            continue
        text = f"The develop run on {head.sha} found that these tests {said}: [issue:{issue}].\n\n{_test_lines(leaving)}"
        finding.tests = [test for test in finding.tests if test not in leaving]
        commented.add(finding.issue)
        if finding.tests:
            ledger.comment(finding.issue, text)
        else:
            ledger.close(finding.issue, text)
            findings.open.remove(finding)
            record.closed.append(finding.issue)
        findings.save()
    for test in sorted(tests):
        named = ledger.naming(test.name)
        if named is not None and named not in commented:
            commented.add(named)
            record.commented.append(named)
            ledger.comment(
                named, f"The develop run on {head.sha} found that these tests {said}: [issue:{issue}].\n\n{_test_lines([test])}"
            )


def _leave_run_findings(tests: set[Failure], findings: Findings, ledger: Ledger, record: RunRecord) -> None:
    """Remove `tests`, which now have findings of their own, from the findings of earlier runs."""
    for finding in list(findings.open):
        if not isinstance(finding.cause, OneRun) or not tests & set(finding.tests):
            continue
        finding.tests = [test for test in finding.tests if test not in tests]
        if not finding.tests:
            ledger.close(finding.issue, "Each of this run's tests has passed since, or has an issue of its own.")
            findings.open.remove(finding)
            record.closed.append(finding.issue)
        findings.save()


def file_one_run(record: RunRecord, past: Sequence[Past], findings: Findings, ledger: Ledger) -> None:
    """File one issue for the tests of this run that passed when rerun, and did so in no other kept run."""
    before = {test for run in past for test in run.not_reproduced}
    tests = [test for test in record.not_reproduced if test not in before and findings.intermittent(test) is None]
    if not tests:
        return
    _leave_run_findings(set(tests), findings, ledger, record)
    issue = ledger.file_issue(
        f"The develop run on {record.head[:9]} failed {len(tests)} test{'s'[: len(tests) > 1]} that pass when rerun",
        f"These tests failed in the whole run on {record.head} and passed when rerun on the same commit, so the cause may "
        "be the run. The next finished run of their groups that passes them closes this issue, and a test that does this "
        f"again gets an issue of its own.\n\n{_evidence(tests, record.runs)}\n\n{_test_lines(tests)}",
        "normal",
        (),
    )
    _file(findings, Finding(OneRun(record.head), issue, tests), record)


def _blame(commit: Commit, tests: set[Failure], head: Commit, findings: Findings, ledger: Ledger, record: RunRecord) -> str:
    """Add `tests` to the open finding of `commit`, or file one and tell the session that answers for it; its issue."""
    existing = next((f for f in findings.open if isinstance(f.cause, Merge) and f.cause.commit == commit.sha), None)
    if existing is not None:
        existing.tests = sorted(set(existing.tests) | tests)
        findings.save()
        ledger.comment(
            existing.issue,
            f"The develop run on {head.sha} attributes more failures to this merge:\n\n{_test_lines(tests)}\n\n"
            + _evidence(tests, record.runs),
        )
        return existing.issue
    origin = ledger.origin(commit)
    delivered = ", ".join(f"[issue:{issue}]" for issue in origin.issues) if origin else None
    issue = ledger.file_issue(
        f"Merge {commit.short} (\"{commit.subject}\") breaks tests on develop",
        f"The develop run on {head.sha} found tests that failed {REPEATS} times of {REPEATS} on merge "
        f"{commit.sha} (\"{commit.subject}\") and passed {REPEATS} times of {REPEATS} on its first parent.\n\n"
        f"{_test_lines(tests)}\n\n{_evidence(tests, record.runs)}\n\n"
        + (f"The merge delivered {delivered}. " if delivered else "")
        + "The session that answers for the merge repairs or reverts it before other work.",
        "urgent",
        origin.issues if origin else (),
    )
    cause = Merge(commit.sha, commit.subject, origin.request if origin else None)
    finding = Finding(cause, issue, sorted(tests))
    _file(findings, finding, record)
    if cause.request is None:
        ledger.comment(issue, "Mandible has no merge request for this commit.")
        _start_session(finding, ledger, record)
    else:
        _tell(finding, cause, cause.request, ledger, record)
    findings.save()
    return issue


def _tell(finding: Finding, cause: Merge, request: str, ledger: Ledger, record: RunRecord) -> None:
    """Send the finding to the session that answers for its merge's request, and start a session when the message
    reached none."""
    match ledger.tell(
        request,
        f"The develop run found that merge {cause.commit[:9]} (\"{cause.subject}\") breaks tests on develop: "
        f"issue {finding.issue}. Repair or revert it before other work, and record on the issue what you could not do.",
    ):
        case Told() as told:
            finding.message, finding.delivered = told.message, told.reach == "delivered"
            ledger.comment(
                finding.issue,
                f"The develop run told `{told.recipient}`, which answers for [request:{request}]; reach: {told.reach}.",
            )
            if told.reach in UNREACHED:
                _start_session(finding, ledger, record)
        case Unanswered():
            ledger.comment(finding.issue, f"No session answers for [request:{request}].")
            _start_session(finding, ledger, record)


def serve(
    job: Job, root: Path, ledger: Ledger, *, memo_dir: Path | None = None, prepare: Prepare = declared_environment,
) -> post_merge.Busy | post_merge.Unrequested | post_merge.Done | post_merge.Failed:
    """Follow develop's head in `root` as `job`, unless a process of it is already going."""
    return post_merge.serve(job, root, lambda run: _report(follow(run, ledger=ledger, memo_dir=memo_dir, prepare=prepare)))


def _report(records: Sequence[RunRecord]) -> None:
    for record in records:
        print(json.dumps(asdict(record), indent=2), flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    """`python -m scripts.develop_run trigger|serve|whole [--project feedbax]`, from the repository.

    `trigger` is the post-merge entry: on the root checkout at develop it records the merge and starts `serve`.
    `whole` asks for a whole pass at develop's head now, whatever the hour and whoever is active, and starts `serve`,
    which runs it after the pass in progress, if any.
    `serve` runs the passes due at develop's head, printing their records; it exits 2 when pytest would not be admitted, 1 when the
    run itself failed (filed in the ledger), and 0 otherwise, red tests included, which it reconciles itself.
    """
    parser = argparse.ArgumentParser(description="Test the heads of develop in two passes and attribute failures.")
    parser.add_argument("command", choices=("trigger", "serve", "whole"))
    parser.add_argument("--project", default="feedbax", help="The repository's Mandible project.")
    args = parser.parse_args(argv)
    if args.command == "trigger":
        post_merge.trigger(JOB, Path.cwd())
        return 0
    if args.command == "whole":
        JOB.state.mkdir(parents=True, exist_ok=True)
        whole_asked(JOB).touch()
        post_merge.request(JOB, post_merge.repository(Path.cwd()))
        print(f"develop run: a whole pass is asked for; its record will be under {JOB.state / 'runs'}")
        return 0
    if "admit_pytest" not in os.environ.get("PYTEST_PLUGINS", "") and "ADMIT_LEASE" not in os.environ:
        print(f"develop run: pytest is not admitted; start it as {shlex.join(SERVE)}", file=sys.stderr)
        return 2
    result = serve(JOB, post_merge.repository(Path.cwd()), MandibleLedger(args.project, post_merge.repository(Path.cwd())))
    return 1 if isinstance(result, post_merge.Failed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
