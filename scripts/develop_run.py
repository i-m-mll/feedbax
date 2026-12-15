"""The develop run: both test groups, whole, on the head of develop, and one open issue for each cause of failure.

It follows merges to develop as a job of `scripts.post_merge`: the post-merge entry `trigger` leaves a request
and starts `serve` at low CPU priority, and `serve` runs one develop run at a time, at develop's head, starting
another when a merge landed during it. Its state, lock, log, single checkout and findings are under `STATE`; the
deploy does not wait for it.

One call of `develop_run` tests one commit, its run's commit. A commit whose tree already has a green memo is
skipped, and so is one that differs from its nearest green first-parent ancestor only in files no Python test reads,
as `scripts.affected_tests` answers for `make test`; it stands on that ancestor's result and gets a memo of its own.
Otherwise every group runs whole in the job's private checkout, so no merge moves the tree under it. Each pytest runs
under `scripts.pytest_watch`, which ends one that has stopped: a test that was running then did not finish, which is a
failure like any other, and the tests that had not started still run.

The run keeps findings: a finding is one cause, its tests, one issue, and the session that answers for it. A cause is

- a merge: the test failed on it three times of three and passed on its first parent three times of three, the last
  failures after the passes;
- unexplained: the test failed every time back to the end of the walk, or a test session ended without results or did
  not exit;
- one run: the tests that failed in it and passed when rerun, which is evidence about the run and not about them;
- an intermittent test: one that did so in two of the kept runs, or whose reruns had mixed results.

Each run drops the findings whose issues were closed. From each finding but an intermittent one it removes the tests
that passed in a finished group; from an intermittent one, the tests that failed in none of the last `KEPT_RUNS`
finished runs of their group, which the run records say, or are no longer collected. It closes the issues left with
none. A failing test that a merge or unexplained finding knows is not rerun. Every other one is, as `settle` says,
whatever else knows it: all of a group together, without the rest of the suite, and a timed test only while the
machine is quiet. A test belongs to the finding its last failure gave it.
An intermittent failure is commented on at the open issue whose title names the test, if there is one, and then files
nothing. A merge or unexplained finding is filed whatever names its tests, and that issue gets a comment too. Issues
carry the load and the swap in use at the start and end of each run they rest on.

A merge finding is sent to the session that answers for the merge's request. A session is started for a finding
nobody answers for: no request, a message that reached no session or is still undelivered at a later run, or a
flaky test that failed again.

Run it as `python -m scripts.develop_run trigger|serve` from the repository; see `main`.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Literal, Protocol

import psutil
from ruamel.yaml import YAML

from scripts import post_merge, pytest_watch
from scripts.affected_tests import python_gate
from scripts.full_suite import (
    GROUPS,
    Group,
    SuiteFingerprint,
    build_fingerprint,
    configure_native_threads,
    has_green_memo,
    lease_environment,
    lease_root,
    pytest_command,
    shared_cache_root,
    write_green_memo,
    xdist_args,
)
from scripts.post_merge import Job, Run, Wake

WALK_LIMIT = 30
REPEATS = 3
"""Runs without the rest of the suite on each side of a merge before it is blamed. A test that fails with a fixed
chance p on both sides fails three times and then passes three times with chance p³(1-p)³, at most 1 in 64."""
QUIET_SECONDS = 30
"""How often a run that waits to repeat a timed test reads the load again."""
KEPT_RUNS = 30
"""Folders kept, newest first, of runs that tested their commit, and as many of runs that did not: about two days of
merges. An intermittent finding ends when its test failed in none of as many finished runs."""
MERGE_SUBJECT = re.compile(r"^Merge (\S+): ")
STATE = Path.home() / ".cache" / "feedbax-develop-run"
SERVE = ("/usr/bin/nice", "/bin/zsh", "-c", "exec uv run --offline python -m scripts.develop_run serve")
"""`serve` from the root checkout, niced so a concurrent deploy slows less. zsh reads the host's shell
environment, which admits each pytest run the develop run starts."""
JOB = Job("Develop run", STATE, SERVE)


STACKS_SHOWN = 10000
"""Characters of a process that did not exit's stacks that one issue shows."""
STOPPED_SHOWN = 3
"""Tests that did not finish whose stacks one issue shows; the run's log has them all."""


@dataclass(frozen=True, order=True)
class Failure:
    group: Group
    nodeid: str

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
class PytestRun:
    """What one pytest of a develop run did at `sha`: over the whole group when `tests` is None, else over `tests`."""

    sha: str
    group: Group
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
    out = _git(repo, "log", "--first-parent", f"-n{limit}", "--format=%H%x00%T%x00%P%x00%s%x1e", head)
    commits = []
    for record in out.split("\x1e"):
        if record.strip():
            sha, tree, parents, subject = record.strip("\n").split("\x00")
            commits.append(Commit(sha, tree, tuple(parents.split()), subject))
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


@dataclass
class Checkout:
    """The job's private checkout, which `Run.checkout` keeps; it reaches every commit of develop."""

    run: Run
    path: Path
    prepare: Prepare
    log: Path
    runs: list[PytestRun]
    """Every pytest this run started, which its record and its issues show."""
    prepared: tuple[str, Path] | None = None

    def at(self, sha: str) -> Path:
        """Check out `sha` with its own environment, and return that environment's interpreter."""
        if self.prepared is None or self.prepared[0] != sha:
            self.prepared = None
            replace(self.run, commit=sha).checkout(self.path)
            self.prepared = sha, self.prepare(self.path)
        return self.prepared[1]

    def say(self, text: str) -> None:
        print(text, flush=True)
        with self.log.open("a", encoding="utf-8") as log:
            log.write(f"\n{text}\n")

    def pytest(self, sha: str, group: Group, roots: Sequence[str], wanted: set[str] | None) -> pytest_watch.Result:
        """Run `group` at `sha` over `roots`, only the `wanted` node IDs when given."""
        python = self.at(sha)
        configure_native_threads()
        root = lease_root()
        scratch = Path(tempfile.mkdtemp(prefix="pytest-", dir=root))
        command = [
            str(python), *pytest_command(["--continue-on-collection-errors"], collection_roots=roots, group=group)[1:],
        ]
        start = Pressure.now()
        with self.log.open("a", encoding="utf-8") as log:
            log.write(f"\n$ {' '.join(command)}\n")
            result = pytest_watch.run(
                command, cwd=self.path, env=lease_environment(root, scratch), output=log, wanted=wanted
            )
        self.runs.append(
            PytestRun(
                sha, group, None if wanted is None else sorted(wanted), result.returncode, sorted(result.failed),
                result.did_not_finish, [ending.reason for ending in result.endings], start, Pressure.now(),
            )
        )
        return result

    def failing(self, sha: str, failures: Iterable[Failure]) -> set[Failure]:
        """Which of `failures` fail at `sha`, run without the rest of the suite. A test absent at `sha` does not fail
        there; one whose file does not collect does."""
        self.at(sha)
        still = set()
        for group in GROUPS:
            wanted = {failure.nodeid for failure in failures if failure.group == group}
            roots = sorted({nodeid.split("::")[0] for nodeid in wanted if (self.path / nodeid.split("::")[0]).exists()})
            if not roots:
                continue
            result = self.pytest(sha, group, roots, wanted)
            failed = result.failed | result.did_not_finish.keys()
            still |= {
                Failure(group, nodeid) for nodeid in wanted
                if not result.finished or nodeid in failed or nodeid.split("::")[0] in failed
            }
        return still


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


Cause = Merge | Unexplained | Flaky | OneRun
CAUSES: dict[str, type[Cause]] = {"merge": Merge, "unexplained": Unexplained, "flaky": Flaky, "run": OneRun}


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
    head: str
    outcome: str
    started_at: str
    wall_seconds: float = 0.0
    stands_on: str | None = None
    """The green ancestor whose result a skipped run takes."""
    last_green: str | None = None
    group_exit_codes: dict[str, int | None] = field(default_factory=dict)
    known: list[Failure] = field(default_factory=list)
    not_reproduced: list[Failure] = field(default_factory=list)
    """The tests that failed in the whole run and passed the first time they were rerun."""
    intermittent: list[Failure] = field(default_factory=list)
    """The tests whose reruns had mixed results."""
    blamed: dict[str, list[Failure]] = field(default_factory=dict)
    unattributed: list[Failure] = field(default_factory=list)
    unsettled: list[Failure] = field(default_factory=list)
    """Timed tests left to the next run, which was requested while this one waited for the machine to be quiet."""
    filed: list[str] = field(default_factory=list)
    commented: list[str] = field(default_factory=list)
    closed: list[str] = field(default_factory=list)
    sessions: dict[str, str] = field(default_factory=dict)
    runs: list[PytestRun] = field(default_factory=list)
    stuck_exits: dict[str, str] = field(default_factory=dict)
    """By group whose tests all finished in a process that then did not exit, its stacks."""


@dataclass(frozen=True)
class Past:
    """What an earlier run's record says of its tests."""

    finished: frozenset[str]
    failed: frozenset[Failure]
    not_reproduced: frozenset[Failure]

    @classmethod
    def from_json(cls, data: dict) -> Past:
        def tests(items: Iterable[dict]) -> frozenset[Failure]:
            return frozenset(Failure(item["group"], item["nodeid"]) for item in items)

        lists = [data.get(name, []) for name in ("known", "not_reproduced", "intermittent", "unattributed", "unsettled")]
        return cls(
            frozenset(group for group, code in data["group_exit_codes"].items() if code in pytest_watch.FINISHED),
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


def _ended(group: Group) -> Failure:
    return Failure(group, f"<{group} session ended without results>")


def _did_not_exit(group: Group) -> Failure:
    return Failure(group, f"<{group} session did not exit>")


def _is_session(failure: Failure) -> bool:
    return failure.nodeid.startswith("<")


def _evidence(tests: Iterable[Failure], runs: Iterable[PytestRun]) -> str:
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


def develop_run(
    run: Run,
    *,
    ledger: Ledger,
    memo_dir: Path | None = None,
    prepare: Prepare = declared_environment,
) -> RunRecord:
    """Test `run`'s commit whole, and reconcile the findings with what it observed, as the module says.

    State (the checkout, logs, run records, the findings) lives in the job's state directory; green memos are
    full_suite's.
    """
    started = time.perf_counter()
    repo, state_dir, head_sha = run.root, run.job.state, run.commit
    memo_dir = memo_dir or Path(
        os.environ.get("FEEDBAX_FULL_SUITE_MEMO_DIR", str(shared_cache_root(repo) / "full_suite_memo"))
    )
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    past = past_runs(state_dir / "runs")
    run_dir = new_run_folder(state_dir / "runs", f"{stamp}-{head_sha[:9]}")
    record = RunRecord(head=head_sha, outcome="green", started_at=stamp)
    checkout = Checkout(run, state_dir / "checkout", prepare, run_dir / "pytest.log", record.runs)
    findings = Findings.load(state_dir / "findings.json")
    findings.open = [finding for finding in findings.open if ledger.is_open(finding.issue)]
    findings.save()

    run.checkout(checkout.path)
    fingerprint = build_fingerprint(checkout.path, suite_profile="core", runner_args=xdist_args())
    history = first_parent_history(repo, head_sha, WALK_LIMIT + 1)
    green = green_index(history, memo_dir, fingerprint)
    if green is not None:
        record.last_green = history[green].sha
    failures: set[Failure] = set()
    finished: set[Group]
    collected: dict[Group, set[str]] = {}
    if has_green_memo(memo_dir, fingerprint):
        record.outcome = "skipped"
        finished = set(GROUPS)
    elif green is not None and _reads_nothing_new(checkout.path, history[green]):
        record.outcome, record.stands_on = "skipped", history[green].sha
        finished = set(GROUPS)
        write_green_memo(memo_dir, fingerprint, [])
    else:
        finished = set()
        for group in GROUPS:
            result = checkout.pytest(head_sha, group, ["tests"], None)
            record.group_exit_codes[group] = result.returncode
            found = {Failure(group, nodeid) for nodeid in result.failed | result.did_not_finish.keys()}
            if result.finished:
                finished.add(group)
                collected[group] = set(result.collected)
            elif result.returncode is None or not found:
                found.add(_ended(group))
            if result.stuck_exit is not None:
                found.add(_did_not_exit(group))
                record.stuck_exits[group] = f"{result.stuck_exit.reason}:\n\n```\n{result.stuck_exit.stacks[:STACKS_SHOWN]}\n```"
            failures |= found
        if failures:
            record.outcome = "red"
        elif fingerprint.memo_allowed:
            write_green_memo(memo_dir, fingerprint, [])
    _leave_passing(findings, failures, finished, head_sha, ledger, record)
    _end_intermittent(findings, failures, past, collected, ledger, record)
    if failures:
        _follow_up(findings, ledger, record)
        unknown = failures - findings.known()
        record.known = sorted(failures - unknown)
        timed = {failure for failure in unknown if failure.group == "timed"}
        if unknown - timed:
            attribute(record, history, green, unknown - timed, checkout.failing, past, findings, ledger)
        if timed:
            try:
                quiet = when_quiet(run, checkout.failing, checkout.say)
                attribute(record, history, green, timed, quiet, past, findings, ledger)
            except LaterMerge:
                record.unsettled = sorted(timed)
                checkout.say("Left the timed failures to the run a later merge has requested.")
        file_one_run(record, past, findings, ledger)
    record.wall_seconds = round(time.perf_counter() - started, 1)
    (run_dir / "record.json").write_text(json.dumps(asdict(record), indent=2) + "\n", encoding="utf-8")
    return record


def _reads_nothing_new(checkout: Path, green: Commit) -> bool:
    """Whether no Python test reads what changed from `green` to the commit at `checkout`."""
    gate = python_gate(checkout, green.sha)
    return gate["scope"] == "none" and not gate["changed"]


Repeat = Callable[[str, set[Failure]], set[Failure]]
"""Runs tests at a commit, without the rest of the suite; which of them failed."""


class LaterMerge(Exception):
    """A later merge requested a run while this one waited for the machine to be quiet."""


def when_quiet(
    run: Run, repeat: Repeat, say: Callable[[str], None], load: Callable[[], float] = lambda: os.getloadavg()[0]
) -> Repeat:
    """`repeat`, each time only once the one-minute load average is below half the machine's cores."""
    limit = (os.cpu_count() or 1) / 2

    def repeat_when_quiet(sha: str, tests: set[Failure]) -> set[Failure]:
        if (now := load()) >= limit:
            say(f"Waiting to repeat {len(tests)} timed tests until the load average, {now:.1f}, is below {limit:.1f}.")
            while load() >= limit:
                if run.wait(QUIET_SECONDS) is Wake.REQUEST:
                    raise LaterMerge
        return repeat(sha, tests)

    return repeat_when_quiet


def new_run_folder(runs: Path, name: str) -> Path:
    """Make run folder `name`, whose names sort by start time, and remove those past `KEPT_RUNS` of each kind."""
    folder = runs / name
    folder.mkdir(parents=True, exist_ok=True)
    tested = {path.parent for path in runs.glob("*/pytest.log")}
    folders = sorted(runs.iterdir(), reverse=True)
    for kind in ([old for old in folders if old in tested], [old for old in folders if old not in tested]):
        for old in kind[KEPT_RUNS:]:
            shutil.rmtree(old)
    return folder


def _leave_passing(
    findings: Findings, failures: set[Failure], finished: set[Group], head: str, ledger: Ledger, record: RunRecord
) -> None:
    """Remove from each finding but an intermittent one the tests that passed in a finished group, and close the
    findings left with none."""
    for finding in list(findings.open):
        if isinstance(finding.cause, Flaky):
            continue
        finding.tests = [test for test in finding.tests if test in failures or test.group not in finished]
        if not finding.tests:
            ledger.close(finding.issue, f"The develop run passed this issue's tests on {head}.")
            findings.open.remove(finding)
            record.closed.append(finding.issue)
        findings.save()


def _end_intermittent(
    findings: Findings, failures: set[Failure], past: Sequence[Past], collected: dict[Group, set[str]],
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
            case Flaky() | OneRun():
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
    """Run the develop run as `job` at develop's head in `root`, unless a run of it is already going."""
    return post_merge.serve(job, root, lambda run: _report(develop_run(run, ledger=ledger, memo_dir=memo_dir, prepare=prepare)))


def _report(record: RunRecord) -> None:
    print(json.dumps(asdict(record), indent=2), flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    """`python -m scripts.develop_run trigger|serve [--project feedbax]`, from the repository.

    `trigger` is the post-merge entry: on the root checkout at develop it records the merge and starts `serve`.
    `serve` runs the develop run, printing its record; it exits 2 when pytest would not be admitted, 1 when the
    run itself failed (filed in the ledger), and 0 otherwise, red tests included, which it reconciles itself.
    """
    parser = argparse.ArgumentParser(description="Run both test groups whole on the head of develop and attribute failures.")
    parser.add_argument("command", choices=("trigger", "serve"))
    parser.add_argument("--project", default="feedbax", help="The repository's Mandible project.")
    args = parser.parse_args(argv)
    if args.command == "trigger":
        post_merge.trigger(JOB, Path.cwd())
        return 0
    if "admit_pytest" not in os.environ.get("PYTEST_PLUGINS", "") and "ADMIT_LEASE" not in os.environ:
        print(f"develop run: pytest is not admitted; start it as {shlex.join(SERVE)}", file=sys.stderr)
        return 2
    result = serve(JOB, post_merge.repository(Path.cwd()), MandibleLedger(args.project, post_merge.repository(Path.cwd())))
    return 1 if isinstance(result, post_merge.Failed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
