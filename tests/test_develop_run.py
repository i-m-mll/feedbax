from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import full_suite, post_merge, test_costs
from scripts.develop_run import (
    KEPT_RUNS, Checkout, Commit, Failure, Finding, Findings, Flaky, Origin, Refused, RunRecord, Started, Told,
    agents_active, attribute, develop_run, follow, new_run_folder, settle, whole_asked,
)
from scripts.post_merge import Job, Run, Wake, trigger
from scripts.pytest_watch import Ending, Result
from tests.support.git_fixtures import fixture_git_environment, run_fixture_git
from tests.support.host import wait_until

REPOSITORY = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def quiet_machine_and_passing_studio(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A machine quiet enough for the timed group, and Studio browser runs that pass; the tiers they ran."""
    tiers: list[str] = []

    def passing(self, sha, tier, wanted):
        tiers.append(tier)
        return Result(0)

    monkeypatch.setattr("scripts.develop_run.machine_load", lambda: 0.0)
    monkeypatch.setattr(Checkout, "studio", passing)
    return tiers


@dataclass
class Issue:
    title: str
    priority: str
    caused_by: tuple[str, ...]
    body: str = ""
    open: bool = True
    comments: list[str] = field(default_factory=list)


@dataclass
class FakeLedger:
    """Mandible and agent-spawn in memory. `reaches` gives the current reach of every message to a request."""

    origins: dict[str, Origin] = field(default_factory=dict)
    reaches: dict[str, str] = field(default_factory=dict)
    issues: dict[str, Issue] = field(default_factory=dict)
    told: list[str] = field(default_factory=list)
    sessions: list[str] = field(default_factory=list)
    refuse: bool = False

    def origin(self, commit: Commit) -> Origin | None:
        return self.origins.get(commit.sha)

    def file_issue(self, title: str, body: str, priority: str, caused_by: Sequence[str]) -> str:
        issue = f"i{len(self.issues):06d}"
        self.issues[issue] = Issue(title, priority, tuple(caused_by), body)
        return issue

    def comment(self, issue: str, body: str) -> None:
        self.issues[issue].comments.append(body)

    def naming(self, test: str) -> str | None:
        return next((issue for issue in sorted(self.open_issues()) if test in self.issues[issue].title), None)

    def is_open(self, issue: str) -> bool:
        return self.issues[issue].open

    def close(self, issue: str, body: str) -> None:
        self.comment(issue, body)
        self.issues[issue].open = False

    def tell(self, request: str, text: str) -> Told:
        self.told.append(request)
        return Told(request, f"agent:fake:{request}", self.reaches[request])

    def reach(self, message: str) -> str:
        return self.reaches[message]

    def start_session(self, label: str, prompt: str) -> Started | Refused:
        if self.refuse:
            return Refused("the app is not running")
        self.sessions.append(label)
        return Started(f"agent:fake:session{len(self.sessions)}")

    def open_issues(self) -> set[str]:
        return {issue for issue, state in self.issues.items() if state.open}


HOST_TEST = """import pytest
from host import answer


@pytest.mark.real_process
def test_host_answers():
    assert answer() == 42
"""


def commit_files(repo: Path, files: dict[str, str], message: str) -> None:
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text, encoding="utf-8")
    run_fixture_git(repo, "add", "-A")
    run_fixture_git(repo, "commit", "-q", "-m", message)


def merge(repo: Path, branch: str, files: dict[str, str], title: str, at: float | None = None) -> str:
    """Merge a branch that changes `files` into develop, landing at `at` when given."""
    run_fixture_git(repo, "checkout", "-q", "-b", branch, "develop")
    commit_files(repo, files, title)
    run_fixture_git(repo, "checkout", "-q", "develop")
    env = fixture_git_environment() | ({} if at is None else {"GIT_COMMITTER_DATE": f"{int(at)} +0000"})
    subprocess.run(
        ["git", "-C", str(repo), "merge", "-q", "--no-ff", "-m", f"Merge {branch}: {title}", branch],
        env=env, check=True, capture_output=True,
    )
    return run_fixture_git(repo, "rev-parse", "HEAD").strip()


NIGHT = date(2030, 1, 14)


def at(days: int, hour: int, minute: int = 0) -> float:
    """A local time `days` after the first day of the tests' nights."""
    return datetime.combine(NIGHT + timedelta(days=days), time(hour, minute)).timestamp()


def started(record: RunRecord) -> float:
    return datetime.strptime(record.started_at, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC).timestamp()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("FEEDBAX_FULL_SUITE_DISABLE_XDIST", "1")
    repo = tmp_path / "repo"
    repo.mkdir()
    run_fixture_git(repo, "init", "-q", "-b", "develop")
    commit_files(
        repo,
        {
            ".gitignore": ".pytest_cache/\n__pycache__/\n",
            "pytest.ini": "[pytest]\npythonpath = .\nmarkers =\n    real_process\n    optional_mjx\n",
            "host.py": "def answer():\n    return 42\n",
            "tests/test_core.py": "def test_core():\n    assert True\n",
            "tests/test_host.py": HOST_TEST,
        },
        "Start",
    )
    return repo


def touch(repo: Path) -> None:
    """Commit a change to develop that a test reads and that changes no test's outcome, so that a pass runs again."""
    count = len(list(repo.glob("pad*.py")))
    commit_files(repo, {f"pad{count}.py": ""}, "Pad")


class Runner:
    """Develop runs of `repo`'s develop head, counting the commits each one checks out."""

    def __init__(self, repo: Path, tmp_path: Path, ledger: FakeLedger) -> None:
        self.repo, self.tmp_path, self.ledger, self.checkouts = repo, tmp_path, ledger, 0
        self.job = Job("Develop run", tmp_path / "state", ())
        self.clock = [0.0]

    def prepare(self, _: Path) -> Path:
        self.checkouts += 1
        return Path(sys.executable)

    def run(self) -> Run:
        return Run(self.job, self.repo, run_fixture_git(self.repo, "rev-parse", "develop").strip())

    def __call__(self, pass_kind: str = "whole") -> RunRecord:
        self.checkouts = 0
        return develop_run(
            self.run(), pass_kind, ledger=self.ledger, memo_dir=self.tmp_path / "memo", prepare=self.prepare,  # type: ignore[arg-type]
        )

    def follow(
        self, now: float, *, stop: float = float("inf"), active: Callable[[float], bool] = lambda _: False,
    ) -> tuple[list[RunRecord], list[float]]:
        """The passes `follow` runs at develop's head from `now`, with agents active as `active` says, and the waits that
        a later merge would end, which one ends once the clock reaches `stop`."""
        self.clock[0], waits = now, []

        def wait(seconds: float) -> Wake:
            waits.append(seconds)
            self.clock[0] += seconds
            return Wake.REQUEST if self.clock[0] >= stop else Wake.TIMEOUT

        def sleep(seconds: float) -> None:
            self.clock[0] += seconds

        records = follow(
            self.run(), ledger=self.ledger, memo_dir=self.tmp_path / "memo", prepare=self.prepare,
            now=lambda: self.clock[0], wait=wait, sleep=sleep, active=active,
        )
        return records, waits


FLAKY_TEST = """import os


def test_alone_only():
    assert "FEEDBAX_PYTEST_WANTED" in os.environ
"""


@pytest.mark.real_process("The develop run starts pytest in its own checkout of a repository, as it does on develop.")
def test_an_unexplained_failure_and_a_flaky_test_each_keep_one_issue_and_get_one_session(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scripts.develop_run.WALK_LIMIT", 1)
    commit_files(repo, {"tests/test_broken.py": "def test_broken():\n    assert False\n", "tests/test_flaky.py": FLAKY_TEST}, "Add tests")
    merge(repo, "feature/docs", {"README.md": "Docs\n"}, "Add docs")
    ledger = FakeLedger(refuse=True)
    run = Runner(repo, tmp_path, ledger)

    run()
    costs = json.loads((tmp_path / "state" / "test-costs.json").read_text())
    assert set(costs["tests"]) == {"tests/test_broken.py::test_broken", "tests/test_core.py::test_core", "tests/test_flaky.py::test_alone_only"}
    by_priority = {state.priority: issue for issue, state in ledger.issues.items()}
    broken, one_run = by_priority["urgent"], by_priority["normal"]
    assert len(ledger.issues) == 2 and ledger.sessions == [] and len(ledger.issues[broken].comments) == 1

    ledger.refuse = False
    touch(repo)
    run()
    [flaky] = ledger.open_issues() - {broken}
    assert ledger.issues[flaky].priority == "high" and not ledger.issues[one_run].open
    assert ledger.sessions == [f"develop-run {broken}"] and run.checkouts == 1

    ledger.issues[broken].open = False
    touch(repo)
    run()
    [refiled] = ledger.open_issues() - {flaky}
    assert ledger.issues[refiled].priority == "urgent"
    assert sorted(ledger.sessions[1:]) == sorted([f"develop-run {refiled}", f"develop-run {flaky}"])

    before = json.loads((tmp_path / "state" / "test-costs.json").read_text())["head"]
    commit_files(repo, {"tests/test_broken.py": "def test_broken():\n    assert True\n"}, "Fix the test")
    run()
    assert ledger.open_issues() == {flaky} and len(ledger.issues) == 4
    crossed = json.loads((tmp_path / "state" / "test-costs.json").read_text())["crossed"]
    assert (crossed["since"], crossed["merges"]) == (before, [])


@pytest.mark.real_process("The develop run starts pytest in its own checkout of a repository, as it does on develop.")
def test_a_merge_finding_tells_its_request_and_starts_one_session_when_nobody_reads_it(repo: Path, tmp_path: Path) -> None:
    commit_files(
        repo,
        {f"{name}.py": "X = 1\n" for name in "abc"}
        | {f"tests/test_{name}.py": f"from {name} import X\n\n\ndef test_{name}():\n    assert X == 1\n" for name in "abc"},
        "Add modules",
    )
    ended, pending, unrequested = (merge(repo, f"feature/{name}", {f"{name}.py": "X = 2\n"}, f"Change {name}") for name in "abc")
    merge(repo, "feature/docs", {"README.md": "Docs\n"}, "Add docs")
    ledger = FakeLedger(
        origins={ended: Origin(("ia",), "ra"), pending: Origin(("ib",), "rb")}, reaches={"ra": "ended", "rb": "not_woken"},
    )
    run = Runner(repo, tmp_path, ledger)

    record = run()
    assert set(record.blamed) == {ended, pending, unrequested}
    assert sorted(state.caused_by for state in ledger.issues.values()) == [(), ("ia",), ("ib",)]
    assert {state.priority for state in ledger.issues.values()} == {"urgent"}
    assert ledger.told == ["ra", "rb"] or ledger.told == ["rb", "ra"]
    by_cause = {state.caused_by: issue for issue, state in ledger.issues.items()}
    assert sorted(ledger.sessions) == sorted([f"develop-run {by_cause[('ia',)]}", f"develop-run {by_cause[()]}"])

    touch(repo)
    run()
    assert len(ledger.issues) == 3 and len(ledger.told) == 2 and run.checkouts == 1
    assert ledger.sessions[2:] == [f"develop-run {by_cause[('ib',)]}"]

    touch(repo)
    run()
    assert len(ledger.told) == 2 and len(ledger.sessions) == 3


SERVE = """
import subprocess
import sys
from pathlib import Path
sys.path.insert(0, {repository!r})
from scripts import develop_run, post_merge
from tests.support.host import wait_until

state, memo, events, gate = (Path(arg) for arg in sys.argv[1:5])


def note(line):
    with events.open("a") as output:
        output.write(line + "\\n")


class Ledger:
    def file(self, title, body):
        note("filed " + title)


def prepare(checkout):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    note(f"prepare {{checkout}} {{commit}}")
    wait_until(gate.exists)
    return Path(sys.executable)


develop_run._reads_new = lambda *_: False
develop_run.Checkout.studio = lambda self, sha, tier, wanted: develop_run.pytest_watch.Result(0)
job = post_merge.Job("Develop run", state, (sys.executable, *sys.argv), Ledger(), state / "hooks.jsonl")
develop_run.serve(job, Path.cwd(), None, memo_dir=memo, prepare=prepare)
"""


@pytest.mark.real_process(
    "Triggers start detached develop runs, and a merge that lands during one must start exactly one more."
)
def test_merges_to_develop_run_in_the_private_checkout_and_one_run_follows_those_during_a_run(
    repo: Path, tmp_path: Path
) -> None:
    script, state, events, gate = tmp_path / "serve.py", tmp_path / "state", tmp_path / "events", tmp_path / "gate"
    script.write_text(SERVE.format(repository=str(REPOSITORY)))
    job = Job(
        "Develop run", state, (sys.executable, str(script), str(state), str(tmp_path / "memo"), str(events), str(gate)),
        hooks=state / "hooks.jsonl",
    )
    root_before = run_fixture_git(repo, "status", "--porcelain")

    first = merge(repo, "feature/a", {"a.py": "a = 1\n"}, "Add a")
    assert post_merge.record(repo, job.hooks)
    assert trigger(job, repo)
    wait_until(lambda: events.exists())
    assert events.read_text().split() == ["prepare", str(state / "checkout"), first]
    second = merge(repo, "feature/b", {"b.py": "b = 1\n"}, "Add b")
    assert post_merge.record(repo, job.hooks)
    assert trigger(job, repo)
    third = merge(repo, "feature/c", {"c.py": "c = 1\n"}, "Add c")
    assert post_merge.record(repo, job.hooks)
    assert trigger(job, repo)
    gate.touch()

    runs = state / "runs"
    wait_until(lambda: len(list(runs.glob("*/record.json"))) == 2)
    wait_until(lambda: subprocess.run(["pgrep", "-f", str(script)], capture_output=True).returncode == 1)
    assert [line.split()[-1] for line in events.read_text().splitlines()] == [first, third]
    heads = sorted(json.loads(path.read_text())["head"] for path in runs.glob("*/record.json"))
    assert heads == sorted([first, third]) and second not in heads
    assert run_fixture_git(state / "checkout", "rev-parse", "HEAD").strip() == third
    assert run_fixture_git(repo, "status", "--porcelain") == root_before



def test_folders_of_runs_that_tested_nothing_do_not_push_out_those_that_did(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    tested = [f"20261201T{n:04d}00Z-abc" for n in range(KEPT_RUNS + 1)]
    skipped = [f"20261202T{n:04d}00Z-abc" for n in range(KEPT_RUNS)]
    for name in tested + skipped:
        (runs / name).mkdir(parents=True)
    for name in tested:
        (runs / name / "pytest.log").write_text("log")
    new_run_folder(runs, "20261203T000000Z-def")
    assert sorted(entry.name for entry in runs.iterdir()) == [*tested[1:], *skipped[1:], "20261203T000000Z-def"]


@pytest.fixture
def pytests(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The groups the develop run started, each of which passes without starting a process."""
    started: list[str] = []

    def passing(self, sha, group, roots, wanted, leave_out=None):
        started.append(group if leave_out is None else f"{group} quick tier")
        return Result(returncode=0)

    monkeypatch.setattr(Checkout, "pytest", passing)
    return started


def test_merges_that_no_python_test_reads_stand_on_the_last_green_run(repo: Path, tmp_path: Path, pytests: list[str]) -> None:
    commit_files(repo, {"uv.lock": "lock\n"}, "Lock")
    run = Runner(repo, tmp_path, FakeLedger())
    prose = merge(repo, "feature/early", {"AGENTS.md": "Early.\n"}, "Say it early")
    assert run().outcome == "green" and pytests, "no ancestor was green, so the run had nothing to stand on"

    pytests.clear()
    for text in ("One.\n", "Two.\n"):
        merge(repo, f"feature/{text[:3]}", {"AGENTS.md": text}, "Say it")
        record = run()
        assert (record.outcome, record.stands_on, run.checkouts, pytests) == ("skipped", prose, 0, [])
        prose = record.head

    merge(repo, "feature/code", {"feedbax/core.py": "VALUE = 1\n"}, "Change the code")
    assert run().outcome == "green" and pytests


def test_a_merge_that_no_test_reads_after_a_red_pass_starts_neither_pass_and_leaves_the_findings(
    suite: Suite, repo: Path
) -> None:
    suite.whole, suite.rerun = {CORE}, lambda sha, wanted: wanted
    assert (suite.run("first").outcome, suite.run("whole").outcome) == ("red", "red")
    issues = {issue: (state.open, len(state.comments)) for issue, state in suite.ledger.issues.items()}
    head = run_fixture_git(repo, "rev-parse", "HEAD")
    merge(repo, "feature/prose", {"AGENTS.md": "Prose.\n", "docs/notes.md": "Notes.\n"}, "Say it", at=at(0, 13))
    calls, suite.run.checkouts = suite.reruns, 0

    records, waits = suite.run.follow(at(0, 14))
    assert [(record.outcome, record.stands_on) for record in records] == [("skipped", head)] and waits == []
    assert suite.reruns == calls and suite.run.checkouts == 0
    assert {issue: (state.open, len(state.comments)) for issue, state in suite.ledger.issues.items()} == issues


def test_a_session_that_did_not_exit_is_filed_with_its_stacks_and_its_results_stand(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ending = Ending("its session finished 30 s ago and the process did not exit", "Thread 1: left_behind")
    monkeypatch.setattr(
        Checkout, "pytest",
        lambda self, sha, group, roots, wanted, leave_out=None: Result(0, stuck_exit=ending if group == "in-process" else None),
    )
    ledger = FakeLedger()
    record = Runner(repo, tmp_path, ledger)()
    assert record.outcome == "red" and set(record.group_exit_codes.values()) == {0}
    [issue] = ledger.issues.values()
    assert "did not exit" in issue.title and "left_behind" in issue.body


HISTORY = [Commit(sha, sha, (), f"Merge {sha}: x") for sha in ("head", "parent", "grandparent")]
TEST = Failure("in-process", "tests/test_a.py::test_it[1]")


class Script:
    """Answers each repeat of `TEST` at a commit from a string such as "FFP", and keeps the order of the repeats."""

    def __init__(self, **outcomes: str) -> None:
        self.outcomes = {sha: iter(text) for sha, text in outcomes.items()}
        self.order: list[str] = []

    def __call__(self, sha: str, tests: set[Failure]) -> set[Failure]:
        self.order.append(sha)
        return tests if next(self.outcomes[sha]) == "F" else set()


@pytest.mark.parametrize(("outcomes", "blamed"), [
    ({"head": "FFF", "parent": "PPP"}, "head"),
    ({"head": "FFF", "parent": "FFF", "grandparent": "PPP"}, "parent"),
    ({"head": "P"}, None),
    ({"head": "FFP", "parent": "PPP"}, None),
    ({"head": "FP", "parent": "PPP"}, None),
    ({"head": "F", "parent": "PPF"}, None),
    ({"head": "F", "parent": "PF"}, None),
])
def test_a_merge_is_blamed_only_when_every_run_on_it_fails_and_every_run_on_its_parent_passes(
    outcomes: dict[str, str], blamed: str | None
) -> None:
    script = Script(**outcomes)
    verdicts = settle(HISTORY, None, {TEST}, script)
    assert verdicts.blamed == ({blamed: {TEST}} if blamed else {})
    assert verdicts.intermittent | verdicts.not_reproduced == (set() if blamed else {TEST}) and not verdicts.unexplained
    if blamed:
        assert script.order[-1] == blamed and script.order.count(blamed) == 3


def test_a_test_that_fails_to_the_end_of_the_walk_is_unexplained_unless_it_passed_at_a_green_commit() -> None:
    assert settle(HISTORY, None, {TEST}, Script(head="F", parent="F", grandparent="F")).unexplained == {TEST}
    assert settle(HISTORY, 1, {TEST}, Script(head="F", parent="F")).intermittent == {TEST}


def test_an_intermittent_failure_an_open_issue_names_is_commented_there_and_files_nothing(tmp_path: Path) -> None:
    ledger = FakeLedger()
    known = ledger.file_issue("`test_it` misses changes under load", "", "normal", ())
    findings = Findings(tmp_path / "findings.json", [])
    attribute(RunRecord("head", "red", ""), HISTORY, None, {TEST}, Script(head="FFP", parent="PPP"), [], findings, ledger)
    assert list(ledger.issues) == [known] and len(ledger.issues[known].comments) == 1
    assert ledger.told == ledger.sessions == []
    assert findings.open == [], "the develop run would close an issue it did not file"


def test_a_blamed_merge_is_filed_and_its_session_told_although_an_open_issue_names_the_test(tmp_path: Path) -> None:
    ledger = FakeLedger(origins={"head": Origin(("ia",), "ra")}, reaches={"ra": "delivered"})
    known = ledger.file_issue("`test_it` misses changes under load", "", "normal", ())
    findings = Findings(tmp_path / "findings.json", [])
    attribute(RunRecord("head", "red", ""), HISTORY, None, {TEST}, Script(head="FFF", parent="PPP"), [], findings, ledger)
    [filed] = set(ledger.issues) - {known}
    assert ledger.issues[filed].priority == "urgent" and ledger.told == ["ra"]
    assert len(ledger.issues[known].comments) == 1
    [finding] = Findings.load(findings.path).open
    assert (finding.issue, finding.tests) == (filed, [TEST])


class Suite:
    """A repository whose whole runs fail `whole`, and whose reruns at a commit fail what `rerun` answers."""

    def __init__(self, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.ledger = FakeLedger()
        self.run = Runner(repo, tmp_path, self.ledger)
        self.findings = Findings(tmp_path / "state" / "findings.json", [])
        self.runs = tmp_path / "state" / "runs"
        self.whole: set[str] = set()
        self.collected: list[str] = []
        self.rerun = lambda sha, wanted: set()
        self.reruns = 0
        self.start = run_fixture_git(repo, "rev-parse", "HEAD")
        touch(repo)

        def scripted(_, sha, group, roots, wanted, leave_out=None):
            if group != "in-process":
                return Result(0)
            self.reruns += wanted is not None
            failed = set(self.whole) if wanted is None else self.rerun(sha, wanted)
            return Result(int(bool(failed)), collected=self.collected, failed=failed)

        monkeypatch.setattr(Checkout, "pytest", scripted)

    def intermittent(self, *nodeids: str) -> str:
        """An open intermittent finding of `nodeids`, and its issue."""
        issue = self.ledger.file_issue(f"`{nodeids[0]}` fails intermittently", "", "high", ())
        self.findings.open.append(Finding(Flaky(), issue, [Failure("in-process", nodeid) for nodeid in nodeids]))
        self.findings.save()
        return issue

    def past(self, age: int, *failed: str) -> None:
        """A finished run `age` runs before the next one, in which `failed` failed."""
        folder = self.runs / f"20200101T{999 - age:06d}Z-past"
        folder.mkdir(parents=True)
        tests = [{"group": "in-process", "nodeid": nodeid} for nodeid in failed]
        (folder / "record.json").write_text(json.dumps({"head": self.start, "outcome": "red", "group_exit_codes": {"in-process": 1}, "not_reproduced": tests}))

    def open(self) -> list[Finding]:
        return Findings.load(self.findings.path).open


@pytest.fixture
def suite(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Suite:
    return Suite(repo, tmp_path, monkeypatch)


CORE = "tests/test_core.py::test_core"


def test_a_regression_in_a_known_intermittent_test_blames_its_merge_and_leaves_the_intermittent_finding(
    suite: Suite, repo: Path
) -> None:
    broken = merge(repo, "feature/a", {"a.py": "a = 1\n"}, "Add a")
    old = suite.intermittent(CORE)
    suite.whole, suite.rerun = {CORE}, lambda sha, wanted: wanted if sha == broken else set()
    record = suite.run()
    assert set(record.blamed) == {broken}
    [finding] = suite.open()
    assert finding.issue != old and suite.ledger.issues[finding.issue].priority == "urgent"
    [comment] = suite.ledger.issues[old].comments
    assert finding.issue in comment


def test_a_mixed_rerun_of_a_known_intermittent_test_is_counted_on_its_issue_and_blames_nothing(suite: Suite, repo: Path) -> None:
    head = merge(repo, "feature/a", {"a.py": "a = 1\n"}, "Add a")
    old = suite.intermittent(CORE)
    answers = iter([True, True, False])
    suite.whole = {CORE}
    suite.rerun = lambda sha, wanted: wanted if sha == head and next(answers) else set()
    record = suite.run()
    assert record.blamed == {} and list(suite.ledger.issues) == [old]
    assert f"2 of 3 at {head[:9]}, 0 of 3 at" in suite.ledger.issues[old].comments[0]


@pytest.mark.parametrize("count", [2, 20, 200])
def test_one_runs_failures_that_pass_when_rerun_are_one_issue_after_one_rerun_and_close_when_they_pass(
    suite: Suite, repo: Path, count: int
) -> None:
    suite.whole = {f"tests/test_core.py::test_{n}" for n in range(count)}
    suite.run()
    [issue] = suite.ledger.issues.values()
    [finding] = suite.open()
    assert (issue.priority, len(finding.tests), suite.reruns, suite.ledger.sessions) == ("normal", count, 1, [])

    suite.whole = set()
    touch(suite.run.repo)
    suite.run()
    assert suite.open() == [] and not issue.open


def test_a_test_that_passes_when_rerun_in_a_second_run_gets_an_issue_of_its_own(suite: Suite) -> None:
    other = "tests/test_core.py::test_other"
    suite.past(1, CORE)
    suite.whole = {CORE, other}
    suite.run()
    assert sorted((state.priority, CORE in state.title) for state in suite.ledger.issues.values()) == [("high", True), ("normal", False)]
    assert {tuple(test.nodeid for test in finding.tests) for finding in suite.open()} == {(CORE,), (other,)}


@pytest.mark.parametrize(("age", "collected", "kept"), [
    (KEPT_RUNS - 1, [CORE], True),
    (KEPT_RUNS, [CORE], False),
    (1, ["tests/test_core.py::test_renamed"], False),
])
def test_an_intermittent_finding_ends_when_its_test_has_not_failed_in_30_runs_or_is_gone(
    suite: Suite, age: int, collected: list[str], kept: bool
) -> None:
    for past in range(1, KEPT_RUNS + 1):
        suite.past(past, *([CORE] if past == age else []))
    issue = suite.intermittent(CORE)
    suite.collected = collected
    suite.run()
    assert suite.ledger.issues[issue].open == kept and bool(suite.open()) == kept


def test_thirty_runs_without_a_failure_leave_nothing_to_ask_the_ledger(suite: Suite) -> None:
    for past in range(1, KEPT_RUNS + 1):
        suite.past(past)
    suite.run.ledger = None  # type: ignore[assignment]
    assert suite.run().outcome == "green" and suite.open() == []


def test_a_merge_starts_no_whole_pass_and_one_runs_each_night_once_no_agent_has_been_active(
    repo: Path, tmp_path: Path, pytests: list[str], quiet_machine_and_passing_studio: list[str]
) -> None:
    run = Runner(repo, tmp_path, FakeLedger())
    merge(repo, "feature/a", {"a.py": "a = 1\n"}, "Add a", at=at(0, 13))

    records, waits = run.follow(at(0, 14), stop=at(0, 14))
    assert [record.pass_kind for record in records] == ["first"] and waits == [at(1, 1) - at(0, 14)]
    assert (pytests, quiet_machine_and_passing_studio) == (["in-process quick tier"], ["iteration"])

    pytests.clear()
    records, _ = run.follow(at(0, 14), active=lambda moment: moment < at(1, 1, 20))
    assert [(record.pass_kind, started(record)) for record in records] == [("whole", at(1, 1, 20))]
    assert pytests == ["in-process", "real-process", "timed"] and quiet_machine_and_passing_studio[1:] == ["all"]

    merge(repo, "feature/b", {"b.py": "b = 1\n"}, "Add b", at=at(1, 2))
    records, waits = run.follow(at(1, 2))
    assert [(record.pass_kind, started(record)) for record in records] == [("first", at(1, 2)), ("whole", at(2, 1))]
    assert waits == [at(2, 1) - at(1, 2)], "the night's window had its whole pass"


def test_an_agent_active_during_a_whole_pass_holds_its_next_suite_and_the_window_ends_those_not_started(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = Runner(repo, tmp_path, FakeLedger())
    starts: list[tuple[str, float]] = []

    def suite(self, sha, group, roots, wanted, leave_out=None):
        if leave_out is None:
            starts.append((group, run.clock[0]))
            run.clock[0] += 3600 if group == "in-process" else 6 * 3600
        return Result(0)

    monkeypatch.setattr(Checkout, "pytest", suite)
    merge(repo, "feature/a", {"a.py": "a = 1\n"}, "Add a", at=at(0, 13))
    [_, whole], _ = run.follow(at(0, 14), active=lambda moment: at(1, 2) <= moment < at(1, 3))
    assert starts == [("in-process", at(1, 1)), ("real-process", at(1, 3))]
    assert set(whole.not_run) == {"timed", "studio"}


def test_nights_with_agents_active_throughout_run_no_whole_pass_and_keep_one_issue_until_a_whole_pass_finishes(
    repo: Path, tmp_path: Path, pytests: list[str]
) -> None:
    ledger = FakeLedger()
    run = Runner(repo, tmp_path, ledger)
    merge(repo, "feature/a", {"a.py": "a = 1\n"}, "Add a", at=at(0, 13))
    busy = lambda _: True  # noqa: E731

    records, _ = run.follow(at(0, 14), stop=at(1, 12), active=busy)
    assert [record.pass_kind for record in records] == ["first"]
    [issue] = ledger.issues.values()
    assert issue.priority == "high" and issue.open

    pytests.clear()
    assert run.follow(at(1, 14), stop=at(2, 12), active=busy)[0] == [] and pytests == []
    assert list(ledger.issues.values()) == [issue] and len(issue.comments) == 1

    records, _ = run.follow(at(2, 14))
    assert [(record.pass_kind, started(record)) for record in records] == [("whole", at(3, 1))] and not issue.open
    nights = [json.loads(path.read_text()) for path in (tmp_path / "state" / "runs").glob("*/record.json")]
    assert sorted(started(RunRecord(**night)) for night in nights if night["outcome"] == "not run") == [at(1, 1), at(2, 1)]


def test_a_whole_pass_asked_for_runs_at_once_whatever_the_hour_and_whoever_is_active(
    repo: Path, tmp_path: Path, pytests: list[str]
) -> None:
    run = Runner(repo, tmp_path, FakeLedger())
    merge(repo, "feature/a", {"a.py": "a = 1\n"}, "Add a", at=at(0, 13))
    whole_asked(run.job).parent.mkdir(parents=True)
    whole_asked(run.job).touch()
    records, waits = run.follow(at(0, 14), active=lambda _: True)
    assert [record.pass_kind for record in records] == ["first", "whole"] and waits == []
    assert "real-process" in pytests and not whole_asked(run.job).exists()


def test_an_agent_is_active_while_its_transcript_is_fresh_or_while_admit_holds_work_that_is_not_the_runs(
    tmp_path: Path,
) -> None:
    transcripts = [tmp_path / "projects", tmp_path / "sessions"]
    (tmp_path / "projects" / "project").mkdir(parents=True)
    (tmp_path / "projects" / "project" / "session.jsonl").write_text("{}\n")
    written = (tmp_path / "projects" / "project" / "session.jsonl").stat().st_mtime
    leases = tmp_path / "admit" / "leases.v3.json"
    assert agents_active(written + 60, transcripts, leases, own=())
    later = written + 16 * 60
    assert not agents_active(later, transcripts, leases, own=())

    leases.parent.mkdir()
    for holders in ({"leases": [{"pid": os.getpid()}], "waiters": []}, {"leases": [], "waiters": [{"pid": os.getpid()}]}):
        leases.write_text(json.dumps(holders))
        assert agents_active(later, transcripts, leases, own=())
        assert not agents_active(later, transcripts, leases, own={os.getpid()})


def test_a_failure_in_a_whole_pass_over_three_merges_is_blamed_on_the_merge_that_made_it(suite: Suite, repo: Path) -> None:
    suite.run()
    first, second, third = (merge(repo, f"feature/{name}", {f"{name}.py": "x = 1\n"}, f"Add {name}") for name in "abc")
    suite.whole = {CORE}
    suite.rerun = lambda sha, wanted: wanted if sha in (second, third) else set()
    record = suite.run()
    assert record.covers == [third, second, first] and set(record.blamed) == {second}


def test_an_admit_refusal_is_waited_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lease = iter([full_suite.ADMIT_REFUSED, full_suite.ADMIT_REFUSED, 0])
    monkeypatch.setattr(
        full_suite.subprocess, "run",
        lambda command, **_: subprocess.CompletedProcess(command, next(lease), json.dumps({"root": str(tmp_path)})),
    )
    assert full_suite.lease_root() == tmp_path

    runs = iter([Result(full_suite.ADMIT_REFUSED), Result(0, collected=["tests/test_a.py::test_a"])])
    monkeypatch.setattr("scripts.develop_run.pytest_watch.run", lambda *args, **kwargs: next(runs))
    checkout = Checkout(None, tmp_path, None, tmp_path / "log", [], tmp_path / "costs.json")  # type: ignore[arg-type]
    checkout.prepared = ("head", Path(sys.executable))
    assert checkout.pytest("head", "in-process", ["tests"], None, leave_out=[]).finished
    assert [run.returncode for run in checkout.runs] == [0]


def test_the_develop_run_holds_no_lease_while_its_suites_run_or_while_it_waits(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lease the run held while it waited for a whole pass would be killed at its time limit, and one held while the
    Studio browser runner ran would be booked at the runner's memory, which admit keeps after the runner ends. Each
    suite is admitted by the process that runs it."""
    holders: set[str] = set()
    held: dict[str, list[bool]] = {"pytest": [], "studio": [], "wait": []}
    run_command = subprocess.run

    def admit(command, *args, **kwargs):
        match command:
            case ["admit", "acquire", "--pid", pid, *_]:
                holders.add(pid)
                return subprocess.CompletedProcess(command, 0, json.dumps({"root": str(tmp_path)}))
            case ["admit", "release", "--pid", pid]:
                holders.discard(pid)
                return subprocess.CompletedProcess(command, 0)
        return run_command(command, *args, **kwargs)

    def pytest_run(*args, **kwargs):
        held["pytest"].append(bool(holders))
        return Result(0)

    def studio(self, sha, tier, wanted):
        held["studio"].append(bool(holders))
        return Result(0)

    monkeypatch.setattr(subprocess, "run", admit)
    monkeypatch.setattr("scripts.develop_run.pytest_watch.run", pytest_run)
    monkeypatch.setattr(Checkout, "studio", studio)
    runner = Runner(repo, tmp_path, FakeLedger())
    merge(repo, "feature/a", {"a.py": "a = 1\n"}, "Add a", at=at(0, 13))
    clock = [at(0, 14)]

    def wait(seconds: float) -> Wake:
        held["wait"].append(bool(holders))
        clock[0] += seconds
        return Wake.TIMEOUT

    records = follow(
        runner.run(), ledger=runner.ledger, memo_dir=tmp_path / "memo", prepare=runner.prepare, now=lambda: clock[0],
        wait=wait, active=lambda _: False,
    )
    assert [record.pass_kind for record in records] == ["first", "whole"]
    assert held == {"pytest": [False] * len(held["pytest"]), "studio": [False, False], "wait": [False]}
    assert held["pytest"]


def test_the_timed_group_waits_for_a_quiet_machine_and_runs_in_the_next_whole_pass_when_it_was_not(
    repo: Path, tmp_path: Path, pytests: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    run = Runner(repo, tmp_path, FakeLedger())
    monkeypatch.setattr("scripts.develop_run.QUIET_WAIT_SECONDS", 0)
    monkeypatch.setattr("scripts.develop_run.machine_load", lambda: 1000.0)
    record = run()
    assert "timed" not in pytests and set(record.not_run) == {"timed"} and record.outcome == "green"

    pytests.clear()
    monkeypatch.setattr("scripts.develop_run.machine_load", lambda: 0.0)
    touch(repo)
    record = run()
    assert "timed" in pytests and record.not_run == {}


SLOW = "tests/test_slow.py::test_slow"


def test_a_whole_profile_reports_unmarked_runtime_tests_as_one_finding_and_tells_a_merge_of_its_costly_tests(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = run_fixture_git(repo, "rev-parse", "HEAD").strip()
    test_costs.write(tmp_path / "state" / "test-costs.json", {"schema": test_costs.SCHEMA, "head": start, "tests": {CORE: 0.1}, "count": []})
    slow = merge(repo, "feature/slow", {"tests/test_slow.py": "def test_slow():\n    pass\n"}, "Add a slow test")
    ledger = FakeLedger(origins={slow: Origin(("is",), "rs")}, reaches={"rs": "delivered"})
    spawned = {"python3 -c": {"cpu_seconds": 0.5, "processes": 1, "runtime": True}, "git": {"cpu_seconds": 1.0, "processes": 1}}

    def profiled(self, sha, group, roots, wanted, leave_out=None):
        rows = {
            CORE: {"cpu_seconds": 0.1, "seconds": 0.1, "spawned_by_role": spawned},
            SLOW: {"cpu_seconds": 2.0, "seconds": 2.0, "spawned_by_role": {"git": spawned["git"]}},
        }
        profile = {"complete": True, "host_load_started": [1.0], "host_load_finished": [1.0], "tests": rows}
        self.profile.write_text(json.dumps(profile))
        return Result(0, collected=list(rows))

    monkeypatch.setattr(Checkout, "pytest", profiled)
    run = Runner(repo, tmp_path, ledger)
    record = run()
    assert record.over_limit == {slow: {SLOW: 2.0}} and ledger.told == ["rs"]
    assert record.unmarked == {CORE: 0.5}
    [unmarked] = ledger.issues
    assert ledger.sessions == []

    spawned.pop("python3 -c")
    merge(repo, "feature/code", {"feedbax/core.py": "VALUE = 1\n"}, "Change the code")
    run()
    assert not ledger.issues[unmarked].open and len(ledger.issues) == 1 and ledger.told == ["rs"]
