from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.develop_run import KEPT_RUNS, Commit, Origin, Refused, RunRecord, Started, Told, develop_run, new_run_folder
from scripts import post_merge
from scripts.post_merge import Job, Run, trigger
from tests.support.git_fixtures import run_fixture_git
from tests.support.host import wait_until

REPOSITORY = Path(__file__).resolve().parents[1]


@dataclass
class Issue:
    title: str
    priority: str
    caused_by: tuple[str, ...]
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
        self.issues[issue] = Issue(title, priority, tuple(caused_by))
        return issue

    def comment(self, issue: str, body: str) -> None:
        self.issues[issue].comments.append(body)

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


def merge(repo: Path, branch: str, files: dict[str, str], title: str) -> str:
    run_fixture_git(repo, "checkout", "-q", "-b", branch, "develop")
    commit_files(repo, files, title)
    run_fixture_git(repo, "checkout", "-q", "develop")
    run_fixture_git(repo, "merge", "-q", "--no-ff", "-m", f"Merge {branch}: {title}", branch)
    return run_fixture_git(repo, "rev-parse", "HEAD").strip()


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


class Runner:
    """Develop runs of `repo`'s develop head, counting the commits each one checks out."""

    def __init__(self, repo: Path, tmp_path: Path, ledger: FakeLedger) -> None:
        self.repo, self.tmp_path, self.ledger, self.checkouts = repo, tmp_path, ledger, 0

    def prepare(self, _: Path) -> Path:
        self.checkouts += 1
        return Path(sys.executable)

    def __call__(self) -> RunRecord:
        self.checkouts = 0
        head = run_fixture_git(self.repo, "rev-parse", "develop").strip()
        return develop_run(
            Run(Job("Develop run", self.tmp_path / "state", ()), self.repo, head), ledger=self.ledger,
            memo_dir=self.tmp_path / "memo", prepare=self.prepare,
        )


FLAKY_TEST = """import os


def test_alone_only():
    assert "FEEDBAX_DEVELOP_RUN_WANTED" in os.environ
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
    assert len(ledger.issues) == 2
    [broken] = [issue for issue, state in ledger.issues.items() if state.priority == "urgent"]
    [flaky] = [issue for issue, state in ledger.issues.items() if state.priority == "high"]
    assert ledger.sessions == [] and len(ledger.issues[broken].comments) == 1
    assert ledger.issues[flaky].comments == []

    ledger.refuse = False
    run()
    assert len(ledger.issues) == 2 and run.checkouts == 1
    assert sorted(ledger.sessions) == sorted([f"develop-run {broken}", f"develop-run {flaky}"])
    assert len(ledger.issues[flaky].comments) == 2

    ledger.issues[broken].open = False
    run()
    [refiled] = ledger.open_issues() - {flaky}
    assert ledger.issues[refiled].priority == "urgent"
    assert ledger.sessions[2:] == [f"develop-run {refiled}"]
    assert len(ledger.issues[flaky].comments) == 3

    commit_files(repo, {"tests/test_broken.py": "def test_broken():\n    assert True\n"}, "Fix the test")
    run()
    assert ledger.open_issues() == {flaky} and len(ledger.issues) == 3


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

    run()
    assert len(ledger.issues) == 3 and len(ledger.told) == 2 and run.checkouts == 1
    assert ledger.sessions[2:] == [f"develop-run {by_cause[('ib',)]}"]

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

    first = merge(repo, "feature/a", {"a.txt": "a\n"}, "Add a")
    assert post_merge.record(repo, job.hooks)
    assert trigger(job, repo)
    wait_until(lambda: events.exists())
    assert events.read_text().split() == ["prepare", str(state / "checkout"), first]
    second = merge(repo, "feature/b", {"b.txt": "b\n"}, "Add b")
    assert post_merge.record(repo, job.hooks)
    assert trigger(job, repo)
    third = merge(repo, "feature/c", {"c.txt": "c\n"}, "Add c")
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



def test_a_new_run_folder_past_the_bound_removes_the_oldest(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    names = [f"20261201T{hour:02d}0000Z-abc" for hour in range(KEPT_RUNS)]
    for name in names:
        (runs / name).mkdir(parents=True)
        (runs / name / "pytest.log").write_text("log")
    new_run_folder(runs, "20261202T000000Z-def")
    assert sorted(entry.name for entry in runs.iterdir()) == [*names[1:], "20261202T000000Z-def"]
