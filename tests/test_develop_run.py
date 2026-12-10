from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.develop_run import Commit, Origin, develop_run
from scripts import post_merge
from scripts.post_merge import Job, Run, trigger
from tests.support.git_fixtures import run_fixture_git
from tests.support.host import wait_until

REPOSITORY = Path(__file__).resolve().parents[1]


@dataclass
class FakeLedger:
    origins: dict[str, Origin]
    filed: list[tuple[str, str, tuple[str, ...]]] = field(default_factory=list)
    messages: list[tuple[str, str]] = field(default_factory=list)
    comments: list[tuple[str, str]] = field(default_factory=list)
    closed: set[str] = field(default_factory=set)

    def origin(self, commit: Commit) -> Origin | None:
        return self.origins.get(commit.sha)

    def file_issue(self, title: str, body: str, caused_by: Sequence[str]) -> str:
        self.filed.append((title, body, tuple(caused_by)))
        return f"f{len(self.filed):06d}"

    def comment(self, issue: str, body: str) -> None:
        self.comments.append((issue, body))

    def close(self, issue: str, body: str, commit: str) -> None:
        assert issue not in self.closed
        self.closed.add(issue)

    def is_open(self, issue: str) -> bool:
        return issue not in self.closed

    def message(self, agent_ref: str, text: str) -> None:
        self.messages.append((agent_ref, text))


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
            "web/package.json": '{"scripts": {"check": "true"}}\n',
        },
        "Start",
    )
    return repo


@pytest.mark.real_process("The develop run starts pytest in its own checkout of a repository, as it does on develop.")
def test_a_failing_test_has_one_issue_until_it_passes_on_develop(repo: Path, tmp_path: Path) -> None:
    merge(repo, "feature/a-docs", {"README.md": "Docs\n"}, "Add docs")
    breaking = merge(repo, "feature/b-host", {"host.py": "def answer():\n    return 6 * 7 + 1\n"}, "Change the host")
    merge(repo, "feature/c-more", {"tests/test_more.py": "def test_more():\n    assert True\n"}, "Add a test")
    ledger = FakeLedger({breaking: Origin(issues=("b000001",), sessions=("agent:fake:b",))})

    def run(outcome: str = "red") -> None:
        head = run_fixture_git(repo, "rev-parse", "develop").strip()
        record = develop_run(
            Run(Job("Develop run", tmp_path / "state", ()), repo, head), ledger=ledger, memo_dir=tmp_path / "memo",
            prepare=lambda _: Path(sys.executable),
        )
        assert record.outcome == outcome

    run()
    [(title, body, caused_by)] = ledger.filed
    assert breaking[:9] in title and "tests/test_host.py::test_host_answers" in body
    assert caused_by == ("b000001",)
    [(session, text)] = ledger.messages
    assert session == "agent:fake:b" and "f000001" in text

    run()
    assert len(ledger.filed) == 1 and len(ledger.messages) == 1 and not ledger.comments

    merge(repo, "feature/d-repair", {"host.py": "def answer():\n    return 42\n"}, "Repair the host")
    again = merge(repo, "feature/e-host", {"host.py": "def answer():\n    return 6 * 7 - 1\n"}, "Break the host again")
    run()
    assert len(ledger.filed) == 1
    [(issue, text)] = ledger.comments
    assert issue == "f000001" and again[:9] in text

    merge(repo, "feature/f-repair", {"host.py": "def answer():\n    return 42\n"}, "Repair the host again")
    run("green")
    assert ledger.closed == {"f000001"} and len(ledger.filed) == 1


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

