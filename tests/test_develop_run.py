from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.develop_run import Commit, Origin, develop_run, fingerprint, has_green_memo, write_green_memo
from scripts import post_merge
from scripts.post_merge import Job, Run, trigger
from tests.support.git_fixtures import commit_files, git_repository, isolate_git, run_fixture_git
from tests.support.host import wait_until

REPOSITORY = Path(__file__).resolve().parents[1]


@dataclass
class FakeLedger:
    origins: dict[str, Origin]
    filed: list[tuple[str, str, tuple[str, ...]]] = field(default_factory=list)
    messages: list[tuple[str, str]] = field(default_factory=list)

    def origin(self, commit: Commit) -> Origin | None:
        return self.origins.get(commit.sha)

    def file_issue(self, title: str, body: str, caused_by: Sequence[str]) -> str:
        self.filed.append((title, body, tuple(caused_by)))
        return f"f{len(self.filed):06d}"

    def comment(self, issue: str, body: str) -> None:
        raise AssertionError("no merge gains failures in this fixture")

    def message(self, agent_ref: str, text: str) -> None:
        self.messages.append((agent_ref, text))


HOST_TEST = """import pytest
from host import answer


@pytest.mark.real_process
def test_host_answers():
    assert answer() == 42
"""


def merge(repo: Path, branch: str, files: dict[str, str], title: str) -> str:
    run_fixture_git(repo, "checkout", "-q", "-b", branch, "develop")
    commit_files(repo, files, message=title)
    run_fixture_git(repo, "checkout", "-q", "develop")
    run_fixture_git(repo, "merge", "-q", "--no-ff", "-m", f"Merge {branch}: {title}", branch)
    return run_fixture_git(repo, "rev-parse", "HEAD").strip()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("FEEDBAX_FULL_SUITE_DISABLE_XDIST", "1")
    isolate_git(monkeypatch, tmp_path / "home")
    repo = tmp_path / "repo"
    git_repository(
        repo,
        {
            ".gitignore": ".pytest_cache/\n__pycache__/\n",
            "pytest.ini": "[pytest]\npythonpath = .\nmarkers =\n    real_process\n    optional_mjx\n",
            "host.py": "def answer():\n    return 42\n",
            "tests/test_core.py": "def test_core():\n    assert True\n",
            "tests/test_host.py": HOST_TEST,
        },
        branch="develop",
        message="Start",
    )
    return repo


@pytest.mark.real_process("The develop run starts pytest in its own checkout of a repository, as it does on develop.")
def test_the_merge_that_breaks_a_real_process_test_is_named_once(repo: Path, tmp_path: Path) -> None:
    merge(repo, "feature/a-docs", {"README.md": "Docs\n"}, "Add docs")
    breaking = merge(repo, "feature/b-host", {"host.py": "def answer():\n    return 6 * 7 + 1\n"}, "Change the host")
    merge(repo, "feature/c-more", {"tests/test_more.py": "def test_more():\n    assert True\n"}, "Add a test")
    ledger = FakeLedger({breaking: Origin(issues=("b000001",), sessions=("agent:fake:b",))})

    head = run_fixture_git(repo, "rev-parse", "develop").strip()

    def run() -> None:
        record = develop_run(
            Run(Job("Develop run", tmp_path / "state", ()), repo, head), ledger=ledger,
            prepare=lambda _: Path(sys.executable),
        )
        assert record.outcome == "red"

    run()
    [(title, body, caused_by)] = ledger.filed
    assert breaking[:9] in title and "tests/test_host.py::test_host_answers" in body
    assert caused_by == ("b000001",)
    [(session, text)] = ledger.messages
    assert session == "agent:fake:b" and "f000001" in text

    run()
    assert len(ledger.filed) == 1 and len(ledger.messages) == 1


# Catches: the develop run skipping a tree whose green run had another lock, or certifying a checkout whose uncommitted
# changes it would test.
def test_a_green_memo_certifies_only_a_clean_tree_with_the_same_lock(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commit_files(repo, {"uv.lock": "one\n"}, message="Lock")
    memos = tmp_path / "green"
    certified = fingerprint(repo)
    assert certified is not None
    write_green_memo(memos, certified)
    (repo / "notes.md").write_text("notes\n", encoding="utf-8")
    assert has_green_memo(memos, fingerprint(repo))

    (repo / "uv.lock").write_text("two\n", encoding="utf-8")
    assert fingerprint(repo) is None
    run_fixture_git(repo, "commit", "-q", "-am", "Relock")
    relocked = fingerprint(repo)
    assert relocked is not None and not has_green_memo(memos, relocked)

    (repo / "tests" / "test_new.py").write_text("def test_new():\n    pass\n", encoding="utf-8")
    assert fingerprint(repo) is None
    (repo / "tests" / "test_new.py").unlink()
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k subset")
    assert fingerprint(repo) is None


SERVE = """
import subprocess
import sys
from pathlib import Path
sys.path.insert(0, {repository!r})
from scripts import develop_run, post_merge
from tests.support.host import wait_until

state, events, gate = (Path(arg) for arg in sys.argv[1:4])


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
develop_run.serve(job, Path.cwd(), None, prepare=prepare)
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
        "Develop run", state, (sys.executable, str(script), str(state), str(events), str(gate)),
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

