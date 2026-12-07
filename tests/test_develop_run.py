from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
import sys

import pytest

from scripts.develop_run import Commit, Origin, develop_run
from tests.support.git_fixtures import run_fixture_git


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


@pytest.mark.real_process("The develop run starts pytest in its own clone of a repository, as it does on develop.")
def test_the_merge_that_breaks_a_real_process_test_is_named_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
    merge(repo, "feature/a-docs", {"README.md": "Docs\n"}, "Add docs")
    breaking = merge(repo, "feature/b-host", {"host.py": "def answer():\n    return 6 * 7 + 1\n"}, "Change the host")
    merge(repo, "feature/c-more", {"tests/test_more.py": "def test_more():\n    assert True\n"}, "Add a test")
    ledger = FakeLedger({breaking: Origin(issues=("b000001",), sessions=("agent:fake:b",))})

    def run() -> None:
        record = develop_run(
            repo, ledger=ledger, state_dir=tmp_path / "state", memo_dir=tmp_path / "memo",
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
