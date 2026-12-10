from __future__ import annotations

from pathlib import Path

from scripts.affected_tests import Sources, _changes, _python_gate
from tests.support.git_fixtures import run_fixture_git


TEST_FILE = '''import pytest

def helper():
    return 1

@pytest.mark.real_process("A process starts.")
def test_real():
    assert helper() == 1

class TestGroup:
    def test_method(self):
        assert True

def test_plain():
    assert True
'''


def _repo(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "repo"
    (root / "feedbax").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "docs").mkdir()
    (root / "feedbax" / "core.py").write_text("VALUE = 1\n", encoding="utf-8")
    (root / "tests" / "test_core.py").write_text(TEST_FILE, encoding="utf-8")
    (root / "docs" / "notes.md").write_text("notes\n", encoding="utf-8")
    run_fixture_git(root, "init")
    run_fixture_git(root, "add", ".")
    run_fixture_git(root, "commit", "-m", "initial")
    return root, run_fixture_git(root, "rev-parse", "HEAD").strip()


def _gate(root: Path, base: str):
    return _python_gate(_changes(root, base, replay=False), Sources(root, base, None))


def _edit(root: Path, path: str, old: str, new: str) -> None:
    file = root / path
    text = file.read_text(encoding="utf-8")
    assert old in text
    file.write_text(text.replace(old, new), encoding="utf-8")


def test_a_source_change_runs_the_in_process_group_and_no_real_process_test(tmp_path: Path) -> None:
    root, base = _repo(tmp_path)
    _edit(root, "feedbax/core.py", "VALUE = 1", "VALUE = 2")

    gate = _gate(root, base)

    assert (gate["scope"], gate["tests"], gate["changed"]) == ("all", [], [])


def test_a_change_to_a_shared_test_builder_runs_the_whole_in_process_group(tmp_path: Path) -> None:
    root, base = _repo(tmp_path)
    (root / "tests" / "support").mkdir()
    (root / "tests" / "support" / "builders.py").write_text("SIZE = 1\n", encoding="utf-8")

    gate = _gate(root, base)

    assert (gate["scope"], gate["tests"]) == ("all", [])


def test_a_changed_test_runs_its_file_in_process_and_only_itself_as_real_process(tmp_path: Path) -> None:
    root, base = _repo(tmp_path)
    _edit(root, "tests/test_core.py", "assert helper() == 1", "assert helper() >= 1")
    _edit(root, "tests/test_core.py", "    def test_method(self):\n        assert True", "    def test_method(self):\n        assert 1")

    gate = _gate(root, base)

    assert (gate["scope"], gate["tests"]) == ("selected", ["tests/test_core.py"])
    assert sorted(gate["changed"]) == [
        "tests/test_core.py::TestGroup::test_method",
        "tests/test_core.py::test_real",
    ]


def test_moving_a_test_without_changing_it_selects_no_real_process_test(tmp_path: Path) -> None:
    root, base = _repo(tmp_path)
    _edit(root, "tests/test_core.py", "def test_plain():\n    assert True\n", "")
    _edit(root, "tests/test_core.py", "def helper():", "def test_plain():\n    assert True\n\n\ndef helper():")

    assert _gate(root, base)["changed"] == []


def test_a_change_to_shared_test_code_runs_every_test_of_its_file(tmp_path: Path) -> None:
    root, base = _repo(tmp_path)
    _edit(root, "tests/test_core.py", "return 1", "return 2")

    assert _gate(root, base)["changed"] == ["tests/test_core.py"]


def test_a_new_test_file_runs_whole_in_both_groups(tmp_path: Path) -> None:
    root, base = _repo(tmp_path)
    (root / "tests" / "test_new.py").write_text("def test_new():\n    assert True\n", encoding="utf-8")

    gate = _gate(root, base)

    assert (gate["scope"], gate["tests"], gate["changed"]) == (
        "selected",
        ["tests/test_new.py"],
        ["tests/test_new.py"],
    )


def test_a_branch_without_python_changes_runs_no_python_test(tmp_path: Path) -> None:
    root, base = _repo(tmp_path)
    _edit(root, "docs/notes.md", "notes", "more notes")

    gate = _gate(root, base)

    assert (gate["scope"], gate["tests"], gate["changed"]) == ("none", [], [])
