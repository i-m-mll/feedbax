from __future__ import annotations

from pathlib import Path

import pytest

from scripts.affected_tests import Sources, _changes, _python_gate, interface_gate, python_gate, reads_nothing_new
from tests.support.git_fixtures import git_repository, run_fixture_git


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
    return root, git_repository(root)


def _gate(root: Path, base: str):
    return _python_gate(_changes(root, base), Sources(root, base))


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


def test_a_studio_file_selects_the_python_test_that_reaches_it_and_no_other_studio_file_selects_any(tmp_path: Path) -> None:
    root, _ = _repo(tmp_path)
    files = {
        "tests/test_studio_browser_seeds.py": "",
        "web/scripts/draw-maps.ts": "import { scene } from '../src/map/scene';\n",
        "web/src/map/scene.ts": "import {\n  name,\n} from '@/words/names';\nimport type { Mark } from './mark';\n",
        "web/src/words/names.ts": "import words from './words.json';\n",
        "web/src/words/words.json": "{}\n",
        "web/src/map/mark.ts": "export type Mark = 1;\n",
        "web/e2e/studio/fixtures/step.json": "{}\n",
    }
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    run_fixture_git(root, "add", "-A")
    run_fixture_git(root, "commit", "-q", "-m", "Add Studio")

    def gate(path: str):
        original = (root / path).read_text(encoding="utf-8")
        (root / path).write_text(original + "\n", encoding="utf-8")
        answer = python_gate(root, "HEAD")
        (root / path).write_text(original, encoding="utf-8")
        return answer["scope"], answer["tests"], answer["changed"]

    assert gate("web/src/words/words.json") == ("selected", ["tests/test_studio_browser_seeds.py"], [])
    assert gate("web/src/map/mark.ts") == ("none", [], [])
    assert gate("web/e2e/studio/fixtures/step.json") == ("all", [], [])


def test_the_interface_tests_run_for_a_change_to_the_page_its_browser_tests_or_its_server_and_for_no_other(tmp_path: Path) -> None:
    root, _ = _repo(tmp_path)
    for name in ("web/src/view.ts", "web/e2e/studio/view.spec.ts", "feedbax/web/app.py"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("1\n", encoding="utf-8")
    run_fixture_git(root, "add", "-A")
    run_fixture_git(root, "commit", "-q", "-m", "Add Studio")

    def runs(change) -> bool:
        change()
        answer = interface_gate(_changes(root, "HEAD"))
        run_fixture_git(root, "reset", "-q", "--hard", "HEAD")
        return answer

    assert runs(lambda: (root / "web/src/view.ts").unlink())
    assert runs(lambda: (root / "web/e2e/studio/view.spec.ts").write_text("2\n", encoding="utf-8"))
    assert runs(lambda: (root / "feedbax/web/app.py").write_text("2\n", encoding="utf-8"))
    assert not runs(lambda: _edit(root, "tests/test_core.py", "return 1", "return 2"))
    assert not runs(lambda: _edit(root, "feedbax/core.py", "VALUE = 1", "VALUE = 2"))


@pytest.mark.parametrize(("path", "read"), [
    ("AGENTS.md", False), ("uv.lock", True), ("makefile", True), ("web/e2e/studio/view.spec.ts", True),
])
def test_the_develop_run_skips_a_change_that_no_test_reads(tmp_path: Path, path: str, read: bool) -> None:
    root, base = _repo(tmp_path)
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_text("changed\n", encoding="utf-8")
    assert reads_nothing_new(root, base) is not read
