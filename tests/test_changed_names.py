"""The left-out tests that `make test` and the develop run's first pass keep because they name what a branch changed."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import changed_names
from tests.support.git_fixtures import commit_files, git_repository

LIMIT = changed_names.LIMIT
PRODUCTION = '''CONSTANT = 1


def run_operation(value):
    return value


class Holder:
    size = 1

    def __init__(self):
        self.ready = True

    def method(self):
        return 1


def removed_later():
    return 0


def popular():
    return 0


def limited():
    return 0
'''
BRANCH = PRODUCTION.replace("return value", "return value + 1").replace("size = 1", "size = 2").replace(
    "def removed_later():\n    return 0\n\n\n", ""
).replace("def popular():\n    return 0", "def popular():\n    return 1").replace(
    "def limited():\n    return 0", "def limited():\n    return 1"
)
HELPERS = '''from feedbax import mod


def build():
    return through()


def through():
    return mod.removed_later()
'''
COSTLY = f'''import pytest

from feedbax import mod
from tests.support.helpers import build


def test_by_string(monkeypatch):
    monkeypatch.setattr(mod, "run_operation", lambda value: value)


def test_by_attribute():
    assert mod.Holder.size


def test_by_helper():
    build()


def test_unrelated():
    assert True


@pytest.mark.parametrize("index", range({LIMIT + 1}))
def test_popular(index):
    mod.popular()


@pytest.mark.parametrize("index", range({LIMIT}))
def test_limited(index):
    mod.limited()
'''


def left_out() -> list[str]:
    file = "tests/test_costly.py"
    return [
        *(f"{file}::{name}" for name in ("test_by_string", "test_by_attribute", "test_by_helper", "test_unrelated")),
        *(f"{file}::test_popular[{index}]" for index in range(LIMIT + 1)),
        *(f"{file}::test_limited[{index}]" for index in range(LIMIT)),
    ]


def test_a_left_out_test_is_kept_when_it_names_a_changed_symbol_that_few_name(tmp_path: Path) -> None:
    """Caught: a test that names a changed function through a string, a changed class through an attribute, or a
    function the branch deleted through a helper in a support module, left out; a symbol named by more than the limit
    keeping its tests, or one named by exactly the limit dropping them; a test that names nothing changed kept."""
    base = git_repository(tmp_path, {
        "feedbax/mod.py": PRODUCTION, "tests/support/helpers.py": HELPERS, "tests/test_costly.py": COSTLY,
    })
    (tmp_path / "feedbax" / "mod.py").write_text(BRANCH, encoding="utf-8")

    kept = changed_names.added(tmp_path, base, None, left_out())

    assert kept == {
        "tests/test_costly.py::test_by_string": "run_operation",
        "tests/test_costly.py::test_by_attribute": "Holder",
        "tests/test_costly.py::test_by_helper": "removed_later",
        **{f"tests/test_costly.py::test_limited[{index}]": "limited" for index in range(LIMIT)},
    }


def test_a_changed_line_gives_the_innermost_definition_and_a_special_method_gives_its_class() -> None:
    """Caught: a changed method reported as its class, a decorator line or a module constant missed, or a line in
    `__init__` giving no symbol."""
    source = '''import functools

NAME = (
    "x"
)


class Outer:
    def __init__(self):
        pass

    @functools.cache
    def inner(self):
        return 1
'''
    assert changed_names.symbols_at(source, [1]) == set()
    assert changed_names.symbols_at(source, [4]) == {"NAME"}
    assert changed_names.symbols_at(source, [10]) == {"Outer"}
    assert changed_names.symbols_at(source, [12]) == {"inner"}


@pytest.mark.count
def test_what_is_read_follows_the_change_and_the_left_out_tests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Caught: the selection reading a file of a quick test, an unchanged production file, or one per earlier commit,
    so that its cost grows with the suite or the history rather than with what the branch changed."""
    reads: list[tuple[str | None, str]] = []
    read = changed_names.Revision.read

    def counted(self: changed_names.Revision, path: str) -> str | None:
        reads.append((self.commit, path))
        return read(self, path)

    monkeypatch.setattr(changed_names.Revision, "read", counted)

    def files_read(root: Path, *, quick: int, unchanged: int, history: int) -> set[str]:
        files = {
            "feedbax/mod.py": PRODUCTION, "tests/support/helpers.py": HELPERS, "tests/test_costly.py": COSTLY,
            **{f"feedbax/other_{index}.py": "def run_operation():\n    pass\n" for index in range(unchanged)},
            **{f"tests/test_quick_{index}.py": "def test_quick():\n    run_operation()\n" for index in range(quick)},
        }
        git_repository(root, files)
        for index in range(history):
            commit_files(root, {"feedbax/history.py": f"VALUE = {index}\n"})
        base = commit_files(root, {"README": "base"})
        head = commit_files(root, {"feedbax/mod.py": BRANCH})
        reads.clear()
        assert changed_names.added(root, base, head, left_out())
        return {path for _, path in reads}

    small = files_read(tmp_path / "small", quick=1, unchanged=1, history=1)
    large = files_read(tmp_path / "large", quick=20, unchanged=20, history=20)

    assert small == large
    assert {"feedbax/mod.py", "tests/test_costly.py", "tests/support/helpers.py"} <= small
