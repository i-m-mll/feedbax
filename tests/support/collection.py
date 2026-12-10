"""Record what collection imported, refuse a test module imported by another module, and keep the collected heap out
of later garbage collections."""

import gc
from pathlib import Path
import re
import sys

import pytest

COLLECTED_MODULES = pytest.StashKey[frozenset[str]]()
YOUNG_GENERATION_THRESHOLD = 100_000
_REPOSITORY = Path(__file__).resolve().parents[2]
_TEST_MODULE_IMPORT = re.compile(
    r"^[ \t]*(?:from tests\.(test_\w+) import|import tests\.(test_\w+)|from tests import (test_\w+))", re.M,
)


def imported_test_modules(path: Path) -> list[str]:
    """The test modules other than its own that the module at `path` imports. Shared code is in `tests/support`, which
    the merge gate treats as an input of every test; an import of a test module is not followed."""
    return sorted({
        name for match in _TEST_MODULE_IMPORT.finditer(path.read_text(encoding="utf-8"))
        if (name := next(filter(None, match.groups()))) != path.stem
    })


def _refusals(modules) -> list[str]:
    repository = str(_REPOSITORY)
    paths = {
        Path(file) for module in modules
        if (file := getattr(module, "__file__", None)) and file.startswith(repository)
        and Path(file).relative_to(repository).parts[0] in {"tests", "web"}
    }
    return [
        f"{path.relative_to(_REPOSITORY)} imports {', '.join(f'tests.{name}' for name in names)}: move what it"
        " shares to `tests/support`."
        for path in sorted(paths) if (names := imported_test_modules(path))
    ]


@pytest.hookimpl(trylast=True)
def pytest_collection_finish(session: pytest.Session) -> None:
    if refusals := _refusals(list(sys.modules.values())):
        raise pytest.UsageError("\n".join(refusals))
    session.config.stash[COLLECTED_MODULES] = frozenset(sys.modules)
    # Modules, test functions and their parameters live for the whole session, so every later full collection would
    # otherwise traverse them again.
    gc.freeze()
    # Tests allocate far more short-lived containers than long-lived ones; the default threshold of 700 collects
    # the young generation thousands of times per test.
    gc.set_threshold(YOUNG_GENERATION_THRESHOLD, *gc.get_threshold()[1:])
