"""Plan independently affected checks against the working tree."""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Literal, TypedDict


PYTHON_ROOTS = {"feedbax", "scripts", "tests"}
STUDIO_TEST = re.compile(r"\.test\.[tj]sx?$")
SHARED_STUDIO_SOURCES = (
    "web/src/api/",
    "web/src/data/components.ts",
    "web/src/features/graph/",
    "web/src/features/schema/",
    "web/src/types/graph.ts",
    "web/src/utils/canonicalJsonV2.ts",
)
PYTHON_INPUT_FILES = {".python-version", "admit.toml", "pyproject.toml", "uv.lock"}
STUDIO_FIXTURES = "web/e2e/studio/fixtures/"
INTERFACE_SOURCES = ("web/src/", "web/e2e/", "feedbax/web/")
"""A change under these runs the Studio interface tests of the iteration tier (`bun run test:studio`)."""
RUN_INPUTS = ("web/", "desktop/", "makefile", ".worktree.yaml", ".bun-version", ".gitmodules", "vendor/")
"""What the develop run's passes read beyond the Python inputs: the whole browser suite with its configuration and
lock, the desktop app, and what builds and starts the suites."""
SEED_TEST = "tests/test_studio_browser_seeds.py"
"""Reads every browser test's source, and runs `SEED_SCRIPTS` with Bun, so it also reads what those import."""
SEED_SCRIPTS = ("web/scripts/draw-maps.ts", "web/scripts/dump-seeds.ts")
FILE_READERS = {
    "desktop/bun.lock": "tests/test_desktop_packaging.py",
    "desktop/package.json": "tests/test_desktop_packaging.py",
    "desktop/src-tauri/tauri.conf.json": "tests/test_desktop_packaging.py",
    "web/bun.lock": SEED_TEST,
    "web/package.json": SEED_TEST,
    "web/public/icon.svg": "tests/test_desktop_packaging.py",
    "web/src/generated/studioContracts.ts": "tests/test_shipped_trial_examples.py",
}
"""Files outside the Python roots that one test file reads."""
TYPESCRIPT_IMPORT = re.compile(r"""^(?:import|export)\s(?!type\b)(?:[^;'"]*?\sfrom\s*)?['"]((?:\.|@/)[^'"]+)['"]""", re.MULTILINE)


@dataclass(frozen=True, order=True)
class Change:
    path: str
    status: str


class TestGate(TypedDict):
    scope: Literal["none", "selected", "all"]
    tests: list[str]
    reason: str


class PythonGate(TestGate):
    """`scope` and `tests` select the in-process group. `changed` holds the node ids of the changed tests, a whole
    file where its shared code changed; the real-process and timed groups run those of them that they hold."""

    changed: list[str]


@dataclass(frozen=True)
class Sources:
    """Reads a path as it was at the base and as it is in the working tree."""

    root: Path
    before: str

    def read(self, path: str, *, after: bool) -> str | None:
        if after:
            file = self.root / path
            return file.read_text(encoding="utf-8") if file.is_file() else None
        result = subprocess.run(
            ["git", "-C", str(self.root), "show", f"{self.before}:{path}"],
            capture_output=True,
            check=False,
            timeout=10,
        )
        return result.stdout.decode("utf-8") if result.returncode == 0 else None


class GatePlan(TypedDict):
    python: PythonGate
    studio: TestGate
    browser: bool
    interface: bool
    build: bool
    contracts: bool
    clean_wheel: bool
    capabilities: list[str]


def _git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args], timeout=10)


def _revision(root: Path, name: str) -> str:
    return os.fsdecode(
        _git(root, "rev-parse", "--verify", "--end-of-options", f"{name}^{{commit}}")
    ).strip()


def _changes(root: Path, ref: str) -> list[Change]:
    """The paths that differ between `ref` and the working tree, untracked files included."""
    parts = os.fsdecode(_git(root, "diff", "--no-renames", "--name-status", "-z", ref, "--")).split("\0")[:-1]
    changes = [Change(path, status) for status, path in zip(parts[::2], parts[1::2], strict=True)]
    raw = _git(root, "ls-files", "--others", "--exclude-standard", "-z")
    changes.extend(Change(path, "?") for path in os.fsdecode(raw).split("\0")[:-1])
    return sorted(set(changes))


def interface_gate(changes: list[Change]) -> bool:
    return any(change.path.startswith(INTERFACE_SOURCES) for change in changes)


def _python_test(path: str) -> bool:
    return path.startswith("tests/") and Path(path).match("test_*.py")


def _studio_test(path: str) -> bool:
    return path.startswith("web/src/") and STUDIO_TEST.search(path) is not None


def _python_input(path: str) -> bool:
    return (
        path.endswith(".py")
        or path.partition("/")[0] in PYTHON_ROOTS
        or path in PYTHON_INPUT_FILES
        or (path.startswith(STUDIO_FIXTURES) and path.endswith(".json"))  # `tests/support` reads these.
    )


def _seed_script_sources(root: Path) -> set[str]:
    """The seed scripts, and every file of the working tree they import."""
    seeds = (root / STUDIO_FIXTURES / "seeds").glob("*.ts")
    pending = [root / script for script in SEED_SCRIPTS] + list(seeds)
    sources: set[str] = set()
    while pending:
        path = pending.pop()
        name = os.path.relpath(path, root)
        if name in sources or not path.is_file():
            continue
        sources.add(name)
        if path.suffix not in {".ts", ".tsx"}:
            continue
        for target in TYPESCRIPT_IMPORT.findall(path.read_text(encoding="utf-8")):
            module = os.path.normpath(
                root / "web/src" / target[2:] if target.startswith("@/") else path.parent / target
            )
            pending += [Path(module + suffix) for suffix in ("", ".ts", ".tsx", "/index.ts")]
    return sources


def _outside_readers(changes: list[Change], root: Path) -> set[str]:
    """The test files that read a changed file outside the Python roots."""
    paths = {change.path for change in changes if not _python_input(change.path)}
    readers = {FILE_READERS[path] for path in paths if path in FILE_READERS}
    studio = {path for path in paths if path.startswith("web/")}
    if any(path.startswith("web/e2e/studio/") for path in studio) or (studio and studio & _seed_script_sources(root)):
        readers.add(SEED_TEST)
    return {reader for reader in readers if (root / reader).is_file()}


def _test_units(source: str) -> tuple[str, dict[str, str]]:
    """The module without its tests, and each test's node id suffix with its syntax, both position-free."""
    module = ast.parse(source)
    tests: dict[str, str] = {}

    def split(body: list[ast.stmt], prefix: str) -> list[ast.stmt]:
        shared = []
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
                "test"
            ):
                tests[prefix + node.name] = ast.dump(node)
            else:
                shared.append(node)
        return shared

    module.body = split(module.body, "")
    for node in module.body:
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            node.body = split(node.body, f"{node.name}::")
    return ast.dump(module), tests


def _changed_tests(path: str, before: str | None, after: str | None) -> list[str]:
    """Node ids of the tests in `path` whose own code changed: the whole file when its shared code changed."""
    if after is None:
        return []
    if before is None:
        return [path]
    try:
        shared_before, tests_before = _test_units(before)
        shared_after, tests_after = _test_units(after)
    except SyntaxError:
        return [path]
    if shared_before != shared_after:
        return [path]
    return [
        f"{path}::{name}"
        for name, syntax in tests_after.items()
        if tests_before.get(name) != syntax
    ]


def _python_gate(changes: list[Change], sources: Sources) -> PythonGate:
    """The whole in-process group for any changed Python input but a test file, else the changed test files and those
    that read a changed file of Studio or the desktop app.

    The builders tests share are in `tests/support`, never in a test file, so a change to one runs every test.

    Real-process and timed tests run only where their own code changed.
    """
    inputs = [change for change in changes if _python_input(change.path)]
    shared = [change.path for change in inputs if not _python_test(change.path)]
    tests = [change.path for change in inputs if _python_test(change.path)]
    changed = [
        node
        for path in tests
        for node in _changed_tests(
            path, sources.read(path, after=False), sources.read(path, after=True)
        )
    ]
    existing = {path for path in tests if sources.read(path, after=True) is not None}
    selected = sorted(existing | _outside_readers(changes, sources.root))
    return {
        "scope": "all" if shared else "selected" if selected else "none",
        "tests": [] if shared else selected,
        "reason": f"Python input changed: {shared[0]}" if shared else "",
        "changed": changed,
    }


def python_gate(root: Path, base: str) -> PythonGate:
    """The Python gate of what changed between the commit `base` and the checkout at `root`."""
    revision = _revision(root, base)
    return _python_gate(_changes(root, revision), Sources(root, revision))


def reads_nothing_new(root: Path, base: str) -> bool:
    """Whether no test of the develop run reads what changed between the commit `base` and the checkout at `root`."""
    revision = _revision(root, base)
    changes = _changes(root, revision)
    gate = _python_gate(changes, Sources(root, revision))
    return (
        gate["scope"] == "none" and not gate["changed"]
        and not any(change.path.startswith(RUN_INPUTS) for change in changes)
    )


def _studio_related(root: Path, paths: set[str]) -> list[str]:
    command = ["bun", "scripts/affected-tests.ts", *(str(root / path) for path in sorted(paths))]
    raw = subprocess.check_output(command, cwd=root / "web", timeout=20)
    files = json.loads(raw)
    if not isinstance(files, list) or any(
        not isinstance(path, str) or not _studio_test(path) or not (root / path).is_file()
        for path in files
    ):
        raise ValueError("Vitest returned an invalid test-file list")
    if any(_studio_test(path) and path not in files for path in paths):
        raise ValueError("Vitest did not collect a changed Studio test file")
    return sorted(set(files))


def _capabilities(sources: Sources, tests: list[str]) -> list[str]:
    markers = {"optional_mjx"}
    required: set[str] = set()
    for path in tests:
        syntax = ast.parse(sources.read(path, after=True) or "", filename=path)
        for node in ast.walk(syntax):
            if (
                isinstance(node, ast.Attribute)
                and node.attr in markers
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "mark"
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id == "pytest"
            ):
                required.add(node.attr)
    return sorted(required)


def _literal_python_path(node: ast.AST, source: Path) -> Path | str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "Path"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == "__file__"
    ):
        return source
    if isinstance(node, ast.Attribute) and node.attr == "parent":
        path = _literal_python_path(node.value, source)
        return path.parent if isinstance(path, Path) else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        parent = _literal_python_path(node.left, source)
        child = _literal_python_path(node.right, source)
        return parent / child if isinstance(parent, Path) and isinstance(child, str) else None
    return None


def _fixture_consumers(root: Path, fixture: str) -> tuple[set[str], set[str], bool, bool]:
    source = (root / fixture).resolve()
    python: set[str] = set()
    studio: set[str] = set()
    unresolved_python = unresolved_studio = False
    basename = source.name
    for path in (root / "tests").rglob("*.py"):
        contents = path.read_text(encoding="utf-8")
        if basename not in contents:
            continue
        syntax = ast.parse(contents, filename=str(path))
        resolved = any(
            isinstance(resolved, Path) and resolved.resolve() == source
            for node in ast.walk(syntax)
            if (resolved := _literal_python_path(node, path)) is not None
        )
        if resolved:
            python.add(path.relative_to(root).as_posix())
        else:
            unresolved_python = True
    url_pattern = re.compile(r"new\s+URL\(\s*(['\"])([^'\"]+)\1\s*,\s*import\.meta\.url\s*\)")
    for path in (root / "web" / "src").rglob("*.ts*"):
        contents = path.read_text(encoding="utf-8")
        if basename not in contents:
            continue
        resolved = any(
            (path.parent / relative).resolve() == source
            for _, relative in url_pattern.findall(contents)
        )
        if resolved:
            studio.add(path.relative_to(root).as_posix())
        else:
            unresolved_studio = True
    return python, studio, unresolved_python, unresolved_studio


def _component_projection(root: Path) -> dict[str, tuple[str, ...] | None] | None:
    from feedbax.application.composition import load_application

    return load_application().bundle.components.component_source_paths(root)


def _selection(root: Path, changes: list[Change], sources: Sources) -> GatePlan:
    """The Python gate follows `_python_gate`; the rules below decide Studio, browser, build and wheel checks."""
    studio: set[str] = set()
    fixtures: set[str] = set()
    studio_reason = ""
    browser = build = contracts = clean_wheel = False
    projection = (
        _component_projection(root)
        if any(change.path.startswith("feedbax/") for change in changes)
        else {}
    )
    for path, status in ((change.path, change.status) for change in changes):
        if (
            status not in {"A", "M", "?"}
            or not (root / path).is_file()
            or (root / path).is_symlink()
        ):
            studio_reason = f"missing, removed or replaced path: {path}"
            browser = build = contracts = clean_wheel = True
        elif path.startswith("feedbax/") and path.endswith(".py"):
            clean_wheel = True
            if projection is None or any(sources is None for sources in projection.values()):
                studio_reason = "component-source projection is incomplete"
                browser = build = contracts = True
            else:
                if any(path in sources for sources in projection.values()):
                    studio_reason = f"component source requires reference coverage: {path}"
                    browser = build = contracts = True
            if path.startswith(
                (
                    "feedbax/compiler/",
                    "feedbax/component_registry/",
                    "feedbax/contracts/",
                    "feedbax/plugins/",
                    "feedbax/runtime/",
                )
            ):
                studio_reason = f"shared Python contract: {path}"
                browser = build = contracts = True
        elif (
            path.startswith("tests/")
            and path.endswith(".py")
            and not path.startswith("tests/fixtures/downstream/")
        ):
            continue
        elif path.startswith("tests/fixtures/") and Path(path).suffix in {".json", ".yaml", ".yml"}:
            fixtures.add(path)
        elif (
            path.startswith("web/src/")
            and not path.startswith(("web/src/generated/", "web/src/test/"))
            and Path(path).suffix in {".ts", ".tsx"}
            and not path.endswith(".d.ts")
        ):
            studio.add(path)
            browser = build = True
            if path.startswith(SHARED_STUDIO_SOURCES) and not _studio_test(path):
                studio_reason = f"shared Studio contract: {path}"
                contracts = True
        elif path.startswith("docs/") or path.endswith(".md"):
            continue
        else:
            studio_reason = f"shared or unproved dependency: {path}"
            browser = build = contracts = clean_wheel = True
    for fixture in fixtures:
        _, studio_consumers, _, unresolved_studio = _fixture_consumers(root, fixture)
        if not studio_consumers or unresolved_studio:
            studio_reason = f"fixture has unresolved Studio consumers: {fixture}"
        else:
            studio.update(studio_consumers)
    python = _python_gate(changes, sources)
    studio_tests = _studio_related(root, studio) if studio and not studio_reason else []
    if studio and not studio_tests and not studio_reason:
        studio_reason = "changed Studio source has no known test witness"
    return {
        "python": python,
        "studio": {
            "scope": "all" if studio_reason else "selected" if studio_tests else "none",
            "tests": studio_tests,
            "reason": studio_reason,
        },
        "browser": browser,
        "interface": interface_gate(changes),
        "build": build,
        "contracts": contracts,
        "clean_wheel": clean_wheel,
        "capabilities": (
            ["optional_mjx"]
            if python["scope"] == "all"
            else _capabilities(sources, python["tests"])
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", required=True, help="Compare this Git commit to the working tree, including untracked files."
    )
    parser.add_argument(
        "--python-only", action="store_true", help="Report only the Python gate, which `make test` reads."
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    revision = _revision(root, args.base)
    changes = _changes(root, revision)
    sources = Sources(root, revision)
    decision = {"python": _python_gate(changes, sources)} if args.python_only else _selection(root, changes, sources)
    print(json.dumps({"changes": [vars(change) for change in changes], **decision}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
