"""The left-out tests that name what a branch changed, which the quick tier keeps (`added`).

A changed symbol is the innermost function, method or class, or the module-level assignment, that a changed line of a
Python file under `feedbax/` or `scripts/` falls in, on either side of the diff; a name of the form `__x__` is not a
symbol, so a line in `__init__` changes its class. A test names a symbol when the identifier appears in the test's own
source (decorators and strings included, so `monkeypatch.setattr(module, "name", ...)` names `name`), in an autouse
fixture of its file or class, or in a helper it reaches by name: a definition of its file or class, of a `conftest.py`
above it, or of a `tests` module one of those imports, and so on through what each helper names in its own module.

A symbol that at most `LIMIT` left-out tests name keeps all of them; one that more name keeps none of them by name.

What is read grows with what the branch changed and with the files of the left-out tests and the `tests` modules they
reach, never with the quick tests, the unchanged production files or the history:
`tests/test_changed_names.py::test_what_is_read_follows_the_change_and_the_left_out_tests` holds that.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
import ast
from pathlib import Path, PurePosixPath
import re
import subprocess
from typing import Any

from scripts import test_costs

LIMIT = 25
"""The most left-out tests a changed symbol keeps by name. Chosen by the Planner of issue 1f0ca56 on 16 December 2026
from the 45 merges to develop before 8752be6f8f that changed production Python, with both halves of the rule: at 25
a branch that changed at most 10 production files added a median 87 and a 90th centile of 128 processor seconds and
found 0.76 of the proxy; 10 found 0.64, and 50 cost a 90th centile of 168 for the same 0.76."""
PRODUCTION = ("feedbax/", "scripts/")
HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
TESTS_MODULE = re.compile(r"\btests(?:\.\w+)*")
TESTS_FROM = re.compile(r"\bfrom\s+(tests(?:\.\w+)*)\s+import\s+(\([^)]*\)|[^\n]*)")


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=True, timeout=60).stdout


def _dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


class Revision:
    """Reads files as they are at a commit, or in the working tree when `commit` is None."""

    def __init__(self, root: Path, commit: str | None) -> None:
        self.root, self.commit = root, commit
        self._batch: subprocess.Popen[bytes] | None = None

    def read(self, path: str) -> str | None:
        if self.commit is None:
            file = self.root / path
            return file.read_text(encoding="utf-8", errors="replace") if file.is_file() else None
        if self._batch is None:
            self._batch = subprocess.Popen(
                ["git", "-C", str(self.root), "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
            )
        assert self._batch.stdin is not None and self._batch.stdout is not None
        self._batch.stdin.write(f"{self.commit}:{path}\n".encode())
        self._batch.stdin.flush()
        header = self._batch.stdout.readline().split()
        if header[-1] == b"missing" or header[1] != b"blob":
            return None
        body = self._batch.stdout.read(int(header[2]))
        self._batch.stdout.read(1)
        return body.decode("utf-8", errors="replace")

    def close(self) -> None:
        if self._batch is not None:
            self._batch.communicate()


def _parse(source: str | None) -> ast.Module | None:
    if source is None:
        return None
    try:
        return ast.parse(source)
    except SyntaxError:
        return None


def _start(node: ast.stmt) -> int:
    decorators = getattr(node, "decorator_list", None)
    return decorators[0].lineno if decorators else node.lineno


def _module_assignments(body: Iterable[ast.stmt]) -> Iterator[tuple[str, ast.stmt]]:
    """The names a module's own statements assign, through `if`, `try` and `with` but not into a definition."""
    for node in body:
        if isinstance(node, ast.Assign | ast.AnnAssign | ast.AugAssign | ast.TypeAlias):
            targets = (
                node.targets if isinstance(node, ast.Assign) else [node.name] if isinstance(node, ast.TypeAlias) else [node.target]
            )
            for target in targets:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name):
                        yield name.id, node
        elif isinstance(node, ast.If | ast.Try | ast.With | ast.For | ast.While):
            nested = [*node.body, *getattr(node, "orelse", []), *getattr(node, "finalbody", [])]
            nested.extend(statement for handler in getattr(node, "handlers", []) for statement in handler.body)
            yield from _module_assignments(nested)


def symbols_at(source: str | None, lines: Iterable[int]) -> set[str]:
    """The changed symbols of `source` that `lines` (1-based) fall in."""
    tree = _parse(source)
    wanted = set(lines)
    if tree is None or not wanted:
        return set()
    owner: dict[int, str] = {}
    for name, node in _module_assignments(tree.body):
        if not _dunder(name):
            for line in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                owner.setdefault(line, name)

    def visit(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) and not _dunder(child.name):
                for line in wanted.intersection(range(_start(child), (child.end_lineno or child.lineno) + 1)):
                    owner[line] = child.name
            visit(child)

    visit(tree)
    return {owner[line] for line in wanted if line in owner}


def changed_symbols(root: Path, base: str, head: str | None) -> set[str]:
    """The symbols that the diff from `base` to `head`, or to the working tree with its untracked files, changes."""
    spec = [f":(glob){prefix}**/*.py" for prefix in PRODUCTION]
    diff = _git(root, "diff", "-U0", "--no-renames", "--no-color", "--no-ext-diff", "--src-prefix=a/", "--dst-prefix=b/", base, *([head] if head else []), "--", *spec)
    old: dict[str, set[int]] = defaultdict(set)
    new: dict[str, set[int]] = defaultdict(set)
    before = path = ""
    header = False
    for line in diff.decode("utf-8", errors="replace").splitlines():
        if line.startswith("diff --git "):
            header = True
        elif header and line.startswith("--- "):
            before = line.removeprefix("--- a/")
        elif header and line.startswith("+++ "):
            path = before if line == "+++ /dev/null" else line.removeprefix("+++ b/")
        elif hunk := HUNK.match(line):
            header = False
            start, count = int(hunk[1]), int(hunk[2] or 1)
            old[path].update(range(start, start + count))
            start, count = int(hunk[3]), int(hunk[4] or 1)
            new[path].update(range(start, start + count))
    if head is None:
        untracked = _git(root, "ls-files", "--others", "--exclude-standard", "-z", "--", *spec).decode().split("\0")
        for path in filter(None, untracked):
            new[path].update(range(1, (root / path).read_bytes().count(b"\n") + 2))
    base_side, head_side = Revision(root, base), Revision(root, head)
    try:
        return {
            *(symbol for path, lines in old.items() if lines for symbol in symbols_at(base_side.read(path), lines)),
            *(symbol for path, lines in new.items() if lines for symbol in symbols_at(head_side.read(path), lines)),
        }
    finally:
        base_side.close()
        head_side.close()


@dataclass
class Module:
    """A file of `tests`: its definitions by name, their identifiers, and the `tests` modules it imports."""

    definitions: dict[str, set[str]]
    autouse: set[str]
    imports: set[str]
    tree: ast.Module = field(repr=False)
    lines: list[str] = field(repr=False)


def _identifiers(lines: Sequence[str], node: ast.stmt) -> set[str]:
    return set(IDENTIFIER.findall("\n".join(lines[_start(node) - 1:node.end_lineno])))


def _autouse(node: ast.stmt) -> bool:
    return isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and any(
        keyword.arg == "autouse" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True
        for decorator in node.decorator_list if isinstance(decorator, ast.Call)
        for keyword in decorator.keywords
    )


def _members(body: Iterable[ast.stmt], lines: Sequence[str]) -> tuple[dict[str, set[str]], set[str]]:
    """The definitions among `body` by name, with their identifiers, and those that are autouse fixtures."""
    definitions: dict[str, set[str]] = defaultdict(set)
    autouse: set[str] = set()
    for node in body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            definitions[node.name] |= _identifiers(lines, node)
            if _autouse(node):
                autouse.add(node.name)
    for name, node in _module_assignments(body):
        definitions[name] |= _identifiers(lines, node)
    return dict(definitions), autouse


def _module_files(name: str) -> tuple[str, str]:
    path = name.replace(".", "/")
    return f"{path}.py", f"{path}/__init__.py"


def _tests_imports(source: str) -> set[str]:
    """The files of the `tests` modules a module may import or name as `pytest_plugins`, wherever it does."""
    names = set(TESTS_MODULE.findall(source))
    for module, imported in TESTS_FROM.findall(source):
        names.update(f"{module}.{name}" for name in IDENTIFIER.findall(imported))
    return {file for name in names for file in _module_files(name)}


class Tests:
    """The `tests` files at one revision, read when first reached."""

    def __init__(self, revision: Revision) -> None:
        self.revision = revision
        self._modules: dict[str, Module | None] = {}
        self._reach: dict[tuple[str, str], frozenset[str]] = {}
        self._scopes: dict[str, list[str]] = {}
        self._index: dict[str, dict[str, list[tuple[str, str]]]] = {}

    def module(self, path: str) -> Module | None:
        if path not in self._modules:
            source = self.revision.read(path)
            tree = _parse(source)
            if source is None or tree is None:
                self._modules[path] = None
            else:
                lines = source.splitlines()
                definitions, autouse = _members(tree.body, lines)
                self._modules[path] = Module(definitions, autouse, _tests_imports(source), tree, lines)
        return self._modules[path]

    def scope(self, path: str) -> list[str]:
        """The modules whose definitions a name in `path` can reach: itself and the `tests` modules it imports; for a
        test file, also the `conftest.py` files above it and the modules they import."""
        if path not in self._scopes:
            own = [path]
            if PurePosixPath(path).name.startswith("test_"):
                parents = PurePosixPath(path).parents
                own.extend(str(parent / "conftest.py") for parent in parents if parent.parts[:1] == ("tests",))
            found = [file for file in own if self.module(file) is not None]
            imported = sorted({file for each in found for file in self._known(each).imports} - set(found))
            self._scopes[path] = [*found, *(file for file in imported if self.module(file) is not None)]
        return self._scopes[path]

    def _known(self, path: str) -> Module:
        module = self.module(path)
        assert module is not None
        return module

    def _resolve(self, path: str, names: Iterable[str]) -> list[tuple[str, str]]:
        """The definitions that `names`, read in `path`, are."""
        if path not in self._index:
            index: dict[str, list[tuple[str, str]]] = defaultdict(list)
            for module in self.scope(path):
                for name in self._known(module).definitions:
                    index[name].append((module, name))
            self._index[path] = dict(index)
        index = self._index[path]
        return [node for name in names for node in index.get(name, ())]

    def reach(self, path: str, names: Iterable[str], symbols: frozenset[str]) -> set[str]:
        """The `symbols` that the definitions `names` are in `path` name, themselves or through the helpers they name."""
        found: set[str] = set()
        for node in self._resolve(path, names):
            found |= self._reach_from(node, symbols)
        return found

    def _reach_from(self, start: tuple[str, str], symbols: frozenset[str]) -> frozenset[str]:
        if start not in self._reach:
            found: set[str] = set()
            todo, seen = [start], {start}
            while todo:
                node = todo.pop()
                if node != start and node in self._reach:
                    found |= self._reach[node]
                    continue
                module, name = node
                identifiers = self._known(module).definitions[name]
                found |= identifiers & symbols
                for other in self._resolve(module, identifiers - {name}):
                    if other not in seen:
                        seen.add(other)
                        todo.append(other)
            self._reach[start] = frozenset(found)
        return self._reach[start]


def _test_node(module: Module, parts: Sequence[str]) -> tuple[ast.stmt, list[ast.ClassDef]] | None:
    """The definition of the test at `parts` (its classes, then its function) and its enclosing classes."""
    body: list[ast.stmt] = module.tree.body
    classes: list[ast.ClassDef] = []
    for index, part in enumerate(parts):
        node = next((
            node for node in body
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) and node.name == part
        ), None)
        if node is None:
            return None
        if index == len(parts) - 1:
            return node, classes
        if not isinstance(node, ast.ClassDef):
            return None
        classes.append(node)
        body = node.body
    return None


def naming(tests: Tests, test: str, symbols: frozenset[str]) -> frozenset[str]:
    """The `symbols` the test with id `test` names."""
    path, _, rest = test.partition("[")[0].partition("::")
    module = tests.module(path)
    if module is None or not rest:
        return frozenset()
    found = _test_node(module, rest.split("::"))
    if found is None:
        return frozenset()
    node, classes = found
    identifiers = _identifiers(module.lines, node) | {
        name for fixture in module.autouse for name in module.definitions[fixture]
    }
    for enclosing in classes:
        members, autouse = _members(enclosing.body, module.lines)
        identifiers |= {name for fixture in autouse for name in members[fixture]}
        reached: set[str] = set()
        while unread := (identifiers & members.keys()) - reached:
            reached |= unread
            identifiers |= {name for member in unread for name in members[member]}
    return frozenset(identifiers & symbols | tests.reach(path, identifiers, symbols))


def added(root: Path, base: str, head: str | None, left_out: Sequence[str]) -> dict[str, str]:
    """Of the `left_out` tests, those to keep because they name a symbol the diff from `base` to `head` (or the working
    tree) changed that at most `LIMIT` of them name; for each, the symbol that fewest of them name."""
    if not left_out:
        return {}
    symbols = frozenset(changed_symbols(root, base, head))
    if not symbols:
        return {}
    revision = Revision(root, head)
    try:
        tests = Tests(revision)
        named = {test: naming(tests, test, symbols) for test in left_out}
    finally:
        revision.close()
    namers = Counter(symbol for names in named.values() for symbol in names)
    return {
        test: min(specific, key=lambda symbol: (namers[symbol], symbol))
        for test, names in named.items()
        if (specific := [symbol for symbol in names if namers[symbol] <= LIMIT])
    }


def left_out(record: dict[str, Any], keep: Sequence[str], root: Path, base: str, head: str | None) -> list[str]:
    """`test_costs.left_out`, keeping also the tests that name what the diff from `base` to `head` (or the working tree)
    changed, as `added` says; prints them."""
    out = test_costs.left_out(record, keep)
    kept = added(root, base, head, out)
    seconds = sum(record["tests"][test] for test in kept)
    print(f"Changed names: keeping {len(kept)} left-out tests that name what changed, {seconds:.1f} processor seconds.")
    for test, symbol in sorted(kept.items()):
        print(f"  {test} names {symbol}")
    return [test for test in out if test not in kept]
