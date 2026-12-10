from __future__ import annotations

import ast
import re
import subprocess
import sys
import textwrap
import tomllib
from dataclasses import dataclass
from importlib.metadata import packages_distributions
from pathlib import Path

import pytest
from tests.support.hang import HANG_SECONDS


#: Namespaces that are the web runtime: the desktop host serves the same FastAPI transport.
WEB_NAMESPACES = (("feedbax", "web"), ("feedbax", "desktop"))


@dataclass(frozen=True, order=True)
class ImportFinding:
    module: str
    path: Path
    line: int
    import_name: str
    distribution: str


class UnguardedImportVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.guarded_depth = 0
        self.imports: list[tuple[int, str]] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        return

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        return

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return

    def visit_If(self, node: ast.If) -> None:
        if _is_type_checking_test(node.test):
            self.guarded_depth += 1
            for child in node.body:
                self.visit(child)
            self.guarded_depth -= 1
            for child in node.orelse:
                self.visit(child)
            return
        self.generic_visit(node)

    def visit_Try(self, node: ast.Try) -> None:
        if any(
            handler.type is not None and _is_import_error_type(handler.type)
            for handler in node.handlers
        ):
            self.guarded_depth += 1
            for child in node.body:
                self.visit(child)
            self.guarded_depth -= 1
            for child in [*node.handlers, *node.orelse, *node.finalbody]:
                self.visit(child)
            return
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        if self.guarded_depth:
            return
        self.imports.extend((node.lineno, alias.name.split(".", maxsplit=1)[0]) for alias in node.names)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if self.guarded_depth or node.level or node.module is None:
            return
        self.imports.append((node.lineno, node.module.split(".", maxsplit=1)[0]))


def test_unconditional_feedbax_imports_are_declared_for_their_namespace() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    pyproject = _load_pyproject(repo_root)

    findings = _find_unapproved_imports(
        sorted((repo_root / "feedbax").rglob("*.py")),
        repo_root=repo_root,
        base_dependencies=_project_dependencies(pyproject),
        web_dependencies=_project_dependencies(pyproject, extra="web"),
    )

    assert findings == []


def test_base_cli_imports_do_not_require_web_runtime_dependencies() -> None:
    script = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        blocked_roots = {"anyio", "fastapi", "httpx", "starlette", "uvicorn"}
        blocked_modules = {
            "feedbax.web.app",
        }

        class BlockWebRuntimeImports(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.partition(".")[0] in blocked_roots or fullname in blocked_modules:
                    raise ModuleNotFoundError(fullname)
                return None

        sys.meta_path.insert(0, BlockWebRuntimeImports())
        importlib.import_module("feedbax.cli")
        importlib.import_module("feedbax.__main__")
        importlib.import_module("feedbax.orchestration.repo_snapshot")

        assert not blocked_modules.intersection(sys.modules)
        assert not blocked_roots.intersection(sys.modules)
        """
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=HANG_SECONDS,
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("module_path", "web_dependencies", "allowed"),
    [
        ("feedbax/web/canary.py", {"anyio"}, True),
        ("feedbax/web/canary.py", set(), False),
        ("feedbax/webish/canary.py", {"anyio"}, False),
    ],
)
def test_web_dependency_import_canary(
    tmp_path: Path, module_path: str, web_dependencies: set[str], allowed: bool
) -> None:
    canary_path = tmp_path / module_path
    canary_path.parent.mkdir(parents=True)
    canary_path.write_text("import anyio\n", encoding="utf-8")

    findings = _find_unapproved_imports(
        [canary_path],
        repo_root=tmp_path,
        base_dependencies=set(),
        web_dependencies=web_dependencies,
    )

    assert (findings == []) == allowed


def _find_unapproved_imports(
    paths: list[Path],
    *,
    repo_root: Path,
    base_dependencies: set[str],
    web_dependencies: set[str],
) -> list[ImportFinding]:
    import_to_distributions = packages_distributions()
    stdlib_modules = set(sys.stdlib_module_names) | {"__future__"}
    findings = []

    for path in paths:
        relative_path = path.relative_to(repo_root)
        module = ".".join(relative_path.with_suffix("").parts)
        dependencies = base_dependencies
        if relative_path.parts[:2] in WEB_NAMESPACES:
            dependencies = base_dependencies | web_dependencies
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        visitor = UnguardedImportVisitor()
        visitor.visit(tree)

        for line, import_name in visitor.imports:
            if import_name in stdlib_modules or import_name == "feedbax":
                continue
            distribution = _distribution_name(import_name, import_to_distributions)
            if distribution in dependencies:
                continue
            findings.append(
                ImportFinding(
                    module=module,
                    path=relative_path,
                    line=line,
                    import_name=import_name,
                    distribution=distribution,
                )
            )

    return sorted(findings)


def _load_pyproject(repo_root: Path) -> dict[str, object]:
    return tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))


def _project_dependencies(pyproject: dict[str, object], *, extra: str | None = None) -> set[str]:
    project = pyproject["project"]
    assert isinstance(project, dict)
    if extra is None:
        dependencies = project["dependencies"]
    else:
        optional_dependencies = project["optional-dependencies"]
        assert isinstance(optional_dependencies, dict)
        dependencies = optional_dependencies[extra]
    assert isinstance(dependencies, list)
    return {_normalize_distribution(str(dependency)) for dependency in dependencies}


def _distribution_name(
    import_name: str,
    import_to_distributions: dict[str, list[str]],
) -> str:
    distributions = import_to_distributions.get(import_name)
    if not distributions:
        return _normalize_distribution(import_name)
    return _normalize_distribution(distributions[0])


def _normalize_distribution(value: str) -> str:
    name = re.split(r"[<>=!~;\[\s]", value, maxsplit=1)[0]
    return name.replace("_", "-").lower()


def _is_type_checking_test(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Name)
        and node.id == "TYPE_CHECKING"
        or isinstance(node, ast.Attribute)
        and node.attr == "TYPE_CHECKING"
    )


def _is_import_error_type(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return node.id in {"ImportError", "ModuleNotFoundError"}
    if isinstance(node, ast.Tuple):
        return any(_is_import_error_type(element) for element in node.elts)
    return False
