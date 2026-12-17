"""Read and compare first-party files without executing project code."""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Callable, Hashable, Mapping
from copy import copy
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from hashlib import sha256
from importlib import metadata
from importlib.machinery import ModuleSpec, PathFinder
from importlib.util import find_spec, resolve_name
from os import path as os_path
from pathlib import Path
import stat
import symtable
import sys
from typing import Literal, Protocol

from packaging.utils import canonicalize_name

from feedbax._real_path import real_path, within
from feedbax.contracts.code_validity import SourceDifference, SourcePath
from feedbax.file_feed import FileStamp, file_stamp
from feedbax.validity.occurrence import DigestTable, stamped_sha256


@dataclass(frozen=True)
class SourceFile:
    data: bytes
    sha256: str
    modified_ns: int


class Keep(Protocol):
    """Returns the value of ``compute``, or the one kept under ``key``."""

    def __call__[T](self, key: Hashable, compute: Callable[[], T]) -> T: ...


def unkept[T](key: Hashable, compute: Callable[[], T]) -> T:
    """The `Keep` that keeps nothing."""
    return compute()


_files: dict[Path, tuple[FileStamp, SourceFile]] = {}


class SourceCatalog:
    """A filesystem view over named roots.

    Every catalog of the process shares one cache of file bytes, and the process one of digests, keyed by file name and
    kept only while the file's stamp is unchanged, so a catalog for another project reads no file that another has
    read. A catalog with ``digests`` also keeps the digests it takes there, for later processes.
    """

    digests: DigestTable | None = None

    def __init__(self, roots: Mapping[str, Path], digests: DigestTable | None = None):
        self._files = _files
        self.digests = digests
        self.set_roots(roots)

    def set_roots(self, roots: Mapping[str, Path]) -> None:
        self.roots = dict(sorted(
            ((name, root.resolve()) for name, root in roots.items()),
            key=lambda item: -len(item[1].parts),
        ))

    def locate(self, path: Path) -> SourcePath | None:
        named = Path(os_path.abspath(path))
        target = real_path(named)
        if not any(within(target, root) for root in self.roots.values()):
            return None
        for name, root in self.roots.items():
            if named != root and within(named, root):
                return SourcePath(scope=name, path=named.relative_to(root).as_posix())
        for name, root in self.roots.items():
            if target != root and within(target, root):
                return SourcePath(scope=name, path=target.relative_to(root).as_posix())
        return None

    def resolve(self, source: SourcePath) -> Path | None:
        if (named := self._named(source)) is None:
            return None
        path = real_path(named)
        return path if any(within(path, item) for item in self.roots.values()) else None

    def _named(self, source: SourcePath) -> Path | None:
        root = self.roots.get(source.scope)
        return root / source.path if root is not None else None

    def file_digest(self, source: SourcePath) -> str | None:
        """Read through the name, so a link retargeted since it was resolved is read where it now points."""
        if self.resolve(source) is None or (path := self._named(source)) is None:
            return None
        try:
            metadata = path.stat()
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(metadata.st_mode):
            return None
        return stamped_sha256(path, metadata, self.digests)

    def read(self, source: SourcePath) -> SourceFile | None:
        named = self._named(source)
        if named is None:
            return None
        try:
            metadata = named.stat()
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(metadata.st_mode):
            return None
        if self.resolve(source) is None:
            return None
        stamp = file_stamp(metadata)
        if (cached := self._files.get(named)) is not None and cached[0] == stamp:
            return cached[1]
        data = named.read_bytes()
        file = SourceFile(data, sha256(data).hexdigest(), metadata.st_mtime_ns)
        self._files[named] = stamp, file
        return file

    def compare_source(
        self, path: SourcePath, before: str, read_archived: Callable[[], bytes], entered: tuple[str, ...],
        keep: Keep = unkept,
    ) -> SourceDifference | None:
        """Read archived bytes only when the present content differs and ``keep`` holds no comparison of the two."""
        try:
            current = self.read(path)
        except OSError:
            return SourceDifference(kind="source", path=path, before=before, after=None, status="unreadable")
        if current is None:
            return SourceDifference(kind="source", path=path, before=before, after=None, status="removed")
        if current.sha256 == before:
            return None
        return compare_source(path, read_archived, before, current, entered, keep)


class RequestSources(SourceCatalog):
    """A catalog's files, each looked at once, for comparing many results in one request."""

    def __init__(self, catalog: SourceCatalog):
        self.roots = catalog.roots
        self._files = catalog._files
        self.digests = catalog.digests
        self._seen: dict[tuple[str, str], SourceFile | None] = {}

    def read(self, source: SourcePath) -> SourceFile | None:
        key = source.scope, source.path
        if key not in self._seen:
            self._seen[key] = super().read(source)
        return self._seen[key]


@lru_cache(maxsize=1)
def plugin_packages() -> dict[str, str]:
    """Read declared plugin package owners without importing their packages."""
    return {
        entry.value: distribution
        for entry in metadata.entry_points(group="feedbax.plugins")
        if entry.dist is not None and entry.dist.name
        and (distribution := canonicalize_name(entry.dist.name)) != "feedbax"
    }


def package_spec(package: str) -> ModuleSpec | None:
    """Find a plugin package on the search path without executing it or its parents."""
    top, *rest = package.split(".")
    spec = find_spec(top)
    for index in range(len(rest)):
        if spec is None or spec.submodule_search_locations is None:
            return None
        spec = PathFinder.find_spec(".".join((top, *rest[:index + 1])), list(spec.submodule_search_locations))
    return spec


def _package_roots(package: str) -> tuple[Path, ...]:
    spec = find_spec(package.partition(".")[0])
    if spec is None:
        return ()
    if spec.submodule_search_locations is not None:
        return tuple(Path(path) for path in spec.submodule_search_locations)
    return (Path(spec.origin).parent,) if spec.origin is not None else ()


def plugin_source_roots(owners: Mapping[str, str]) -> dict[str, Path]:
    """Name each plugin package's top-level folders, whatever this process has imported."""
    return _plugin_source_roots(tuple(sorted(owners.items())), tuple(sys.path))


@lru_cache(maxsize=16)
def _plugin_source_roots(owners: tuple[tuple[str, str], ...], _search: tuple[str, ...]) -> dict[str, Path]:
    roots = {"feedbax": Path(__file__).resolve().parents[1]}
    for package, distribution in owners:
        package_roots = _package_roots(package)
        for index, package_root in enumerate(package_roots):
            suffix = f":{index}" if len(package_roots) > 1 else ""
            roots[f"plugin:{distribution}{suffix}"] = package_root.resolve()
    return roots


@lru_cache(maxsize=16)
def _catalog(project_root: Path | None) -> SourceCatalog:
    return SourceCatalog(_catalog_roots(project_root, plugin_packages()))


def _catalog_roots(project_root: Path | None, owners: Mapping[str, str]) -> dict[str, Path]:
    roots = dict(plugin_source_roots(owners))
    if project_root is not None:
        roots["project"] = real_path(project_root)
    return roots


def source_catalog(project_root: Path | None) -> SourceCatalog:
    result = _catalog(project_root)
    roots = _catalog_roots(project_root, plugin_packages())
    if result.roots != roots:
        result.set_roots(roots)
    return result


@lru_cache(maxsize=16)
def _admission_catalog(roots: tuple[tuple[str, Path], ...], digests: DigestTable | None) -> SourceCatalog:
    return SourceCatalog(dict(roots), digests)


def admission_source_catalog(
    project_root: Path, owners: Mapping[str, str], digests: DigestTable | None = None,
) -> SourceCatalog:
    """Reuse source bytes while the composed package and project roots match; ``digests`` keeps the file digests
    taken, for later processes."""
    return _admission_catalog(tuple(_catalog_roots(project_root, owners).items()), digests)


def module_imports(data: bytes, package: str, entered: frozenset[str]) -> frozenset[str]:
    """Imports in a module's namespace and the bodies entered by the delivery."""
    imports: set[str] = set()
    for required, names in _scoped_imports(data, package):
        if required <= entered:
            imports.update(names)
    return frozenset(imports)


@lru_cache(maxsize=1024)
def _scoped_imports(data: bytes, package: str) -> tuple[tuple[frozenset[str], frozenset[str]], ...]:
    """Each group of a module's imports with the functions that must all be entered to reach it."""
    pending: list[tuple[ast.AST, str, frozenset[str]]] = [(node, "", frozenset()) for node in _parse(data).body]
    groups: dict[frozenset[str], set[str]] = defaultdict(set)
    while pending:
        node, scope, required = pending.pop()
        if isinstance(node, ast.Import):
            groups[required].update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            name = node.module or ""
            if node.level:
                try:
                    name = resolve_name("." * node.level + name, package)
                except ImportError:
                    continue
            groups[required].add(name)
            groups[required].update(f"{name}.{alias.name}" for alias in node.names if alias.name != "*")
        elif isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
            pending.extend((child, scope, required) for child in node.orelse)
        elif isinstance(node, ast.ClassDef):
            pending.extend((child, f"{scope}{node.name}.", required) for child in node.body)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = f"{scope}{node.name}"
            pending.extend((child, name + ".", required | {name}) for child in node.body)
        else:
            pending.extend((child, scope, required) for child in ast.iter_child_nodes(node))
    return tuple((required, frozenset(names)) for required, names in groups.items())


@lru_cache(maxsize=512)
def _parse(data: bytes) -> ast.Module:
    return _parsed(data)


def _parsed(data: bytes) -> ast.Module:
    module = ast.parse(data)
    symtable.symtable(data, "<source>", "exec")
    for node in ast.walk(module):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node, clean=False) is not None:
                del node.body[0]
    return module


class _Projection(ast.NodeTransformer):
    def __init__(self, entered: tuple[str, ...]):
        self.entered = frozenset(entered)
        self.scope: list[str] = []
        self.bodies: dict[str, list[str]] = defaultdict(list)

    def generic_visit(self, node: ast.AST) -> ast.AST:
        projected = copy(node)
        for name, value in ast.iter_fields(node):
            if isinstance(value, ast.AST):
                setattr(projected, name, self.visit(value))
            elif isinstance(value, list):
                setattr(projected, name, [self.visit(item) if isinstance(item, ast.AST) else item for item in value])
        return projected

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        self.scope.append(node.name)
        result = self.generic_visit(node)
        self.scope.pop()
        return result

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
        self.scope.append(node.name)
        name = ".".join(self.scope)
        if name in self.entered or any(item.startswith(name + ".") for item in self.entered):
            body = ast.Module(body=[self.visit(item) for item in node.body], type_ignores=[])
            self.bodies[name].append(ast.dump(body))
        self.scope.pop()
        result = copy(node)
        result.body = []
        return result

    visit_AsyncFunctionDef = visit_FunctionDef


def _label(node: ast.stmt) -> str:
    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        return node.name
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return ast.unparse(node)
    if isinstance(node, ast.Assign):
        return ", ".join(ast.unparse(target) for target in node.targets)
    if isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        return ast.unparse(node.target)
    return f"{type(node).__name__} statement"


def _fingerprint(data: bytes, entered: tuple[str, ...]) -> tuple[tuple[tuple[str, str], ...], dict[str, list[str]]]:
    projector = _Projection(entered)
    module = projector.visit(_parse(data))
    return tuple((ast.dump(node), _label(node)) for node in module.body), dict(projector.bodies)


type _Comparison = tuple[tuple[str, ...], tuple[str, ...]] | Literal["invalid"]
"""What differs between two contents of a file outside the bodies of unentered functions: the changed statements
and the changed entered functions, or that a content cannot be parsed."""


def _compare(archived: bytes, current: bytes, entered: tuple[str, ...]) -> _Comparison:
    try:
        old, old_bodies = _fingerprint(archived, entered)
        new, new_bodies = _fingerprint(current, entered)
    except (SyntaxError, UnicodeError, ValueError):
        return "invalid"
    statements = set()
    comparison = SequenceMatcher(a=[value for value, _ in old], b=[value for value, _ in new], autojunk=False)
    for tag, old_start, old_end, new_start, new_end in comparison.get_opcodes():
        if tag != "equal":
            statements.update(label for _, label in (*old[old_start:old_end], *new[new_start:new_end]))
    functions = tuple(sorted(
        name for name in old_bodies.keys() | new_bodies.keys()
        if old_bodies.get(name) != new_bodies.get(name)
    ))
    return tuple(sorted(statements)), functions


def compare_source(
    path: SourcePath, read_archived: Callable[[], bytes], before: str, current: SourceFile, entered: tuple[str, ...],
    keep: Keep,
) -> SourceDifference | None:
    """Count syntax changes outside the bodies of unentered functions. ``keep`` keeps the comparison by archived
    digest, current digest and entered functions; ``read_archived`` is called only for one it does not hold."""
    comparison = keep(
        ("comparison", before, current.sha256, entered), lambda: _compare(read_archived(), current.data, entered),
    )
    if comparison == "invalid":
        return SourceDifference(kind="source", path=path, before=before, after=current.sha256, status="invalid")
    statements, functions = comparison
    if statements or functions:
        return SourceDifference(
            kind="source",
            path=path, before=before, after=current.sha256, status="changed", statements=statements, functions=functions,
        )
    return None
