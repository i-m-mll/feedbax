"""Module reachability over feedbax: the import graph, its entry points, and the modules no entry point reaches.

``unreachable`` is what ``tests/test_module_reachability.py`` holds. Run as a script, it prints each unreachable module
with who still names it (tests, scripts, rlrmp3's tracked files), and with module names as further arguments, what
else becomes unreachable once those are deleted.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tomllib
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOWNSTREAM = Path(os.environ.get("FEEDBAX_DOWNSTREAM", Path.home() / "dev/rlrmp3"))

MODULE_STRING = re.compile(r"""["']((?:feedbax)(?:\.[A-Za-z_]\w*)+)(?::[A-Za-z_]\w*)?["']""")
"""A module named in a string: ``"feedbax.host.light_worker:main"``, ``run_module('feedbax.desktop.venue_release')``."""
DYNAMIC_PACKAGE = re.compile(r"""f["']((?:feedbax)(?:\.[A-Za-z_]\w*)+)\.\{""")
"""``import_module(f"feedbax.bin.{name}")``: any module of the package can be loaded."""
SIBLING_FILE = re.compile(r"""["']([a-z_]+)\.py["']""")
"""A sibling file named by path, as a process launched by file is."""
ENTRY_FILES = ("makefile", "pyproject.toml", "desktop/", "web/src/")
"""Tracked files outside the package whose mentions of a module are entry points."""


def tracked(repo: Path, *paths: str) -> list[Path]:
    """The files under ``paths`` that git tracks or would track, as they are in the working tree."""
    listed = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "--cached", "--others", "--exclude-standard", *paths],
        capture_output=True, text=True, check=True,
    )
    return [repo / path for path in dict.fromkeys(listed.stdout.split()) if (repo / path).is_file()]


def module_files(root: Path = ROOT) -> dict[str, Path]:
    modules = {}
    for path in tracked(root, "feedbax"):
        if path.suffix != ".py":
            continue
        parts = list(path.relative_to(root).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        modules[".".join(parts)] = path
    return modules


def resolve(names: Iterable[str], modules: Mapping[str, Path]) -> set[str]:
    """The modules that importing each dotted name loads: its longest module prefix and that module's packages."""
    hit = set()
    for name in names:
        parts = name.split(".")
        for end in range(len(parts), 0, -1):
            if ".".join(parts[:end]) in modules:
                hit.update(".".join(parts[:index]) for index in range(1, end + 1))
                break
    return hit & modules.keys()


def _imported(source: str, module: str, is_package: bool) -> set[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = module.split(".") if module else []
                if not is_package:
                    base = base[:-1]
                base = base[: len(base) - (node.level - 1)]
                parent = ".".join(base + ([node.module] if node.module else []))
            else:
                parent = node.module or ""
            names.add(parent)
            names.update(f"{parent}.{alias.name}" for alias in node.names)
    return names


def references(path: Path, module: str, modules: Mapping[str, Path]) -> set[str]:
    """The modules one file loads: by import, by a module name in a string, by a package it loads dynamically, or by
    a sibling file it names."""
    source = path.read_text(errors="ignore")
    is_package = path.name == "__init__.py"
    names = _imported(source, module, is_package) | {match.group(1) for match in MODULE_STRING.finditer(source)}
    found = resolve(names, modules)
    for match in DYNAMIC_PACKAGE.finditer(source):
        package = match.group(1)
        found.update(name for name in modules if name.startswith(package + "."))
    if module:
        package = module if is_package else module.rpartition(".")[0]
        for match in SIBLING_FILE.finditer(source):
            if (sibling := f"{package}.{match.group(1)}") in modules:
                found.add(sibling)
    return found - {module}


def entry_points(root: Path, modules: Mapping[str, Path]) -> set[str]:
    """The console scripts, every module of a plugin entry point's package, every ``__main__``, and modules that the
    build, the desktop app or the page name."""
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    targets = list(project.get("scripts", {}).values())
    plugin_packages = [
        target.partition(":")[0] for group in project.get("entry-points", {}).values() for target in group.values()
    ]
    found = resolve([target.partition(":")[0] for target in targets] + plugin_packages, modules)
    found.update(
        name for name in modules
        if name.endswith("__main__") or any(name.startswith(package + ".") for package in plugin_packages)
    )
    for path in tracked(root, *ENTRY_FILES):
        if path.suffix == ".md" or not path.is_file():
            continue
        text = path.read_text(errors="ignore")
        found |= resolve((match.replace("/", ".") for match in re.findall(r"feedbax(?:[./][A-Za-z_]\w*)+", text)), modules)
    return found


def reach(seeds: Iterable[str], edges: Mapping[str, set[str]]) -> set[str]:
    seen: set[str] = set()
    pending = list(seeds)
    while pending:
        module = pending.pop()
        if module not in seen and module in edges:
            seen.add(module)
            pending.extend(edges[module])
    return seen


def graph(root: Path = ROOT) -> tuple[dict[str, Path], dict[str, set[str]], set[str]]:
    modules = module_files(root)
    edges = {name: references(path, name, modules) for name, path in modules.items()}
    return modules, edges, entry_points(root, modules)


def unreachable(kept: Iterable[str] = (), root: Path = ROOT) -> dict[str, int]:
    """Each module that no entry point and no module of ``kept`` reaches, with its line count."""
    modules, edges, roots = graph(root)
    reached = reach(roots | set(kept), edges)
    return {name: len(path.read_text(errors="ignore").splitlines()) for name, path in modules.items() if name not in reached}


def _users(files: Iterable[Path], modules: Mapping[str, Path], label: str) -> dict[str, set[str]]:
    users = defaultdict(set)
    for path in files:
        if path.suffix == ".py" and path.is_file():
            for name in references(path, "", modules):
                users[name].add(f"{label}:{path}")
    return users


def main(output: str, deleted: list[str]) -> None:
    modules, edges, roots = graph()
    reached = reach(roots, edges)
    tests = _users(tracked(ROOT, "tests"), modules, "test")
    scripts = _users(tracked(ROOT, "scripts"), modules, "script")
    downstream = _users(tracked(DOWNSTREAM, "."), modules, "rlrmp3")
    lines = {name: len(path.read_text(errors="ignore").splitlines()) for name, path in modules.items()}
    rows = [
        dict(
            mod=name, lines=lines[name], reach=name in reached,
            prod_importers=sorted(importer for importer, targets in edges.items() if name in targets),
            tests=len(tests.get(name, ())), scripts=sorted(scripts.get(name, ())), rlrmp3=sorted(downstream.get(name, ())),
        )
        for name in sorted(modules)
    ]
    Path(output).write_text(json.dumps(rows, indent=1))
    dead = [row for row in rows if not row["reach"]]
    print("modules", len(rows), "unreachable", len(dead), "lines", sum(row["lines"] for row in dead))
    for row in sorted(dead, key=lambda row: -row["lines"]):
        print(
            f'{row["lines"]:6} {row["mod"]:70} imp={len(row["prod_importers"])} tests={row["tests"]} '
            f'scripts={len(row["scripts"])} rlr={len(row["rlrmp3"])}'
        )
    if deleted:
        gone = set(deleted)
        pruned = {name: targets - gone for name, targets in edges.items() if name not in gone}
        lost = sorted(reached - reach(roots - gone, pruned) - gone)
        print("deleting", sorted(gone), "makes unreachable:")
        for name in lost:
            print(f"  {lines[name]:5} {name}  tests={len(tests.get(name, ()))} rlr={len(downstream.get(name, ()))}")
        print("  total", sum(lines[name] for name in lost))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
