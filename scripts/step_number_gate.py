"""Type-check the modules that handle step-label numbers, and fail on an error that concerns them.

The gate checks the module that defines the step-number types and every module that imports it, found by search.
It fails on any error in the defining module, which is strict, and on any error elsewhere whose message names
`StepIdentity`, `StepNumber` or `StepNames`. A fixture of misuses is checked in the same run and every line it marks
must be reported, so a gate that stops seeing the types fails too.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFINING = Path("feedbax/contracts/step_numbers.py")
FIXTURE = Path("scripts/gate_fixtures/step_number_misuse.py")
SEARCHED = ("feedbax", "tests", "scripts")
TYPES = re.compile(r"\b(?:StepIdentity|StepNumber|StepNames)\b")
MISUSE = "# misuse"


def module_name(path: Path) -> str:
    return ".".join(path.with_suffix("").parts)


def imports(path: Path, tree: ast.AST, module: str) -> bool:
    package, _, leaf = module.rpartition(".")
    own = module_name(path.relative_to(ROOT)).split(".")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(alias.name == module for alias in node.names):
            return True
        if not isinstance(node, ast.ImportFrom):
            continue
        base = node.module or ""
        if node.level:
            base = ".".join((*own[: len(own) - node.level], *([base] if base else [])))
        if base == module or (base == package and any(alias.name == leaf for alias in node.names)):
            return True
    return False


def importers() -> list[Path]:
    module = module_name(DEFINING)
    found = []
    for directory in SEARCHED:
        for path in sorted((ROOT / directory).rglob("*.py")):
            relative = path.relative_to(ROOT)
            if relative in (DEFINING, FIXTURE) or "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            if DEFINING.stem in text and imports(path, ast.parse(text), module):
                found.append(relative)
    return found


def pyright(files: list[Path]) -> list[dict]:
    command = [sys.executable, "-m", "pyright", "--outputjson", *map(str, files)]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False, timeout=300)
    try:
        return json.loads(result.stdout)["generalDiagnostics"]
    except (json.JSONDecodeError, KeyError) as exc:
        raise RuntimeError(f"pyright gave no report (exit {result.returncode}): {result.stderr.strip()}") from exc


def check() -> tuple[list[str], int]:
    checked = importers()
    diagnostics = [d for d in pyright([DEFINING, *checked, FIXTURE]) if d["severity"] == "error"]
    failures: list[str] = []
    reported_fixture: set[int] = set()
    for diagnostic in diagnostics:
        path = Path(diagnostic["file"]).resolve().relative_to(ROOT)
        line = diagnostic["range"]["start"]["line"] + 1
        message = diagnostic["message"].replace("\n", " | ")
        if path == FIXTURE:
            if TYPES.search(message):
                reported_fixture.add(line)
        elif path == DEFINING or TYPES.search(message):
            failures.append(f"{path}:{line}: {message}")
    marked = {
        number for number, text in enumerate((ROOT / FIXTURE).read_text(encoding="utf-8").splitlines(), 1)
        if text.rstrip().endswith(MISUSE)
    }
    failures.extend(f"{FIXTURE}:{line}: misuse not reported" for line in sorted(marked - reported_fixture))
    print(f"step-number gate: {len(checked)} importing modules, {len(reported_fixture & marked)}/{len(marked)} misuses reported")
    return failures, len(checked)


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    started = time.perf_counter()
    failures, _ = check()
    for failure in failures:
        print(failure)
    print(f"step-number gate: {'failed, ' + str(len(failures)) + ' findings' if failures else 'passed'} in {time.perf_counter() - started:.1f}s")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
