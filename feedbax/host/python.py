"""Command lines for Feedbax-owned Python processes."""

import subprocess
import sys
from pathlib import Path

BYTECODE_DIRECTORY = ".feedbax-bytecode"
"""Where an environment keeps its bytecode, every file of which holds its source's hash for Python to check."""

_SAVE_BYTECODE = Path(__file__).with_name("bytecode.py")


def _bytecode(interpreter: str) -> Path | None:
    directory = Path(interpreter).parent.parent / BYTECODE_DIRECTORY
    return directory if directory.is_dir() and not directory.is_symlink() else None


def python_argv(interpreter: str, *arguments: str) -> list[str]:
    bytecode = _bytecode(interpreter)
    prefix = ("-X", f"pycache_prefix={bytecode}") if bytecode is not None else ()
    return [interpreter, "-B", *prefix, *arguments]


def same_python_argv(*arguments: str) -> list[str]:
    isolation = ("-I",) if sys.flags.isolated else ()
    return python_argv(sys.executable, *isolation, *arguments)


def save_bytecode(*folders: Path) -> subprocess.Popen | None:
    """Start saving bytecode for the standard library and ``folders``, or do nothing if this environment keeps none.

    Python processes never save bytecode themselves, and ``uv sync`` compiles only installed packages.
    """
    if _bytecode(sys.executable) is None:
        return None
    return subprocess.Popen(python_argv(sys.executable, "-I", "-S", str(_SAVE_BYTECODE), *map(str, folders)))
