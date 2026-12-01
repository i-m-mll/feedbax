"""Command lines for Feedbax-owned Python processes."""

import sys
from pathlib import Path

BYTECODE_DIRECTORY = ".feedbax-bytecode"


def python_argv(interpreter: str, *arguments: str) -> list[str]:
    cache = Path(interpreter).parent.parent / BYTECODE_DIRECTORY
    prefix = ("-X", f"pycache_prefix={cache}") if cache.is_dir() and not cache.is_symlink() else ()
    return [interpreter, "-B", *prefix, *arguments]


def same_python_argv(*arguments: str) -> list[str]:
    isolation = ("-I",) if sys.flags.isolated else ()
    return python_argv(sys.executable, *isolation, *arguments)
