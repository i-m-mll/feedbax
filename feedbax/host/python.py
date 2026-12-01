"""Command lines for Feedbax-owned Python processes."""

import sys


def python_argv(interpreter: str, *arguments: str, pycache_prefix: str | None = None) -> list[str]:
    bytecode = ("-B",) if pycache_prefix is None else ("-X", f"pycache_prefix={pycache_prefix}")
    return [interpreter, *bytecode, *arguments]


def same_python_argv(*arguments: str) -> list[str]:
    isolation = ("-I",) if sys.flags.isolated else ()
    pycache = None if sys.dont_write_bytecode else sys.pycache_prefix
    return python_argv(sys.executable, *isolation, *arguments, pycache_prefix=pycache)
