"""Save bytecode for the standard library and the source folders named as arguments.

Run as a script with ``-I -S``, so ``sys.path`` holds only the standard library. Each saved file holds its source's
hash, which Python checks when it loads the file, so this can run while other processes import or someone edits.
"""

import compileall
from importlib.util import MAGIC_NUMBER, cache_from_source, source_hash
import os
from py_compile import PycInvalidationMode
import sys

_CHECKED_HASH = MAGIC_NUMBER + (0b11).to_bytes(4, "little")
_NOT_IMPORTED = {"__pycache__", "site-packages", "test"}


def _saved(source: str) -> bool:
    try:
        with open(cache_from_source(source), "rb") as bytecode:
            header = bytecode.read(16)
        with open(source, "rb") as text:
            return header == _CHECKED_HASH + source_hash(text.read())
    except OSError:
        return False


def main(folders: list[str]) -> None:
    for root in folders:
        for folder, subfolders, names in os.walk(root):
            subfolders[:] = (name for name in subfolders if name not in _NOT_IMPORTED)
            for name in names:
                source = os.path.join(folder, name)
                if name.endswith(".py") and not _saved(source):
                    # A source that does not compile fails where it is imported.
                    compileall.compile_file(
                        source, force=True, quiet=2, invalidation_mode=PycInvalidationMode.CHECKED_HASH,
                    )


if __name__ == "__main__":
    main([*sys.path, *sys.argv[1:]])
