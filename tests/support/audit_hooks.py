"""Record every Python audit hook this process adds once `tests/conftest.py` starts importing.

An audit hook runs on every audited event (each `open`, `compile`, `exec`, and `id`), so one added by a dependency or a
test module costs every test in the process.
"""

import sys

ADDED: list[str] = []
_add_audit_hook = sys.addaudithook


def _recorded(hook) -> None:
    ADDED.append(f"{hook.__module__}.{hook.__qualname__}")
    _add_audit_hook(hook)


def record_audit_hooks() -> None:
    sys.addaudithook = _recorded
