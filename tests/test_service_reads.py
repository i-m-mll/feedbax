"""The Studio services and routes read what a compile made, and make none of it themselves.

A document is composed, a step's Sets merged and a family expanded once, by the compile, and a service reads the
result from the plan; it imports none of ``COMPILE_ONLY``. ``UNCONVERTED`` lists each module that still does, with the
names; it may only shrink.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLIENTS = ("feedbax/web/services", "feedbax/web/api")
COMPILE_ONLY = frozenset({
    "compose_document", "compose_step", "step_set_fields", "expand_family", "expand_members", "compile_project",
})

UNCONVERTED: dict[str, frozenset[str]] = {
    "feedbax.web.services.analysis_groups": frozenset({"compose_document"}),
    "feedbax.web.services.analyze_authoring": frozenset({"compose_document"}),
    "feedbax.web.services.evaluate_sources": frozenset({"compose_document"}),
    "feedbax.web.services.loaded_models": frozenset({"compose_document"}),
    "feedbax.web.services.model_field": frozenset({"compose_document"}),
    "feedbax.web.services.model_scope": frozenset({"compose_document", "step_set_fields"}),
    "feedbax.web.services.result_keeping": frozenset({"compose_document"}),
    # Writes a step's Sets in trials from the authored step, which the plan holds only with each variant's patches.
    "feedbax.web.services.set_authoring": frozenset({"step_set_fields"}),
    # Every member of a family is drawn until the Set view asks for the members shown.
    "feedbax.web.services.set_view": frozenset({"expand_family", "step_set_fields"}),
    "feedbax.web.services.train_start": frozenset({"compose_step"}),
    "feedbax.web.services.trial_authoring": frozenset({
        "compose_document", "compose_step", "expand_family", "step_set_fields",
    }),
    "feedbax.web.services.trial_fields": frozenset({"expand_family"}),
    "feedbax.web.services.trial_scope": frozenset({"compose_document", "compose_step", "step_set_fields"}),
}


def _imported() -> dict[str, frozenset[str]]:
    found = {}
    for folder in CLIENTS:
        for path in sorted((ROOT / folder).rglob("*.py")):
            names = frozenset(
                alias.name for node in ast.walk(ast.parse(path.read_text(), str(path)))
                if isinstance(node, ast.ImportFrom) for alias in node.names
            ) & COMPILE_ONLY
            if names:
                found[".".join(path.relative_to(ROOT).with_suffix("").parts)] = names
    return found


def test_no_service_or_route_imports_what_only_a_compile_makes() -> None:
    """Caught: a service composes, merges or expands a stored document again instead of reading the compile's."""
    imported = _imported()
    assert imported == UNCONVERTED, {
        "new": {module: names - UNCONVERTED.get(module, frozenset()) for module, names in imported.items()
                if names - UNCONVERTED.get(module, frozenset())},
        "converted, to remove from UNCONVERTED": {
            module: names - imported.get(module, frozenset()) for module, names in UNCONVERTED.items()
            if names - imported.get(module, frozenset())
        },
    }
