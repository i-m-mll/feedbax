"""Edits inside an Analyze card's composites.

An element is named by its path of keys, ``first/summarize``: the composites it is placed through, then its own key.
Edits are written against the card's document with every composite composed (`compose_placements`), where the path
``/operations/first/base/inline/operations/summarize/...`` reaches inside a composite whether it is inline or names a
document. `placed_edits` stores each such edit by the document rule: inside an inline composite it is an edit of the
interior; inside a composite based on a named document it is a difference on that placement, so the document and its
other placements are unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial

from pydantic import TypeAdapter

from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA, COMPOSITE_SEPARATOR
from feedbax.contracts.project import (
    Differences, DocumentEdit, Payload, Project, RemoveProjectValue, SetProjectValue, diff, json_pointer_parts,
)
from feedbax.contracts.project_resolution import ProjectDiagnostic, compose_placements
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.project_storage import apply_document_differences, stored_keyed_collection
from feedbax.contracts.stored_regions import StoredRegionResolver

_DIFFERENCES = TypeAdapter(Differences)
_INSIDE = ("base", "inline")


def split_element(path: str) -> tuple[tuple[str, ...], str]:
    """The composites an element is placed through, outermost first, and its own key."""
    *composites, key = path.split(COMPOSITE_SEPARATOR)
    return tuple(composites), key


def scope_pointer(composites: Sequence[str]) -> tuple[str, ...]:
    """The pointer parts that reach the interior of the composites ``composites``, in a composed payload."""
    return tuple(part for key in composites for part in ("operations", key, *_INSIDE))


def scoped(composites: Sequence[str], edits: Sequence[DocumentEdit]) -> list[DocumentEdit]:
    """``edits`` of the interior of ``composites``, addressed from the card's composed payload."""
    prefix = scope_pointer(composites)
    return [edit.model_copy(update={"path": pointer((*prefix, *json_pointer_parts(edit.path)))}) for edit in edits]


def composed_view(project: Project, payload: Payload, regions: StoredRegionResolver) -> Payload:
    """``payload`` with every composite composed."""
    view = compose_placements(project.documents.get, payload, regions=regions)
    if isinstance(view, ProjectDiagnostic):
        raise ValueError(view.detail)
    return view


def interior(view: Payload, composites: Sequence[str]) -> Payload:
    """The interior of the composites ``composites`` in the composed payload ``view``."""
    scope = view
    for key in composites:
        element = scope.get("operations", {}).get(key) if isinstance(scope, dict) else None
        if not isinstance(element, dict) or "base" not in element:
            raise ValueError(f"{key!r} is not a composite.")
        scope = element["base"]["inline"]
    return scope


def _placement(payload: Payload, parts: tuple[str, ...]) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """Where the composite that catches an edit at ``parts`` is placed, and the edit's path inside it: the outermost
    composite on the path that names a document. None when every composite on the path is inline."""
    scope, at = payload, 0
    while parts[at:at + 1] == ("operations",) and parts[at + 2:at + 4] == _INSIDE:
        element = scope.get("operations", {}).get(parts[at + 1]) if isinstance(scope, dict) else None
        if not isinstance(element, dict) or not isinstance(base := element.get("base"), dict):
            return None
        if "inline" not in base:
            return parts[:at + 2], parts[at + 4:]
        scope, at = base["inline"], at + 4
    return None


def placed_edits(
    project: Project, payload: Payload, edits: Sequence[DocumentEdit], regions: StoredRegionResolver,
) -> list[DocumentEdit]:
    """``edits``, addressed to ``payload`` with its composites composed, as edits of ``payload`` itself. An edit inside a
    composite that names a document becomes that placement's ``differences``: what its content then differs from the
    document by, none when it no longer differs."""
    from feedbax.web.services.trial_scope import _edited

    direct: list[DocumentEdit] = []
    caught: dict[tuple[str, ...], list[DocumentEdit]] = {}
    for edit in edits:
        found = _placement(payload, json_pointer_parts(edit.path))
        if found is None:
            direct.append(edit)
        else:
            at, inside = found
            caught.setdefault(at, []).append(edit.model_copy(update={"path": pointer(inside)}))
    keyed = partial(stored_keyed_collection, ANALYSIS_SCHEMA)
    for at, inside in caught.items():
        element = payload
        for part in at:
            element = element[part]
        base = interior(composed_view(project, {"operations": {"placed": {"base": element["base"]}}}, regions), ("placed",))
        current = base
        if stored := element.get("differences"):
            current = apply_document_differences(
                ANALYSIS_SCHEMA, base, _DIFFERENCES.validate_python(stored), registries=regions,
            )
        content = _edited(current, inside, "the placed Analysis", keyed)
        differences = _DIFFERENCES.dump_python(diff(base, content, keyed_collection=keyed), mode="json")
        path = pointer((*at, "differences"))
        if differences:
            direct.append(SetProjectValue(op="replace" if "differences" in element else "add", path=path, value=differences))
        elif "differences" in element:
            direct.append(RemoveProjectValue(op="remove", path=path))
    return direct
