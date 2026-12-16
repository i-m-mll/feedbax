"""Find and rewrite every authored reference to a keyed project member, and set members' labels."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from itertools import count
import json
import re
from typing import Any, Literal
import unicodedata

from pydantic import JsonValue

from feedbax.contracts.document_kinds import document_kinds, role_schemas
from feedbax.contracts.project import (
    Document, Project, Step, diff, member_name,
)
from feedbax.contracts.project_inputs import DocumentReference, NamedSubset, StepReference
from feedbax.contracts.project_resolution import ProjectDiagnostic, compose_document
from feedbax.contracts.stored_regions import StoredRegionResolver
from feedbax.contracts.result_address import (
    ANALYSIS_SCHEMA, ELEMENT_FAMILIES, ElementHolders, payload_elements, project_holders,
)
from feedbax.contracts.studio_project import MemberFamily, StudioMemberName

type _Json = Any
type _Rename = Callable[[str], str]


def generated_name(base: str, taken: Callable[[str], bool], separator: str = "-") -> str:
    """The name Studio gives a member it creates: ``base`` while it is free, then the first free numbered name.
    """
    name, number = base, 2
    while taken(name):
        name, number = f"{base}{separator}{number}", number + 1
    return name



def figure_role_names(roles: Iterable[str]) -> dict[str, str]:
    """The name Studio shows for each of a figure's data roles: "Data", "Data 2", ... in the figure's order."""
    names: dict[str, str] = {}
    taken = set()
    for role in roles:
        names[role] = name = generated_name("Data", taken.__contains__, separator=" ")
        taken.add(name)
    return names


def allocate_member_name(
    base: str, labels: set[str], taken: Callable[[str], bool], fallback: str,
    *, copy: bool = False, key_base: str | None = None,
) -> StudioMemberName:
    """Allocate a presentation label and a distinct key for a member being authored."""
    stem, _, suffix = base.rpartition(" ")
    if copy and stem and len(suffix) < 10 and suffix.isascii() and suffix.isdigit() and int(suffix) >= 2:
        label = next(name for number in count(int(suffix) + 1) if (name := f"{stem} {number}") not in labels)
    else:
        label = generated_name(base, lambda name: name in labels or copy and name == base, " ")
    decomposed = unicodedata.normalize("NFKD", label)
    normalized = re.sub(r"[^a-z0-9_]+", "-", "".join(
        symbol for symbol in decomposed if not unicodedata.category(symbol).startswith("M")
    ).lower()).strip("-")
    return StudioMemberName(id=generated_name(key_base or normalized or fallback, taken), label=label)


def new_document_name(
    documents: Mapping[str, Document], schema: str, base: str | None = None, *, copy: bool = False,
) -> StudioMemberName:
    """Allocate within the picker family, with a key available across all documents."""
    kind = document_kinds()[schema]
    family = role_schemas(kind.role)
    labels = {document.label for document in documents.values() if document.schema_id in family}
    return allocate_member_name(base or kind.label, labels, documents.__contains__, kind.key_stem, copy=copy)


def numbered_document_label(documents: Mapping[str, Document], schema: str, base: str) -> str:
    return new_document_name(documents, schema, base, copy=True).label


def duplicate_document_name(documents: Mapping[str, Document], member: str, key: str | None) -> tuple[str, str]:
    source = documents[member]
    name = new_document_name(documents, source.schema_id, source.label, copy=True)
    return key or name.id, name.label


def new_step_name(steps: Mapping[str, Step], kind: str, base: str | None = None) -> StudioMemberName:
    """Allocate within the kinds of step that can use the same default label."""
    labels = {step.label for step in steps.values() if step.kind == kind}
    return allocate_member_name(
        base or kind.capitalize(), labels, steps.__contains__, kind, copy=base is not None, key_base=kind,
    )


def _renamed_prefix(family: str, old: str, new: str) -> _Rename:
    """Rewrite a sweep target that addresses the member by name, `<family>.<name>...`."""
    prefix = f"{family}.{old}"

    def rename(path: str) -> str:
        if path == prefix or path.startswith(prefix + "."):
            return f"{family}.{new}" + path.removeprefix(prefix)
        return path

    return rename


def _renamed_patch_targets(patchset: _Json, rename: _Rename) -> _Json:
    if patchset is None or "patches" not in patchset:
        return patchset
    return {**patchset, "patches": {rename(path): patch for path, patch in patchset["patches"].items()}}


def _copied_patch_targets(patchset: _Json, copy: _Rename) -> _Json:
    """Add, beside each patch whose target ``copy`` rewrites, the same patch at the rewritten target."""
    if patchset is None or "patches" not in patchset:
        return patchset
    patches = patchset["patches"]
    return {**patchset, "patches": {**patches, **{copy(path): patch for path, patch in patches.items() if copy(path) != path}}}


def _mapped_sweep(sweep: _Json, patchset: Callable[[_Json], _Json], path: _Rename) -> _Json:
    """Map the patch sets of a sweep's rows, exceptions and value axes, and the paths of its path axes."""
    if sweep is None:
        return sweep
    sweep = dict(sweep)
    for section in ("rows", "exceptions"):
        if section in sweep:
            sweep[section] = {name: patchset(item) for name, item in sweep[section].items()}
    axes = {}
    for name, axis in sweep.get("axes", {}).items():
        if axis is not None and "path" in axis:
            axis = {**axis, "path": path(axis["path"])}
        elif axis is not None and isinstance(values := axis.get("values"), dict):
            axis = {**axis, "values": {key: patchset(item) for key, item in values.items()}}
        axes[name] = axis
    if "axes" in sweep:
        sweep["axes"] = axes
    return sweep


def _renamed_sweep(sweep: _Json, rename: _Rename) -> _Json:
    """Rewrite the targets of a sweep's rows, exceptions and axes, the only places targets are authored."""
    return _mapped_sweep(sweep, lambda item: _renamed_patch_targets(item, rename), rename)


def _renamed_sweeps(project: dict[str, JsonValue], rename: _Rename) -> dict[str, JsonValue]:
    """Rewrite the targets of the project's sweep (its variants) and of every step's sweep."""
    project = dict(project)
    if "sweep" in project:
        project["sweep"] = _renamed_sweep(project["sweep"], rename)
    if "steps" in project:
        project["steps"] = {
            name: {**step, "sweep": _renamed_sweep(step["sweep"], rename)} if "sweep" in step else step
            for name, step in project["steps"].items()
        }
    return project


def _member_references(
    project: dict[str, JsonValue], family: MemberFamily, old: str, new: str | None, regions: StoredRegionResolver,
) -> dict[str, JsonValue]:
    """Rewrite named references, or hold the spelling when an unused key would capture them."""
    holders: ElementHolders | None = None
    references = (
        (("document", DocumentReference), ("subset", NamedSubset))
        if family == "documents" else (("step", StepReference),)
    )

    def rewrite(value: _Json) -> _Json:
        nonlocal holders
        if isinstance(value, dict):
            if not value.get("unresolved"):
                for field, reference in references:
                    if value.get(field) != old or not value.keys() <= reference.model_fields.keys():
                        continue
                    if field == "step" and (element := value.get("element")) is not None:
                        if holders is None:
                            holders = project_holders(Project.model_validate(project), regions=regions)
                        resolved = holders.card_of(old, element)
                        if isinstance(resolved, str):
                            return value | {field: new if resolved == old and new is not None else resolved}
                        return value | {"unresolved": True}
                    return value | ({field: new} if new is not None else {"unresolved": True})
            return {key: rewrite(item) for key, item in value.items()}
        if isinstance(value, list):
            return [rewrite(item) for item in value]
        return value

    return _renamed_sweeps(
        rewrite(project),
        _renamed_prefix(family, old, f"?{old}" if new is None else new),
    )


def preserve_dangling_member(
    project: dict[str, JsonValue], family: MemberFamily, key: str, regions: StoredRegionResolver,
) -> dict[str, JsonValue]:
    """Keep references to a missing member unresolved when its spelling becomes a valid key."""
    return _member_references(project, family, key, None, regions)


def label_member(
    project: dict[str, JsonValue], family: Literal["documents", "steps", "elements"], member: str, label: str,
    *, regions: StoredRegionResolver, document: str | None = None,
) -> dict[str, JsonValue]:
    """Return the project with the document's, step's, or ``document``'s operation's or figure's, label set.

    A based document holds an element's label as a difference from its base, and holds none when the base has the
    same label. A document's own label is not composed from its base.
    """
    if family in ("documents", "steps"):
        entry = project[family][member] | {"label": label}
        return {**project, family: {**project[family], member: entry}}
    assert document is not None
    typed = Project.model_validate(project)
    composed = compose_document(typed.documents.get, document, regions=regions)
    if isinstance(composed, ProjectDiagnostic):
        raise ValueError(f"{member_name(typed.documents, document)} cannot be composed: {composed.detail}")
    payload = deepcopy(composed.payload)
    section = next((name for name in ELEMENT_FAMILIES if member in payload.get(name, {})), None)
    if section is None:
        raise KeyError(member)
    payload[section][member]["label"] = label
    entry = project["documents"][document]
    if "payload" in entry:
        entry = {**entry, "payload": payload}
    else:
        base = compose_document(typed.documents.get, entry["base"]["document"], regions=regions)
        if isinstance(base, ProjectDiagnostic):
            raise ValueError(f"{member_name(typed.documents, document)}'s base cannot be composed: {base.detail}")
        entry = {**entry, "differences": {
            path: change.model_dump(mode="json") for path, change in diff(base.payload, payload).items()
        }}
    return {**project, "documents": {**project["documents"], document: entry}}


def _wires_renamed(value: _Json, old: str, new: str | None) -> _Json:
    """Rewrite every operation dataset wire `{element, product}` from ``old`` at any depth."""
    if isinstance(value, dict):
        if value.keys() == {"element", "product"} and value["element"] == old:
            return value | ({"element": new} if new is not None else {"unresolved": True})
        return {key: _wires_renamed(item, old, new) for key, item in value.items()}
    if isinstance(value, list):
        return [_wires_renamed(item, old, new) for item in value]
    return value


def _analysis_value_renamed(parts: tuple[str, ...], value: _Json, old: str, new: str) -> _Json:
    """Rewrite the value an Analysis payload holds at ``parts`` for the element key ``old`` becoming ``new``."""
    if not parts and isinstance(value, dict):
        return {
            key: _analysis_value_renamed((key,), item, old, new) if key in ELEMENT_FAMILIES else item
            for key, item in value.items()
        }
    if len(parts) == 1 and isinstance(value, dict):
        return {
            new if key == old else key: _analysis_value_renamed((*parts, key), item, old, new)
            for key, item in value.items()
        }
    if len(parts) == 2 and isinstance(value, dict):
        return {
            key: _analysis_value_renamed((*parts, key), item, old, new) if key == "inputs" else item
            for key, item in value.items()
        }
    if parts[2:3] != ("inputs",):
        return value
    if len(parts) >= 4 and parts[2] == "inputs" and parts[-1] == "element" and value == old:
        return new
    return _wires_renamed(_wires_renamed(value, new, None), old, new)


def _reads(steps: dict[str, _Json], name: str, documents: frozenset[str]) -> bool:
    """Whether step ``name``'s base chain reaches one of ``documents``."""
    seen = set()
    while name in steps and name not in seen:
        seen.add(name)
        base = steps[name].get("base", {})
        if base.get("unresolved"):
            return False
        if base.get("document") in documents:
            return True
        name = base.get("step")
    return False


def fresh_element_keys(payload: dict[str, JsonValue], taken: set[str]) -> dict[str, JsonValue]:
    """An Analysis payload whose operations and figures are given keys outside ``taken``, `<key>-2` first."""
    for old in sorted(payload_elements(payload)):
        new = generated_name(old, lambda name, old=old: name == old or name in taken)
        taken.add(new)
        payload = _analysis_value_renamed((), payload, old, new)
    return payload


def duplicate_step(
    project: dict[str, JsonValue], presentation: dict[str, JsonValue], old: str, new: str, label: str,
) -> tuple[dict[str, JsonValue], dict[str, JsonValue]]:
    """Return the project and presentation with step ``old`` copied as ``new``, reading the same documents and inputs.

    A step's own sweep addresses the step relative to itself and is copied as it is. Each
    patch the project's sweep makes to ``old`` it also makes to ``new``, so that the copy
    compiles to the same requests as its source; a project sweep axis whose path addresses
    ``old`` is one path and stays on ``old``.
    """
    copied = {**project, "steps": {**project["steps"], new: {**project["steps"][old], "label": label}}}
    if "sweep" in project:
        retarget = _renamed_prefix("steps", old, new)
        copied["sweep"] = _mapped_sweep(project["sweep"], lambda item: _copied_patch_targets(item, retarget), lambda path: path)
    shown = dict(presentation)
    if old in shown.get("steps", {}):
        shown["steps"] = {**shown["steps"], new: shown["steps"][old]}
    return copied, shown


def regroup_refusal(project: dict[str, JsonValue], step: str) -> str | None:
    """Why Split and Merge cannot change the Analyze card ``step``, or None when they can.

    They move element keys between documents, so each document involved is read by its one card, has no base and
    has nothing based on it; a moved key would otherwise have two holders. A swept card's rows are not one input
    selection, so a sweep, a delta or a requirement on the card, or a variant changing it, refuses them too.
    """
    steps = project.get("steps", {})
    card = steps.get(step)
    if card is None or card["kind"] != "analyze":
        return "Not an Analyze card."
    base = card["base"]
    document = base.get("document") if base.keys() == {"document"} else None
    entry = project.get("documents", {}).get(document) if document is not None else None
    if entry is None or entry.get("schema") != ANALYSIS_SCHEMA:
        return "Its Analysis is not a document of its own."
    if "base" in entry or any(other.get("base") == {"document": document} for other in project["documents"].values()):
        return "Its Analysis document is based."
    if [name for name in steps if _reads(steps, name, frozenset({document}))] != [step]:
        return "Its Analysis document is shared."
    if card.get("sweep") or card.get("deltas") or card.get("requires"):
        return "It has a sweep."
    targets: set[str] = set()

    def collect(path: str) -> str:
        targets.add(path)
        return path

    _mapped_sweep(project.get("sweep"), lambda item: _renamed_patch_targets(item, collect), collect)
    if any(target.startswith((f"steps.{step}.", f"documents.{document}.")) for target in targets):
        return "A variant changes it."
    return None


def regroup_refused(project: Project) -> frozenset[str]:
    """The Analyze cards whose Split and Merge are disabled (`regroup_refusal`)."""
    dumped = project.model_dump(mode="json", by_alias=True, exclude_unset=True)
    return frozenset(
        name for name, step in project.steps.items()
        if step.kind == "analyze" and regroup_refusal(dumped, name) is not None
    )


def _references_retargeted(
    project: dict[str, JsonValue], elements: set[str], cards: set[str], card: str, regions: StoredRegionResolver,
) -> dict:
    """Rewrite each step's input reference to one of ``elements`` resolving to one of ``cards`` to qualify it by ``card``."""
    holders = project_holders(Project.model_validate(project), regions=regions)

    def rewrite(value: _Json) -> _Json:
        if isinstance(value, dict):
            if (not value.get("unresolved") and value.get("element") in elements
                and "product" in value and "step" in value):
                if holders.card_of(value["step"], value["element"]) in cards:
                    return {**value, "step": card}
                return value
            return {key: rewrite(item) for key, item in value.items()}
        if isinstance(value, list):
            return [rewrite(item) for item in value]
        return value

    return {
        name: {**step, "inputs": rewrite(step["inputs"])} if "inputs" in step else step
        for name, step in project["steps"].items()
    }


def _renamed_input(renamed: dict[str, _Json], _role: str, source: _Json) -> _Json:
    return renamed[source["input"]] if "input" in source else source


def _wired(element: dict[str, _Json], wire: Callable[[str, _Json], _Json]) -> dict[str, _Json]:
    return {**element, "inputs": {role: wire(role, source) for role, source in element.get("inputs", {}).items()}}


def _moved_presentation(entry: dict[str, _Json], moved: set[str]) -> tuple[dict[str, _Json], dict[str, _Json]]:
    """Partition a document's presentation into what stays and what moves with the elements ``moved``."""
    stays, moves = dict(entry), {}
    for section in ("positions", "flipped", "collapsed"):
        if section in entry:
            stays[section] = {key: item for key, item in entry[section].items() if key not in moved}
            moves[section] = {key: item for key, item in entry[section].items() if key in moved}
    if "waypoints" in entry:
        def target(key: str) -> str | None:
            try:
                return json.loads(key)[0]
            except (ValueError, TypeError, IndexError):
                return None

        stays["waypoints"] = {key: item for key, item in entry["waypoints"].items() if target(key) not in moved}
        moves["waypoints"] = {key: item for key, item in entry["waypoints"].items() if target(key) in moved}
    if "camera" in entry:
        moves["camera"] = entry["camera"]
    return stays, moves


def split_card(
    project: dict[str, JsonValue], presentation: dict[str, JsonValue], step: str, elements: set[str],
    document: StudioMemberName, card: StudioMemberName, regions: StoredRegionResolver,
) -> tuple[dict[str, JsonValue], dict[str, JsonValue]]:
    """Return the project and presentation with ``elements`` of Analyze card ``step`` moved to ``document``, read by
    the new card ``card``.

    A wire the cut crosses becomes a role of the reading side bound to the operation's output in the other card, so
    every operation and figure plans the request it planned before. The new card takes the bindings of the roles its
    elements read; a role no element of the old card reads any longer leaves it. References to a moved element are
    qualified by the new card.
    """
    if (refusal := regroup_refusal(project, step)) is not None:
        raise ValueError(refusal)
    source = project["steps"][step]["base"]["document"]
    payload = project["documents"][source]["payload"]
    held = payload_elements(payload)
    if not elements or not elements < held:
        raise ValueError("Choose some, not all, of the card's operations and figures.")
    declarations = payload.get("inputs", {})
    bindings = project["steps"][step].get("inputs", {})

    def side(names: set[str], other: str) -> tuple[dict[str, _Json], dict[str, _Json], dict[str, _Json], set[str]]:
        """One side's elements, declarations and bindings; a wire from the other side becomes a role."""
        roles: dict[str, _Json] = {}
        bound: dict[str, _Json] = {}
        cut: dict[tuple[str, str], str] = {}
        read = {
            source["input"] for family in ELEMENT_FAMILIES for name, element in payload.get(family, {}).items()
            if name in names for source in element.get("inputs", {}).values() if "input" in source
        }
        for role in sorted(read):
            if role in declarations:
                roles[role] = deepcopy(declarations[role])
            if role in bindings:
                bound[role] = deepcopy(bindings[role])

        def wire(_: str, source: _Json) -> _Json:
            if source.get("unresolved") or source.get("element") not in held - names:
                return source
            edge = source["element"], source["product"]
            if edge not in cut:
                role = generated_name(
                    source["product"], lambda name: name in roles or name in declarations or name in bindings or name in read,
                )
                cut[edge] = role
                roles[role] = {"kind": "dataset", "cardinality": "one"}
                bound[role] = {"step": other, "element": edge[0], "product": edge[1]}
            return {"input": cut[edge]}

        sections = {
            family: {
                name: _wired(element, wire)
                for name, element in payload.get(family, {}).items() if name in names
            }
            for family in ELEMENT_FAMILIES
        }
        return {family: members for family, members in sections.items() if members}, roles, bound, read

    moved, moved_roles, moved_bound, moved_reads = side(elements, step)
    kept, kept_roles, kept_bound, kept_reads = side(held - elements, card.id)
    # A role no element reads stays where it is.
    unread = {
        role: declaration for role, declaration in declarations.items()
        if role not in kept_reads and role not in moved_reads
    }
    kept_roles = {**unread, **kept_roles}
    kept_bound = {
        **{role: binding for role, binding in bindings.items() if role not in kept_reads and role not in moved_reads},
        **kept_bound,
    }
    old = {**payload, **kept, "inputs": kept_roles}
    for family in ELEMENT_FAMILIES:
        if family not in kept:
            old.pop(family, None)
    new = {**{key: payload[key] for key in ("schema_version",) if key in payload}, "inputs": moved_roles, **moved}
    documents = {
        **project["documents"],
        source: {**project["documents"][source], "payload": old},
        document.id: {"schema": ANALYSIS_SCHEMA, "label": document.label, "payload": new},
    }
    original = project["steps"][step]
    steps = _references_retargeted(project, elements, {step}, card.id, regions)
    steps[step] = {**steps[step], "inputs": kept_bound}
    steps[card.id] = {
        "kind": "analyze", "label": card.label, "base": {"document": document.id}, "inputs": moved_bound,
        **({"group": original["group"]} if "group" in original else {}),
    }
    split = {**project, "documents": documents, "steps": steps}
    shown = dict(presentation)
    if source in shown.get("documents", {}):
        stays, moves = _moved_presentation(shown["documents"][source], elements)
        shown["documents"] = {**shown["documents"], source: stays, document.id: moves}
    return split, shown


def merge_cards(
    project: dict[str, JsonValue], presentation: dict[str, JsonValue], card: str, others: list[str],
    regions: StoredRegionResolver,
) -> tuple[dict[str, JsonValue], dict[str, JsonValue]]:
    """Return the project and presentation with Analyze cards ``others`` joined into ``card``, the inverse of Split.

    Their operations and figures move into ``card``'s document; a role bound to an operation's output in one of the
    joined cards becomes the wire it stood for, and roles bound to the same source with the same declaration become
    one. The other cards and their documents are removed, and references to a moved element are qualified by ``card``.
    """
    cards = [card, *others]
    if len(set(cards)) != len(cards) or not others:
        raise ValueError("Choose two or more distinct Analyze cards.")
    for name in cards:
        if (refusal := regroup_refusal(project, name)) is not None:
            raise ValueError(f"{project['steps'][name]['label'] if name in project['steps'] else name}: {refusal}")
    holders = project_holders(Project.model_validate(project), regions=regions)
    joined = set(cards)
    target = project["steps"][card]["base"]["document"]
    payload = deepcopy(project["documents"][target]["payload"])
    roles: dict[str, _Json] = {}
    bound: dict[str, _Json] = {}
    role_names: set[str] = set()
    sections: dict[str, dict[str, _Json]] = {family: {} for family in ELEMENT_FAMILIES}
    moved: set[str] = set()
    shown = dict(presentation)
    documents = dict(project["documents"])
    merged_presentation: dict[str, _Json] = dict(shown.get("documents", {}).get(target, {}))

    def joins(binding: _Json) -> bool:
        return (
            isinstance(binding, dict) and not binding.get("unresolved")
            and "element" in binding and holders.card_of(binding.get("step"), binding["element"]) in joined
        )

    def held_selection(binding: _Json) -> _Json:
        if isinstance(binding, list):
            return [held_selection(item) for item in binding]
        return binding | {"unresolved": True} if joins(binding) else binding

    for name in cards:
        document = project["steps"][name]["base"]["document"]
        own = project["documents"][document]["payload"]
        declarations = own.get("inputs", {})
        bindings = project["steps"][name].get("inputs", {})
        used = {
            wire["input"] for family in ELEMENT_FAMILIES for item in own.get(family, {}).values()
            for wire in item.get("inputs", {}).values() if "input" in wire
        }
        renamed: dict[str, _Json] = {}
        for role in dict.fromkeys((*declarations, *bindings, *sorted(used))):
            declaration = declarations.get(role)
            binding = bindings.get(role)
            if declaration is not None and joins(binding) and binding.keys() == {"step", "element", "product"}:
                renamed[role] = {"element": binding["element"], "product": binding["product"]}
                continue
            binding = held_selection(binding)
            same = next((
                existing for existing, prior in roles.items()
                if prior == declaration and bound.get(existing) == binding
            ), None)
            if same is None:
                same = generated_name(role, role_names.__contains__)
                role_names.add(same)
                if declaration is not None:
                    roles[same] = deepcopy(declaration)
                if binding is not None or role in bindings:
                    bound[same] = deepcopy(binding)
            renamed[role] = {"input": same}

        wire = partial(_renamed_input, renamed)
        for family in ELEMENT_FAMILIES:
            for element, value in own.get(family, {}).items():
                if any(element in members for members in sections.values()):
                    raise ValueError(f"The joined cards both contain {value['label']}.")
                sections[family][element] = _wired(value, wire)
                if name != card:
                    moved.add(element)
        if name != card:
            del documents[document]
            entry = shown.get("documents", {}).get(document, {})
            for section in ("positions", "flipped", "collapsed", "waypoints"):
                if section in entry:
                    merged_presentation[section] = {**merged_presentation.get(section, {}), **entry[section]}
    payload = {**payload, "inputs": roles, **{family: members for family, members in sections.items() if members}}
    documents[target] = {**documents[target], "payload": payload}
    retargeted = _references_retargeted(project, moved, joined, card, regions)
    steps = {name: step for name, step in retargeted.items() if name not in others}
    steps[card] = {**steps[card], "inputs": bound}
    merged = {**project, "documents": documents, "steps": steps}
    for name in others:
        merged = preserve_dangling_member(merged, "steps", name, regions)
        merged = preserve_dangling_member(merged, "documents", project["steps"][name]["base"]["document"], regions)
    if "documents" in shown:
        removed = {project["steps"][name]["base"]["document"] for name in others}
        shown["documents"] = {
            name: entry for name, entry in shown["documents"].items() if name not in removed
        } | ({target: merged_presentation} if merged_presentation else {})
    if "steps" in shown:
        shown["steps"] = {name: entry for name, entry in shown["steps"].items() if name not in others}
    return merged, shown


type _Edge = tuple[str, str]


@dataclass(frozen=True)
class Regrouped:
    """An Analysis payload after Group or Ungroup, with what moved in it.

    ``outputs`` maps each output ``(element, product)`` that is read under another name afterwards to that name, so a
    step that reads it through its card can follow; the payload's own ``outputs`` follow it already. ``paths`` rewrites a path relative to the payload,
    ``operations.<key>...``, to where the value it addresses now is; it raises ValueError for a value that no longer
    exists.
    """

    payload: dict[str, _Json]
    outputs: dict[_Edge, _Edge]
    paths: _Rename


def _read_edges(payload: dict[str, _Json], outside: set[str]) -> set[_Edge]:
    """The outputs ``(element, product)`` that the members ``outside`` of ``payload`` read."""
    return {
        (source["element"], source["product"])
        for family in ELEMENT_FAMILIES for name, element in payload.get(family, {}).items() if name in outside
        for source in element.get("inputs", {}).values()
        if "element" in source and not source.get("unresolved")
    }


def _placed(members: dict[str, _Json], at: str, replacement: dict[str, _Json]) -> dict[str, _Json]:
    """``members`` with ``at`` replaced by the members ``replacement``, in its place."""
    placed: dict[str, _Json] = {}
    for name, member in members.items():
        if name == at:
            placed.update(replacement)
        else:
            placed[name] = member
    return placed


def group_elements(
    payload: dict[str, _Json], elements: set[str], key: str, label: str | None, read: set[_Edge],
) -> Regrouped:
    """``payload`` with its operations ``elements`` moved into a composite ``key`` placed where the first of them was.

    Each source outside the group that an element reads becomes an input of the composite wired to it; each output of
    an element that something outside reads (a member of ``payload``, or the edges ``read`` from other steps) becomes an
    output of the composite, and those readers read it there. No request changes.
    """
    operations = payload.get("operations", {})
    if not elements or not elements <= operations.keys():
        raise ValueError("Choose operations of the Analysis to group.")
    outer = payload.get("inputs", {})
    declared: dict[str, _Json] = {}
    wires: dict[str, _Json] = {}
    named: dict[_Edge, str] = {}

    def inward(_: str, source: _Json) -> _Json:
        if "input" in source:
            role = source["input"]
            if role not in wires:
                if role in outer:
                    declared[role] = deepcopy(outer[role])
                wires[role] = {"input": role}
            return source
        if source.get("unresolved") or source["element"] in elements:
            return source
        edge = source["element"], source["product"]
        if edge not in named:
            named[edge] = role = generated_name(edge[1], lambda name: name in wires or name in outer)
            declared[role] = {"kind": "dataset", "cardinality": "one"}
            wires[role] = {"element": edge[0], "product": edge[1]}
        return {"input": named[edge]}

    interior = {name: _wired(element, inward) for name, element in operations.items() if name in elements}
    rest = {name for family in ELEMENT_FAMILIES for name in payload.get(family, {}) if name not in elements}
    given = {
        (output["element"], output["product"]) for output in payload.get("outputs", {}).values()
        if not output.get("unresolved")
    }
    exported = sorted(
        edge for edge in _read_edges(payload, rest) | given | read if edge[0] in elements
    )
    outputs: dict[str, _Json] = {}
    moved: dict[_Edge, _Edge] = {}
    for edge in exported:
        name = generated_name(edge[1], outputs.__contains__)
        outputs[name] = {"element": edge[0], "product": edge[1]}
        moved[edge] = key, name
    composite = {
        "base": {"inline": {
            **({"inputs": declared} if declared else {}), "operations": interior, **({"outputs": outputs} if outputs else {}),
        }},
        **({"inputs": wires} if wires else {}),
        **({"label": label} if label is not None else {}),
    }
    first = next(name for name in operations if name in elements)
    grouped = {name: element for name, element in operations.items() if name not in elements or name == first}

    def outward(_: str, source: _Json) -> _Json:
        if "element" in source and not source.get("unresolved") and (edge := (source["element"], source["product"])) in moved:
            return {"element": moved[edge][0], "product": moved[edge][1]}
        return source

    regrouped = {**payload}
    regrouped["operations"] = {
        name: _wired(element, outward) for name, element in _placed(grouped, first, {key: composite}).items()
    }
    if "views" in payload:
        regrouped["views"] = {name: _wired(view, outward) for name, view in payload["views"].items()}
    if "outputs" in payload:
        regrouped["outputs"] = {name: outward(name, output) for name, output in payload["outputs"].items()}

    def paths(path: str) -> str:
        parts = path.split(".")
        if parts[:1] == ["operations"] and len(parts) > 1 and parts[1] in elements:
            return ".".join(["operations", key, "base", "inline", *parts])
        return path

    return Regrouped(regrouped, moved, paths)


def ungroup_element(
    payload: dict[str, _Json], key: str, interior: dict[str, _Json], taken: Callable[[str], bool],
) -> Regrouped:
    """``payload`` with the composite ``key``, whose composed content is ``interior``, replaced by its operations.

    An operation keeps its key unless ``payload`` or ``taken`` holds it. A wire from an input of the composite reads
    what the composite's input was wired to, and a reader of one of its outputs reads the operation that gives it. An
    output's operation that sets no ``keep`` takes the composite's. No request changes.
    """
    operations = payload.get("operations", {})
    composite = operations.get(key)
    if not isinstance(composite, dict) or "base" not in composite:
        raise ValueError("Choose a composite to ungroup.")
    wires = composite.get("inputs", {})
    held = {name for family in ELEMENT_FAMILIES for name in payload.get(family, {}) if name != key}
    renamed: dict[str, str] = {}
    for name in interior.get("operations", {}):
        renamed[name] = generated_name(name, lambda new: new in held or new in renamed.values() or taken(new))

    def outward(_: str, source: _Json) -> _Json:
        if "input" in source:
            if source["input"] not in wires:
                raise ValueError(f"The composite's input {source['input']!r} is not wired.")
            return deepcopy(wires[source["input"]])
        if not source.get("unresolved") and source["element"] in renamed:
            return {**source, "element": renamed[source["element"]]}
        return source

    given = {
        (key, name): (renamed[output["element"]], output["product"])
        for name, output in interior.get("outputs", {}).items() if output["element"] in renamed
    }
    keep = composite.get("keep")
    exported = {element for element, _ in given.values()}
    released = {}
    for name, element in interior.get("operations", {}).items():
        element = _wired(element, outward)
        if keep is not None and renamed[name] in exported and element.get("keep") is None:
            element = {**element, "keep": keep}
        released[renamed[name]] = element

    def reread(_: str, source: _Json) -> _Json:
        if "element" in source and not source.get("unresolved") and (edge := (source["element"], source["product"])) in given:
            return {"element": given[edge][0], "product": given[edge][1]}
        return source

    ungrouped = {**payload}
    ungrouped["operations"] = {
        name: element if name in released else _wired(element, reread)
        for name, element in _placed(operations, key, released).items()
    }
    if "views" in payload:
        ungrouped["views"] = {name: _wired(view, reread) for name, view in payload["views"].items()}
    if "outputs" in payload:
        ungrouped["outputs"] = {name: reread(name, output) for name, output in payload["outputs"].items()}
    inside = ["operations", key, "base", "inline", "operations"]

    def paths(path: str) -> str:
        parts = path.split(".")
        if parts[:2] != ["operations", key]:
            return path
        if parts[:5] == inside and len(parts) > 5 and parts[5] in renamed:
            return ".".join(["operations", renamed[parts[5]], *parts[6:]])
        raise ValueError(f"{path} addresses the composite itself.")

    return Regrouped(ungrouped, given, paths)
