"""Group, Ungroup and Save As Document: the edits that move an Analyze card's operations into a composite and back,
and that name an inline composite as a document. None of them changes a request."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import cache

from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA, COMPOSITE_SEPARATOR
from feedbax.contracts.project import (
    DocumentEdit, Payload, Project, RemoveProjectValue, RootDocument, SetProjectValue, base_chain,
    member_name,
)
from feedbax.contracts.project_inputs import DocumentReference
from feedbax.contracts.project_resolution import ProjectDiagnostic, compose_document
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.result_address import payload_elements, project_holders
from feedbax.contracts.stored_regions import StoredRegionResolver
from feedbax.contracts.base import diagnostic_detail
from feedbax.contracts.refusal import Place, Refused, UnknownAddress
from feedbax.contracts.studio_analyze import (
    StudioAnalyzeGroup, StudioAnalyzeRegrouped, StudioAnalyzeRegroup, StudioAnalyzeSaveAsDocument,
)
from feedbax.contracts.studio_project import (
    AuthoredFileAddress, CreateNamedDocument, StudioProjectFilePatch, StudioProjectPatchBatch,
)
from feedbax.project_folder import ProjectFolder
from feedbax.project_location import ProjectFolderInvalid
from feedbax.project_members import (
    Regrouped, allocate_member_name, generated_name, group_elements, new_document_name, ungroup_element,
    _mapped_sweep, _renamed_patch_targets,
)
from feedbax.studio.selection import StoredEdit
from feedbax.web.services.analysis_scopes import composed_view, interior, scope_pointer, scoped, split_element
from feedbax.web.services.trial_scope import DocumentUsers, content_edits, document_write



@dataclass(frozen=True)
class RegroupEdit:
    """What Group, Ungroup or Save As Document writes: edits of the card's composed document, the patches of the steps
    that read a moved output or address a moved value, and a document it creates. ``element`` is the composite made
    or saved, or the one dissolved."""

    edits: list[DocumentEdit]
    steps: list[StudioProjectFilePatch]
    element: str
    created: tuple[CreateNamedDocument, ...] = ()


@dataclass(frozen=True)
class Regrouping:
    """The files a regrouping writes, the composite it names, and the document it creates."""

    stored: StoredEdit
    element: str
    document: str | None = None


def _payload(project: Project, name: str, regions: StoredRegionResolver) -> Payload:
    composed = compose_document(project.documents.get, name, regions=regions)
    if isinstance(composed, ProjectDiagnostic) or not isinstance(composed.payload, dict):
        raise ValueError(f"{member_name(project.documents, name)} cannot be composed.")
    return composed.payload


def _unrelated_keys(project: Project, document: str, regions: StoredRegionResolver) -> Callable[[str], bool]:
    """Whether an Analysis document that a step runs, outside ``document``'s family, holds a key at its top level: the
    keys a new top-level element may not take (`shared_element_keys`)."""
    root = base_chain(project.documents, document)[-1]

    @cache
    def keys() -> frozenset[str]:
        run = {
            base_chain(project.documents, step.base.document)[-1] for step in project.steps.values()
            if step.kind == "analyze" and isinstance(step.base, DocumentReference) and not step.base.unresolved
        } - {root}
        return frozenset(
            key for name, entry in project.documents.items()
            if entry.schema_id == ANALYSIS_SCHEMA and base_chain(project.documents, name)[-1] in run
            and not isinstance(composed := compose_document(project.documents.get, name, regions=regions), ProjectDiagnostic)
            for key in payload_elements(composed.payload)
        )

    return lambda key: key in keys()


def _scope(project: Project, payload: Payload, composites: tuple[str, ...], regions: StoredRegionResolver) -> Payload:
    """The interior of ``composites``: as stored while every composite on the way is inline, else as composed."""
    scope = payload
    for key in composites:
        element = scope.get("operations", {}).get(key) if isinstance(scope, dict) else None
        if not isinstance(element, dict) or not isinstance(base := element.get("base"), dict):
            raise ValueError(f"{key!r} is not a composite.")
        if "inline" not in base:
            return interior(composed_view(project, payload, regions), composites)
        scope = base["inline"]
    return scope


def regroup_edit(
    project: Project, document: str, change: StudioAnalyzeRegroup, chosen: frozenset[str], regions: StoredRegionResolver,
) -> RegroupEdit:
    """The edits of ``change`` to ``document``, which the ``chosen`` steps read, and to the steps it reaches. Inside a
    composite the edits are of its interior, stored by the document rule (`placed_edits`), and a new key need only
    differ from its siblings'."""
    payload = _payload(project, document, regions)
    paths = [*change.elements] if isinstance(change, StudioAnalyzeGroup) else [change.element]
    scopes = {split_element(path)[0] for path in paths}
    if len(scopes) != 1:
        raise ValueError("Choose operations held by one composite, or by the card.")
    (composites,) = scopes
    keys = [split_element(path)[1] for path in paths]
    scope = _scope(project, payload, composites, regions)
    operations = scope.get("operations", {})
    if isinstance(change, StudioAnalyzeSaveAsDocument):
        return _save_as_document(project, scope, composites, keys[0], change.label)
    taken = _unrelated_keys(project, document, regions) if not composites else lambda _: False
    holders = project_holders(project, regions=regions)
    references = [
        (name, role, index, value)
        for name, step in project.steps.items()
        for role, binding in step.model_dump(mode="json", by_alias=True, exclude_unset=True).get("inputs", {}).items()
        for index, value in (enumerate(binding) if isinstance(binding, list) else [(None, binding)])
        if isinstance(value, dict) and value.get("step") in chosen and "element" in value and not value.get("unresolved")
        and holders.card_of(value["step"], value["element"]) == value["step"]
    ] if not composites else []
    if isinstance(change, StudioAnalyzeGroup):
        held = payload_elements(scope)
        free = lambda key: key in held or taken(key)  # noqa: E731
        key = (
            allocate_member_name(change.label, set(), free, "composite").id if change.label is not None
            else generated_name("composite", free)
        )
        read = {(value["element"], value["product"]) for *_, value in references if "product" in value}
        regrouped = group_elements(scope, set(keys), key, change.label, read)
    else:
        key = keys[0]
        element = operations.get(key)
        if not isinstance(element, dict) or "base" not in element:
            raise ValueError("Choose a composite to ungroup.")
        inside = interior(composed_view(project, scope, regions), (key,))
        regrouped = ungroup_element(scope, key, inside, taken)
        key = COMPOSITE_SEPARATOR.join((*composites, key))
    if composites:
        prefix = ".".join(scope_pointer(composites)) + "."
        within = regrouped.paths
        regrouped = replace(regrouped, paths=lambda path: (
            prefix + within(path.removeprefix(prefix)) if path.startswith(prefix) else path
        ))
        key = key if COMPOSITE_SEPARATOR in key else COMPOSITE_SEPARATOR.join((*composites, key))
    return RegroupEdit(
        scoped(composites, content_edits(scope, regrouped.payload, schema_id=ANALYSIS_SCHEMA)),
        _step_patches(project, document, chosen, regrouped, references), key,
    )


def _step_patches(
    project: Project, document: str, chosen: frozenset[str], regrouped: Regrouped, references: list,
) -> list[StudioProjectFilePatch]:
    """Each step's reference to a moved output, read where it now is, and each chosen step's sweep and requirements
    addressing a moved value; refused when a variant addresses one, which its own document would have to follow."""
    patches: dict[str, list] = {}
    rewritten: dict[tuple[str, str], object] = {}
    for name, role, index, value in references:
        edge = value["element"], value.get("product")
        if edge not in regrouped.outputs:
            continue
        element, product = regrouped.outputs[edge]
        new = {**value, "element": element, "product": product}
        if index is None:
            rewritten[name, role] = new
        else:
            binding = rewritten.get((name, role)) or deepcopy(
                project.steps[name].model_dump(mode="json", by_alias=True, exclude_unset=True)["inputs"][role]
            )
            binding[index] = new
            rewritten[name, role] = binding
    for (name, role), value in rewritten.items():
        patches.setdefault(name, []).append(SetProjectValue(op="replace", path=pointer(("inputs", role)), value=value))
    for name in sorted(chosen):
        step = project.steps[name].model_dump(mode="json", by_alias=True, exclude_unset=True)
        if "sweep" in step:
            sweep = _mapped_sweep(
                step["sweep"], lambda item: _renamed_patch_targets(item, regrouped.paths), regrouped.paths,
            )
            if sweep != step["sweep"]:
                patches.setdefault(name, []).append(SetProjectValue(op="replace", path=pointer(("sweep",)), value=sweep))
        if "requires" in step and (requires := [regrouped.paths(path) for path in step["requires"]]) != step["requires"]:
            patches.setdefault(name, []).append(SetProjectValue(op="replace", path=pointer(("requires",)), value=requires))
    family = {
        name for name in project.documents if base_chain(project.documents, name)[-1] == base_chain(project.documents, document)[-1]
    }

    def refuse(path: str) -> str:
        for name in family:
            prefix = f"documents.{name}.payload."
            if path.startswith(prefix) and regrouped.paths(path.removeprefix(prefix)) != path.removeprefix(prefix):
                raise ValueError("A variant changes an operation that moves; change it in the step instead.")
        return path

    sweep = project.model_dump(mode="json", by_alias=True, exclude_unset=True).get("sweep")
    _mapped_sweep(sweep, lambda item: _renamed_patch_targets(item, refuse), refuse)
    return [
        StudioProjectFilePatch(address=AuthoredFileAddress(kind="step", id=name), patches=edits)
        for name, edits in sorted(patches.items())
    ]


def _save_as_document(
    project: Project, scope: Payload, composites: tuple[str, ...], key: str, label: str | None,
) -> RegroupEdit:
    element = scope.get("operations", {}).get(key)
    if not isinstance(element, dict) or "inline" not in element.get("base", {}):
        raise ValueError("Choose a composite written in this Analysis.")
    named = new_document_name(project.documents, ANALYSIS_SCHEMA, label or element.get("label"))
    created = CreateNamedDocument(kind="document", id=named.id, document=RootDocument(
        schema=ANALYSIS_SCHEMA, label=named.label, payload=element["base"]["inline"],
    ))
    edits: list[DocumentEdit] = [SetProjectValue(
        op="replace", path=pointer(("operations", key, "base")), value={"document": named.id},
    )]
    if element.get("label") == named.label:
        edits.append(RemoveProjectValue(op="remove", path=pointer(("operations", key, "label"))))
    return RegroupEdit(scoped(composites, edits), [], COMPOSITE_SEPARATOR.join((*composites, key)), (created,))


def stored_regroup(
    project: Project, document: str, change: StudioAnalyzeRegroup, chosen: frozenset[str], users: DocumentUsers,
    regions: StoredRegionResolver,
) -> Regrouping:
    """The files ``change`` writes for the ``chosen`` steps, by the document rule: ``document`` itself when only they
    read it, else a document based on it that they read, with the difference stored there."""
    regrouped = regroup_edit(project, document, change, chosen, regions)
    stored = document_write(project, document, regrouped.edits, chosen, users, regions=regions).then(regrouped.steps)
    return Regrouping(
        StoredEdit([], regrouped.created) + stored if regrouped.created else stored, regrouped.element,
        regrouped.created[0].id if regrouped.created else None,
    )


def regroup(folders: ProjectFolder, project_id: str, step: str, change: StudioAnalyzeRegroup) -> StudioAnalyzeRegrouped:
    """Store ``change`` of the Analyze step ``step``'s document for that step alone, by the document rule, and save it:
    what `feedbax analysis` runs."""
    snapshot = folders.read(project_id)
    project = snapshot.project
    entry = project.steps.get(step)
    if (
        entry is None or entry.kind != "analyze" or not isinstance(entry.base, DocumentReference)
        or entry.base.pointer or entry.base.unresolved or entry.deltas
    ):
        raise Refused(UnknownAddress(detail=f"{step!r} is no Analyze step with a named Analysis document.", at=Place(path=step)))
    variant = folders.plan_progress(project_id, revision=snapshot.revision).prepared.plan.variants[0]
    plan = folders.read_variant_plan(project_id, revision=snapshot.revision, variant=variant).plan
    try:
        regrouping = stored_regroup(
            project, entry.base.document, change, frozenset({step}), lambda name: plan.document_users(variant, name),
            folders.regions,
        )
    except ValueError as error:
        raise ProjectFolderInvalid(diagnostic_detail(error)) from error
    stored = regrouping.stored
    members = folders.patch(project_id, StudioProjectPatchBatch(
        revision=snapshot.revision, files=stored.files, created=list(stored.created),
    ))
    return StudioAnalyzeRegrouped(element=regrouping.element, document=regrouping.document, members=members)
