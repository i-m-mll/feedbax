"""Revision-guarded edits to a named text project and its presentation."""

from __future__ import annotations

from base64 import b64decode, b64encode
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import errno
import fcntl
from functools import cached_property, lru_cache, partial
import os
from os.path import lexists
from pathlib import Path
import re
from secrets import token_hex
from shutil import rmtree
import stat
from tempfile import TemporaryDirectory
from threading import Lock, RLock
from types import MappingProxyType
from typing import Literal, Protocol, TYPE_CHECKING
from uuid import uuid4
from weakref import WeakSet, finalize

from pydantic import JsonValue, TypeAdapter, ValidationError

from feedbax.application.stored_regions import StoredRegionRegistries
from feedbax._atomic import sync_parent_directories, write_bytes_atomic
from feedbax._secure_fs import (
    SecurePathRigor, directory_open_flags, open_existing_directory, open_existing_file, recheck_directory_chain,
    rename_no_replace,
)
from feedbax.contracts.authored_arrays import AuthoredArrayBudgetError, check_authored_array_budget
from feedbax.contracts.base import StrictModel, diagnostic_detail, sha256_bytes
from feedbax.contracts.matrix_core import apply_value_patch_in_place
from feedbax.contracts.project_resolution import diagnostic_refusal
from feedbax.contracts.refusal import (
    AuthoredFileExists, AuthoredFileMissing, InvalidSweep, ModelEditRefusal, Place, ProjectFolderReplaced,
    ProjectMissing, Refusal, Refused, RevisionChanged,
)
from feedbax.contracts.loaded_model import LOADED_MODEL_SCHEMA_ID
from feedbax.contracts.artifact_custody import ArtifactBlobCustodyError
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.identity import content_key
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.stored_model import (
    STORED_MODEL_DOCUMENT_SCHEMA_ID, StoredModelDocument, authored_model_payload,
)
from feedbax.contracts.project import (
    DOCUMENT, BasedDocument, Document, DocumentEdit, Step, LoadedModelDocument, OrderDocumentMembers, OrderProjectValue, Project, RootDocument, Sha256,
    Differences, ProjectValueEdit, RemoveDocumentValue, apply_document_edit, restated_keep, diff, json_pointer_parts, member_name, value_at,
)
from feedbax.contracts.project_inputs import ProjectName
from feedbax.contracts.project_storage import (
    apply_document_differences, difference_parent_paths, document_difference_basis, stored_keyed_collection, write_project_file,
)
from feedbax.contracts.stored_regions import StoredRegionResolver
from feedbax.contracts.project_io import (
    ProjectConfiguration,
    dump_text_project,
    PROJECT_DECLARATION_SUFFIX,
    ProjectReadError,
    STUDIO_PATCH_JOURNAL_FILENAME,
    STUDIO_PRESENTATION_FILENAME,
    STUDIO_WRITE_LOCK_FILENAME,
    TextProject,
    TextProjectMember,
    TextProjectExternalInputs,
    authored_declaration_revision,
    changed_project_files,
    parse_text_project_member,
    project_declaration_name,
    read_text_project_declaration,
    project_semantic_root,
    replay_text_project_declaration,
    require_text_declaration,
    text_project_changes,
    text_project_of,
    text_project_settings_edit,
)
from feedbax.feeds import Answer, Cursor, Follower, Journal, ReadAgain, weakly
from feedbax.file_feed import FileFeed, FileHandle, process_files
from feedbax.contracts.jobs import StudioCursor
from feedbax.phases import taken
from feedbax.planner.compile_session import Advanced, CompiledSteps, CompileSession, CompileState, SessionClosed, StepAt, is_unasked
from feedbax.planner.collection import collecting_for_compile
from feedbax.planner.kept_compile import KeptCompiles, KeptProject
from feedbax.planner.reach import Changes, producer, reached_rows, reading_steps
from feedbax.planner.project_plan import (
    AuthoredRead, CompileShared, ProjectChanges, ProjectPlan, RunKey, _Compiler, _PlanWork, advance,
    compile_project, compiler_authority, open_compiler, project_variants,
)
from feedbax.contracts.project_resolution import BaseReaders, ProjectDiagnostic, ResolutionCode, compose_document
from feedbax.plugins.declarations import declaration_package
from feedbax.project_environment import CompileCode, PackageAvailability
from feedbax.project_files import NewsPosition, ProjectFiles
from feedbax.project_location import (
    CANONICAL_PROJECT_ID, ProjectFolderInvalid, ProjectFolderLocation, ProjectLocations, project_directory_chain,
)
from feedbax.contracts.project_sweep import (
    DEFAULT_SWEEP_ROW, GeneratedAxis, NamedAxis, Row, Sweep, model_field_path, model_field_target,
)
from feedbax.contracts.report_document import REPORT_DOCUMENT_SCHEMA_ID, ReportDocument
from feedbax.contracts.result_address import ANALYSIS_SCHEMA, analysis_elements, payload_elements
from feedbax.persistence.project_subject import terminal_train_reader
from feedbax.project_model_assets import (
    ModelAssetError, portable_model_reader, publish_project_model, write_model_assets,
)
from feedbax.persistence.liveness import DEFAULT_KEEP, StatedRequests, note_stated
from feedbax.project_members import (
    duplicate_document_name, duplicate_step, fresh_element_keys, generated_name,
    allocate_member_name, label_member, merge_cards, new_document_name, new_step_name,
    preserve_dangling_member, regroup_refused, split_card,
)
from feedbax.contracts.strict_json import strict_json_loads
from feedbax.examples import ShippedExample
from feedbax.studio.selection import StoredEdit, merged_files
from feedbax.contracts.studio_project import (
    DECLARATION_ADDRESS,
    PRESENTATION_ADDRESS,
    AuthoredFileAddress,
    CreateNamedDocument,
    DocumentPresentation,
    MemberFamily,
    NamedFileCreation,
    PresentationDocument,
    FileRevisionUnavailable,
    ReplayDeclarationAddress,
    ReplayFileAddress,
    StudioProjectFilePatch,
    RemoveProjectValue,
    SetProjectValue,
    StudioAuthoredDeclaration,
    StudioAuthoredFile,
    StudioAuthoredFileRevision,
    StudioAuthoredFiles,
    StudioAuthoredFilesRead,
    StudioMemberCommand,
    StudioMemberCommandResult,
    StudioMemberName,
    StudioMemberNameRequest,
    StudioNewDocumentName,
    StudioNewStepName,
    StudioPresentationWrite,
    StudioProjectDocument,
    StudioProjectList,
    StudioProjectListEntry,
    StudioUnreadableProject,
    StudioProjectCreateFiles,
    StudioProjectPatch,
    StudioProjectPatchBatch,
    StudioProjectRename,
    StudioProjectReplay,
    StudioProjectMemberNames,
    StudioProjectDocumentsChanged,
    StudioProjectMembers,
    StudioProjectMembersRead,
    StudioProjectReadAgain,
    StudioProjectSnapshot,
    StudioReportValues,
)

if TYPE_CHECKING:
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.application.bundle import ApplicationRegistryBundle
    from feedbax.contracts.model_edit import (
        ModelClipboard, ModelEditAsked, ModelEditProblem, ModelEditRequest, ModelGraphProblem,
    )


_FAMILIES = {"document": "documents", "step": "steps", "variant": "variants"}
_KINDS = {family: kind for kind, family in _FAMILIES.items()}
type _Resource = Literal["project", "presentation"]


_MODEL_LAYOUT_FIELDS = ("positions", "flipped", "collapsed", "waypoints")


def _runtime_model_layout(entry: DocumentPresentation | None) -> dict[str, JsonValue]:
    if entry is None:
        return {}
    stored = entry.model_dump(mode="json", exclude_unset=True)
    return {
        name: {ModelAddress.from_authored_text(key).to_text(): value for key, value in stored[name].items()}
        for name in _MODEL_LAYOUT_FIELDS if name in stored
    }


def _validate_model_presentation(presentation: PresentationDocument, project: Project) -> None:
    models = {name for name, document in project.documents.items() if document.schema_id == STORED_MODEL_DOCUMENT_SCHEMA_ID}

    def check(keys: Iterable[str], path: tuple[str, ...]) -> None:
        for key in keys:
            try:
                ModelAddress.from_authored_text(key)
            except ValueError as error:
                at = pointer((*path, key))
                raise ProjectFolderInvalid(
                    f"{STUDIO_PRESENTATION_FILENAME} at {at}: {diagnostic_detail(error)}"
                ) from error

    for name in models & presentation.documents.keys():
        entry = presentation.documents[name]
        for section in _MODEL_LAYOUT_FIELDS:
            check(getattr(entry, section), ("documents", name, section))
    for name, entry in presentation.steps.items():
        for model, positions in entry.model_positions.items():
            check(positions, ("steps", name, "model_positions", model))


def _model_sweep_changes(
    project: Project, document: str, before, after, moves: dict[str, ModelAddress],
    *, before_payload: dict[str, JsonValue], after_payload: dict[str, JsonValue], functions, read_plan,
) -> tuple[list[StudioProjectFilePatch], list[Refusal]]:
    """Track moved fields and report removed targets on their authored sweep patches."""
    from feedbax.contracts.project import base_chain
    from feedbax.contracts.set_document import step_models

    if project.sweep is None and not any(entry.sweep is not None for entry in project.steps.values()):
        return [], []
    plan = read_plan()
    problems = []
    readers = {
        row.key.step for row in plan.rows if document in row.document_uses or document in row.followed_documents
    }
    readers.update(
        name for name in project.steps
        if any(document in base_chain(project.documents, model) for model, _ in step_models(project, name))
    )

    def target(path: str, at: tuple[str, ...], step: str | None) -> str:
        try:
            model = model_field_target(path)
        except ValueError:
            return path
        if model is not None:
            if (model.scope is None and step not in readers) or (model.step is not None and model.step not in readers):
                return path
            if model.document is not None and document not in base_chain(project.documents, model.document):
                return path
            old = model.address
            new = old.relocated(moves)
            if not before.has_field(old, functions=functions):
                return path
            if not after.has_field(new, functions=functions):
                mark_missing(old, at, step)
                return path
            if new == old:
                return path
            return model_field_path(new, model.scope)
        parts = path.split(".")
        if len(parts) < 4 or (parts[0], parts[2]) != ("documents", "payload"):
            return path
        if document not in base_chain(project.documents, parts[1]):
            return path
        old = ModelAddress.at_stored_path(parts[3:])
        new = old.relocated(moves)
        if value_at(before_payload, parts[3:])[0] and not value_at(after_payload, new.stored_path())[0]:
            mark_missing(old, at, step)
            return path
        return ".".join((*parts[:3], *new.stored_path())) if new != old else path

    def mark_missing(address: ModelAddress, at: tuple[str, ...], step: str | None) -> None:
        path = pointer(at)
        problems.append(InvalidSweep(detail=f"The Model field {address.label()} no longer exists.", at=Place(
            step=step, path=path, document_pointer=pointer(address.stored_path()),
            file=f"steps/{step}.json" if step else None, pointer=path,
        )))

    def patches_at(item: dict, path: tuple[str, ...], step: str | None) -> list[SetProjectValue]:
        patches = item.get("patches", {})
        changed = {}
        for key, value in patches.items():
            at = (*path, "patches", key)
            moved = target(key, at, step)
            if moved != key and moved in patches:
                authored = pointer(at)
                problems.append(InvalidSweep(detail="The moved field already has an authored sweep patch.", at=Place(
                    step=step, path=authored, file=f"steps/{step}.json" if step else None, pointer=authored,
                )))
                moved = key
            changed[moved] = value
        if changed == patches:
            return []
        return [SetProjectValue(op="replace", path=pointer((*path, "patches")), value=changed)]

    def sweep_edits(sweep: Sweep, prefix: tuple[str, ...], step: str | None) -> list[SetProjectValue]:
        changes = []
        for name, axis in sweep.axes.items():
            path = (*prefix, "axes", name)
            if isinstance(axis, GeneratedAxis):
                if (moved := target(axis.path, (*path, "path"), step)) != axis.path:
                    changes.append(SetProjectValue(op="replace", path=pointer((*path, "path")), value=moved))
            elif isinstance(axis, NamedAxis):
                for value_id, value in axis.values.items():
                    if value is not None:
                        changes.extend(patches_at(value.model_dump(mode="json", exclude_unset=True),
                                                  (*path, "values", value_id), step))
        for kind, entries in (("rows", sweep.rows if step is not None else {}), ("exceptions", sweep.exceptions)):
            for name, entry in entries.items():
                if entry is not None:
                    changes.extend(patches_at(entry.model_dump(mode="json", exclude_unset=True), (*prefix, kind, name), step))
        return changes

    files = []
    for step, entry in project.steps.items():
        if entry.sweep is not None and (changes := sweep_edits(entry.sweep, ("sweep",), step)):
            files.append(StudioProjectFilePatch(address=AuthoredFileAddress(kind="step", id=step), patches=changes))
    if (sweep := project.sweep) is not None:
        if changes := sweep_edits(sweep, ("sweep",), None):
            files.append(StudioProjectFilePatch(address=DECLARATION_ADDRESS, patches=changes))
        for name, row in sweep.rows.items():
            if row is not None and (changes := patches_at(row.model_dump(mode="json", exclude_unset=True), (), None)):
                files.append(StudioProjectFilePatch(address=AuthoredFileAddress(kind="variant", id=name), patches=changes))
    return files, problems


class AuthoredContent(Protocol):
    """A saved revision's project and presentation."""

    @property
    def project(self) -> Project: ...

    @property
    def presentation(self) -> PresentationDocument | None: ...


@dataclass(frozen=True)
class SavedContent:
    project: Project
    presentation: PresentationDocument | None


def model_edit_source(
    snapshot: AuthoredContent, document: ProjectName, regions: StoredRegionResolver,
) -> tuple[dict[str, JsonValue], dict[str, JsonValue]]:
    source = compose_document(snapshot.project.documents.get, document, regions=regions)
    if isinstance(source, ProjectDiagnostic) and source.document == document and source.document_path is None:
        raise Refused(AuthoredFileMissing(file=f"documents/{document}.json"))
    if isinstance(source, ProjectDiagnostic):
        raise ProjectFolderInvalid(source.detail)
    if source.schema_id != STORED_MODEL_DOCUMENT_SCHEMA_ID:
        raise Refused(AuthoredFileMissing(file=f"documents/{document}.json"))
    if snapshot.presentation is None:
        raise ProjectFolderInvalid("The project presentation document is unreadable")
    assert isinstance(source.payload, dict)
    return source.payload, _runtime_model_layout(snapshot.presentation.documents.get(document))



def model_edit_refused(document: str, problem: ModelEditProblem) -> Refused:
    """The Model edit's ``problem`` as the refusal raised for it, placed on its element of ``document``."""
    from feedbax.contracts.studio_place import StudioModelPlace

    at = Place(part=StudioModelPlace(part="model", document=document, member=problem.address))
    return Refused(ModelEditRefusal(detail=problem.detail, at=at))


def revision_changed(resource: _Resource, current: str) -> Refused:
    """The addressed resource changed before the edit could be published; ``current`` is its revision now."""
    return Refused(RevisionChanged(current=current, resource=resource))


def _apply_file_edits(entry: dict, file: StudioProjectFilePatch, *, model_operation: bool = False) -> None:
    original_schema = entry.get("schema")
    order_only = all(isinstance(patch, OrderProjectValue) for patch in file.patches)

    def check_model() -> None:
        if file.address.kind == "document" and not model_operation and entry.get("schema") == STORED_MODEL_DOCUMENT_SCHEMA_ID:
            raise ProjectFolderInvalid("Model documents are edited through addressed operations")

    if not order_only:
        check_model()
    for patch in file.patches:
        path = json_pointer_parts(patch.path)
        if isinstance(patch, OrderProjectValue):
            if (
                file.address.kind != "document" or path[:1] != ("payload",)
                or not isinstance(original_schema, str) or entry.get("schema") != original_schema
            ):
                raise ProjectFolderInvalid("An Order edit must name a keyed collection in a document payload")
            apply_document_edit(
                entry, patch, None, keyed_collection=lambda parts: stored_keyed_collection(original_schema, parts[1:]),
            )
            continue
        if file.address == DECLARATION_ADDRESS and not model_operation:
            if path[0] != "settings":
                raise ProjectFolderInvalid("Only project settings can be edited through the declaration address")
            if path == ("settings",) and isinstance(patch, RemoveProjectValue):
                raise ProjectFolderInvalid("Replace project settings with an empty object to clear them")
        apply_value_patch_in_place(
            entry, path, patch.op,
            patch.value if isinstance(patch, SetProjectValue) else None, path=patch.path,
        )
    if not order_only:
        check_model()


def preview_authored_files(project: Project, files: Sequence[StudioProjectFilePatch]) -> Project:
    """``project`` with ``files`` applied, sharing every member they do not edit: only the edited members are
    validated."""
    if not files:
        return project
    entries: dict[tuple[str, str], dict] = {}
    for file in files:
        held = file.address.kind, file.address.id
        if (entry := entries.get(held)) is None:
            entry = entries[held] = _member_payload(project, file.address)
        _apply_file_edits(entry, file, model_operation=True)
    documents, steps, rows = {}, {}, {}
    sweep = project.sweep
    for (kind, name), entry in entries.items():
        if kind == DECLARATION_ADDRESS.kind:
            sweep = Project.model_validate(entry).sweep
            if sweep is not None and project.sweep is not None:
                sweep = sweep.model_copy(update={"rows": project.sweep.rows})
        elif kind == "document":
            documents[name] = DOCUMENT.validate_python(entry)
        elif kind == "step":
            steps[name] = Step.model_validate(entry)
        else:
            rows[name] = Row.model_validate(entry)
    if rows:
        if sweep is None:
            raise ProjectFolderInvalid("Variant files require a project sweep.")
        sweep = sweep.model_copy(update={"rows": sweep.rows | rows})
    all_steps = project.steps | steps
    all_steps |= restated_keep(all_steps, steps)
    changed = {"documents": project.documents | documents, "steps": all_steps}
    return project.model_copy(update=changed if sweep is project.sweep else changed | {"sweep": sweep})


def _member_payload(project: Project, address: AuthoredFileAddress) -> dict:
    """The stored form of the member of ``project`` at ``address``; the declaration's is its sweep, without rows."""
    if address == DECLARATION_ADDRESS:
        if project.sweep is None:
            return {}
        return {"sweep": project.sweep.model_dump(mode="json", by_alias=True, exclude_unset=True, exclude={"rows"})}
    family = _FAMILIES[address.kind]
    members = project.sweep.rows if family == "variants" and project.sweep is not None else (
        {} if family == "variants" else getattr(project, family)
    )
    member = members.get(address.id)
    if member is None:
        raise ProjectFolderInvalid(f"{address.kind.capitalize()} {address.id!r} does not exist.")
    return member.model_dump(mode="json", by_alias=True, exclude_unset=True)


def document_file(
    name: str, document: Document, content: dict[str, JsonValue], base: dict[str, JsonValue] | None,
    *, regions: StoredRegionResolver, edits: Sequence[DocumentEdit] | None = None,
) -> StudioProjectFilePatch | None:
    """The document's file holding ``content``: its payload, or its differences from ``base``; none when unchanged."""
    address = AuthoredFileAddress(kind="document", id=name)
    keyed = partial(stored_keyed_collection, document.schema_id)
    if isinstance(document, RootDocument):
        if not isinstance(document.payload, dict):
            return StudioProjectFilePatch(address=address, patches=[SetProjectValue(op="replace", path="/payload", value=content)])
        patches = _member_patches(document.payload, diff(document.payload, content, keyed_collection=keyed), ("payload",))
        return StudioProjectFilePatch(address=address, patches=patches) if patches else None
    assert base is not None
    retained_parents = set()
    for path in difference_parent_paths(document.differences):
        parent, depth = content, 0
        for part in path:
            child = parent.get(part)
            if not isinstance(child, dict):
                break
            parent = child
            depth += 1
        retained_parents.add(path[:depth])
    # An omitted base parent was synthesized only to reach an override. Once the
    # edit drops that parent, comparing against a synthesized object would save a removal.
    basis = document_difference_basis(
        document.schema_id, base, retained_parents, registries=regions,
    )
    differences = diff(basis, content, keyed_collection=keyed)
    if edits is not None:
        for path, previous in document.differences.items():
            ordered = isinstance(previous, OrderDocumentMembers)
            if any(path == edit.path or path.startswith(edit.path + "/")
                   or not ordered and edit.path.startswith(path + "/") for edit in edits):
                continue
            if any(path.startswith(parent + "/") and not isinstance(difference, OrderDocumentMembers)
                   for parent, difference in differences.items()):
                continue
            if not ordered:
                differences = {at: difference for at, difference in differences.items() if not at.startswith(path + "/")}
            differences[path] = previous
    if differences == document.differences:
        previous = apply_document_differences(document.schema_id, base, document.differences, registries=regions)
        if not diff(previous, content, keyed_collection=keyed):
            return None
    stored = {path: value.model_dump(mode="json") for path, value in differences.items()}
    if "differences" not in document.model_fields_set or not stored:
        patch = SetProjectValue(op="replace" if "differences" in document.model_fields_set else "add", path="/differences", value=stored)
        return StudioProjectFilePatch(address=address, patches=[patch])
    held = {path: value.model_dump(mode="json") for path, value in document.differences.items()}
    patches: list[SetProjectValue | RemoveProjectValue] = [
        SetProjectValue(op="replace" if path in held else "add", path=pointer(("differences", path)), value=value)
        for path, value in stored.items() if path not in held or content_key(held[path]) != content_key(value)
    ]
    patches += [RemoveProjectValue(op="remove", path=pointer(("differences", path))) for path in held if path not in stored]
    return StudioProjectFilePatch(address=address, patches=patches) if patches else None


def _member_patches(before: dict[str, JsonValue], differences: Differences, at: tuple[str, ...]) -> list[ProjectValueEdit]:
    """``differences`` of the value ``before`` stored at ``at`` as the patches of its file that make each one."""
    patches: list[ProjectValueEdit] = []
    for path, difference in differences.items():
        parts = json_pointer_parts(path)
        place = pointer((*at, *parts))
        if isinstance(difference, OrderDocumentMembers):
            patches.append(OrderProjectValue(op="order", path=place, order=difference.order))
        elif isinstance(difference, RemoveDocumentValue):
            patches.append(RemoveProjectValue(op="remove", path=place))
        else:
            present, _ = value_at(before, parts)
            patches.append(SetProjectValue(op="replace" if present else "add", path=place, value=difference.value))
    return patches


type ModelStore = Callable[
    [Project, ModelEditRequest, dict[str, JsonValue], dict[str, JsonValue]], StoredEdit | ModelEditAsked,
]
"""Store a Model edit's change of the shown document's composed content, from the first payload to the second, after
the request's step files: the documents it creates and the patches of files."""


def _layout_patches(
    presentation: PresentationDocument, layouts: dict[str, dict[str, JsonValue]],
    *, had_entry: bool = True, had_documents: bool = True,
) -> list[SetProjectValue | RemoveProjectValue]:
    """The presentation patches that give each document its Model layout, keeping its other presentation."""

    patches: list[SetProjectValue | RemoveProjectValue] = []
    has_documents = "documents" in presentation.model_fields_set
    for document, layout in layouts.items():
        entry = presentation.documents.get(document)
        current = entry.model_dump(mode="json", exclude_unset=True) if entry is not None else {}
        authored = {
            name: {ModelAddress.from_text(key).to_authored_text(): value for key, value in entries.items()}
            for name, entries in layout.items()
        }
        next_entry = {key: value for key, value in current.items() if key not in _MODEL_LAYOUT_FIELDS} | authored
        if next_entry == current:
            continue
        path = pointer(("documents", document))
        if not next_entry and not had_entry:
            if not had_documents and presentation.documents.keys() == {document}:
                path = "/documents"
            patches.append(RemoveProjectValue(op="remove", path=path))
        elif not has_documents:
            patches.append(SetProjectValue(op="add", path="/documents", value={document: next_entry}))
            has_documents = True
        else:
            patches.append(SetProjectValue(op="replace" if entry is not None else "add", path=path, value=next_entry))
    return patches


@dataclass(frozen=True)
class SettledProjectPlan:
    """The compiler portion of Plan, bound to one saved project revision."""

    project_id: str
    revision: str
    configuration: ProjectConfiguration
    store_path: Path
    plan: ProjectPlan
    readers: BaseReaders
    project_root: Path
    regroup_refused: frozenset[str]
    authored: Project = field(repr=False, compare=False)
    """The saved project the plan was compiled from."""
    computed: Mapping[StepAt, int] = MappingProxyType({})
    """For each step the read covered, the work entries its compile computed rather than took from earlier work: kept
    work of the project or of this process. A read that computes nothing in a step reports 0 for it. A preview edit
    reports the saved revision's."""

    @cached_property
    def semantic_root(self) -> str:
        """The semantic root of the saved project, which an admission records; computed when first asked for."""
        return project_semantic_root(self.authored)


class Candidate:
    """The plan an edit of a saved revision would have, compiled a step at a time as asked, and the runs it reaches.

    `steps` are the steps whose documents name what the edit changes; nothing outside them and the steps they read
    compiles, in the candidate or the saved revision."""

    def __init__(
        self, read: Callable[[Collection[StepAt]], SettledProjectPlan], settled: SettledProjectPlan,
        compiler: _Compiler,
    ) -> None:
        self._read = read
        self._compiler = compiler
        with collecting_for_compile(from_nothing=compiler.previous is None):
            compiler.prepare()
        prepared = compiler.snapshot()
        self.changes = Changes.between(settled.plan, prepared)
        self.steps = self.changes.steps(settled.plan, prepared)
        """The steps whose documents name what the edit changes."""
        self._projects = (settled.plan, prepared)

    def saved(self, steps: Collection[StepAt]) -> ProjectPlan:
        """The saved revision's plan of ``steps`` and the steps they read, holding every definition."""
        return self._read(steps).plan

    def plan(self, steps: Collection[StepAt] | None = None, source_runs: Collection[RunKey] = ()) -> ProjectPlan:
        """The candidate's plan of ``steps``, by default `steps`, and the steps they read, with the definitions of
        ``source_runs``."""
        return self._compiled(self.steps if steps is None else steps).with_definitions(source_runs)

    def _compiled(self, steps: Collection[StepAt]) -> ProjectPlan:
        compiler = self._compiler
        with collecting_for_compile(from_nothing=False):
            for at in steps:
                if (variant := compiler.variants.get(at[0])) is not None and at[1] in variant.steps:
                    compiler.step(*at, ())
            return compiler.snapshot()

    def request_steps(self) -> frozenset[StepAt]:
        """The steps whose requests the edit may change: `steps` and the steps that read theirs, at any depth."""
        steps = set(self.steps)
        for plan in self._projects:
            for variant, project in plan.variant_projects.items():
                named = {name for at_variant, name in self.steps if at_variant == variant}
                steps.update((variant, name) for name in reading_steps(project, named))
        return frozenset(steps)

    def reach(self) -> frozenset[RunKey]:
        """The runs of `steps` that state what the edit changes and whose signature differs, or that one plan has and
        the other has not."""
        saved, compiled = self.saved(self.steps), self._compiled(self.steps)
        rows = [
            (plan, row.key) for plan in (saved, compiled) for at in self.steps
            if (part := plan.parts.get(at)) is not None for row in part.rows
        ]
        # A row's signature holds the Model of the run it reads.
        keys = {key for _, key in rows} | {reading for plan, key in rows if (reading := producer(plan, key)) is not None}
        return reached_rows(saved.with_definitions(keys), compiled.with_definitions(keys), self.steps, self.changes)


@dataclass(frozen=True)
class CapturedPlan:
    """A revision's plan of every step, compiled with the authored source of each value it holds."""

    settled: SettledProjectPlan
    text: TextProject
    externals: Mapping[str, bytes]
    """The bytes of each pinned file the compile read, by the name the project gives it."""


@dataclass(frozen=True)
class PlanEdit:
    """An edit of a saved project that is compiled and never written.

    ``apply`` makes the edited project from the saved one and the saved plan of ``steps``; the edited plan holds those
    steps and the steps they read.
    """

    steps: frozenset[StepAt]
    apply: Callable[[Project, ProjectPlan], Project]


class SavedProjectPlans(Protocol):
    def read_plan(
        self, project_id: str, *, revision: str | None, steps: Collection[StepAt] | None = None,
    ) -> SettledProjectPlan: ...

    def admission_plan(
        self, project_id: str, edit: PlanEdit | None = None, *, steps: Collection[StepAt] | None = None,
    ) -> SettledProjectPlan: ...

    def holding_revision(self, project_id: str, revision: str) -> AbstractContextManager[bool]: ...



_SAVED_PLAN_CACHE_SIZE = 4
_PLAN_MEMOS = 8
KEPT_COMPILE_SESSIONS = _SAVED_PLAN_CACHE_SIZE * _PLAN_MEMOS
"""The most compile sessions a folder service keeps: a few revisions of each of its recent projects."""
_TEXT_CACHE_SIZE = 8
_HEARD_WAIT = 2.0
"""Seconds a window's read waits for the folders to hear of the changes this process has recorded, before it answers
with what they hold."""
_JOURNAL_CAPACITY = 8192
_AUTHORED_FILE_CACHE_BYTES = 64 * 1024 * 1024


@dataclass
class _RetainedFile:
    data: bytes
    paths: set[str | None]


class _AuthoredFileHistory:
    """Retain exact file revisions for Studio Undo, sharing bytes with parsed snapshots."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.size = 0
        self.files: OrderedDict[tuple[Path, str], _RetainedFile] = OrderedDict()
        self.latest: dict[Path, tuple[str, frozenset[str]]] = {}

    def is_latest(self, text: TextProject) -> bool:
        latest = self.latest.get(text.root)
        return latest is not None and latest[0] == text.revision

    def remember(self, text: TextProject) -> tuple[TextProject, set[tuple[Path, str]]]:
        root = text.root
        self.latest[root] = (text.revision, frozenset(text.file_revisions.values()))
        declaration = text.declaration
        files = {}
        for relative, digest in text.file_revisions.items():
            key = (root, digest)
            if (stored := self.files.get(key)) is None:
                data = text.files[relative]
                self.files[key] = stored = _RetainedFile(data, set())
                self.size += len(data)
            else:
                self.files.move_to_end(key)
            stored.paths.add(None if relative == declaration else relative)
            files[relative] = stored.data

        evicted = set()
        if self.size > self.capacity:
            # Each folder's latest files remain readable even when they alone exceed the budget.
            for key in tuple(self.files):
                folder, digest = key
                if digest not in self.latest[folder][1]:
                    self.size -= len(self.files.pop(key).data)
                    evicted.add(key)
                    if self.size <= self.capacity:
                        break
        return replace(text, files=MappingProxyType(files)), evicted

    def read(self, root: Path, digest: str, relative: str | None) -> bytes | None:
        key = (root, digest)
        if (file := self.files.get(key)) is not None and relative in file.paths:
            self.files.move_to_end(key)
            return file.data
        return None

    def discard(self, root: Path) -> None:
        self.latest.pop(root, None)
        for key in tuple(self.files):
            if key[0] == root:
                self.size -= len(self.files.pop(key).data)


@dataclass(frozen=True)
class _SavedState:
    state: CompileState
    text: TextProject
    settle: _Settle
    position: NewsPosition
    """Where the file feed's news stood when the state was made."""


type SettledStepsListener = Callable[[SettledProjectPlan, CompiledSteps], None]
"""Told, on a session's thread, of the steps each top-level step compiled: the revision's plan once they had, and
their Problems."""

type AdvancedListener = Callable[[SettledProjectPlan, Advanced], None]
"""Told of each state advanced from another: the revision's plan of the steps it carried."""


class CompileSessions:
    """The compile sessions a folder service started, until it closes them; after that it starts none."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._open: WeakSet[CompileSession] = WeakSet()
        self._closed = False

    def add(self, session: CompileSession) -> None:
        """Keep ``session`` to close; raise `SessionClosed` once the sessions are closed, before it compiles."""
        with self._lock:
            if self._closed:
                raise SessionClosed()
            self._open.add(session)

    def close(self) -> None:
        """Close every session: each stops between steps, and its thread has ended when this returns."""
        with self._lock:
            self._closed = True
            sessions = tuple(self._open)
        for session in sessions:
            session.close()


class SavedPlanMemo:
    """A project's one compile session, and the states of its recent revisions, most recent last.

    A revision asked for is the state that has it while nothing it read has changed since. Otherwise it is advanced
    from the latest state: from the files that differ between the two revisions, the files the file feed has named since
    that state was made, and the Store reads of the steps asked for that read differently now.
    """

    def __init__(
        self, listener: SettledStepsListener | None = None, started: CompileSessions | None = None,
        kept: KeptProject | None = None, advanced: AdvancedListener | None = None,
    ) -> None:
        self.kept = kept
        """The project's work kept on disk, which a state opened from nothing starts from when this process has none."""
        self.lock = Lock()
        self.started = CompileSessions() if started is None else started
        """The sessions the memo starts, which closing the application closes."""
        self.listener = listener
        self.advanced = advanced
        self.states: OrderedDict[tuple[object, ...], _SavedState] = OrderedDict()
        self._settles: dict[int, _Settle] = {}
        self._stated = StatedRequests()
        self._session: CompileSession | None = None
        self._begun_unasked = False
        """Whether nothing but an `unasked` read has asked the session yet."""
        self._shared = CompileShared()

    def work(self, registries: ApplicationRegistryBundle) -> _PlanWork | None:
        """The latest state's work as of its last step published, if compiled by the same code and registries: what
        a compile of an unsaved edit reuses, and publishes nothing to."""
        latest = next(reversed(self.states.values()), None)
        if latest is None or latest.settle.authority != compiler_authority(registries):
            return None
        return latest.state.current_work()

    def _told(self, compiled: CompiledSteps) -> None:
        settle = self._settles.get(compiled.session)
        if settle is not None and self.listener is not None:
            self.listener(settle(compiled.plan, compiled.computed), compiled)

    def _completed(self, session: int, plan: ProjectPlan) -> None:
        settle = self._settles.get(session)
        if settle is not None:
            note_stated(settle.store, self._stated(plan))

    def session(self) -> CompileSession:
        """The project's compile session, started once."""
        if self._session is None:
            self._session = CompileSession(
                listener=self._told, keep=self.kept.keep if self.kept is not None else None, completed=self._completed,
                background=not is_unasked(),
            )
            self._begun_unasked = is_unasked()
            self.started.add(self._session)
        return self._session

    def state(
        self, stamp: tuple[object, ...], settle: _Settle, files: ProjectFiles, open: Callable[[], _Compiler],
        steps: Collection[StepAt] | None,
    ) -> CompileState:
        """The compile state of ``settle``'s revision, under ``stamp``: kept while nothing it read has changed, else
        advanced from the latest state of the same readers, else opened from ``open``."""
        text, readers = settle.text, settle.readers
        with taken(self.lock, "a compile"):
            session = self.session()
            if self._begun_unasked and not is_unasked():
                self._begun_unasked = False
                session.ask()
            position = files.position
            saved = self.states.get(stamp)
            if saved is not None and not saved.state.failed and saved.state.published_plan() is None:
                # Its documents are being read now.
                self.states.move_to_end(stamp)
                return saved.state
            if saved is not None and not saved.state.failed:
                changes = _changes(saved, None, files, readers, steps)
                if changes is None:
                    self.states.move_to_end(stamp)
                    return saved.state
                base = saved
            else:
                base = next((
                    held for held in reversed(self.states.values())
                    if held.settle.key == settle.key and not held.state.failed
                    and held.state.published_plan() is not None
                ), None)
                changes = _changes(base, text, files, readers, steps) if base is not None else None
            if base is not None and changes is not None:
                compiler_readers = readers

                others = tuple(
                    held.state.compiler for held in reversed(self.states.values())
                    if held is not base and held.settle.key == settle.key and held.state.compiler is not None
                )

                def make(compiler: _Compiler) -> _Compiler:
                    return advance(compiler, text.project, changes, compiler_readers, others)

                def told(advanced: Advanced) -> None:
                    self._settles[advanced.session] = settle
                    if self.advanced is not None:
                        self.advanced(settle(advanced.plan), advanced)

                state = session.advance(base.state, make, told)
            else:
                state = session.open(open, lambda number: self._settles.__setitem__(number, settle))
            self.states.pop(stamp, None)
            self.states[stamp] = _SavedState(state, text, settle, position)
            while len(self.states) > _SAVED_PLAN_CACHE_SIZE:
                _, dropped = self.states.popitem(last=False)
                self._settles.pop(dropped.state.number, None)
            return state


def _changes(
    base: _SavedState, text: TextProject | None, files: ProjectFiles, readers: BaseReaders,
    steps: Collection[StepAt] | None,
) -> ProjectChanges | None:
    """What changed since ``base`` was made, to ``text`` (or to ``base``'s own revision, without it): its files, the
    files the file feed has named since, and the Store reads of ``steps`` and the steps they read, or of every step;
    None when nothing did."""
    authored: set[tuple[str, str]] = set()
    members = False
    if text is not None and text.revision != base.text.revision:
        before, after = base.text.file_revisions, text.file_revisions
        members = before.keys() != after.keys()
        for relative in before.keys() | after.keys():
            if before.get(relative) != after.get(relative) and _held_name(relative):
                address = _address(relative)
                if address.kind != "presentation":
                    authored.add((address.kind, address.id))
    named = files.changed_after(base.position)
    if named is not None:
        # The project's own files are read through its revisions, compared above.
        root = str(base.text.root) + os.sep
        named = frozenset(
            name for name in named if not (name.startswith(root) and _held_name(name.removeprefix(root)))
        )
    plan = base.state.published_plan()
    compiler = base.state.compiler
    assert plan is not None and compiler is not None
    asked = plan.parts if steps is None else {
        at for step in steps if step in plan.parts for at in plan.closure(step) if at in plan.parts
    }
    inputs = readers.inputs()

    def differs(read: tuple[str, object], value: object) -> bool:
        kind, key = read
        try:
            now: object = inputs[kind](key)
        except (OSError, ValueError) as error:
            now = type(error), str(error)
        return now != value

    prepared = any(
        differs(read, value) for read, value in compiler.prepared_reads.items()
        if isinstance(read, tuple) and not isinstance(read, AuthoredRead)
    )
    store = frozenset(
        at for at in asked if any(
            differs(read, value) for read, value in plan.parts[at].reads.store.items()
            if read not in compiler.prepared_reads
        )
    )
    if not authored and not members and named is not None and not named and not prepared and not store:
        return None
    return ProjectChanges(
        frozenset(authored), members, None if named is None else frozenset(files.file(name) for name in named),
        store, prepared,
    )


class _PackageProblems:
    """Each declaration of a package the process cannot use, reported once for the project at ``folder``."""

    def __init__(self, packages: PackageAvailability, folder: Path) -> None:
        self._packages = packages
        self._folder = folder

    @property
    def failed(self) -> frozenset[str]:
        """The packages the project's environment declares that failed to load, whether or not a step uses them."""
        return frozenset(self._packages.failures)

    def needing(self, found: tuple[ProjectDiagnostic, ...]) -> tuple[ProjectDiagnostic, ...]:
        return _needing_packages(found, self._packages, self._folder, {})

    def unavailable(self, packages: Iterable[str]) -> tuple[ProjectDiagnostic, ...]:
        reasons = {
            package: reason for package in packages
            if (reason := self._packages.unavailable(package, self._folder)) is not None
        }
        return tuple(_unavailable_packages(reasons))


def _needing_packages(
    found: tuple[ProjectDiagnostic, ...], packages: PackageAvailability, folder: Path, reasons: dict[str, str],
) -> tuple[ProjectDiagnostic, ...]:
    """``found`` with each Problem that needs an unavailable package pointing at it, and the reason added to
    ``reasons``; ``found`` itself when none does."""
    diagnostics = []
    changed = False
    for diagnostic in found:
        package = declaration_package(diagnostic.missing_key) if diagnostic.missing_key is not None else None
        if package is not None and (reason := packages.unavailable(package, folder)) is not None:
            reasons[package] = reason
            diagnostic = replace(diagnostic, code=ResolutionCode.MISSING_PACKAGE, detail="", package=package)
            changed = True
        diagnostics.append(diagnostic)
    return tuple(diagnostics) if changed else found


def _unavailable_packages(reasons: Mapping[str, str]) -> Iterator[ProjectDiagnostic]:
    return (
        ProjectDiagnostic(ResolutionCode.PACKAGE_UNAVAILABLE, "", reason, package=package)
        for package, reason in reasons.items()
    )


def package_problems(packages: PackageAvailability | None, folder: Path) -> _PackageProblems | None:
    """How a compile of the project at ``folder`` reports the packages unavailable to this process."""
    return _PackageProblems(packages, folder) if packages is not None else None


def compile_saved_project(
    text: TextProject, registries: ApplicationRegistryBundle, *, project_id: str, store: Path, readers: BaseReaders,
    source_runs: Iterable[RunKey] | None = (), memo: SavedPlanMemo | None = None,
    packages: PackageAvailability | None = None,
    publish_models: bool = True,
    steps: Collection[StepAt] | None = None,
) -> SettledProjectPlan:
    """Compile exact authored bytes and reuse them only with matching input authority.

    With ``steps``, the plan holds those steps and the steps they read, and may hold others already compiled; without,
    every step. Without ``source_runs``, the plan's definitions are left for ``RevisionPlan`` to read. With
    ``packages``, each declaration of an unavailable package is reported once for the project. Unless
    ``publish_models``, nothing is written; a later read that reuses the compile publishes its Loaded Models.
    """
    settle, state = _saved_state(
        text, registries, project_id=project_id, store=store, readers=readers, memo=memo, packages=packages,
        publish_models=publish_models, steps=steps,
    )
    wanted = None if source_runs is None else frozenset(source_runs)
    if state is None:
        return settle(compile_project(
            text.project, registries, source_runs=wanted or (), readers=settle.readers,
            packages=package_problems(packages, text.root),
        ))
    compiled = state.plan(steps)
    plan = compiled.plan
    computed = compiled.computed(plan.parts if steps is None else {at for step in steps for at in plan.closure(step)})
    return settle(plan if wanted is None else plan.with_definitions(wanted), computed)


def saved_plan_progress(
    text: TextProject, registries: ApplicationRegistryBundle, *, project_id: str, store: Path, readers: BaseReaders,
    memo: SavedPlanMemo, packages: PackageAvailability | None = None,
) -> PlanProgress:
    """At once: the revision's plan before any step, and its steps in compile order. Starts its compile."""
    settle, state = _saved_state(
        text, registries, project_id=project_id, store=store, readers=readers, memo=memo, packages=packages,
        publish_models=False,
    )
    assert state is not None
    prepared, order = state.progress()
    return PlanProgress(settle(prepared), order, state.number)


@dataclass(frozen=True)
class PlanProgress:
    """A revision's compile as it starts: the plan before any step, every step in compile order, and its state."""

    prepared: SettledProjectPlan
    order: tuple[StepAt, ...]
    session: int
    """The number of the revision's compile state."""


class _Settle:
    """Binds a plan of one saved revision to the revision."""

    def __init__(
        self, text: TextProject, project_id: str, store: Path, readers: BaseReaders, key: tuple[object, ...],
        authority: tuple[object, ...],
    ) -> None:
        self.text = text
        self.project_id = project_id
        self.store = store
        self.readers = readers
        self.key = key
        """What a compile state's readers depend on beside the revision: a state advances only from one of the same."""
        self.authority = authority
        self.regroup_refused = regroup_refused(text.project)

    def __call__(self, plan: ProjectPlan, computed: Mapping[StepAt, int] = MappingProxyType({})) -> SettledProjectPlan:
        text = self.text
        return SettledProjectPlan(
            self.project_id, text.revision, text.configuration, self.store, plan, self.readers,
            text.root, self.regroup_refused, text.project, computed,
        )


def _settling(
    text: TextProject, registries: ApplicationRegistryBundle, *, project_id: str, store: Path, readers: BaseReaders,
    files: ProjectFiles, publish_models: bool,
) -> _Settle:
    """How to bind a plan to the revision, with ``readers`` and those of its Store."""
    readers = replace(
        readers, terminal_train=terminal_train_reader(store),
        imported_model=portable_model_reader(text.root, store, registries.components, publish=publish_models),
        files=files,
    )
    authority = compiler_authority(registries)
    key = (
        project_id, text.root, store, authority, readers.external is not None, readers.figure_external is not None,
    )
    return _Settle(text, project_id, store, readers, key, authority)


def _saved_state(
    text: TextProject, registries: ApplicationRegistryBundle, *, project_id: str, store: Path, readers: BaseReaders,
    memo: SavedPlanMemo | None = None, packages: PackageAvailability | None = None, publish_models: bool = True,
    steps: Collection[StepAt] | None = None,
) -> tuple[_Settle, CompileState | None]:
    """How to bind a plan to the revision, and the revision's compile state unless its readers read per run; the
    state's Store reads of ``steps``, or of every step, are verified."""
    files = readers.files or ProjectFiles(text.root, text.store_path, authority=text.root)
    assert isinstance(files, ProjectFiles), "A saved project's compile follows its files through the file feed."
    settle = _settling(
        text, registries, project_id=project_id, store=store, readers=readers, files=files,
        publish_models=publish_models,
    )
    readers = settle.readers
    if readers.run is not None:
        return settle, None
    memo = memo if memo is not None else SavedPlanMemo()
    kept = memo.kept
    problems = package_problems(packages, text.root)

    def open() -> _Compiler:
        work = memo.work(registries)
        if kept is not None:
            kept.bind(text.root, registries)
            if work is None:
                work = kept.read()
        return open_compiler(text.project, readers, registries, work, shared=memo._shared, packages=problems)

    return settle, memo.state((*settle.key, text.revision), settle, files, open, steps)


def _regular(path: Path) -> os.stat_result:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ProjectFolderInvalid(f"{path.name} must be a regular file")
    return info


class _PendingFile(StrictModel):
    address: AuthoredFileAddress
    before: Sha256 | None
    data: str | None
    encoding: Literal["utf8", "base64"] = "utf8"

    @property
    def relative(self) -> str:
        if self.address.kind == "declaration":
            return project_declaration_name(self.address.id)
        return _relative_file(self.address)

    def target(self) -> bytes | None:
        if self.data is None:
            return None
        return b64decode(self.data, validate=True) if self.encoding == "base64" else self.data.encode()


_PENDING_FILES = TypeAdapter(list[_PendingFile])


def _relative_file(address: AuthoredFileAddress | ReplayFileAddress) -> str:
    if address == PRESENTATION_ADDRESS:
        return STUDIO_PRESENTATION_FILENAME
    if address.kind not in _FAMILIES:
        raise ProjectFolderInvalid("Invalid project file address")
    return f"{_FAMILIES[address.kind]}/{address.id}.json"


@contextmanager
def _patch_parent(root_fd: int, relative: Path, *, create: bool = False) -> Iterator[int]:
    if relative.parent == Path("."):
        yield root_fd
        return
    family = relative.parent.name
    if create:
        try:
            os.mkdir(family, dir_fd=root_fd)
        except FileExistsError:
            pass
        else:
            os.fsync(root_fd)
    descriptor = open_existing_directory(
        family, dir_fd=root_fd, error_factory=ProjectFolderInvalid, context=family,
    )
    try:
        yield descriptor
    finally:
        os.close(descriptor)


def _check_unchanged(relative: Path, directory_fd: int, exact_name: bool, before: str | None) -> None:
    if _patch_preimage(relative, directory_fd, exact_name=exact_name)[1] != before:
        raise ProjectFolderInvalid(f"{relative} changed during a Studio edit")


def _patch_preimage(relative: Path, directory_fd: int, *, exact_name: bool = False) -> tuple[int, str | None]:
    if exact_name and relative.name not in os.listdir(directory_fd):
        return 0o600, None
    try:
        descriptor, info = open_existing_file(
            relative.name, dir_fd=directory_fd, rigor=SecurePathRigor.REGULAR_FILE_IDENTITY,
            error_factory=ProjectFolderInvalid, context=relative.as_posix(),
        )
    except FileNotFoundError:
        return 0o600, None
    with os.fdopen(descriptor, "rb") as stream:
        return stat.S_IMODE(info.st_mode), sha256_bytes(stream.read())


def _finish_patch_at(root: Path, root_fd: int) -> list[str]:
    """Finish the Studio edit whose journal the folder holds; the files it wrote, the journal last."""
    try:
        descriptor, _ = open_existing_file(
            STUDIO_PATCH_JOURNAL_FILENAME, dir_fd=root_fd, rigor=SecurePathRigor.REGULAR_FILE_IDENTITY,
            error_factory=ProjectFolderInvalid, context="Studio edit journal",
        )
        with os.fdopen(descriptor, "rb") as stream:
            files = _PENDING_FILES.validate_json(stream.read())
        targets = [(file, Path(file.relative), file.target()) for file in files]
    except FileNotFoundError:
        return []
    except ValueError as error:
        raise ProjectFolderInvalid("Studio edit journal is invalid") from error
    if not files or len({relative for _, relative, _ in targets}) != len(files):
        raise ProjectFolderInvalid("Studio edit journal is invalid")
    for file, relative, _ in targets:
        if file.address.kind == "declaration":
            try:
                require_text_declaration(root, relative.name)
            except ProjectReadError as error:
                raise ProjectFolderInvalid(str(error)) from error
    for file, relative, data in targets:
        target = sha256_bytes(data) if data is not None else None
        try:
            with _patch_parent(root_fd, relative) as directory_fd:
                _, current = _patch_preimage(
                    relative, directory_fd, exact_name=file.before is None or data is None,
                )
        except FileNotFoundError:
            current = None
        if current not in (target, file.before):
            raise ProjectFolderInvalid(f"{relative} changed during a Studio edit")

    # Clear old spellings before creating new ones on case-insensitive volumes.
    for file, relative, data in sorted(targets, key=lambda target: target[2] is not None):
        exact_name = file.before is None or data is None
        try:
            with _patch_parent(root_fd, relative, create=file.before is None and data is not None) as directory_fd:
                mode, current = _patch_preimage(relative, directory_fd, exact_name=exact_name)
                target = sha256_bytes(data) if data is not None else None
                if current == target:
                    os.fsync(directory_fd)
                    continue

                guard = partial(_check_unchanged, relative, directory_fd, exact_name, file.before)
                if data is None:
                    guard()
                    os.unlink(relative.name, dir_fd=directory_fd)
                    os.fsync(directory_fd)
                else:
                    write_bytes_atomic(
                        root / relative, data, mode=mode, replace=file.before is not None,
                        before_publish=guard, directory_fd=directory_fd,
                    )
        except FileNotFoundError:
            if data is not None:
                raise

    os.fsync(root_fd)
    os.unlink(STUDIO_PATCH_JOURNAL_FILENAME, dir_fd=root_fd)
    os.fsync(root_fd)
    return [str(root / relative) for _, relative, _ in targets] + [str(root / STUDIO_PATCH_JOURNAL_FILENAME)]


def _publish_patch(folder: _LockedProjectFolder, files: list[_PendingFile], guard: Callable[[], None]) -> None:
    if not files:
        return
    file = files[0]
    if len(files) == 1 and file.before is not None and file.data is not None and file.address != PRESENTATION_ADDRESS:
        relative = Path(file.relative)
        with _patch_parent(folder.descriptor, relative) as directory_fd:
            mode, _ = _patch_preimage(relative, directory_fd)
        data = file.target()
        assert data is not None
        folder.write(folder.path / relative, data, mode=mode, before_publish=guard)
    else:
        # Readers recover the edit after its journal has been published.
        folder.write(
            folder.path / STUDIO_PATCH_JOURNAL_FILENAME, _PENDING_FILES.dump_json(files), replace=False,
            before_publish=guard,
        )
        folder.wrote(_finish_patch_at(folder.path, folder.descriptor))


def _free_member_name(project: dict, family: MemberFamily, member: str) -> str:
    """The name of a copy: a document's stem numbered, or a step's kind, whichever key is unused."""
    if family == "documents":
        stem = re.sub(r"-[0-9]+$", "", member)
        return generated_name(stem, lambda name: name == stem or name in project["documents"])
    return generated_name(project["steps"][member]["kind"], project["steps"].__contains__)


def _check_file_spellings(root: Path, files: Iterable[str]) -> None:
    lock = root / STUDIO_WRITE_LOCK_FILENAME
    try:
        alternate = lock.with_name(lock.name.upper()).lstat()
    except FileNotFoundError:
        return
    if not os.path.samestat(alternate, lock.lstat()):
        return
    folded = set()
    for name in files:
        normalized = name.casefold()
        if normalized in folded:
            raise ProjectFolderInvalid(f"{name} aliases another authored file on this volume")
        folded.add(normalized)


@dataclass(frozen=True)
class _LockedProjectFolder:
    location: ProjectFolderLocation
    descriptor: int
    check: Callable[[], None]
    tell: Callable[[ProjectFolderLocation, list[str]], _FolderChange | None] | None = None
    """Called with the files each write published, for the folder's reader in this process."""
    heard: list[_FolderChange] = field(default_factory=list)
    """What ``tell`` found changed by this hold's writes."""

    def wrote(self, written: list[str]) -> None:
        if self.tell is not None and (change := self.tell(self.location, written)) is not None:
            self.heard.append(change)

    @property
    def path(self) -> Path:
        return self.location.path

    def write(
        self, path: Path, data: bytes, *, before_publish: Callable[[], None],
        mode: int = 0o600, replace: bool = True,
    ) -> None:
        def guard() -> None:
            self.check()
            before_publish()

        relative = path.relative_to(self.path)
        self.check()
        with _patch_parent(self.descriptor, relative, create=not replace) as directory:
            write_bytes_atomic(path, data, mode=mode, replace=replace, before_publish=guard, directory_fd=directory)
        self.wrote([str(path)])


@contextmanager
def _folder_lock(
    location: ProjectFolderLocation, *, write: bool = True, declaration: str | None = None,
    verify_project: bool = False, detach: Callable[[int], None] | None = None,
    tell: Callable[[ProjectFolderLocation, list[str]], _FolderChange | None] | None = None,
) -> Iterator[_LockedProjectFolder]:
    """The folder locked, with an interrupted Studio edit finished first; ``tell`` is told the files it and each write
    while locked publish."""
    root = location.path
    with project_directory_chain(root) as chain:
        _, directory, info = chain[-1]
        if info.st_ino != location.inode:
            raise Refused(ProjectFolderReplaced())

        def check_folder() -> None:
            recheck_directory_chain(chain, error_factory=ProjectFolderInvalid, context="Project folder")

        def check_declaration() -> None:
            if verify_project or declaration is not None:
                try:
                    read_text_project_declaration(root, directory, expected=declaration)
                except (OSError, ProjectReadError) as error:
                    raise ProjectFolderInvalid(str(error)) from error

        check_declaration()
        lock = STUDIO_WRITE_LOCK_FILENAME
        descriptor = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=directory)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            check_folder()
            opened = os.fstat(descriptor)
            current = os.stat(lock, dir_fd=directory, follow_symlinks=False)
            if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1 or (opened.st_dev, opened.st_ino) != (
                current.st_dev, current.st_ino,
            ):
                raise ProjectFolderInvalid("Project write lock changed")
            try:
                os.stat(STUDIO_PATCH_JOURNAL_FILENAME, dir_fd=directory, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if not write:
                    fcntl.flock(descriptor, fcntl.LOCK_EX)
                    check_folder()
                check_declaration()
                written = _finish_patch_at(root, directory)
                if tell is not None and written:
                    tell(location, written)
            yield _LockedProjectFolder(location, directory, check_folder, tell)
            check_folder()
            if detach is not None:
                detach(chain[-2][1])
        finally:
            os.close(descriptor)


def _delete_project_folder(location: ProjectFolderLocation, parent: int) -> None:
    """Detach the verified directory before removing any of its contents."""
    staging = f".studio-delete-{token_hex(16)}"
    os.mkdir(staging, mode=0o700, dir_fd=parent)
    empty = True
    try:
        staged = os.open(staging, directory_open_flags(error_factory=OSError), dir_fd=parent)
        try:
            rename_no_replace(
                location.path.name, "project", source_dir_fd=parent, destination_dir_fd=staged,
                error_factory=OSError, context="Studio project deletion",
            )
            empty = False
            moved = os.stat("project", dir_fd=staged, follow_symlinks=False)
            if not stat.S_ISDIR(moved.st_mode) or moved.st_ino != location.inode:
                rename_no_replace(
                    "project", location.path.name, source_dir_fd=staged, destination_dir_fd=parent,
                    error_factory=OSError, context="restore replaced Studio project folder",
                )
                empty = True
                raise Refused(ProjectFolderReplaced())
            rmtree("project", dir_fd=staged)
            empty = True
        finally:
            os.close(staged)
    finally:
        # A failed restore or removal leaves recoverable files inside staging.
        if empty:
            os.rmdir(staging, dir_fd=parent)
    os.fsync(parent)


def check_revision(resource: _Resource, expected: str, current: str) -> None:
    if expected != current:
        raise revision_changed(resource, current)


def _read_presentation(root: Path) -> tuple[bytes | None, str]:
    path = root / STUDIO_PRESENTATION_FILENAME
    try:
        _regular(path)
        data = path.read_bytes()
    except FileNotFoundError:
        return None, sha256_bytes(b"feedbax.presentation.v1\0")
    return data, sha256_bytes(b"feedbax.presentation.v1\1" + data)


def _encode_presentation(presentation: PresentationDocument) -> bytes:
    return write_project_file(presentation, source=STUDIO_PRESENTATION_FILENAME)


def _decode_presentation(data: bytes | None) -> PresentationDocument:
    return (
        PresentationDocument.model_validate(strict_json_loads(data, ref=STUDIO_PRESENTATION_FILENAME))
        if data is not None else PresentationDocument()
    )


def write_new_project_folder(
    destination: Path,
    project: Project,
    configuration: ProjectConfiguration,
    presentation: PresentationDocument,
    *, registries: StoredRegionResolver,
) -> None:
    """Publish the ordinary authored folder and presentation in one exclusive rename."""
    root = destination.parent.resolve(strict=True)
    files = dump_text_project(project, configuration, registries=registries)
    _validate_model_presentation(presentation, project)
    files[STUDIO_PRESENTATION_FILENAME] = _encode_presentation(presentation)
    with TemporaryDirectory(prefix=".studio-project-", dir=root) as staged:
        staging = Path(staged)
        for relative, data in files.items():
            write_bytes_atomic(staging / relative, data, replace=False)
        parent = os.open(root, directory_open_flags(error_factory=OSError))
        try:
            rename_no_replace(
                staging.name,
                destination.name,
                source_dir_fd=parent,
                destination_dir_fd=parent,
                error_factory=OSError,
                context="new Studio project",
            )
        finally:
            os.close(parent)
        sync_parent_directories(root / destination.name)


@dataclass(frozen=True)
class ModelEditChange:
    before_snapshot: StudioProjectSnapshot
    before: tuple[dict[str, JsonValue], dict[str, JsonValue]]
    after: tuple[dict[str, JsonValue], dict[str, JsonValue]]


@dataclass(frozen=True)
class AppliedModelEdit:
    """``change`` is the shown document's change when the edit wrote its file and layout alone."""

    members: StudioProjectMembers
    changed: tuple[ModelAddress, ...]
    clipboard: ModelClipboard | None
    change: ModelEditChange | None
    created: tuple[str, ...] = ()
    problems: tuple[ModelGraphProblem, ...] = ()
    sweep_problems: tuple[Refusal, ...] = ()


type _Stamp = tuple[int, int, int, int, int]


def _stamp(info: os.stat_result) -> _Stamp:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True, slots=True)
class _HeldFile:
    """One authored file as it was read: its stamp then, its bytes and their digest, and what it holds, or why it
    cannot be read. The presentation's holds nothing; its digest is the presentation revision."""

    stamp: _Stamp
    data: bytes
    digest: str
    member: TextProjectMember | ProjectReadError | None


def _held_name(relative: str) -> bool:
    """Whether the folder's state holds the file at ``relative``: the declaration, the presentation, or a family's."""
    family, slash, file = relative.partition("/")
    if not slash:
        return relative.endswith(PROJECT_DECLARATION_SUFFIX) or relative == STUDIO_PRESENTATION_FILENAME
    return family in _KINDS and "/" not in file and file.endswith(".json")


def _address(relative: str) -> AuthoredFileAddress:
    if relative == STUDIO_PRESENTATION_FILENAME:
        return PRESENTATION_ADDRESS
    if "/" not in relative:
        return DECLARATION_ADDRESS
    family, _, file = relative.partition("/")
    return AuthoredFileAddress(kind=_KINDS[family], id=file.removesuffix(".json"))


def _read_held(root: Path, relative: str, parsed: tuple[str, TextProjectMember] | None = None) -> _HeldFile | None:
    """The file at ``relative`` as it is now, read and validated; None when there is none, or when only a differently
    cased name finds it on a case-insensitive volume. ``parsed`` is a digest and the member those bytes make, which is
    taken rather than validated again when the file has that digest."""
    path = root / relative
    for _ in range(3):
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except (FileNotFoundError, NotADirectoryError):
            return None
        except OSError as error:
            if error.errno != errno.ELOOP:
                return _HeldFile((0, 0, 0, 0, 0), b"", "", ProjectReadError(path, str(error)))
            try:
                return _HeldFile(_stamp(path.lstat()), b"", "", ProjectReadError(path, "expected a regular file"))
            except FileNotFoundError:
                return None
        with os.fdopen(descriptor, "rb") as stream:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode):
                return _HeldFile(_stamp(before), b"", "", ProjectReadError(path, "expected a regular file"))
            if hasattr(fcntl, "F_GETPATH"):
                spelling = fcntl.fcntl(descriptor, fcntl.F_GETPATH, bytes(1024))
                if os.path.basename(os.fsdecode(spelling.split(b"\0", 1)[0])) != path.name:
                    return None
            data = stream.read()
            after = os.fstat(descriptor)
        if _stamp(after) != _stamp(before):
            continue
        if relative == STUDIO_PRESENTATION_FILENAME:
            return _HeldFile(_stamp(before), data, sha256_bytes(b"feedbax.presentation.v1\1" + data), None)
        digest = sha256_bytes(data)
        if parsed is not None and parsed[0] == digest:
            return _HeldFile(_stamp(before), data, digest, parsed[1])
        try:
            member: TextProjectMember | ProjectReadError = parse_text_project_member(root, relative, data)
        except ProjectReadError as error:
            member = error
        return _HeldFile(_stamp(before), data, digest, member)
    return _HeldFile((0, 0, 0, 0, 0), b"", "", ProjectReadError(path, "changed while it was being read"))


@dataclass(frozen=True)
class _FolderChange:
    """What one advance of a folder's state found: the files that changed, and the cursor of the journal after it."""

    files: frozenset[str]
    cursor: Cursor


class _FolderState:
    """A project folder's authored files as last read, each by its stamp, and the project they make.

    A named file is read, validated and hashed alone, and replaces its entry; the project and its revision are made
    again from the entries. The documents based on each document are kept with the project."""

    def __init__(self, location: ProjectFolderLocation, source: FileHandle) -> None:
        self.location = location
        self.source = source
        """The state's hold on the file source, with the folder as its root."""
        self.lock = RLock()
        self.files: dict[str, _HeldFile] = {}
        self.text: TextProject | ProjectReadError | None = None
        """The project the files make, or why they make none; None before the folder is first read."""
        self.based: Mapping[str, tuple[str, ...]] = MappingProxyType({})
        self.pending: set[str] = set()
        """Files named while another process's Studio edit was pending, applied once it is finished."""
        self.parsed: dict[str, tuple[str, TextProjectMember]] = {}
        """Members a write in this process validated before writing their bytes, by file, with those bytes' digest."""

    @property
    def presentation_revision(self) -> str:
        held = self.files.get(STUDIO_PRESENTATION_FILENAME)
        return held.digest if held is not None else _ABSENT_PRESENTATION

    def listed(self) -> set[str]:
        """Every held file in the folder now."""
        root = self.location.path
        found = set()
        try:
            found.update(name for name in os.listdir(root) if _held_name(name))
            for family in _KINDS:
                directory = root / family
                try:
                    info = directory.lstat()
                except FileNotFoundError:
                    continue
                if not stat.S_ISDIR(info.st_mode):
                    raise ProjectReadError(directory, "expected a directory")
                found.update(f"{family}/{name}" for name in os.listdir(directory) if name.endswith(".json"))
        except OSError as error:
            raise ProjectReadError(root, str(error)) from error
        return found

    def observe(self, names: Iterable[str]) -> dict[str, _HeldFile | None]:
        """Of ``names``, those whose stamp differs from the one held, read again; None for one that is gone."""
        root = self.location.path
        found: dict[str, _HeldFile | None] = {}
        for name in names:
            held = self.files.get(name)
            try:
                info = (root / name).lstat()
            except (FileNotFoundError, NotADirectoryError):
                if held is not None:
                    found[name] = None
                continue
            except OSError:
                info = None
            if held is None or info is None or _stamp(info) != held.stamp:
                found[name] = _read_held(root, name, self.parsed.get(name))
        return found

    def take(self, found: Mapping[str, _HeldFile | None]) -> frozenset[str]:
        """Replace the entries ``found`` and make the project again; the names whose content changed."""
        changed = set()
        for name, held in found.items():
            before = self.files.get(name)
            if held is None:
                if self.files.pop(name, None) is not None:
                    changed.add(name)
                continue
            self.files[name] = held
            if before is None or before.digest != held.digest or isinstance(before.member, ProjectReadError) \
                    or isinstance(held.member, ProjectReadError):
                changed.add(name)
        if changed - {STUDIO_PRESENTATION_FILENAME} or not isinstance(self.text, TextProject):
            self.text = self._project()
        return frozenset(changed)

    def _project(self) -> TextProject | ProjectReadError:
        authored = {name: held for name, held in self.files.items() if name != STUDIO_PRESENTATION_FILENAME}
        for name in sorted(authored):
            if isinstance(failure := authored[name].member, ProjectReadError):
                return failure
        try:
            text = text_project_of(
                self.location.path, {name: held.data for name, held in authored.items()},
                {name: held.member for name, held in authored.items()},  # type: ignore[misc]
                {name: held.digest for name, held in authored.items()},
            )
        except ProjectReadError as error:
            return error
        based: dict[str, list[str]] = {}
        for name, document in text.project.documents.items():
            if isinstance(document, BasedDocument):
                based.setdefault(document.base.document, []).append(name)
        self.based = MappingProxyType({name: tuple(children) for name, children in based.items()})
        return text

    def documents_based_on(self, names: Iterable[str]) -> list[str]:
        """``names`` and every document whose base chain reaches one of them, each once."""
        found = dict.fromkeys(names)
        queue = list(found)
        while queue:
            for child in self.based.get(queue.pop(), ()):
                if child not in found:
                    found[child] = None
                    queue.append(child)
        return list(found)


_ABSENT_PRESENTATION = sha256_bytes(b"feedbax.presentation.v1\0")
_FOLLOWED_FOLDERS = ("", *_KINDS)


class ProjectFolder:
    """Read and edit named projects under a caller-supplied parent directory."""

    def __init__(
        self, root: Path, registries: ApplicationRegistryBundle, *,
        local_folder: ProjectFolderLocation | None = None,
        recorded_folders: Callable[[], Iterable[ProjectFolderLocation]] = tuple,
        load_examples: Callable[[], Mapping[str, ShippedExample]] = dict,
        packages: PackageAvailability | None = None,
        compile_cache: Path | None = None,
        journal: Journal | None = None,
        files: Callable[[], tuple[FileFeed, Follower]] = process_files,
    ) -> None:
        """``compile_cache`` is the folder where compile work is kept for a later process; without it none is.
        ``journal`` is the backend's, where each change of a folder read is appended; ``files`` gives the file source
        those folders are followed through."""
        self.locations = ProjectLocations(root, local=local_folder, recorded=recorded_folders)
        self.root = self.locations.root
        self.journal = journal if journal is not None else Journal(uuid4().hex, _JOURNAL_CAPACITY)
        self._files = files
        self._states: dict[Path, _FolderState] = {}
        self._followed: dict[str, tuple[_FolderState, str]] = {}
        """By the path of a folder the file source follows, the state of the project folder it is in, and its family."""
        self._states_lock = Lock()
        self._following = ExitStack()
        self.compiles = KeptCompiles(compile_cache, CompileCode().key) if compile_cache is not None else None
        self.packages = packages
        self.registries = registries
        self.regions = StoredRegionRegistries(registries)
        self._load_examples = load_examples
        self._step_listeners: list[SettledStepsListener] = []
        self._advanced_listeners: list[AdvancedListener] = []
        self._sessions = CompileSessions()
        self._plan_memos = lru_cache(maxsize=_PLAN_MEMOS)(
            lambda project_id: SavedPlanMemo(
                self._steps_compiled, self._sessions,
                self.compiles.project(project_id) if self.compiles is not None else None,
                self._states_advanced,
            ),
        )
        self._plan_memos_lock = Lock()
        self._names: OrderedDict[str, dict[str, StudioProjectMemberNames]] = OrderedDict()
        self._texts_lock = Lock()
        self._authored_files = _AuthoredFileHistory(_AUTHORED_FILE_CACHE_BYTES)

    def on_steps_compiled(self, listener: SettledStepsListener, advanced: AdvancedListener | None = None) -> None:
        """Tell ``listener`` of each step a compile session completes, on the session's thread, and ``advanced`` of
        each compile state advanced from another, with the steps it carried."""
        self._step_listeners.append(listener)
        if advanced is not None:
            self._advanced_listeners.append(advanced)

    def _steps_compiled(self, settled: SettledProjectPlan, compiled: CompiledSteps) -> None:
        for listener in self._step_listeners:
            listener(settled, compiled)

    def _states_advanced(self, settled: SettledProjectPlan, advanced: Advanced) -> None:
        for listener in self._advanced_listeners:
            listener(settled, advanced)

    def close(self) -> None:
        """Close every compile session the service started, and start none after: each stops between steps, and its
        thread has ended when this returns. The folders read are no longer followed."""
        self._following.close()
        with self._states_lock:
            states = list(self._states.values())
            self._states.clear()
            self._followed.clear()
        for state in states:
            state.source.close()
        with self._plan_memos_lock:
            self._plan_memos.cache_clear()
        self._sessions.close()
        if self.compiles is not None:
            self.compiles.writer.flush()

    def plan_memo(self, project_id: str) -> SavedPlanMemo:
        """The project's one memo, whose lock makes requests that arrive together share a compile."""
        with self._plan_memos_lock:
            return self._plan_memos(project_id)

    def project_id(self, address: str) -> str:
        return self.locations.named(address).project_id

    def _locked_folder(self, project_id: str, *, write: bool = True) -> AbstractContextManager[_LockedProjectFolder]:
        return _folder_lock(self.locations.named(project_id), write=write, tell=self._wrote)

    def _wrote(self, location: ProjectFolderLocation, written: list[str]) -> _FolderChange | None:
        """Read the files this process wrote into the folder's state, then tell the file source of them; what changed.

        In this order the state holds them before the source's followers hear of them, so they find nothing new."""
        root = str(location.path)
        relatives = [os.path.relpath(name, root) for name in written]
        state = self._state(location)
        change = self._advance(state, [
            relative for relative in relatives if _held_name(relative) or relative == STUDIO_PATCH_JOURNAL_FILENAME
        ])
        state.source.wrote(written)
        return change

    def _state(self, location: ProjectFolderLocation) -> _FolderState:
        """The folder's state, read whole and followed from now on when it has none."""
        with taken(self._states_lock, "the project's files"):
            previous = self._states.get(location.path)
            if previous is not None and previous.location == location:
                return previous
            state = self._states[location.path] = _FolderState(location, self._files()[0].handle(str(location.path)))
            if not self._followed:
                self._following.enter_context(self._files()[1].subscribed(weakly(self._files_changed)))
                finalize(self, self._following.close)
            for family in _FOLLOWED_FOLDERS:
                self._followed[str(location.path / family) if family else str(location.path)] = (
                    state, f"{family}/" if family else "",
                )
        if previous is not None:
            previous.source.close()
        state.source.follow(str(location.path / family) if family else str(location.path) for family in _FOLLOWED_FOLDERS)
        self._advance(state, None)
        return state

    def _files_changed(self, answer: Answer) -> None:
        """Apply what the file source says changed to the folders it names, or read every folder again."""
        if isinstance(answer, ReadAgain):
            with self._states_lock:
                states = list(self._states.values())
            for state in states:
                self._advance(state, None)
            return
        named: dict[int, tuple[_FolderState, set[str]]] = {}
        with self._states_lock:
            for name in answer.names:
                folder, file = os.path.split(name)
                if (followed := self._followed.get(folder)) is None:
                    continue
                state, prefix = followed
                if _held_name(relative := prefix + file) or relative == STUDIO_PATCH_JOURNAL_FILENAME:
                    named.setdefault(id(state), (state, set()))[1].add(relative)
        for state, relatives in named.values():
            self._advance(state, relatives)

    def _advance(self, state: _FolderState, names: Collection[str] | None) -> _FolderChange | None:
        """Read again the files ``names`` of the folder, or every file in it now, and append what changed to the
        journal: the files, or, when the folder became unreadable or readable again, that it is to be read again.
        While a Studio edit of another process is pending, named files wait for it to finish."""
        root = state.location.path
        with state.lock:
            previous = state.text
            presentation = state.presentation_revision
            if names is not None and lexists(root / STUDIO_PATCH_JOURNAL_FILENAME):
                state.pending.update(names)
                return None
            changed: frozenset[str] = frozenset()
            try:
                listed = state.listed() if names is None else None
            except ProjectReadError as error:
                state.text = error
            else:
                pending, state.pending = state.pending, set()
                if listed is None:
                    found = state.observe((set(names or ()) | pending) - {STUDIO_PATCH_JOURNAL_FILENAME})
                else:
                    # A file held but no longer listed is gone, even where a case-insensitive volume still finds it.
                    found = state.observe(listed) | dict.fromkeys(state.files.keys() - listed)
                changed = state.take(found)
            text = state.text
            if isinstance(text, TextProject) and (
                not isinstance(previous, TextProject) or previous.revision != text.revision
            ):
                with self._texts_lock:
                    self._authored_files.remember(text)
            name = f"folder:{state.location.project_id}"
            if previous is None:
                return _FolderChange(changed, self.journal.cursor)
            if isinstance(text, TextProject) != isinstance(previous, TextProject):
                read_again = StudioProjectReadAgain(project_id=state.location.project_id)
                return _FolderChange(changed, self.journal.append((name,), {name: read_again}))
            if not isinstance(text, TextProject) or not isinstance(previous, TextProject) or not changed or (
                text.revision == previous.revision and state.presentation_revision == presentation
            ):
                return None
            return _FolderChange(changed, self.journal.append((name,), {name: StudioProjectDocumentsChanged(
                project_id=state.location.project_id, before=previous.revision, revision=text.revision,
                presentation_revision=state.presentation_revision, files=[_address(file) for file in sorted(changed)],
            )}))

    def _load(
        self, location: ProjectFolderLocation, *, declaration: str | None = None, exact: bool = False,
    ) -> TextProject:
        """The folder's project as its state holds it: as the file source last told of it, once every change already
        recorded in this process has been told, or, ``exact``, as its files are now, every file in it listed and stated
        and those changed read again."""
        state = self._state(location)
        if exact or state.text is None:
            self._advance(state, None)
        else:
            files, follower = self._files()
            follower.delivered(files.journal.cursor, _HEARD_WAIT)
        return self._held(state, declaration=declaration)

    def _held(self, state: _FolderState, *, declaration: str | None = None) -> TextProject:
        """The project the folder's state holds, which must be readable and, given ``declaration``, declared by it."""
        text = state.text
        if not isinstance(text, TextProject):
            raise ProjectFolderInvalid(str(text)) from text
        if declaration is not None and text.declaration != declaration:
            wrong = ProjectReadError(text.root / declaration, "not the folder's project declaration")
            raise ProjectFolderInvalid(str(wrong)) from wrong
        return text

    def _variant_names(self, text: TextProject) -> dict[str, StudioProjectMemberNames]:
        """Each variant's member names, which a revision's content decides, so they are kept for recent revisions."""
        with self._texts_lock:
            names = self._names.get(text.revision)
        if names is None:
            shared = StudioProjectMemberNames.from_project(text.project)
            names = {
                key: shared if project is text.project else StudioProjectMemberNames.from_project(project)
                for key, project in project_variants(text.project, self.registries).items()
            }
        with self._texts_lock:
            self._names[text.revision] = names
            self._names.move_to_end(text.revision)
            while len(self._names) > _TEXT_CACHE_SIZE:
                self._names.popitem(last=False)
        return dict(names)

    def _document_values(
        self, text: TextProject, names: Iterable[str],
    ) -> tuple[dict[str, JsonValue], dict[str, StudioReportValues], dict[str, list[Refusal]]]:
        """Of the documents ``names`` that exist: the composed payload of each based one that composes, the values of
        each readable Report, and by document the Problem of each that does not compose, placed at the document of its
        chain that it is about."""
        documents = text.project.documents
        composed = {}
        report_values = {}
        problems: dict[str, list[Refusal]] = {}
        for name in names:
            if (document := documents.get(name)) is None:
                continue
            entry = document
            if isinstance(document, BasedDocument):
                entry = compose_document(documents.get, name, regions=self.regions)
                if isinstance(entry, ProjectDiagnostic):
                    problems.setdefault(name, []).append(diagnostic_refusal(
                        replace(entry, authored_file=f"documents/{entry.document or name}.json"),
                        declaration=text.declaration,
                    ))
                    continue
                composed[name] = entry.payload
            if isinstance(entry, RootDocument) and entry.schema_id == REPORT_DOCUMENT_SCHEMA_ID:
                try:
                    report = ReportDocument.model_validate(entry.payload)
                except ValidationError:
                    continue  # Plan reports invalid Report content.
                report_values[name] = StudioReportValues(completeness=report.completeness)
        return composed, report_values, problems

    def _presentation(self, root: Path) -> tuple[PresentationDocument | None, str, Literal["unreadable_presentation"] | None]:
        data, revision = _read_presentation(root)
        try:
            presentation = _decode_presentation(data)
        except (ValueError, UnicodeError):
            return None, revision, "unreadable_presentation"
        return presentation, revision, None

    def _snapshot(self, location: ProjectFolderLocation, text: TextProject) -> StudioProjectSnapshot:
        presentation, presentation_revision, presentation_error = self._presentation(text.root)
        if presentation is not None:
            try:
                _validate_model_presentation(presentation, text.project)
            except ValueError:
                presentation, presentation_error = None, "unreadable_presentation"
        composed, report_values, problems = self._document_values(text, text.project.documents)
        return StudioProjectSnapshot(
            project_id=location.project_id,
            variant_names=self._variant_names(text),
            composed=composed,
            report_values=report_values,
            problems=problems,
            revision=text.revision,
            project=text.project,
            presentation=presentation,
            presentation_revision=presentation_revision,
            presentation_error=presentation_error,
            file_revisions=[
                StudioAuthoredFileRevision(address=_address(relative), revision=digest)
                for relative, digest in text.file_revisions.items() if "/" in relative
            ],
            declaration=StudioAuthoredDeclaration(
                revision=text.file_revisions[text.declaration],
                authored_revision=authored_declaration_revision(text.manifest),
            ),
            settings=text.configuration.settings,
            default_keep_superseded_days=DEFAULT_KEEP.days,
            default_keep_removed_days=DEFAULT_KEEP.days,
        )

    def _members(
        self, location: ProjectFolderLocation, text: TextProject, files: Collection[str], cursor: Cursor,
    ) -> StudioProjectMembers:
        """The members of the authored ``files`` (relative to the folder) at ``text``'s revision, with the values of
        the documents based on them."""
        project = text.project
        addresses = list({(a.kind, a.id): a for a in map(_address, files)}.values())
        documents = {address.id: project.documents.get(address.id) for address in addresses if address.kind == "document"}
        steps = {address.id: project.steps.get(address.id) for address in addresses if address.kind == "step"}
        sweep_named = any(address.kind in ("declaration", "variant") for address in addresses)
        recomposed = self._state(location).documents_based_on(documents)
        composed, report_values, problems = self._document_values(text, recomposed)
        if sweep_named or project.sweep is not None:
            every = self._variant_names(text)
            variant_names = every if sweep_named else {
                variant: StudioProjectMemberNames(
                    documents={name: names.documents[name] for name in documents if name in names.documents},
                    steps={name: names.steps[name] for name in steps if name in names.steps},
                ) for variant, names in every.items()
            }
        else:
            variant_names = {DEFAULT_SWEEP_ROW: StudioProjectMemberNames(
                documents={name: document.label for name, document in documents.items() if document is not None},
                steps={name: step.label for name, step in steps.items() if step is not None},
            )}
        presentation, presentation_revision, presentation_error = (
            self._presentation(text.root) if PRESENTATION_ADDRESS in addresses else (None, None, None)
        )
        return StudioProjectMembers(
            project_id=location.project_id,
            revision=text.revision,
            presentation_revision=presentation_revision or self._state(location).presentation_revision,
            cursor=StudioCursor(instance=cursor.instance, position=cursor.position),
            files=addresses,
            documents=documents,
            steps=steps,
            sweep=project.sweep,
            file_revisions=[
                StudioAuthoredFileRevision(address=_address(file), revision=digest)
                for file in files if "/" in file and (digest := text.file_revisions.get(file)) is not None
            ],
            declaration=StudioAuthoredDeclaration(
                revision=text.file_revisions[text.declaration],
                authored_revision=authored_declaration_revision(text.manifest),
            ),
            settings=text.configuration.settings,
            name=text.configuration.project if DECLARATION_ADDRESS in addresses else None,
            recomposed=recomposed,
            composed=composed,
            report_values=report_values,
            problems=problems,
            variant_names=variant_names,
            presentation=presentation,
            presentation_error=presentation_error,
        )

    def members(self, project_id: str, body: StudioProjectMembersRead) -> StudioProjectMembers:
        """A window's read of the members of ``body.files`` at ``body.revision``, which it merges into the snapshot it
        holds; the cursor is taken before the read."""
        return self._current_members(project_id, body.revision, body.files)

    def _current_members(
        self, project_id: str, revision: str, addresses: Iterable[AuthoredFileAddress] = (),
    ) -> StudioProjectMembers:
        """The members of ``addresses`` at ``revision``, the folder's revision now; with none, what a write that
        changed nothing replies."""
        cursor = self.journal.cursor
        with self._locked_folder(project_id, write=False) as folder:
            text = self._load(folder.location)
            check_revision("project", revision, text.revision)
            files = [text.declaration if address == DECLARATION_ADDRESS else _relative_file(address) for address in addresses]
            return self._members(folder.location, text, files, cursor)

    def _content(self, project_id: str, revision: str) -> SavedContent:
        """The project and presentation at ``revision``, without the values a snapshot composes."""
        text = self.read_authored_snapshot(project_id, revision=revision)
        return SavedContent(text.project, self._presentation(text.root)[0])

    def _exact(self, folder: _LockedProjectFolder) -> tuple[TextProject, _FolderChange | None]:
        """The held folder's project as its files are now, and what reading them found changed."""
        state = self._state(folder.location)
        found = self._advance(state, None)
        return self._held(state), found

    def _saved(self, folder: _LockedProjectFolder, found: _FolderChange | None) -> StudioProjectMembers:
        """A writer's reply: the members of the files that changed while ``folder`` was held, ``found`` before its
        writes and its writes after, with the journal's cursor after them."""
        text = self._held(self._state(folder.location))
        heard = ([found] if found is not None else []) + folder.heard
        changed = frozenset().union(*(change.files for change in heard))
        return self._members(folder.location, text, changed, heard[-1].cursor if heard else self.journal.cursor)

    def _document(self, location: ProjectFolderLocation, text: TextProject) -> StudioProjectDocument:
        return StudioProjectDocument(
            configuration=text.configuration,
            snapshot=self._snapshot(location, text),
        )

    def open(self, project_id: str) -> StudioProjectDocument:
        return self._open_folder(self.locations.named(project_id))

    def list_projects(self) -> StudioProjectList:
        """List valid home projects without opening them or recovering pending writes."""
        try:
            children = tuple(self.root.iterdir())
        except FileNotFoundError:
            children = ()
        except OSError as error:
            raise ProjectFolderInvalid(str(error)) from error
        projects = (entry for child in children if (entry := self._list_entry(child)) is not None)
        return StudioProjectList(projects=sorted(projects, key=lambda project: (
            (False, project.name) if isinstance(project, StudioProjectListEntry) else (True, project.folder),
            project.project_id,
        )))

    def _list_entry(self, folder: Path) -> StudioProjectListEntry | StudioUnreadableProject | None:
        """The folder's entry, or None when it is not a project folder: it holds no declaration, or is no longer a
        directory."""
        try:
            if not folder.is_dir() or folder.is_symlink():
                return None
            if not any(child.name.endswith(PROJECT_DECLARATION_SUFFIX) for child in folder.iterdir()):
                return None
            location = ProjectFolderLocation.selected(folder)
        except (OSError, Refused):
            return None
        try:
            text = self._load(location)
            held = self._state(location).files
            modified_ns = max(held[name].stamp[3] for name in text.files if name in held)
            if ProjectFolderLocation.selected(folder) != location:
                return None
        except (OSError, Refused, ProjectFolderInvalid, ProjectReadError):
            return StudioUnreadableProject(project_id=location.project_id, folder=str(location.path), unreadable=True)
        return StudioProjectListEntry(
            project_id=location.project_id, name=text.configuration.project,
            folder=str(location.path), step_count=len(text.project.steps),
            modified=datetime.fromtimestamp(modified_ns / 1_000_000_000, tz=timezone.utc),
        )

    def _open_folder(
        self, location: ProjectFolderLocation, *, declaration: str | None = None, exact: bool = False,
    ) -> StudioProjectDocument:
        with _folder_lock(location, write=False, declaration=declaration, verify_project=True, tell=self._wrote):
            document = self._document(location, self._load(location, declaration=declaration, exact=exact))
        self.locations.remember(location)
        return document

    def read(self, project_id: str, *, revision: str | None = None) -> StudioProjectSnapshot:
        with self._locked_folder(project_id, write=False) as folder:
            text = self._load(folder.location)
            if revision is not None:
                check_revision("project", revision, text.revision)
            return self._snapshot(folder.location, text)

    def read_files(self, project_id: str, body: StudioAuthoredFilesRead) -> StudioAuthoredFiles:
        """Read a batch of exact authored bytes from one folder's current and retained revisions."""
        found = []
        missing = []
        with self._locked_folder(project_id, write=False) as folder:
            text = self._load(folder.location)
            with self._texts_lock:
                for file in body.files:
                    address = file.address
                    relative = None if isinstance(address, ReplayDeclarationAddress) else _relative_file(address)
                    data = self._authored_files.read(text.root, file.revision, relative)
                    if data is None:
                        missing.append(address)
                    else:
                        found.append((file, data))
        if missing:
            raise Refused(FileRevisionUnavailable(addresses=tuple(missing)))
        return StudioAuthoredFiles(files=[
            StudioAuthoredFile(address=file.address, revision=file.revision, data=b64encode(data).decode("ascii"))
            for file, data in found
        ])

    def read_plan(
        self, project_id: str, *, revision: str | None, source_runs: Iterable[RunKey] | None = (),
        declaration: str | None = None, steps: Collection[StepAt] | None = None,
    ) -> SettledProjectPlan:
        """Compile the acknowledged folder snapshot and resolve its Store subjects.

        With ``steps``, wait only for those steps and the steps they read; the plan may hold others.
        """
        location = self.locations.named(project_id)
        text = self._read_authored_snapshot(location, revision=revision, declaration=declaration)
        return self._compile(location, text, source_runs, steps=steps)

    def read_variant_plan(
        self, project_id: str, *, revision: str | None, variant: str, source_runs: Iterable[RunKey] | None = (),
    ) -> SettledProjectPlan:
        """The plan once every step of ``variant`` is compiled, for a reader of what all of them read, such as a
        document's users."""
        order = self.plan_progress(project_id, revision=revision).order
        return self.read_plan(
            project_id, revision=revision, source_runs=source_runs, steps={at for at in order if at[0] == variant},
        )

    def step_addresses(
        self, project_id: str, *, revision: str | None, names: Collection[str] | None = None,
    ) -> frozenset[StepAt]:
        """Each variant's step of each of ``names``, or every step: what a read of those steps waits for, known before
        any step compiles."""
        order = self.plan_progress(project_id, revision=revision).order
        return frozenset(order if names is None else (at for at in order if at[1] in names))

    def candidate(
        self, settled: SettledProjectPlan, project: Project,
        read: Callable[[Collection[StepAt]], SettledProjectPlan] | None = None,
    ) -> Candidate:
        """The plan ``project``, an edit of ``settled``'s revision that is not written, would have. Its compile
        reuses the revision's compiler work for what the edit leaves unchanged, and compiles a step when asked.
        ``read`` reads the revision's plan of some steps holding every definition; by default, from the folder."""
        compiler = open_compiler(
            project, settled.readers, self.registries, self.plan_memo(settled.project_id).work(self.registries),
        )
        return Candidate(read or (lambda steps: self.read_plan(
            settled.project_id, revision=settled.revision, source_runs=None, steps=steps,
        )), settled, compiler)

    def sourced_plan(self, settled: SettledProjectPlan, steps: Collection[StepAt]) -> ProjectPlan:
        """``settled``'s plan of ``steps`` and the steps they read, compiled anew with the authored source of each
        value."""
        return compile_project(
            settled.authored, self.registries, readers=settled.readers, capture_sources=True, steps=steps,
        )

    def plan_progress(self, project_id: str, *, revision: str | None) -> PlanProgress:
        """At once: the revision's plan before any step, and its steps in compile order. Starts its compile."""
        location = self.locations.named(project_id)
        text = self._read_authored_snapshot(location, revision=revision, declaration=None)
        return saved_plan_progress(
            text, self.registries, project_id=location.project_id, store=text.store_path,
            readers=self._base_readers(location, text), memo=self.plan_memo(location.project_id),
            packages=self.packages,
        )

    def read_authored_snapshot(
        self, project_id: str, *, revision: str | None, declaration: str | None = None, exact: bool = False,
    ) -> TextProject:
        """Freeze the authored files under the project folder's read lock: as the file source last told of them, or,
        ``exact``, as they are now, for a decision that starts work."""
        return self._read_authored_snapshot(
            self.locations.named(project_id), revision=revision, declaration=declaration, exact=exact,
        )

    def opened_with_store(self, project_id: str, store: Path) -> Path | None:
        """The folder of ``project_id``, if this process has opened it and the Store it names now is ``store``."""
        if (location := self.locations.opened(project_id)) is None:
            return None
        try:
            text = self._read_authored_snapshot(location, revision=None, declaration=None)
        except (OSError, ValueError, Refused):
            return None
        return text.root if text.store_path == store else None

    def _read_authored_snapshot(
        self, location: ProjectFolderLocation, *, revision: str | None, declaration: str | None, exact: bool = False,
    ) -> TextProject:
        with _folder_lock(location, write=False, declaration=declaration, tell=self._wrote):
            text = self._load(location, declaration=declaration, exact=exact)
        if revision is not None:
            check_revision("project", revision, text.revision)
        return text

    def _compile(
        self, location: ProjectFolderLocation, text: TextProject, source_runs: Iterable[RunKey] | None = (),
        *, steps: Collection[StepAt] | None = None, publish_models: bool = True,
    ) -> SettledProjectPlan:
        project_id = location.project_id
        return compile_saved_project(
            text, self.registries, project_id=project_id, store=text.store_path,
            readers=self._base_readers(location, text), source_runs=source_runs, memo=self.plan_memo(project_id),
            steps=steps, packages=self.packages, publish_models=publish_models,
        )

    def captured_plan(self, project_id: str) -> CapturedPlan:
        """The saved plan of every step with the source of each value, for a review file. No compile is shared: one
        that captures sources reuses no earlier work. Nothing is written to the Store."""
        location = self.locations.named(project_id)
        text = self._read_authored_snapshot(location, revision=None, declaration=None)
        readers = self._base_readers(location, text)
        externals: dict[str, bytes] = {}

        def recorded(read: Callable[[str], bytes | None] | None) -> Callable[[str], bytes | None] | None:
            if read is None:
                return None

            def reading(name: str) -> bytes | None:
                if (data := read(name)) is not None:
                    externals[name] = data
                return data

            return reading

        files = readers.files
        assert isinstance(files, ProjectFiles)
        settle = _settling(
            text, self.registries, project_id=location.project_id, store=text.store_path, files=files,
            readers=replace(
                readers, external=recorded(readers.external), figure_external=recorded(readers.figure_external),
            ),
            publish_models=False,
        )
        plan = compile_project(
            text.project, self.registries, readers=settle.readers, capture_sources=True,
            packages=package_problems(self.packages, text.root),
        )
        return CapturedPlan(settle(plan), text, externals)

    def _base_readers(self, location: ProjectFolderLocation, text: TextProject) -> BaseReaders:
        files = ProjectFiles(text.root, text.store_path, authority=self.root)
        return BaseReaders(
            figure_external=TextProjectExternalInputs(text, authority=self.root).read, stored_regions=self.regions,
            files=files,
        )

    def revision_plan(self, project_id: str, revision: str) -> RevisionPlan:
        return RevisionPlan(self, project_id, revision)

    def admission_plan(
        self, project_id: str, edit: PlanEdit | None = None, *, steps: Collection[StepAt] | None = None,
    ) -> SettledProjectPlan:
        """The saved plan an admission decides from, compiled with no lock held; with ``edit``, the edited project's
        plan of its steps; with ``steps``, the plan waits for those steps and the steps they read. The admission
        submits only inside `holding_revision` of its revision."""
        location = self.locations.named(project_id)
        text = self._read_authored_snapshot(location, revision=None, declaration=None, exact=True)
        return self._compile(location, text, steps=steps) if edit is None else self._compile_edited(location, text, edit)

    @contextmanager
    def holding_revision(self, project_id: str, revision: str) -> Iterator[bool]:
        """Whether ``revision`` is still the saved one; no save lands until the block exits, and readers do not
        wait for it."""
        with self._locked_folder(project_id, write=False) as folder:
            yield self._load(folder.location, exact=True).revision == revision

    def edited_plan(self, project_id: str, edit: PlanEdit, *, revision: str | None = None) -> SettledProjectPlan:
        """The plan of the saved project with ``edit``, which is not written: of its steps and the steps they read."""
        location = self.locations.named(project_id)
        text = self._read_authored_snapshot(location, revision=revision, declaration=None)
        return self._compile_edited(location, text, edit)

    def _compile_edited(self, location: ProjectFolderLocation, text: TextProject, edit: PlanEdit) -> SettledProjectPlan:
        saved = self._compile(location, text, steps=edit.steps)
        plan = compile_project(
            edit.apply(text.project, saved.plan), self.registries, readers=saved.readers,
            previous=self.plan_memo(location.project_id).work(self.registries), steps=edit.steps,
            packages=package_problems(self.packages, text.root),
        )
        return replace(saved, plan=plan)

    def project_examples(self) -> Mapping[str, ShippedExample]:
        return self._load_examples()

    def new(self, name: str, *, example: str | None = None) -> StudioProjectDocument:
        if re.fullmatch(r"untitled-[0-9a-f]+", name, re.IGNORECASE):
            raise ProjectFolderInvalid("Choose a name for the project.")
        configuration = ProjectConfiguration(project=name, store="results")
        project = Project()
        if example is not None:
            shipped = self.project_examples().get(example)
            if shipped is None:
                raise Refused(ProjectMissing(project=example))
            project = shipped.project
        self.root.mkdir(parents=True, exist_ok=True)
        destination = self.root / name
        try:
            write_new_project_folder(
                destination, project, configuration, PresentationDocument(), registries=self.regions,
            )
        except FileExistsError as error:
            raise Refused(AuthoredFileExists(file=name)) from error
        except OSError as error:
            raise ProjectFolderInvalid(str(error)) from error
        return self._open_folder(ProjectFolderLocation.selected(destination))

    def delete(self, project_id: str) -> None:
        if not CANONICAL_PROJECT_ID.fullmatch(project_id):
            raise Refused(ProjectMissing(project=project_id))
        location = self.locations.named(project_id)
        if location.path.parent != self.root:
            raise Refused(ProjectMissing(project=project_id))
        with _folder_lock(location, verify_project=True, detach=partial(_delete_project_folder, location)) as folder:
            self._load(folder.location, exact=True)
        self.locations.forget(project_id)
        with self._texts_lock:
            self._authored_files.discard(location.path)
        with self._states_lock:
            state = self._states.pop(location.path, None)
            for family in _FOLLOWED_FOLDERS:
                self._followed.pop(str(location.path / family) if family else str(location.path), None)
        if state is not None:
            state.source.close()

    def rename(self, project_id: str, body: StudioProjectRename) -> StudioProjectMembers:
        """Rename the project's declaration and return the members of the files that changed, with the project's new
        name."""
        with self._locked_folder(project_id) as folder:
            text, found = self._exact(folder)
            check_revision("project", body.revision, text.revision)
            if body.name != text.configuration.project:
                try:
                    destination = project_declaration_name(body.name)
                    check_revision("project", text.revision, self._load(folder.location, exact=True).revision)
                    folder.check()
                    rename_no_replace(
                        text.declaration, destination, source_dir_fd=folder.descriptor,
                        destination_dir_fd=folder.descriptor, error_factory=ProjectFolderInvalid,
                        context="Rename project declaration",
                    )
                except FileExistsError as error:
                    raise Refused(AuthoredFileExists(file=str(destination))) from error
                os.fsync(folder.descriptor)
                folder.check()
                folder.wrote([str(folder.path / text.declaration), str(folder.path / destination)])
            return self._saved(folder, found)

    def create_files(self, project_id: str, body: StudioProjectCreateFiles) -> StudioProjectMembers:
        with self._locked_folder(project_id) as folder:
            text, found = self._exact(folder)
            check_revision("project", body.revision, text.revision)
            self._create_files(folder, text, body.files)
            return self._saved(folder, found)

    def _create_files(
        self, folder: _LockedProjectFolder, text: TextProject, files: Sequence[NamedFileCreation],
        *, before_create: Callable[[], None] | None = None,
    ) -> None:
        root = folder.path
        documents = dict(text.project.documents)
        steps = dict(text.project.steps)
        additions = {}
        for file in files:
            address = AuthoredFileAddress(kind=file.kind, id=file.id)
            relative = _relative_file(address)
            if relative in text.files or relative in additions:
                raise Refused(AuthoredFileExists(file=relative))
            additions[relative] = address
            if isinstance(file, CreateNamedDocument):
                documents[file.id] = file.document
            else:
                steps[file.id] = file.step
        for file in files:
            if isinstance(file, CreateNamedDocument) and isinstance(file.document, BasedDocument):
                composed = compose_document(documents.get, file.id, regions=self.regions)
                if (
                    isinstance(composed, ProjectDiagnostic) and composed.code is ResolutionCode.INVALID_DELTA
                    and composed.document == file.id
                ):
                    raise ProjectFolderInvalid(f"{composed.document_path}: {composed.detail}")
        project = Project(documents=documents, steps=steps, sweep=text.project.sweep)
        try:
            encoded = dump_text_project(project, text.configuration, registries=self.regions, only=additions)
        except ValueError as error:
            raise ProjectFolderInvalid(diagnostic_detail(error)) from error
        _check_file_spellings(root, text.files.keys() | encoded.keys())

        def guard() -> None:
            check_revision("project", text.revision, self._load(folder.location, exact=True).revision)

        if before_create is not None:
            before_create()
        _publish_patch(folder, [
            _PendingFile(address=address, before=None, data=encoded[relative].decode())
            for relative, address in additions.items()
        ], guard)

    def publish_loaded_model(
        self, project_id: str, *, revision: str, name: str, model: LoadedModelDocument,
        staging: ImmutableArtifactBlobProvider, raw_archive: bytes, label: str | None = None,
    ) -> StudioProjectMembers:
        """Commit one checked Load after its exact project assets and Store root are durable."""
        with self._locked_folder(project_id) as folder:
            text, found = self._exact(folder)
            check_revision("project", revision, text.revision)
            existing = name in text.project.documents
            if existing:
                document = compose_document(text.project.documents.get, name, regions=self.regions)
                if isinstance(document, ProjectDiagnostic) or document.schema_id != LOADED_MODEL_SCHEMA_ID:
                    raise Refused(AuthoredFileExists(file=f"documents/{name}.json"))
                saved = LoadedModelDocument.model_validate(document.payload)
                if saved.lower() != model.lower() or saved.model != model.model:
                    raise Refused(AuthoredFileExists(file=f"documents/{name}.json"))
                model = saved
            archive = model.archive_path(name)
            source = model.lower()

            def check() -> None:
                folder.check()
                check_revision("project", revision, self._load(folder.location, exact=True).revision)

            def publish() -> None:
                try:
                    write_model_assets(
                        folder.path, folder.location.inode, archive, raw_archive, source,
                        staging.get_object(source.model), check=check,
                    )
                    publish_project_model(text.store_path, staging, source)
                except FileExistsError as error:
                    raise Refused(AuthoredFileExists(file=str(error.args[0]))) from error
                except (ModelAssetError, ArtifactBlobCustodyError) as error:
                    raise ProjectFolderInvalid(str(error)) from error

            if existing:
                publish()
                check()
            else:
                self._create_files(folder, text, [CreateNamedDocument(kind="document", id=name, document=RootDocument(
                    schema=LOADED_MODEL_SCHEMA_ID, payload=model.model_dump(mode="json"),
                    label=label or new_document_name(text.project.documents, LOADED_MODEL_SCHEMA_ID).label,
                ))], before_create=publish)
            return self._saved(folder, found)

    def patch(self, project_id: str, body: StudioProjectPatch | StudioProjectPatchBatch) -> StudioProjectMembers:
        """Save ``body`` and return the members of the files the save changed, and of the documents based on them,
        with the cursor of the change in the backend's journal."""
        return self._patch(project_id, body, model_operation=False)

    def replay(self, project_id: str, body: StudioProjectReplay) -> StudioProjectMembers:
        """Apply a window's guarded replay against one acknowledged folder snapshot. Only the files it changes are
        read and validated again; the others are as the folder's state holds them."""
        with self._locked_folder(project_id) as folder, self._state(folder.location).lock:
            root = folder.path
            state = self._state(folder.location)
            text, found = self._exact(folder)
            check_revision("project", body.revision, text.revision)
            proposed = dict(text.files)
            pending = []
            seen = set()
            try:
                for file in body.files:
                    declaration = isinstance(file.address, ReplayDeclarationAddress)
                    relative = text.declaration if declaration else _relative_file(file.address)
                    if relative in seen:
                        raise ProjectFolderInvalid(f"{relative} is addressed twice")
                    seen.add(relative)
                    if text.file_revisions.get(relative) != file.before:
                        raise revision_changed("project", text.revision)
                    if file.after is None:
                        if declaration:
                            raise ProjectFolderInvalid("The project declaration is required")
                        data = None
                        proposed.pop(relative, None)
                    else:
                        data = b64decode(file.after, validate=True)
                        if declaration:
                            data = replay_text_project_declaration(text.manifest, data, declaration=relative)
                        proposed[relative] = data
                    if data != text.files.get(relative):
                        pending.append(_PendingFile(
                            address=AuthoredFileAddress(kind="declaration", id=text.configuration.project)
                            if declaration else file.address.model_dump(), before=file.before,
                            data=b64encode(data).decode("ascii") if data is not None else None,
                            encoding="base64",
                        ))
                presentation_data, presentation_revision = _read_presentation(root)
                if body.presentation is not None:
                    check_revision("presentation", body.presentation.before, presentation_revision)
                    data = _encode_presentation(body.presentation.after)
                    if data != presentation_data:
                        pending.append(_PendingFile(
                            address=PRESENTATION_ADDRESS,
                            before=sha256_bytes(presentation_data) if presentation_data is not None else None,
                            data=data.decode(),
                        ))
                if pending:
                    _check_file_spellings(root, proposed)
                    members: dict[str, TextProjectMember] = {}
                    digests = {}
                    for name, data in proposed.items():
                        if data == text.files.get(name):
                            member = state.files[name].member
                            assert not isinstance(member, ProjectReadError) and member is not None
                            members[name], digests[name] = member, text.file_revisions[name]
                        else:
                            members[name], digests[name] = parse_text_project_member(root, name, data), sha256_bytes(data)
                            state.parsed[name] = digests[name], members[name]
                    validated = text_project_of(root, proposed, members, digests)
                    if body.presentation is not None:
                        _validate_model_presentation(body.presentation.after, validated.project)
                    authored_declaration_revision(validated.manifest)
            except (ValueError, RecursionError) as error:
                if isinstance(error, ProjectFolderInvalid):
                    raise
                raise ProjectFolderInvalid(diagnostic_detail(error)) from error

            def guard() -> None:
                check_revision("project", text.revision, self._load(folder.location, exact=True).revision)
                if body.presentation is not None:
                    check_revision("presentation", presentation_revision, _read_presentation(root)[1])

            try:
                _publish_patch(folder, pending, guard)
                return self._saved(folder, found)
            finally:
                state.parsed.clear()

    def member_name(self, project_id: str, body: StudioMemberNameRequest) -> StudioMemberName:
        """Allocate an authored name against the same revision as its eventual write."""
        project = self.read_authored_snapshot(project_id, revision=body.revision).project
        member = body.member
        if isinstance(member, StudioNewDocumentName):
            return new_document_name(project.documents, member.schema_id, member.label)
        if isinstance(member, StudioNewStepName):
            return new_step_name(project.steps, member.step)
        if member.document not in project.documents:
            raise Refused(AuthoredFileMissing(file=f"documents/{member.document}.json"))
        entry = compose_document(project.documents.get, member.document, regions=self.regions)
        if isinstance(entry, ProjectDiagnostic):
            raise ProjectFolderInvalid(entry.detail)
        if entry.schema_id != ANALYSIS_SCHEMA or not isinstance(entry.payload, dict):
            raise ProjectFolderInvalid("Choose an Analysis document.")
        keys = {"states", *entry.payload.get("inputs", {})}
        labels = set()
        for name, document in project.documents.items():
            if document.schema_id != ANALYSIS_SCHEMA:
                continue
            composed = compose_document(project.documents.get, name, regions=self.regions)
            if isinstance(composed, ProjectDiagnostic):
                continue
            elements = analysis_elements(composed.payload)
            keys.update(elements)
            labels.update(element["label"] for element in elements.values()
                          if isinstance(element, dict) and isinstance(element.get("label"), str))
        fallback = "operation" if member.family == "operations" else "figure"
        return allocate_member_name(member.label, labels, keys.__contains__, fallback)

    def member_command(self, project_id: str, body: StudioMemberCommand) -> StudioMemberCommandResult:
        """Label a member, change its key, duplicate or detach it, or split or merge
        Analyze cards, in one write.

        A key change, a split and a merge rewrite the references and presentation they move. The saved result
        carries any remaining authored Problems.
        """
        command = body.command
        with self._locked_folder(project_id) as folder:
            root = folder.path
            text, found = self._exact(folder)
            check_revision("project", body.revision, text.revision)
            presentation_data, presentation_revision = _read_presentation(root)
            check_revision("presentation", body.presentation_revision, presentation_revision)
            member = command.member
            source = text.project.model_dump(mode="json", by_alias=True, exclude_unset=True)
            shown_before = _decode_presentation(presentation_data).model_dump(mode="json", exclude_unset=True)
            shown = dict(shown_before)

            def composed(name: str) -> dict:
                """The document ``name`` as a root document holding its composed payload, under its own label."""
                document = compose_document(text.project.documents.get, name, regions=self.regions)
                if isinstance(document, ProjectDiagnostic):
                    raise ProjectFolderInvalid(f"{member_name(text.project.documents, name)} cannot be composed: {document.detail}")
                return document.model_dump(mode="json", by_alias=True)

            def element_keys() -> set[str]:
                return {
                    key for name, document in text.project.documents.items() if document.schema_id == ANALYSIS_SCHEMA
                    if isinstance(entry := compose_document(text.project.documents.get, name, regions=self.regions), RootDocument)
                    for key in payload_elements(entry.payload)
                }

            if command.kind in ("split", "merge"):
                for card in (member, *(command.others if command.kind == "merge" else ())):
                    if card not in text.project.steps:
                        raise Refused(AuthoredFileMissing(file=f"steps/{card}.json"))
            elif command.kind == "rename" and command.family == "elements":
                document = command.document
                assert document is not None
                if document not in text.project.documents:
                    raise Refused(AuthoredFileMissing(file=f"documents/{document}.json"))
                if member not in payload_elements(composed(document)["payload"]):
                    raise Refused(AuthoredFileMissing(file=f"documents/{document}.json#{member}"))
            elif command.kind == "detach" or command.family == "documents":
                if member not in text.project.documents:
                    raise Refused(AuthoredFileMissing(file=f"documents/{member}.json"))
            elif member not in text.project.steps:
                raise Refused(AuthoredFileMissing(file=f"steps/{member}.json"))

            if command.kind == "split":
                card = new_step_name(text.project.steps, "analyze", text.project.steps[member].label)
                name = card.id
                original = source["steps"][member]["base"].get("document")
                document = new_document_name(
                    text.project.documents, ANALYSIS_SCHEMA,
                    text.project.documents[original].label if original in text.project.documents else None, copy=True,
                )
                try:
                    source = preserve_dangling_member(source, "steps", name, self.regions)
                    source = preserve_dangling_member(source, "documents", document.id, self.regions)
                    project, shown = split_card(source, shown, member, set(command.elements), document, card, self.regions)
                except ValueError as error:
                    raise ProjectFolderInvalid(diagnostic_detail(error)) from error
            elif command.kind == "merge":
                name = member
                try:
                    project, shown = merge_cards(source, shown, member, command.others, self.regions)
                except ValueError as error:
                    raise ProjectFolderInvalid(diagnostic_detail(error)) from error
            elif command.kind == "detach":
                name = member
                if not isinstance(text.project.documents[member], BasedDocument):
                    raise ProjectFolderInvalid(f"{member_name(text.project.documents, member)} has no base.")
                project = {**source, "documents": {**source["documents"], member: composed(member)}}
            elif command.kind == "rename":
                name = member
                project = label_member(
                    source, command.family, member, command.label, regions=self.regions, document=command.document,
                )
            else:
                family = command.family
                members = getattr(text.project, family)
                copy_label = None
                if family == "documents":
                    name, copy_label = duplicate_document_name(text.project.documents, member, command.name)
                else:
                    step = text.project.steps[member]
                    copy = new_step_name(text.project.steps, step.kind, step.label)
                    name, copy_label = command.name or copy.id, copy.label
                if name in members:
                    raise Refused(AuthoredFileExists(file=f"{family}/{name}.json"))
                source = preserve_dangling_member(source, family, name, self.regions)
                if family == "steps":
                    assert copy_label is not None
                    project, shown = duplicate_step(source, shown, member, name, copy_label)
                else:
                    copy = composed(member)
                    copy["label"] = copy_label
                    if copy["schema"] == ANALYSIS_SCHEMA:
                        copy["payload"] = fresh_element_keys(copy["payload"], element_keys())
                    elif copy["schema"] == LOADED_MODEL_SCHEMA_ID:
                        loaded = LoadedModelDocument.model_validate(copy["payload"])
                        copy["payload"]["archive"] = loaded.archive_path(member)
                    project = {**source, "documents": {**source["documents"], name: copy}}
                    if member in shown.get("documents", {}):
                        shown["documents"] = {**shown["documents"], name: shown["documents"][member]}
            try:
                validated = Project.model_validate(project)
                presentation = PresentationDocument.model_validate(shown)
                _validate_model_presentation(presentation, validated)
                changes = text_project_changes(
                    text, validated, registries=self.regions,
                    only=changed_project_files(text.project, validated, text.configuration, registries=self.regions),
                )
            except ValueError as error:
                raise ProjectFolderInvalid(diagnostic_detail(error)) from error
            pending = []
            for relative, data in sorted(changes.items()):
                path = Path(relative)
                pending.append(_PendingFile(
                    address=AuthoredFileAddress(kind="declaration", id=text.configuration.project)
                    if relative == text.declaration
                    else AuthoredFileAddress(kind=_KINDS[path.parent.name], id=path.stem),
                    before=text.file_revisions.get(relative),
                    data=b64encode(data).decode("ascii") if data is not None else None,
                    encoding="base64",
                ))
            if shown != shown_before:
                pending.append(_PendingFile(
                    address=PRESENTATION_ADDRESS,
                    before=sha256_bytes(presentation_data) if presentation_data is not None else None,
                    data=_encode_presentation(presentation).decode(),
                ))
            removed = {name for name, data in changes.items() if data is None}
            _check_file_spellings(root, (text.files.keys() | changes.keys()) - removed)

            def guard() -> None:
                check_revision("project", text.revision, self._load(folder.location, exact=True).revision)
                check_revision("presentation", presentation_revision, _read_presentation(root)[1])

            _publish_patch(folder, pending, guard)
            members = self._saved(folder, found)
            saved = self._held(self._state(folder.location))
            problems = [
                diagnostic_refusal(item, declaration=saved.declaration)
                for item in self._compile(folder.location, saved).plan.diagnostics
            ] if command.kind != "rename" else []
            return StudioMemberCommandResult(member=name, members=members, problems=problems)

    def apply_model_command(
        self, project_id: str, body: ModelEditRequest, store: ModelStore,
        source: dict[str, JsonValue] | None = None,
    ) -> AppliedModelEdit | ModelEditAsked:
        """Apply a named Model operation to the shown document's composed content, or to ``source``, the selected runs'
        copy of it, and commit what ``store`` makes of it with the layout, in one write.

        A document the edit creates gets the layout of its base, the edited layout when its base is the shown one.
        """
        from feedbax.contracts.model_edit import ModelEditAsked, ModelEditProblem, ModelEditState, ModelProjectionRequest, SetField
        from feedbax.compiler.model_document import inspect_model_signals
        from feedbax.compiler.model_edit import ModelEditDraft, apply_model_edit
        from feedbax.compiler.model_ports import ModelRegistryPorts
        from feedbax.compiler.model_signals import intervention_operand_defaults
        from feedbax.compiler.model_templates import instantiate_model_template
        from feedbax.project_model_selection import selected_task_signal

        snapshot = self.read(project_id, revision=body.revision)
        components = self.registries.components
        check_revision("presentation", body.presentation_revision, snapshot.presentation_revision)
        if isinstance(operation := body.command.operation, SetField):
            try:
                check_authored_array_budget(
                    operation.value, path=("payload", *operation.address.stored_path()),
                    source=f"documents/{body.document}.json",
                )
            except AuthoredArrayBudgetError as error:
                raise model_edit_refused(body.document, ModelEditProblem(address=operation.address, detail=str(error))) from error
        shown = payload, layout = model_edit_source(snapshot, body.document, self.regions)
        if source is not None:
            payload = source
        state = ModelEditState.model_validate({
            "document": StoredModelDocument.model_validate(payload).lower(components), **layout,
        })
        authority = ModelRegistryPorts(components)

        def reference() -> ModelEditState | None:
            if source is not None:
                restored = shown
            elif isinstance(entry := snapshot.project.documents[body.document], BasedDocument):
                restored = model_edit_source(snapshot, entry.base.document, self.regions)
            else:
                return None
            return ModelEditState.model_validate({
                "document": StoredModelDocument.model_validate(restored[0]).lower(components), **restored[1],
            })

        def attachment_defaults(owner: ModelAddress, operation: str):
            from feedbax.application.task_signals import matched_task_inputs
            from feedbax.contracts.jobs import StudioSavedTrainKey
            from feedbax.contracts.task_document import TaskDocument
            from feedbax.project_model_selection import selected_model_and_task

            supplied, task = {}, None
            model = state.document
            if operation.lower() == "add" and body.rows and body.step is not None:
                variant = self.read_plan(project_id, revision=body.revision, steps=()).plan.variants[0]
                run = StudioSavedTrainKey(variant=variant, step=body.step, row=body.rows[0])
                selection = ModelProjectionRequest(revision=body.revision, document=body.document, run=run)
                if selected := selected_model_and_task(self, project_id, selection):
                    _, signals, _, bindings, task = selected
                    supplied = {port.name: signal.type for port, signal in matched_task_inputs(model, signals, bindings)}
            table = inspect_model_signals(model, components, supplied, task=task if isinstance(task, TaskDocument) else None)
            return intervention_operand_defaults(model, table, owner, operation)

        result = apply_model_edit(
            state, body.command, ports=authority.port, component_problem=authority.placement_problem,
            next_input=authority.next_input, functions=self.registries.expression_functions, reference=reference, components=components,
            attachment_defaults=attachment_defaults,
            instantiate_template=lambda name: instantiate_model_template(name, components, state.document.step_seconds),
            task_signal=lambda command: selected_task_signal(self, project_id, ModelProjectionRequest(
                revision=body.revision, run=command.run, document=body.document,
            ), command.signal),
        )
        if isinstance(result, ModelEditProblem):
            raise model_edit_refused(body.document, result)
        problems = result.problems
        if result.state.document != state.document:
            found = (*problems, *inspect_model_signals(result.state.document, components).problems)
            problems = tuple({(item.address.to_text(), item.reason): item for item in found}.values())
        if body.store_choice is not None and result.state.document == state.document and not body.files:
            raise revision_changed("project", body.revision)
        if any(file.address.kind != "step" for file in body.files):
            raise ProjectFolderInvalid("A Model edit writes step files alongside its command.")
        change = None
        members: StudioProjectMembers | None = None
        sweep_problems = []
        created: tuple[str, ...] = ()
        if result.state != state or body.files:
            next_payload = (authored_model_payload(result.state.document, components)
                            if result.state.document != state.document else payload)
            next_layout = layout.copy()
            updated_layout = result.state.model_dump(mode="json", include=set(_MODEL_LAYOUT_FIELDS))
            for key in _MODEL_LAYOUT_FIELDS:
                if getattr(result.state, key) == getattr(state, key):
                    continue
                if updated_layout[key]:
                    next_layout[key] = updated_layout[key]
                else:
                    next_layout.pop(key, None)
            stored = store(snapshot.project, body, payload, next_payload) if next_payload is not payload or body.files \
                else StoredEdit([])
            if isinstance(stored, ModelEditAsked):
                return stored
            assert snapshot.presentation is not None
            layouts: dict[str, dict[str, JsonValue]] = {}
            narrowed = False
            for document in stored.created:
                base = document.document.base.document if isinstance(document.document, BasedDocument) else None
                if base == body.document:
                    narrowed = True
                    layouts[document.id] = next_layout
                elif base is not None and (entry := snapshot.presentation.documents.get(base)) is not None:
                    layouts[document.id] = _runtime_model_layout(entry)
            if not narrowed:
                layouts[body.document] = next_layout
            shown_file = AuthoredFileAddress(kind="document", id=body.document)
            files = list(stored.files)
            if (next_payload is not payload and not isinstance(body.command.operation, SetField)
                    and any(file.address == shown_file for file in files)):
                step_files = [file for file in files if file.address.kind == "step"]
                candidate = preview_authored_files(snapshot.project, step_files)
                before_draft = ModelEditDraft(state, authority.port)
                after_draft = ModelEditDraft(result.state, authority.port)
                moved, sweep_problems = _model_sweep_changes(
                    candidate, body.document, before_draft, after_draft, result.relocations,
                    before_payload=payload, after_payload=next_payload, functions=self.registries.expression_functions,
                    # Any step can read the Model document.
                    read_plan=lambda: self.read_plan(
                        project_id, revision=body.revision,
                        steps=self.step_addresses(project_id, revision=body.revision),
                    ).plan,
                )
                files = merged_files([*files, *moved])
            alone = not stored.created and all(file.address == shown_file for file in files)
            created = tuple(document.id for document in stored.created)
            if patches := _layout_patches(snapshot.presentation, layouts):
                files.append(StudioProjectFilePatch(address=PRESENTATION_ADDRESS, patches=patches))
            if files or stored.created:
                members = self._patch(snapshot.project_id, StudioProjectPatchBatch(
                    revision=snapshot.revision, presentation_revision=snapshot.presentation_revision,
                    files=files, created=list(stored.created),
                ), model_operation=True)
            else:
                members = self._current_members(snapshot.project_id, snapshot.revision)
            if alone:
                change = ModelEditChange(snapshot, (payload, layout), model_edit_source(
                    self._content(snapshot.project_id, members.revision), body.document, self.regions,
                ))
        if members is None:
            members = self._current_members(snapshot.project_id, snapshot.revision)
        return AppliedModelEdit(members, result.changed, result.clipboard, change, created, problems, tuple(sweep_problems))

    def _write_model_change(
        self, snapshot: StudioProjectSnapshot, document: ProjectName,
        payload: dict[str, JsonValue], layout: dict[str, JsonValue],
        *, had_entry: bool = True, had_documents: bool = True,
    ) -> StudioProjectMembers:
        """Give ``document`` the composed content ``payload`` and the Model ``layout``."""
        assert snapshot.presentation is not None
        entry = snapshot.project.documents[document]
        base = None
        if isinstance(entry, BasedDocument):
            base, _ = model_edit_source(snapshot, entry.base.document, self.regions)
        files = [file] if (file := document_file(document, entry, payload, base, regions=self.regions)) is not None else []
        if patches := _layout_patches(
            snapshot.presentation, {document: layout}, had_entry=had_entry, had_documents=had_documents,
        ):
            files.append(StudioProjectFilePatch(address=PRESENTATION_ADDRESS, patches=patches))
        if not files:
            return self._current_members(snapshot.project_id, snapshot.revision)
        return self._patch(snapshot.project_id, StudioProjectPatchBatch(
            revision=snapshot.revision, presentation_revision=snapshot.presentation_revision, files=files,
        ), model_operation=True)

    def _patch(
        self, project_id: str, body: StudioProjectPatch | StudioProjectPatchBatch, *, model_operation: bool,
    ) -> StudioProjectMembers:
        """Apply ``body``'s file patches, after creating the ``created`` documents, in one write."""
        with self._locked_folder(project_id) as folder, self._state(folder.location).lock:
            state = self._state(folder.location)
            found = self._advance(state, None)
            text = self._held(state)
            check_revision("project", body.revision, text.revision)
            files, created = (body.files, body.created) if isinstance(body, StudioProjectPatchBatch) else ([body], [])
            project = text.project
            documents: dict[str, JsonValue] = {}
            steps: dict[str, JsonValue] = {}
            rows: dict[str, JsonValue] = {}
            sweep: dict[str, JsonValue] | None = None
            configuration = text.configuration.model_dump(mode="json")
            addresses = {}
            declaration_settings = False
            made = set()
            for document in created:
                address = AuthoredFileAddress(kind="document", id=document.id)
                relative = _relative_file(address)
                if document.id in project.documents or document.id in documents or relative in text.files:
                    raise Refused(AuthoredFileExists(file=relative))
                documents[document.id] = document.document.model_dump(mode="json", by_alias=True, exclude_unset=True)
                addresses[relative] = address
                made.add(relative)
            presentation_data = None
            edits_presentation = any(file.address == PRESENTATION_ADDRESS for file in files)
            if edits_presentation:
                if body.presentation_revision is None:
                    raise ProjectFolderInvalid("A presentation edit requires its revision")
                presentation_data, current = _read_presentation(folder.path)
                check_revision("presentation", body.presentation_revision, current)

            def dumped(held: dict[str, JsonValue], members: Mapping[str, StrictModel], name: str) -> dict:
                """The member ``name`` as a payload to edit, dumped once and held in ``held``."""
                if name not in held:
                    held[name] = members[name].model_dump(mode="json", by_alias=True, exclude_unset=True)
                return held[name]  # type: ignore[return-value]

            try:
                presentation = (
                    _decode_presentation(presentation_data).model_dump(mode="json", exclude_unset=True)
                    if edits_presentation else None
                )
                for file in files:
                    relative = text.declaration if file.address == DECLARATION_ADDRESS else _relative_file(file.address)
                    if relative in addresses and relative not in made:
                        raise ProjectFolderInvalid(f"{relative} is addressed twice")
                    addresses[relative] = file.address
                    if relative == STUDIO_PRESENTATION_FILENAME:
                        assert presentation is not None
                        entry = presentation
                    elif relative == text.declaration:
                        if model_operation:
                            if any(not patch.path.startswith("/sweep/") for patch in file.patches):
                                raise ProjectFolderInvalid("A Model edit only rewrites declaration sweep targets.")
                            if sweep is None:
                                sweep = {"sweep": project.sweep.model_dump(mode="json", by_alias=True, exclude_unset=True)
                                         if project.sweep is not None else None}
                            entry = sweep
                        else:
                            declaration_settings = True
                            entry = configuration
                    else:
                        if relative not in text.files and relative not in made:
                            raise Refused(AuthoredFileMissing(file=relative))
                        family = _FAMILIES[file.address.kind]
                        if family == "documents":
                            entry = dumped(documents, project.documents, file.address.id)
                        elif family == "steps":
                            entry = dumped(steps, project.steps, file.address.id)
                        else:
                            assert project.sweep is not None
                            entry = dumped(rows, project.sweep.rows, file.address.id)  # type: ignore[arg-type]
                    _apply_file_edits(entry, file, model_operation=model_operation)
                edited_sweep = Sweep.model_validate(sweep["sweep"]) if sweep is not None and sweep["sweep"] is not None \
                    else None if sweep is not None else project.sweep
                if rows:
                    assert edited_sweep is not None
                    edited_sweep = edited_sweep.model_copy(update={"rows": {
                        **edited_sweep.rows, **{name: Row.model_validate(row) for name, row in rows.items()},
                    }})
                edited = Project(
                    documents={**project.documents, **{name: DOCUMENT.validate_python(document) for name, document in documents.items()}},
                    steps={**project.steps, **{name: Step.model_validate(step) for name, step in steps.items()}},
                    sweep=edited_sweep,
                )
                changes = text_project_changes(text, edited, registries=self.regions, only=addresses)
                if declaration_settings:
                    settings = ProjectConfiguration.model_validate(configuration).settings
                    before = text_project_settings_edit(
                        text.manifest, text.configuration.settings, declaration=text.declaration,
                    )
                    after = text_project_settings_edit(text.manifest, settings, declaration=text.declaration)
                    if before != after:
                        changes[text.declaration] = after
                if presentation is not None:
                    before = _encode_presentation(_decode_presentation(presentation_data))
                    shown = PresentationDocument.model_validate(presentation)
                    _validate_model_presentation(shown, edited)
                    after = _encode_presentation(shown)
                    if before != after:
                        changes[STUDIO_PRESENTATION_FILENAME] = after
            except (ValueError, TypeError, RecursionError) as error:
                raise ProjectFolderInvalid(diagnostic_detail(error)) from error

            def guard() -> None:
                check_revision("project", text.revision, self._load(folder.location, exact=True).revision)
                if edits_presentation:
                    check_revision("presentation", body.presentation_revision, _read_presentation(folder.path)[1])

            if changes:
                _publish_patch(folder, [
                    _PendingFile(
                        address=AuthoredFileAddress(kind="declaration", id=text.configuration.project)
                        if relative == text.declaration else addresses[relative],
                        before=(
                            sha256_bytes(presentation_data) if presentation_data is not None else None
                        ) if relative == STUDIO_PRESENTATION_FILENAME else text.file_revisions.get(relative),
                        data=data.decode() if data is not None else None,
                    )
                    for relative, data in changes.items()
                ], guard)
            return self._saved(folder, found)

    def resave_declaration(self, project: TextProject) -> TextProject:
        """Write the declaration of ``project``, a revision read from its folder, in canonical form; the project then,
        or ``project`` itself when it is already in that form."""
        declaration = project.declaration
        data = write_project_file(project.manifest, source=declaration)
        with _folder_lock(self.locations.folder(project.root), declaration=declaration, tell=self._wrote) as folder:

            def guard() -> None:
                check_revision("project", project.revision, self._load(folder.location, exact=True).revision)

            guard()
            if data == project.files[declaration]:
                return project
            _publish_patch(folder, [_PendingFile(
                address=AuthoredFileAddress(kind="declaration", id=project.configuration.project),
                before=project.file_revisions[declaration], data=data.decode(),
            )], guard)
            return self._held(self._state(folder.location))

    def write_presentation(
        self, project_id: str, body: StudioPresentationWrite
    ) -> StudioProjectMembers:
        with self._locked_folder(project_id) as folder:
            root = folder.path
            text, found = self._exact(folder)
            data, revision = _read_presentation(root)
            check_revision("presentation", body.revision, revision)
            _validate_model_presentation(body.presentation, text.project)
            replacement = _encode_presentation(body.presentation)
            if replacement != data:
                path = root / STUDIO_PRESENTATION_FILENAME
                mode = stat.S_IMODE(_regular(path).st_mode) if data is not None else 0o600
                def guard() -> None:
                    check_revision("presentation", revision, _read_presentation(root)[1])

                folder.write(path, replacement, mode=mode, before_publish=guard)
            return self._saved(folder, found)


class RevisionPlan:
    """One request's reads of a saved revision's plan.

    The first read checks the revision and the inputs the plan was compiled from, and waits for the steps it names and
    the steps they read. A later read waits only for the steps no earlier read named, and adds the definitions it
    names, so a request that needs several sees one plan. What it writes is checked against the folder again.
    """

    def __init__(self, folders: ProjectFolder, project_id: str, revision: str) -> None:
        self.folders = folders
        self.project_id = project_id
        self.revision = revision
        self._read: tuple[frozenset[StepAt], SettledProjectPlan] | None = None

    def read(self, source_runs: Iterable[RunKey] | None = (), *, steps: Collection[StepAt]) -> SettledProjectPlan:
        """The plan of ``steps`` and the steps they read, with the definitions of ``source_runs``, or holding every
        definition."""
        wanted = frozenset(steps)
        if self._read is None or not wanted <= self._read[0]:
            asked = wanted | (self._read[0] if self._read is not None else frozenset())
            self._read = asked, self.folders.read_plan(
                self.project_id, revision=self.revision, source_runs=None, steps=asked,
            )
        settled = self._read[1]
        return settled if source_runs is None else replace(settled, plan=settled.plan.with_definitions(source_runs))

    @cached_property
    def _order(self) -> tuple[StepAt, ...]:
        return self.folders.plan_progress(self.project_id, revision=self.revision).order

    def steps(self, names: Collection[str] | None = None) -> frozenset[StepAt]:
        """Each variant's step of each of ``names``, or every step."""
        return frozenset(self._order if names is None else (at for at in self._order if at[1] in names))
