"""Read and serialize the two authored-project representations."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from functools import partial
from os import fdopen, listdir, stat as stat_at
from os.path import lexists
from pathlib import Path
import stat
from types import MappingProxyType
from typing import Literal, TYPE_CHECKING

from pydantic import Field, JsonValue, TypeAdapter, ValidationError

from feedbax._secure_fs import (
    SecurePathRigor,
    directory_chain,
    open_existing_file,
    recheck_directory_chain,
)
from feedbax.contracts._authoring_inputs import AuthoringInputs
from feedbax.contracts.authored_arrays import check_authored_array_budget
from feedbax.contracts.base import StrictModel, diagnostic_detail, sha256_bytes
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.project import DOCUMENT, BasedDocument, Document, Payload, Project, RootDocument, Step, diff
from feedbax.contracts.project_inputs import NonemptyText, ProjectName
from feedbax.contracts.project_resolution import compose_document
from feedbax.contracts.project_storage import (
    StoredPath, difference_parent_paths, document_difference_basis, stored_keyed_collection, stored_project_value,
    write_project_file,
)
from feedbax.contracts.project_storage_dependencies import protected_project_fields
from feedbax.contracts.project_sweep import Row, Sweep
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID, StoredModelDocument
from feedbax.contracts.strict_json import strict_json_loads

if TYPE_CHECKING:
    from feedbax.contracts.stored_regions import StoredRegionResolver


PROJECT_SCHEMA_VERSION = "feedbax.project.v1"
PROJECT_DECLARATION_SUFFIX = ".feedbax"
_PROJECT_NAME = TypeAdapter(ProjectName)
PROJECT_FILE_FAMILIES = ("documents", "steps", "variants")
STUDIO_PRESENTATION_FILENAME = "presentation.json"
STUDIO_PATCH_JOURNAL_FILENAME = ".studio-patch.json"
STUDIO_WRITE_LOCK_FILENAME = ".studio-write.lock"
type TextFileStamp = tuple[str, int, int, int, int, int]


class ProjectConfiguration(StrictModel):
    project: ProjectName
    store: NonemptyText
    settings: Payload = Field(default_factory=dict)


class TextProjectManifest(StrictModel):
    schema_version: Literal["feedbax.project.v1"]
    store: NonemptyText
    settings: Payload = Field(default_factory=dict)
    sweep: Sweep | None = None
    variants: list[ProjectName] = Field(default_factory=list)


class StudioProjectFile(StrictModel):
    project: Project
    presentation: Payload


@dataclass(frozen=True)
class TextProject:
    project: Project
    configuration: ProjectConfiguration
    root: Path
    revision: str
    file_revisions: Mapping[str, str]
    files: Mapping[str, bytes]
    manifest: TextProjectManifest

    @property
    def declaration(self) -> str:
        return project_declaration_name(self.configuration.project)

    @property
    def store_path(self) -> Path:
        return (self.root / self.configuration.store).resolve()


class TextProjectExternalInputs:
    """Read pinned project inputs under the caller's filesystem authority."""

    def __init__(
        self, text: TextProject, *, authority: Path | None = None,
        authority_inode: int | None = None,
    ) -> None:
        self.root = text.root
        self.store = text.store_path
        self.authority = authority
        self.authority_inode = authority_inode
        self.paths: set[Path] = set()
        self.inputs = AuthoringInputs(read=self._read_target)

    def _read_target(self, target: Path) -> bytes:
        context = "pinned project input"
        with directory_chain(target.parent, create=False, error_factory=OSError, context=context) as chain:
            if self.authority_inode is not None:
                for path, _, info in chain:
                    if path == self.authority and info.st_ino == self.authority_inode:
                        break
                else:
                    raise OSError("The authorized project folder changed")
            descriptor, _ = open_existing_file(
                target.name, dir_fd=chain[-1][1],
                rigor=SecurePathRigor.REGULAR_FILE_IDENTITY, error_factory=OSError, context=context,
            )
            with fdopen(descriptor, "rb") as stream:
                raw = stream.read()
            recheck_directory_chain(chain, error_factory=OSError, context=context)
            return raw

    def read(self, name: str) -> bytes:
        source = self.root / name
        try:
            target = source.resolve()
            if self.authority is not None and not target.is_relative_to(self.authority):
                raise OSError(f"{name}: the external pin is outside the authorized directory")
            if target.is_relative_to(self.store):
                raise OSError(f"{name}: an external pin cannot read the declared Store")
            self.paths.update((source, target))
            return self.inputs.read_bytes(source, resolved_path=target)
        except (ValueError, RuntimeError) as error:
            raise OSError(str(error)) from error


class ProjectReadError(ValueError):
    """An invalid or unreadable project source."""

    def __init__(self, source: str | Path, message: str):
        self.source = str(source)
        self.message = message
        super().__init__(f"{self.source}: {message}")


def _validate[Model](model: type[Model] | TypeAdapter[Model], value: JsonValue) -> Model:
    check_authored_array_budget(value)
    return model.validate_python(value) if isinstance(model, TypeAdapter) else model.model_validate(value)  # type: ignore[attr-defined]


def _parse[Model](model: type[Model] | TypeAdapter[Model], data: bytes, source: str | Path) -> Model:
    try:
        return _validate(model, strict_json_loads(data, ref=str(source)))
    except (ValueError, RecursionError) as error:
        raise ProjectReadError(source, diagnostic_detail(error)) from error


def _directory_entries(directory: Path) -> list[Path]:
    try:
        return sorted(directory.iterdir())
    except FileNotFoundError:
        return []
    except OSError as error:
        raise ProjectReadError(directory, str(error)) from error


def project_declaration_name(name: ProjectName) -> str:
    return _PROJECT_NAME.validate_python(name) + PROJECT_DECLARATION_SUFFIX


def _one_declaration(root: Path, candidates: list[str]) -> str:
    if not candidates:
        raise ProjectReadError(root, f"no *{PROJECT_DECLARATION_SUFFIX} project declaration found")
    if len(candidates) != 1:
        raise ProjectReadError(root, f"multiple project declarations: {', '.join(candidates)}")
    name, = candidates
    try:
        _PROJECT_NAME.validate_python(name.removesuffix(PROJECT_DECLARATION_SUFFIX))
    except ValidationError as error:
        raise ProjectReadError(root / name, "invalid project name in declaration filename") from error
    return name


def _declaration_candidates(root: Path, directory: int | None = None) -> list[str]:
    if directory is None:
        names = (path.name for path in _directory_entries(root))
    else:
        names = iter(listdir(directory))
    return sorted(name for name in names if name.endswith(PROJECT_DECLARATION_SUFFIX))


def _regular_declaration(root: Path, candidates: list[str]) -> Path:
    name = _one_declaration(root, candidates)
    path = root / name
    text_file_stamp(path, root)
    return path


def text_project_declaration(root: Path) -> Path:
    return _regular_declaration(root, _declaration_candidates(root))


def read_text_project_declaration(root: Path, directory: int, *, expected: str | None = None) -> Path:
    """Read the sole declaration through an already verified directory descriptor."""
    name = _one_declaration(root, _declaration_candidates(root, directory))
    if expected is not None and name != expected:
        raise ProjectReadError(root / expected, "not the folder's project declaration")
    path = root / name
    descriptor, before = open_existing_file(
        name, dir_fd=directory, rigor=SecurePathRigor.REGULAR_FILE_IDENTITY,
        error_factory=lambda message: ProjectReadError(path, message), context="Project declaration",
    )
    with fdopen(descriptor, "rb") as stream:
        _parse_manifest(stream.read(), path)
    after = stat_at(name, dir_fd=directory, follow_symlinks=False)
    if _declaration_candidates(root, directory) != [name] or (before.st_dev, before.st_ino, before.st_ctime_ns) != (
        after.st_dev, after.st_ino, after.st_ctime_ns,
    ):
        raise ProjectReadError(path, "project declaration changed while it was being read")
    return path


def text_project_paths(root: Path) -> tuple[Path, ...]:
    """Enumerate the paths owned by the text project codec."""
    return (
        text_project_declaration(root),
        *(path for family in PROJECT_FILE_FAMILIES for path in _directory_entries(root / family)
          if path.suffix == ".json"),
    )


def find_text_project(start: Path) -> Path:
    """Locate a named declaration or the nearest project at or above a directory."""
    return locate_text_project(start)[0]


def locate_text_project(start: Path) -> tuple[Path, str | None]:
    """Find the project folder and retain the name of an explicitly selected file."""
    start = start.absolute()
    if start.name.endswith(PROJECT_DECLARATION_SUFFIX) and (start.is_symlink() or not start.is_dir()):
        root = start.parent.resolve()
        require_text_declaration(root, start.name)
        return root, start.name
    start = start.resolve()
    if not start.is_dir():
        raise ProjectReadError(start, "expected a project directory")
    for root in (start, *start.parents):
        if candidates := _declaration_candidates(root):
            _regular_declaration(root, candidates)
            return root, None
    raise ProjectReadError(start, f"no *{PROJECT_DECLARATION_SUFFIX} found in this directory or its parents")


def require_text_declaration(root: Path, name: str) -> None:
    if text_project_declaration(root).name != name:
        raise ProjectReadError(root / name, "not the folder's project declaration")


def text_file_stamp(path: Path, root: Path) -> TextFileStamp:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ProjectReadError(path, "expected a regular file")
    return (
        path.relative_to(root).as_posix(), info.st_dev, info.st_ino,
        info.st_size, info.st_mtime_ns, info.st_ctime_ns,
    )


def text_project_fingerprint(root: Path) -> tuple[TextFileStamp, ...]:
    """Observe the authored files without opening or recovering the project."""
    for family in PROJECT_FILE_FAMILIES:
        directory = root / family
        try:
            info = directory.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(info.st_mode):
            raise ProjectReadError(directory, "expected a directory")
    return tuple(text_file_stamp(path, root) for path in text_project_paths(root))


def read_text_project_snapshot(root: Path, *, declaration: str | None = None) -> TextProject:
    """Load one stable authored snapshot without creating a lock or repairing a journal."""
    journal = root / STUDIO_PATCH_JOURNAL_FILENAME
    try:
        before = text_project_fingerprint(root)
        if lexists(journal):
            raise ProjectReadError(journal, "a Studio edit is pending")
        text = load_text_project(root)
        if declaration is not None and text.declaration != declaration:
            raise ProjectReadError(root / declaration, "not the folder's project declaration")
        if before != text_project_fingerprint(root) or lexists(journal):
            raise ProjectReadError(root, "project changed while it was being read")
    except OSError as error:
        raise ProjectReadError(root, str(error)) from error
    return text


def load_text_project(root: Path | str) -> TextProject:
    """Read the declared project, with one named document, step or variant per file."""
    root = Path(root).resolve()
    files = {}
    for file in text_project_paths(root):
        try:
            files[file.relative_to(root).as_posix()] = file.read_bytes()
        except OSError as error:
            raise ProjectReadError(file, str(error)) from error
    return parse_text_project_files(root, files)


def _checked_manifest(manifest: TextProjectManifest, path: Path) -> TextProjectManifest:
    variants = manifest.variants
    if len(set(variants)) != len(variants):
        raise ProjectReadError(path, "variant names must be unique")
    if manifest.sweep is None and variants:
        raise ProjectReadError(path, "variant files require a project sweep")
    if manifest.sweep is not None and manifest.sweep.rows:
        raise ProjectReadError(path, "variant rows belong in variants/*.json")
    return manifest


def _parse_manifest(data: bytes, path: Path) -> TextProjectManifest:
    return _checked_manifest(_parse(TextProjectManifest, data, path), path)


def parse_text_project_file(source: Path, value: JsonValue) -> TextProjectManifest | Document | Step | Row:
    """Validate one decoded authored file through the text project codec."""
    if source.suffix == PROJECT_DECLARATION_SUFFIX:
        return _checked_manifest(_validate(TextProjectManifest, value), source)
    if source.parent.name == "documents":
        return _validate(DOCUMENT, value)
    if source.parent.name == "steps":
        return _validate(Step, value)
    return _validate(Row, value)


type TextProjectMember = TextProjectManifest | Document | Step | Row


def parse_text_project_member(root: Path, name: str, data: bytes) -> TextProjectMember:
    """Read and validate the authored file ``name`` (relative to ``root``) from its bytes."""
    source = root / name
    if "/" not in name:
        return _parse_manifest(data, source)
    family = name.partition("/")[0]
    return _parse(DOCUMENT if family == "documents" else Step if family == "steps" else Row, data, source)


def text_project_revision(digests: Mapping[str, str]) -> str:
    """The revision of a folder whose authored files have ``digests``, by name."""
    return sha256_bytes(canonical_json_v2_bytes([
        "feedbax.project-folder.v1", [[name, digest] for name, digest in sorted(digests.items())],
    ]))


def text_project_of(
    root: Path, files: Mapping[str, bytes], members: Mapping[str, TextProjectMember], digests: Mapping[str, str],
) -> TextProject:
    """The project of the authored ``files``, each already read into ``members`` and hashed into ``digests``."""
    declaration = _one_declaration(root, [
        name for name in sorted(files) if "/" not in name and name.endswith(PROJECT_DECLARATION_SUFFIX)
    ])
    path = root / declaration
    manifest = members[declaration]
    assert isinstance(manifest, TextProjectManifest)
    by_family: dict[str, dict[str, TextProjectMember]] = {"documents": {}, "steps": {}, "variants": {}}
    for name in sorted(members):
        if name != declaration:
            member = members[name]
            family, _, file = name.partition("/")
            by_family[family][file.removesuffix(".json")] = member
    variants = manifest.variants
    if set(by_family["variants"]) != set(variants):
        missing = sorted(set(variants) - set(by_family["variants"]))
        undeclared = sorted(set(by_family["variants"]) - set(variants))
        raise ProjectReadError(
            path, f"variant files differ from the manifest ({missing=}, {undeclared=})"
        )
    try:
        project = Project(
            documents=by_family["documents"],
            steps=by_family["steps"],
            sweep=(
                manifest.sweep.model_copy(update={"rows": {name: by_family["variants"][name] for name in variants}})
                if manifest.sweep is not None
                else None
            ),
        )
    except ValidationError as error:
        raise ProjectReadError(path, diagnostic_detail(error)) from error
    configuration = ProjectConfiguration(
        project=path.stem, store=manifest.store, settings=manifest.settings
    )
    return TextProject(
        project, configuration, root, text_project_revision(digests), MappingProxyType(dict(sorted(digests.items()))),
        MappingProxyType(dict(sorted(files.items()))), manifest,
    )


def parse_text_project_files(root: Path, files: Mapping[str, bytes]) -> TextProject:
    """Validate the complete set of files enumerated by the text codec."""
    declaration = _one_declaration(root, [
        name for name in sorted(files) if "/" not in name and name.endswith(PROJECT_DECLARATION_SUFFIX)
    ])
    members = {name: parse_text_project_member(root, name, data) for name, data in files.items()
               if "/" in name or name == declaration}
    return text_project_of(root, files, members, {name: sha256_bytes(data) for name, data in files.items()})


def parse_studio_project(data: bytes, *, source: str = "Studio project") -> StudioProjectFile:
    """Read the Studio file without interpreting its presentation payload."""
    return _parse(StudioProjectFile, data, source)


def _revision_bytes(model: StrictModel, *, exclude: set[str] | None = None) -> bytes:
    """Keep the existing semantic and declaration revision byte contract."""
    return (
        json.dumps(
            model.model_dump(
                mode="json",
                by_alias=True,
                exclude_unset=True,
                exclude=exclude,
            ),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def dump_studio_project(project_file: StudioProjectFile, *, registries: StoredRegionResolver) -> bytes:
    """Serialize the semantic model beside its presentation."""
    protected = (
        ("project", family, name, *path)
        for (family, name), paths in protected_project_fields(project_file.project, registries=registries).items()
        for path in paths
    )
    project = project_file.project
    documents = {
        name: _canonical_based_model(name, document, project, registries=registries)
        for name, document in project.documents.items()
    }
    project_file = project_file.model_copy(update={"project": project.model_copy(update={"documents": documents})})
    return write_project_file(project_file, protected=protected, registries=registries, source="Studio project")


def project_semantic_root(project: Project) -> str:
    """Hash authored Project content with its ordered sweep maps intact."""
    return sha256_bytes(_revision_bytes(project))


def _canonical_based_model[File: StrictModel](
    name: str, document: File, project: Project, *, registries: StoredRegionResolver,
) -> File:
    if not isinstance(document, BasedDocument) or document.schema_id != STORED_MODEL_DOCUMENT_SCHEMA_ID:
        return document
    base = compose_document(project.documents.get, document.base.document, regions=registries)
    child = compose_document(project.documents.get, name, regions=registries)
    if not isinstance(base, RootDocument) or not isinstance(child, RootDocument):
        return document
    reference, value = (
        stored_project_value(StoredModelDocument.model_validate(root.payload), registries=registries)
        for root in (base, child)
    )
    assert isinstance(reference, dict) and isinstance(value, dict)
    parents = []
    for path in difference_parent_paths(document.differences):
        member = value
        for index, part in enumerate(path):
            nested = member.get(part)
            if not isinstance(nested, dict):
                parents.append(path[:index])
                break
            member = nested
        else:
            parents.append(path)
    basis = document_difference_basis(document.schema_id, reference, parents, registries=registries)
    differences = diff(
        basis, value, keyed_collection=partial(stored_keyed_collection, document.schema_id),
        atomic_value=lambda path: path[-3:-2] == ("wires",) and path[-1] in {"source", "target"},
    )
    return document.model_copy(update={"differences": differences}) if differences != document.differences else document


def _text_project_models(
    project: Project, configuration: ProjectConfiguration, *, registries: StoredRegionResolver,
) -> dict[str, tuple[StrictModel, Collection[StoredPath]]]:
    sweep = project.sweep
    rows = sweep.rows if sweep is not None else {}
    declaration_sweep = sweep.model_copy(update={"rows": {}}) if sweep is not None else None
    if declaration_sweep is not None:
        declaration_sweep.model_fields_set.discard("rows")
    manifest = TextProjectManifest(
        schema_version=PROJECT_SCHEMA_VERSION,
        **configuration.model_dump(exclude_unset=True, exclude={"project"}),
        sweep=declaration_sweep,
        variants=list(rows),
    )
    protected = protected_project_fields(project, registries=registries)
    return {
        project_declaration_name(configuration.project): (manifest, ()),
        **{
            f"documents/{name}.json": (document, protected.get(("documents", name), ()))
            for name, document in project.documents.items()
        },
        **{
            f"steps/{name}.json": (step, protected.get(("steps", name), ()))
            for name, step in project.steps.items()
        },
        **{f"variants/{name}.json": (row, ()) for name, row in rows.items() if row is not None},
    }


def dump_text_project(
    project: Project, configuration: ProjectConfiguration, *, registries: StoredRegionResolver,
    only: Collection[str] | None = None,
) -> dict[str, bytes]:
    """Produce authored project file bytes, optionally for the paths being created."""
    return {
        name: write_project_file(
            _canonical_based_model(name.removeprefix("documents/").removesuffix(".json"), model, project,
                                   registries=registries),
            protected=protected, registries=registries, source=name,
        )
        for name, (model, protected) in _text_project_models(project, configuration, registries=registries).items()
        if only is None or name in only
    }


def changed_project_files(
    before: Project, after: Project, configuration: ProjectConfiguration, *, registries: StoredRegionResolver,
) -> set[str]:
    """The authored files whose content ``after`` makes differ from ``before``, or that only one of them has."""
    held = _text_project_models(before, configuration, registries=registries)
    new = _text_project_models(after, configuration, registries=registries)
    return {name for name in held.keys() | new.keys() if name not in held or name not in new or held[name][0] != new[name][0]}


def text_project_changes(
    before: TextProject, after: Project, *, registries: StoredRegionResolver, only: Collection[str],
) -> dict[str, bytes | None]:
    """The authored files of ``only`` to write for ``after``: each whose canonical bytes differ from the file's bytes
    in ``before``, and None for each that ``after`` no longer has."""
    new = _text_project_models(after, before.configuration, registries=registries)
    held = _text_project_names(before.project, before.configuration)
    changes: dict[str, bytes | None] = {}
    for name in sorted(only):
        if name not in new:
            if name in held:
                changes[name] = None
            continue
        model, protected = new[name]
        model = _canonical_based_model(
            name.removeprefix("documents/").removesuffix(".json"), model, after, registries=registries,
        )
        content = write_project_file(model, protected=protected, registries=registries, source=name)
        if content != before.files.get(name):
            changes[name] = content
    return changes


def _text_project_names(project: Project, configuration: ProjectConfiguration) -> set[str]:
    """The authored files that hold ``project``."""
    rows = project.sweep.rows if project.sweep is not None else {}
    return {
        project_declaration_name(configuration.project),
        *(f"documents/{name}.json" for name in project.documents),
        *(f"steps/{name}.json" for name in project.steps),
        *(f"variants/{name}.json" for name, row in rows.items() if row is not None),
    }


_SWEEP_DECLARATION_FIELDS = {"sweep", "variants"}
_PROJECT_CONFIGURATION_FIELDS = set(TextProjectManifest.model_fields) - _SWEEP_DECLARATION_FIELDS


def authored_declaration_revision(manifest: TextProjectManifest) -> str:
    return sha256_bytes(_revision_bytes(manifest, exclude=_PROJECT_CONFIGURATION_FIELDS))


def text_project_settings_edit(manifest: TextProjectManifest, settings: Payload, *, declaration: str) -> bytes:
    return write_project_file(manifest.model_copy(update={"settings": settings}), source=declaration)


def replay_text_project_declaration(current: TextProjectManifest, data: bytes, *, declaration: str) -> bytes:
    """Restore the authored sweep declaration while retaining the current configuration."""
    target = _parse(TextProjectManifest, data, declaration)
    current_configuration = _revision_bytes(current, exclude=_SWEEP_DECLARATION_FIELDS)
    if current_configuration == _revision_bytes(target, exclude=_SWEEP_DECLARATION_FIELDS):
        return data
    return write_project_file(TextProjectManifest.model_validate({
        **current.model_dump(exclude_unset=True, include=_PROJECT_CONFIGURATION_FIELDS),
        **target.model_dump(exclude_unset=True, include=_SWEEP_DECLARATION_FIELDS),
    }), source=declaration)
