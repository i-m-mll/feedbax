"""Studio's help text: one catalogue file per package that registers declarations.

A package's ``help.json`` sits at its root package (``feedbax/help.json``) and maps each declaration key to its
help, with its ports and parameters under it::

    {"feedbax.Mechanics": {"help": "...", "inputs": {"force": "..."}, "outputs": {...}, "params": {"dt": "..."}}}

A thing is named in Studio by a help id: the declaration key, or the key followed by the path to one of its ports or
parameters, ``feedbax.Mechanics/inputs/force``. A nested parameter's path is dotted, ``<key>/params/outer.inner``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, RootModel

from feedbax._atomic import write_bytes_atomic
from feedbax.plugins.declarations import declaration_package

if TYPE_CHECKING:
    from feedbax.application.bundle import ApplicationRegistryBundle
    from feedbax.contracts.graph import ParamSchema

CATALOGUE = "help.json"
VOCABULARY = Path("web/src/components/activity/vocabulary.json")
PENDING_FILE = "help-pending.json"
PENDING_VARIABLE = "FEEDBAX_HELP_PENDING"
"""The pending file of a Service started for editing help, which `scripts/dev.sh` sets."""
type Section = Literal["inputs", "outputs", "params"]
SECTIONS: tuple[Section, ...] = ("inputs", "outputs", "params")


class DeclarationHelp(BaseModel):
    """The help of one declaration and of its ports and parameters."""

    model_config = ConfigDict(extra="forbid")

    help: str | None = None
    inputs: dict[str, str] = {}
    outputs: dict[str, str] = {}
    params: dict[str, str] = {}


class Catalogue(RootModel[dict[str, DeclarationHelp]]):
    """One package's help, by declaration key."""

    def entries(self) -> Iterator[tuple[str, str]]:
        for key, declaration in self.root.items():
            if declaration.help is not None:
                yield key, declaration.help
            for section in SECTIONS:
                for name, text in getattr(declaration, section).items():
                    yield f"{key}/{section}/{name}", text

    def dumps(self) -> str:
        """The catalogue as its file holds it: sorted, with no empty entry."""
        entries = {key: entry for key, entry in self.model_dump(exclude_defaults=True).items() if entry}
        return json.dumps(entries, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


def package_catalogue(package: str) -> Catalogue:
    """The catalogue of ``package``'s root package; a package that has written no help has an empty one."""
    path = files(package.partition(".")[0]) / CATALOGUE
    return Catalogue.model_validate_json(path.read_text("utf-8")) if path.is_file() else Catalogue({})


def loaded_help(bundle: ApplicationRegistryBundle) -> dict[str, str]:
    """Every loaded package's help, by help id."""
    roots = sorted({source.package.partition(".")[0] for source in bundle.package_sources})
    return {id: text for root in roots for id, text in package_catalogue(root).entries()}


def _param_paths(schemas: Iterable[ParamSchema], prefix: str = "") -> Iterator[str]:
    for schema in schemas:
        path = f"{prefix}{schema.name}"
        yield path
        yield from _param_paths(schema.nested_schema or (), f"{path}.")


def _ids(key: str, *, inputs=(), outputs=(), params: Iterable[ParamSchema] = ()) -> Iterator[str]:
    yield key
    yield from (f"{key}/inputs/{name}" for name in inputs)
    yield from (f"{key}/outputs/{name}" for name in outputs)
    yield from (f"{key}/params/{path}" for path in _param_paths(params))


def declared_ids(bundle: ApplicationRegistryBundle) -> Iterator[str]:
    """The help id of every loaded declaration, port and parameter Studio shows."""
    from feedbax.component_registry.declarations import settings_schema

    for definition in bundle.components.list_all():
        yield from _ids(
            definition.name, inputs=definition.input_ports, outputs=definition.output_ports,
            params=definition.param_schema,
        )
    for definition in bundle.operations.definitions():
        yield from _ids(definition.key, inputs=definition.inputs, outputs=definition.outputs, params=definition.param_schema)
    for key in bundle.training_methods.keys():
        yield from _ids(key, params=settings_schema(bundle.training_methods.resolve(key).settings_model).param_schema)
    for key in bundle.synthesis_methods.keys():
        declaration = bundle.synthesis_methods.resolve(key).declaration
        yield from _ids(key, outputs=declaration.outputs, params=settings_schema(declaration.settings_model).param_schema)
    for key in bundle.figure_templates.keys():
        yield from _ids(key, params=settings_schema(bundle.figure_templates.resolve(key).settings_model).param_schema)
    for key in bundle.python_tasks.keys():
        yield from _ids(key, params=settings_schema(bundle.python_tasks.resolve(key).parameters).param_schema)


def help_id_package(id: str) -> str:
    """The root package whose catalogue holds a declaration's help id."""
    return declaration_package(id.partition("/")[0])


def catalogue_status(bundle: ApplicationRegistryBundle) -> Mapping[str, tuple[list[str], list[str]]]:
    """For each loaded package, the ids it declares that have no help, and its entries that name nothing it declares."""
    declared: dict[str, list[str]] = {}
    for id in declared_ids(bundle):
        declared.setdefault(help_id_package(id), []).append(id)
    status = {}
    for root in sorted({source.package.partition(".")[0] for source in bundle.package_sources}):
        ids = declared.get(root, [])
        written = dict(package_catalogue(root).entries())
        status[root] = ([id for id in ids if id not in written], sorted(written.keys() - set(ids)))
    return status


def _write_json(path: Path, text: str) -> None:
    write_bytes_atomic(path, text.encode(), mode=0o666)


def pending_path() -> Path | None:
    """Where this process saves help edited in Studio, or ``None`` when it was not started for editing help."""
    configured = os.environ.get(PENDING_VARIABLE)
    return Path(configured) if configured else None


def pending_help(path: Path) -> dict[str, str | None]:
    """Edits saved in edit mode and not yet applied, by help id; ``None`` removes an id's help."""
    return json.loads(path.read_text("utf-8")) if path.is_file() else {}


def save_pending_help(path: Path, id: str, text: str | None) -> dict[str, str | None]:
    """Record ``text`` as the help of ``id``; blank text removes it."""
    if not id or any(character.isspace() for character in id):
        raise ValueError(f"Not a help id: {id!r}")
    pending = pending_help(path)
    pending[id] = " ".join(text.split()) if text and text.strip() else None
    _write_json(path, json.dumps(pending, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    return pending


class HelpApplyError(ValueError):
    """A pending edit names no catalogue in the checkouts given; nothing was written."""


def _package_directory(checkouts: Sequence[Path], package: str) -> Path:
    for checkout in checkouts:
        for directory in (checkout / package, checkout / "src" / package):
            if (directory / "__init__.py").is_file():
                return directory
    raise HelpApplyError(f"No checkout given holds package {package!r}")


def apply_pending_help(path: Path, checkouts: Sequence[Path]) -> list[Path]:
    """Write the pending edits into the catalogues of ``checkouts`` and empty the pending file; the files written."""
    catalogues: dict[Path, dict] = {}
    vocabulary: tuple[Path, dict] | None = None
    for id, text in pending_help(path).items():
        if "." not in id:
            if vocabulary is None:
                located = next((checkout / VOCABULARY for checkout in checkouts if (checkout / VOCABULARY).is_file()), None)
                if located is None:
                    raise HelpApplyError(f"No checkout given holds {VOCABULARY}")
                vocabulary = located, json.loads(located.read_text("utf-8"))
            names, group = vocabulary[1]["name"], vocabulary[1]["help"]
            if id not in names:
                raise HelpApplyError(f"{id!r} is not an Interface name id")
            group[id] = text
            if text is None:
                del group[id]
            vocabulary[1]["help"] = {name: group[name] for name in names if name in group}
            continue
        key, _, part = id.partition("/")
        section, _, name = part.partition("/")
        if part and (section not in SECTIONS or not name):
            raise HelpApplyError(f"Not a help id: {id!r}")
        file = _package_directory(checkouts, help_id_package(id)) / CATALOGUE
        if file not in catalogues:
            catalogues[file] = json.loads(file.read_text("utf-8")) if file.is_file() else {}
        entry = catalogues[file].setdefault(key, {})
        if not part:
            entry["help"] = text
        else:
            entry.setdefault(section, {})[name] = text
            if text is None:
                del entry[section][name]
        if text is None and not part:
            del entry["help"]
    written = []
    for file, catalogue in catalogues.items():
        _write_json(file, Catalogue.model_validate(catalogue).dumps())
        written.append(file)
    if vocabulary is not None:
        _write_json(vocabulary[0], json.dumps(vocabulary[1], indent=2, ensure_ascii=False) + "\n")
        written.append(vocabulary[0])
    path.unlink(missing_ok=True)
    return written
