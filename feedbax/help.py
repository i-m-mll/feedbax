"""Studio's help text: one catalogue file per package that registers declarations.

A package's ``help.json`` sits at its root package (``feedbax/help.json``) and maps each declaration key to its
help, with its ports and parameters under it::

    {"feedbax.Mechanics": {"help": "...", "inputs": {"force": "..."}, "outputs": {...}, "params": {"dt": "..."}}}

A thing is named in Studio by a help id: the declaration key, or the key followed by the path to one of its ports or
parameters, ``feedbax.Mechanics/inputs/force``. A nested parameter's path is dotted, ``feedbax.Noise/params/std.min``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from importlib.resources import files
from typing import Literal

from pydantic import BaseModel, ConfigDict, RootModel

from feedbax.application.bundle import ApplicationRegistryBundle
from feedbax.component_registry.declarations import settings_schema
from feedbax.contracts.graph import ParamSchema
from feedbax.plugins.declarations import declaration_package

CATALOGUE = "help.json"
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
        return json.dumps(self.model_dump(exclude_defaults=True), indent=2, ensure_ascii=False, sort_keys=True) + "\n"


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
