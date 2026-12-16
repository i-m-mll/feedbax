"""Analysis documents a package ships, which a composite element names as its ``base`` by the package's prefix."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import JsonValue

from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA, StoredAnalysisPayload
from feedbax.contracts.project import RootDocument
from feedbax.contracts.project_inputs import PackagedName
from feedbax.plugins.declarations import (
    Declaration,
    DeclarationRegistry,
    DistributionSource,
    mark_callable,
)

_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$")


@dataclass(frozen=True, kw_only=True)
class AnalysisDocumentDeclaration(Declaration):
    name: str

    def __post_init__(self) -> None:
        if not _NAME.fullmatch(self.name):
            raise ValueError(f"Expected a document name of letters, digits, '_' and '-', got {self.name!r}")
        if not self.label:
            raise ValueError("A packaged document needs a label")


def analysis_document(*, name: str, label: str):
    """Declare a function that returns the payload of an Analysis document the package ships as ``<package>.<name>``."""
    declaration = AnalysisDocumentDeclaration(name=name, label=label)
    return lambda function: mark_callable(function, declaration)


@dataclass(frozen=True)
class RegisteredDocument:
    key: str
    document: RootDocument
    source: DistributionSource


DocumentRegistry = DeclarationRegistry[RegisteredDocument]


def validate_packaged_key(key: str) -> str:
    from pydantic import TypeAdapter

    return TypeAdapter(PackagedName).validate_python(key)


def new_document_registry() -> DocumentRegistry:
    return DocumentRegistry("packaged document", check_key=validate_packaged_key)


def register_analysis_document(
    registry: DocumentRegistry, function: Callable[[], JsonValue], declaration: AnalysisDocumentDeclaration,
    *, source: DistributionSource,
) -> None:
    registry.require_mutable()
    payload = function()
    StoredAnalysisPayload.model_validate(payload)
    key = f"{source.package.partition('.')[0]}.{declaration.name}"
    document = RootDocument(schema=ANALYSIS_SCHEMA, label=declaration.label, payload=payload)
    registry.add(key, source, function, RegisteredDocument(key, document, source))
