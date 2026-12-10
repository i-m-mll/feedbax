"""The kinds of project document: one record per kind, from which every per-kind table is derived."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType
from typing import Literal

from pydantic import BaseModel, JsonValue

from feedbax.contracts.artifact_custody import ContentRetentionTarget


SUBSET_SCHEMA_ID = "subset"

type NamesNothing = Literal["names nothing"]
NAMES_NOTHING: NamesNothing = "names nothing"
type StoreRoots = NamesNothing | Callable[[JsonValue], tuple[ContentRetentionTarget, ...]]
"""What a document of a kind names in a Store: nothing, or the objects a function reads from its composed payload.
The function raises ``ValueError`` when the payload does not say."""


@dataclass(frozen=True)
class FamilyCollection:
    """The keyed collection of a kind whose members can be written once as a family."""

    field: str
    label: str


@dataclass(frozen=True)
class DocumentKind:
    """One kind of project document.

    ``name`` is the step slot that holds or names a document of this kind, and the kind's name in the authoring
    catalog. A kind that is ``alternative_of`` another is accepted wherever that one is, and shares the numbering of
    the labels Studio gives new documents with it. ``drafts`` kinds may be saved with a payload that
    does not yet validate, which the planner reports as Problems."""

    name: str
    schema_id: str
    stored: type[BaseModel]
    label: str
    store_roots: StoreRoots
    alternative_of: str | None = None
    collection: FamilyCollection | None = None
    drafts: bool = False

    @property
    def role(self) -> str:
        """What a reference to a document of this kind is used as."""
        return self.alternative_of or self.name

    @property
    def key_stem(self) -> str:
        """The key Studio gives a new document of this kind while it is free."""
        return self.role.replace("_", "-")


def _loaded_model_roots(payload: JsonValue) -> tuple[ContentRetentionTarget, ...]:
    from feedbax.contracts.project import LoadedModelDocument

    source = LoadedModelDocument.model_validate(payload).lower()
    return (
        ContentRetentionTarget(ref_kind="object", object=source.model),
        ContentRetentionTarget(ref_kind="tree", tree=source.weights),
    )


@cache
def document_kinds() -> Mapping[str, DocumentKind]:
    """Every document kind, by schema id."""
    from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA, StoredAnalysisPayload
    from feedbax.contracts.figure_document import STORED_FIGURE_DOCUMENT_SCHEMA_ID
    from feedbax.contracts.loaded_model import LOADED_MODEL_SCHEMA_ID
    from feedbax.contracts.objective_document import STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID, StoredObjectiveDocument
    from feedbax.contracts.project import LoadedModelDocument
    from feedbax.contracts.project_inputs import SubsetTerms
    from feedbax.contracts.project_storage import StoredFigurePayload
    from feedbax.contracts.report_document import REPORT_DOCUMENT_SCHEMA_ID, ReportDocument
    from feedbax.contracts.set_document import SET_DOCUMENT_SCHEMA_ID, SetDocument
    from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID, StoredModelDocument
    from feedbax.contracts.task_document import (
        PYTHON_TASK_SCHEMA_ID, STORED_TASK_DOCUMENT_SCHEMA_ID, PythonTaskSelection, StoredTaskDocument,
    )
    from feedbax.contracts.training_document import TRAINING_DOCUMENT_SCHEMA_ID, TrainingDocument

    kinds = (
        DocumentKind("model", STORED_MODEL_DOCUMENT_SCHEMA_ID, StoredModelDocument, "Model", NAMES_NOTHING),
        DocumentKind(
            "loaded_model", LOADED_MODEL_SCHEMA_ID, LoadedModelDocument, "Loaded Model", _loaded_model_roots,
        ),
        DocumentKind(
            "task", STORED_TASK_DOCUMENT_SCHEMA_ID, StoredTaskDocument, "Task", NAMES_NOTHING,
            collection=FamilyCollection("validation_trials", "validation trials"),
        ),
        DocumentKind("python_task", PYTHON_TASK_SCHEMA_ID, PythonTaskSelection, "Task", NAMES_NOTHING, alternative_of="task"),
        DocumentKind(
            "objective", STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID, StoredObjectiveDocument, "Objective", NAMES_NOTHING,
            collection=FamilyCollection("terms", "Objective terms"),
        ),
        DocumentKind("training", TRAINING_DOCUMENT_SCHEMA_ID, TrainingDocument, "Training", NAMES_NOTHING),
        DocumentKind(
            "set", SET_DOCUMENT_SCHEMA_ID, SetDocument, "Set", NAMES_NOTHING,
            collection=FamilyCollection("entries", "Set entries"),
        ),
        DocumentKind("analysis", ANALYSIS_SCHEMA, StoredAnalysisPayload, "Analysis", NAMES_NOTHING, drafts=True),
        DocumentKind(
            "figure", STORED_FIGURE_DOCUMENT_SCHEMA_ID, StoredFigurePayload, "Figure", NAMES_NOTHING, drafts=True,
        ),
        DocumentKind("report", REPORT_DOCUMENT_SCHEMA_ID, ReportDocument, "Report", NAMES_NOTHING, drafts=True),
        DocumentKind("subset", SUBSET_SCHEMA_ID, SubsetTerms, "Subset", NAMES_NOTHING, drafts=True),
    )
    return MappingProxyType({kind.schema_id: kind for kind in kinds})


@cache
def document_kinds_by_name() -> Mapping[str, DocumentKind]:
    """Every document kind, by the step slot that holds it."""
    return MappingProxyType({kind.name: kind for kind in document_kinds().values()})


def document_kind_named(name: str) -> DocumentKind:
    """The kind a step slot ``name`` holds."""
    return document_kinds_by_name()[name]


@cache
def role_schemas(role: str) -> frozenset[str]:
    """The schema ids of the kinds a reference used as ``role`` accepts."""
    return frozenset(kind.schema_id for kind in document_kinds().values() if kind.role == role)
