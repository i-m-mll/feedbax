"""An authored Analyze run's operations, figures, and dataset wires."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, Generic, Literal

from pydantic import (
    AfterValidator, Discriminator, Field, GetJsonSchemaHandler, JsonValue, StringConstraints, Tag, TypeAdapter, ValidationError, field_validator, model_validator,
)
from pydantic.json_schema import JsonSchemaValue
from typing_extensions import TypeVar

from feedbax.contracts.base import StrictModel
from feedbax.contracts.figure_document import StoredFigureSource
from feedbax.contracts.project import Differences, check_disjoint
from feedbax.contracts.project_inputs import AuthoredValue, DocumentReference, NonemptyText, ProjectName
from feedbax.contracts.table_document import StoredTable


ANALYSIS_SCHEMA = "feedbax.analysis_document.v2"
ELEMENT_FAMILIES = ("operations", "views")
_LABEL = TypeAdapter(NonemptyText)


COMPOSITE_SEPARATOR = "/"
"""Joins the keys of the composites an operation is placed through, and its own, into its flat key
(``reach-frame/align``). No element key contains it."""


ElementPath = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_-]*(/[A-Za-z0-9_][A-Za-z0-9_-]*)*$")]
"""An element of an Analysis named by its path of keys: the composites it is placed through, then its own key."""


def check_analysis_labels(payload: JsonValue) -> None:
    """Check stored element names even when the rest of the Analyze document is still a draft. A composite's label is
    optional, and its inline document's elements are checked as a document's are."""
    if not isinstance(payload, dict):
        return
    for family in ELEMENT_FAMILIES:
        elements = payload.get(family)
        if not isinstance(elements, dict):
            continue
        for key, element in elements.items():
            composite = isinstance(element, dict) and "base" in element
            if composite and "label" not in element:
                pass
            else:
                try:
                    _LABEL.validate_python(element.get("label") if isinstance(element, dict) else None)
                except ValidationError as error:
                    raise ValueError(f"Analysis {family} member {key!r} needs a nonempty label.") from error
            if composite and isinstance(base := element["base"], dict) and "inline" in base:
                check_analysis_labels(base["inline"])


def element_path(family: str, key: str) -> str:
    """The step payload path of the element whose flat key is ``key``: through each composite it is placed by, as
    that composite reads once composed (``payload.operations.reach-frame.base.inline.operations.align``)."""
    *composites, name = key.split(COMPOSITE_SEPARATOR)
    return "payload." + "".join(f"operations.{part}.base.inline." for part in composites) + f"{family}.{name}"


class StepInput(StrictModel):
    input: ProjectName


class OperationDataset(StrictModel):
    element: ProjectName
    product: ProjectName
    unresolved: Literal[True] | None = Field(default=None, exclude_if=lambda value: value is None)


DatasetSource = StepInput | OperationDataset


class AnalyzeDatasetInput(StrictModel):
    kind: Literal["dataset"]
    cardinality: Literal["one", "many"] = "many"


class AnalyzeModelInput(StrictModel):
    kind: Literal["model"]


class AnalyzeTaskInput(StrictModel):
    kind: Literal["task"]


class AnalyzeDefinitionInput(StrictModel):
    """A role read only for its definition: rows to fan out over and to follow, whose products nothing reads."""

    kind: Literal["definition"]


AnalyzeInput = Annotated[
    AnalyzeDatasetInput | AnalyzeModelInput | AnalyzeTaskInput | AnalyzeDefinitionInput, Field(discriminator="kind"),
]


def _analysis_role(name: str) -> str:
    if name == "objective":
        raise ValueError("Objective is a reserved Analyze step input")
    return name


type AnalysisInputs = dict[Annotated[ProjectName, AfterValidator(_analysis_role)], AnalyzeInput]


class OperationElement(StrictModel):
    """An operation; its key is held by one family of Analysis documents, and ``label`` is only shown."""

    operation: NonemptyText
    label: NonemptyText
    inputs: dict[ProjectName, DatasetSource]
    params: dict[str, AuthoredValue] = Field(default_factory=dict)
    keep: bool | None = None
    """Whether the Store keeps the operation's output; None takes its Analyze step's setting."""


_Figure = TypeVar("_Figure", default=StoredFigureSource | DocumentReference)


class FigureElement(StrictModel, Generic[_Figure]):
    """A view's figure source and its dataset wiring; ``label`` is only shown."""

    figure: _Figure
    label: NonemptyText
    inputs: dict[ProjectName, DatasetSource]


class TableElement(StrictModel):
    table: StoredTable
    label: NonemptyText
    inputs: dict[ProjectName, DatasetSource] = Field(min_length=1, max_length=1)


class InlineAnalysis(StrictModel):
    inline: StoredAnalysisPayload


class CompositeElement(StrictModel):
    """An Analysis document placed as one element: its ``base``, inline or named, with ``differences`` applied, and
    its declared inputs wired by ``inputs``. Only the document's ``outputs`` are read from outside; its views are not
    drawn. ``label`` is only shown; without one the card is named by its document."""

    base: InlineAnalysis | DocumentReference
    differences: Differences = Field(default_factory=dict)
    inputs: dict[ProjectName, DatasetSource] = Field(default_factory=dict)
    label: NonemptyText | None = None
    keep: bool | None = None
    """Whether the Store keeps the composite's outputs; None takes its Analyze step's setting. An operation inside
    it is not kept unless it is an output or sets its own ``keep``."""

    @field_validator("differences")
    @classmethod
    def _disjoint(cls, differences: Differences) -> Differences:
        check_disjoint(differences)
        return differences


class _EitherElement:
    """States an element as either kind in JSON Schema: the kinds are sealed objects with different required members,
    so at most one ever matches, which a reader checks without the discriminator a callable one cannot state."""

    def __get_pydantic_json_schema__(self, core_schema: Any, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        schema = handler(core_schema)
        return {"anyOf": schema.pop("oneOf"), **schema}


def _element_kind(value: Any) -> str:
    if isinstance(value, dict):
        return "composite" if "base" in value else "operation"
    return "composite" if isinstance(value, CompositeElement) else "operation"


class AnalysisPayload(StrictModel, Generic[_Figure]):
    inputs: AnalysisInputs = Field(default_factory=dict)
    operations: dict[ProjectName, Annotated[
        Annotated[OperationElement, Tag("operation")] | Annotated[CompositeElement, Tag("composite")],
        Discriminator(_element_kind),
        _EitherElement(),
    ]] = Field(default_factory=dict)
    outputs: dict[ProjectName, OperationDataset] = Field(default_factory=dict)
    """What the document gives when it is placed as an element: a name for each output of its elements."""
    views: dict[ProjectName, FigureElement[_Figure] | TableElement] = Field(default_factory=dict)


StoredAnalysisPayload = AnalysisPayload[StoredFigureSource | DocumentReference]


class AnalysisDocument(AnalysisPayload[_Figure], Generic[_Figure]):
    @model_validator(mode="after")
    def _unique_elements(self) -> AnalysisDocument:
        if not self.operations and not self.views:
            raise ValueError("An analysis document requires an operation or view.")
        if duplicate := self.operations.keys() & self.views.keys():
            raise ValueError(f"Analysis element names are repeated: {sorted(duplicate)}.")
        return self


InlineAnalysis.model_rebuild()
CompositeElement.model_rebuild()


class CompositeIssue(ValueError):
    """A composite whose wires cannot be followed: ``path`` is where, ``element`` the flat key of what it is about."""

    def __init__(self, path: str, detail: str, element: str):
        self.path = path
        self.element = element
        super().__init__(detail)


@dataclass(frozen=True)
class FlatAnalysis(Generic[_Figure]):
    """An Analysis document with each composite replaced by the operations it is made of, keyed by their paths of
    keys, and every wire naming an operation or a step input. Views are the document's own."""

    operations: dict[str, OperationElement]
    views: dict[str, FigureElement[_Figure] | TableElement]
    composites: dict[str, dict[str, OperationDataset]]
    """Each top-level composite's outputs, by name, as the flat outputs they are."""
    issues: tuple[CompositeIssue, ...]


def flatten_analysis(document: AnalysisPayload[_Figure]) -> FlatAnalysis[_Figure]:
    """``document`` with its composites expanded. An operation inside a composite is not kept unless it sets ``keep``
    or is one of the composite's outputs, which take the composite's ``keep``; at the top level an unset ``keep``
    stays unset, to take the step's."""
    operations: dict[str, OperationElement] = {}
    issues: list[CompositeIssue] = []

    class _Scope:
        def __init__(self, prefix: str, payload: AnalysisPayload, wires: dict[str, DatasetSource | None], keep: bool | None):
            self.prefix = prefix
            self.payload = payload
            self.wires = wires
            self.keep = keep
            self.top = not prefix
            self.exported = {source.element for source in payload.outputs.values()}
            self.inner: dict[str, _Scope] = {}
            self.opening: set[str] = set()

        def key(self, name: str) -> str:
            return self.prefix + name

        def path(self, name: str) -> str:
            return element_path("operations", self.key(name))

        def kept(self, name: str, keep: bool | None) -> bool | None:
            if keep is not None:
                return keep
            return self.keep if self.top or name in self.exported else False

        def source(self, source: DatasetSource, path: str, element: str) -> DatasetSource | None:
            if isinstance(source, StepInput):
                if self.top:
                    return source
                if source.input not in self.wires:
                    issues.append(CompositeIssue(
                        path, f"The composite does not wire its input {source.input!r}.", element,
                    ))
                    return None
                return self.wires[source.input]
            if source.unresolved:
                return source
            placed = self.payload.operations.get(source.element)
            if isinstance(placed, CompositeElement):
                if not isinstance(placed.base, InlineAnalysis) or (inner := self.composite(source.element)) is None:
                    return None
                output = inner.payload.outputs.get(source.product)
                if output is None:
                    issues.append(CompositeIssue(
                        path, f"The composite gives no output {source.product!r}.", element,
                    ))
                    return None
                return inner.source(output, inner.path_of_output(source.product), element)
            return OperationDataset.model_construct(element=self.key(source.element), product=source.product)

        def path_of_output(self, name: str) -> str:
            return element_path("operations", self.prefix[: -len(COMPOSITE_SEPARATOR)]) + (
                f".base.inline.outputs.{name}"
            )

        def composite(self, name: str) -> _Scope | None:
            if (inner := self.inner.get(name)) is None:
                element = self.payload.operations[name]
                assert isinstance(element, CompositeElement) and isinstance(element.base, InlineAnalysis)
                key, path = self.key(name), self.path(name)
                if name in self.opening:
                    issues.append(CompositeIssue(f"{path}.inputs", "The composite reads its own output.", key))
                    return None
                self.opening.add(name)
                wires = {
                    role: self.source(source, f"{path}.inputs.{role}", key) for role, source in element.inputs.items()
                }
                self.opening.discard(name)
                for role in sorted(wires.keys() - element.base.inline.inputs.keys()):
                    issues.append(CompositeIssue(
                        f"{path}.inputs.{role}", f"The composite declares no input {role!r}.", key,
                    ))
                inner = self.inner[name] = _Scope(
                    key + COMPOSITE_SEPARATOR, element.base.inline, wires, self.kept(name, element.keep),
                )
            return inner

        def walk(self) -> None:
            for name, element in self.payload.operations.items():
                if isinstance(element, CompositeElement):
                    if not isinstance(element.base, InlineAnalysis):
                        issues.append(CompositeIssue(
                            self.path(name) + ".base", "The composite's document was not read.", self.key(name),
                        ))
                        continue
                    if (inner := self.composite(name)) is not None:
                        inner.walk()
                    continue
                key, path = self.key(name), self.path(name)
                inputs = {role: self.source(source, f"{path}.inputs.{role}", key) for role, source in element.inputs.items()}
                if any(source is None for source in inputs.values()):
                    continue
                operations[key] = element.model_copy(update={
                    "inputs": inputs, "keep": self.kept(name, element.keep),
                })

    top = _Scope("", document, {}, None)
    top.walk()
    composites = {
        name: {
            output: source for output in inner.payload.outputs
            if isinstance(source := top.source(OperationDataset.model_construct(element=name, product=output), "", name),
                          OperationDataset)
        }
        for name, inner in top.inner.items()
    }
    views = {}
    for name, view in document.views.items():
        path = element_path("views", name)
        inputs = {role: top.source(source, f"{path}.inputs.{role}", name) for role, source in view.inputs.items()}
        if all(source is not None for source in inputs.values()):
            views[name] = view.model_copy(update={"inputs": inputs})
    return FlatAnalysis(operations, views, composites, tuple(issues))


def untagged_location(location: tuple[int | str, ...]) -> tuple[int | str, ...]:
    """A validation failure's location in an Analysis payload without the element kinds a validator inserts after each
    element's key, so that it is the failure's path in the stored document."""
    if len(location) < 3 or location[0] != "operations" or location[2] not in ("operation", "composite"):
        return location
    head, rest = location[:2], location[3:]
    if location[2] == "composite" and rest[:2] == ("base", "inline"):
        return (*head, *rest[:2], *untagged_location(rest[2:]))
    return (*head, *rest)
