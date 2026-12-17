"""Refusals: what cannot be done, as a code, a place and parameters, with its text declared beside the code.

Each code is a frozen record class declared here: ``class ValueMissing(Refusal, code=..., text=...)``. Its fields are
its parameters, and its text is a template whose ``{slots}`` are parameter names. The contract generator sends every
declared code, its kind and its template to the page, which formats it as Python does here, drawing a place as a
label where Python prints its key.
"""

from __future__ import annotations

import importlib
import logging
import re
import secrets
from collections.abc import Callable, Mapping
from datetime import timedelta
from types import NoneType, UnionType
from typing import Annotated, Any, ClassVar, Literal, Self, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, GetCoreSchemaHandler, SerializationInfo, ValidationError
from pydantic.json_schema import GetJsonSchemaHandler, JsonSchemaValue
from pydantic_core import CoreSchema, core_schema

from feedbax.contracts.base import StrictModel
from feedbax.contracts.expression_values import TextSpan
from feedbax.contracts.model_origin import ModelProductKey
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.studio_place import StudioAnalysisPlace, StudioPlace

_log = logging.getLogger(__name__)

type RefusalKind = Literal["refused", "conflict", "unavailable"]
"""``refused``: the request is wrong or cannot be done. ``conflict``: the project changed underneath it.
``unavailable``: something it needs did not answer, and retrying may work."""

type SlotKind = Literal["number", "bytes", "literal", "authored", "name", "key", "place", "run", "record", "server"]


class _Slot:
    def __init__(self, kind: SlotKind) -> None:
        self.kind = kind


Authored = Annotated[str, _Slot("authored")]
"""Text the user wrote, shown quoted."""
Name = Annotated[str, _Slot("name")]
"""A label the server already holds, shown as it is."""
Key = Annotated[str, _Slot("key")]
"""An identifier a program reads (a document, a job, a project, a revision, a package). ``feedbax`` prints it; the page
draws it only through its caller's label."""
ServerText = Annotated[str, _Slot("server")]
"""A sentence still written where the refusal is raised: the mark of a code not yet converted."""
Bytes = Annotated[int, _Slot("bytes")]
"""A count of bytes, shown in the largest unit that keeps it at or above one."""


def absent() -> Any:
    """The default of an optional parameter: None, and omitted from the record when it is."""
    return Field(default=None, exclude_if=_omitted)


def _omitted(value: object) -> bool:
    return value is None


class Place(StrictModel):
    """Where a refusal is: the run, the part of its definition, the authored file and pointer, and a span of text.

    Every member is optional; a refusal about the whole request has none.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    variant: str | None = Field(default=None, exclude_if=_omitted)
    step: str | None = Field(default=None, exclude_if=_omitted)
    row: str | None = Field(default=None, exclude_if=_omitted)
    path: str | None = Field(default=None, exclude_if=_omitted)
    """The path in the row's request or its definition, as a JSON pointer or a dotted path."""
    part: StudioPlace | None = Field(default=None, exclude_if=_omitted)
    document_pointer: str | None = Field(default=None, exclude_if=_omitted)
    """The pointer inside the document that ``part`` names."""
    file: str | None = Field(default=None, exclude_if=_omitted)
    pointer: str | None = Field(default=None, exclude_if=_omitted)
    span: TextSpan | None = Field(default=None, exclude_if=_omitted)

    def within(self, outer: Place) -> Place:
        """This place, with each member it does not know taken from ``outer``."""
        known = self.model_dump(exclude_none=True)
        return Place.model_validate(outer.model_dump(exclude_none=True) | known) if known else outer

    def key(self, namer: RunNamer | None = None) -> str:
        """The place as ``feedbax`` prints it: its run as ``namer`` names it, else ``step@row [variant]``, the path,
        ``part:pointer`` in its document, ``file/pointer``, ``[start:end]``."""
        pieces = []
        if self.step is not None and self.row is not None and namer is not None:
            pieces.append(namer(Place(variant=self.variant, step=self.step, row=self.row)))
        elif self.step is not None:
            run = self.step if self.row is None else f"{self.step}@{self.row}"
            pieces.append(run if self.variant is None else f"{run} [{self.variant}]")
        elif self.variant is not None:
            pieces.append(f"[{self.variant}]")
        if self.path is not None:
            pieces.append(self.path)
        if self.part is not None:
            members = (getattr(self.part, name) for name in type(self.part).model_fields if name != "part")
            named = (member.to_text() if hasattr(member, "to_text") else str(member) for member in members if member is not None)
            pointer = f":{self.document_pointer}" if self.document_pointer else ""
            pieces.append("/".join((self.part.part, *named)) + pointer)
        if self.file is not None or self.pointer is not None:
            pieces.append(f"{self.file or ''}{self.pointer or ''}")
        if self.span is not None:
            pieces.append(f"[{self.span.start}:{self.span.end}]")
        return " ".join(pieces)


type RunNamer = Callable[[Place], str]
"""A run's name, from a place that holds only its run (variant, step and row), as the person reading a refusal names
it. A refusal stores a run's key; the boundary that prints it for a person supplies the namer."""

_NOWHERE = Place()
_SLOT = re.compile(r"\{([^{}]*)\}")
_SLOT_NAME = re.compile(r"[A-Za-z]+")
_DECLARED: dict[str, type[Refusal]] = {}


def _slot_kind(annotation: Any, metadata: list[Any]) -> SlotKind | None:
    if get_origin(annotation) is Annotated:
        return _slot_kind(get_args(annotation)[0], [*annotation.__metadata__, *metadata])
    marks = [mark.kind for mark in metadata if isinstance(mark, _Slot)]
    if marks:
        return marks[0] if annotation is (int if marks[0] == "bytes" else str) else None
    if annotation in (int, float) or get_origin(annotation) in (Union, UnionType) and set(get_args(annotation)) == {int, float}:
        return "number"
    if get_origin(annotation) is Literal and all(isinstance(value, str) for value in get_args(annotation)):
        return "literal"
    if annotation is Place:
        return "place"
    if annotation is ModelProductKey:
        return "run"
    if isinstance(annotation, type) and issubclass(annotation, BaseModel) and not issubclass(annotation, Refusal):
        return "record"
    if get_origin(annotation) in (Union, UnionType) and all(
        _slot_kind(member, []) == "record" for member in get_args(annotation)
    ):
        return "record"
    return None


def _parameter_kind(annotation: Any, metadata: list[Any]) -> tuple[SlotKind, bool] | None:
    """The kind of a parameter, or of each item when it is a list, and whether it is optional; None for a type a
    parameter may not have."""
    if get_origin(annotation) in (Union, UnionType) and NoneType in (arguments := get_args(annotation)):
        present = [argument for argument in arguments if argument is not NoneType]
        inner = _parameter_kind(present[0], metadata) if len(present) == 1 else None
        return (inner[0], True) if inner is not None and not inner[1] else None
    if get_origin(annotation) is tuple:
        arguments = get_args(annotation)
        if len(arguments) != 2 or arguments[1] is not Ellipsis:
            return None
        kind = _slot_kind(arguments[0], [])
    else:
        kind = _slot_kind(annotation, metadata)
    return (kind, False) if kind is not None else None


class Refusal(StrictModel):
    """One declared code: why something cannot be done, where, and the values its text names."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    at: Place = Field(default=_NOWHERE, exclude_if=lambda place: place == _NOWHERE)

    kind: ClassVar[RefusalKind]
    template: ClassVar[str]
    slots: ClassVar[Mapping[str, SlotKind]]
    """Each parameter's kind, which says how a reader draws it."""

    def __init_subclass__(cls, *, code: str, text: str, kind: RefusalKind = "refused", **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if code in _DECLARED:
            raise TypeError(f"Refusal code {code!r} is declared twice: {_DECLARED[code].__name__} and {cls.__name__}")
        cls.__annotations__["code"] = Literal[code]
        cls.code = code  # type: ignore[assignment]
        cls.kind = kind
        cls.template = text

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        code = cls.model_fields["code"].default
        slots: dict[str, SlotKind] = {}
        unnamed: set[str] = set()
        for name, field in cls.model_fields.items():
            if name in ("code", "at"):
                continue
            parameter = _parameter_kind(field.annotation, field.metadata)
            if parameter is None:
                raise TypeError(f"Refusal {code!r} parameter {name!r} has a type a parameter may not have")
            slots[name], optional = parameter
            if optional or slots[name] == "record":
                unnamed.add(name)
        for slot in _SLOT.findall(cls.template):
            if not _SLOT_NAME.fullmatch(slot) or slot not in slots:
                raise TypeError(f"Refusal {code!r} text names {{{slot}}}, which is not one of its parameters")
            if slot in unnamed:
                raise TypeError(f"Refusal {code!r} text names {{{slot}}}, an optional or record parameter")
        cls.slots = slots
        _DECLARED[code] = cls

    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        schema = handler(core_schema)
        definition = handler.resolve_ref_schema(schema)
        if cls is Refusal:
            codes = {code: _referenced(record, handler) for code, record in declared_refusals().items()}
            definition.clear()
            definition.update({
                "oneOf": list(codes.values()),
                "discriminator": {"propertyName": "code", "mapping": {code: ref["$ref"] for code, ref in codes.items()}},
            })
        elif "code" in definition.get("properties", {}):
            definition["required"] = ["code", *(name for name in definition.get("required", ()) if name != "code")]
        return schema

    def within(self, outer: Place) -> Self:
        """This refusal, its place completed with what ``outer`` knows."""
        return self.model_copy(update={"at": self.at.within(outer)})

    def text(self, namer: RunNamer | None = None) -> str:
        """The refusal's text as ``feedbax`` prints it: each run as ``namer`` names it, else as its key, which is right
        for a log alone; each other place as its key, a literal as itself."""
        return _SLOT.sub(lambda match: _printed(self.slots[match[1]], getattr(self, match[1]), namer), self.template)

    def line(self, namer: RunNamer | None = None) -> str:
        """The refusal as one printed line: its place's key, then its text, each run named by ``namer``."""
        place = self.at.key(namer)
        return f"{place}: {self.text(namer)}" if place else self.text(namer)


def _printed(kind: SlotKind, value: Any, namer: RunNamer | None = None) -> str:
    if isinstance(value, tuple):
        return ", ".join(_printed(kind, item, namer) for item in value)
    match kind:
        case "authored":
            return f"“{value}”"
        case "record":
            raise TypeError("A refusal's text does not name a record parameter")
        case "place":
            return value.key(namer)
        case "run":
            return Place(variant=value.variant, step=value.step, row=value.row).key(namer)
        case "number":
            return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)
        case "bytes":
            return _byte_text(value)
        case _:
            return str(value)


def _byte_text(count: int) -> str:
    scale = 0
    while scale < 4 and float(f"{count:.3g}") >= 1000 ** (scale + 1):
        scale += 1
    return f"{count / 1000 ** scale:.3g} {('B', 'kB', 'MB', 'GB', 'TB')[scale]}"


def defect_ref(error: BaseException, during: str) -> str:
    """A new ref for ``error``, a defect: its traceback is logged under the ref, which is all its reader is told."""
    ref = secrets.token_hex(4)
    _log.error("Defect %s during %s", ref, during, exc_info=error)
    return ref


class Refused(Exception):
    """One or more refusals, raised where the work that cannot be done is found."""

    def __init__(self, *refusals: Refusal) -> None:
        if not refusals:
            raise TypeError("Refused needs at least one refusal")
        super().__init__(*refusals)
        self.refusals = refusals

    def __str__(self) -> str:
        return "\n".join(refusal.line() for refusal in self.refusals)


def _referenced(model: type[BaseModel], handler: GetJsonSchemaHandler) -> JsonSchemaValue:
    """A reference to ``model``'s definition, which the schema being generated gains."""
    schema = model.__pydantic_core_schema__
    definitions = []
    if schema["type"] == "definitions":
        definitions, schema = list(schema["definitions"]), schema["schema"]
    return handler(core_schema.definitions_schema(
        core_schema.definition_reference_schema(schema["ref"]), [*definitions, schema],
    ))


def _read_refusal(value: object) -> Refusal:
    if isinstance(value, Refusal):
        return value
    if not isinstance(value, Mapping) or not isinstance(code := value.get("code"), str) or code not in _DECLARED:
        raise ValueError("not a declared refusal")
    return _DECLARED[code].model_validate(value)


def _dump_refusal(refusal: Refusal, info: SerializationInfo) -> object:
    return refusal.model_dump(mode=info.mode, by_alias=bool(info.by_alias))


class _Declared:
    """A field that holds any refusal: it serializes the record's own class, reads one back by its code, and
    generates as the union of declared codes."""

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        return core_schema.no_info_plain_validator_function(
            _read_refusal, serialization=core_schema.plain_serializer_function_ser_schema(_dump_refusal, info_arg=True),
        )

    @classmethod
    def __get_pydantic_json_schema__(cls, schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        return _referenced(Refusal, handler)


AnyRefusal = Annotated[Refusal, _Declared]
"""A field holding any declared refusal."""


class ValueMissing(Refusal, code="value_missing", text="A value is needed here."):
    pass


class ValueWrongType(Refusal, code="value_wrong_type", text="This value is not of the type expected here."):
    pass


class ValueNotAbove(Refusal, code="value_not_above", text="Must be greater than {bound}."):
    bound: int | float


class ValueBelowMinimum(Refusal, code="value_below_minimum", text="Must be at least {minimum}."):
    minimum: int | float


class ValueNotBelow(Refusal, code="value_not_below", text="Must be less than {bound}."):
    bound: int | float


class ValueAboveMaximum(Refusal, code="value_above_maximum", text="Must be at most {maximum}."):
    maximum: int | float


class ValueNotOneOf(Refusal, code="value_not_one_of", text="Must be one of {choices}."):
    choices: tuple[Authored, ...]


class TextTooLong(Refusal, code="text_too_long", text="Must have {maximum} or fewer characters."):
    maximum: int


class TextTooShort(Refusal, code="text_too_short", text="Must have {minimum} or more characters."):
    minimum: int


class TooManyItems(Refusal, code="too_many_items", text="Must have {maximum} or fewer items."):
    maximum: int


class TooFewItems(Refusal, code="too_few_items", text="Must have {minimum} or more items."):
    minimum: int


class ValueNotExpected(Refusal, code="value_not_expected", text="Nothing is expected here."):
    pass


class ValueNotValid(Refusal, code="value_not_valid", text="This value is not valid here."):
    pass


_BOUNDS: Mapping[str, tuple[type[Refusal], str, str]] = {
    "greater_than": (ValueNotAbove, "gt", "bound"),
    "greater_than_equal": (ValueBelowMinimum, "ge", "minimum"),
    "less_than": (ValueNotBelow, "lt", "bound"),
    "less_than_equal": (ValueAboveMaximum, "le", "maximum"),
    "string_too_long": (TextTooLong, "max_length", "maximum"),
    "string_too_short": (TextTooShort, "min_length", "minimum"),
    "too_long": (TooManyItems, "max_length", "maximum"),
    "too_short": (TooFewItems, "min_length", "minimum"),
}
_CHOICE = re.compile(r"'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\"|([^\s,']+)")


def _choices(expected: str) -> tuple[str, ...]:
    """The values in pydantic's ``'a', 'b' or 'c'``."""
    return tuple(
        single or double or bare for single, double, bare in _CHOICE.findall(expected) if bare != "or"
    )


def _refusal(failure: Mapping[str, Any]) -> Refusal:
    kind, context = failure["type"], failure.get("ctx", {})
    if kind == "missing":
        return ValueMissing()
    if kind == "extra_forbidden":
        return ValueNotExpected()
    if kind in _BOUNDS:
        code, member, parameter = _BOUNDS[kind]
        bound = context.get(member)
        if isinstance(bound, int | float) and not isinstance(bound, bool):
            return code.model_validate({parameter: bound})
    if kind in ("literal_error", "enum") and isinstance(context.get("expected"), str):
        return ValueNotOneOf(choices=_choices(context["expected"]))
    if kind.endswith(("_type", "_parsing")):
        return ValueWrongType()
    return ValueNotValid()


def invalid_values(error: ValidationError, at: Place = _NOWHERE) -> tuple[Refusal, ...]:
    """Each failure of ``error`` as a refusal at the pointer of its location below ``at``.

    Pydantic's message goes to the log, never to a reader.
    """
    refusals = []
    for failure in error.errors(include_url=False, include_input=False):
        _log.info("validation failure %s at %s: %s", failure["type"], failure["loc"], failure["msg"])
        place = Place(pointer=f"{at.pointer or ''}{pointer(tuple(map(str, failure['loc'])))}").within(at)
        refusals.append(_refusal(failure).model_copy(update={"at": place}))
    return tuple(refusals)


DECLARING_MODULES = (
    "feedbax.contracts.dataset",
    "feedbax.contracts.jobs",
    "feedbax.contracts.project_resolution",
    "feedbax.contracts.studio_project",
)
"""The modules besides this one that declare refusals. Every declaring module is in ``feedbax.contracts``."""


def declared_refusals() -> Mapping[str, type[Refusal]]:
    """Each declared code's record class, in the order of the codes. The modules that declare codes are imported
    here, so the answer does not depend on what the caller has imported."""
    for module in DECLARING_MODULES:
        importlib.import_module(module)
    return dict(sorted(_DECLARED.items()))


class MissingStep(Refusal, code="missing_step", text="{detail}"):
    detail: ServerText
    missing_subject: Key | None = absent()


class StepCycle(Refusal, code="step_cycle", text="{detail}"):
    detail: ServerText


class MissingDocument(Refusal, code="missing_document", text="{detail}"):
    detail: ServerText
    missing_subject: Key | None = absent()


class DocumentCycle(Refusal, code="document_cycle", text="{detail}"):
    detail: ServerText


class BadPointer(Refusal, code="bad_pointer", text="{detail}"):
    detail: ServerText


class BadReference(Refusal, code="bad_reference", text="{detail}"):
    detail: ServerText
    missing_subject: Key | None = absent()


class MissingAuthority(Refusal, code="missing_authority", text="{detail}"):
    detail: ServerText


class BadExternalContent(Refusal, code="bad_external_content", text="{detail}"):
    detail: ServerText


class InvalidPayload(Refusal, code="invalid_payload", text="{detail}"):
    detail: ServerText


class AuthoredGraphVariation(Refusal, code="authored_graph_variation", text="{detail}"):
    detail: ServerText


class InvalidDelta(Refusal, code="invalid_delta", text="{detail}"):
    detail: ServerText


class InvalidSweep(Refusal, code="invalid_sweep", text="{detail}"):
    detail: ServerText


class UnknownRow(Refusal, code="unknown_row", text="{detail}"):
    detail: ServerText
    missing_subject: Key | None = absent()


class UnboundRequired(Refusal, code="unbound_required", text="{detail}"):
    detail: ServerText


class UnknownSchema(Refusal, code="unknown_schema", text="{detail}"):
    detail: ServerText


class InvalidDocument(Refusal, code="invalid_document", text="{detail}"):
    detail: ServerText


class UnsupportedPlan(Refusal, code="unsupported_plan", text="{detail}"):
    detail: ServerText


class ModelsDiffer(Refusal, code="models_differ", text="{detail}"):
    """An Evaluate uses a Set while the members of its subject read different Models."""

    detail: ServerText


class BlockedInput(Refusal, code="blocked_input", text="{detail}"):
    detail: ServerText
    blocked_by: ModelProductKey
    """The producer row that cannot run."""


class MissingPackage(Refusal, code="missing_package", text="{detail}"):
    """A row names a declaration of a package this process does not have; ``package_unavailable`` says why."""

    detail: ServerText
    package: Name


class PackageUnavailable(Refusal, code="package_unavailable", text="{detail}"):
    """The project-level Problem of one unavailable package, which its ``missing_package`` rows point at."""

    detail: ServerText
    package: Name


class ExpressionParse(Refusal, code="expression_parse", text="{detail}"):
    detail: ServerText


class ExpressionUnknownName(Refusal, code="expression_unknown_name", text="{detail}"):
    detail: ServerText


class ExpressionDuplicateName(Refusal, code="expression_duplicate_name", text="{detail}"):
    detail: ServerText


class ExpressionUnknownFunction(Refusal, code="expression_unknown_function", text="{detail}"):
    detail: ServerText


class ExpressionPluginMissing(Refusal, code="expression_plugin_missing", text="{detail}"):
    detail: ServerText


class ExpressionArity(Refusal, code="expression_arity", text="{detail}"):
    detail: ServerText


class ExpressionTypeMismatch(Refusal, code="expression_type_mismatch", text="{detail}"):
    detail: ServerText


class ExpressionUnitMismatch(Refusal, code="expression_unit_mismatch", text="{detail}"):
    detail: ServerText


class ExpressionLevelTooFine(Refusal, code="expression_level_too_fine", text="{detail}"):
    detail: ServerText


class ExpressionOutOfScope(Refusal, code="expression_out_of_scope", text="{detail}"):
    detail: ServerText


class ExpressionCycle(Refusal, code="expression_cycle", text="{detail}"):
    detail: ServerText


class ExpressionUnboundedLength(Refusal, code="expression_unbounded_length", text="{detail}"):
    detail: ServerText


class ExpressionLengthBudget(Refusal, code="expression_length_budget", text="{detail}"):
    detail: ServerText


class ExpressionMissingLimit(Refusal, code="expression_missing_limit", text="{detail}"):
    detail: ServerText


class ExpressionListCount(Refusal, code="expression_list_count", text="{detail}"):
    detail: ServerText


class ExpressionStructure(Refusal, code="expression_structure", text="{detail}"):
    detail: ServerText


class CannotRunRequest(Refusal, code="cannot_run", text="{detail}"):
    """A row's request that its checks refuse, with the sentence of the check."""

    detail: ServerText


class CheckpointMisfit(Refusal, code="checkpoint_misfit", text="{detail}"):
    """A checkpoint whose Model does not fit the row's Model, with the sentence of the fit."""

    detail: ServerText


class SetFieldInvalid(Refusal, code="set_field_invalid", text="{model}: {detail}"):
    """A Set used in trials that does not fit the Model or Task of the row, with the sentence of the fit. ``model``
    names the Model the row was checked against, so runs on different Models are refused apart."""

    model: Name
    detail: ServerText


class ModelOwnerUnsupported(Refusal, code="model_owner_unsupported", text="{detail}"):
    """A part of the Model with no declared checkpoint or Evaluate layout, with the sentence of the check."""

    detail: ServerText


class UndeclaredMetric(Refusal, code="undeclared_metric", text="{detail}"):
    """A metric the Train method reported that it does not declare, with the worker's sentence."""

    detail: ServerText


class CheckpointReplicatesDiffer(Refusal, code="checkpoint_replicates_differ", text="The checkpoint has {replicates} replicates."):
    replicates: int


class CheckpointMethodNeeded(Refusal, code="checkpoint_method_needed", text="Carrying state needs the checkpoint's method, {method}."):
    method: Name


class CheckpointStateMismatch(
    Refusal, code="checkpoint_state_mismatch",
    text="Carrying training state needs a Model with the checkpoint's learned values and no others.",
):
    pass


class ModelHasNoComponents(Refusal, code="model_has_no_components", text="Model has no components."):
    pass


class ObjectiveHasNoEnabledTerms(Refusal, code="objective_has_no_enabled_terms", text="Objective has no enabled terms."):
    pass


class SetNeedsTask(Refusal, code="set_needs_task", text="A Set field needs a Task document."):
    pass


class InputNotKept(Refusal, code="input_not_kept", text="{step} does not keep {output}. Keep it to read it here."):
    """An input of a Train or Evaluate that reads an Analyze output not kept, which only a light job can read."""

    step: Name
    output: Name


class NotReproducible(
    Refusal, code="not_reproducible",
    text="Made again from the same inputs with the same code and environment, {output} differs.",
):
    """A run's result made an output again differently from the result it superseded."""

    output: Name


class ResultsUnread(Refusal, code="results_unread", text="Results unavailable", kind="unavailable"):
    """The project's plan has no results because reading them failed."""


class StatusUnavailable(Refusal, code="check_failed", text="Status unavailable", kind="unavailable"):
    """A step's check failed for another reason than the Host's."""


# Families not yet converted: each passes its exception's sentence as ``detail`` (``feedbax.web.families``).


class ProjectInvalid(Refusal, code="project_invalid", text="{detail}"):
    """A project folder, file or edit that is not valid."""

    detail: ServerText


class InvalidProjectInput(Refusal, code="invalid_project_input", text="{detail}"):
    """A project source that cannot be read as a project; ``at.file`` is the source."""

    detail: ServerText


class JobConflicted(Refusal, code="job_conflict", text="{detail}", kind="conflict"):
    """A job request that the project's jobs do not allow now."""

    detail: ServerText


class RuleRefused(Refusal, code="rule_refused", text="{detail}"):
    """A step's rule that cannot be applied."""

    detail: ServerText


class ProjectFileUnavailable(
    Refusal, code="project_file_unavailable", text="A project file could not be read or written.", kind="unavailable",
):
    """``at.file`` is the file, when it is known."""


class RevisionChanged(
    Refusal, code="revision_changed", text="The {resource} changed before this edit.", kind="conflict",
):
    current: Key
    resource: Literal["project", "presentation"]


class LongReason(BaseModel):
    """Why a run starts only when named or confirmed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cause: Literal["train", "last_run", "other_run", "failed", "interrupted"]
    """It is a Train, its last run or another run of its step was long, or its last attempt failed or was interrupted
    after long."""
    seconds: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    """How long that run or attempt took; None for a Train."""

    def text(self) -> str:
        took = timedelta(seconds=self.seconds or 0)
        match self.cause:
            case "train":
                return "a Train"
            case "last_run":
                return f"its last run took {took}"
            case "other_run":
                return f"another run of its step took {took}"
            case "failed":
                return f"its last attempt failed after {took}"
            case "interrupted":
                return f"its last attempt was interrupted after {took}"


class RunsUnconfirmed(Refusal, code="runs_unconfirmed", text="Confirm the long runs {runs} to start them."):
    runs: tuple[ModelProductKey, ...]
    reasons: tuple[LongReason, ...]
    """Why each of ``runs`` is long, in their order."""

    def line(self, namer: RunNamer | None = None) -> str:
        """The refusal, with each run and its reason on a line of its own."""
        return "\n".join((f"{self.at.key(namer)}: Confirm the long runs to start them.", *(
            f"  {_printed('run', run, namer)}: {reason.text()}"
            for run, reason in zip(self.runs, self.reasons, strict=True)
        )))


class TrialViewUnavailable(
    Refusal, code="trial_view_unavailable", text="The trial view changed; read it again.", kind="conflict",
):
    """The trial authoring view a menu was asked of is no longer held."""


class ModelEditRefusal(Refusal, code="model_edit_refused", text="{detail}"):
    """A Model edit that cannot be applied; ``at.part`` is the Model and the element refused."""

    detail: ServerText


# A side run that cannot be launched or changed; ``at.path`` is what was refused.


class UnknownRun(Refusal, code="unknown_run", text="{detail}"):
    detail: ServerText


class AmbiguousRun(Refusal, code="ambiguous_run", text="{detail}"):
    detail: ServerText


class SideRunKind(Refusal, code="side_run_kind", text="{detail}"):
    detail: ServerText


class SideRunPath(Refusal, code="side_run_path", text="{detail}"):
    detail: ServerText


class SideRunIsARow(Refusal, code="side_run_is_a_row", text="{detail}"):
    detail: ServerText


class StepChanged(Refusal, code="step_changed", text="{detail}"):
    detail: ServerText


class SideRunLive(Refusal, code="side_run_live", text="{detail}"):
    detail: ServerText


class UnknownSideRun(Refusal, code="unknown_side_run", text="{detail}"):
    detail: ServerText


# A keep setting that cannot be changed; ``at.path`` is the node or step refused.


class UnknownResult(Refusal, code="unknown_result", text="{detail}"):
    detail: ServerText


class NotAnOperation(Refusal, code="not_an_operation", text="{detail}"):
    detail: ServerText


class ReadByHeavyStep(Refusal, code="read_by_heavy_step", text="{detail}"):
    reader: Place
    """The Train or Evaluate step that reads the output."""
    detail: ServerText


class ReleaseRefused(Refusal, code="release_refused", text="{detail}"):
    detail: ServerText


# What ``feedbax`` refuses itself.


class UnknownCommand(Refusal, code="unknown_command", text="Unknown command {command}."):
    command: Authored


class InvalidArguments(Refusal, code="invalid_arguments", text="{detail}"):
    """Arguments the command's parser refuses, as the parser words it; ``at.path`` is the argument."""

    detail: ServerText


class AdmissionRejected(Refusal, code="admission_rejected", text="{detail}"):
    run: Key
    detail: ServerText


class NoteWithoutSet(Refusal, code="note_without_set", text="--note notes a side run, which --set launches."):
    pass


class AgainWithoutRuns(Refusal, code="again_without_runs", text="--again runs the selected rows again; select them."):
    pass


class UnknownAddress(Refusal, code="unknown_address", text="{detail}"):
    """An address that does not parse or resolves to nothing; ``at.path`` is the address."""

    detail: ServerText


class AddressNamesNothing(Refusal, code="address_names_nothing", text="{address} names nothing."):
    address: Authored


class KeepOfRow(
    Refusal, code="keep_of_row",
    text="Whether a result is kept is set for an operation or a step, not for a row.",
):
    pass


class NothingToRecompute(
    Refusal, code="nothing_to_recompute", text="The addresses name no Analyze operation or Evaluate run.",
):
    pass


class NotATrainRun(Refusal, code="not_a_train_run", text="{run} is not a Train run."):
    run: ModelProductKey


class NoAttemptToResume(Refusal, code="no_attempt_to_resume", text="{run} has no Train attempt to resume."):
    run: ModelProductKey


class NothingToStop(Refusal, code="nothing_to_stop", text="{run} has no live attempt to stop.", kind="conflict"):
    run: ModelProductKey


class NoFailedOpening(
    Refusal, code="no_failed_opening", text="{run} has no failed machine opening to dismiss.", kind="conflict",
):
    run: ModelProductKey


class RunHasResult(Refusal, code="run_has_result", text="{run} already has a result. A result is not resumed."):
    run: ModelProductKey


class CannotResume(Refusal, code="cannot_resume", text="{run}: {detail}"):
    run: ModelProductKey
    detail: ServerText


class RetirementRefused(Refusal, code="retirement_refused", text="{detail}"):
    """A result the retirement leaves, as the plan words why; ``at.path`` is its subject."""

    detail: ServerText


class RetirementOfKept(
    Refusal, code="retirement_of_kept",
    text="{address} is marked kept; Stop Keeping Result first.",
):
    address: Authored


class UnknownSelector(Refusal, code="unknown_selector", text="{detail}"):
    detail: ServerText


class PackagesUnloadable(Refusal, code="packages_unloadable", text="The installed packages could not be loaded: {detail}"):
    detail: ServerText


class StoreCheckRefused(Refusal, code="store_check_refused", text="{detail}"):
    detail: ServerText


class ObjectInTrash(Refusal, code="object_in_trash", text="Removed to the trash by {record}."):
    """A read of an object a removal moved to the Store's trash; ``feedbax store restore`` puts it back."""

    record: Key


class StoreRefused(Refusal, code="store_refused", text="{detail}"):
    """What ``feedbax store`` refuses, as the Store's code words it."""

    detail: ServerText


class StudioNotRunning(Refusal, code="studio_not_running", text="{detail}", kind="unavailable"):
    detail: ServerText


class ServiceFailed(Refusal, code="service_failed", text="{detail}", kind="unavailable"):
    detail: ServerText


class LockStale(Refusal, code="lock_stale", text="The project's package lock is out of date."):
    pass


class SyncFailed(Refusal, code="sync_failed", text="The project's packages could not be installed."):
    pass


class NoFeedbax(Refusal, code="no_feedbax", text="The project's packages do not include Feedbax for Studio."):
    pass


class FeedbaxDiffers(Refusal, code="feedbax_differs", text="The project and Studio use different versions of Feedbax."):
    feedbax: Name | None = absent()
    """The Feedbax project the project's environment must lock."""


class RunningServiceDiffers(
    Refusal, code="host_differs", text="The running service and Studio use different versions of Feedbax.",
):
    pass


class ProjectFolderGone(Refusal, code="not_found", text="The project folder was moved or deleted."):
    pass


class BackendFailed(Refusal, code="backend_failed", text="The project could not start.", kind="unavailable"):
    log: Name | None = absent()
    """The file the backend wrote its output to, when one was started."""


class BackendExited(Refusal, code="backend_exited", text="The project's backend stopped.", kind="unavailable"):
    """A backend that had answered exited."""

    status: int
    log: Name
    """The file the backend wrote its output to."""


class ServiceStopping(Refusal, code="stopping", text="The Studio service is stopping.", kind="unavailable"):
    pass


class StudioUnreachable(Refusal, code="studio_unreachable", text="Studio did not answer: {detail}", kind="unavailable"):
    detail: ServerText


class TicketWaiting(
    Refusal, code="ticket_waiting", kind="unavailable",
    text="Studio was still {state} its backend after {seconds} s without a word.",
):
    state: Name
    seconds: int


class ProtocolDiffers(
    Refusal, code="protocol_differs", kind="unavailable",
    text="The Studio Service speaks protocol {service}; this command speaks {client}.",
):
    service: int
    client: int


class CommandFailed(Refusal, code="command_failed", text="{detail}", kind="unavailable"):
    """Studio's backend gave no exit code for the command."""

    detail: ServerText


class ProducerHasNoResult(Refusal, code="producer_has_no_result", text="The step this reads has no result yet."):
    producer: Key
    """Nothing in the Store, no job, and the producer is not in the submission. ``producer`` is its request, drawn
    through the place."""


class UpdateNotSaved(
    Refusal, code="update_not_saved", text="Update {updates} was not saved; the nearest saved update is {nearest}.",
):
    producer: Key
    updates: tuple[int, ...]
    nearest: int


class NoSuchOutput(Refusal, code="no_such_output", text="The step this reads makes no {output}."):
    producer: Key
    output: Name


class ProducerChanged(
    Refusal, code="producer_changed", text="The step this reads has a new result since it was reviewed.", kind="conflict",
):
    producer: Key


class MeanClockUnmatched(
    Refusal, code="mean_clock_unmatched", text="Mean needs one recorded clock for trial {trial}; the runs the figure reads have none or several.",
):
    """A figure under Mean whose plotted trial matches no recorded trial clock, or more than one: its runs record
    clocks that differ, or that it cannot tell apart."""

    trial: Name


class OutputUnreadable(Refusal, code="output_unreadable", text="The saved {output} cannot be read."):
    producer: Key
    output: Name


class CheckoutRemoved(Refusal, code="checkout_removed", text="The checkout {path} that queued this run is gone."):
    path: Name


class ProjectMissing(Refusal, code="project_missing", text="The project does not exist."):
    project: Key


class ProjectFolderReplaced(Refusal, code="project_folder_replaced", text="The project folder was replaced."):
    pass


class AuthoredFileMissing(Refusal, code="authored_file_missing", text="There is no authored file at {file}."):
    file: Name


class AuthoredFileExists(Refusal, code="authored_file_exists", text="An authored file already exists at {file}."):
    file: Name


class JobMissing(Refusal, code="job_missing", text="Studio has no record of it."):
    job: Key


class JobActivityStopped(
    Refusal, code="job_activity_stopped", text="Studio is not following runs now.", kind="unavailable",
):
    pass


class ProviderNotAnswering(
    Refusal, code="provider_unreachable", text="{provider} did not answer.", kind="unavailable",
):
    provider: Name


class SessionRefused(Refusal, code="session_refused", text="{detail}", kind="conflict"):
    """A machine session that cannot do what was asked."""

    detail: ServerText


class AdmissionLost(
    Refusal, code="admission_lost", text="The machine failed twice to start the runs.",
):
    """A venue admission started again after it ended without a reply, which ended without one again; the venue keeps
    its log."""


class MachineQuoteUnapproved(
    Refusal, code="machine_quote_unapproved", text="Review and approve the machine quote first.", kind="conflict",
):
    pass


class MachineApprovalUnavailable(
    Refusal, code="machine_approval_unavailable", text="Machine approval is unavailable.", kind="unavailable",
):
    pass


class PlanHasNoStep(Refusal, code="plan_has_no_step", text="The plan has no such step."):
    """``at.variant`` and ``at.step`` are the step asked for."""


class PlanHasNoRun(Refusal, code="plan_has_no_run", text="The plan has no such run."):
    """``at`` is the run asked for."""


class ComponentMissing(Refusal, code="component_missing", text="There is no such component."):
    pass


class HelpNotEditable(
    Refusal, code="help_not_editable", text="This Studio was not started for editing help.", kind="conflict",
):
    pass


class HelpEditRefused(Refusal, code="help_edit_refused", text="{detail}"):
    detail: ServerText


class ReplayRefused(Refusal, code="replay_refused", text="{detail}"):
    """A replay of a project's history that cannot be read."""

    detail: ServerText


class AttemptNotOfRow(Refusal, code="attempt_not_of_row", text="The selected attempt does not belong to this row."):
    pass


class CheckpointUnavailable(Refusal, code="checkpoint_unavailable", text="The selected Train checkpoint is unavailable."):
    pass


class DatasetFieldMissing(Refusal, code="dataset_field_missing", text="The dataset has no field {field}."):
    field: Authored


class ProducerEndedWithout(
    Refusal, code="producer_ended_without", text="The run this read waited on ended without making {outputs}.",
):
    """The job a waiting input's producer ran ended, and no job of that producer will make the items."""

    producer: Key
    job: Key
    outputs: tuple[Name, ...]


class KeptOutput(StrictModel):
    """An output a submission would keep that only runs of other steps read, so that it could be made for them and not
    kept."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    at: Place
    """The row that makes it, and the Analyze node when a node makes it: where its Keep is."""
    output: str
    label: str | None = Field(default=None, exclude_if=lambda value: value is None)
    """An Evaluate output's label, as Plan gives it; a node's output is named by the node ``at`` names."""
    size: int = Field(ge=0)


class NoSpace(
    Refusal, code="no_space",
    text="The step's runs would keep {kept}, and the disk that keeps results has {store} free. Outputs not kept would "
    "take {held} while they are held, and the disk that holds them has {host} free; {failed} of it is held for runs "
    "that failed.",
):
    """The volumes cannot take what a step's runs would write: what they keep to the Store's volume, and what the Host
    holds, theirs not kept with what it holds already, to its own."""

    kept: Bytes
    store: Bytes
    """The bytes the Store's volume has free for the step."""
    held: Bytes
    host: Bytes
    """The bytes the Host's volume has free for what it would hold."""
    failed: Bytes
    """The bytes of ``held`` held for runs that failed."""
    outputs: tuple[KeptOutput, ...] = Field(default=(), exclude_if=lambda value: not value)
    """When the Store's volume is short, what the submission keeps that only runs of other steps read."""

    def line(self, namer: RunNamer | None = None) -> str:
        """The refusal, then each of ``outputs`` on a line of its own, as ``feedbax result stop-keeping`` takes it."""
        return "\n".join((super().line(namer), *(
            f"  {output.at.step}/{output.at.part.element} ({_byte_text(output.size)})"
            if isinstance(output.at.part, StudioAnalysisPlace)
            else f"  {output.at.step} --output {output.output} ({_byte_text(output.size)})"
            for output in self.outputs
        )))


class BackendUnavailable(Refusal, code="backend_unavailable", text="The project backend is unavailable.", kind="unavailable"):
    pass


class WindowMustReconnect(
    Refusal, code="window_must_reconnect", text="The project window needs to reconnect.", kind="conflict",
):
    pass


class DesktopUnauthorised(
    Refusal, code="desktop_unauthorised", text="The desktop service did not accept this window's authorization.",
):
    pass


class NoScriptedWindows(Refusal, code="no_scripted_windows", text="This socket holds no scripted windows."):
    pass


class TicketNeedsOneChoice(
    Refusal, code="ticket_needs_one_choice", text="Select one folder, declaration, project, or Activity.",
):
    pass


class PreferencesTooLarge(Refusal, code="preferences_too_large", text="Studio preferences exceed their storage limit."):
    pass


class LastSeenTooLarge(Refusal, code="last_seen_too_large", text="The last-seen record exceeds its storage limit."):
    pass


class ActivityReleaseDiffers(
    Refusal, code="activity_release_differs", text="Studio background Activity belongs to a different release.",
    kind="conflict",
):
    pass


class StopModeUnknown(Refusal, code="stop_mode_unknown", text="Select defer, checkpoint, or force."):
    pass


class ServiceAlreadyStopping(
    Refusal, code="service_already_stopping", text="Studio service is already stopping.", kind="conflict",
):
    pass


class AdmittedByEarlierRelease(
    Refusal, code="admitted_by_earlier_release", text="An earlier release admitted this run and cannot start it; run it again.",
):
    """A run still queued when the Host was upgraded, whose launch is of a form this release does not start."""


class AdmittedElsewhere(
    Refusal, code="admitted_elsewhere", text="Studio at another home admitted this run, so it does not run here; run it again.",
):
    """A run that might still run when its Host's record was copied or moved to another place, where it ends without
    running and without signalling the worker that ran it at its own."""


# The Host's refusals: what its calls answer with, and what its client raises when the Host does not answer.


class AdmissionChanged(Refusal, code="admission_changed", text="{detail}", kind="conflict"):
    """What an admission was decided on changed before the Host admitted it; deciding again may admit it."""

    detail: ServerText


class RunAlreadyResumed(Refusal, code="run_already_resumed", text="This run has already been resumed.", kind="conflict"):
    pass


class AttemptAlreadyRunning(
    Refusal, code="attempt_already_running", text="Another attempt of this run is already running.", kind="conflict",
):
    pass


class CollectedAttemptUnreadable(Refusal, code="collected_attempt_unreadable", text="{detail}"):
    """The collected Train attempt a recovery names cannot be read as that run's."""

    detail: ServerText


class StoreUnreadable(Refusal, code="store_unreadable", text="{detail}", kind="unavailable"):
    """A file of the project's Store that the Host reads for the call could not be read."""

    detail: ServerText


class CheckpointUnreadable(Refusal, code="checkpoint_unreadable", text="{detail}"):
    """The selected Train checkpoint cannot be authenticated on its attempt's lineage."""

    detail: ServerText


class RetainedAttemptElsewhere(
    Refusal, code="retained_attempt_elsewhere",
    text="The reused result was made on another computer, which keeps its checkpoints; run its row again to read them here.",
):
    """A reader tied to one attempt asked for the attempt a reused result retains, which has no row on this Host."""


class CollectionDiffers(
    Refusal, code="collection_conflict",
    text="The results collected from the remote machine differ from the ones it recorded.", kind="conflict",
):
    pass


class VenueExpired(Refusal, code="session_expired", text="The remote machine's rental has ended."):
    pass


class VenueInitialized(Refusal, code="session_initialized", text="The remote machine is already set up.", kind="conflict"):
    pass


class VenueUninitialized(Refusal, code="session_uninitialized", text="The remote machine is not set up."):
    pass


class VenueFenceUnreadable(
    Refusal, code="session_unavailable", text="The remote machine's record of its controller cannot be read.",
    kind="unavailable",
):
    pass


class VenueFenced(
    Refusal, code="session_fenced", text="Another Studio controls the remote machine now.", kind="conflict",
):
    pass


class VenueClosing(Refusal, code="session_closing", text="The remote machine is closing.", kind="conflict"):
    pass


class VenueNotClosing(Refusal, code="session_not_closing", text="The remote machine is not closing."):
    pass


class VenueBusy(
    Refusal, code="session_busy", text="The remote machine still has live runs or results not yet collected.",
    kind="conflict",
):
    pass


class RuntimeStopping(Refusal, code="shutting_down", text="This Studio installation is stopping.", kind="unavailable"):
    pass


class RuntimeOwnedElsewhere(
    Refusal, code="runtime_owner", text="Another Studio release owns this installation's runs.", kind="conflict",
):
    pass


class AcceleratorUnavailable(
    Refusal, code="runtime_unavailable", text="The computer's accelerator is unavailable: {detail}", kind="unavailable",
):
    detail: ServerText


class RootHeld(Refusal, code="root_held", text="Another Feedbax process already runs here.", kind="conflict"):
    pass


class ProtocolVersionDiffers(
    Refusal, code="protocol_version", text="The running run service is from another Studio release.",
    kind="unavailable",
):
    expected: int


class RunRecordNewer(
    Refusal, code="host_database_unknown",
    text="Studio's record of runs is at version {version}, and this release reads version {expected}; a newer release wrote it.",
):
    version: int
    expected: int


class RunRecordUnconvertible(
    Refusal, code="host_database_unconvertible",
    text="Converting Studio's record of runs to version {version} failed: {detail}",
):
    version: int
    detail: ServerText


class RunRecordUnconverted(
    Refusal, code="host_database_unconverted",
    text="Studio's record of runs is at version {version}; the run service converts it to version {expected} when it next starts.",
    kind="unavailable",
):
    version: int
    expected: int


class RunRecordDiskFull(
    Refusal, code="host_disk_full", text="The disk that holds Studio's record of runs is full.", kind="unavailable",
):
    pass


class MessageTooLarge(Refusal, code="message_too_large", text="This is too large to send to the run service."):
    pass


class HostDidNotStart(Refusal, code="host_did_not_start", text="Studio's run service did not start.", kind="unavailable"):
    """Its cause is in the Host's log."""

    log: Name | None = absent()
    """The Host's log, which the Service names when it refuses a ticket."""


class HostDisconnected(
    Refusal, code="host_disconnected", text="Studio's run service did not answer.", kind="unavailable",
):
    """No answer came: the Host was absent, or the connection ended. The transport's error is the exception's cause."""

    log: Name | None = absent()
    """The Host's log, which the Service names when it refuses a ticket."""


class HostUnanswered(
    Refusal, code="host_unanswered",
    text="Studio's run service stopped answering; what it was asked may have been done.", kind="unavailable",
):
    """The call may have reached the Host, and its answer did not arrive."""

    log: Name | None = absent()
    """The Host's log, which the Service names when it refuses a ticket."""


class HostClientClosed(
    Refusal, code="host_client_closed", text="Studio closed its connection to the run service.", kind="unavailable",
):
    pass


class OutcomeUnknown(
    Refusal, code="outcome_unknown",
    text="The run service stopped answering while starting runs, so whether they started is unknown. Starting them again is safe.",
    kind="unavailable",
):
    pass


class HostSourceDiffers(
    Refusal, code="source_differs", text="The running run service uses other Feedbax source than Studio.",
    kind="conflict",
):
    pid: int
    loaded: Key
    loaded_sha256: Key
    package: Key
    sha256: Key
