"""Refusals: what cannot be done, as a code, a place and parameters, with its text declared beside the code.

Each code is a frozen record class declared here: ``class ValueMissing(Refusal, code=..., text=...)``. Its fields are
its parameters, and its text is a template whose ``{slots}`` are parameter names. The contract generator sends every
declared code, its kind and its template to the page, which formats it as Python does here, drawing a place as a
label where Python prints its key.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from types import UnionType
from typing import Annotated, Any, ClassVar, Literal, Self, Union, get_args, get_origin

from pydantic import ConfigDict, Field, ValidationError
from pydantic.json_schema import GetJsonSchemaHandler, JsonSchemaValue
from pydantic_core import CoreSchema

from feedbax.contracts.base import StrictModel
from feedbax.contracts.expression_values import TextSpan
from feedbax.contracts.model_origin import ModelProductKey
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.studio_place import StudioPlace

_log = logging.getLogger(__name__)

type RefusalKind = Literal["refused", "conflict", "unavailable"]
"""``refused``: the request is wrong or cannot be done. ``conflict``: the project changed underneath it.
``unavailable``: something it needs did not answer, and retrying may work."""

type SlotKind = Literal["number", "literal", "authored", "name", "place", "run", "server"]


class _Slot:
    def __init__(self, kind: SlotKind) -> None:
        self.kind = kind


Authored = Annotated[str, _Slot("authored")]
"""Text the user wrote, shown quoted."""
Name = Annotated[str, _Slot("name")]
"""A label the server already holds, shown as it is."""
ServerText = Annotated[str, _Slot("server")]
"""A sentence still written where the refusal is raised: the mark of a code not yet converted."""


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
    part: StudioPlace | None = Field(default=None, exclude_if=_omitted)
    file: str | None = Field(default=None, exclude_if=_omitted)
    pointer: str | None = Field(default=None, exclude_if=_omitted)
    span: TextSpan | None = Field(default=None, exclude_if=_omitted)

    def within(self, outer: Place) -> Place:
        """This place, with each member it does not know taken from ``outer``."""
        known = self.model_dump(exclude_none=True)
        return Place.model_validate(outer.model_dump(exclude_none=True) | known) if known else outer

    def key(self) -> str:
        """The place as ``feedbax`` prints it: ``step@row [variant]``, the part, ``file/pointer``, ``[start:end]``."""
        pieces = []
        if self.step is not None:
            run = self.step if self.row is None else f"{self.step}@{self.row}"
            pieces.append(run if self.variant is None else f"{run} [{self.variant}]")
        elif self.variant is not None:
            pieces.append(f"[{self.variant}]")
        if self.part is not None:
            members = self.part.model_dump(mode="json", exclude={"part"}, exclude_none=True)
            pieces.append("/".join((self.part.part, *(str(value) for value in members.values()))))
        if self.file is not None or self.pointer is not None:
            pieces.append(f"{self.file or ''}{self.pointer or ''}")
        if self.span is not None:
            pieces.append(f"[{self.span.start}:{self.span.end}]")
        return " ".join(pieces)


_NOWHERE = Place()
_SLOT = re.compile(r"\{([^{}]*)\}")
_SLOT_NAME = re.compile(r"[A-Za-z]+")
_DECLARED: dict[str, type[Refusal]] = {}


def _slot_kind(annotation: Any, metadata: list[Any]) -> SlotKind | None:
    marks = [mark.kind for mark in metadata if isinstance(mark, _Slot)]
    if marks:
        return marks[0] if annotation is str else None
    if annotation in (int, float) or get_origin(annotation) in (Union, UnionType) and set(get_args(annotation)) == {int, float}:
        return "number"
    if get_origin(annotation) is Literal and all(isinstance(value, str) for value in get_args(annotation)):
        return "literal"
    if annotation is Place:
        return "place"
    if annotation is ModelProductKey:
        return "run"
    return None


def _parameter_kind(annotation: Any, metadata: list[Any]) -> SlotKind | None:
    """The kind of a parameter, or of each item when it is a list; None for a type a parameter may not have."""
    if get_origin(annotation) is tuple:
        arguments = get_args(annotation)
        if len(arguments) != 2 or arguments[1] is not Ellipsis:
            return None
        item = arguments[0]
        if get_origin(item) is Annotated:
            return _slot_kind(get_args(item)[0], list(item.__metadata__))
        return _slot_kind(item, [])
    return _slot_kind(annotation, metadata)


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
        for name, field in cls.model_fields.items():
            if name in ("code", "at"):
                continue
            slot = _parameter_kind(field.annotation, field.metadata)
            if slot is None:
                raise TypeError(f"Refusal {code!r} parameter {name!r} has a type a parameter may not have")
            slots[name] = slot
        for slot in _SLOT.findall(cls.template):
            if not _SLOT_NAME.fullmatch(slot) or slot not in slots:
                raise TypeError(f"Refusal {code!r} text names {{{slot}}}, which is not one of its parameters")
        cls.slots = slots
        _DECLARED[code] = cls

    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        schema = handler(core_schema)
        definition = handler.resolve_ref_schema(schema)
        if "code" in definition.get("properties", {}):
            definition["required"] = ["code", *(name for name in definition.get("required", ()) if name != "code")]
        return schema

    def within(self, outer: Place) -> Self:
        """This refusal, its place completed with what ``outer`` knows."""
        return self.model_copy(update={"at": self.at.within(outer)})

    def text(self) -> str:
        """The refusal's text as ``feedbax`` prints it: each place and run as its key, a literal as itself."""
        return _SLOT.sub(lambda match: _printed(self.slots[match[1]], getattr(self, match[1])), self.template)

    def line(self) -> str:
        """The refusal as one printed line: its place's key, then its text."""
        place = self.at.key()
        return f"{place}: {self.text()}" if place else self.text()


def _printed(kind: SlotKind, value: Any) -> str:
    if isinstance(value, tuple):
        return ", ".join(_printed(kind, item) for item in value)
    match kind:
        case "authored":
            return f"“{value}”"
        case "place":
            return value.key()
        case "run":
            return Place(variant=value.variant, step=value.step, row=value.row).key()
        case "number":
            return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)
        case _:
            return str(value)


class Refused(Exception):
    """One or more refusals, raised where the work that cannot be done is found."""

    def __init__(self, *refusals: Refusal) -> None:
        if not refusals:
            raise TypeError("Refused needs at least one refusal")
        super().__init__(*refusals)
        self.refusals = refusals

    def __str__(self) -> str:
        return "\n".join(refusal.line() for refusal in self.refusals)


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


def declared_refusals() -> Mapping[str, type[Refusal]]:
    """Each declared code's record class."""
    return _DECLARED
