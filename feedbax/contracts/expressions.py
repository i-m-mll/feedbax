"""Versioned path-expression contracts.

The expression algebra is deliberately small: field paths, leaf comparisons,
boolean combinators, exact-cardinality list selection, zero-or-more list
filtering, scalar coercion, ordered value coalescing, and a registered
named-predicate reference.

``Compare(op="exists")`` checks whether a payload path exists inside the bound
expression context. It does not check whether a source file exists on disk.

Additive changelog, 2026-07-05: v1 accepts optional value-query defaults,
``Coalesce`` value expressions, ``Filter`` list subsets, and string
``startswith``/``endswith`` comparisons. These additions preserve canonical
JSON and hash bytes for pre-existing expressions because all new fields are
None-default optional fields or new node types.

Additive changelog, 2026-08-03: v1 accepts ``MapObjectList`` value expressions.
The new arm has its own discriminator, so pre-existing canonical JSON and hash
bytes remain unchanged.
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal, TypeAlias

from pydantic import Field, JsonValue, model_validator

from feedbax.contracts.base import StrictModel


PATH_EXPRESSION_SCHEMA_ID = "feedbax.spec.path_expression"
PATH_EXPRESSION_SCHEMA_VERSION = "feedbax.spec.path_expression.v1"
MAX_EXPR_DEPTH = 32

PathRef: TypeAlias = str
CompareOp: TypeAlias = Literal[
    "exists",
    "eq",
    "ne",
    "approx_eq",
    "lt",
    "le",
    "gt",
    "ge",
    "in",
    "contains",
    "startswith",
    "endswith",
    "has_type",
]
CoerceTarget: TypeAlias = Literal["float", "int", "str", "bool"]


class Compare(StrictModel):
    """One leaf judgment about one context value."""

    kind: Literal["compare"] = "compare"
    item: str
    path: PathRef = ""
    op: CompareOp
    value: Any | None = None
    tolerance: float | None = None

    @model_validator(mode="after")
    def _validate_compare_fields(self) -> "Compare":
        if self.op == "approx_eq":
            if self.tolerance is None:
                raise ValueError("Compare tolerance is required when op='approx_eq'")
        elif self.tolerance is not None:
            raise ValueError("Compare tolerance is only allowed when op='approx_eq'")

        if self.op != "exists" and "value" not in self.model_fields_set:
            raise ValueError(f"Compare value is required when op={self.op!r}")
        if self.op == "exists" and "value" in self.model_fields_set:
            raise ValueError("Compare value is not allowed when op='exists'")
        return self


class NamedPredicateRef(StrictModel):
    """Reference to a registered pure predicate component.

    ``predicate_id`` names a reviewed host/component-registry entry implementing
    ``__call__(ctx, **params) -> bool``. The callable is pure and deterministic
    by contract: no I/O, clock reads, randomness, or mutation of host state.
    """

    kind: Literal["named"] = "named"
    predicate_id: str
    params: dict[str, Any] = Field(default_factory=dict)


class AllOf(StrictModel):
    """Boolean conjunction over non-empty child expressions."""

    kind: Literal["all"] = "all"
    exprs: list[Expr] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_depth(self) -> "AllOf":
        _check_depth(self)
        return self


class AnyOf(StrictModel):
    """Boolean disjunction over non-empty child expressions."""

    kind: Literal["any"] = "any"
    exprs: list[Expr] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_depth(self) -> "AnyOf":
        _check_depth(self)
        return self


class Not(StrictModel):
    """Boolean negation of a child expression."""

    kind: Literal["not"] = "not"
    expr: Expr

    @model_validator(mode="after")
    def _validate_depth(self) -> "Not":
        _check_depth(self)
        return self


Expr: TypeAlias = Annotated[
    Compare | NamedPredicateRef | AllOf | AnyOf | Not,
    Field(discriminator="kind"),
]


class Select(StrictModel):
    """Exact-cardinality list search using the reserved ``entry`` alias.

    A zero-match ``Select`` result is an absence-class miss. ``ValueQuery``
    defaults and ``Coalesce`` may handle that miss; multiple matches always
    raise ``ExpressionSelectAmbiguous``.
    """

    where: Expr

    @model_validator(mode="after")
    def _validate_depth(self) -> "Select":
        _check_depth(self.where)
        return self


class Filter(StrictModel):
    """Zero-or-more list search using the reserved ``entry`` alias.

    Unlike ``Select``, an empty ``Filter`` result is a real value (``[]``), not
    an absence-class miss.
    """

    where: Expr

    @model_validator(mode="after")
    def _validate_depth(self) -> "Filter":
        _check_depth(self.where)
        return self


class Coerce(StrictModel):
    """Scalar coercion and optional unit scaling."""

    to: CoerceTarget | None = None
    scale: float | None = None


class ValueQuery(StrictModel):
    """Read one value from a bound context item, optionally selecting/filtering it."""

    item: str
    path: PathRef = ""
    select: Select | None = None
    filter: Filter | None = None
    coerce: Coerce | None = None
    default: Any | None = None

    @model_validator(mode="after")
    def _validate_selection_fields(self) -> "ValueQuery":
        if self.select is not None and self.filter is not None:
            raise ValueError("ValueQuery select and filter are mutually exclusive")
        _check_value_query_depth(self)
        return self


class Coalesce(StrictModel):
    """Ordered fallback over absence-class value-query misses.

    Inner ``ValueQuery.default`` values are allowed and make later queries
    unreachable when that query misses; that is valid but usually a spec smell.
    """

    queries: list[ValueQuery] = Field(min_length=1)
    default: Any | None = None

    @model_validator(mode="after")
    def _validate_depth(self) -> "Coalesce":
        for query in self.queries:
            _check_value_query_depth(query)
        return self


class MapObjectList(StrictModel):
    """Project an ordered queried list into deep-copied JSON objects.

    ``item_output_path`` must name a missing leaf beneath existing object-valued
    parents in ``template``. This makes the one authored write explicit and
    refuses both implicit object synthesis and replacement of template content.
    """

    kind: Literal["map_object_list"] = "map_object_list"
    items: ValueQuery
    template: JsonValue
    item_output_path: PathRef

    @model_validator(mode="after")
    def _validate_projection(self) -> "MapObjectList":
        try:
            json.dumps(self.template, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("MapObjectList template must be a closed JSON value") from exc
        _validate_map_output_path(self.template, self.item_output_path)
        _check_depth(self)
        return self


ValueExpr: TypeAlias = ValueQuery | Coalesce | MapObjectList


AllOf.model_rebuild()
AnyOf.model_rebuild()
Not.model_rebuild()
Select.model_rebuild()
Filter.model_rebuild()
ValueQuery.model_rebuild()
Coalesce.model_rebuild()
MapObjectList.model_rebuild()


def _check_depth(expr: Expr | Select | Filter | ValueQuery | Coalesce | MapObjectList) -> None:
    depth = _expr_depth(expr)
    if depth > MAX_EXPR_DEPTH:
        raise ValueError(
            f"path expression depth {depth} exceeds max supported depth {MAX_EXPR_DEPTH}"
        )


def _expr_depth(expr: Expr | Select | Filter | ValueQuery | Coalesce | MapObjectList) -> int:
    if isinstance(expr, (Compare, NamedPredicateRef)):
        return 1
    if isinstance(expr, Not):
        return 1 + _expr_depth(expr.expr)
    if isinstance(expr, (AllOf, AnyOf)):
        return 1 + max(_expr_depth(child) for child in expr.exprs)
    if isinstance(expr, (Select, Filter)):
        return 1 + _expr_depth(expr.where)
    if isinstance(expr, ValueQuery):
        child_depths = [
            _expr_depth(child) for child in (expr.select, expr.filter) if child is not None
        ]
        return 1 + (max(child_depths) if child_depths else 0)
    if isinstance(expr, Coalesce):
        return 1 + max(_expr_depth(query) for query in expr.queries)
    if isinstance(expr, MapObjectList):
        return 1 + _expr_depth(expr.items)
    return 1


def _check_value_query_depth(query: ValueQuery) -> None:
    _check_depth(query)


def _validate_map_output_path(template: JsonValue, path: PathRef) -> None:
    if not path.strip() or any(not part for part in path.split(".")):
        raise ValueError(f"MapObjectList item_output_path is not dotted-path-like: {path!r}")
    current: JsonValue = template
    parts = path.split(".")
    for part in parts[:-1]:
        if not isinstance(current, dict) or part not in current:
            raise ValueError(
                "MapObjectList item_output_path must traverse existing object fields: "
                f"{path!r}; missing segment {part!r}"
            )
        current = current[part]
    if not isinstance(current, dict):
        raise ValueError(f"MapObjectList item_output_path must terminate in an object: {path!r}")
    if parts[-1] in current:
        raise ValueError(f"MapObjectList item_output_path collides with template content: {path!r}")


__all__ = [
    "PATH_EXPRESSION_SCHEMA_ID",
    "PATH_EXPRESSION_SCHEMA_VERSION",
    "MAX_EXPR_DEPTH",
    "AllOf",
    "AnyOf",
    "Coerce",
    "Coalesce",
    "Compare",
    "CompareOp",
    "Expr",
    "MapObjectList",
    "NamedPredicateRef",
    "Not",
    "PathRef",
    "Filter",
    "Select",
    "ValueExpr",
    "ValueQuery",
]
