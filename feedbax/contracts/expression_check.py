"""Check stored expressions before constructing executable closures."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache, wraps
from types import MappingProxyType

from feedbax._recent import Recent
from feedbax.contracts.expression_units import UNITS
from feedbax.contracts.expression_sequence import SequenceDefinition, range_refusal, sequence_definition, structural_integer
from feedbax.contracts.expression_text import resolve_expression
from feedbax.contracts.expression_values import (
    DIMENSIONLESS,
    RESERVED_NAMES,
    CallValue,
    Dimensions,
    DrawValue,
    Expression,
    Level,
    LiteralValue,
    NameValue,
    NodePath,
    Problem,
    ProblemCode,
    SequenceValue,
    Site,
    TextSpan,
    UnresolvedValue,
    ValueBase,
    ValueType,
    walk,
    scope_problems,
)
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.identity import content_key
from feedbax.contracts.expression_registry import (
    Function,
    FunctionClass,
    FunctionRegistry,
    OperandHint,
    SignatureError,
)


@dataclass(frozen=True)
class TypedNode:
    type: ValueType
    level: Level
    implicit_item: bool = False
    sequence: SequenceDefinition | None = None
    static_integer: int | None = None


@dataclass(frozen=True)
class Checked:
    tree: Expression
    root: TypedNode
    nodes: Mapping[NodePath, TypedNode]
    calls: Mapping[NodePath, tuple[Function, CallValue]]


def references(tree: Expression) -> frozenset[str]:
    return frozenset(node.reference for _, node in walk(tree) if isinstance(node, NameValue))


def dependency_order(
    values: Mapping[str, Expression], *, counts: Mapping[str, Expression] = MappingProxyType({}),
) -> tuple[tuple[str, ...], tuple[Problem, ...]]:
    """The definitions in dependency order, and a Problem on each definition in a cycle, which the order leaves out."""
    dependencies = {key: references(value) & values.keys() for key, value in values.items()}
    for key, count in counts.items():
        dependencies[key] |= references(count) & values.keys()
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    components: list[list[str]] = []

    def connect(key: str) -> None:
        index[key] = low[key] = len(index)
        stack.append(key)
        for dependency in sorted(dependencies[key]):
            if dependency not in index:
                connect(dependency)
                low[key] = min(low[key], low[dependency])
            elif dependency in stack:
                low[key] = min(low[key], index[dependency])
        if low[key] == index[key]:
            split = stack.index(key)
            components.append(stack[split:])
            del stack[split:]

    for key in values:
        if key not in index:
            connect(key)

    def loop(start: str, members: frozenset[str]) -> tuple[str, ...]:
        paths = {start: (start,)}
        pending = [start]
        for key in pending:
            for dependency in sorted(dependencies[key] & members):
                if dependency == start:
                    return (*paths[key], start)
                if dependency not in paths:
                    paths[dependency] = (*paths[key], dependency)
                    pending.append(dependency)
        raise AssertionError(f"{start!r} is in no cycle of its component")

    order = []
    problems = []
    for component in components:
        (key, *others) = component
        if not others and key not in dependencies[key]:
            order.append(key)
            continue
        members = frozenset(component)
        problems.extend(
            Problem(
                code=ProblemCode.CYCLE, reason=" → ".join(loop(member, members)), path=("variables", member, "value"),
            )
            for member in sorted(members, key=list(values).index)
        )
    return tuple(order), tuple(problems)


def _known_dimension(
    node: Expression,
    scope: Mapping[str, TypedNode],
    functions: FunctionRegistry,
    known_dimension: Callable[[Expression], Dimensions | None],
) -> Dimensions | None:
    if isinstance(node, LiteralValue) and node.unit in UNITS:
        return UNITS[node.unit].dimensions
    if isinstance(node, NameValue) and node.reference in scope:
        return scope[node.reference].type.dimensions
    if isinstance(node, SequenceValue):
        return known_dimension(node.first)
    if isinstance(node, (CallValue, DrawValue)):
        key = node.function if isinstance(node, CallValue) else node.family
        function = functions.resolve(key)
        if function is not None and function.result_dimensions is not None:
            if function.info.min_args <= len(node.args) and (
                function.info.max_args is None or len(node.args) <= function.info.max_args
            ):
                if function.bind is not None and isinstance(node, CallValue):
                    bound = function.bind(function, node)
                    if isinstance(bound, SignatureError):
                        return None
                    function, node = bound
                assert function.result_dimensions is not None
                return function.result_dimensions(
                    tuple(known_dimension(child) for child in node.args)
                )
    return None


def _shared(check: Callable[..., Checked | tuple[Problem, ...]]) -> Callable[..., Checked | tuple[Problem, ...]]:
    @wraps(check)
    def shared(
        tree: Expression,
        site: Site,
        functions: FunctionRegistry,
        *,
        path: NodePath = (),
        spans: Mapping[NodePath, TextSpan] | None = None,
        missing_functions: frozenset[str] = frozenset(),
    ) -> Checked | tuple[Problem, ...]:
        if spans is not None or not functions.sealed:
            return check(tree, site, functions, path=path, spans=spans, missing_functions=missing_functions)
        key = (content_key(tree), content_key(site), functions, missing_functions)
        if (checked := CHECKED.get(key)) is None:
            checked = check(tree, site, functions, missing_functions=missing_functions)
            CHECKED.put(key, checked)
        return checked if isinstance(checked, Checked) else at_path(checked, path)

    return shared


CHECKED: Recent[tuple, Checked | tuple[Problem, ...]] = Recent(8192)


def at_path(problems: tuple[Problem, ...], path: NodePath) -> tuple[Problem, ...]:
    """Problems found at the root of a field, placed at ``path``."""
    if not path:
        return problems
    return tuple(problem.model_copy(update={"path": (*path, *problem.path)}) for problem in problems)


@_shared
def check(
    tree: Expression,
    site: Site,
    functions: FunctionRegistry,
    *,
    path: NodePath = (),
    spans: Mapping[NodePath, TextSpan] | None = None,
    missing_functions: frozenset[str] = frozenset(),
) -> Checked | tuple[Problem, ...]:
    """Return path-addressed Problems for bad authored values.

    With a sealed registry and no spans, a check runs once per distinct tree, site and registry, and every caller
    shares its result; ``path`` is applied to the shared result's Problems.
    """
    if problems := scope_problems(site, path):
        return problems
    if isinstance(tree, UnresolvedValue):
        resolved = resolve_expression(tree, site, functions)
        if isinstance(resolved, tuple):
            return tuple(problem.model_copy(update={"path": (*path, *problem.path)}) for problem in resolved)
        tree, spans = resolved.value, resolved.spans
    run, _, _ = _checker(site, functions, path, spans, missing_functions)
    return run(tree)


def infer_constant_type(
    tree: Expression, functions: FunctionRegistry, *, path: NodePath = (),
) -> ValueType | tuple[Problem, ...]:
    """Infer the type of a run-level constant without imposing a destination's type."""
    result = check(tree, CONSTANT_SITE, functions, path=path)
    return result.root.type if isinstance(result, Checked) else result


CONSTANT_SITE = Site(finest=Level.RUN, structural=True)


def _checker(
    site: Site,
    functions: FunctionRegistry,
    path: NodePath = (),
    spans: Mapping[NodePath, TextSpan] | None = None,
    missing_functions: frozenset[str] = frozenset(),
    *,
    reusable: frozenset[int] = frozenset(),
):
    """Check replacements in one scope, reusing unchanged subtrees at the same operand context."""
    scope = {value.id: TypedNode(value.type, value.level) for value in site.names}
    by_name = {value.name: value for value in site.names}
    lists = {value.id: value.list_count for value in site.names if value.list_count is not None}
    problems: list[Problem] = []
    checked: dict[NodePath, TypedNode] = {}
    calls: dict[NodePath, tuple[Function, CallValue]] = {}
    dimensions: dict[int, tuple[Expression, Dimensions | None]] = {}
    visits: dict[
        tuple[int, NodePath, Dimensions | None, ValueBase | None, bool],
        tuple[TypedNode | None, tuple[Problem, ...]],
    ] = {}
    contexts: dict[NodePath, tuple[Dimensions | None, ValueBase | None, bool]] = {}
    syntax_sensitive: dict[NodePath, int | None] = {}
    indexes: set[NodePath] = set()
    record = True

    def known_dimension(node: Expression) -> Dimensions | None:
        key = id(node)
        if key not in dimensions:
            dimensions[key] = node, _known_dimension(node, scope, functions, known_dimension)
        return dimensions[key][1]

    def problem(node: Expression, code: ProblemCode, reason: str, at: NodePath) -> None:
        problems.append(
            Problem(
                code=code,
                reason=reason,
                path=at,
                span=spans.get(at[len(path) :]) if spans else None,
            )
        )

    def visit(
        node: Expression,
        at: NodePath,
        dimension: Dimensions | None = None,
        requested: ValueBase | None = None,
        *, indexed: bool = False,
    ) -> TypedNode | None:
        if record and reusable:
            contexts[at] = dimension, requested, indexed
        if id(node) not in reusable:
            return infer(node, at, dimension, requested, indexed=indexed)
        key = (id(node), at, dimension, requested, indexed)
        if not record and key in visits:
            value, errors = visits[key]
            problems.extend(errors)
            return value
        before = len(problems)
        value = infer(node, at, dimension, requested, indexed=indexed)
        visits[key] = value, tuple(problems[before:])
        return value

    def infer(
        node: Expression,
        at: NodePath,
        dimension: Dimensions | None,
        requested: ValueBase | None,
        *, indexed: bool,
    ) -> TypedNode | None:
        if isinstance(node, UnresolvedValue):
            problem(node, ProblemCode.PARSE, "The expression text has not resolved.", at)
            return None
        if isinstance(node, SequenceValue):
            problem(node, ProblemCode.STRUCTURE, "A sequence must be inside choice, a vector or an index.", at)
            return None
        if isinstance(node, LiteralValue):
            base = {
                bool: ValueBase.BOOLEAN,
                int: ValueBase.INTEGER,
                float: ValueBase.REAL,
                str: ValueBase.TEXT,
            }[type(node.value)]
            if base == ValueBase.TEXT and not site.analysis:
                problem(
                    node, ProblemCode.TYPE_MISMATCH,
                    "Text is read only in a Compute's formula. A name is written in single quotes.", at,
                )
                return None
            if node.unit is not None and (node.unit not in UNITS or base == ValueBase.BOOLEAN):
                problem(node, ProblemCode.UNIT_MISMATCH, f"Invalid literal unit {node.unit!r}.", at)
                return None
            if base == ValueBase.INTEGER and (
                requested == ValueBase.REAL or (requested != ValueBase.INTEGER and node.unit is not None)
            ):
                base = ValueBase.REAL
            unit = (
                UNITS[node.unit].dimensions
                if node.unit is not None
                else dimension
                if dimension is not None and base not in (ValueBase.BOOLEAN, ValueBase.TEXT)
                else DIMENSIONLESS
            )
            value = TypedNode(ValueType(base=base, dimensions=unit), Level.RUN)
        elif isinstance(node, NameValue):
            value = scope.get(node.reference)
            if value is None:
                code = (
                    ProblemCode.OUT_OF_SCOPE
                    if node.reference in RESERVED_NAMES
                    else ProblemCode.UNKNOWN_NAME
                )
                problem(node, code, f"{_reference_label(node.reference)!r} is not in scope here.", at)
                return None
            if count := lists.get(node.reference):
                if indexed:
                    value = TypedNode(value.type.model_copy(update={"shape": (count, *value.type.shape)}), value.level)
                elif site.list_count is None:
                    problem(node, ProblemCode.TYPE_MISMATCH, "Choose an item from this list.", at)
                    return None
                elif site.list_count != count:
                    problem(node, ProblemCode.LIST_COUNT, "The lists must have the same count.", at)
                    return None
                else:
                    value = TypedNode(value.type, value.level, implicit_item=True)
        else:
            key = node.function if isinstance(node, CallValue) else node.family
            function = functions.resolve(key)
            if function is None:
                code = (
                    ProblemCode.PLUGIN_MISSING
                    if key in missing_functions or "." in key
                    else ProblemCode.UNKNOWN_FUNCTION
                )
                reason = range_refusal(node.args) if key == "range" else f"Expression function {key!r} is unavailable."
                problem(node, code, reason, at)
                return None
            info = function.info
            if site.structural and info.random:
                problem(
                    node,
                    ProblemCode.STRUCTURE,
                    "A structural field takes Value, Sweep, Formula.",
                    at,
                )
                return None
            if info.analysis and not site.analysis:
                problem(node, ProblemCode.STRUCTURE, f"{key} is read only in a Compute's formula.", at)
                return None
            if isinstance(node, DrawValue) != (info.display_class == FunctionClass.DRAW):
                problem(node, ProblemCode.STRUCTURE, f"{key!r} has the wrong expression form.", at)
                return None
            kwargs = node.kwargs if isinstance(node, CallValue) else {}
            if (
                not info.min_args <= len(node.args)
                or info.max_args is not None
                and len(node.args) > info.max_args
            ):
                problem(node, ProblemCode.ARITY, f"Expected {info.signature}.", at)
                return None
            if unknown := kwargs.keys() - set(info.keywords):
                problem(
                    node, ProblemCode.ARITY, f"Unknown arguments {sorted(unknown)} for {key!r}.", at
                )
                return None
            if record and reusable:
                if function.bind is not None:
                    syntax_sensitive[at] = function.binding_value_argument
                if key == "index":
                    indexes.add(at)
            if isinstance(node, CallValue) and function.bind is not None:
                bound = function.bind(function, node)
                if isinstance(bound, SignatureError):
                    problem(node, bound.code, bound.reason, (*at, *bound.path))
                    return None
                function, node = bound
                info = function.info
                if record:
                    calls[at[len(path) :]] = bound
                kwargs = node.kwargs
            implicit = tuple(
                name for name in info.implicit_names if name != "T" or "over" not in kwargs
            )
            if absent := set(implicit) - by_name.keys():
                problem(
                    node,
                    ProblemCode.OUT_OF_SCOPE,
                    f"{key!r} requires {', '.join(sorted(absent))} here.",
                    at,
                )
                return None
            for name in implicit:
                expected = info.implicit_names[name]
                if not expected.accepts(by_name[name].type):
                    problem(
                        node,
                        ProblemCode.TYPE_MISMATCH,
                        f"{key!r} requires {name} as {expected}.",
                        at,
                    )
                    return None
            known = tuple(known_dimension(arg) for arg in node.args)
            hints, named_hints = (
                function.argument_context(OperandHint(dimension, requested), known, tuple(kwargs))
                if function.argument_context is not None
                else ((OperandHint(dimension, requested),) * len(node.args), {})
            )
            list_item = None
            list_index = key == "index" and isinstance(source := node.args[0], NameValue) and source.reference in lists
            if list_index:
                count = lists[source.reference]
                item = node.args[1]
                if isinstance(item, NameValue) and item.reference == "i" and site.repeat_count is not None:
                    if site.repeat_count != count:
                        problem(node, ProblemCode.LIST_COUNT, "The list and repeat must have the same count.", at)
                        return None
                elif not (isinstance(item, SequenceValue) or isinstance(item, NameValue) and item.reference == "i"):
                    try:
                        list_item = structural_integer(item)
                    except ValueError as error:
                        reason = f"A list item must be an integer expression or i. {error}"
                        code = ProblemCode.TYPE_MISMATCH if isinstance(item, LiteralValue) else ProblemCode.STRUCTURE
                        problem(item, code, reason, (*at, "args", 1))
                        return None
                    if not 0 <= list_item < count:
                        problem(item, ProblemCode.LIST_COUNT, f"The list has {count} items.", (*at, "args", 1))
                        return None
            positional = []
            for i, (arg, hint) in enumerate(zip(node.args, hints, strict=True)):
                address = (*at, "args", i)
                if isinstance(arg, SequenceValue) and (key in ("choice", "vector") or key == "index" and i == 1):
                    typed = sequence_operand(arg, address, hint, indices=key == "index")
                elif i == 1 and list_item is not None:
                    typed = TypedNode(ValueType(base=ValueBase.INTEGER), Level.RUN, static_integer=list_item)
                    if record:
                        checked[address[len(path) :]] = typed
                else:
                    typed = visit(arg, address, hint.dimensions, hint.base, indexed=key == "index" and i == 0)
                positional.append(typed)
            named = {
                name: visit(child, (*at, "kwargs", name), hint.dimensions, hint.base)
                for name, child in kwargs.items()
                for hint in (named_hints.get(name, OperandHint()),)
            }
            if any(item is None for item in (*positional, *named.values())):
                return None
            arguments = tuple(item for item in positional if item is not None)
            keywords = {name: item for name, item in named.items() if item is not None}
            if key not in ("eq", "ne") and (text := next(
                (i for i, item in enumerate(arguments) if item.type.base == ValueBase.TEXT), None,
            )) is not None:
                problem(node.args[text], ProblemCode.TYPE_MISMATCH, "Text is only compared, with == or !=.",
                        (*at, "args", text))
                return None
            member_count = sum(item.sequence.count if item.sequence is not None else 1 for item in arguments)
            if isinstance(node, DrawValue) and node.weights is not None and (
                key != "choice" or len(node.weights) != member_count or not any(node.weights)
            ):
                problem(
                    node, ProblemCode.STRUCTURE,
                    "Choice needs one weight per entry and at least one positive weight.", (*at, "weights"),
                )
                return None
            inferred = function.infer(
                tuple(item.type.model_copy(update={"shape": ()}) if item.sequence is not None else item.type
                      for item in arguments),
                {name: item.type for name, item in keywords.items()},
            )
            if isinstance(inferred, SignatureError):
                problem(node, inferred.code, inferred.reason, (*at, *inferred.path))
                return None
            if not node.args and dimension is not None and function.result_dimensions is not None \
                    and function.result_dimensions(()) is None:
                # A constant with no unit of its own, such as NaN, takes the unit of the value beside it.
                inferred = inferred.model_copy(update={"dimensions": dimension})
            if key == "vector" and inferred.shape[0] != member_count:
                inferred = inferred.model_copy(update={"shape": (member_count, *inferred.shape[1:])})
            if key == "index" and (indices := arguments[1].sequence) is not None:
                last = indices.first if indices.count == 1 else indices.last
                count = arguments[0].type.shape[0]
                if count is not None and (
                    min(indices.first, last) < (0 if list_index else -count) or max(indices.first, last) >= count
                ):
                    problem(node.args[1], ProblemCode.LIST_COUNT, f"The array has {count} items.", (*at, "args", 1))
                    return None
                inferred = inferred.model_copy(update={"shape": (indices.count, *inferred.shape)})
            level = max(
                (
                    info.level,
                    *(item.level for item in arguments),
                    *(item.level for item in keywords.values()),
                    *(by_name[name].level for name in implicit),
                )
            )
            if isinstance(node, DrawValue):
                limit = Level.TRIAL if node.per == "trial" else Level.RUN
                if level > limit:
                    problem(
                        node,
                        ProblemCode.LEVEL_TOO_FINE,
                        f"A per-{node.per} draw has a finer-level input.",
                        at,
                    )
                    return None
                level = limit
            value = TypedNode(inferred, level)
        if record:
            checked[at[len(path) :]] = value
        return value

    def sequence_operand(node: SequenceValue, at: NodePath, hint: OperandHint, *, indices: bool) -> TypedNode | None:
        try:
            sequence = sequence_definition(node)
        except (ValueError, OverflowError) as error:
            problem(node, ProblemCode.STRUCTURE, str(error), at)
            return None
        whole = sequence.whole
        if sequence.unit == "st" and not whole:
            problem(node, ProblemCode.STRUCTURE, "A sequence member in steps must be a whole number.", at)
            return None
        if indices and (not whole or sequence.unit is not None):
            problem(node, ProblemCode.STRUCTURE, "An index sequence requires unitless whole numbers.", at)
            return None
        base = ValueBase.INTEGER if whole and hint.base != ValueBase.REAL else ValueBase.REAL
        dimensions = UNITS[sequence.unit].dimensions if sequence.unit is not None else hint.dimensions or DIMENSIONLESS
        typed = TypedNode(ValueType(base=base, shape=(sequence.count,), dimensions=dimensions), Level.RUN, sequence=sequence)
        if record:
            checked[at[len(path) :]] = typed
        return typed

    def run(tree: Expression, *, collect: bool = True) -> Checked | tuple[Problem, ...]:
        nonlocal record
        record = collect
        problems.clear()
        expected = site.expected
        root = visit(tree, path, expected.dimensions if expected else None, expected.base if expected else None)
        if root is not None:
            if expected is not None and not expected.accepts_shape_and_base(root.type):
                problem(
                    tree,
                    ProblemCode.TYPE_MISMATCH,
                    f"Expected {expected.base} {expected.shape}.",
                    path,
                )
            elif expected is not None and root.type.dimensions != expected.dimensions:
                problem(
                    tree,
                    ProblemCode.UNIT_MISMATCH,
                    "Expression dimensions differ from the site's dimensions.",
                    path,
                )
            elif expected is not None and not expected.accepts_space(root.type):
                problem(
                    tree,
                    ProblemCode.TYPE_MISMATCH,
                    f"Expected {expected.space} space, got {root.type.space} space.",
                    path,
                )
            if root.level > site.finest:
                problem(
                    tree,
                    ProblemCode.LEVEL_TOO_FINE,
                    f"This site accepts at most {site.finest.name.lower()} values.",
                    path,
                )
        if problems:
            return tuple(problems)
        assert root is not None
        return Checked(tree, root, MappingProxyType(checked), MappingProxyType(calls)) if collect else ()

    @cache
    def insensitive(at: NodePath) -> bool:
        for depth in range(0, len(at), 2):
            ancestor = at[:depth]
            if ancestor in syntax_sensitive and at[depth : depth + 2] != (
                "args", syntax_sensitive[ancestor]
            ):
                return False
            if depth == len(at) - 2 and ancestor in indexes:
                return False
        return True

    def local(before: Expression, after: Expression, at: NodePath) -> bool | None:
        """Decide an edit when the unchanged ancestors receive the same dimension and type."""
        nonlocal record
        if not insensitive(at):
            return None
        if at not in contexts or known_dimension(before) != known_dimension(after):
            return None
        dimension, requested, indexed = contexts[at]
        problems.clear()
        record = False
        value = visit(after, at, dimension, requested, indexed=indexed)
        if value is None:
            return False
        return True if value == checked[at] else None

    return run, local, insensitive


def _reference_label(reference: str) -> str:
    """A reference is a plain name or the canonical text of a Model address."""
    return ModelAddress.from_text(reference).label() if reference.startswith("{") else reference
