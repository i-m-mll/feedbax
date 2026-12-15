"""Lower a step's Set placements to one Model and the Task signals that switch it."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property

from pydantic import JsonValue
from pydantic_core import to_json

from feedbax._recent import Recent
from feedbax.component_registry import ComponentRegistry
from feedbax.compiler.model_attachment import resolve_effective_model
from feedbax.contracts.identity import content_key, read_payload, shared_by_content
from feedbax.contracts.stored_members import scoped_set_member_id
from feedbax.contracts.expression_registry import FunctionRegistry
from feedbax.contracts.expression_storage import lower_expression, rename_expression_references
from feedbax.contracts.expression_text import ParsedField, parse_stored_expression, print_stored_expression, resolve_expression
from feedbax.contracts.expression_values import (
    CallValue, DrawValue, Expression, Level, LiteralValue, NameValue, Problem, ProblemCode, ScopedValue, Site,
    ValueBase, ValueType, walk,
)
from feedbax.contracts.member_family import ExpandedFamilyMember, FamilyProblem, expand_members, named_index_literals
from feedbax.contracts.model_address import (
    AttachmentElement, AttachmentOwner, ComponentElement, GraphElement, ModelElement, ComponentPortAddress, ComponentPortEnd, FieldElement,
    InputBoundaryEnd, ModelAddress, PortElement, SignalSource, WireElement,
)
from feedbax.contracts.model_attachment import SetField
from feedbax.contracts.model_document import (
    CompositeComponent, DelayInitialTask, DelayInitialWire, GraphInterior, InterventionAttachment, LeafComponent, ModelDocument,
    ModelPortAttachments, ModelWire,
    SignalInput, SignalType,
)
from feedbax.contracts.project_storage import apply_document_differences
from feedbax.contracts.project import Document, SetDocumentValue, json_pointer_parts
from feedbax.contracts.project_sweep import (
    CooccurringSetTrials, ListedSetTrials, SetTrialSampling, TrialSetField,
)
from feedbax.contracts.set_document import TRAINING_SET_PROBLEM, SetEntry, composed_set
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID, StoredModelDocument, authored_model_payload
from feedbax.contracts.task_document import (
    Cell, Link, SetEntryRef, SetMemberCoordinates, SetVariableChoices, Signal, TaskAdditions, TaskDocument, ValidationTrialKeys,
    Variable, add_to_task,
)
from feedbax.contracts.window import Window


@dataclass
class TaskFieldLabels:
    """Presentation metadata from Task lowering, carried separately from execution documents."""

    variables: dict[str, str] = field(default_factory=dict)
    signals: dict[str, str] = field(default_factory=dict)
    interventions: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TrialSwitchRefusal:
    """A part of the Model that an entry changes in a way one compiled run cannot switch per trial."""

    address: ModelAddress
    reason: str


class SetFieldProblem(ValueError):
    def __init__(
        self, axis: str, set_name: str, entry: str | None, reason: str, *,
        condition: bool = False, member_path: tuple[str, ...] = (),
    ):
        self.axis = axis
        self.set_name = set_name
        self.entry = entry
        self.condition = condition
        self.member_path = member_path
        super().__init__(reason)



def _call(function: str, *args: Expression) -> CallValue:
    return CallValue(function=function, args=args)


def _component_port(component: str, port: str) -> ComponentPortEnd:
    return ComponentPortEnd(owner="component", component=component, port=port)


_BOOL = ValueType(base=ValueBase.BOOLEAN)
_INT = ValueType(base=ValueBase.INTEGER)



def _entry_model_references(value, path: tuple[str, ...], refs: Mapping[str, str]):
    """Bind references within the authored Model values contributed by a single Set entry."""
    if (
        len(path) >= 5 and path[-5:-3] == ("window", "spans")
        and path[-3].isdigit() and path[-2] in {"start", "end", "at"} and path[-1] == "offset"
        and type(value) in (bool, int, float, str)
    ):
        parsed = parse_stored_expression(value)
        if isinstance(parsed, ParsedField):
            return print_stored_expression(rename_expression_references(parsed.value, refs))
    if isinstance(value, dict):
        if value.get("kind") == "task" and isinstance(variable := value.get("variable"), str) and variable in refs:
            return value | {"variable": refs[variable]}
        return {key: _entry_model_references(item, (*path, key), refs) for key, item in value.items()}
    if isinstance(value, list):
        return [_entry_model_references(item, (*path, str(index)), refs) for index, item in enumerate(value)]
    return value


def trial_set_condition_site(variables: tuple[ScopedValue, ...]) -> Site:
    return Site(expected=_BOOL, finest=Level.TRIAL, names=variables, structural=True)


def resolve_trial_set_condition(
    expression: Expression, sampling: SetTrialSampling, site: Site, functions: FunctionRegistry,
) -> ParsedField[Expression] | tuple[Problem, ...]:
    if isinstance(sampling, ListedSetTrials):
        return (Problem(code=ProblemCode.STRUCTURE, reason="A trial condition needs Weighted or Co-occurring sampling."),)
    parsed = resolve_expression(expression, site, functions)
    if isinstance(parsed, tuple):
        return parsed
    names = {item.id for item in site.names}
    problems = []
    for path, node in walk(parsed.value):
        if isinstance(node, NameValue) and node.reference not in names:
            problems.append(Problem(
                code=ProblemCode.UNKNOWN_NAME, reason=f"Task variable {node.reference!r} is not in scope for this condition.",
                path=path, span=parsed.spans.get(path),
            ))
        elif isinstance(node, DrawValue) or (
            isinstance(node, CallValue) and (function := functions.resolve(node.function)) and function.info.random
        ):
            problems.append(Problem(
                code=ProblemCode.OUT_OF_SCOPE,
                reason="A trial condition can read sampled Task variables and cannot make its own draw.",
                path=path, span=parsed.spans.get(path),
            ))
    return tuple(problems) if problems else parsed


def _entry_label(entry: str, variable: str) -> str:
    return f"{entry} · {variable}"


ENTRY_MODELS: Recent[tuple, tuple[ModelDocument, tuple[Link, ...]]] = Recent(4096)
"""A Set entry's Model and the Task links it leaves, by the Model it changes and the entry's own changes."""
ENTRY_SCOPES: Recent[tuple, tuple[TaskAdditions, dict[str, str]]] = Recent(4096)
"""A Set entry's Task additions, scoped to its axis and entry, by the Set's content and the entry's key in it."""
EXPANDED_SETS: Recent[bytes, tuple[ExpandedFamilyMember[SetEntry], ...]] = Recent(256)
"""A Set's entries with each family expanded to its members, by the Set's content."""


def _entry_scope(
    axis: str, entry: str, set_key: bytes, source: SetEntry, shared_labels: frozenset[str],
) -> tuple[TaskAdditions, dict[str, str]]:
    key = (axis, entry, set_key, shared_labels)
    if (scoped := ENTRY_SCOPES.get(key)) is None:
        scoped = _scoped_entry(axis, entry, source, shared_labels)
        ENTRY_SCOPES.put(key, scoped)
    return scoped


def _scoped_entry(
    axis: str, entry: str, source: SetEntry, shared_labels: frozenset[str],
) -> tuple[TaskAdditions, dict[str, str]]:
    additions = source.lower()
    refs = {variable.id: scoped_set_member_id(axis, entry, variable.id) for variable in additions.task_variables}

    def bind(variable: Variable) -> Variable:
        label = _entry_label(entry, variable.name)
        return variable.model_copy(update={
            "id": refs[variable.id], "name": f"{axis} · {label}" if label in shared_labels else label,
            "value": rename_expression_references(variable.value, refs),
            "count": rename_expression_references(variable.count, refs) if variable.count is not None else None,
        })

    return TaskAdditions(
        task_variables=tuple(map(bind, additions.task_variables)),
        task_links=tuple(link.model_copy(update={"variable": refs.get(link.variable, link.variable)})
                         for link in additions.task_links),
    ), refs


def _attachment_links(
    model: ModelDocument, links: tuple[Link, ...], components: ComponentRegistry,
) -> tuple[ModelDocument, tuple[Link, ...]]:
    writes, remaining = [], []
    for link in links:
        try:
            address = ModelAddress.from_text(link.model_field)
        except ValueError:
            remaining.append(link)
            continue
        at = address.element
        if isinstance(at, FieldElement) and isinstance(at.parent, AttachmentElement):
            if at.path[0] == "operands":
                address = address.model_copy(update={"element": at.model_copy(update={"path": at.path[:2]})})
                writes.append(SetField(op="set_field", address=address, value={"kind": "task", "variable": link.variable}))
                continue
            if at.path[0] == "window":
                value = NameValue(reference=link.variable).model_dump(mode="json")
                writes.append(SetField(op="set_field", address=address, value=value))
                continue
        remaining.append(link)
    return resolve_effective_model(model, components, tuple(writes)), tuple(remaining)


class MissingTaskVariable(ValueError):
    """A Model's intervention reads a variable that its Task lacks."""


type SetOrigins = dict[tuple[str, str], tuple[str, ...]]
"""Where a Task member the Sets in trials generate was authored: a ``("variables", id)`` or ``("links", field)`` of the
lowered Task, to its path from the step's root."""

type _Owner = str | InputBoundaryEnd | ComponentPortEnd
"""What carries an attachment chain: a wire by its id, or a source port (a Model input or a component output)."""


@dataclass(frozen=True)
class _Alternative:
    axis: str
    set_name: str
    entry: str
    predicate: Expression
    cooccurring: bool
    origin: SignalSource
    """Where the entry's chain reads from: the owner's source, or another one for a rewired wire."""
    chain: tuple
    source: str = ""
    """The authored entry the alternative's generated entry expands, for a Set entry's."""
    label: str | None = None

    def problem(self, reason: str) -> SetFieldProblem:
        return SetFieldProblem(self.axis, self.set_name, self.entry, reason)


class _Union:
    def __init__(
        self, model: ModelDocument, task: TaskDocument, registry: ComponentRegistry, *,
        scope: tuple[str, ...] = (), shared_entry_labels: frozenset[str] = frozenset(),
        labels: TaskFieldLabels | None = None, refusals: list[TrialSwitchRefusal] | None = None,
    ):
        self.model = model
        self.refusals = refusals
        """Where refusals of a switch are collected instead of raised, for stating every change's verdict."""
        self.task = task
        self.registry = registry
        self.scope = scope
        self.shared_entry_labels = shared_entry_labels
        self.labels = labels
        self.variables = list(task.variables)
        self.listed_entry_variables: list[str] = []
        self.signals = list(task.signals)
        self.links = list(task.links)
        self.inputs = list(model.ports.inputs)
        self.components = dict(model.interior.components)
        self.wires = dict(model.interior.wires)
        self.port_attachments = model.interior.attachments
        self.children: dict[str, _Union] = {}
        self.alternatives: dict[_Owner, list[_Alternative]] = defaultdict(list)
        self.conditions: dict[str, tuple[str, ...]] = {}
        self.origins: SetOrigins = {}
        self.curl_activation: dict[str, tuple[bool, list[Expression]]] = {}

    def refuse(self, at: ModelElement, problem: SetFieldProblem) -> None:
        if self.refusals is None:
            raise problem
        self.refusals.append(TrialSwitchRefusal(ModelAddress(composites=self.scope, element=at), str(problem)))

    @cached_property
    def _model_key(self) -> bytes:
        return content_key(self.model)

    @cached_property
    def _authored_model(self) -> dict[str, JsonValue]:
        return authored_model_payload(self.model, self.registry)

    def variable(
        self, id: str, value_type: ValueType, value: Expression, *, choices: SetVariableChoices | None = None,
        label: str | None = None,
    ) -> NameValue:
        if any(var.name == id or var.id == id for var in self.variables):
            raise ValueError(f"Task variable {id!r} is already in use.")
        self.variables.append(Variable(id=id, name=id, type=value_type, value=value, set_choices=choices))
        if self.labels is not None and label is not None:
            self.labels.variables[id] = label
        return NameValue(reference=id)

    def gate(
        self, alt: _Alternative, gate_id: str, window: Window | None, address: ModelAddress | None,
        label: str | None,
    ) -> InputBoundaryEnd:
        first, last = self.task.epochs[0].id, self.task.epochs[-1].id
        self.signals.append(Signal(
            id=gate_id, name=gate_id, type=_BOOL, absent=LiteralValue(value=False), window=window,
            intervention=address.to_text() if window is not None and address is not None else None,
            set_entry=SetEntryRef(axis=alt.axis, entry=alt.source) if window is not None and alt.axis else None,
            cells=(Cell(id=gate_id, first_epoch=first, last_epoch=last, value=alt.predicate),),
        ))
        if self.labels is not None and label is not None:
            self.labels.signals[gate_id] = f"{label} · Active"
            if window is not None:
                self.labels.interventions[gate_id] = label
        self.inputs.append(SignalInput(id=gate_id, name=gate_id, type=SignalType(base="bool", shape=())))
        return InputBoundaryEnd(owner="inputs", port=gate_id)

    def operands(self, attachment: InterventionAttachment, context: str) -> InterventionAttachment:
        operands = dict(attachment.operands)
        for key, operand in operands.items():
            if not isinstance(operand, DelayInitialTask):
                continue
            reference = operand.variable
            variable = next((variable for variable in self.variables if variable.id == reference), None)
            if variable is None:
                raise MissingTaskVariable(f"An intervention reads Task variable {reference!r}, which the Task does not have.")
            id = scoped_set_member_id(*self.scope, context, attachment.id, key)
            self.signals.append(Signal(
                id=id, name=id, type=variable.type,
                cells=(Cell(id=id, first_epoch=self.task.epochs[0].id, last_epoch=self.task.epochs[-1].id,
                            value=NameValue(reference=reference)),),
            ))
            self.inputs.append(SignalInput(
                id=id, name=id, type=SignalType(base=variable.type.base.value, shape=variable.type.shape),
            ))
            if self.labels is not None and (label := self.labels.variables.get(reference)) is not None:
                self.labels.signals[id] = label
            operands[key] = DelayInitialWire(kind="wire", source=InputBoundaryEnd(owner="inputs", port=id))
        return attachment.model_copy(update={"operands": operands}) if operands != attachment.operands else attachment

    def added_components(self, alt: _Alternative, variant: GraphInterior, added_wires: set[str]):
        nominal = self.model.interior
        added_nodes = variant.components.keys() - nominal.components.keys()
        for node in added_nodes:
            component = variant.components[node]
            at = ComponentElement(kind="component", id=node)
            if not isinstance(component, LeafComponent) or component.type != "feedbax.CurlField":
                self.refuse(at, alt.problem(f"Added component {node!r} has no qualified trial switch."))
            elif node in self.components and self.components[node] != component:
                self.refuse(at, alt.problem(f"Added component {node!r} conflicts with another entry."))
            else:
                self.components[node] = component
        for id in added_wires:
            wire = variant.wires[id]
            at = WireElement(kind="wire", id=id)
            if not isinstance(wire.target, ComponentPortEnd) or wire.target.component not in added_nodes:
                self.refuse(at, alt.problem(f"Added wire {id!r} does not feed a switchable added component."))
            elif id in self.wires and self.wires[id] != wire:
                self.refuse(at, alt.problem(f"Added wire {id!r} conflicts with another entry."))
            else:
                self.wires[id] = wire

    def entry(
        self, axis: str, placement: TrialSetField, set_key: bytes, entry: str, predicate: Expression,
        authored: SetEntry, source: str, label: str,
    ) -> None:
        set_name = placement.axis.set
        cooccurring = isinstance(placement.sampling, CooccurringSetTrials)
        try:
            additions, refs = _entry_scope(axis, entry, set_key, authored, self.shared_entry_labels)
            if self.labels is not None:
                self.labels.variables.update({
                    refs[key]: _entry_label(label, variable.label) for key, variable in authored.task_variables.items()
                })
            differences = {
                path: difference.model_copy(update={
                    "value": _entry_model_references(difference.value, json_pointer_parts(path), refs),
                })
                if isinstance(difference, SetDocumentValue) else difference
                for path, difference in authored.differences.items()
            }
            key = (self.registry, self._model_key, content_key((differences, additions.task_links)))
            if (shared := ENTRY_MODELS.get(key)) is None:
                variant = self.model
                if differences:
                    variant = read_payload(
                        StoredModelDocument,
                        apply_document_differences(STORED_MODEL_DOCUMENT_SCHEMA_ID, self._authored_model, differences),
                    ).lower(self.registry)
                shared = _attachment_links(variant, additions.task_links, self.registry)
                ENTRY_MODELS.put(key, shared)
            variant, links = shared
            for link in links:
                self.origins["links", link.model_field] = (
                    "set_fields", axis, "entries", source or entry, "task_links",
                    ModelAddress.from_text(link.model_field).to_authored_text(),
                )
            task = add_to_task(
                self.task.model_copy(update={"variables": tuple(self.variables), "links": tuple(self.links)}),
                (additions.model_copy(update={"task_links": links}),),
            )
            self.variables[:] = task.variables
            self.links[:] = task.links
            if isinstance(placement.sampling, ListedSetTrials):
                self.listed_entry_variables.extend(refs.values())
        except ValueError as error:
            raise SetFieldProblem(axis, set_name, entry, str(error)) from error
        self.switch_model(variant, axis, set_name, entry, predicate, cooccurring, source, label)

    def switch_model(
        self, variant: ModelDocument, axis: str, set_name: str, entry: str, predicate: Expression,
        cooccurring: bool, source: str, label: str,
    ) -> None:
        problem = SetFieldProblem(axis, set_name, entry, "The entry has no qualified trial switch for its Model changes.")
        for name in sorted(ModelDocument.model_fields.keys() - {"interior"}):
            if getattr(variant, name) != getattr(self.model, name):
                self.refuse(FieldElement(kind="field", parent=GraphElement(kind="graph"), path=(name,)), problem)
        self.switch_interior(variant.interior, axis, set_name, entry, predicate, cooccurring, source, label)

    def child_union(self, name: str, child: CompositeComponent) -> _Union:
        """Share the Task signals and links each graph contributes with the root."""
        if name not in self.children:
            model = self.model.model_copy(update={"interior": child.interior, "ports": child.ports})
            union = _Union(
                model, self.task, self.registry, scope=(*self.scope, name), labels=self.labels, refusals=self.refusals,
            )
            union.variables, union.signals, union.links = self.variables, self.signals, self.links
            self.children[name] = union
        return self.children[name]

    def switch_interior(
        self, after: GraphInterior, axis: str, set_name: str, entry: str, predicate: Expression,
        cooccurring: bool, source: str, label: str,
    ) -> None:
        before = self.model.interior

        def alternative(origin: SignalSource, chain: tuple) -> _Alternative:
            return _Alternative(axis, set_name, entry, predicate, cooccurring, origin, chain, source, label)

        changes: dict[_Owner, _Alternative] = {}
        for id, wire in after.wires.items():
            if id in before.wires and before.wires[id] != wire:
                if before.wires[id].target != wire.target:
                    self.refuse(WireElement(kind="wire", id=id), SetFieldProblem(
                        axis, set_name, entry, f"Wire {id!r} changes its target, which has no qualified trial switch.",
                    ))
                    continue
                changes[id] = alternative(wire.source, wire.attachments)

        def port_changes(old: ModelPortAttachments, new: ModelPortAttachments, end: Callable[[str], SignalSource]):
            for port in old.sources.keys() | new.sources.keys():
                if (chain := new.sources.get(port, ())) != old.sources.get(port, ()):
                    changes[end(port)] = alternative(end(port), chain)
            return new.model_copy(update={"sources": old.sources})

        added = after.wires.keys() - before.wires.keys()
        stable = after.model_copy(update={
            "wires": before.wires, "components": before.components,
            "attachments": port_changes(
                before.attachments, after.attachments, lambda port: InputBoundaryEnd(owner="inputs", port=port),
            ),
        })
        unswitched = SetFieldProblem(axis, set_name, entry, "The entry has no qualified trial switch for its Model changes.")
        for id in before.wires.keys() - after.wires.keys():
            self.refuse(WireElement(kind="wire", id=id), unswitched)
        for name in sorted(type(before).model_fields.keys() - {"wires", "components"}):
            if getattr(stable, name) != getattr(before, name):
                self.refuse(FieldElement(kind="field", parent=GraphElement(kind="graph"), path=("interior", name)), unswitched)
        for id, node in before.components.items():
            other = after.components.get(id)
            if other is not None and other.attachments != node.attachments:
                other = other.model_copy(update={"attachments": port_changes(
                    node.attachments, other.attachments, lambda port, id=id: _component_port(id, port),
                )})
            if other == node:
                continue
            if (
                isinstance(node, CompositeComponent) and isinstance(node.interior, GraphInterior)
                and isinstance(other, CompositeComponent) and isinstance(other.interior, GraphInterior)
                and other.model_copy(update={"interior": node.interior}) == node
            ):
                self.child_union(id, node).switch_interior(
                    other.interior, axis, set_name, entry, predicate, cooccurring, source, label,
                )
            elif not self.switch_curl(id, node, other, predicate):
                self.refuse(ComponentElement(kind="component", id=id), SetFieldProblem(
                    axis, set_name, entry, f"Component {id!r} has no qualified trial switch for the change.",
                ))
        if after.components.keys() != before.components.keys() or added:
            if not changes:
                branch = SetFieldProblem(axis, set_name, entry, "The added branch has no existing wire it can switch.")
                for node in after.components.keys() - before.components.keys():
                    self.refuse(ComponentElement(kind="component", id=node), branch)
                for id in added:
                    self.refuse(WireElement(kind="wire", id=id), branch)
            else:
                self.added_components(next(iter(changes.values())), after, added)
        for owner, alt in changes.items():
            self.alternatives[owner].append(alt)

    def switch_curl(self, id, node, other, predicate: Expression) -> bool:
        if not isinstance(node, LeafComponent) or not isinstance(other, LeafComponent) or node.type != "feedbax.CurlField":
            return False
        base = node.fields.get("active", False)
        active = other.fields.get("active", False)
        if type(base) is not bool or type(active) is not bool:
            return False
        fields = {key: value for key, value in other.fields.items() if key != "active"}
        if "active" in node.fields:
            fields["active"] = base
        if other.model_copy(update={"fields": fields}) != node:
            return False
        if base == active:
            return True
        param = _component_port(id, "params_override")
        address = _curl_address(self.scope, id)
        if any(link.model_field == address for link in self.task.links) or any(
            wire.target == param for wire in self.model.interior.wires.values()
        ):
            return False
        _, selectors = self.curl_activation.setdefault(id, (base, []))
        selectors.append(predicate)
        return True

    def eligibility(
        self, axis: str, placement: TrialSetField, functions: FunctionRegistry, label: str | None,
    ) -> NameValue | None:
        if placement.condition is None:
            return None

        def refused(reason: str) -> SetFieldProblem:
            return SetFieldProblem(axis, placement.axis.set, None, reason, condition=True)

        scope = tuple(
            ScopedValue(id=var.id, name=var.name, type=var.type, level=Level.TRIAL)
            for var in self.task.variables
        )
        parsed = resolve_trial_set_condition(
            lower_expression(placement.condition), placement.sampling, trial_set_condition_site(scope), functions,
        )
        if isinstance(parsed, tuple):
            raise refused(parsed[0].reason)
        try:
            id = scoped_set_member_id("eligibility", axis, "condition")
            eligible = self.variable(id, _BOOL, parsed.value, label=f"{label} · Eligible" if label is not None else None)
        except ValueError as error:
            raise refused(str(error)) from error
        self.origins["variables", id] = ("set_fields", axis, "condition")
        return eligible

    def placement(
        self, axis: str, placement: TrialSetField, set_key: bytes, entries: Mapping[str, SetEntry],
        sources: Mapping[str, str], functions: FunctionRegistry, members: dict[str, SetMemberCoordinates],
        entry_labels: Mapping[str, str], axis_label: str | None,
    ):
        eligible = self.eligibility(axis, placement, functions, axis_label)

        def select(
            id: str, kind: ValueType, draw: DrawValue, none: bool | int, entries: tuple[str | None, ...],
            label: str | None,
        ) -> NameValue:
            value: Expression = draw
            if eligible is not None:
                value = _call("where", eligible, draw, LiteralValue(value=none))
                self.origins["variables", id] = ("set_fields", axis, "condition")
            return self.variable(id, kind, value, choices=SetVariableChoices(
                set=placement.axis.set, entries=entries, members=members,
            ), label=label)

        try:
            sample = placement.sampling
            by_id = tuple(entries)
            if not isinstance(sample, ListedSetTrials) and sample.weights.keys() - (entries.keys() | set(sources.values())):
                raise ValueError("Set sampling names an entry that the Set no longer has.")

            if isinstance(sample, ListedSetTrials):
                weights = (1.0,) * len(by_id)
                choices = tuple(range(1, len(by_id) + 1))
            elif isinstance(sample, CooccurringSetTrials):
                weights, choices = (), ()
            else:
                weights = (sample.weight_for(None), *(sample.weight_for(entry, family=sources[entry]) for entry in by_id))
                choices = tuple(range(len(by_id) + 1))
            if isinstance(sample, CooccurringSetTrials):
                gates = []
                for entry in by_id:
                    weight = sample.weight_for(entry, family=sources[entry])
                    if not (weight.off or weight.on):
                        raise SetFieldProblem(axis, placement.axis.set, sources[entry], "The switch has zero total parts.")
                    draw = DrawValue(
                        family="choice", args=(LiteralValue(value=False), LiteralValue(value=True)),
                        weights=(weight.off, weight.on),
                    )
                    gates.append(select(
                        scoped_set_member_id(axis, entry), _BOOL, draw, False, (None, entry),
                        f"{entries[entry].label} · Selected",
                    ))
            else:
                if not any(weights):
                    raise ValueError("The choice has zero total parts.")
                draw = DrawValue(
                    family="choice", args=tuple(LiteralValue(value=value) for value in choices), weights=weights,
                )
                selected = select(axis, _INT, draw, 0, (None, *by_id), axis_label)
                if isinstance(sample, ListedSetTrials):
                    self.conditions[selected.reference] = by_id
                gates = [_call("eq", selected, LiteralValue(value=index)) for index in range(1, len(by_id) + 1)]
        except SetFieldProblem:
            raise
        except ValueError as error:
            raise SetFieldProblem(axis, placement.axis.set, None, str(error)) from error
        for entry, gate in zip(by_id, gates, strict=True):
            try:
                self.entry(
                    axis, placement, set_key, entry, gate, entries[entry], sources[entry], entry_labels[sources[entry]],
                )
            except SetFieldProblem as error:
                if entry == sources[entry]:
                    raise
                raise SetFieldProblem(axis, placement.axis.set, sources[entry], f"{entry}: {error}") from error

    def route(
        self, id: str, source: SignalSource, chain, active_source: SignalSource, active_chain,
        alt: _Alternative, window: Window | None = None, address: ModelAddress | None = None,
        label: str | None = None,
    ) -> ComponentPortEnd:
        switch_id = scoped_set_member_id(id, alt.axis, alt.entry)
        gate_id = scoped_set_member_id(switch_id, "gate")
        self.components[switch_id] = LeafComponent(kind="leaf", name=switch_id, type="feedbax.Switch")
        self.wires[scoped_set_member_id(switch_id, "base")] = ModelWire(
            source=source, target=_component_port(switch_id, "false_input"), attachments=chain,
        )
        self.wires[scoped_set_member_id(switch_id, "entry")] = ModelWire(
            source=active_source, target=_component_port(switch_id, "true_input"), attachments=active_chain,
        )
        self.wires[scoped_set_member_id(switch_id, "control")] = ModelWire(
            source=self.gate(alt, gate_id, window, address, label or alt.label),
            target=_component_port(switch_id, "condition"),
        )
        return _component_port(switch_id, "output")

    def attach(
        self, id: str, source, chain, attachment: InterventionAttachment, alt: _Alternative, owner: AttachmentOwner,
    ):
        context = scoped_set_member_id(*self.scope, id, alt.axis, alt.entry, attachment.id)
        if chain:
            stem = scoped_set_member_id(context, "stem")
            self.components[stem] = LeafComponent(kind="leaf", name=stem, type="feedbax.Input")
            self.wires[stem] = ModelWire(source=source, target=_component_port(stem, "input"), attachments=chain)
            source = _component_port(stem, "output")
        segment = self.operands(attachment, context).model_copy(update={"window": None})
        address = ModelAddress(composites=self.scope, element=AttachmentElement(
            kind="attachment", parent=owner, id=attachment.id,
        ))
        label = None
        if self.labels is not None:
            members = tuple(dict.fromkeys(
                name for operand in attachment.operands.values() if isinstance(operand, DelayInitialTask)
                if (name := self.labels.variables.get(operand.variable)) is not None
            ))
            label = " · ".join(members) if members else alt.label or attachment.id
        return self.route(context, source, (), source, (segment,), alt, attachment.window, address, label)

    def owner_chain(self, owner: _Owner) -> tuple[SignalSource, tuple]:
        if isinstance(owner, str):
            wire = self.model.interior.wires[owner]
            return wire.source, wire.attachments
        if isinstance(owner, InputBoundaryEnd):
            return owner, self.port_attachments.sources.get(owner.port, ())
        return owner, self.components[owner.component].attachments.sources.get(owner.port, ())

    def owners(self) -> list[_Owner]:
        """Wires before ports, so that a port's chain precedes every chain on the wires leaving it."""
        wires = sorted(
            {owner for owner in self.alternatives if isinstance(owner, str)}
            | {id for id, wire in self.model.interior.wires.items() if _needs_task(wire.attachments)}
        )
        ports = {owner for owner in self.alternatives if not isinstance(owner, str)}
        ports |= {InputBoundaryEnd(owner="inputs", port=port)
                  for port, chain in self.port_attachments.sources.items() if _needs_task(chain)}
        ports |= {_component_port(name, port) for name, node in self.components.items()
                  for port, chain in node.attachments.sources.items() if _needs_task(chain)}
        return [*wires, *sorted(ports, key=lambda end: (end.owner, getattr(end, "component", ""), end.port))]

    def lower_chain(self, owner: _Owner) -> tuple[SignalSource, tuple]:
        """Insert each windowed or Set-switched intervention on the owner's chain; return the source and the rest."""
        alternatives = self.alternatives.get(owner, [])
        id = _owner_id(owner)
        if isinstance(owner, str):
            element = WireElement(kind="wire", id=owner)
        else:
            element = PortElement(kind="port", end=owner if isinstance(owner, InputBoundaryEnd) else ComponentPortAddress(
                owner="component", component=owner.component, port=owner.port, direction="output",
            ))
        source, base = self.owner_chain(owner)
        insertions = [_insertions(source, base, alt) for alt in alternatives]
        chain = base
        if all(item is not None for item in insertions):
            by_position = defaultdict(list)
            for alt, added in zip(alternatives, insertions, strict=True):
                for position, attachment in added:
                    by_position[position].append((alt, attachment))
            chain = ()
            for position in range(len(base) + 1):
                for alt, attachment in by_position[position]:
                    source = self.attach(id, source, chain, attachment, alt, element)
                    chain = ()
                if position < len(base):
                    attachment = base[position]
                    if isinstance(attachment, InterventionAttachment) and attachment.window is not None:
                        alt = _Alternative("", "", attachment.id, LiteralValue(value=True), False, source, ())
                        source = self.attach(id, source, chain, attachment, alt, element)
                        chain = ()
                    else:
                        if isinstance(attachment, InterventionAttachment):
                            attachment = self.operands(attachment, id)
                        chain = (*chain, attachment)
            return source, chain
        if len(alternatives) > 1 and (
            any(alt.cooccurring for alt in alternatives) or len({alt.axis for alt in alternatives}) != 1
        ):
            raise alternatives[-1].problem(f"{_owner_text(owner)} can be rewired by two entries in the same trial.")
        for alt in alternatives:
            if _has_window(base) or _has_window(alt.chain):
                raise alt.problem("A windowed attachment must be inserted without rewiring its wire.")
            context = scoped_set_member_id(*self.scope, id) if self.scope else id
            source = self.route(context, source, chain, alt.origin, alt.chain, alt)
            chain = ()
        return source, chain

    def lower_owner(self, owner: _Owner) -> None:
        if isinstance(owner, str):
            source, chain = self.lower_chain(owner)
            self.wires[owner] = self.model.interior.wires[owner].model_copy(update={"source": source, "attachments": chain})
            return
        readers = tuple(id for id, wire in self.wires.items() if wire.source == owner)
        source, chain = self.lower_chain(owner)
        if source != owner:
            if chain:
                out = scoped_set_member_id(*self.scope, _owner_id(owner), "source")
                self.components[out] = LeafComponent(kind="leaf", name=out, type="feedbax.Input")
                self.wires[out] = ModelWire(source=source, target=_component_port(out, "input"), attachments=chain)
                source = _component_port(out, "output")
            for key in readers:
                self.wires[key] = self.wires[key].model_copy(update={"source": source})
            chain = ()
        if isinstance(owner, InputBoundaryEnd):
            self.port_attachments = self.port_attachments.model_copy(update={
                "sources": self.port_attachments.sources | {owner.port: chain},
            })
        else:
            node = self.components[owner.component]
            self.components[owner.component] = node.model_copy(update={"attachments": node.attachments.model_copy(
                update={"sources": node.attachments.sources | {owner.port: chain}},
            )})

    def child_graphs(self):
        for name, child in tuple(self.components.items()):
            if not isinstance(child, CompositeComponent) or not isinstance(child.interior, GraphInterior):
                continue
            if name not in self.children and not _has_interventions(child):
                continue
            model = self.child_union(name, child).finish_model()
            self.components[name] = child.model_copy(update={"interior": model.interior, "ports": model.ports})
            for port in model.ports.inputs[len(child.ports.inputs):]:
                self.inputs.append(port)
                self.wires[scoped_set_member_id(*self.scope, name, port.id)] = ModelWire(
                    source=InputBoundaryEnd(owner="inputs", port=port.id), target=_component_port(name, port.id),
                )

    def finish_model(self) -> ModelDocument:
        for owner in self.owners():
            self.lower_owner(owner)
        self.child_graphs()
        model = self.model.model_copy(update={
            "ports": self.model.ports.model_copy(update={"inputs": tuple(self.inputs)}),
            "interior": self.model.interior.model_copy(update={
                "components": self.components, "wires": self.wires, "attachments": self.port_attachments,
            }),
        })
        for node, (base, selectors) in self.curl_activation.items():
            enabled = selectors[0]
            for selector in selectors[1:]:
                enabled = _call("or", enabled, selector)
            active = _call("not", enabled) if base else enabled
            variable = self.variable(
                scoped_set_member_id(*self.scope, node, "active"), _BOOL, active,
                label=f"{self.components[node].name} · Active",
            )
            self.links.append(Link(model_field=_curl_address(self.scope, node), variable=variable.reference))
        return model

    def finish(self) -> tuple[ModelDocument, TaskDocument]:
        model = self.finish_model()
        task = self.task.model_copy(update={
            "variables": tuple(self.variables), "signals": tuple(self.signals),
            "links": tuple(self.links),
        })
        return model, cross_set_validation_trials(task, self.conditions)


def _curl_address(scope: tuple[str, ...], component: str) -> str:
    return ModelAddress(composites=scope, element=FieldElement(
        kind="field", parent=ComponentElement(kind="component", id=component), path=("fields", "active"),
    )).to_text()


def cross_set_validation_trials(task: TaskDocument, conditions: Mapping[str, tuple[str, ...]]) -> TaskDocument:
    """Record the ordered listed selectors once for the entire fixed cohort."""
    if not conditions:
        return task
    return task.model_copy(update={"validation_set_axes": tuple(conditions)})


def _has_window(chain) -> bool:
    return any(isinstance(item, InterventionAttachment) and item.window is not None for item in chain)


def _owner_id(owner: _Owner) -> str:
    if isinstance(owner, str):
        return owner
    return scoped_set_member_id(owner.owner, getattr(owner, "component", ""), owner.port)


def _owner_text(owner: _Owner) -> str:
    if isinstance(owner, str):
        return f"Wire {owner!r}"
    if isinstance(owner, InputBoundaryEnd):
        return f"Input {owner.port!r}"
    return f"Output {owner.port!r} of component {owner.component!r}"


def _needs_task(attachments) -> bool:
    return any(
        isinstance(attachment, InterventionAttachment)
        and (attachment.window is not None or any(isinstance(operand, DelayInitialTask) for operand in attachment.operands.values()))
        for attachment in attachments
    )


def model_interventions(
    model: ModelDocument | CompositeComponent, scope: tuple[str, ...] = (),
):
    """The attachment addresses and operations authored on wires and source ports."""
    for name, wire in model.interior.wires.items():
        for item in wire.attachments:
            if isinstance(item, InterventionAttachment):
                yield ModelAddress(composites=scope, element=AttachmentElement(
                    kind="attachment", id=item.id, parent=WireElement(kind="wire", id=name),
                )), item
    for port, chain in model.interior.attachments.sources.items():
        for item in chain:
            if isinstance(item, InterventionAttachment):
                yield ModelAddress(composites=scope, element=AttachmentElement(
                    kind="attachment", id=item.id,
                    parent=PortElement(kind="port", end=InputBoundaryEnd(owner="inputs", port=port)),
                )), item
    for name, component in model.interior.components.items():
        for port, chain in component.attachments.sources.items():
            for item in chain:
                if isinstance(item, InterventionAttachment):
                    yield ModelAddress(composites=scope, element=AttachmentElement(
                        kind="attachment", id=item.id, parent=PortElement(
                            kind="port", end=ComponentPortAddress(
                                owner="component", component=name, direction="output", port=port,
                            ),
                        ),
                    )), item
        if isinstance(component, CompositeComponent):
            yield from model_interventions(component, (*scope, name))


def _has_interventions(model: ModelDocument | CompositeComponent) -> bool:
    return any(_needs_task((item,)) for _, item in model_interventions(model))


def _insertions(
    source: SignalSource, base: tuple, variant: _Alternative,
) -> list[tuple[int, InterventionAttachment]] | None:
    if source != variant.origin:
        return None
    position = 0
    added = []
    for item in variant.chain:
        if position < len(base) and item == base[position]:
            position += 1
        elif isinstance(item, InterventionAttachment):
            added.append((position, item))
        else:
            return None
    return added if position == len(base) else None


def lower_trial_sets(
    model: ModelDocument, task: TaskDocument, fields: Mapping[str, TrialSetField],
    read: Callable[[str], Document | None], components: ComponentRegistry, *, functions: FunctionRegistry,
    pair_listed_trials: bool = False, labels: TaskFieldLabels | None = None,
) -> tuple[ModelDocument, TaskDocument, SetOrigins]:
    model, links = _attachment_links(model, task.links, components)
    task = task.model_copy(update={"links": links}) if links != task.links else task
    placements = []
    names = Counter(variable.name for variable in task.variables)
    for axis, placement in sorted(fields.items()):
        if placement.axis.where is not None:
            raise SetFieldProblem(axis, placement.axis.set, None, "Trial Set placements apply to all runs of the step.")
        try:
            set_key, document = composed_set(read, placement.axis.set)
            authored = document.entries
            if (expanded := EXPANDED_SETS.get(set_key)) is None:
                expanded = tuple(expand_members(authored, unique_labels=True))
                EXPANDED_SETS.put(set_key, expanded)
        except FamilyProblem as error:
            coordinates = f" ({error.coordinates})" if error.coordinates else ""
            raise SetFieldProblem(
                axis, placement.axis.set, error.source_key, f"{error}{coordinates}", member_path=error.path,
            ) from error
        except ValueError as error:
            raise SetFieldProblem(axis, placement.axis.set, None, str(error)) from error
        if any(entry.training for entry in authored.values()):
            raise SetFieldProblem(axis, placement.axis.set, None, TRAINING_SET_PROBLEM)
        entries = {item.key: item.value for item in expanded}
        sources = {item.key: item.source_key for item in expanded}
        members = {}
        if isinstance(placement.sampling, ListedSetTrials):
            for item in expanded:
                if not item.coordinates:
                    continue
                rules = authored[item.source_key].over or {}
                family = {}
                for name, key in item.coordinates.items():
                    index = item.indices[name]
                    rule = rules[name]
                    if isinstance(rule, dict) and not named_index_literals(rule):
                        family[name] = key
                    else:
                        assert isinstance(index, LiteralValue)
                        family[name] = index
                members[item.key] = SetMemberCoordinates(entry=item.source_key, family=family)
        entry_labels = {key: entry.label for key, entry in authored.items()}
        document = read(placement.axis.set) if labels is not None and placement.axis.label is None else None
        axis_label = placement.axis.label or (document.label if document is not None else None)
        placements.append((axis, placement, set_key, entries, sources, members, entry_labels, axis_label))
        names.update(_entry_label(entry, variable.label) for entry, source in entries.items()
                     for variable in source.task_variables.values())

    union = _Union(
        model, task, components, shared_entry_labels=frozenset(name for name, count in names.items() if count > 1),
        labels=labels,
    )
    for axis, placement, set_key, entries, sources, members, entry_labels, axis_label in placements:
        union.placement(axis, placement, set_key, entries, sources, functions, members, entry_labels, axis_label)
    compiled_model, compiled_task = union.finish()
    if pair_listed_trials and union.conditions:
        keys = ValidationTrialKeys(identity="base_id", entry_variables=tuple(union.listed_entry_variables))
        compiled_task = compiled_task.model_copy(update={"validation_trial_keys": keys})
    return compiled_model, compiled_task, union.origins



def lower_trial_interventions(
    model: ModelDocument, task: TaskDocument, components: ComponentRegistry, *, labels: TaskFieldLabels | None = None,
) -> tuple[ModelDocument, TaskDocument]:
    base, links = _attachment_links(model, task.links, components)
    if not _has_interventions(base):
        return model, task
    paired = task.model_copy(update={"links": links}) if links != task.links else task
    return _Union(base, paired, components, labels=labels).finish()


type _Placed = tuple[ModelDocument, TaskDocument, SetOrigins, TaskFieldLabels | None]
PLACED: Recent[tuple, _Placed] = Recent(512)
"""Placements of Sets and interventions in trials, by the part of the Model that `place_in_trials` gives each."""


def place_in_trials(
    model: ModelDocument, task: TaskDocument, components: ComponentRegistry, *,
    functions: FunctionRegistry | None = None, labels: TaskFieldLabels | None = None,
    sets: tuple[Mapping[str, TrialSetField], Callable[[str], Document | None]] | None = None,
    pair_listed_trials: bool = False,
) -> tuple[ModelDocument, TaskDocument, SetOrigins]:
    """`lower_trial_sets`, or `lower_trial_interventions` without ``sets``, once for the Models that differ only in the
    fields of components that no entry of the Sets names."""
    fields, read = sets if sets is not None else ({}, None)
    named: frozenset[tuple[str, ...]] = frozenset()
    documents = []
    for axis, placement in sorted(fields.items()):
        assert read is not None
        try:
            set_key, document = composed_set(read, placement.axis.set)
        except ValueError:
            break  # The lowering states why the Set cannot be read.
        labelled = read(placement.axis.set) if labels is not None and placement.axis.label is None else None
        documents.append((set_key, labelled.label if labelled is not None else None))
        named |= frozenset(json_pointer_parts(path) for entry in document.entries.values() for path in entry.differences)
    part = _placed_part(model, named)
    key = (
        components, functions, content_key(part), content_key(task), content_key(fields), tuple(documents),
        None if labels is None else to_json(labels), sets is None, pair_listed_trials,
    )
    if (placed := PLACED.get(key)) is None:
        stated = None if labels is None else TaskFieldLabels(
            dict(labels.variables), dict(labels.signals), dict(labels.interventions),
        )
        if sets is None:
            placed = *lower_trial_interventions(part, task, components, labels=stated), {}, stated
        else:
            assert read is not None and functions is not None
            placed = *lower_trial_sets(
                part, task, fields, read, components, functions=functions, pair_listed_trials=pair_listed_trials,
                labels=stated,
            ), stated
        PLACED.put(key, placed)
    placed_model, placed_task, origins, stated = placed
    if labels is not None and stated is not None:
        labels.variables.update(stated.variables)
        labels.signals.update(stated.signals)
        labels.interventions.update(stated.interventions)
    return _with_fields(placed_model, part, model), placed_task, dict(origins)


_PARTS: Recent[tuple, ModelDocument] = Recent(512)


@shared_by_content(_PARTS)
def _placed_part(model: ModelDocument, named: frozenset[tuple[str, ...]]) -> ModelDocument:
    """``model`` with no fields in each causal component that no path of ``named`` reaches. A curl field keeps its own,
    whose activation an entry's links can switch."""
    def part(interior: GraphInterior, scope: tuple[str, ...]) -> GraphInterior:
        components = {}
        for name, component in interior.components.items():
            at = (*scope, "components", name)
            if isinstance(component, CompositeComponent):
                if isinstance(component.interior, GraphInterior):
                    component = component.model_copy(update={"interior": part(component.interior, (*at, "interior"))})
            elif component.fields and component.type != "feedbax.CurlField" and not any(
                path[:len(at)] == at[:len(path)] for path in named
            ):
                component = component.model_copy(update={"fields": {}})
            components[name] = component
        return interior.model_copy(update={"components": components})

    return model.model_copy(update={"interior": part(model.interior, ("interior",))})


def _with_fields(placed: ModelDocument, part: ModelDocument, model: ModelDocument) -> ModelDocument:
    """``placed``, lowered from ``part`` of ``model``, with the fields that ``part`` leaves out.

    A field the lowering wrote keeps what it wrote, so the check of the published Model's owners sees the change."""
    def restored(placed: GraphInterior, part: GraphInterior, whole: GraphInterior) -> GraphInterior:
        components = dict(placed.components)
        for name, component in whole.components.items():
            given, left = components[name], part.components[name]
            if isinstance(component, CompositeComponent):
                if isinstance(component.interior, GraphInterior):
                    components[name] = given.model_copy(update={
                        "interior": restored(given.interior, left.interior, component.interior),
                    })
            elif content_key(given) == content_key(left):
                components[name] = component
            elif component.fields and not left.fields:
                components[name] = given.model_copy(update={"fields": component.fields | given.fields})
        return placed.model_copy(update={"components": components})

    if content_key(placed) == content_key(part):
        return model
    return placed.model_copy(update={"interior": restored(placed.interior, part.interior, model.interior)})


def trial_switch_refusals(
    model: ModelDocument, variant: ModelDocument, registry: ComponentRegistry,
) -> tuple[TrialSwitchRefusal, ...]:
    """Each part of ``variant`` that differs from ``model`` in a way the trial lowering cannot switch per trial.

    The lowering applies the same test and refuses the entry on the first of them.
    """
    refusals: list[TrialSwitchRefusal] = []
    task = TaskDocument.model_construct(id="", variables=(), signals=(), links=(), epochs=())
    _Union(model, task, registry, refusals=refusals).switch_model(
        variant, "", "", "", LiteralValue(value=True), False, "", "",
    )
    return tuple(refusals)
