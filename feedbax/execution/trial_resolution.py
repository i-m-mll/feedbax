"""Compile a model, task document and objective through their shared boundary."""

from __future__ import annotations

from typing import TYPE_CHECKING

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from weakref import WeakValueDictionary

import jax
import numpy as np
from pydantic_core import to_json

from feedbax._recent import Recent
from feedbax.compiler.graph import (
    ExecutableGraph,
    GraphCompilationError,
    GraphDocument,
    GraphResolution,
    realize_graph,
    resolve_graph,
)
from feedbax.compiler.evaluated_model import EvaluatedGraph, evaluated_model, evaluated_origins
from feedbax.compiler.model_document import (
    LoweredModelDocument, ModelCompilationProblem, ResolvedModelInterface, drive_root_inputs, lower_model_document, model_input_prototypes,
    _signal_dtype,
)
from feedbax.compiler.model_document import declared_model_input_prototypes as declared_model_input_prototypes
from feedbax.compiler.model_reset import ModelResetField
from feedbax.compiler.model_signals import (
    ModelMeasureScope, ResolvedSignalLeaf, boundary_signal_port, model_measure_scope, wire_label,
)
from feedbax.compiler.resolution import ParameterResolutionError, ParameterResolutionErrors
from feedbax.contracts.retained_state import RetainedStateField, RetainedStateLayout
from feedbax.contracts.graph import GraphSpec
from feedbax.contracts.identity import content_key
from feedbax.component_registry import ComponentRegistry
from feedbax.contracts.artifact_custody import ArtifactBlobProvider
from feedbax.contracts.expression_values import Level, Problem, ProblemCode, ScopedValue, Site, ValueBase, ValueType
from feedbax.contracts.expression_units import UNITS
from feedbax.contracts.model_address import (
    ComponentElement, ComponentPortAddress, FieldElement, ModelAddress, OutputBoundaryEnd, PortElement,
)
from feedbax.contracts.model_attachment import is_trial_binding
from feedbax.contracts.model_document import GraphInterior, ModelDocument, SignalInput, SignalType
from feedbax.contracts.model_occurrence import graph_leaf_specs
from feedbax.contracts.model_values import component_model_facts
from feedbax.contracts.project import json_pointer_parts
from feedbax.contracts.rollout_dataset import RolloutModelOutput
from feedbax.contracts.task_document import TaskSource, PythonTaskSelection
from feedbax.contracts.trial_bindings import InputDriver, selected_signal_id
from feedbax.contracts.expression_registry import FunctionRegistry
from feedbax.objectives.document import ObjectiveDocument, ObjectiveExecutor, ObjectiveUse, compile_objective
from feedbax.runtime.graph import GraphTraceRequest, InitialOrderError
from feedbax.execution.trial_execution import TrialExecution, TrialModelOutput
from feedbax.tasks.document import TaskDocument, TrialSource, bind_task_inputs, compile_task, delay_initial_problems
from feedbax.tasks.registry import (
    PythonTaskRegistry,
    PythonTaskTemplate,
    resolve_python_task_instance,
)


def resolve_trial_objective(
    bound: ObjectiveDocument | None, producer: ObjectiveDocument | None,
) -> tuple[ObjectiveDocument | None, ObjectiveUse]:
    return (producer, ObjectiveUse.INHERITED) if bound is None else (bound, ObjectiveUse.TRAIN)


@dataclass(frozen=True)
class PreparedTrialExecution:
    executable: ExecutableGraph
    execution: TrialExecution
    objective: ObjectiveExecutor | None
    lowered: LoweredModelDocument
    task_source: TaskSource
    resolution: GraphResolution
    signal_scope: ModelMeasureScope
    retained_state: RetainedStateLayout
    rollout_outputs: tuple[RolloutModelOutput, ...]
    model: ModelDocument


@dataclass(frozen=True)
class ResolvedTrialExecution:
    graph: GraphResolution
    execution: TrialExecution
    objective: ObjectiveExecutor | None
    lowered: LoweredModelDocument
    task_source: TaskSource
    signal_scope: ModelMeasureScope
    retained_state: RetainedStateLayout
    rollout_outputs: tuple[RolloutModelOutput, ...]
    model: ModelDocument

    @property
    def retained_state_fields(self) -> tuple[RetainedStateField, ...]:
        return self.retained_state.fields

    def realize(
        self,
        *,
        initialization_key: jax.Array | None = None,
        artifact_provider: ArtifactBlobProvider | None = None,
    ) -> PreparedTrialExecution | tuple[Problem, ...]:
        try:
            executable = realize_graph(
                self.graph, initialization_key=initialization_key, artifact_provider=artifact_provider,
            )
        except GraphCompilationError as error:
            return _graph_problems(error, self.model)
        return PreparedTrialExecution(
            executable, self.execution, self.objective, self.lowered, self.task_source, self.graph,
            self.signal_scope, self.retained_state, self.rollout_outputs, self.model,
        )


@dataclass(frozen=True)
class TrialPair:
    document: ModelDocument
    """The Model the pair runs, with its root ports named by their keys where the pairing names them so."""
    model: ResolvedModelInterface
    task: TrialSource
    lowered: LoweredModelDocument
    prototypes: dict
    input_bindings: tuple[tuple[str, str], ...]
    problems: tuple[Problem, ...]
    task_source: TaskSource
    driven_defaults: tuple[tuple[str, np.ndarray], ...]
    paired_task: PairedTask | None = field(default=None, compare=False, repr=False)
    """The compiled Task `PAIRED_TASKS` keeps for the pair; None for a Python Task, which is compiled each time."""


def resolve_python_task(
    selection: PythonTaskSelection, registry: PythonTaskRegistry,
) -> PythonTaskTemplate | tuple[Problem, ...]:
    resolved = resolve_python_task_instance(selection, registry)
    return resolved if isinstance(resolved, tuple) else resolved.template()


def evaluation_conditions(task: TaskSource, registry: PythonTaskRegistry) -> tuple[str, ...]:
    if isinstance(task, TaskDocument):
        return task.condition_ids
    template = resolve_python_task(task, registry)
    if isinstance(template, tuple):
        raise ValueError(template[0].reason)
    return template.condition_ids


def _driven_defaults(
    driver: InputDriver, ports: Mapping[str, SignalInput], task_inputs: Mapping[str, ValueType],
    *, keyed_root_ports: bool,
) -> tuple[tuple[tuple[str, np.ndarray], ...], tuple[Problem, ...]]:
    defaults = []
    problems = []
    for key in driver.ports:
        port = ports.get(key)
        name = key if port is None or keyed_root_ports else port.name
        address = None if port is None else boundary_signal_port((), "inputs", port.id)
        if port is None:
            reason = f"{driver.label} drives Model input {key!r}, which the Model does not have."
        elif port.default is None:
            reason = f"{driver.label} drives Model input {port.name!r}, which needs a default for validation."
        elif name in task_inputs:
            reason = f"{driver.label} and the Task both drive Model input {port.name!r}."
        else:
            try:
                default = np.asarray(port.default.value, dtype=_signal_dtype(port.type.base))
            except (TypeError, ValueError, OverflowError):
                reason = f"{driver.label} drives Model input {port.name!r}, whose default does not fit its declared type."
            else:
                default.flags.writeable = False
                defaults.append((name, default))
                continue
        problems.append(Problem(code=ProblemCode.STRUCTURE, path=("method",), reason=reason, model_address=address))
    return tuple(defaults), tuple(problems)


if TYPE_CHECKING:
    from feedbax.compiler.set_fields import TaskFieldLabels


@dataclass(frozen=True)
class _PlacedDocuments:
    """A Model and Task with the trial's interventions placed, and the types of the signals between them."""

    document: ModelDocument
    """The Model as given, or as ``graph_override`` evaluated it, before anything is placed."""
    model: ModelDocument
    task: TaskSource
    template: PythonTaskTemplate | None
    signal_types: Mapping[str, ValueType]
    supplied_types: Mapping[str, ValueType]
    """By the name of each Model input that a Task signal supplies, the signal's type."""
    generated: tuple[str, ...]


def _placed_documents(
    model: ModelDocument, task: TaskSource, components: ComponentRegistry, *, python_tasks: PythonTaskRegistry,
    input_bindings: Mapping[str, str | None], graph_override: EvaluatedGraph | None = None,
    task_labels: TaskFieldLabels | None = None,
) -> _PlacedDocuments | tuple[Problem, ...]:
    document = model if graph_override is None else evaluated_model(model, graph_override)
    generated = () if graph_override is None else tuple(
        name for name in graph_override.graph.input_ports if is_trial_binding(name)
    )
    if isinstance(task, PythonTaskSelection):
        resolved = resolve_python_task_instance(task, python_tasks)
        if isinstance(resolved, tuple):
            return resolved
        template = resolved.template()
        task = resolved.selection()
        signal_types = template.signals
    else:
        template = None
        from feedbax.compiler.set_fields import place_in_trials

        # A request that changes the Model states a Task with its interventions' signals. Where the Task has none of
        # them, the evaluated Model's interventions are the subject's.
        stated = {signal.id for signal in task.signals if is_trial_binding(signal.id)}
        if graph_override is None or generated and not stated:
            try:
                model, task, _ = place_in_trials(model, task, components, labels=task_labels)
            except ModelCompilationProblem as error:
                return model_compilation_problems(error)
            except ValueError as error:
                return (Problem(code=ProblemCode.STRUCTURE, path=("model",), reason=str(error)),)
        if graph_override is not None:
            task = task.model_copy(update={"signals": tuple(
                signal for signal in task.signals if not is_trial_binding(signal.id) or signal.id in generated
            )})
        signal_types = {signal.id: signal.type for signal in task.signals}
    if graph_override is not None:
        model = document
    supplied_types = {}
    for port in model.ports.inputs:
        signal_id = selected_signal_id(port.id, signal_types, input_bindings)
        if signal_id is not None and signal_id in signal_types:
            supplied_types[port.name] = signal_types[signal_id]
    return _PlacedDocuments(document, model, task, template, signal_types, supplied_types, generated)


def lower_trial_model(
    model: ModelDocument, task: TaskSource, components: ComponentRegistry, *, python_tasks: PythonTaskRegistry,
    input_bindings: Mapping[str, str | None],
) -> LoweredModelDocument | tuple[Problem, ...]:
    """The graph `pair_trial_source` gives a Model with its root ports named by their keys, without compiling the
    Task it is paired with."""
    placed = _placed_documents(
        model.with_keyed_root_ports(), task, components, python_tasks=python_tasks, input_bindings=input_bindings,
    )
    if isinstance(placed, tuple):
        return placed
    try:
        return lower_model_document(placed.model, components, supplied_inputs=frozenset(placed.supplied_types))
    except ModelCompilationProblem as error:
        return model_compilation_problems(error)


def pair_trial_source(
    model: ModelDocument,
    task: TaskSource,
    components: ComponentRegistry,
    functions: FunctionRegistry,
    *,
    python_tasks: PythonTaskRegistry,
    input_bindings: Mapping[str, str | None] | None = None,
    graph_override: EvaluatedGraph | None = None,
    task_sites: dict[tuple[str | int, ...], Site] | None = None,
    reset_fields: list[ModelResetField] | None = None,
    nominal: bool = False,
    keyed_root_ports: bool = False,
    input_driver: InputDriver | None = None,
    task_labels: TaskFieldLabels | None = None,
    input_labels: Mapping[str, str] | None = None,
    compile_paired: CompilePaired | None = None,
) -> TrialPair | tuple[Problem, ...]:
    """The Model and Task paired for execution, or the Problems that refuse them. ``task_sites`` receives the Task's
    field sites, and ``reset_fields`` the Model fields a trial starts from, once the Model resolves."""
    authored = input_bindings or {}
    root_ports = {port.id: port for port in model.ports.inputs if not is_trial_binding(port.id)} if input_driver else {}
    if keyed_root_ports:
        input_labels = {port.id: port.name for port in model.ports.inputs} | dict(input_labels or {})
        model = model.with_keyed_root_ports()
    placed = _placed_documents(
        model, task, components, python_tasks=python_tasks, input_bindings=authored, graph_override=graph_override,
        task_labels=task_labels,
    )
    if isinstance(placed, tuple):
        return placed
    document, model, task, template = placed.document, placed.model, placed.task, placed.template
    signal_types, supplied_types, generated = placed.signal_types, dict(placed.supplied_types), placed.generated
    driven_defaults = ()
    if input_driver is not None:
        driven_defaults, drive_problems = _driven_defaults(input_driver, root_ports, supplied_types, keyed_root_ports=keyed_root_ports)
        if drive_problems:
            return drive_problems
    supplied = frozenset(supplied_types) | {port for port, _ in driven_defaults}
    try:
        if graph_override is None:
            lowered = lower_model_document(model, components, supplied_inputs=supplied)
        else:
            if missing := next((name for name in generated if name not in signal_types), None):
                return (Problem(
                    code=ProblemCode.STRUCTURE, path=("task", "signals", missing),
                    reason="The generated intervention input has no Task signal.",
                ),)
            supplied_types.update({name: signal_types[name] for name in generated})
            lowered = LoweredModelDocument(
                drive_root_inputs(graph_override.graph, model, supplied, components), None,
                evaluated_origins(graph_override.graph, model), (),
            )
            model = model.model_copy(update={"ports": model.ports.model_copy(update={
                "inputs": (
                    *model.ports.inputs,
                    *(SignalInput(id=name, name=name, type=SignalType(
                        base=signal_types[name].base.value, shape=signal_types[name].shape,
                    )) for name in generated),
                ),
            })})
        prototypes = model_input_prototypes(lowered.graph, model, supplied_types)
        prototypes.update({
            lowered.graph.input_bindings[port]: jax.ShapeDtypeStruct(value.shape, value.dtype)
            for port, value in driven_defaults
        })
        interface = lowered.interface(model, components, input_prototypes=prototypes, task_inputs=supplied_types)
    except ModelCompilationProblem as error:
        return model_compilation_problems(error)
    except ParameterResolutionError as error:
        return tuple(_parameter_problem(lowered, item) for item in (
            error.errors if isinstance(error, ParameterResolutionErrors) else (error,)
        ))
    if reset_fields is not None:
        reset_fields.extend(interface.reset.fields)
    links: list[Problem] = []
    paired_task = None
    if isinstance(task, TaskDocument):
        scope = model_measure_scope(model, interface.signals)
        outputs = tuple(name for name in scope.names if _task_model_output(scope.leaves[name.id]))
        compile_paired = compile_paired or partial(_compile_paired_task, sites=task_sites)
        paired_task = compile_paired(task, functions, interface, outputs, nominal)
        compiled = paired_task.compiled
        links.extend(paired_task.links)
    else:
        assert template is not None
        compiled = template.prepare(interface, functions)
        if not isinstance(compiled, tuple):
            links.extend(delay_initial_problems(interface, {item.id: item for item in compiled.interface.variables}))
    if isinstance(compiled, tuple):
        return (*compiled, *links)
    if template is not None and template.condition_ids != compiled.condition_ids:
        return (Problem(
            code=ProblemCode.STRUCTURE, path=("python_task", "type"),
            reason="The prepared Task's conditions differ from its registry declaration.",
        ),)
    bindings, problems = bind_task_inputs(interface, compiled.interface.signals, authored, input_labels=input_labels)
    graph_problems = tuple(Problem(
        code=ProblemCode.TYPE_MISMATCH,
        reason=issue.reason,
        path=("model", *issue.address.stored_path()),
        model_address=issue.address,
    ) for issue in interface.signals.problems)
    limits = _trial_step_problems(lowered, components, compiled.n_steps)
    return TrialPair(document, interface, compiled, lowered, prototypes, bindings, (*links, *problems, *graph_problems, *limits), task, driven_defaults, paired_task)


@dataclass(frozen=True, eq=False)
class PairedTask:
    """A Task compiled for the Models of one interface."""

    interface: ResolvedModelInterface
    compiled: TrialSource | tuple[Problem, ...]
    """The compiled Task, or the Problems that refuse it."""
    links: tuple[Problem, ...]
    """The Problems of its links to Model fields."""


type CompilePaired = Callable[
    [TaskDocument, FunctionRegistry, ResolvedModelInterface, tuple[ScopedValue, ...], bool], PairedTask,
]


def _compile_paired_task(
    task: TaskDocument, functions: FunctionRegistry, model: ResolvedModelInterface, outputs: tuple[ScopedValue, ...],
    nominal: bool, *, sites: dict[tuple[str | int, ...], Site] | None = None,
    constants: dict[tuple, np.ndarray | None] | None = None,
) -> PairedTask:
    """``task`` compiled for a Model of the interface ``model``, whose root ``outputs`` it can read."""
    links: list[Problem] = []
    compiled = compile_task(
        task, functions, model=replace(model, inputs=(), outputs=outputs), sites=sites, link_problems=links,
        nominal=nominal, constants=constants,
    )
    return PairedTask(model, compiled, tuple(links))


PAIRED_TASKS: WeakValueDictionary[tuple, PairedTask] = WeakValueDictionary()
"""Compiled Tasks by the Task and the identity of the Model interface each was compiled for, which it holds. One lasts
while a pair that uses it does, and a refused one while the compile that made it does."""
PAIRS: Recent[tuple, TrialPair | tuple[Problem, ...]] = Recent(64)
"""The Models and Tasks paired in this process, so a replan or a later compile pays only for the pairs it changes."""


class TrialPairs:
    """One compile's pairing of Models and Tasks. A pair is shared by every caller and never changed.

    A pair is kept in `PAIRS` for every compile, and the Task of each pair alive in `PAIRED_TASKS` for every Model with
    the same interface; the constants a compile evaluates are kept for that compile.
    """

    def __init__(self) -> None:
        self._constants: dict[tuple, np.ndarray | None] = {}
        self._refused: list[PairedTask] = []

    def _compile_paired(
        self, task: TaskDocument, functions: FunctionRegistry, model: ResolvedModelInterface,
        outputs: tuple[ScopedValue, ...], nominal: bool,
    ) -> PairedTask:
        key = (id(model), content_key(outputs), functions, content_key(task), nominal, jax.config.jax_enable_x64)
        if (kept := PAIRED_TASKS.get(key)) is None:
            kept = PAIRED_TASKS[key] = _compile_paired_task(
                task, functions, model, outputs, nominal, constants=self._constants,
            )
            if isinstance(kept.compiled, tuple):
                self._refused.append(kept)
        return kept

    def pair(
        self,
        model: ModelDocument,
        task: TaskSource,
        components: ComponentRegistry,
        functions: FunctionRegistry,
        *,
        python_tasks: PythonTaskRegistry,
        input_bindings: Mapping[str, str | None] | None = None,
        graph_override: EvaluatedGraph | None = None,
        nominal: bool = False,
        keyed_root_ports: bool = False,
        input_driver: InputDriver | None = None,
        task_labels: TaskFieldLabels | None = None,
        input_labels: Mapping[str, str] | None = None,
    ) -> TrialPair | tuple[Problem, ...]:
        """`pair_trial_source`, once for each distinct input. A Python Task's own code runs each time."""

        def paired() -> TrialPair | tuple[Problem, ...]:
            return pair_trial_source(
                model, task, components, functions, python_tasks=python_tasks, input_bindings=input_bindings,
                graph_override=graph_override, nominal=nominal, keyed_root_ports=keyed_root_ports,
                input_driver=input_driver, task_labels=task_labels, input_labels=input_labels,
                compile_paired=self._compile_paired,
            )

        if isinstance(task, PythonTaskSelection):
            return paired()
        key = (
            components, functions, content_key(model), content_key(task),
            None if graph_override is None else content_key(graph_override),
            to_json((input_bindings or {}, task_labels, input_labels or {})), nominal, keyed_root_ports, input_driver,
            jax.config.jax_enable_x64,
        )
        if (kept := PAIRS.get(key)) is None:
            kept = paired()
            PAIRS.put(key, kept)
        return kept


def _trial_step_problems(
    lowered: LoweredModelDocument, components: ComponentRegistry, steps: int,
) -> Iterator[Problem]:
    for path, node in graph_leaf_specs(lowered.graph):
        facts = component_model_facts(node, components)
        if facts is None or facts.trial_step_limit is None:
            continue
        limit = facts.trial_step_limit(node.params)
        if limit is None or steps <= limit:
            continue
        address = ModelAddress(
            composites=path[:-1], element=ComponentElement(kind="component", id=path[-1]),
        )
        yield Problem(
            code=ProblemCode.STRUCTURE, path=("model", *address.stored_path()), model_address=address,
            reason=f"The schedule has {limit} steps, but the Task needs {steps}.",
        )


def _task_model_output(leaf: ResolvedSignalLeaf) -> bool:
    port = leaf.port.element
    return not leaf.port.composites and isinstance(port, PortElement) and isinstance(port.end, OutputBoundaryEnd)


def declared_model_outputs(model: ModelDocument) -> tuple[ScopedValue, ...]:
    """Outputs whose authored types are known without resolving the model's graph."""
    outputs = []
    for port in model.ports.outputs:
        shape = port.type.shape
        unit = UNITS.get(port.type.unit or "")
        if shape is None or unit is None or any(type(size) is not int or size <= 0 for size in shape):
            continue
        base = port.type.base
        kind = (
            ValueBase.BOOLEAN if base in ("bool", "boolean") else
            ValueBase.INTEGER if base in ("int", "int32", "integer") else ValueBase.REAL
        )
        address = ModelAddress.model_validate({
            "composites": [], "element": {"kind": "port", "end": {"owner": "outputs", "port": port.id}},
        })
        outputs.append(ScopedValue(
            id=address.to_text(), name=port.name, level=Level.STEP,
            type=ValueType(base=kind, shape=shape, dimensions=unit.dimensions, space=port.type.space),
        ))
    return tuple(outputs)


@dataclass(frozen=True)
class PreviewTrialSource:
    task: TrialSource
    outputs: tuple[ScopedValue, ...]
    pairing: TrialPair | tuple[Problem, ...]
    """The Model and Task paired, or the Problems of the Model that refuse it; the Task then compiled without it."""
    signal_scope: ModelMeasureScope | None = None
    document: TaskDocument | None = None


def preview_trial_source(
    model: ModelDocument,
    task: TaskSource,
    components: ComponentRegistry,
    functions: FunctionRegistry,
    *,
    python_tasks: PythonTaskRegistry,
    input_bindings: Mapping[str, str | None],
    pairs: TrialPairs,
    graph_override: EvaluatedGraph | None = None,
    nominal: bool = False,
) -> PreviewTrialSource | tuple[Problem, ...]:
    """Compile the Task's trial, including each Model link that can be resolved."""
    paired = pairs.pair(
        model, task, components, functions, python_tasks=python_tasks, input_bindings=input_bindings,
        graph_override=graph_override, nominal=nominal,
    )
    if isinstance(paired, TrialPair):
        scope = model_measure_scope(paired.document, paired.model.signals)
        document = paired.task_source if isinstance(paired.task_source, TaskDocument) else None
        return PreviewTrialSource(paired.task, scope.names, paired, scope, document)
    if any(problem.path[:1] != ("model",) for problem in paired):
        return tuple(problem for problem in paired if problem.path[:1] != ("links",))
    unpaired = compile_unpaired_task(model, task, functions, python_tasks=python_tasks, nominal=nominal)
    return unpaired if isinstance(unpaired, tuple) else replace(unpaired, pairing=paired)


def compile_unpaired_task(
    model: ModelDocument, task: TaskSource, functions: FunctionRegistry,
    *, python_tasks: PythonTaskRegistry, sites: dict[tuple[str | int, ...], Site] | None = None,
    nominal: bool = False,
) -> PreviewTrialSource | tuple[Problem, ...]:
    """Compile values that need only the authored Model period and output declarations."""
    outputs = declared_model_outputs(model)
    interface = ResolvedModelInterface(model.step_seconds, (), outputs, (), ())
    if isinstance(task, TaskDocument):
        compiled = compile_task(task, functions, model=interface, sites=sites, link_problems=[], nominal=nominal)
    else:
        template = resolve_python_task(task, python_tasks)
        if isinstance(template, tuple):
            return template
        compiled = template.prepare(interface, functions)
    return compiled if isinstance(compiled, tuple) else PreviewTrialSource(compiled, outputs, ())


def _parameter_problem(lowered: LoweredModelDocument, error: ParameterResolutionError) -> Problem:
    address = lowered.source_address(error.authored_path)
    path = address.stored_path() if address else json_pointer_parts(error.authored_path)
    return Problem(code=ProblemCode.STRUCTURE, reason=str(error), path=("model", *path), model_address=address)


def _missing_required_inputs(
    graph: GraphSpec, model: ModelDocument, components: ComponentRegistry,
    bound_ports: frozenset[str],
) -> tuple[Problem, ...]:
    def check(
        graph: GraphSpec, interior: GraphInterior, path: tuple[str, ...], supplied: set[str],
    ) -> Iterator[Problem]:
        connected = {(wire.target_node, wire.target_port) for wire in graph.wires}
        connected.update(graph.input_bindings[name] for name in supplied if name in graph.input_bindings)
        for name, component in interior.components.items():
            here = (*path, "interior", "components", name)
            child = (graph.subgraphs or {}).get(name)
            if component.kind == "composite":
                if isinstance(child, GraphSpec) and isinstance(component.interior, GraphInterior):
                    yield from check(child, component.interior, here, {port for node, port in connected if node == name})
            elif (owner := components.get(component.type)) is not None:
                for port in owner.compiler.required_inputs:
                    if (name, port) not in connected:
                        yield Problem(
                            code=ProblemCode.STRUCTURE, path=("model", *here),
                            reason=f"{component.name} input {port!r} needs a connection.",
                        )

    return tuple(check(graph, model.interior, (), set(bound_ports)))


def compile_trial_execution(
    model: ModelDocument,
    task: TaskSource,
    components: ComponentRegistry,
    functions: FunctionRegistry,
    *,
    python_tasks: PythonTaskRegistry,
    objective: ObjectiveDocument | None = None,
    objective_use: ObjectiveUse = ObjectiveUse.TRAIN,
    input_bindings: Mapping[str, str | None] | None = None,
    initialization_key: jax.Array | None = None,
    artifact_provider: ArtifactBlobProvider | None = None,
    graph_override: EvaluatedGraph | None = None,
    input_driver: InputDriver | None = None,
) -> PreparedTrialExecution | tuple[Problem, ...]:
    """Bind a trial source and compile the paired model and optional objective."""
    trial = resolve_trial_execution(
        model, task, components, functions, python_tasks=python_tasks,
        objective=objective, objective_use=objective_use, input_bindings=input_bindings,
        graph_override=graph_override, input_driver=input_driver,
    )
    if isinstance(trial, tuple):
        return trial
    return trial.realize(initialization_key=initialization_key, artifact_provider=artifact_provider)


def _state_trace_path(origin: ModelAddress, graph: GraphSpec, components: ComponentRegistry) -> str | None:
    state = origin.element
    if not isinstance(state, FieldElement) or not isinstance(state.parent, ComponentElement):
        return None
    if len(state.path) != 2 or state.path[0] != "state":
        return None
    owner = graph
    for node in origin.composites:
        child = (owner.subgraphs or {}).get(node)
        if not isinstance(child, GraphSpec):
            return None
        owner = child
    node = owner.nodes[state.parent.id]
    facts = component_model_facts(node, components)
    if facts is None:
        return None
    return next((
        ".".join((*origin.composites, state.parent.id, *slot.fields))
        for slot in facts.states or () if slot.symbol == state.path[1] and not slot.subtree
    ), None)


def _signal_trace(
    leaf: ResolvedSignalLeaf, selector: str, graph: GraphSpec, components: ComponentRegistry,
) -> GraphTraceRequest:
    if leaf.origin is not None and (state_path := _state_trace_path(leaf.origin, graph, components)) is not None:
        return GraphTraceRequest("state_path", selector, path=state_path)
    port = leaf.port.element
    assert isinstance(port, PortElement)
    scope, end = leaf.port.composites, port.end
    if isinstance(end, ComponentPortAddress):
        return GraphTraceRequest("port", selector, node=end.component, port=end.port, scope=scope, leaf=leaf.path)
    if scope:
        return GraphTraceRequest("port", selector, node=scope[-1], port=end.port, scope=scope[:-1], leaf=leaf.path)
    return GraphTraceRequest("graph_output", selector, port=leaf.name, leaf=leaf.path)


def compile_trial_objective(
    objective: ObjectiveDocument, signals: ModelMeasureScope, task: TrialSource, functions: FunctionRegistry,
    *, use: ObjectiveUse = ObjectiveUse.TRAIN, nominal: bool = False,
) -> ObjectiveExecutor | tuple[Problem, ...]:
    """Compile a score in the scope of an already paired Model and Task."""
    names = (*signals.names, *task.interface.variables, *task.interface.signals)
    return compile_objective(objective, names, functions, task=task, use=use, nominal=nominal)


def objective_observation_sources(
    scorer: ObjectiveExecutor, signals: ModelMeasureScope, outputs: tuple[RolloutModelOutput, ...],
) -> Iterator[tuple[ScopedValue, ResolvedSignalLeaf, str, bool]]:
    """The model samples a compiled Objective reads, under their stored origin addresses."""
    projected = {output.address for output in outputs if output.projected}
    for operand in scorer.names:
        if (leaf := signals.leaves.get(operand.id)) is not None:
            is_projected = operand.id in projected
            yield operand, leaf, operand.id if is_projected else (leaf.origin or leaf.address).to_text(), is_projected


def resolve_trial_execution(
    model: ModelDocument,
    task: TaskSource,
    components: ComponentRegistry,
    functions: FunctionRegistry,
    *,
    python_tasks: PythonTaskRegistry,
    objective: ObjectiveDocument | None = None,
    objective_use: ObjectiveUse = ObjectiveUse.TRAIN,
    input_bindings: Mapping[str, str | None] | None = None,
    graph_override: EvaluatedGraph | None = None,
    nominal: bool = False,
    keyed_root_ports: bool = False,
    input_driver: InputDriver | None = None,
    pairs: TrialPairs | None = None,
) -> ResolvedTrialExecution | tuple[Problem, ...]:
    """Validate the paired Model, Task and Objective before runtime construction."""
    try:
        pairing = (pair_trial_source if pairs is None else pairs.pair)(
            model, task, components, functions, python_tasks=python_tasks,
            input_bindings=input_bindings, graph_override=graph_override, nominal=nominal,
            keyed_root_ports=keyed_root_ports, input_driver=input_driver,
        )
    except ModelCompilationProblem as error:
        return model_compilation_problems(error)
    except GraphCompilationError as error:
        return _graph_problems(error, model)
    return resolve_paired_execution(
        pairing, components, functions, objective=objective, objective_use=objective_use, nominal=nominal,
    )


def resolve_paired_execution(
    pairing: TrialPair | tuple[Problem, ...],
    components: ComponentRegistry,
    functions: FunctionRegistry,
    *,
    objective: ObjectiveDocument | None = None,
    objective_use: ObjectiveUse = ObjectiveUse.TRAIN,
    nominal: bool = False,
) -> ResolvedTrialExecution | tuple[Problem, ...]:
    """Validate a Model and Task already paired, with their Objective, before runtime construction."""
    if isinstance(pairing, tuple):
        return pairing
    model = pairing.document
    try:
        if pairing.problems:
            return pairing.problems
        if problems := _missing_required_inputs(
            pairing.lowered.graph, model, components,
            frozenset(port for port, _ in (*pairing.input_bindings, *pairing.driven_defaults)),
        ):
            return problems
        interface, compiled_task = pairing.model, pairing.task
        signal_scope = model_measure_scope(model, interface.signals)
        scorer = None
        observations: dict[str, GraphTraceRequest] = {}
        origins: list[tuple[str, str]] = []
        if objective is not None:
            scorer = compile_trial_objective(
                objective, signal_scope, compiled_task, functions, use=objective_use, nominal=nominal,
            )
            if not isinstance(scorer, ObjectiveExecutor):
                return scorer
            for operand, leaf, origin, projected in objective_observation_sources(scorer, signal_scope, interface.rollout_outputs):
                if projected:
                    request = GraphTraceRequest("graph_output", origin, port=leaf.name, leaf=leaf.path)
                else:
                    request = _signal_trace(leaf, origin, pairing.lowered.graph, components)
                origins.append((operand.id, origin))
                observations.setdefault(origin, request)
        graph = resolve_graph(
            GraphDocument(graph=pairing.lowered.graph), components, pairing.prototypes,
        )
    except ModelCompilationProblem as error:
        return model_compilation_problems(error)
    except GraphCompilationError as error:
        return _graph_problems(error, model)
    task_reads = tuple(
        TrialModelOutput(name.id, leaf.name, leaf.path, name.type)
        for name in compiled_task.interface.model_outputs
        if (leaf := signal_scope.leaves.get(name.id)) is not None
    )
    return ResolvedTrialExecution(
        graph,
        TrialExecution(
            compiled_task, interface.reset, pairing.input_bindings, tuple(observations.values()), tuple(origins),
            task_reads, pairing.driven_defaults,
        ),
        scorer,
        pairing.lowered,
        pairing.task_source,
        signal_scope,
        interface.retained_state,
        interface.rollout_outputs,
        model,
    )


def model_compilation_problems(error: ModelCompilationProblem) -> tuple[Problem, ...]:
    return tuple(
        Problem(
            code=ProblemCode.STRUCTURE,
            reason=problem.reason,
            path=("model", *problem.address.stored_path()),
            model_address=problem.address,
        )
        for problem in error.problems
    )


def _graph_problems(error: GraphCompilationError, model: ModelDocument) -> tuple[Problem, ...]:
    if isinstance(error.__cause__, InitialOrderError) and error.__cause__.delays:
        delays = error.__cause__.delays
        labels = " and ".join(f"the Delay on {_wire_label(model, scope, wire)}" for scope, wire, _ in delays)
        scope, wire, delay = delays[0]
        address = ModelAddress.model_validate({
            "composites": list(scope),
            "element": {"kind": "field", "path": ["initial_source"], "parent": {
                "kind": "attachment", "parent": {"kind": "wire", "id": wire}, "id": delay,
            }},
        })
        return (Problem(
            code=ProblemCode.STRUCTURE, reason=f"The Initials of {labels} read each other's first values.",
            path=("model", *address.stored_path()), model_address=address,
        ),)
    return tuple(
        Problem(
            code=ProblemCode.STRUCTURE,
            reason=item.observed_condition,
            path=("model", *json_pointer_parts(item.source_anchor.authored_path)),
        )
        for item in error.record.diagnostics
    )


def _wire_label(model: ModelDocument, scope: tuple[str, ...], wire: str) -> str:
    owner = model
    for composite in scope:
        owner = owner.interior.components[composite]
    return wire_label(owner, wire)
