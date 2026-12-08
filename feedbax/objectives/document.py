"""Evaluate objective terms over retained post-step values and a task trial."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Set
from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from feedbax.contracts.expression_values import (
    TIME,
    Expression,
    Level,
    NameValue,
    NodePath,
    Problem,
    ProblemCode,
    ScopedValue,
    Site,
    ValueBase,
    ValueType,
    walk,
)
from feedbax.contracts.task_document import EpochEnd
from feedbax.contracts.model_address import FieldElement, ModelAddress, OutputBoundaryEnd, PortElement
from feedbax.contracts.objective_document import (
    ObjectiveDocument as ObjectiveDocument,
    ObjectiveTerm as ObjectiveTerm,
    Reduction as Reduction,
)
from feedbax.contracts.expression_check import references
from feedbax.contracts.window import window_offset_sites
from feedbax.expression_compile import Compiled, Inputs, compile_expression
from feedbax.contracts.expression_registry import Evaluation, FunctionRegistry
from feedbax.objectives.base import TermTree
from feedbax.objectives.term_points import TermPoints, measure_points
from feedbax.runtime.epoch_windows import CompiledWindow, compile_window
from feedbax.tasks.document import Trial, TrialSource


class ObjectiveInputs(NamedTuple):
    run_key: jax.Array
    trial_keys: jax.Array
    parameters: Mapping[str, Mapping[str, tuple]] | None = None


class TermValue(NamedTuple):
    value: jax.Array
    covered: jax.Array


class TermTrace(NamedTuple):
    values: jax.Array | None
    steps: jax.Array
    reduced: TermValue
    weight: Evaluation | None
    points: tuple[Evaluation, ...] = ()

    @property
    def covered(self) -> jax.Array:
        return self.reduced.covered


@dataclass(frozen=True)
class RecordedTerm:
    samples: bool
    weights: bool
    points: int


class ObjectiveResult(NamedTuple):
    loss: jax.Array
    terms: Mapping[str, TermValue]
    trial_losses: jax.Array


class TrialValues(NamedTuple):
    """One trial's value of each term and of each reported term; with traces, each reported term's trace."""

    terms: Mapping[str, TermValue]
    reported: Mapping[str, TermValue]
    traces: Mapping[str, TermTrace] | None


class ObjectiveUse(Enum):
    """Compile strictly, rebind an inherited Objective, or show the terms that resolve."""

    TRAIN = "train"
    INHERITED = "inherited"
    PREVIEW = "preview"


@dataclass(frozen=True)
class _Term:
    id: str
    report_key: str
    measure: Compiled
    weight: Compiled
    reduction: Reduction
    window: CompiledWindow | None
    references: frozenset[str]
    weight_references: frozenset[str]


@dataclass(frozen=True)
class _UncoveredTerm:
    id: str
    report_key: str


@dataclass(frozen=True)
class _EpochRead:
    name: ScopedValue
    slots: tuple[int, ...]
    outcome: EpochEnd

    def read(self, trial: Trial):
        matches = jnp.take(trial.epochs.outcomes, jnp.asarray(self.slots), axis=-1) == int(self.outcome)
        return matches if self.name.list_count else matches[0]


def epoch_outcome_references(epoch: str) -> dict[str, EpochEnd]:
    """The stable references for the two outcomes an Until epoch exposes to expressions."""
    return {f"epoch:{epoch}:{outcome.name.lower()}": outcome for outcome in (EpochEnd.CONDITION, EpochEnd.LIMIT)}


def _epoch_reads(task: TrialSource) -> tuple[_EpochRead, ...]:
    reads = []
    for epoch, name in task.interface.epoch_conditions:
        slots = tuple(index for index, given in enumerate(task.epochs) if given == epoch)
        for reference, outcome in epoch_outcome_references(epoch).items():
            reads.append(_EpochRead(
                ScopedValue(
                    id=reference, name=f"epoch.{name}.{outcome.name.lower()}",
                    type=ValueType(base=ValueBase.BOOLEAN), level=Level.TRIAL,
                    list_count=len(slots) if len(slots) > 1 else None,
                ),
                slots, outcome,
            ))
    return tuple(reads)


class ObjectiveExecutor(eqx.Module):
    """One implementation for per-trial reduction and covered-trial means."""

    label: str
    terms: tuple[_Term | _UncoveredTerm, ...] = ()
    names: tuple[ScopedValue, ...] = ()
    period: float = 1.0
    n_steps: int = 0
    epochs: tuple[_EpochRead, ...] = ()

    def __call__(self, states, trial_specs: Trial, model: ObjectiveInputs):
        """Expose the same batch values as a loss tree."""
        result = self.evaluate(
            states, trial_specs, run_key=model.run_key, trial_keys=model.trial_keys, parameters=model.parameters,
        )
        return TermTree.branch(self.label, {
            key: TermTree.leaf(key, term.value, weight=term.covered / max(result.trial_losses.size, 1))
            for key, term in result.terms.items()
        })

    def evaluate(self, retained, trials, *, run_key, trial_keys, parameters=None):
        values = jax.vmap(
            lambda kept, trial, key: self._member_values(
                kept,
                trial,
                run_key,
                key,
                parameters=parameters,
            )
        )(retained, trials, trial_keys)
        return _reduce_trials(values, self._report_values(values), trial_keys.shape[0])

    @property
    def report_keys(self) -> dict[str, str]:
        return {term.id: term.report_key for term in self.terms}

    def point_operands(self) -> dict[str, TermPoints]:
        return {term.id: measure_points(term.measure.checked) for term in self.terms if isinstance(term, _Term)}

    def recorded_terms(self, places: Mapping[str, tuple[NodePath, ...]]) -> dict[str, RecordedTerm]:
        """The optional parts of each reported trace, determined before sampling any trials."""
        members = {term.id: term for term in self.terms}
        published = {}
        for key, ids in self._report_groups().items():
            compiled = [members[id] for id in ids]
            samples = self.n_steps > 0 and any(
                isinstance(term, _Term) and term.measure.checked.root.level == Level.STEP for term in compiled
            )
            term = compiled[0]
            weights = ids == [key] and isinstance(term, _Term) and (
                term.measure.checked.root.level != Level.STEP or self.n_steps > 0
            )
            published[key] = RecordedTerm(samples, weights, sum(len(places.get(id, ())) for id in ids))
        return published

    def evaluate_with_traces(self, retained, trials, *, run_key, trial_keys, parameters=None, observed_points=None):
        values = jax.vmap(
            lambda kept, trial, key: self.trial_values(
                kept, trial, run_key, key, parameters=parameters, traced=True, observed_points=observed_points,
            )
        )(retained, trials, trial_keys)
        return reduce_trials(values, trial_keys.shape[0]), values.traces

    def trial_values(
        self, retained, trial: Trial, run_key, trial_key, *, parameters=None, traced: bool = False,
        observed_points: Mapping[str, tuple[NodePath, ...]] | None = None,
    ) -> TrialValues:
        """One trial's values, which `reduce_trials` reduces over trials; `traced` keeps each reported term's
        trace."""
        if not traced:
            values = self._member_values(retained, trial, run_key, trial_key, parameters=parameters)
            return TrialValues(values, self._report_values(values), None)
        members = self._member_traces(
            retained, trial, run_key, trial_key, parameters=parameters, observed_points=observed_points,
        )
        traces = self._report_traces(members)
        return TrialValues(
            {term: trace.reduced for term, trace in members.items()},
            {term: trace.reduced for term, trace in traces.items()},
            traces,
        )

    def evaluate_trial(
        self,
        retained,
        trial: Trial,
        run_key,
        trial_key,
        *,
        parameters=None,
    ) -> Mapping[str, TermValue]:
        return self._report_values(self._member_values(retained, trial, run_key, trial_key, parameters=parameters))

    def trial_loss(self, retained, trial: Trial, run_key, trial_key) -> jax.Array:
        """Return the scalar objective with the original member summation order."""
        values = self._member_values(retained, trial, run_key, trial_key)
        return sum((_contribution(term) for term in values.values()), jnp.asarray(0.0))

    def trial_term_coverage(self, retained, trial: Trial, run_key, trial_key) -> tuple[jax.Array, ...]:
        """Return coverage of the authored Objective members in evaluation order."""
        return tuple(value.covered for value in self._member_values(retained, trial, run_key, trial_key).values())

    def uncovered_terms(self, retained, trial: Trial, run_key, trial_key) -> tuple[str, ...]:
        """Name each authored member absent from the loss for one materialized trial."""
        coverage = self.trial_term_coverage(retained, trial, run_key, trial_key)
        return tuple(term for term, covered in zip(self.report_keys, coverage, strict=True) if not bool(covered))

    def _member_values(self, retained, trial, run_key, trial_key, *, parameters=None) -> dict[str, TermValue]:
        return {
            term: trace.reduced for term, trace in
            self._member_traces(retained, trial, run_key, trial_key, parameters=parameters).items()
        }

    def trial_terms(
        self,
        retained,
        trial: Trial,
        run_key,
        trial_key,
        *,
        parameters=None,
        unobserved: Set[str] = frozenset(),
        observed_points: Mapping[str, tuple[NodePath, ...]] | None = None,
    ) -> Mapping[str, TermTrace]:
        """The weight, weighted measure, covered steps and reduction of each term."""
        members = self._member_traces(
            retained, trial, run_key, trial_key, parameters=parameters,
            unobserved=unobserved, observed_points=observed_points,
        )
        return self._report_traces(members)

    def _report_values(self, values: Mapping[str, TermValue]) -> dict[str, TermValue]:
        return {
            key: values[key] if ids == [key] else _sum_covered(values[id] for id in ids)
            for key, ids in self._report_groups().items()
        }

    def _report_traces(self, traces: Mapping[str, TermTrace]) -> dict[str, TermTrace]:
        return {
            key: traces[key] if ids == [key] else _family_trace(traces[id] for id in ids)
            for key, ids in self._report_groups().items()
        }

    def _report_groups(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = {}
        for term in self.terms:
            groups.setdefault(term.report_key, []).append(term.id)
        return groups

    def _member_traces(
        self,
        retained,
        trial: Trial,
        run_key,
        trial_key,
        *,
        parameters=None,
        unobserved: Set[str] = frozenset(),
        observed_points: Mapping[str, tuple[NodePath, ...]] | None = None,
    ) -> dict[str, TermTrace]:
        n_steps = self.n_steps
        k = jnp.arange(n_steps)
        results = {}
        uncovered = TermTrace(
            None, jnp.zeros(n_steps, dtype=bool),
            TermValue(jnp.asarray(0.0), jnp.asarray(False)), None,
        )
        fixed = {read.name.id: read.read(trial) for read in self.epochs}
        traces = {}
        available = {}
        for name in self.names:
            if name.id in retained:
                source = retained[name.id]
            elif name.id in trial.variables:
                source = trial.variables[name.id]
                if trial.variable_defined is not None and name.id in trial.variable_defined:
                    available[name.id] = trial.variable_defined[name.id]
            elif name.id in trial.inputs:
                source = trial.inputs[name.id]
                available[name.id] = trial.present[name.id]
            else:
                continue
            (traces if name.level == Level.STEP else fixed)[name.id] = source

        supplied = fixed.keys() | traces.keys()
        for term in self.terms:
            paths = observed_points.get(term.id, ()) if observed_points is not None else ()
            if isinstance(term, _UncoveredTerm) or term.references - supplied:
                results[term.id] = _uncovered_points(uncovered, paths, n_steps)
                continue
            selected = (
                jnp.ones(n_steps, dtype=bool) if term.window is None
                else term.window.mask(trial.epochs, n_steps, Inputs((), fixed, run_key, trial_key, defined=available))
            )
            show_weight = not term.weight_references & unobserved
            weight_is_step = term.weight.checked.root.level == Level.STEP
            measure_is_step = term.measure.checked.root.level == Level.STEP
            authored = {} if parameters is None else parameters.get(term.id, {})
            measure_args = authored.get("measure", term.measure.parameters)
            weight_args = authored.get("weight", term.weight.parameters)
            measure_inputs = Inputs(measure_args, fixed, run_key, trial_key)
            weight_inputs = Inputs(weight_args, fixed, run_key, trial_key)
            measure_state = term.measure.with_trial(
                measure_inputs, term.measure.evaluate_run(measure_inputs)
            )
            weight_state = term.weight.with_trial(
                weight_inputs, term.weight.evaluate_run(weight_inputs)
            )
            if not measure_is_step:
                measure, _ = term.measure.evaluate_step(measure_inputs, measure_state)
                weight, _ = term.weight.evaluate_step(weight_inputs, weight_state)
                covered = jnp.asarray(measure.defined & weight.defined)
                points = term.measure.observe_points(measure_inputs, measure_state, paths)
                results[term.id] = TermTrace(
                    None, jnp.broadcast_to(covered, (n_steps,)),
                    TermValue(measure.value * weight.value, covered),
                    _weight_trace(weight, selected) if show_weight else None,
                    jax.tree.map(lambda value: jnp.broadcast_to(value, (n_steps, *jnp.shape(value))), points),
                )
                continue
            if n_steps == 0:
                results[term.id] = _uncovered_points(uncovered, paths, n_steps)
                continue
            start = jnp.min(jnp.where(selected, k, n_steps))
            last = jnp.max(jnp.where(selected, k, -1))
            count = jnp.count_nonzero(selected)
            rank = jnp.cumsum(selected)
            u = (rank - 1) / jnp.maximum(count, 1)
            t = (k - start) * self.period
            duration = (last - start + 1) * self.period

            def step(states, data):
                measure_state, weight_state = states
                sample, environment, mask, local, fraction = data
                values = fixed | environment
                measure_step = measure_inputs._replace(values=values, step=sample, defined=mask)
                points = term.measure.observe_points(measure_step, measure_state, paths)
                measure, measure_state = term.measure.evaluate_step(measure_step, measure_state)
                weight = None
                if weight_is_step:
                    weight, weight_state = term.weight.evaluate_step(
                        weight_inputs._replace(
                            values=values | {"u": fraction, "t": local, "T": duration},
                            step=sample,
                            defined=mask,
                        ),
                        weight_state,
                    )
                return (measure_state, weight_state), (measure, weight, points)

            _, (samples, weight, points) = jax.lax.scan(
                step, (measure_state, weight_state), (k, traces, available, t, u)
            )
            if weight is None:
                weight, _ = term.weight.evaluate_step(weight_inputs, weight_state)
            weights = _weight_trace(weight, selected)
            values = samples.value * weights.value
            steps = samples.defined & weights.defined
            reduced = _reduce(values, steps, term.reduction)
            results[term.id] = TermTrace(values, steps, reduced, weights if show_weight else None, points)
        return results


def _weight_trace(weight: Evaluation, selected: jax.Array) -> Evaluation:
    return Evaluation(jnp.broadcast_to(weight.value, selected.shape), selected & weight.defined)


def _uncovered_points(trace: TermTrace, paths: tuple[NodePath, ...], n_steps: int) -> TermTrace:
    if not paths:
        return trace
    return trace._replace(points=(Evaluation(jnp.zeros((n_steps, 2)), trace.steps),) * len(paths))


def _contribution(term: TermValue) -> jax.Array:
    return jnp.where(term.covered, term.value, 0)


def _sum_covered(terms: Iterable[TermValue]) -> TermValue:
    subtotal, covered = 0.0, False
    for term in terms:
        subtotal = subtotal + _contribution(term)
        covered = covered | term.covered
    return TermValue(subtotal, covered)


def _family_trace(members: Iterable[TermTrace]) -> TermTrace:
    members = tuple(members)
    steps = members[0].steps
    for member in members[1:]:
        steps = steps | member.steps
    samples = [jnp.where(member.steps, member.values, 0) for member in members if member.values is not None]
    return TermTrace(
        sum(samples) if samples else None,
        steps,
        _sum_covered(member.reduced for member in members),
        None,
        tuple(point for member in members for point in member.points),
    )


def reduce_trials(values: TrialValues, count: int) -> ObjectiveResult:
    """The Objective of `count` trials whose `TrialValues` are stacked along a leading axis: their mean loss, and
    each reported term's mean over the trials it covers."""
    return _reduce_trials(values.terms, values.reported, count)


def _reduce_trials(
    values: Mapping[str, TermValue], reported: Mapping[str, TermValue], batch_size: int,
) -> ObjectiveResult:
    trial_losses = jnp.zeros((batch_size,))
    for term in values.values():
        trial_losses = trial_losses + _contribution(term)
    reduced = {}
    for name, term in reported.items():
        count = jnp.count_nonzero(term.covered)
        reduced[name] = TermValue(_contribution(term).sum() / jnp.maximum(count, 1), count)
    loss = trial_losses.sum() / max(batch_size, 1)
    return ObjectiveResult(loss, reduced, trial_losses)


def _reduce(values, mask, reduction):
    n = jnp.count_nonzero(mask)
    match reduction:
        case Reduction.SUM:
            value = _ordered_sum(jnp.where(mask, values, 0))
        case Reduction.MEAN:
            value = _ordered_sum(jnp.where(mask, values, 0)) / jnp.maximum(n, 1)
        case Reduction.LAST:
            last = jnp.max(jnp.where(mask, jnp.arange(values.size), -1))
            value = values[jnp.maximum(last, 0)]
        case Reduction.MAX:
            value = jnp.max(jnp.where(mask, values, -jnp.inf))
    return TermValue(jnp.where(n > 0, value, 0), n > 0)


def _ordered_sum(values):
    """The sum of a trial's steps along its first axis, added pairwise in a fixed order.

    XLA chooses the order of a reduction's additions by how it batches and fuses it, so the same trial's sum would
    change with the number of trials or replicates in a call. Halving the steps with elementwise additions fixes the
    order, and so the bits, however the call is blocked, with a pairwise sum's rounding error.
    """
    count = values.shape[0]
    values = jnp.pad(values, [(0, (1 << max(count - 1, 0).bit_length()) - count)] + [(0, 0)] * (values.ndim - 1))
    while values.shape[0] > 1:
        half = values.shape[0] // 2
        values = values[:half] + values[half:]
    return values[0]


_SCALAR = ValueType(base=ValueBase.REAL)
_TIME = ValueType(base=ValueBase.REAL, dimensions=TIME)
_WEIGHT_NAMES = tuple(
    ScopedValue(id=name, name=name, type=kind, level=Level.STEP)
    for name, kind in (("t", _TIME), ("T", _TIME), ("u", _SCALAR))
)
"""The time and progress a weight reads besides the measure's names: one value for every compile, so a Site's names
are keyed by identity."""


def compile_objective(
    document: ObjectiveDocument,
    names: tuple[ScopedValue, ...],
    functions: FunctionRegistry,
    *,
    task: TrialSource,
    sites: dict[tuple[str | int, ...], Site] | None = None,
    use: ObjectiveUse = ObjectiveUse.TRAIN,
    nominal: bool = False,
    preview_problems: list[Problem] | None = None,
) -> ObjectiveExecutor | tuple[Problem, ...]:
    """Compile an authored objective or rebind the validated Train terms to Evaluate."""
    period = task.period
    epoch_reads = _epoch_reads(task)
    names = (*names, *(read.name for read in epoch_reads))
    problems = []
    terms = []
    seen = set()
    scalar = _SCALAR
    weight_names = (*names, *_WEIGHT_NAMES)
    measure_ids = {name.id for name in names}
    weight_ids = {name.id for name in weight_names}
    referenced = set()
    for term in document.terms:
        path = ("terms", term.id)
        if term.id in seen:
            problems.append(
                Problem(
                    code=ProblemCode.DUPLICATE_NAME,
                    path=path,
                    reason=f"Duplicate term {term.id!r}.",
                )
            )
            continue
        seen.add(term.id)
        measure_site = Site(expected=term.measure_type, names=names, finest=Level.STEP)
        if sites is not None:
            sites[(*path, "measure")] = measure_site
            sites[(*path, "weight")] = Site(expected=scalar, names=weight_names, finest=Level.STEP)
            sites.update({(*path, "window", *at): site for at, site in window_offset_sites(term.window, names).items()})
        if not term.enabled:
            continue
        if term.measure_type.shape or term.measure_type.base != ValueBase.REAL:
            problems.append(
                Problem(
                    code=ProblemCode.TYPE_MISMATCH,
                    path=(*path, "measure"),
                    reason="This measure is not a real scalar.",
                )
            )
            continue
        measure_refs = references(term.measure)
        weight_refs = references(term.weight)
        if (missing_measure := measure_refs - measure_ids) or (weight_refs - weight_ids):
            unpaired = (
                *_unpaired_operands(term.measure, missing_measure, (*path, "measure")),
                *_unpaired_operands(term.weight, weight_refs - weight_ids, (*path, "weight")),
            )
            if unpaired:
                problems.extend(unpaired)
                continue
        if use in (ObjectiveUse.INHERITED, ObjectiveUse.PREVIEW) and (
            measure_refs - measure_ids or weight_refs - weight_ids
        ):
            terms.append(_UncoveredTerm(term.id, term.report_key))
            continue
        measure = compile_expression(
            term.measure,
            measure_site,
            functions,
            field_address=(document.id, *path, "measure"),
            period_seconds=period,
            path=(*path, "measure"),
            nominal=nominal,
            record_points=True,
        )
        if not isinstance(measure, Compiled):
            problems.extend(measure)
            continue
        window = None
        if term.window is not None:
            window_path = (*path, "window")
            if measure.checked.root.level != Level.STEP:
                problems.append(Problem(
                    code=ProblemCode.OUT_OF_SCOPE, path=window_path, reason="This measure has no time axis.",
                ))
                continue
            window = compile_window(
                term.window, epochs=task.epochs, period=period, names=names, functions=functions,
                field_address=(document.id, *window_path), path=window_path, nominal=nominal,
            )
            if isinstance(window, tuple):
                if use in (ObjectiveUse.INHERITED, ObjectiveUse.PREVIEW) and all(
                    problem.code == ProblemCode.UNKNOWN_NAME for problem in window
                ):
                    terms.append(_UncoveredTerm(term.id, term.report_key))
                else:
                    problems.extend(window)
                continue
        limit = Level.STEP if measure.checked.root.level == Level.STEP else Level.TRIAL
        weight_site = Site(expected=scalar, names=weight_names, finest=limit)
        if sites is not None:
            sites[(*path, "weight")] = weight_site
        weight = compile_expression(
            term.weight,
            weight_site,
            functions,
            field_address=(document.id, *path, "weight"),
            period_seconds=period,
            path=(*path, "weight"),
            nominal=nominal,
        )
        if not isinstance(weight, Compiled):
            problems.extend(weight)
            continue
        used = (references(measure.checked.tree) | references(weight.checked.tree)) - {"t", "T", "u"}
        if window is not None:
            used |= window.references
        terms.append(
            _Term(
                term.id,
                term.report_key,
                measure,
                weight,
                term.reduction,
                window,
                used,
                weight_refs,
            )
        )
        referenced.update(used)
    if problems and use is not ObjectiveUse.PREVIEW:
        return tuple(problems)
    if problems:
        if preview_problems is not None:
            preview_problems.extend(problems)
        compiled_ids = {term.id for term in terms}
        missing = {term.id: term.report_key for term in document.terms if term.enabled and term.id not in compiled_ids}
        terms.extend(_UncoveredTerm(id, key) for id, key in missing.items())
    return ObjectiveExecutor(
        document.id,
        tuple(terms),
        tuple(name for name in names if name.id in referenced),
        period,
        task.n_steps,
        tuple(read for read in epoch_reads if read.name.id in referenced),
    )


def _unpaired_operands(
    expression: Expression, missing: frozenset[str], path: tuple[str | int, ...],
) -> Iterator[Problem]:
    if not missing:
        return
    for location, node in walk(expression):
        if not isinstance(node, NameValue) or node.reference not in missing or not node.reference.startswith("{"):
            continue
        try:
            address = ModelAddress.from_text(node.reference)
        except ValueError:
            continue
        element = address.element.parent if isinstance(address.element, FieldElement) else address.element
        if not address.composites and isinstance(element, PortElement) and isinstance(element.end, OutputBoundaryEnd):
            continue
        yield Problem(
            code=ProblemCode.OUT_OF_SCOPE, path=(*path, *location), model_address=address,
            reason="This operand reads an interior signal that is unavailable in the paired Model.",
        )
