"""Train guards and the launch options of a Train attempt: how a request is attempted, never part of it.

A guard is a condition on a Train's metrics that must hold at every update of a range, for every replicate. It is
stored on the Train step as its author wrote it, and is carried to the worker beside the request, in its attempt.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from typing import Any, Literal

from pydantic import ConfigDict, Field, field_validator

from feedbax.contracts.base import StrictModel
from feedbax.contracts.expression_text import parse_stored_expression
from feedbax.contracts.expression_values import CallValue, Expression
from feedbax.contracts.project_inputs import NonemptyText
from feedbax.contracts.run_rule import CONDITIONS, evaluate_condition, expression_names

type MetricPath = tuple[str, ...]
type NonfiniteValue = Literal["nan", "inf", "-inf"]


class Guard(StrictModel):
    """``holds`` must be true at every update from ``from`` through ``through``, inclusive, for every replicate.

    ``from`` defaults to the first update and ``through`` to the Train's last; a default is not written.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, validate_by_name=True, serialize_by_alias=True)

    holds: NonemptyText
    from_: int | None = Field(default=None, alias="from", ge=1, exclude_if=lambda value: value is None)
    through: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)

    @field_validator("from_")
    @classmethod
    def _first_update_is_the_default(cls, value: int | None) -> int | None:
        return None if value == 1 else value


class TrainAttempt(StrictModel):
    """How one attempt of a Train request runs: the update it stops at, and the guards it checks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    until: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)
    guards: tuple[Guard, ...] = Field(default=(), exclude_if=lambda value: not value)


NO_ATTEMPT_POLICY = TrainAttempt()


class GuardValue(StrictModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: str
    label: str
    value: float | NonfiniteValue


class GuardViolation(StrictModel):
    """The first update at which a guard did not hold, and the values of the metrics it reads there."""

    model_config = ConfigDict(extra="forbid", validate_by_name=True, serialize_by_alias=True, frozen=True)

    holds: str
    from_: int | None = Field(default=None, alias="from", exclude_if=lambda value: value is None)
    through: int | None = Field(default=None, exclude_if=lambda value: value is None)
    update: int = Field(ge=1)
    replicate: int = Field(ge=0)
    values: tuple[GuardValue, ...]


def violation_sentence(violation: GuardViolation) -> str:
    """The violation as the CLI states it; Studio states it from its own vocabulary."""
    values = ", ".join(f"{item.label} was {_shown(item.value)}" for item in violation.values)
    return f"{values} at update {violation.update}; guard {violation.holds}"


def _shown(value: float | NonfiniteValue) -> str:
    return value if isinstance(value, str) else f"{value:.6g}"


def metric_name(path: MetricPath) -> str:
    """How a guard names the metric at ``path``: its keys joined by dots."""
    return ".".join(path)


@dataclass(frozen=True)
class ParsedGuard:
    guard: Guard
    expression: Expression
    names: frozenset[str]

    def first(self) -> int:
        return self.guard.from_ or 1

    def last(self, target: int) -> int:
        return self.guard.through if self.guard.through is not None else target


@lru_cache(maxsize=256)
def parse_guard(guard: Guard) -> ParsedGuard | str:
    """The guard's condition, or why it is not one."""
    parsed = parse_stored_expression(guard.holds)
    if isinstance(parsed, tuple):
        return parsed[0].reason
    expression = parsed.value
    if not isinstance(expression, CallValue) or expression.function not in CONDITIONS:
        return "A guard is a condition, such as train_loss < 10."
    return ParsedGuard(guard, expression, frozenset(expression_names(expression)))


def guard_problems(
    guards: Sequence[Guard], *, metrics: Mapping[str, str], arrays: frozenset[str], target: int,
) -> list[tuple[str, str]]:
    """Each guard's problems against a Train whose guardable metrics are ``metrics`` (name to label), whose array
    metrics are ``arrays``, and whose last update is ``target``: pairs of the guard's path and the reason."""
    problems = []
    for index, guard in enumerate(guards):
        path = f"guards.{index}"
        parsed = parse_guard(guard)
        if isinstance(parsed, str):
            problems.append((f"{path}.holds", parsed))
            continue
        for name in sorted(parsed.names - metrics.keys()):
            reason = "is an array metric, which a guard cannot read" if name in arrays else "is not a metric of this Train"
            problems.append((f"{path}.holds", f"{name} {reason}."))
        last = parsed.last(target)
        if parsed.first() > last:
            problems.append((path, f"A guard's range starts at update {parsed.first()}, after it ends at update {last}."))
        if guard.through is not None and guard.through > target:
            problems.append((f"{path}.through", f"The Train's last update is {target}."))
    return problems


@dataclass(frozen=True)
class GuardCheck:
    """A Train attempt's guards, read against its metric paths and labels."""

    guards: tuple[ParsedGuard, ...]
    paths: Mapping[str, MetricPath]
    labels: Mapping[str, str]
    target: int

    @classmethod
    def of(cls, guards: Sequence[Guard], labels: Sequence[tuple[MetricPath, str]], *, target: int) -> GuardCheck:
        parsed = []
        for guard in guards:
            result = parse_guard(guard)
            if isinstance(result, str):
                raise ValueError(f"/guards: {guard.holds}: {result}")
            parsed.append(result)
        paths = {metric_name(path): path for path, _ in labels}
        if unknown := sorted(set().union(*(guard.names for guard in parsed)) - paths.keys()):
            raise ValueError(f"/guards: {', '.join(unknown)} is not a metric of this Train.")
        return cls(tuple(parsed), paths, {metric_name(path): label for path, label in labels}, target)

    def first_violation(
        self, start: int, end: int, arrays: Mapping[MetricPath, Any], *, replicates: int,
    ) -> GuardViolation | None:
        """The first violation among updates ``start`` (exclusive) to ``end`` (inclusive), whose metric arrays hold one
        row per update, with a replicate axis after it when there is more than one replicate."""
        found: tuple[int, int, GuardViolation] | None = None
        for parsed in self.guards:
            first, last = max(parsed.first(), start + 1), min(parsed.last(self.target), end)
            for update in range(first, last + 1):
                if found is not None and update > found[0]:
                    break
                violation = self._violation(parsed, update, update - start - 1, arrays, replicates)
                if violation is not None:
                    if found is None or (update, violation.replicate) < found[:2]:
                        found = (update, violation.replicate, violation)
                    break
        return found[2] if found is not None else None

    def _violation(
        self, parsed: ParsedGuard, update: int, row: int, arrays: Mapping[MetricPath, Any], replicates: int,
    ) -> GuardViolation | None:
        columns = {}
        for name in sorted(parsed.names):
            path = self.paths[name]
            if path not in arrays:
                raise ValueError(f"/guards: the Train reported no {self.labels[name]} at update {update}.")
            columns[name] = arrays[path][row]
        for replicate in range(replicates):
            values = {
                name: float(column[replicate] if replicates > 1 else column) for name, column in columns.items()
            }
            if all(map(isfinite, values.values())) and evaluate_condition(parsed.expression, values):
                continue
            guard = parsed.guard
            return GuardViolation(
                holds=guard.holds, from_=guard.from_, through=guard.through, update=update, replicate=replicate,
                values=tuple(
                    GuardValue(metric=name, label=self.labels[name], value=_recorded(value))
                    for name, value in values.items()
                ),
            )
        return None


def _recorded(value: float) -> float | NonfiniteValue:
    if isfinite(value):
        return value
    return "nan" if value != value else "inf" if value > 0 else "-inf"
