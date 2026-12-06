"""Bind address-independent linear synthesis to an authored controller."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from functools import wraps
from typing import TYPE_CHECKING, ClassVar

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from feedbax.contracts.expression_values import Problem, ProblemCode
from feedbax.contracts.model_address import ComponentElement, FieldElement, ModelAddress
from feedbax.contracts.operation import DatasetPort, JaxOperation
from feedbax.synthesis.methods import Synthesis, SynthesisMethod, SynthesisProblem, synthesis_method

from feedbax.linear import SampledTrials, TrialSampler

if TYPE_CHECKING:
    from feedbax.dataset import Dataset
    from feedbax.linear import LinearProblem

__all__ = [
    "ControllerGains", "HistoryGains", "LinearSynthesisResult", "ObserverGains", "SampledTrials", "TrialSampler",
    "linear_synthesis_method",
]


@dataclass(frozen=True)
class ObserverGains:
    """Gains of the Linear Controller: an observer of the plant's order and a scheduled feedback gain."""

    controller: ClassVar[str] = "Linear Controller"

    A: NDArray
    B: NDArray
    H: NDArray
    L: NDArray
    K: NDArray
    X: NDArray
    Y: NDArray
    x0: NDArray


@dataclass(frozen=True)
class HistoryGains:
    """Gains of the History Controller, in the lowered problem's Task coordinates.

    command[t] = P[t] (x0 - X r) + sum over s <= t of F[t, :, s] (y[s] - Y r), for reference r and
    measurement y. F has shape (steps, commands, steps, measurements) and its entries for s > t never act;
    P has shape (steps, commands, states).
    """

    controller: ClassVar[str] = "History Controller"

    F: NDArray
    P: NDArray
    X: NDArray
    Y: NDArray
    x0: NDArray


type ControllerGains = ObserverGains | HistoryGains
type LinearSynthesisResult[G: ControllerGains] = G | tuple[G, Mapping[str, Dataset]] | tuple[Problem, ...]


@dataclass(frozen=True)
class _ControllerBinding:
    controller: ModelAddress
    slots: Mapping[str, str]


def _controller_slots(
    problem: SynthesisProblem, gains: type[ControllerGains],
) -> _ControllerBinding | tuple[Problem, ...]:
    names = {field.name for field in fields(gains)}
    slots = {}
    scopes = set()
    for text in problem.slots:
        address = ModelAddress.from_text(text)
        field = address.element
        if (
            isinstance(field, FieldElement) and isinstance(field.parent, ComponentElement)
            and field.path == ("parameters", "gain") and field.parent.id in names
        ):
            scopes.add(address.composites)
            slots[field.parent.id] = text
    if len(scopes) == 1 and slots.keys() == names and len(slots) == len(problem.slots):
        scope, = scopes
        if scope:
            controller = ModelAddress(composites=scope[:-1], element=ComponentElement(kind="component", id=scope[-1]))
            return _ControllerBinding(controller, slots)
    return (_problem(problem.target, f"Select one {gains.controller} with all {len(names)} gain parameters."),)


def _problem(address: ModelAddress, reason: str) -> Problem:
    return Problem(code=ProblemCode.STRUCTURE, model_address=address, path=("model", *address.stored_path()), reason=reason)


def _locate_input(problem: Problem, lowered: LinearProblem) -> Problem:
    match problem.path:
        case ("inputs", key, *tail) if key in lowered.inputs:
            address = ModelAddress.from_text(key)
            return problem.model_copy(update={
                "model_address": address, "path": ("model", *address.stored_path(), *tail),
            })
        case _:
            return problem


def linear_synthesis_method[S: BaseModel, G: ControllerGains](
    *, settings: type[S], gains: type[G], numerical: JaxOperation, key: str | None = None,
    label: str | None = None, outputs: Mapping[str, DatasetPort] | None = None,
    trials: bool = False, inputs: Mapping[str, DatasetPort] | None = None,
) -> Callable[[Callable[..., LinearSynthesisResult[G]]], SynthesisMethod[S]]:
    """Lower and bind a numerical method whose inputs contain no Model addresses.

    The method's gains type names the controller template it fills: each field of ``gains`` is the
    gain parameter of the component with that id in one composite. The method is called as
    ``method(problem, settings)``, with the keyword ``trials`` (a ``TrialSampler`` of the step's Task and its
    Sets used in trials) when ``trials`` is declared, and ``datasets`` (by role) when ``inputs`` is declared.
    A method that reads trials admits trials that differ from the nominal one by additive terms.
    """
    def declare(method: Callable[..., LinearSynthesisResult[G]]) -> SynthesisMethod[S]:
        @wraps(method)
        def synthesize(problem: SynthesisProblem, options: S) -> Synthesis | tuple[Problem, ...]:
            from feedbax.linear import lower, lower_with_trials

            binding = _controller_slots(problem, gains)
            if isinstance(binding, tuple):
                return binding
            extra = {}
            if trials:
                lowered = lower_with_trials(problem.prepared, binding.controller)
                if isinstance(lowered[0], Problem):
                    return lowered
                lowered, extra["trials"] = lowered
            else:
                lowered = lower(problem.prepared, binding.controller)
                if isinstance(lowered, tuple):
                    return lowered
            if inputs:
                extra["datasets"] = problem.datasets
            result = method(lowered, options, **extra)
            datasets = {}
            match result:
                case gains() as values:
                    pass
                case gains() as values, datasets:
                    pass
                case _:
                    return tuple(_locate_input(issue, lowered) for issue in result)
            parameters = {}
            for name, address in binding.slots.items():
                slot = problem.slots[address]
                value = np.asarray(getattr(values, name))
                if value.ndim == 2 and len(slot.shape) == 3:
                    value = np.broadcast_to(value, (slot.shape[0], *value.shape))
                if value.shape != slot.shape:
                    return (_problem(ModelAddress.from_text(address),
                                     f"The method gives a gain of shape {value.shape}, but the slot needs {slot.shape}."),)
                parameters[address] = jnp.asarray(value, dtype=slot.dtype)
            return Synthesis(parameters, datasets)

        return synthesis_method(
            settings=settings, numerical=numerical, key=key, label=label, outputs=outputs, inputs=inputs,
        )(synthesize)

    return declare
