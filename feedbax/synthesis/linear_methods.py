"""Bind address-independent observer synthesis to an authored controller."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from functools import wraps
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from feedbax.contracts.expression_values import Problem, ProblemCode
from feedbax.contracts.model_address import ComponentElement, FieldElement, ModelAddress
from feedbax.contracts.operation import DatasetPort, JaxOperation
from feedbax.synthesis.methods import Synthesis, SynthesisMethod, SynthesisProblem, synthesis_method

if TYPE_CHECKING:
    from feedbax.dataset import Dataset
    from feedbax.linear import LinearProblem


@dataclass(frozen=True)
class ObserverGains:
    A: NDArray
    B: NDArray
    H: NDArray
    L: NDArray
    K: NDArray
    X: NDArray
    Y: NDArray
    x0: NDArray


type LinearSynthesisResult = ObserverGains | tuple[ObserverGains, Mapping[str, Dataset]] | tuple[Problem, ...]


@dataclass(frozen=True)
class _ControllerBinding:
    controller: ModelAddress
    slots: Mapping[str, str]


def _controller_slots(problem: SynthesisProblem) -> _ControllerBinding | tuple[Problem, ...]:
    names = {field.name for field in fields(ObserverGains)}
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
    return (_problem(problem.target, "Select one Linear Controller with all eight gain parameters."),)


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


def linear_synthesis_method[S: BaseModel](
    *, settings: type[S], numerical: JaxOperation, key: str | None = None, label: str | None = None,
    outputs: Mapping[str, DatasetPort] | None = None,
) -> Callable[[Callable[[LinearProblem, S], LinearSynthesisResult]], SynthesisMethod[S]]:
    """Lower and bind a numerical method whose inputs contain no Model addresses."""
    def declare(method: Callable[[LinearProblem, S], LinearSynthesisResult]) -> SynthesisMethod[S]:
        @wraps(method)
        def synthesize(problem: SynthesisProblem, options: S) -> Synthesis | tuple[Problem, ...]:
            from feedbax.linear import lower

            binding = _controller_slots(problem)
            if isinstance(binding, tuple):
                return binding
            lowered = lower(problem.prepared, binding.controller)
            if isinstance(lowered, tuple):
                return lowered
            result = method(lowered, options)
            datasets = {}
            match result:
                case ObserverGains() as gains:
                    pass
                case ObserverGains() as gains, datasets:
                    pass
                case _:
                    return tuple(_locate_input(issue, lowered) for issue in result)
            parameters = {}
            for name, address in binding.slots.items():
                slot = problem.slots[address]
                value = np.asarray(getattr(gains, name))
                if value.ndim == 2 and len(slot.shape) == 3:
                    value = np.broadcast_to(value, (slot.shape[0], *value.shape))
                if value.shape != slot.shape:
                    return (_problem(ModelAddress.from_text(address),
                                     f"The method gives a gain of shape {value.shape}, but the slot needs {slot.shape}."),)
                parameters[address] = jnp.asarray(value, dtype=slot.dtype)
            return Synthesis(parameters, datasets)

        return synthesis_method(settings=settings, numerical=numerical, key=key, label=label, outputs=outputs)(synthesize)

    return declare
