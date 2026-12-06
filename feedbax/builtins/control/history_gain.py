"""A causal gain on the history of its input over a trial."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, Literal, TypedDict

import jax.numpy as jnp
import numpy as np
from equinox.nn import State, StateIndex
from jaxtyping import Array, PRNGKeyArray, PyTree
from pydantic import BaseModel, ConfigDict, Field

from feedbax.builtins.control._vector import control_vector_prototype, require_control_vector
from feedbax.contracts.array_values import ArrayValueSpec, _parse_array_value_payload, materialize_array_value
from feedbax.contracts.component import PortType
from feedbax.contracts.model_values import ModelFacts, ModelValue
from feedbax.contracts.portable import ComponentOptions, InputPrototypeParameter, Ports, json_value
from feedbax.runtime.graph import Component
from feedbax.runtime.prototypes import zeros_prototype


class _HistoryParameter(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["parameter"]
    outputs: int = Field(gt=0)
    steps: int = Field(gt=0)


class _HistoryGainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    gain: list[list[list[list[float]]]] | _HistoryParameter | ArrayValueSpec = Field(
        default=[[[[1.0]]]],
        json_schema_extra={"feedbax": {"type": "object"}},
    )


class _HistoryInput(TypedDict):
    width: int
    dtype: str


def _parameter(value: Any) -> _HistoryParameter | None:
    if isinstance(value, _HistoryParameter):
        return value
    if isinstance(value, Mapping) and value.get("kind") == "parameter":
        return _HistoryParameter.model_validate(value)
    return None


def _gain_shape(value: Any) -> tuple[int, int, int, int]:
    if declaration := _parse_array_value_payload(value):
        shape = declaration.shape
    else:
        try:
            shape = np.shape(value)
        except ValueError as error:
            raise ValueError("History Gain needs equally sized rows and matrices.") from error
    if len(shape) != 4 or any(size < 1 for size in shape) or shape[0] != shape[2]:
        raise ValueError("History Gain needs one matrix per step on the input of every step up to that step.")
    return shape


def _history_input(params: Mapping[str, Any], prototype: Any) -> _HistoryInput:
    gain = params["gain"]
    resolved = params.get("resolved_input")
    shape = getattr(prototype, "shape", ())
    if prototype is not None and len(shape) != 1:
        raise ValueError(f"History Gain input needs a vector, got shape {shape}.")
    if _parameter(gain) is None:
        width = _gain_shape(gain)[-1]
    elif shape:
        width = shape[0]
    elif resolved is not None:
        width = resolved["width"]
    else:
        raise ValueError("History Gain parameter needs a connected input vector.")
    dtype = prototype.dtype if prototype is not None else resolved["dtype"] if resolved is not None else None
    expected = control_vector_prototype(width, dtype)
    if prototype is not None:
        require_control_vector(prototype, expected, port="History Gain input")
    return {"width": expected.shape[0], "dtype": expected.dtype.name}


def _history_output(params: Mapping[str, Any], inputs: Mapping[str, Any]) -> dict[str, Any]:
    resolved = _history_input(params, inputs.get("input"))
    gain = params["gain"]
    parameter = _parameter(gain)
    outputs = _gain_shape(gain)[1] if parameter is None else parameter.outputs
    return {"output": zeros_prototype((outputs,), resolved["dtype"])}


def _trial_limit(params: Mapping[str, Any]) -> int | None:
    gain = params.get("gain")
    if gain is None:
        return None
    if parameter := _parameter(gain):
        return parameter.steps
    return _gain_shape(gain)[0]


class HistoryGain(Component):
    """Apply each step's gain to the inputs of every step of the trial so far.

    The gain has shape (steps, outputs, steps, inputs): row t multiplies the
    input received at each step s, and entries for steps after t never act.
    """

    config: ClassVar[type[BaseModel]] = _HistoryGainConfig
    ports: ClassVar[Ports] = Ports(
        inputs={"input": PortType(label="Input", dtype="vector")},
        outputs={"output": PortType(label="Output", dtype="vector")},
        required_inputs=("input",),
    )
    component_options: ClassVar[ComponentOptions] = ComponentOptions(
        instantaneous=True,
        output_prototype_fn=_history_output,
        input_prototype_parameter=InputPrototypeParameter("input", "resolved_input", _history_input),
        build_context_fields=("resolved_input",),
    )
    model_facts = ModelFacts(
        values=(ModelValue("gain", "parameter_gain", "parameter"),),
        configuration_slots=("step_index", "history_index"),
        trial_step_limit=_trial_limit,
    )

    authored_gain: Array | None
    parameter_gain: Array | None
    step_index: StateIndex
    history_index: StateIndex

    def __init__(self, gain: PyTree, *, resolved_input: _HistoryInput | None = None):
        if isinstance(gain, BaseModel) and not _parse_array_value_payload(gain):
            gain = json_value(gain)
        parameter = _parameter(gain)
        resolved = _history_input({"gain": gain, "resolved_input": resolved_input}, None)
        if parameter is None:
            if declaration := _parse_array_value_payload(gain):
                gain = materialize_array_value(declaration)
            self.authored_gain = jnp.asarray(gain, dtype=resolved["dtype"])
            self.parameter_gain = None
        else:
            shape = (parameter.steps, parameter.outputs, parameter.steps, resolved["width"])
            self.parameter_gain = jnp.zeros(shape, dtype=resolved["dtype"])
            self.authored_gain = None
        steps, _, _, width = self.matrix.shape
        self.step_index = StateIndex(0)
        self.history_index = StateIndex(jnp.zeros((steps, width), dtype=resolved["dtype"]))

    @property
    def matrix(self) -> Array:
        if self.parameter_gain is not None:
            return self.parameter_gain
        assert self.authored_gain is not None
        return self.authored_gain

    def configuration_values(self):
        gain = self.parameter_gain
        if gain is None:
            return {"gain": self.authored_gain}
        return {"gain": _HistoryParameter(kind="parameter", outputs=gain.shape[1], steps=gain.shape[0])}

    def __call__(self, inputs: dict[str, PyTree], state: State, *, key: PRNGKeyArray):
        step = state.get(self.step_index)
        history = state.get(self.history_index).at[step].set(inputs["input"], mode="drop")
        gain = jnp.take(self.matrix, step, axis=0, mode="fill")
        state = state.set(self.step_index, step + 1).set(self.history_index, history)
        return {"output": jnp.einsum("osi,si->o", gain, history)}, state
