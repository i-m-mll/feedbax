"""A constant or step-indexed matrix gain."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, ClassVar, Literal, TypedDict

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


class _GainParameter(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["parameter"]
    outputs: int = Field(gt=0)
    steps: int | None = Field(default=None, gt=0)


_Row = Annotated[list[float], Field(min_length=1)]
_Matrix = Annotated[list[_Row], Field(min_length=1)]
_Schedule = Annotated[list[_Matrix], Field(min_length=1)]


class _MatrixGainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    gain: _Matrix | _Schedule | _GainParameter | ArrayValueSpec = Field(
        default=[[1.0]],
        json_schema_extra={"feedbax": {"type": "object"}},
    )


class _GainInput(TypedDict):
    width: int
    dtype: str


def _parameter(value: Any) -> _GainParameter | None:
    if isinstance(value, _GainParameter):
        return value
    if isinstance(value, Mapping) and value.get("kind") == "parameter":
        return _GainParameter.model_validate(value)
    return None


def _matrix_shape(value: Any) -> tuple[int, ...]:
    if declaration := _parse_array_value_payload(value):
        shape = declaration.shape
    else:
        try:
            shape = np.shape(value)
        except ValueError as error:
            raise ValueError("Matrix Gain needs equally sized rows and matrices.") from error
    if len(shape) not in (2, 3) or any(size < 1 for size in shape):
        raise ValueError("Matrix Gain needs a nonempty matrix or a schedule of nonempty matrices.")
    return shape


def _gain_input(params: Mapping[str, Any], prototype: Any) -> _GainInput:
    gain = params["gain"]
    parameter = _parameter(gain)
    resolved = params.get("resolved_input")
    shape = getattr(prototype, "shape", ())
    if prototype is not None and len(shape) != 1:
        raise ValueError(f"Matrix Gain input needs a vector, got shape {shape}.")
    if parameter is None:
        width = _matrix_shape(gain)[-1]
    elif shape:
        width = shape[0]
    elif resolved is not None:
        width = resolved["width"]
    else:
        raise ValueError("Matrix Gain parameter needs a connected input vector.")
    dtype = prototype.dtype if prototype is not None else resolved["dtype"] if resolved is not None else None
    expected = control_vector_prototype(width, dtype)
    if prototype is not None:
        require_control_vector(prototype, expected, port="Matrix Gain input")
    return {"width": expected.shape[0], "dtype": expected.dtype.name}


def _gain_output(params: Mapping[str, Any], inputs: Mapping[str, Any]) -> dict[str, Any]:
    resolved = _gain_input(params, inputs.get("input"))
    gain = params["gain"]
    parameter = _parameter(gain)
    outputs = _matrix_shape(gain)[-2] if parameter is None else parameter.outputs
    return {"output": zeros_prototype((outputs,), resolved["dtype"])}


def _trial_limit(params: Mapping[str, Any]) -> int | None:
    gain = params.get("gain")
    if gain is None:
        return None
    if parameter := _parameter(gain):
        return parameter.steps
    shape = _matrix_shape(gain)
    return shape[0] if len(shape) == 3 else None


class MatrixGain(Component):
    """Multiply a vector by one matrix or by a matrix from a step-indexed schedule."""

    config: ClassVar[type[BaseModel]] = _MatrixGainConfig
    ports: ClassVar[Ports] = Ports(
        inputs={"input": PortType(label="Input", dtype="vector")},
        outputs={"output": PortType(label="Output", dtype="vector")},
        required_inputs=("input",),
    )
    component_options: ClassVar[ComponentOptions] = ComponentOptions(
        instantaneous=True,
        output_prototype_fn=_gain_output,
        input_prototype_parameter=InputPrototypeParameter("input", "resolved_input", _gain_input),
        build_context_fields=("resolved_input",),
    )
    model_facts = ModelFacts(
        values=(ModelValue("gain", "parameter_gain", "parameter"),),
        configuration_slots=("step_index",),
        trial_step_limit=_trial_limit,
    )

    authored_gain: Array | None
    parameter_gain: Array | None
    step_index: StateIndex | None

    def __init__(self, gain: PyTree, *, resolved_input: _GainInput | None = None):
        if isinstance(gain, BaseModel) and not _parse_array_value_payload(gain):
            gain = json_value(gain)
        parameter = _parameter(gain)
        resolved = _gain_input({"gain": gain, "resolved_input": resolved_input}, None)
        if parameter is None:
            if declaration := _parse_array_value_payload(gain):
                gain = materialize_array_value(declaration)
            self.authored_gain = jnp.asarray(gain, dtype=resolved["dtype"])
            self.parameter_gain = None
        else:
            shape = (parameter.outputs, resolved["width"])
            if parameter.steps is not None:
                shape = (parameter.steps, *shape)
            self.parameter_gain = jnp.zeros(shape, dtype=resolved["dtype"])
            self.authored_gain = None
        self.step_index = StateIndex(0) if self.matrix.ndim == 3 else None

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
        return {"gain": _GainParameter(
            kind="parameter", outputs=gain.shape[-2], steps=gain.shape[0] if gain.ndim == 3 else None,
        )}

    def __call__(self, inputs: dict[str, PyTree], state: State, *, key: PRNGKeyArray):
        matrix = self.matrix
        if self.step_index is not None:
            step = state.get(self.step_index)
            state = state.set(self.step_index, step + 1)
            matrix = jnp.take(matrix, step, axis=0, mode="fill")
        return {"output": matrix @ inputs["input"]}, state
