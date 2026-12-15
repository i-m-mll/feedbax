"""A component whose learned value has the name of the field that states where it starts."""

from typing import Annotated, ClassVar

import jax.numpy as jnp
from jaxtyping import Array
from pydantic import BaseModel, ConfigDict, Field

from feedbax.contracts.component import PortType
from feedbax.contracts.model_values import ModelFacts, ModelValue
from feedbax.contracts.portable import ComponentOptions, Ports
from feedbax.runtime.graph import Component
from feedbax.runtime.prototypes import zeros_prototype


class _StartedGainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    gain: list[Annotated[list[float], Field(min_length=1)]] = Field(default=[[1.0]], title="Gain")


class StartedGain(Component):
    """A matrix gain that training starts from the stated one."""

    model_facts = ModelFacts(values=(ModelValue("gain", "matrix", "parameter"),))
    config: ClassVar = _StartedGainConfig
    ports: ClassVar = Ports(
        inputs={"input": PortType(label="Input", dtype="vector")},
        outputs={"output": PortType(label="Output", dtype="vector")}, required_inputs=("input",),
    )
    component_options: ClassVar = ComponentOptions(
        instantaneous=True,
        output_prototype_fn=lambda params, inputs: {"output": zeros_prototype((len(params["gain"]),), "float32")},
    )

    matrix: Array

    def __init__(self, gain):
        self.matrix = jnp.asarray(gain, dtype=jnp.float32)

    def configuration_values(self):
        return {"gain": self.matrix}

    def __call__(self, inputs, state, *, key):
        return {"output": self.matrix @ inputs["input"]}, state
