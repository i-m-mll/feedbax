from dataclasses import replace

from equinox.nn import StateIndex
import jax.numpy as jnp

from feedbax.builtins.runtime.components import Linear
from feedbax.contracts.component import PortType
from feedbax.contracts.model_values import ModelFacts, ModelValue, StateValue
from feedbax.contracts.portable import ComponentOptions, Ports
from feedbax.runtime.graph import Component
from feedbax.runtime.prototypes import zeros_prototype


class ObservedReadout(Linear):
    component_options = replace(Linear.component_options, instantaneous=False)
    model_facts = ModelFacts(
        values=(
            ModelValue("transform", "layer.weight", "parameter"),
            ModelValue("offset", "layer.bias", "parameter"),
        ),
        states=(StateValue("last", (), "1", "unit", ("output",)),),
    )

    state_index: StateIndex

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.state_index = StateIndex(jnp.zeros(self.output_size, dtype=self.dtype))

    def __call__(self, inputs, state, *, key):
        outputs, state = super().__call__(inputs, state, key=key)
        return outputs, state.set(self.state_index, outputs["output"])

    def initial_outputs(self, value):
        return {"output": value}


class ScaledRecord(Component):
    """Records a pair of signals times a stated gain. It has no learned value."""

    ports = Ports({"input": PortType(label="Input", dtype="vector")}, {"output": PortType(label="Output", dtype="vector")})
    component_options = ComponentOptions(
        instantaneous=False, output_prototype_fn=lambda params, inputs: {"output": zeros_prototype((2,), "float32")},
    )
    model_facts = ModelFacts(
        values=(ModelValue("gain", "gain", "source"),), states=(StateValue("last", (), "1", "unit", ("output",)),),
    )

    gain: float
    state_index: StateIndex

    def __init__(self, gain: float = 1.0):
        self.gain = gain
        self.state_index = StateIndex(jnp.zeros(2))

    def __call__(self, inputs, state, *, key):
        output = self.gain * inputs["input"]
        return {"output": output}, state.set(self.state_index, output)

    def initial_outputs(self, value):
        return {"output": value}
