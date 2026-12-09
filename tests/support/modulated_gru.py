"""Recurrent cells for initialising one Model from another's checkpoint.

`ModulatedGRU` subclasses `feedbax.GRU` and adds one learned value, as rlrmp3's ModulatedGRU does. `TwinGRU` is not
a subclass: it declares the GRU's values under the same names, fields and shapes, so only the declared inheritance
tells the two apart.
"""

from typing import Any, ClassVar

import equinox as eqx
from equinox.nn import StateIndex
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array

from feedbax.builtins.runtime.components import GRU, GRUState
from feedbax.contracts.model_values import ModelFacts, ModelValue
from feedbax.runtime.graph import Component


class ModulatedGRU(GRU):
    """A GRU whose new hidden state is scaled by one plus a learned modulation."""

    model_facts = ModelFacts(
        values=(*GRU.model_facts.values, ModelValue("modulation", "modulation", "parameter")),
        states=GRU.model_facts.states,
        optional_state_flag="stateful",
    )

    modulation: Array

    def __init__(self, input_size=4, hidden_size=4, dtype="float32", stateful=True, *, use_bias=True, key):
        cell, modulation = jr.split(key)
        super().__init__(input_size, hidden_size, dtype, stateful, use_bias=use_bias, key=cell)
        self.modulation = 0.1 * jr.normal(modulation, (self.hidden_size,), dtype)

    def __call__(self, inputs, state, *, key):
        hidden = inputs.get("hidden")
        if hidden is None:
            hidden = state.get(self.state_index).hidden
        new_hidden = self.cell(inputs["input"], hidden) * (1 + self.modulation)
        state = state.set(self.state_index, GRUState(hidden=new_hidden, output=new_hidden))
        return {"output": new_hidden, "hidden": new_hidden}, state


class TwinGRU(Component):
    """The GRU's behaviour and value names on a type that does not inherit them."""

    model_facts = GRU.model_facts
    config: ClassVar = GRU.config
    ports: ClassVar = GRU.ports
    component_options: ClassVar = GRU.component_options
    config_bindings: ClassVar = GRU.config_bindings

    cell: eqx.nn.GRUCell
    input_size: int = eqx.field(static=True)
    hidden_size: int = eqx.field(static=True)
    dtype: Any = eqx.field(static=True)
    state_index: StateIndex | None

    def __init__(self, input_size=4, hidden_size=4, dtype="float32", stateful=True, *, use_bias=True, key):
        self.input_size, self.hidden_size, self.dtype = int(input_size), int(hidden_size), jnp.dtype(dtype).name
        self.cell = eqx.nn.GRUCell(self.input_size, self.hidden_size, use_bias=use_bias, dtype=dtype, key=key)
        hidden = jnp.zeros(self.hidden_size, dtype=dtype)
        self.state_index = StateIndex(GRUState(hidden=hidden, output=hidden)) if stateful else None

    @property
    def stateful(self) -> bool:
        return self.state_index is not None

    __call__ = GRU.__call__

    @classmethod
    def from_config(cls, config, **context):
        context.setdefault("key", jr.PRNGKey(0))
        return super().from_config(config, **context)
