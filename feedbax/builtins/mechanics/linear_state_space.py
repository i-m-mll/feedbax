"""Linear state-space mechanics components."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal

from equinox import Module, field
from equinox.nn import State, StateIndex
import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm
from jaxtyping import Array, PRNGKeyArray, PyTree
import numpy as np

from feedbax.contracts.component_history import Change, History
from feedbax.contracts.component import PortType
from feedbax.contracts.model_values import ModelFacts, StateReset, StateValue, TrialParameter
from feedbax.runtime.graph import Component
from feedbax.runtime.prototypes import zeros_prototype
from feedbax.contracts.portable import Ports, ConfigBinding, ComponentOptions, StateSignal
from pydantic import Field
from feedbax.runtime.state import CartesianState
from feedbax.contracts.array_values import (
    ARRAY_VALUE_SCHEMA_ID,
    ARRAY_VALUE_SCHEMA_VERSION,
    SparseCooArrayValueSpec,
    SparseCooEntrySpec,
    materialize_array_value,
)


class StructuralLinearDynamicsPerturbation(Module):
    """Trial-constant structural change to a discrete linear transition.

    ``delta_A`` is expressed in the same discrete-time domain as the nominal
    transition matrix. When active, the effective transition is
    ``A + scale * delta_A``. This contract does not project the change through
    an input or disturbance matrix.
    """

    delta_A: Array
    scale: Array
    active: Array

    def __init__(
        self,
        delta_A: Array,
        *,
        scale: float | Array = 1.0,
        active: bool | Array = True,
    ):
        delta_A = jnp.asarray(delta_A)
        if not jnp.issubdtype(delta_A.dtype, jnp.floating):
            delta_A = delta_A.astype(float)
        if delta_A.ndim != 2 or delta_A.shape[0] != delta_A.shape[1]:
            raise ValueError("delta_A must be a square matrix.")
        self.delta_A = delta_A
        self.scale = jnp.asarray(scale, dtype=delta_A.dtype)
        self.active = jnp.asarray(active, dtype=bool)
        if self.scale.ndim != 0:
            raise ValueError("scale must be scalar.")
        if self.active.ndim != 0:
            raise ValueError("active must be scalar.")

    @classmethod
    def from_entries(
        cls,
        shape: Sequence[int],
        entries: Sequence[tuple[int, int, float]],
        *,
        scale: float | Array = 1.0,
        active: bool | Array = True,
    ) -> StructuralLinearDynamicsPerturbation:
        """Construct a dense runtime perturbation from sparse authored entries."""

        declaration = SparseCooArrayValueSpec(
            schema_id=ARRAY_VALUE_SCHEMA_ID,
            schema_version=ARRAY_VALUE_SCHEMA_VERSION,
            encoding="sparse_coo",
            shape=tuple(shape),
            dtype="float32",
            nonfinite="forbid",
            fill=0.0,
            entries=tuple(
                SparseCooEntrySpec(coordinate=(row, column), value=value)
                for row, column, value in entries
            ),
        )
        return cls(materialize_array_value(declaration), scale=scale, active=active)

    def effective_transition(self, transition: Array) -> Array:
        """Apply the change in the nominal floating-point matrix's dtype.

        When enabled, cast the stored scale and delta to the nominal dtype
        before multiplying and adding. When disabled, return the nominal
        matrix directly.
        """
        transition = jnp.asarray(transition)
        if transition.shape != self.delta_A.shape:
            raise ValueError("delta_A must have the same shape as the transition matrix.")
        if not jnp.issubdtype(transition.dtype, jnp.floating):
            raise TypeError("The nominal transition matrix must have a floating-point dtype.")

        def apply_change() -> Array:
            scale = self.scale.astype(transition.dtype)
            delta_A = self.delta_A.astype(transition.dtype)
            return transition + scale * delta_A

        return jax.lax.cond(self.active, apply_change, lambda: transition)


def structural_linear_transition(
    transition: Array,
    state: Array,
    perturbation: StructuralLinearDynamicsPerturbation,
) -> Array:
    """Apply a floating-point structural transition without an additive input channel."""
    return perturbation.effective_transition(transition) @ state


class LinearStateSpaceState(Module):
    """State for a discrete linear state-space mechanics component.

    Attributes:
        vector: Raw state vector, shape ``[n_state]``.
    """

    vector: Array


def linear_state_space_output_prototype(
    params: Mapping[str, Any],
    inputs: Mapping[str, Any],
) -> dict[str, Any]:
    """Return LinearStateSpace effector/state prototypes from matrices and slices."""

    dtype = jax.dtypes.canonicalize_dtype(float)
    a_matrix = np.asarray(params["A"], dtype=dtype)
    b_matrix = np.asarray(params["B"], dtype=dtype)
    state_dim = int(a_matrix.shape[0])
    pos_start, pos_stop = (int(value) for value in params.get("pos_slice", [0, 2]))
    vel_start, vel_stop = (int(value) for value in params.get("vel_slice", [2, 4]))
    force_dim = int(b_matrix.shape[1]) if b_matrix.ndim == 2 else 0
    return {
        "effector": CartesianState(
            pos=zeros_prototype((pos_stop - pos_start,), dtype),
            vel=zeros_prototype((vel_stop - vel_start,), dtype),
            force=zeros_prototype((force_dim,), dtype),
        ),
        "state": zeros_prototype((state_dim,), dtype),
    }


_DEFAULT_CONTINUOUS_A = (
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
    (0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0),
)
_DEFAULT_CONTINUOUS_B = ((0.0, 0.0), (0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
_DEFAULT_DISCRETE_A = (
    (1.0, 0.0, 0.01, 0.0),
    (0.0, 1.0, 0.0, 0.01),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)
_DEFAULT_DISCRETE_B = ((0.0, 0.0), (0.0, 0.0), (0.01, 0.0), (0.0, 0.01))
_PLANT_STATE = StateValue(
    "vector", ("vector",), "1", "unit", ("state",), output_leaves=(("state",),), reset=StateReset(),
)


def _drop_label(params):
    return {name: value for name, value in params.items() if name != "label"}

def _materialize_dt(params):
    return {"dt": 0.01, **params}


class LinearStateSpacePlant(Component):
    """Shared step and state projections for discrete transitions."""

    model_facts = ModelFacts(states=(_PLANT_STATE,))
    ports = Ports(
        inputs={"force": PortType(label="Force", dtype="vector"), "epsilon": PortType(label="Disturbance", dtype="vector")},
        outputs={"effector": PortType(label="Effector", dtype="state"), "state": PortType(label="State", dtype="vector")},
        output_leaves={("state",): StateSignal("vector")},
    )
    config_bindings = (ConfigBinding(path="state_index.init.vector", name="initial_state"),)
    component_options = ComponentOptions(
        output_prototype_fn=linear_state_space_output_prototype,
        state_only_outputs=("effector", "state"),
        reset_outputs=("effector", "state"),
    )

    A: Array
    B: Array
    B_w: Array
    dt: float
    pos_slice: tuple[int, int] = field(static=True)
    vel_slice: tuple[int, int] = field(static=True)
    state_index: StateIndex

    def __init__(
        self,
        A: Any,
        B: Any,
        B_w: Any,
        dt: float,
        initial_state: Any,
        pos_slice: tuple[int, int],
        vel_slice: tuple[int, int],
    ):
        self.A = jnp.asarray(A, dtype=float)
        self.B = jnp.asarray(B, dtype=float)
        self.dt = float(dt)
        self.pos_slice = tuple(int(x) for x in pos_slice)
        self.vel_slice = tuple(int(x) for x in vel_slice)

        if self.A.ndim != 2 or self.A.shape[0] != self.A.shape[1]:
            raise ValueError("A must be a square matrix.")
        if self.B.ndim != 2 or self.B.shape[0] != self.A.shape[0]:
            raise ValueError("B must have shape [n_state, n_input].")

        n_state = self.A.shape[0]
        if B_w is None:
            self.B_w = jnp.zeros((n_state, 0), dtype=self.A.dtype)
        else:
            self.B_w = jnp.asarray(B_w, dtype=float)
            if self.B_w.ndim != 2 or self.B_w.shape[0] != n_state:
                raise ValueError("B_w must have shape [n_state, n_epsilon].")

        if initial_state is None:
            vector = jnp.zeros(n_state, dtype=self.A.dtype)
        else:
            vector = jnp.asarray(initial_state, dtype=float)
            if vector.shape != (n_state,):
                raise ValueError("initial_state must have shape [n_state].")

        self.state_index = StateIndex(LinearStateSpaceState(vector=vector))

    def _effector(self, vector: Array, force: Array) -> CartesianState:
        pos_start, pos_stop = self.pos_slice
        vel_start, vel_stop = self.vel_slice
        return CartesianState(
            pos=vector[pos_start:pos_stop],
            vel=vector[vel_start:vel_stop],
            force=force,
        )

    @abstractmethod
    def _transition(self, state: State) -> Array:
        """Return the transition matrix for this trial."""

    def __call__(
        self,
        inputs: dict[str, PyTree],
        state: State,
        *,
        key: PRNGKeyArray,
    ) -> tuple[dict[str, PyTree], State]:
        current: LinearStateSpaceState = state.get(self.state_index)
        force = jnp.asarray(inputs["force"], dtype=self.A.dtype)
        epsilon = jnp.asarray(
            inputs.get("epsilon", jnp.zeros((self.B_w.shape[1],), dtype=self.A.dtype)),
            dtype=self.A.dtype,
        )

        vector = self._transition(state) @ current.vector + self.B @ force + self.B_w @ epsilon
        next_state = LinearStateSpaceState(vector=vector)
        state = state.set(self.state_index, next_state)
        return {
            "effector": self._effector(vector, force),
            "state": vector,
        }, state

    def state_view(self, state: State) -> LinearStateSpaceState:
        return state.get(self.state_index)

    def initial_outputs(self, state_value: PyTree | None) -> dict[str, PyTree]:
        if state_value is None:
            return {}
        return {
            "effector": self._effector(
                state_value.vector,
                jnp.zeros((self.B.shape[1],), dtype=self.A.dtype),
            ),
            "state": state_value.vector,
        }


Discretization = Literal["exact", "euler"]


def _discretize(
    A: Array, B: Array, B_w: Array, dt: float, method: Discretization,
) -> tuple[Array, Array, Array]:
    if method == "euler":
        return jnp.eye(A.shape[0], dtype=A.dtype) + dt * A, dt * B, dt * B_w
    if method != "exact":
        raise ValueError("Discretization must be exact or Euler.")
    states, inputs = B.shape
    control_width = inputs + B_w.shape[1]
    upper = jnp.concatenate((A, B, B_w), axis=1)
    lower = jnp.zeros((control_width, states + control_width), dtype=A.dtype)
    transition = expm(dt * jnp.concatenate((upper, lower), axis=0))[:states]
    return transition[:, :states], transition[:, states:states + inputs], transition[:, states + inputs:]


class LinearStateSpace(LinearStateSpacePlant):
    """Continuous linear state-space mechanics, discretized once at the Model Step.

    The default zero-order hold is exact for force and disturbance values held
    over one sample. Euler also holds those inputs fixed during the step.
    Feedback reads the pre-step state and outputs expose the advanced state.
    """

    component_history = History(first_revision=3)
    config_bindings = (
        *LinearStateSpacePlant.config_bindings,
        ConfigBinding(path="continuous_A", name="A"),
        ConfigBinding(path="continuous_B", name="B"),
        ConfigBinding(path="continuous_B_w", name="B_w"),
    )

    continuous_A: Array
    continuous_B: Array
    continuous_B_w: Array | None
    discretization: Discretization = field(static=True)

    def __init__(
        self,
        A: Annotated[Any, Field(json_schema_extra={"feedbax": {"type": "array"}})] = _DEFAULT_CONTINUOUS_A,
        B: Annotated[Any, Field(json_schema_extra={"feedbax": {"type": "array"}})] = _DEFAULT_CONTINUOUS_B,
        B_w: Annotated[Any, Field(json_schema_extra={"feedbax": {"type": "array"}})] = None,
        dt: Annotated[float, Field(ge=0)] = 1.0,
        initial_state: Annotated[Any, Field(json_schema_extra={"feedbax": {"type": "array"}})] = None,
        pos_slice: tuple[int, int] = (0, 2),
        vel_slice: tuple[int, int] = (2, 4),
        discretization: Discretization = "exact",
    ):
        super().__init__(A, B, B_w, dt, initial_state, pos_slice, vel_slice)
        self.continuous_A = self.A
        self.continuous_B = self.B
        self.continuous_B_w = self.B_w if B_w is not None else None
        self.discretization = discretization
        self.A, self.B, self.B_w = _discretize(self.A, self.B, self.B_w, self.dt, discretization)

    def _transition(self, state: State) -> Array:
        return self.A


_DEFAULT_DELTA_A = SparseCooArrayValueSpec(
    schema_id=ARRAY_VALUE_SCHEMA_ID,
    schema_version=ARRAY_VALUE_SCHEMA_VERSION,
    encoding="sparse_coo",
    shape=(4, 4),
    dtype="float32",
    nonfinite="forbid",
    fill=0.0,
    entries=(),
).model_dump(mode="json")


class StructuralLinearStateSpace(LinearStateSpacePlant):
    """Discrete linear mechanics with a task-selectable structural ``delta_A``.

    Unlike force-port interventions, the perturbation changes the matrix that
    advances the state. Parameters live in an Equinox ``StateIndex`` so an
    task can select one constant signed, nominal, or zero variant in its
    trial initial state.
    """

    component_history = History(Change(2, migrate=_drop_label), Change(3, migrate=_materialize_dt))
    model_facts = ModelFacts(
        states=(_PLANT_STATE,),
        configuration_slots=("structural_params_index",),
        trial_parameters=(TrialParameter("active", "boolean"), TrialParameter("scale", "real", dtype_from="state")),
    )
    config_bindings = (
        *LinearStateSpacePlant.config_bindings,
        ConfigBinding(
            path="structural_params_index.init", group=StructuralLinearDynamicsPerturbation
        ),
    )

    structural_params_index: StateIndex

    def __init__(
        self,
        A: Annotated[Any, Field(json_schema_extra={"feedbax": {"type": "array"}})] = _DEFAULT_DISCRETE_A,
        B: Annotated[Any, Field(json_schema_extra={"feedbax": {"type": "array"}})] = _DEFAULT_DISCRETE_B,
        *,
        delta_A: Annotated[
            Any, Field(json_schema_extra={"feedbax": {"type": "object"}})
        ] = _DEFAULT_DELTA_A,
        B_w: Annotated[Any, Field(json_schema_extra={"feedbax": {"type": "array"}})] = None,
        dt: Annotated[float, Field(ge=0)] = 1.0,
        initial_state: Annotated[
            Any, Field(json_schema_extra={"feedbax": {"type": "array"}})
        ] = None,
        pos_slice: tuple[int, int] = (0, 2),
        vel_slice: tuple[int, int] = (2, 4),
        scale: float = 1.0,
        active: bool = False,
    ):
        super().__init__(
            A=A,
            B=B,
            B_w=B_w,
            dt=dt,
            initial_state=initial_state,
            pos_slice=pos_slice,
            vel_slice=vel_slice,
        )
        if isinstance(delta_A, Mapping):
            delta_A = materialize_array_value(delta_A)
        params = StructuralLinearDynamicsPerturbation(
            delta_A=jnp.asarray(delta_A, dtype=self.A.dtype),
            scale=scale,
            active=active,
        )
        if params.delta_A.shape != self.A.shape:
            raise ValueError("delta_A must have the same shape as A.")
        self.structural_params_index = StateIndex(params)

    def _transition(self, state: State) -> Array:
        params: StructuralLinearDynamicsPerturbation = state.get(self.structural_params_index)
        return params.effective_transition(self.A)
