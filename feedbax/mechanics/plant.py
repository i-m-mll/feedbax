"""Biomechanical plant models.

:copyright: Copyright 2023-2024 by MLL <mll@mll.bio>.
:license: Apache 2.0. See LICENSE for details.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Mapping
import logging
from typing import Generic, Optional

import equinox as eqx
from equinox import Module
import jax.numpy as jnp
import jax.tree as jt
from jaxtyping import Array, PRNGKeyArray, PyTree, Scalar

from feedbax.mechanics.dynamics import AbstractDynamicalSystem
from feedbax.mechanics.muscle import MuscleState
from feedbax.mechanics.skeleton.skeleton import AbstractSkeleton
from feedbax.runtime.state import StateBounds, StateT, clip_state


logger = logging.getLogger(__name__)


class PlantState(Module, Generic[StateT]):
    """State of a biomechanical plant.

    Attributes:
        skeleton: The skeletal state.
        muscles: The muscle state, if present.
    """

    skeleton: StateT
    muscles: Optional[MuscleState] = None


class DynamicsComponent(eqx.Module, Generic[StateT]):
    dynamics: AbstractDynamicalSystem
    where_input: Callable[[PyTree[Array], StateT], PyTree[Array]]
    where_state: Callable[[StateT], PyTree[Array]]


class AbstractPlant(AbstractDynamicalSystem[PlantState]):
    """Base class for plant models combining kinematics and dynamics."""

    skeleton: AbstractSkeleton
    clip_states: bool = True

    def vector_field(
        self, t: Scalar, state: PlantState, input: PyTree[Array]
    ) -> PlantState:
        d_state = jt.map(jnp.zeros_like, state)
        for component in self.dynamics_spec.values():
            d_state = eqx.tree_at(
                component.where_state,
                d_state,
                component.dynamics.vector_field(
                    t,
                    component.where_state(state),
                    component.where_input(input, state),
                ),
            )
        return d_state

    def kinematics_update(
        self,
        input: PyTree[Array],
        state: PlantState,
        *,
        key: Optional[PRNGKeyArray] = None,
    ) -> PlantState:
        """Prepare the state for integration, including any instantaneous actuation."""
        return self.project_state(state)

    def project_state(self, state: PlantState) -> PlantState:
        """Apply enabled state bounds without advancing kinematics or actuation.

        Integrators use this on each accepted step before observing or storing it.
        The projection preserves unbounded leaves and each leaf's storage dtype.
        """
        skeleton = self.skeleton.project_state(state.skeleton)
        if skeleton is not state.skeleton:
            state = PlantState(skeleton=skeleton, muscles=state.muscles)
        if not self.clip_states:
            return state
        return jt.map(
            lambda bounds, value: value if bounds is None else clip_state(bounds, value),
            self.bounds,
            state,
            is_leaf=lambda x: x is None or isinstance(x, StateBounds),
        )

    @property
    def bounds(self) -> PyTree[StateBounds]:
        return PlantState(
            skeleton=getattr(self.skeleton, "bounds", StateBounds(low=None, high=None)),
            muscles=None,
        )

    @property
    def input_size(self) -> int:
        return self.skeleton.input_size

    @property
    def dynamics_spec(self) -> Mapping[str, DynamicsComponent[PlantState]]:
        """Mapping of differential components. Subclasses may override."""
        raise NotImplementedError

    @abstractmethod
    def init(self, *, key: PRNGKeyArray) -> PlantState:
        """Return a default plant state."""
        ...


class DirectForceInput(AbstractPlant):
    """Skeleton controlled directly by external forces/torques."""

    skeleton: AbstractSkeleton
    clip_states: bool

    def __init__(
        self,
        skeleton: AbstractSkeleton,
        clip_states: bool = True,
        *,
        key: Optional[PRNGKeyArray] = None,
    ):
        self.skeleton = skeleton
        self.clip_states = clip_states

    @property
    def dynamics_spec(self) -> Mapping[str, DynamicsComponent[PlantState]]:
        return dict(
            {
                "skeleton": DynamicsComponent[PlantState](
                    dynamics=self.skeleton,
                    where_input=lambda input, state: input,
                    where_state=lambda state: state.skeleton,
                )
            }
        )

    @property
    def memory_spec(self) -> PyTree[bool]:
        return PlantState(
            skeleton=True,
            muscles=False,
        )

    def init(self, *, key: PRNGKeyArray) -> PlantState:
        return PlantState(
            skeleton=self.skeleton.init(key=key),
            muscles=None,
        )
