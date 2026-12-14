"""A one-dimensional mass driven by a force source, composed from acausal leaves, as a fixture for ``DAEComponent``."""

from __future__ import annotations

import diffrax as dfx
import equinox as eqx
import jax.numpy as jnp

from feedbax.acausal import AcausalConnection
from feedbax.builtins.acausal.system import AcausalSystem, AcausalSystemState
from feedbax.builtins.acausal.translational import (
    ForceSource,
    Ground,
    LinearDamper,
    Mass,
    PositionSensor,
    VelocitySensor,
)


class DrivenMass(AcausalSystem):
    """A mass pushed by the ``force`` input, with ``position`` and ``velocity`` sensed, and an optional damper to
    ground. It starts at rest at the origin, or with ``initial_velocity``."""

    initial_velocity: float = eqx.field(static=True)

    def __init__(
        self,
        mass: float = 1.0,
        damping: float | None = None,
        dt: float = 0.01,
        solver_type: type[dfx.AbstractSolver] = dfx.Euler,
        initial_velocity: float = 0.0,
    ):
        elements = {
            "mass": Mass("mass", mass=mass),
            "force": ForceSource("force"),
            "position": PositionSensor("position"),
            "velocity": VelocitySensor("velocity"),
        }
        connections = [
            AcausalConnection(("force", "flange"), ("mass", "flange")),
            AcausalConnection(("position", "flange"), ("mass", "flange")),
            AcausalConnection(("velocity", "flange"), ("mass", "flange")),
        ]
        if damping is not None:
            elements |= {"ground": Ground("ground"), "damper": LinearDamper("damper", damping=damping)}
            connections += [
                AcausalConnection(("ground", "flange"), ("damper", "flange_a")),
                AcausalConnection(("damper", "flange_b"), ("mass", "flange")),
            ]
        self.initial_velocity = initial_velocity
        super().__init__(elements, connections, dt=dt, solver_type=solver_type)

    def velocity_index(self) -> int:
        return self._layout.var_index(self._layout.resolve("mass.flange.vel"))

    def init_system_state(self, *, key) -> AcausalSystemState:
        y = jnp.zeros(self._layout.total_size)
        return AcausalSystemState(y=y.at[self.velocity_index()].set(self.initial_velocity))
