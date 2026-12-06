"""Tests for the acausal modeling framework.

Covers assembly, physics correctness, JIT/grad compatibility, and
numerical stability for both translational and rotational domains.

:copyright: Copyright 2024-2025 by MLL <mll@mll.bio>.
:license: Apache 2.0.  See LICENSE for details.
"""

import pytest
import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx

from feedbax.runtime.graph import init_state_from_component
from feedbax.acausal import AcausalConnection
from feedbax.builtins.acausal.system import AcausalSystem
from feedbax.builtins.acausal.translational import (
    ForceSensor,
    ForceSource,
    Ground,
    LinearDamper,
    LinearSpring,
    Mass,
    PositionSensor,
    VelocitySensor,
)
from feedbax.builtins.acausal.rotational import (
    GearRatio,
    Inertia,
    TorsionalSpring,
)
from feedbax.acausal.assembly import _topo_sort_through_eqs
from feedbax.acausal.base import (
    AcausalElement,
    AcausalEquation,
    AcausalPort,
    Domain,
)
from feedbax.mechanics.dae import DAEState

pytestmark = [pytest.mark.usefixtures("enable_jax_x64"), pytest.mark.feedbax_contract]


def test_through_equation_cycle_rejected() -> None:
    equations = [
        AcausalEquation(
            lhs_var="a.force",
            rhs_fn=lambda vals: vals["b.force"],
            depends_on=("b.force",),
            is_through_def=True,
        ),
        AcausalEquation(
            lhs_var="b.force",
            rhs_fn=lambda vals: vals["a.force"],
            depends_on=("a.force",),
            is_through_def=True,
        ),
    ]

    with pytest.raises(ValueError, match="Cyclic through-variable dependency"):
        _topo_sort_through_eqs(equations)


def test_duplicate_through_equation_definition_rejected() -> None:
    equations = [
        AcausalEquation(
            lhs_var="a.force",
            rhs_fn=lambda vals: vals["x"],
            depends_on=("x",),
            is_through_def=True,
        ),
        AcausalEquation(
            lhs_var="a.force",
            rhs_fn=lambda vals: vals["y"],
            depends_on=("y",),
            is_through_def=True,
        ),
    ]

    with pytest.raises(ValueError, match="Duplicate through-variable definition"):
        _topo_sort_through_eqs(equations)


def test_unresolved_through_dependency_rejected_during_assembly() -> None:
    broken = AcausalElement(name="broken")
    broken.ports["flange"] = AcausalPort(
        name="flange", label="Flange",
        domain=Domain.TRANSLATIONAL,
        across_vars=("pos", "vel"),
        through_var="force",
    )
    broken.equations.append(
        AcausalEquation(
            lhs_var="broken.flange.force",
            rhs_fn=lambda vals: vals["missing.flange.force"],
            depends_on=("missing.flange.force",),
            is_through_def=True,
        )
    )

    with pytest.raises(ValueError, match="Unresolved acausal through-variable dependency"):
        AcausalSystem(elements={"broken": broken}, connections=[])


# =========================================================================
# Fixtures
# =========================================================================

def _make_msd(
    mass: float = 1.0,
    stiffness: float = 10.0,
    damping: float = 0.5,
    dt: float = 0.001,
) -> AcausalSystem:
    """Create a mass-spring-damper system attached to a wall."""
    return AcausalSystem(
        elements={
            "wall": Ground("wall"),
            "mass": Mass("mass", mass=mass),
            "spring": LinearSpring("spring", stiffness=stiffness),
            "damper": LinearDamper("damper", damping=damping),
            "f_in": ForceSource("f_in"),
            "x_out": PositionSensor("x_out"),
        },
        connections=[
            AcausalConnection(("wall", "flange"), ("spring", "flange_a")),
            AcausalConnection(("wall", "flange"), ("damper", "flange_a")),
            AcausalConnection(("spring", "flange_b"), ("mass", "flange")),
            AcausalConnection(("damper", "flange_b"), ("mass", "flange")),
            AcausalConnection(("f_in", "flange"), ("mass", "flange")),
            AcausalConnection(("x_out", "flange"), ("mass", "flange")),
        ],
        dt=dt,
    )


# =========================================================================
# Test classes
# =========================================================================


class TestMassSpringDamper:
    """Physics correctness for the mass-spring-damper system."""

    def test_analytical_damped_solution(self):
        """Damped MSD matches analytical underdamped solution."""
        mass = 1.0
        stiffness = 4.0
        damping = 0.4
        dt = 0.0005
        sys = _make_msd(
            mass=mass, stiffness=stiffness, damping=damping, dt=dt
        )
        state = init_state_from_component(sys)
        key = jr.PRNGKey(0)

        # Initial displacement, zero velocity
        dae_state = sys.state_view(state)
        x0 = 1.0
        y0 = dae_state.system.y.at[0].set(x0)
        new_sys_state = type(dae_state.system)(y=y0)
        new_dae = DAEState(system=new_sys_state, solver=dae_state.solver)
        state = state.set(sys.state_index, new_dae)

        step = jax.jit(lambda inputs, state, key: sys(inputs, state, key=key))
        n_steps = 2000
        positions = []
        for _ in range(n_steps):
            key, subkey = jr.split(key)
            outputs, state = step({"f_in": jnp.array([0.0])}, state, subkey)
            dae_state = sys.state_view(state)
            positions.append(dae_state.system.y[0])

        t = jnp.arange(1, n_steps + 1) * dt
        omega = jnp.sqrt(stiffness / mass)
        zeta = damping / (2.0 * jnp.sqrt(mass * stiffness))
        omega_d = omega * jnp.sqrt(1.0 - zeta ** 2)
        a = x0
        b = (zeta * omega * x0) / omega_d
        expected = jnp.exp(-zeta * omega * t) * (
            a * jnp.cos(omega_d * t) + b * jnp.sin(omega_d * t)
        )
        sim = jnp.array(positions)
        max_err = jnp.max(jnp.abs(sim - expected))
        assert max_err < 2e-2, f"Max error {max_err} too large"


class TestJITAndGrad:
    """Test JIT compilation and gradient flow."""

    def test_grad_through_solver(self):
        """Force-to-velocity sensitivity matches Newton's law through the solver."""
        mass, dt = 2.0, 0.001
        msd = _make_msd(mass=mass, dt=dt)
        state = init_state_from_component(msd)

        def loss_fn(force_val):
            inputs = {"f_in": jnp.array([force_val])}
            key = jr.PRNGKey(0)
            outputs, _ = msd(inputs, state, key=key)
            return outputs["state"].y[1]

        grad_val = jax.grad(loss_fn)(1.0)
        assert jnp.isfinite(grad_val), f"Got non-finite gradient: {grad_val}"
        assert jnp.allclose(grad_val, dt / mass, atol=1e-8)

    def test_vmap_over_params(self):
        """vmap works over spring stiffness parameters."""
        mass = 1.0
        dt = 0.001
        sys = _make_msd(mass=mass, stiffness=1.0, damping=0.0, dt=dt)
        state = init_state_from_component(sys)

        dae_state = sys.state_view(state)
        x0 = 0.5
        y0 = dae_state.system.y.at[0].set(x0)
        new_sys_state = type(dae_state.system)(y=y0)
        new_dae = DAEState(system=new_sys_state, solver=dae_state.solver)
        state = state.set(sys.state_index, new_dae)

        def step_velocity(k_val):
            sys_k = eqx.tree_at(
                lambda s: s.params.values["spring.stiffness"],
                sys,
                jnp.zeros(()) + k_val,
            )
            outputs, new_state = sys_k({"f_in": jnp.array([0.0])}, state, key=jr.PRNGKey(0))
            dae_after = sys_k.state_view(new_state)
            return dae_after.system.y[1]

        ks = jnp.array([1.0, 2.0, 3.0])
        vels = jax.vmap(step_velocity)(ks)
        expected = -ks * x0 * dt / mass
        assert jnp.allclose(vels, expected, atol=1e-6)


class TestMultiConnectionNode:
    """Test systems with 3+ elements connected at the same node."""

    def test_three_springs_at_node(self):
        """Three springs connected to one mass with correct force balance."""
        sys = AcausalSystem(
            elements={
                "wall": Ground("wall"),
                "mass": Mass("mass", mass=1.0),
                "s1": LinearSpring("s1", stiffness=5.0),
                "s2": LinearSpring("s2", stiffness=3.0),
                "s3": LinearSpring("s3", stiffness=2.0),
            },
            connections=[
                AcausalConnection(("wall", "flange"), ("s1", "flange_a")),
                AcausalConnection(("wall", "flange"), ("s2", "flange_a")),
                AcausalConnection(("wall", "flange"), ("s3", "flange_a")),
                AcausalConnection(("s1", "flange_b"), ("mass", "flange")),
                AcausalConnection(("s2", "flange_b"), ("mass", "flange")),
                AcausalConnection(("s3", "flange_b"), ("mass", "flange")),
            ],
            dt=0.001,
        )
        state = init_state_from_component(sys)
        key = jr.PRNGKey(0)

        # Set initial displacement
        dae_state = sys.state_view(state)
        y0 = dae_state.system.y.at[0].set(1.0)
        new_sys_state = type(dae_state.system)(y=y0)
        new_dae = DAEState(system=new_sys_state, solver=dae_state.solver)
        state = state.set(sys.state_index, new_dae)

        # Step once -- acceleration should be -(5+3+2)*1.0/1.0 = -10.0
        outputs, new_state = sys({}, state, key=key)

        dae_after = sys.state_view(new_state)
        # After one Euler step: v_new = v_old + dt * a = 0 + 0.001 * (-10) = -0.01
        v_after = float(dae_after.system.y[1])
        assert abs(v_after - (-0.01)) < 1e-6, f"Expected -0.01, got {v_after}"


class TestSensorReadings:
    """Test that sensors return correct values."""

    def test_position_sensor(self):
        """PositionSensor matches state vector position."""
        msd = _make_msd()
        state = init_state_from_component(msd)
        key = jr.PRNGKey(0)

        # Apply force to get non-zero position
        for _ in range(100):
            key, subkey = jr.split(key)
            outputs, state = msd({"f_in": jnp.array([1.0])}, state, key=subkey)

        dae_state = msd.state_view(state)
        pos_from_state = dae_state.system.y[0]
        pos_from_sensor = outputs["x_out"]

        assert jnp.allclose(pos_from_state, pos_from_sensor, atol=1e-10), (
            f"Sensor mismatch: state={pos_from_state}, sensor={pos_from_sensor}"
        )

    def test_velocity_sensor(self):
        """VelocitySensor returns correct velocity."""
        sys = AcausalSystem(
            elements={
                "wall": Ground("wall"),
                "mass": Mass("mass", mass=1.0),
                "spring": LinearSpring("spring", stiffness=1.0),
                "f_in": ForceSource("f_in"),
                "v_out": VelocitySensor("v_out"),
            },
            connections=[
                AcausalConnection(("wall", "flange"), ("spring", "flange_a")),
                AcausalConnection(("spring", "flange_b"), ("mass", "flange")),
                AcausalConnection(("f_in", "flange"), ("mass", "flange")),
                AcausalConnection(("v_out", "flange"), ("mass", "flange")),
            ],
            dt=0.001,
        )
        state = init_state_from_component(sys)
        key = jr.PRNGKey(0)

        for _ in range(50):
            key, subkey = jr.split(key)
            outputs, state = sys({"f_in": jnp.array([1.0])}, state, key=subkey)

        dae_state = sys.state_view(state)
        vel_from_state = dae_state.system.y[1]
        vel_from_sensor = outputs["v_out"]

        assert jnp.allclose(vel_from_state, vel_from_sensor, atol=1e-10)

    def test_force_sensor(self):
        """ForceSensor reads spring force at the node."""
        stiffness = 5.0
        sys = AcausalSystem(
            elements={
                "wall": Ground("wall"),
                "mass": Mass("mass", mass=1.0),
                "spring": LinearSpring("spring", stiffness=stiffness),
                "f_out": ForceSensor("f_out"),
            },
            connections=[
                AcausalConnection(("wall", "flange"), ("spring", "flange_a")),
                AcausalConnection(("spring", "flange_b"), ("mass", "flange")),
                AcausalConnection(("f_out", "flange"), ("mass", "flange")),
            ],
            dt=0.001,
        )
        state = init_state_from_component(sys)
        key = jr.PRNGKey(0)

        dae_state = sys.state_view(state)
        y0 = dae_state.system.y.at[0].set(0.2)
        new_sys_state = type(dae_state.system)(y=y0)
        new_dae = DAEState(system=new_sys_state, solver=dae_state.solver)
        state = state.set(sys.state_index, new_dae)

        outputs, state = sys({}, state, key=key)
        dae_after = sys.state_view(state)
        pos = float(dae_after.system.y[0])
        expected_force = -stiffness * pos
        force_measured = outputs.get("f_out", None)
        assert force_measured is not None
        assert abs(float(force_measured) - expected_force) < 1e-6, (
            f"Expected {expected_force}, got {force_measured}"
        )


class TestRotationalDomain:
    """Test rotational-domain elements."""

    def test_gear_ratio_behavior(self):
        """Gear ratio scales torque response through the constraint."""
        ratio = 2.0
        stiffness = 4.0
        inertia = 1.0
        dt = 0.001
        sys = AcausalSystem(
            elements={
                "inertia": Inertia("inertia", inertia=inertia),
                "gear": GearRatio("gear", ratio=ratio),
                "spring": TorsionalSpring("spring", stiffness=stiffness),
            },
            connections=[
                AcausalConnection(("inertia", "flange"), ("gear", "flange_a")),
                AcausalConnection(("spring", "flange_a"), ("gear", "flange_a")),
                AcausalConnection(("spring", "flange_b"), ("gear", "flange_b")),
            ],
            dt=dt,
        )
        state = init_state_from_component(sys)

        # Set initial angle
        dae_state = sys.state_view(state)
        y0 = dae_state.system.y.at[0].set(1.0)
        new_sys_state = type(dae_state.system)(y=y0)
        new_dae = DAEState(system=new_sys_state, solver=dae_state.solver)
        state = state.set(sys.state_index, new_dae)

        key = jr.PRNGKey(0)
        outputs, state = sys({}, state, key=key)

        dae_after = sys.state_view(state)
        vel_after = float(dae_after.system.y[1])
        # U = k/2 * (theta_b - theta_a)^2; acceleration opposes dU/dtheta_a.
        expected_accel = -stiffness * (ratio - 1.0) ** 2 / inertia
        expected_vel = dt * expected_accel
        assert abs(vel_after - expected_vel) < 1e-6, (
            f"Expected {expected_vel}, got {vel_after}"
        )
