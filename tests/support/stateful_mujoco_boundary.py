"""Builders shared by the tests of stateful mujoco boundary."""

from __future__ import annotations

from feedbax.compiler import GraphDocument
from feedbax.contracts.acausal import AcausalGraphSpec
from feedbax.contracts.artifact_custody import PortableContentObjectRef
from feedbax.contracts.graph import ComponentSpec, GraphSpec


def _document(interior: AcausalGraphSpec) -> GraphDocument:
    return GraphDocument(graph=GraphSpec(
        nodes={"physics": ComponentSpec(
            type="feedbax.AcausalSystem", input_ports=["control"], output_ports=["effector"],
        )},
        subgraphs={"physics": interior},
        input_ports=["control"], input_bindings={"control": ("physics", "control")},
        output_ports=["effector"], output_bindings={"effector": ("physics", "effector")},
    ))


def spatial(provider, solver="mujoco", dt=0.005):
    asset = provider.store_object(f"""
      <mujoco>
        <option timestep="{dt}" gravity="0 0 0" integrator="RK4"/>
        <worldbody>
          <body name="tool" pos="0 .2 .1">
            <freejoint name="joint"/>
            <inertial pos=".06 .03 -.04" mass="2" diaginertia=".2 .3 .4"/>
            <site name="tip" pos=".2 .1 .3" quat=".9238795325 0 .3826834324 0"/>
          </body>
        </worldbody>
        <actuator>
          <general name="drive" joint="joint" gear="0 0 1 0 1 0" dyntype="filter" dynprm=".02"/>
        </actuator>
      </mujoco>
    """.encode())
    return AcausalGraphSpec.model_validate({
        "physical_domain": "spatial_multibody",
        "mujoco_asset": {"asset": PortableContentObjectRef.from_ref(asset).model_dump(), "effector_site": "tip"},
        "solver": {"solver_type": solver, "dt": dt},
        "nodes": {
            "drive": {"type": "feedbax.ActuationInput", "params": {
                "port_name": "control", "source_kind": "actuator_control", "size": 1,
            }},
            "sense": {"type": "feedbax.SensorOutput", "params": {
                "port_name": "effector", "quantity": "effector",
            }},
        },
    })
