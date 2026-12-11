"""Compile durable acausal graph specs into runtime ``AcausalSystem`` objects."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import diffrax as dfx

from feedbax.acausal.base import AcausalConnection, AcausalElement
from feedbax.acausal.analysis import (
    CoordinateOwnershipError,
    GearConstraintError,
    StructuralAnalysis,
    analyze_system,
)
from feedbax.builtins.acausal.system import AcausalSystem
from feedbax.contracts.acausal import (
    ACAUSAL_GRAPH_SCHEMA_ID,
    AcausalGraphSpec,
    acausal_interior_content_hash,
)
from feedbax.contracts.artifact_custody import ArtifactBlobProvider
from feedbax.contracts.acausal_interface import (
    ACTUATION_INPUT_TYPE,
    BOUNDARY_PORT_TYPE,
    SENSOR_OUTPUT_TYPE,
    ACAUSAL_SYSTEM_TYPE,
    FORCE_PAYLOAD,
    PRESCRIBED_MOTION_PAYLOAD,
    TORQUE_PAYLOAD,
    actuation_source_payload,
    is_acausal_type,
    derive_acausal_interface,
    signal_port_type,
)
from feedbax.contracts.domain import ACAUSAL_DOMAIN_ID, MECHANICS_DOMAIN_ID
from feedbax.contracts.domain import (
    DomainCompileReport,
    DomainDiagnostic,
    report_status_for_diagnostics,
)
from feedbax.contracts.graph import ComponentSpec
from feedbax.mechanics.solver_config import resolve_acausal_solver
from feedbax.runtime.graph import GraphNode


if TYPE_CHECKING:
    from feedbax.component_registry import ComponentRegistry
    from feedbax.component_registry.declarations import DeclaredComponent

_ACTUATION_ELEMENT_TYPES = {
    FORCE_PAYLOAD: "feedbax.ForceSource",
    TORQUE_PAYLOAD: "feedbax.TorqueSource",
    PRESCRIBED_MOTION_PAYLOAD: "feedbax.PrescribedMotion",
}

_SENSOR_ELEMENT_TYPES = {
    "position": "feedbax.PositionSensor",
    "velocity": "feedbax.VelocitySensor",
    "force": "feedbax.ForceSensor",
    "angle": "feedbax.AngleSensor",
    "angular_velocity": "feedbax.AngularVelocitySensor",
    "torque": "feedbax.TorqueSensor",
}

Endpoint = tuple[str, str]
_MULTIBODY_DOMAINS = {"planar_multibody", "spatial_multibody"}


@dataclass
class _FlattenedAcausalGraph:
    elements: dict[str, AcausalElement] = field(default_factory=dict)
    connections: list[AcausalConnection] = field(default_factory=list)
    boundary_ports: dict[str, list[Endpoint]] = field(default_factory=dict)
    input_bindings: dict[str, str] = field(default_factory=dict)
    output_bindings: dict[str, str] = field(default_factory=dict)


def compile_acausal_graph(
    interior_spec: AcausalGraphSpec,
    node_name: str,
    component_registry: ComponentRegistry,
    *,
    artifact_provider: ArtifactBlobProvider | None = None,
) -> GraphNode:
    """Compile an authored acausal interior into its executable mechanics."""

    if not isinstance(interior_spec, AcausalGraphSpec):
        raise ValueError(
            f"Acausal compiler expected {AcausalGraphSpec.__name__} for node "
            f"{node_name!r}, got {type(interior_spec).__name__}"
        )
    if interior_spec.schema_id != ACAUSAL_GRAPH_SCHEMA_ID:
        raise ValueError(
            f"Acausal compiler expected schema_id {ACAUSAL_GRAPH_SCHEMA_ID!r} "
            f"for node {node_name!r}, got {interior_spec.schema_id!r}"
        )
    if interior_spec.physical_domain in _MULTIBODY_DOMAINS:
        return _compile_multibody_graph(
            interior_spec,
            node_name=node_name,
            component_registry=component_registry,
            artifact_provider=artifact_provider,
        )

    solver = _solver_runtime(interior_spec)
    interface = derive_acausal_interface(interior_spec)
    flattened = _flatten_acausal_graph(
        interior_spec,
        component_registry=component_registry,
        path=node_name,
    )
    for kind, bindings, ports in (
        ("input", flattened.input_bindings, interface.input_ports),
        ("output", flattened.output_bindings, interface.output_ports),
    ):
        if set(bindings) != set(ports):
            raise ValueError(
                f"Acausal compiler internal error for node {node_name!r}: flattened "
                f"{kind} bindings {tuple(bindings)!r} do not match derived interface {ports!r}"
            )
    system = AcausalSystem(
        elements=flattened.elements,
        connections=flattened.connections,
        dt=interior_spec.solver.dt,
        solver_type=solver,
        input_bindings={name: flattened.input_bindings[name] for name in interface.input_ports},
        output_bindings={name: flattened.output_bindings[name] for name in interface.output_ports},
    )

    if system.input_payloads != interface.input_payloads:
        raise ValueError(
            f"Acausal compiler internal error for node {node_name!r}: compiled "
            f"input payloads {system.input_payloads!r} do not match derived interface "
            f"{interface.input_payloads!r}"
        )
    if system.output_ports != interface.output_ports:
        raise ValueError(
            f"Acausal compiler internal error for node {node_name!r}: compiled "
            f"output ports {system.output_ports!r} do not match derived interface "
            f"{interface.output_ports!r}"
        )
    return system


def compile_acausal_authoring_report(
    interior_spec: AcausalGraphSpec,
    *,
    node_path: list[str],
    component_registry: ComponentRegistry,
    authored_interior: dict[str, Any] | None = None,
    element_names: Mapping[str, str] | None = None,
) -> DomainCompileReport:
    """Return a structural authoring compile report without constructing JAX closures."""

    content_hash = acausal_interior_content_hash(interior_spec, authored=authored_interior)
    diagnostics = _diagnose_acausal_spec(
        interior_spec,
        component_registry=component_registry,
        path=".".join(node_path) if node_path else "<root>",
        element_names=element_names,
    )
    derived_interface = None
    analysis: StructuralAnalysis | None = None
    flattened = _FlattenedAcausalGraph()

    if interior_spec.physical_domain in _MULTIBODY_DOMAINS:
        try:
            interface = derive_acausal_interface(interior_spec)
            derived_interface = {
                "inputs": {
                    name: payload.port_type().model_dump(mode="json")
                    for name, payload in interface.input_payloads.items()
                },
                "outputs": {
                    name: signal_port_type("Measurement").model_dump(mode="json")
                    for name in interface.output_ports
                },
            }
        except Exception as exc:  # noqa: BLE001 - authoring endpoint reports, not raises.
            diagnostics.append(
                DomainDiagnostic(
                    severity="error",
                    code="acausal.internal",
                    message=f"Internal acausal interface failure for {node_path!r}: {exc}",
                    node_ids=list(node_path),
                )
            )
    elif not any(diagnostic.severity == "error" for diagnostic in diagnostics):
        try:
            interface = derive_acausal_interface(interior_spec)
            derived_interface = {
                "inputs": {
                    name: payload.port_type().model_dump(mode="json")
                    for name, payload in interface.input_payloads.items()
                },
                "outputs": {
                    name: signal_port_type("Measurement").model_dump(mode="json")
                    for name in interface.output_ports
                },
            }
            flattened = _flatten_acausal_graph(
                interior_spec,
                component_registry=component_registry,
                path=".".join(node_path) if node_path else "<root>",
            )
            analysis = analyze_system(flattened.elements, flattened.connections)
        except Exception as exc:  # noqa: BLE001 - authoring endpoint reports, not raises.
            diagnostics.append(
                DomainDiagnostic(
                    severity="error",
                    code="acausal.internal",
                    message=f"Internal acausal compile failure for {node_path!r}: {exc}",
                    node_ids=list(node_path),
                )
            )

    summary = (
        _compile_planar_multibody_summary(interior_spec)
        if interior_spec.physical_domain == "planar_multibody"
        else _compile_summary(interior_spec, flattened, analysis)
    )
    return DomainCompileReport(
        status=report_status_for_diagnostics(diagnostics),
        interior_content_hash=content_hash,
        diagnostics=diagnostics,
        derived_interface=derived_interface,
        summary=summary,
    )


def _diagnose_acausal_spec(
    graph: AcausalGraphSpec,
    *,
    component_registry: ComponentRegistry,
    path: str,
    nested: bool = False,
    element_names: Mapping[str, str] | None = None,
    namespace: str = "",
) -> list[DomainDiagnostic]:
    diagnostics: list[DomainDiagnostic] = []
    if not nested:
        try:
            if graph.physical_domain in _MULTIBODY_DOMAINS and graph.solver.solver_type == "mujoco":
                from math import isfinite

                if not isfinite(graph.solver.dt) or graph.solver.dt <= 0:
                    raise ValueError("MuJoCo control period must be finite and positive")
                if graph.solver.root_finder is not None:
                    raise ValueError("Native MuJoCo stepping uses the asset's solver options")
            else:
                _solver_runtime(graph)
        except ValueError as exc:
            diagnostics.append(
                DomainDiagnostic(
                    severity="error",
                    code="acausal.invalid_solver",
                    message=f"Invalid solver for acausal interior {path!r}: {exc}",
                    node_ids=[path],
                )
            )
    if not graph.nodes:
        diagnostics.append(
            DomainDiagnostic(
                severity="error",
                code="acausal.empty_interior",
                message=f"Acausal interior {path!r} has no elements.",
                counts={"n_elements": 0},
            )
        )
        return diagnostics

    diagnostics.extend(_diagnose_component_types(graph, component_registry, path))
    diagnostics.extend(_diagnose_boundary_ports(graph, path))
    diagnostics.extend(_diagnose_adapter_units(graph, path))

    for node_id, subgraph in sorted((graph.subgraphs or {}).items()):
        diagnostics.extend(
            _diagnose_acausal_spec(
                subgraph,
                component_registry=component_registry,
                path=f"{path}.{node_id}",
                nested=True,
                element_names=element_names,
                namespace=f"{namespace}{node_id}.",
            )
        )
    if graph.physical_domain == "planar_multibody":
        diagnostics.extend(_diagnose_planar_multibody_graph(graph, path))
    if graph.physical_domain in _MULTIBODY_DOMAINS:
        return diagnostics
    if not any(diagnostic.severity == "error" for diagnostic in diagnostics):
        try:
            flattened = _flatten_acausal_graph(
                graph,
                component_registry=component_registry,
                path=path,
            )
            diagnostics.extend(_diagnose_flattened_domains(graph, flattened, path))
            has_external_nodes = nested and any(
                is_acausal_type(node.type, "BoundaryPort") for node in graph.nodes.values()
            )
            if not has_external_nodes and not any(
                diagnostic.severity == "error" for diagnostic in diagnostics
            ):
                diagnostics.extend(
                    _diagnose_structural_analysis(
                        analyze_system(
                            flattened.elements,
                            flattened.connections,
                        ),
                        element_names=element_names,
                        namespace=namespace,
                    )
                )
        except CoordinateOwnershipError as exc:
            diagnostics.append(
                DomainDiagnostic(
                    severity="error",
                    code=(
                        "acausal.grounded_prescribed_coordinate"
                        if exc.grounds
                        else "acausal.parallel_across_sources"
                    ),
                    message=str(exc),
                    node_ids=[*exc.grounds, *exc.sources],
                    variables=[exc.coordinate],
                    counts={"n_sources": len(exc.sources)},
                )
            )
        except GearConstraintError as exc:
            diagnostics.append(
                DomainDiagnostic(
                    severity="error",
                    code="acausal.gear_constraint",
                    message=str(exc),
                    node_ids=[path],
                )
            )
        except Exception as exc:  # noqa: BLE001 - converted to structured report.
            diagnostics.append(
                DomainDiagnostic(
                    severity="error",
                    code="acausal.internal",
                    message=f"Internal acausal structural analysis failure for {path!r}: {exc}",
                )
            )
    return diagnostics


def _diagnose_component_types(
    graph: AcausalGraphSpec,
    component_registry: ComponentRegistry,
    path: str,
) -> list[DomainDiagnostic]:
    diagnostics: list[DomainDiagnostic] = []
    for node_id, node_spec in graph.nodes.items():
        if any(
            is_acausal_type(node_spec.type, role)
            for role in (ACTUATION_INPUT_TYPE, SENSOR_OUTPUT_TYPE, BOUNDARY_PORT_TYPE)
        ):
            continue
        if is_acausal_type(node_spec.type, ACAUSAL_SYSTEM_TYPE):
            continue
        from feedbax.contracts.migrations import UnsupportedComponentMigration

        try:
            meta = component_registry.resolve_component_spec(
                node_spec.type, node_spec.params, revision=node_spec.revision, complete_params=False
            ).meta
        except UnsupportedComponentMigration:
            meta = None
        if meta is not None and getattr(meta, "domain", None) not in {
            ACAUSAL_DOMAIN_ID,
            MECHANICS_DOMAIN_ID,
        }:
            meta_domain = getattr(meta, "domain", None)
            diagnostics.append(
                DomainDiagnostic(
                    severity="error",
                    code="acausal.domain_mismatch",
                    message=(
                        f"Acausal node {path}.{node_id!s} has component domain "
                        f"{meta_domain!r}, expected {ACAUSAL_DOMAIN_ID!r} or "
                        f"{MECHANICS_DOMAIN_ID!r}."
                    ),
                    node_ids=[node_id],
                )
            )
            continue
        if not _is_acausal_element(meta):
            diagnostics.append(
                DomainDiagnostic(
                    severity="error",
                    code="acausal.unknown_element_type",
                    message=(
                        f"Acausal node {path}.{node_id!s} uses unknown element type "
                        f"{node_spec.type!r}."
                    ),
                    node_ids=[node_id],
                    counts={"n_elements": len(graph.nodes)},
                )
            )
            continue
    return diagnostics


def _diagnose_flattened_domains(
    graph: AcausalGraphSpec,
    flattened: _FlattenedAcausalGraph,
    path: str,
) -> list[DomainDiagnostic]:
    diagnostics: list[DomainDiagnostic] = []
    for element_name, element in flattened.elements.items():
        for port_name, port in element.ports.items():
            if port.domain.value != graph.physical_domain:
                diagnostics.append(
                    DomainDiagnostic(
                        severity="error",
                        code="acausal.domain_mismatch",
                        message=(
                            f"Acausal element {path}.{element_name} port {port_name!r} "
                            f"has physical domain {port.domain.value!r}, expected "
                            f"{graph.physical_domain!r}."
                        ),
                        node_ids=[element_name],
                        ports=[(element_name, port_name)],
                    )
                )
    return diagnostics


def _diagnose_boundary_ports(graph: AcausalGraphSpec, path: str) -> list[DomainDiagnostic]:
    diagnostics: list[DomainDiagnostic] = []
    seen: dict[str, str] = {}
    connected_boundary_nodes = {
        node for connection in graph.connections for node in (connection.a[0], connection.b[0])
    }
    for node_id, node_spec in graph.nodes.items():
        if not is_acausal_type(node_spec.type, BOUNDARY_PORT_TYPE):
            continue
        port_name = _string_param(node_spec, "port_name", default="port", node_path=node_id)
        if port_name in seen:
            diagnostics.append(
                DomainDiagnostic(
                    severity="error",
                    code="acausal.duplicate_boundary_port_name",
                    message=(
                        f"Boundary port name {port_name!r} is used by both "
                        f"{seen[port_name]!r} and {node_id!r} in {path!r}."
                    ),
                    node_ids=[seen[port_name], node_id],
                    ports=[(seen[port_name], port_name), (node_id, port_name)],
                )
            )
        seen[port_name] = node_id
        if node_id not in connected_boundary_nodes:
            diagnostics.append(
                DomainDiagnostic(
                    severity="warning",
                    code="acausal.dangling_conserving_port",
                    message=(
                        f"Boundary port {port_name!r} on node {node_id!r} in {path!r} "
                        "is not connected to any conserving endpoint."
                    ),
                    node_ids=[node_id],
                    ports=[(node_id, port_name)],
                )
            )
    return diagnostics


def _diagnose_adapter_units(graph: AcausalGraphSpec, path: str) -> list[DomainDiagnostic]:
    diagnostics: list[DomainDiagnostic] = []
    allowed_sources = {
        "translational": {"force", "prescribed_motion"},
        "rotational": {"torque", "prescribed_motion"},
        "planar_multibody": {"muscle_excitation_vector", "actuator_control"},
        "spatial_multibody": {"actuator_control", "muscle_excitation_vector"},
    }
    allowed_sensors = {
        "translational": {"position", "velocity", "force"},
        "rotational": {"angle", "angular_velocity", "torque"},
        "planar_multibody": {"effector", "state", "position", "velocity"},
        "spatial_multibody": {"effector", "state", "position", "velocity"},
    }
    for node_id, node_spec in graph.nodes.items():
        params = dict(node_spec.params)
        if is_acausal_type(node_spec.type, ACTUATION_INPUT_TYPE):
            source_kind = str(params.get("source_kind", "force"))
            if source_kind not in allowed_sources[graph.physical_domain]:
                diagnostics.append(
                    DomainDiagnostic(
                        severity="warning",
                        code="acausal.adapter_unit_mismatch",
                        message=(
                            f"ActuationInput {path}.{node_id} source_kind {source_kind!r} "
                            f"does not match physical domain {graph.physical_domain!r}."
                        ),
                        node_ids=[node_id],
                    )
                )
        elif is_acausal_type(node_spec.type, SENSOR_OUTPUT_TYPE):
            quantity = str(params.get("quantity", "position"))
            if quantity not in allowed_sensors[graph.physical_domain]:
                diagnostics.append(
                    DomainDiagnostic(
                        severity="warning",
                        code="acausal.adapter_unit_mismatch",
                        message=(
                            f"SensorOutput {path}.{node_id} quantity {quantity!r} "
                            f"does not match physical domain {graph.physical_domain!r}."
                        ),
                        node_ids=[node_id],
                    )
                )
    return diagnostics


def _compile_multibody_graph(
    graph: AcausalGraphSpec,
    *,
    node_name: str,
    component_registry: ComponentRegistry,
    artifact_provider: ArtifactBlobProvider | None,
) -> GraphNode:
    from feedbax.mechanics.authored_mechanics import AuthoredMechanics
    from feedbax.mechanics.authored_model import compile_planar_model, compile_spatial_model

    diagnostics = [
        diagnostic
        for diagnostic in _diagnose_acausal_spec(
            graph,
            component_registry=component_registry,
            path=node_name,
        )
        if diagnostic.severity == "error"
    ]
    if diagnostics:
        messages = "; ".join(diagnostic.message for diagnostic in diagnostics)
        raise ValueError(f"Multibody graph {node_name!r} is not compilable: {messages}")
    try:
        descriptor = (
            compile_planar_model(graph) if graph.physical_domain == "planar_multibody"
            else compile_spatial_model(graph, artifact_provider)
        )
        return AuthoredMechanics(graph, descriptor, component_registry=component_registry)
    except ModuleNotFoundError as exc:
        if exc.name in {"mujoco", "mujoco.mjx"}:
            raise ValueError("MuJoCo graph execution requires the feedbax[mjx] extra") from exc
        raise


def _frame_ref(node_id: str, port_name: str) -> str:
    return f"{node_id}.{port_name}"


def _valid_planar_frames(graph: AcausalGraphSpec) -> set[str]:
    frames: set[str] = set()
    for node_id, node_spec in graph.nodes.items():
        if is_acausal_type(node_spec.type, "PlanarLink"):
            frames.add(_frame_ref(node_id, "proximal"))
            frames.add(_frame_ref(node_id, "distal"))
        elif is_acausal_type(node_spec.type, "WorldFrame"):
            frames.add(_frame_ref(node_id, "frame"))
    return frames


def _node_param_string(node_spec: ComponentSpec, key: str) -> str:
    value = node_spec.params.get(key, "")
    return value if isinstance(value, str) else ""


def _diagnose_planar_multibody_graph(
    graph: AcausalGraphSpec,
    path: str,
) -> list[DomainDiagnostic]:
    diagnostics: list[DomainDiagnostic] = []
    link_ids = [
        node_id for node_id, node in graph.nodes.items() if is_acausal_type(node.type, "PlanarLink")
    ]
    joint_ids = [
        node_id
        for node_id, node in graph.nodes.items()
        if is_acausal_type(node.type, "RevoluteJoint")
    ]
    world_ids = [
        node_id for node_id, node in graph.nodes.items() if is_acausal_type(node.type, "WorldFrame")
    ]
    anchor_ids = [
        node_id for node_id, node in graph.nodes.items() if is_acausal_type(node.type, "Anchor")
    ]
    valid_frames = _valid_planar_frames(graph)

    if not world_ids or not anchor_ids:
        diagnostics.append(
            DomainDiagnostic(
                severity="error",
                code="mechanics.unanchored_chain",
                message=(
                    f"Planar multibody interior {path!r} must include a WorldFrame "
                    "and Anchor for the root link."
                ),
                node_ids=[*world_ids, *anchor_ids],
                counts={"n_world_frames": len(world_ids), "n_anchors": len(anchor_ids)},
            )
        )

    for anchor_id in anchor_ids:
        frame = _node_param_string(graph.nodes[anchor_id], "frame")
        if frame not in valid_frames:
            diagnostics.append(
                DomainDiagnostic(
                    severity="error",
                    code="mechanics.unanchored_chain",
                    message=(f"Anchor {path}.{anchor_id} references missing root frame {frame!r}."),
                    node_ids=[anchor_id],
                    variables=[frame],
                )
            )

    for joint_id in joint_ids:
        joint = graph.nodes[joint_id]
        parent_frame = _node_param_string(joint, "parent_frame")
        child_frame = _node_param_string(joint, "child_frame")
        missing = [frame for frame in (parent_frame, child_frame) if frame not in valid_frames]
        if missing:
            diagnostics.append(
                DomainDiagnostic(
                    severity="error",
                    code="mechanics.joint_frame_mismatch",
                    message=(
                        f"RevoluteJoint {path}.{joint_id} references unknown frame(s) {missing!r}."
                    ),
                    node_ids=[joint_id],
                    variables=missing,
                )
            )
        if parent_frame.endswith(".proximal") and child_frame.endswith(".distal"):
            diagnostics.append(
                DomainDiagnostic(
                    severity="warning",
                    code="mechanics.joint_frame_mismatch",
                    message=(
                        f"RevoluteJoint {path}.{joint_id} connects proximal-to-distal; "
                        "planar arm trees normally connect parent distal/world to child proximal."
                    ),
                    node_ids=[joint_id],
                    variables=[parent_frame, child_frame],
                )
            )

    if len(joint_ids) > len(link_ids):
        diagnostics.append(
            DomainDiagnostic(
                severity="error",
                code="mechanics.open_kinematic_loop",
                message=(
                    f"Planar multibody interior {path!r} has {len(joint_ids)} joints "
                    f"for {len(link_ids)} links; closed loops are not supported by "
                    "the minimal-coordinate compiler."
                ),
                node_ids=joint_ids,
                counts={"n_joints": len(joint_ids), "n_links": len(link_ids)},
            )
        )

    for node_id, node_spec in graph.nodes.items():
        if not is_acausal_type(node_spec.type, "MusclePath"):
            continue
        path_points = node_spec.params.get("path_points", [])
        if not isinstance(path_points, list) or len(path_points) < 2:
            diagnostics.append(
                DomainDiagnostic(
                    severity="error",
                    code="mechanics.muscle_path_missing_frame",
                    message=f"MusclePath {path}.{node_id} must contain at least two path points.",
                    node_ids=[node_id],
                )
            )
            continue
        missing_frames = [
            str(point.get("frame", "")) if isinstance(point, dict) else repr(point)
            for point in path_points
            if not isinstance(point, dict) or str(point.get("frame", "")) not in valid_frames
        ]
        if missing_frames:
            diagnostics.append(
                DomainDiagnostic(
                    severity="error",
                    code="mechanics.muscle_path_missing_frame",
                    message=(
                        f"MusclePath {path}.{node_id} references missing frame(s) "
                        f"{missing_frames!r}."
                    ),
                    node_ids=[node_id],
                    variables=missing_frames,
                )
            )

    diagnostics.append(
        DomainDiagnostic(
            severity="info",
            code="mechanics.dof_summary",
            message=(
                f"Planar multibody interior {path!r} has {len(joint_ids)} generalized "
                f"coordinate(s) from revolute joints {joint_ids!r}."
            ),
            node_ids=joint_ids,
            counts={
                "n_dof": len(joint_ids),
                "n_links": len(link_ids),
                "n_muscles": sum(
                    1 for node in graph.nodes.values() if is_acausal_type(node.type, "MusclePath")
                ),
            },
        )
    )
    return diagnostics


def _diagnose_structural_analysis(
    analysis: StructuralAnalysis, *, element_names: Mapping[str, str] | None, namespace: str,
) -> list[DomainDiagnostic]:
    def display(identifier: str) -> str:
        if element_names:
            owner = identifier
            while owner:
                if name := element_names.get(namespace + owner):
                    return name + identifier[len(owner):]
                owner = owner.rpartition(".")[0]
        return identifier

    diagnostics: list[DomainDiagnostic] = []
    for network in analysis.networks:
        counts = network.counts
        if network.massless_variables:
            diagnostics.append(
                DomainDiagnostic(
                    severity="error",
                    code="acausal.unbalanced",
                    message=(
                        "Acausal network is structurally unbalanced: "
                        f"elements={[display(item) for item in network.elements]!r}, "
                        f"equations={counts['equations']}, unknowns={counts['unknowns']}, "
                        f"free coordinates require inertia: {[display(item) for item in network.massless_variables]!r}."
                    ),
                    node_ids=list(network.elements),
                    variables=list(network.massless_variables),
                    counts=counts,
                )
            )
        if not network.has_coordinate_reference:
            diagnostics.append(
                DomainDiagnostic(
                    severity="error",
                    code="acausal.ungrounded_network",
                    message=(
                        "Acausal network has no Ground, RotationalGround, or prescribed motion: "
                        f"elements={[display(item) for item in network.elements]!r}."
                    ),
                    node_ids=list(network.elements),
                    counts={"n_elements": len(network.elements)},
                )
            )
        if len(network.source_elements) > 1:
            diagnostics.append(
                DomainDiagnostic(
                    severity="error",
                    code="acausal.series_through_sources",
                    message=(
                        "Acausal network has multiple through-variable sources in one "
                        f"connected path: elements={[display(item) for item in network.source_elements]!r}."
                    ),
                    node_ids=list(network.source_elements),
                    counts={"n_sources": len(network.source_elements)},
                )
            )
    if analysis.through_equation_cycle is not None:
        diagnostics.append(
            DomainDiagnostic(
                severity="error",
                code="acausal.series_through_sources",
                message=(
                    "Acausal through-variable equations contain a cycle: "
                    f"variables={[display(item) for item in analysis.through_equation_cycle]!r}."
                ),
                variables=list(analysis.through_equation_cycle),
                counts={"n_variables": len(analysis.through_equation_cycle)},
            )
        )
    return diagnostics


def _compile_summary(
    graph: AcausalGraphSpec,
    flattened: _FlattenedAcausalGraph,
    analysis: StructuralAnalysis | None,
) -> dict[str, int]:
    if analysis is None:
        return {
            "n_equations": 0,
            "n_unknowns": 0,
            "n_states": 0,
            "n_networks": 0,
            "n_elements": len(graph.nodes),
        }
    return {
        "n_equations": sum(len(network.equations) for network in analysis.networks),
        "n_unknowns": len(analysis.layout._differential),
        "n_states": analysis.layout.total_size,
        "n_networks": len(analysis.networks),
        "n_elements": len(flattened.elements),
    }


def _compile_planar_multibody_summary(graph: AcausalGraphSpec) -> dict[str, int]:
    n_joints = sum(
        1 for node in graph.nodes.values() if is_acausal_type(node.type, "RevoluteJoint")
    )
    return {
        "n_equations": 0,
        "n_unknowns": 0,
        "n_states": 2 * n_joints,
        "n_networks": 1 if graph.nodes else 0,
        "n_elements": len(graph.nodes),
        "n_dof": n_joints,
        "n_muscles": sum(
            1 for node in graph.nodes.values() if is_acausal_type(node.type, "MusclePath")
        ),
    }


def _flatten_acausal_graph(
    graph: AcausalGraphSpec,
    *,
    component_registry: ComponentRegistry,
    path: str,
    namespace: str = "",
) -> _FlattenedAcausalGraph:
    flattened = _FlattenedAcausalGraph()
    boundary_nodes: dict[str, str] = {}
    composite_boundaries: dict[str, dict[str, list[Endpoint]]] = {}

    for node_id, node_spec in graph.nodes.items():
        node_type = node_spec.type
        node_path = f"{path}.{node_id}" if path else node_id
        if is_acausal_type(node_type, BOUNDARY_PORT_TYPE):
            boundary_nodes[node_id] = _string_param(
                node_spec,
                "port_name",
                default="port",
                node_path=node_path,
            )
            continue

        if is_acausal_type(node_type, ACAUSAL_SYSTEM_TYPE):
            subgraph = (graph.subgraphs or {}).get(node_id)
            if subgraph is None:
                raise ValueError(
                    f"Acausal composite node {node_path!r} requires an acausal interior subgraph."
                )
            child = _flatten_acausal_graph(
                subgraph,
                component_registry=component_registry,
                path=node_path,
                namespace=f"{namespace}{node_id}.",
            )
            _merge_unique(flattened.elements, child.elements, "acausal element")
            flattened.connections.extend(child.connections)
            flattened.input_bindings.update(child.input_bindings)
            flattened.output_bindings.update(child.output_bindings)
            composite_boundaries[node_id] = child.boundary_ports
            continue

        element = _instantiate_node(
            node_id=f"{namespace}{node_id}",
            node_spec=node_spec,
            component_registry=component_registry,
            node_path=node_path,
            flattened=flattened,
        )
        if element is not None:
            flattened.elements[element.name] = element

    for connection in graph.connections:
        a_node, a_port = connection.a
        b_node, b_port = connection.b
        a_boundary = boundary_nodes.get(a_node)
        b_boundary = boundary_nodes.get(b_node)

        if a_boundary is not None and b_boundary is not None:
            raise ValueError(
                f"Acausal connection in {path!r} connects two BoundaryPort nodes: "
                f"{a_node!r} and {b_node!r}"
            )

        if a_boundary is not None:
            flattened.boundary_ports.setdefault(a_boundary, []).extend(
                _resolve_endpoint(
                    b_node,
                    b_port,
                    namespace=namespace,
                    composite_boundaries=composite_boundaries,
                    graph=graph,
                    path=path,
                )
            )
            continue
        if b_boundary is not None:
            flattened.boundary_ports.setdefault(b_boundary, []).extend(
                _resolve_endpoint(
                    a_node,
                    a_port,
                    namespace=namespace,
                    composite_boundaries=composite_boundaries,
                    graph=graph,
                    path=path,
                )
            )
            continue

        left = _resolve_endpoint(
            a_node,
            a_port,
            namespace=namespace,
            composite_boundaries=composite_boundaries,
            graph=graph,
            path=path,
        )
        right = _resolve_endpoint(
            b_node,
            b_port,
            namespace=namespace,
            composite_boundaries=composite_boundaries,
            graph=graph,
            path=path,
        )
        for left_endpoint in left:
            for right_endpoint in right:
                flattened.connections.append(AcausalConnection(left_endpoint, right_endpoint))

    for port_name, endpoints in list(flattened.boundary_ports.items()):
        flattened.boundary_ports[port_name] = _dedupe_endpoints(endpoints)
    return flattened


def _instantiate_node(
    *,
    node_id: str,
    node_spec: ComponentSpec,
    component_registry: ComponentRegistry,
    node_path: str,
    flattened: _FlattenedAcausalGraph,
) -> AcausalElement | None:
    node_type = node_spec.type
    meta = _require_acausal_component_meta(node_type, component_registry, node_path)

    if is_acausal_type(node_type, ACTUATION_INPUT_TYPE):
        element_type = _ACTUATION_ELEMENT_TYPES.get(actuation_source_payload(node_spec))
        if element_type is None:
            raise ValueError(f"Unsupported acausal source at {node_path!r}")
        port_name = _string_param(node_spec, "port_name", default="u", node_path=node_path)
        flattened.input_bindings[port_name] = node_id
        return _build_acausal_element(
            _require_acausal_component_meta(element_type, component_registry, node_path),
            node_id,
            {},
            node_path,
        )

    if is_acausal_type(node_type, SENSOR_OUTPUT_TYPE):
        quantity = str(node_spec.params.get("quantity", "position"))
        element_type = _SENSOR_ELEMENT_TYPES.get(quantity)
        if element_type is None:
            raise ValueError(f"Unknown SensorOutput quantity {quantity!r} at {node_path!r}")
        port_name = _string_param(node_spec, "port_name", default="y", node_path=node_path)
        flattened.output_bindings[port_name] = node_id
        return _build_acausal_element(
            _require_acausal_component_meta(element_type, component_registry, node_path),
            node_id,
            {},
            node_path,
        )

    element = _build_acausal_element(meta, node_id, node_spec.params, node_path)
    if element.signal_inputs:
        flattened.input_bindings[node_id] = node_id
    return element


def _is_acausal_element(meta: DeclaredComponent | None) -> bool:
    return (
        meta is not None
        and meta.params.runtime_type is not None
        and issubclass(meta.params.runtime_type, AcausalElement)
    )


def _build_acausal_element(
    meta: DeclaredComponent,
    name: str,
    params: Mapping[str, Any],
    node_path: str,
) -> AcausalElement:
    if not _is_acausal_element(meta):
        raise ValueError(f"Unsupported acausal component type {meta.name!r} at {node_path!r}")
    resolved = meta.params.require(params).model_dump(mode="python")
    element = meta.params.build_resolved({**resolved, "name": name})
    if not isinstance(element, AcausalElement):
        raise TypeError(f"Component {meta.name!r} did not construct an acausal element")
    return element


def _require_acausal_component_meta(
    node_type: str,
    component_registry: ComponentRegistry,
    node_path: str,
) -> DeclaredComponent:
    meta = component_registry.resolve_component_spec(node_type, {}, complete_params=False).meta
    if meta is None:
        raise ValueError(
            f"Unsupported acausal component type {node_type!r} at {node_path!r}: "
            "not present in the component registry"
        )
    if meta.domain not in {ACAUSAL_DOMAIN_ID, MECHANICS_DOMAIN_ID}:
        raise ValueError(
            f"Component type {node_type!r} at {node_path!r} belongs to domain "
            f"{meta.domain!r}, not {ACAUSAL_DOMAIN_ID!r} "
            f"or {MECHANICS_DOMAIN_ID!r}"
        )
    return meta


def _resolve_endpoint(
    node_id: str,
    port_name: str,
    *,
    namespace: str,
    composite_boundaries: Mapping[str, Mapping[str, list[Endpoint]]],
    graph: AcausalGraphSpec,
    path: str,
) -> list[Endpoint]:
    if node_id in composite_boundaries:
        endpoints = composite_boundaries[node_id].get(port_name)
        if not endpoints:
            raise ValueError(
                f"Acausal composite endpoint {path}.{node_id}.{port_name} has no "
                "matching BoundaryPort in its interior."
            )
        return list(endpoints)
    if node_id not in graph.nodes:
        raise ValueError(f"Acausal connection in {path!r} references unknown node {node_id!r}")
    return [(f"{namespace}{node_id}", port_name)]


def _solver_runtime(graph: AcausalGraphSpec) -> dfx.AbstractSolver:
    return resolve_acausal_solver(
        graph.solver.solver_type,
        graph.solver.dt,
        physical_domain=graph.physical_domain,
        root_finder=graph.solver.root_finder,
    )


def _string_param(
    node_spec: ComponentSpec,
    key: str,
    *,
    default: str,
    node_path: str,
) -> str:
    value = dict(node_spec.params).get(key, default)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{node_path!r} parameter {key!r} must be a non-empty string")
    return value


def _merge_unique(target: dict[str, Any], source: Mapping[str, Any], noun: str) -> None:
    overlap = set(target) & set(source)
    if overlap:
        raise ValueError(f"Duplicate flattened {noun} names: {sorted(overlap)!r}")
    target.update(source)


def _dedupe_endpoints(endpoints: list[Endpoint]) -> list[Endpoint]:
    seen: set[Endpoint] = set()
    deduped: list[Endpoint] = []
    for endpoint in endpoints:
        if endpoint in seen:
            continue
        seen.add(endpoint)
        deduped.append(endpoint)
    return deduped
