"""Planar multibody mechanics vocabulary.

These descriptors are authoring-time elements for editable mechanics interiors.
They compile through the planar multibody graph compiler rather than the scalar
translational/rotational acausal assembler.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from feedbax.contracts.component_presentation import PresentationOverride
from feedbax.contracts.acausal_representation import (
    _muscle_path_representation,
    _planar_link_representation,
    _point_marker_representation,
)
from feedbax.acausal._component import NonNegativeFloat
from feedbax.acausal.base import AcausalElement, AcausalPort, Domain
from feedbax.contracts.portable import ComponentOwner, ComponentOptions
from feedbax.contracts.domain import MECHANICS_DOMAIN_ID


_PRESENTATION_SOURCES = (
    Path(__file__).resolve().parents[2] / "studio" / "acausal_representation.py",
)

_FRAME_ACROSS_VARS = ("x", "y", "theta", "vx", "vy", "omega")


def _frame_port(name: str, label: str) -> AcausalPort:
    return AcausalPort(
        name=name,
        label=label,
        domain=Domain.PLANAR_MULTIBODY,
        across_vars=_FRAME_ACROSS_VARS,
        through_var="wrench",
    )


@dataclass
class PlanarLink(AcausalElement, ComponentOwner):
    """Rigid link along local +X, with length in m and mass in kg.

    `com` is the longitudinal fraction from proximal to distal, `com_y`
    is its transverse offset in m, and `inertia` is Izz about the COM in kg·m².
    """

    component_presentation = PresentationOverride(representation=_planar_link_representation())
    component_sources = _PRESENTATION_SOURCES
    component_options = ComponentOptions(domain=MECHANICS_DOMAIN_ID, build_context_fields=("name",))

    def __init__(
        self,
        name: str,
        length: float = 0.3,
        mass: NonNegativeFloat = 1.0,
        com: float = 0.5,
        inertia: NonNegativeFloat = 0.03,
        com_y: float = 0.0,
    ):
        super().__init__(name=name)
        self.ports["proximal"] = _frame_port("proximal", "Proximal")
        self.ports["distal"] = _frame_port("distal", "Distal")
        self.params[f"{name}.length"] = length
        self.params[f"{name}.mass"] = mass
        self.params[f"{name}.com"] = com
        self.params[f"{name}.com_y"] = com_y
        self.params[f"{name}.inertia"] = inertia


@dataclass
class RevoluteJoint(AcausalElement, ComponentOwner):
    """Local +Z hinge. Frame and spring angles are in radians."""

    component_options = ComponentOptions(domain=MECHANICS_DOMAIN_ID, build_context_fields=("name",))

    def __init__(
        self,
        name: str,
        parent_frame: str = "",
        child_frame: str = "",
        damping: NonNegativeFloat = 0.0,
        rest_angle: float = 0.0,
        limit_min: float | None = None,
        limit_max: float | None = None,
        stiffness: NonNegativeFloat = 0.0,
        frame_angle: float = 0.0,
        frame_offset: list[float] | None = None,
    ):
        super().__init__(name=name)
        self.ports["parent"] = _frame_port("parent", "Parent")
        self.ports["child"] = _frame_port("child", "Child")
        self.params[f"{name}.damping"] = damping
        self.params[f"{name}.rest_angle"] = rest_angle
        self.params[f"{name}.stiffness"] = stiffness
        self.params[f"{name}.frame_angle"] = frame_angle
        if limit_min is not None:
            self.params[f"{name}.limit_min"] = float(limit_min)
        if limit_max is not None:
            self.params[f"{name}.limit_max"] = float(limit_max)
        self.element_type = "revolute_joint"


@dataclass
class WorldFrame(AcausalElement, ComponentOwner):
    """Fixed inertial frame for a planar multibody interior."""

    component_options = ComponentOptions(domain=MECHANICS_DOMAIN_ID, build_context_fields=("name",))

    def __init__(self, name: str):
        super().__init__(name=name)
        self.ports["frame"] = _frame_port("frame", "Frame")
        self.element_type = "world_frame"


@dataclass
class Anchor(AcausalElement, ComponentOwner):
    """Ground a body frame to the world frame."""

    component_options = ComponentOptions(domain=MECHANICS_DOMAIN_ID, build_context_fields=("name",))

    def __init__(self, name: str, frame: str = "", world_frame: str = "world.frame"):
        super().__init__(name=name)
        self.ports["world"] = _frame_port("world", "World")
        self.ports["frame"] = _frame_port("frame", "Frame")
        self.element_type = "anchor"


@dataclass
class MusclePath(AcausalElement, ComponentOwner):
    """Ordered muscle path over named planar frames."""

    component_presentation = PresentationOverride(representation=_muscle_path_representation())
    component_sources = _PRESENTATION_SOURCES
    component_options = ComponentOptions(domain=MECHANICS_DOMAIN_ID, build_context_fields=("name",))

    def __init__(
        self,
        name: str,
        path_points: list[dict[str, Any]] | None = None,
        moment_arm: list[float] | None = None,
        reference_length: float = 0.2,
        max_isometric_force: float = 1.0,
        law: str = "feedbax.RigidTendonHillMuscle",
        state_size: int = 1,
        optimal_muscle_length: float = 0.1,
        tendon_slack_length: float = 0.1,
        tau_act: float = 0.01,
        tau_deact: float = 0.04,
        max_contraction_velocity: float | None = None,
        law_parameters: dict[str, Any] | None = None,
        law_revision: int | None = None,
    ):
        super().__init__(name=name)
        self.signal_inputs = ("activation",)
        self.params[f"{name}.reference_length"] = reference_length
        self.params[f"{name}.max_isometric_force"] = max_isometric_force
        self.element_type = "muscle_path"


@dataclass
class PointMarker(AcausalElement, ComponentOwner):
    """Named point attached to a planar frame for observations or objectives."""

    component_presentation = PresentationOverride(representation=_point_marker_representation())
    component_sources = _PRESENTATION_SOURCES
    component_options = ComponentOptions(domain=MECHANICS_DOMAIN_ID, build_context_fields=("name",))

    def __init__(
        self,
        name: str,
        frame: str = "",
        offset: list[float] | None = None,
        marker_name: str | None = None,
    ):
        super().__init__(name=name)
        self.element_type = "point_marker"


__all__ = [
    "Anchor",
    "MusclePath",
    "PlanarLink",
    "PointMarker",
    "RevoluteJoint",
    "WorldFrame",
]
