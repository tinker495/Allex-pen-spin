"""Cylindrical pen geometry, contact parameters and randomization ranges.

The body origin is the pen centre and the shaft lies along the local ``X`` axis, as in
``unitree_dex5s_pen_spin``. The randomization ranges are those of its ``config.json`` and
``tasks/pen_spin/config/environment.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final


PEN_BODY_NAME: Final = "pen"
PEN_JOINT_NAME: Final = "pen_freejoint"
PEN_SITE_NAME: Final = "pen_center"
PEN_GEOM_NAME: Final = "pen_shaft"

Range = tuple[float, float]


@dataclass(frozen=True)
class PenContactSpec:
    """Contact parameters of the pen, which take priority over those of the hand."""

    # Sliding, torsional and rolling friction. The first is the Dex5s silicone pad value.
    friction: tuple[float, float, float] = (0.5, 0.005, 0.0001)
    condim: int = 6
    solref: tuple[float, float] = (0.010, 1.5)
    solimp: tuple[float, float, float] = (0.9, 0.95, 0.001)
    priority: int = 1


@dataclass(frozen=True)
class PenRandomization:
    """Uniform ranges unless noted. Geometry and mass are drawn once per environment."""

    mass_kg: Range = (0.020, 0.075)
    diameter_m: Range = (0.0145, 0.0185)
    length_m: Range = (0.195, 0.255)
    com_axial_m: Range = (-0.035, 0.035)
    com_radial_m: Range = (-0.0004, 0.0004)
    sliding_friction: Range = (0.3, 0.7)
    torsional_friction_scale: Range = (0.5, 2.0)  # log-uniform
    rolling_friction_scale: Range = (0.5, 2.0)  # log-uniform
    reset_axial_slide_m: Range = (-0.02, 0.02)
    reset_axial_twist_rad: Range = (-0.3490658503988659, 0.3490658503988659)


@dataclass(frozen=True)
class PenSpec:
    length: float = 0.230
    radius: float = 0.008
    mass: float = 0.035
    contact: PenContactSpec = field(default_factory=PenContactSpec)
    randomization: PenRandomization = field(default_factory=PenRandomization)

    def __post_init__(self) -> None:
        if min(self.length, self.radius, self.mass) <= 0:
            raise ValueError("Pen length, radius and mass must be positive")

    @property
    def half_length(self) -> float:
        return 0.5 * self.length

    @property
    def diagonal_inertia(self) -> tuple[float, float, float]:
        return solid_cylinder_inertia(self.mass, self.radius, self.length)


def solid_cylinder_inertia(mass, radius, length):
    """Principal moments of a uniform cylinder along ``X``. Accepts scalars or arrays."""
    axial = 0.5 * mass * radius**2
    transverse = mass * (3 * radius**2 + length**2) / 12
    return axial, transverse, transverse


NOMINAL_PEN: Final = PenSpec()
