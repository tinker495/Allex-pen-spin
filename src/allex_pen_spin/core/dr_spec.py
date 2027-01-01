"""Domain randomization specifications, presets, sampling and privileged critic encoding.

All ranges and sampled episode parameter batches are backend-independent NumPy structures that
Gymnasium (MuJoCo), mjlab (MuJoCo Warp) and Isaac Lab (PhysX / Newton) can apply identically.

Presets
    - :data:`NOMINAL_DR`: Nominal ALLEX right hand (``damping=0``, low tendon ``frictionloss``) and
      nominal pen, with disturbances and vanish/reappear disabled.
    - :data:`STANDARD_DR`: Realistic sim-to-real randomization across pen geometry/mass/friction,
      ALLEX hand joint dynamics and encoder bias, plus mid-episode disturbance pulses and
      vanish/reappear enabled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

import numpy as np

from . import allex_hand as hand
from .pen import NOMINAL_PEN, Range, solid_cylinder_inertia

# Canonical order and width of the normalized DR vector exposed to the Full Privileged Critic.
DR_PRIVILEGED_LAYOUT: Final[tuple[tuple[str, int], ...]] = (
    ("mass_kg", 1),
    ("diameter_m", 1),
    ("length_m", 1),
    ("com_axial_m", 1),
    ("sliding_friction", 1),
    ("torsional_friction", 1),
    ("frictionloss_scale", hand.NUM_ACTIVE),
    ("kp_scale", hand.NUM_ACTIVE),
    ("kv_scale", hand.NUM_ACTIVE),
    ("armature_scale", hand.NUM_ACTIVE),
    ("joint_damping", hand.NUM_ACTIVE),
    ("encoder_bias_rad", hand.NUM_ACTIVE),
)
DR_PRIVILEGED_DIM: Final = sum(dim for _, dim in DR_PRIVILEGED_LAYOUT)

_SCALAR_FIELDS: Final = (
    "mass_kg",
    "diameter_m",
    "length_m",
    "com_axial_m",
    "sliding_friction",
    "torsional_friction",
)
_JOINT_FIELDS: Final = (
    "frictionloss_scale",
    "kp_scale",
    "kv_scale",
    "armature_scale",
    "joint_damping",
    "encoder_bias_rad",
)


def _validate_range(name: str, bounds: Range, *, min_allowed: float | None = None, strictly_positive: bool = False) -> None:
    lo, hi = bounds
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise ValueError(f"{name}: bounds must be finite, got {bounds}")
    if lo > hi:
        raise ValueError(f"{name}: lower bound {lo} exceeds upper bound {hi}")
    if strictly_positive and lo <= 0.0:
        raise ValueError(f"{name}: lower bound must be strictly positive, got {lo}")
    if min_allowed is not None and lo < min_allowed:
        raise ValueError(f"{name}: lower bound {lo} is below minimum {min_allowed}")


@dataclass(frozen=True)
class DisturbancePulseSpec:
    """Mid-episode random external force/torque kicks applied to the pen in the palm frame."""

    enabled: bool = False
    prob_per_step: float = 0.008  # ~0.4 kicks/s at 50 Hz
    duration_steps: tuple[int, int] = (1, 3)
    force_max_n: float = 0.35
    torque_max_nm: float = 0.015

    def __post_init__(self) -> None:
        if not 0.0 <= self.prob_per_step <= 1.0:
            raise ValueError(f"prob_per_step must be in [0, 1], got {self.prob_per_step}")
        lo, hi = self.duration_steps
        if lo < 1 or hi < lo:
            raise ValueError(f"duration_steps must satisfy 1 <= lo <= hi, got {self.duration_steps}")
        if self.force_max_n < 0.0 or self.torque_max_nm < 0.0:
            raise ValueError("force_max_n and torque_max_nm must be non-negative")


class DisturbancePulseTracker:
    """Stateful per-environment generator for multi-step disturbance wrenches on the pen.

    Call :meth:`reset` on reset environments and :meth:`step` once per control step.
    """

    def __init__(self, num_envs: int, spec: DisturbancePulseSpec = DisturbancePulseSpec()):
        if num_envs < 1:
            raise ValueError(f"num_envs must be positive, got {num_envs}")
        self.num_envs = int(num_envs)
        self.spec = spec
        self.steps_remaining = np.zeros(self.num_envs, dtype=np.int32)
        self.force_palm = np.zeros((self.num_envs, 3), dtype=np.float32)
        self.torque_palm = np.zeros((self.num_envs, 3), dtype=np.float32)

    @property
    def active(self) -> np.ndarray:
        return self.steps_remaining > 0

    def reset(self, env_ids: np.ndarray | list[int] | slice | None = None) -> None:
        if env_ids is None:
            idx: slice | np.ndarray = slice(None)
        elif isinstance(env_ids, slice):
            idx = env_ids
        else:
            idx = np.asarray(env_ids, dtype=np.int64)
            if idx.size == 0:
                return
        self.steps_remaining[idx] = 0
        self.force_palm[idx] = 0.0
        self.torque_palm[idx] = 0.0

    def step(
        self,
        rng: np.random.Generator,
        *,
        suppress_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance one control step and return ``(active, force_palm, torque_palm)``."""
        if not self.spec.enabled:
            self.steps_remaining[:] = 0
            self.force_palm[:] = 0.0
            self.torque_palm[:] = 0.0
            return self.active.copy(), self.force_palm.copy(), self.torque_palm.copy()

        # Expire finished pulses.
        self.steps_remaining = np.maximum(self.steps_remaining - 1, 0)
        expired = self.steps_remaining == 0
        self.force_palm[expired] = 0.0
        self.torque_palm[expired] = 0.0

        # Optionally clear and suppress pulses (e.g. while the pen is vanished).
        suppressed = (
            np.zeros(self.num_envs, dtype=bool)
            if suppress_mask is None
            else np.asarray(suppress_mask, dtype=bool)
        )
        if np.any(suppressed):
            self.steps_remaining[suppressed] = 0
            self.force_palm[suppressed] = 0.0
            self.torque_palm[suppressed] = 0.0

        eligible = (self.steps_remaining == 0) & ~suppressed
        trigger = eligible & (rng.random(self.num_envs) < self.spec.prob_per_step)
        count = int(trigger.sum())
        if count > 0:
            lo, hi = self.spec.duration_steps
            self.steps_remaining[trigger] = rng.integers(lo, hi + 1, size=count, dtype=np.int32)
            # Sample random 3D directions with uniform magnitudes up to max force / torque.
            f_dir = rng.normal(size=(count, 3))
            f_dir /= np.maximum(np.linalg.norm(f_dir, axis=-1, keepdims=True), 1e-8)
            f_mag = rng.uniform(0.0, self.spec.force_max_n, size=(count, 1))
            self.force_palm[trigger] = (f_dir * f_mag).astype(np.float32)

            t_dir = rng.normal(size=(count, 3))
            t_dir /= np.maximum(np.linalg.norm(t_dir, axis=-1, keepdims=True), 1e-8)
            t_mag = rng.uniform(0.0, self.spec.torque_max_nm, size=(count, 1))
            self.torque_palm[trigger] = (t_dir * t_mag).astype(np.float32)

        return self.active.copy(), self.force_palm.copy(), self.torque_palm.copy()


@dataclass(frozen=True)
class PenSpinDRSpec:
    """Episode-level physics domain randomization and perturbation specification."""

    enabled: bool = True
    per_joint_hand_dr: bool = True

    # Pen physical properties
    mass_kg: Range = (0.020, 0.075)
    diameter_m: Range = (0.0145, 0.0185)
    length_m: Range = (0.21, 0.25)
    com_axial_m: Range = (-0.025, 0.025)
    sliding_friction: Range = (0.3, 0.8)
    torsional_friction: Range = (0.0001, 0.0006)

    # ALLEX hand actuator / joint dynamics & encoder calibration
    frictionloss_scale: Range = (0.5, 1.5)
    kp_scale: Range = (0.8, 1.2)
    kv_scale: Range = (0.7, 1.3)
    armature_scale: Range = (0.85, 1.15)
    joint_damping: Range = (0.0, 0.0)  # Additive viscous damping (N m s / rad); nominal ALLEX is 0.
    encoder_bias_rad: Range = (-0.015, 0.015)

    # Mid-episode perturbations
    disturbance: DisturbancePulseSpec = field(default_factory=DisturbancePulseSpec)
    enable_vanish_reappear: bool = False

    def __post_init__(self) -> None:
        for name in (
            "mass_kg",
            "diameter_m",
            "length_m",
            "sliding_friction",
            "torsional_friction",
            "frictionloss_scale",
            "kp_scale",
            "kv_scale",
            "armature_scale",
        ):
            _validate_range(name, getattr(self, name), strictly_positive=True)
        _validate_range("joint_damping", self.joint_damping, min_allowed=0.0)
        _validate_range("com_axial_m", self.com_axial_m)
        _validate_range("encoder_bias_rad", self.encoder_bias_rad)


# --- Canonical presets ----------------------------------------------------------------------------
NOMINAL_DR: Final = PenSpinDRSpec(
    enabled=False,
    per_joint_hand_dr=True,
    mass_kg=(NOMINAL_PEN.mass, NOMINAL_PEN.mass),
    diameter_m=(2.0 * NOMINAL_PEN.radius, 2.0 * NOMINAL_PEN.radius),
    length_m=(NOMINAL_PEN.length, NOMINAL_PEN.length),
    com_axial_m=(0.0, 0.0),
    sliding_friction=(NOMINAL_PEN.contact.friction[0], NOMINAL_PEN.contact.friction[0]),
    torsional_friction=(0.0003, 0.0003),
    frictionloss_scale=(1.0, 1.0),
    kp_scale=(1.0, 1.0),
    kv_scale=(1.0, 1.0),
    armature_scale=(1.0, 1.0),
    joint_damping=(0.0, 0.0),
    encoder_bias_rad=(0.0, 0.0),
    disturbance=DisturbancePulseSpec(enabled=False),
    enable_vanish_reappear=False,
)

STANDARD_DR: Final = PenSpinDRSpec(
    enabled=True,
    per_joint_hand_dr=True,
    mass_kg=(0.020, 0.075),
    diameter_m=(0.0145, 0.0185),
    length_m=(0.21, 0.25),
    com_axial_m=(-0.025, 0.025),
    sliding_friction=(0.3, 0.8),
    torsional_friction=(0.0001, 0.0006),
    frictionloss_scale=(0.5, 1.5),
    kp_scale=(0.8, 1.2),
    kv_scale=(0.7, 1.3),
    armature_scale=(0.85, 1.15),
    joint_damping=(0.0, 0.0),
    encoder_bias_rad=(-0.015, 0.015),
    disturbance=DisturbancePulseSpec(
        enabled=True,
        prob_per_step=0.008,
        duration_steps=(1, 3),
        force_max_n=0.35,
        torque_max_nm=0.015,
    ),
    enable_vanish_reappear=True,
)


# Deterministic fixed-hardware presets for Non-DR head-to-head backdrivability & grip-force comparisons.
# All use ``enabled=True`` with point-mass bounds (``lo == hi``) so every backend (Gymnasium, mjlab,
# Isaac Lab) writes exact deterministic joint dynamics with zero randomization noise, zero vanish, and
# zero external disturbance pulses.
ALLEX_LOW_GRIP_DR: Final = PenSpinDRSpec(
    enabled=True,
    per_joint_hand_dr=True,
    mass_kg=(NOMINAL_PEN.mass, NOMINAL_PEN.mass),
    diameter_m=(2.0 * NOMINAL_PEN.radius, 2.0 * NOMINAL_PEN.radius),
    length_m=(NOMINAL_PEN.length, NOMINAL_PEN.length),
    com_axial_m=(0.0, 0.0),
    sliding_friction=(NOMINAL_PEN.contact.friction[0], NOMINAL_PEN.contact.friction[0]),
    torsional_friction=(0.0003, 0.0003),
    frictionloss_scale=(1.0, 1.0),
    kp_scale=(0.10, 0.10),  # 2.0-4.0 N m / rad compliant low-grip impedance (cf. Dex5s ~1.9 N m / rad)
    kv_scale=(0.20, 0.20),  # 0.10-0.20 N m s / rad
    armature_scale=(1.0, 1.0),
    joint_damping=(0.0, 0.0),
    encoder_bias_rad=(0.0, 0.0),
    disturbance=DisturbancePulseSpec(enabled=False),
    enable_vanish_reappear=False,
)

GEARED_LOW_GRIP_DR: Final = PenSpinDRSpec(
    enabled=True,
    per_joint_hand_dr=True,
    mass_kg=(NOMINAL_PEN.mass, NOMINAL_PEN.mass),
    diameter_m=(2.0 * NOMINAL_PEN.radius, 2.0 * NOMINAL_PEN.radius),
    length_m=(NOMINAL_PEN.length, NOMINAL_PEN.length),
    com_axial_m=(0.0, 0.0),
    sliding_friction=(NOMINAL_PEN.contact.friction[0], NOMINAL_PEN.contact.friction[0]),
    torsional_friction=(0.0003, 0.0003),
    frictionloss_scale=(8.0, 8.0),  # 0.11-0.47 N m geared drivetrain dry friction (8x ALLEX)
    kp_scale=(0.10, 0.10),  # Identical compliant low-grip PD as ALLEX_LOW_GRIP_DR
    kv_scale=(0.20, 0.20),
    armature_scale=(1.0, 1.0),
    joint_damping=(0.08, 0.08),  # 0.08 N m s / rad viscous gearbox drag
    encoder_bias_rad=(0.0, 0.0),
    disturbance=DisturbancePulseSpec(enabled=False),
    enable_vanish_reappear=False,
)

GEARED_NOMINAL_DR: Final = PenSpinDRSpec(
    enabled=True,
    per_joint_hand_dr=True,
    mass_kg=(NOMINAL_PEN.mass, NOMINAL_PEN.mass),
    diameter_m=(2.0 * NOMINAL_PEN.radius, 2.0 * NOMINAL_PEN.radius),
    length_m=(NOMINAL_PEN.length, NOMINAL_PEN.length),
    com_axial_m=(0.0, 0.0),
    sliding_friction=(NOMINAL_PEN.contact.friction[0], NOMINAL_PEN.contact.friction[0]),
    torsional_friction=(0.0003, 0.0003),
    frictionloss_scale=(8.0, 8.0),  # 8x ALLEX dry friction
    kp_scale=(1.0, 1.0),  # Stiff nominal PD (20-40 N m / rad) fighting gearbox friction
    kv_scale=(1.0, 1.0),
    armature_scale=(1.0, 1.0),
    joint_damping=(0.08, 0.08),  # 0.08 N m s / rad viscous gearbox drag
    encoder_bias_rad=(0.0, 0.0),
    disturbance=DisturbancePulseSpec(enabled=False),
    enable_vanish_reappear=False,
)


DR_SPEC_PRESETS: Final = {
    "nominal": NOMINAL_DR,
    "standard": STANDARD_DR,
    "allex_low_grip": ALLEX_LOW_GRIP_DR,
    "geared_low_grip": GEARED_LOW_GRIP_DR,
    "geared_nominal": GEARED_NOMINAL_DR,
}


def resolve_dr_spec(value: PenSpinDRSpec | str) -> PenSpinDRSpec:
    """``value`` itself, or the preset that it names, so that JSON options and recipes can select one."""
    if isinstance(value, PenSpinDRSpec):
        return value
    if not isinstance(value, str) or value not in DR_SPEC_PRESETS:
        raise ValueError(f"dr_spec must be a PenSpinDRSpec or one of {sorted(DR_SPEC_PRESETS)}, got {value!r}")
    return DR_SPEC_PRESETS[value]


# --- Sampled episode parameters -------------------------------------------------------------------
@dataclass(frozen=True)
class EpisodeDRParams:
    """Realized per-environment physics parameters for ``N`` parallel environments."""

    mass_kg: np.ndarray  # (N,)
    diameter_m: np.ndarray  # (N,)
    length_m: np.ndarray  # (N,)
    com_axial_m: np.ndarray  # (N,)
    sliding_friction: np.ndarray  # (N,)
    torsional_friction: np.ndarray  # (N,)
    frictionloss_scale: np.ndarray  # (N, 15)
    kp_scale: np.ndarray  # (N, 15)
    kv_scale: np.ndarray  # (N, 15)
    armature_scale: np.ndarray  # (N, 15)
    joint_damping: np.ndarray  # (N, 15)
    encoder_bias_rad: np.ndarray  # (N, 15)

    def __post_init__(self) -> None:
        count = len(self.mass_kg)
        if count < 1:
            raise ValueError("EpisodeDRParams requires at least one environment")
        for name in _SCALAR_FIELDS:
            arr = getattr(self, name)
            if arr.shape != (count,):
                raise ValueError(f"{name} has shape {arr.shape}, expected ({count},)")
            if not np.isfinite(arr).all():
                raise ValueError(f"{name} contains non-finite values")
        for name in _JOINT_FIELDS:
            arr = getattr(self, name)
            if arr.shape != (count, hand.NUM_ACTIVE):
                raise ValueError(f"{name} has shape {arr.shape}, expected ({count}, {hand.NUM_ACTIVE})")
            if not np.isfinite(arr).all():
                raise ValueError(f"{name} contains non-finite values")

    @property
    def num_envs(self) -> int:
        return len(self.mass_kg)

    @property
    def pen_radius_m(self) -> np.ndarray:
        return 0.5 * self.diameter_m

    @property
    def pen_inertia_diag(self) -> np.ndarray:
        """Principal cylinder moments ``(N, 3)`` about the pen center along ``(X, Y, Z)``."""
        ix, iy, iz = solid_cylinder_inertia(
            self.mass_kg.astype(np.float64),
            self.pen_radius_m.astype(np.float64),
            self.length_m.astype(np.float64),
        )
        return np.stack((ix, iy, iz), axis=-1).astype(np.float32)

    @property
    def effective_frictionloss(self) -> np.ndarray:
        return (self.frictionloss_scale * hand.FRICTIONLOSS).astype(np.float32)

    @property
    def effective_kp(self) -> np.ndarray:
        return (self.kp_scale * hand.KP).astype(np.float32)

    @property
    def effective_kv(self) -> np.ndarray:
        return (self.kv_scale * hand.KV).astype(np.float32)

    @property
    def effective_armature(self) -> np.ndarray:
        return (self.armature_scale * hand.ARMATURE).astype(np.float32)

    @property
    def effective_damping(self) -> np.ndarray:
        return self.joint_damping.astype(np.float32)

    def replace_envs(self, env_ids: np.ndarray | list[int], replacement: EpisodeDRParams) -> EpisodeDRParams:
        """Return a new :class:`EpisodeDRParams` with ``env_ids`` replaced by ``replacement``."""
        ids = np.asarray(env_ids, dtype=np.int64)
        if len(ids) != replacement.num_envs:
            raise ValueError(f"Expected {len(ids)} replacement rows, got {replacement.num_envs}")
        updated = {}
        for name, _ in DR_PRIVILEGED_LAYOUT:
            arr = getattr(self, name).copy()
            arr[ids] = getattr(replacement, name)
            updated[name] = arr
        return EpisodeDRParams(**updated)


def _draw_scalar(bounds: Range, count: int, rng: np.random.Generator, enabled: bool) -> np.ndarray:
    lo, hi = bounds
    if not enabled or hi <= lo:
        return np.full(count, 0.5 * (lo + hi), dtype=np.float32)
    return rng.uniform(lo, hi, size=count).astype(np.float32)


def _draw_joint(bounds: Range, count: int, rng: np.random.Generator, enabled: bool, per_joint: bool) -> np.ndarray:
    lo, hi = bounds
    if not enabled or hi <= lo:
        return np.full((count, hand.NUM_ACTIVE), 0.5 * (lo + hi), dtype=np.float32)
    if per_joint:
        return rng.uniform(lo, hi, size=(count, hand.NUM_ACTIVE)).astype(np.float32)
    shared = rng.uniform(lo, hi, size=(count, 1)).astype(np.float32)
    return np.broadcast_to(shared, (count, hand.NUM_ACTIVE)).copy()


def sample_dr_params(
    spec: PenSpinDRSpec,
    count: int,
    rng: np.random.Generator | None = None,
) -> EpisodeDRParams:
    """Sample ``count`` independent episode DR parameter sets from ``spec``."""
    if count < 1:
        raise ValueError(f"count must be positive, got {count}")
    generator = rng if rng is not None else np.random.default_rng()
    values: dict[str, np.ndarray] = {}
    for name in _SCALAR_FIELDS:
        values[name] = _draw_scalar(getattr(spec, name), count, generator, spec.enabled)
    for name in _JOINT_FIELDS:
        values[name] = _draw_joint(getattr(spec, name), count, generator, spec.enabled, spec.per_joint_hand_dr)
    return EpisodeDRParams(**values)


def _normalize_to_unit_interval(values: np.ndarray, bounds: Range) -> np.ndarray:
    lo, hi = bounds
    arr = np.asarray(values, dtype=np.float64)
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    normalized = 2.0 * (arr - lo) / (hi - lo) - 1.0
    return np.clip(normalized, -1.0, 1.0).astype(np.float32)


def encode_dr_privileged(params: EpisodeDRParams, spec: PenSpinDRSpec = STANDARD_DR) -> np.ndarray:
    """Encode episode DR parameters into a normalized ``[-1, 1]`` float32 vector ``(N, DR_PRIVILEGED_DIM)``.

    Ranges with ``lo == hi`` encode cleanly to ``0.0`` without division by zero. Values outside
    ``spec`` bounds (e.g. during cross-preset evaluation) are clamped to ``[-1, 1]``.
    """
    parts = []
    for name, _ in DR_PRIVILEGED_LAYOUT:
        raw = getattr(params, name)
        norm = _normalize_to_unit_interval(raw, getattr(spec, name))
        if norm.ndim == 1:
            norm = norm[:, None]
        parts.append(norm)
    return np.concatenate(parts, axis=-1).astype(np.float32)
