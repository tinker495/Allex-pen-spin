"""Blind proprioception-only pen spinning with asymmetric actor-critic and vanish/reappear training.

Inspired by WIRobotics / ALLEX's proprioception-only dexterity philosophy: no vision, no tactile
arrays, and no human demonstrations are required at policy execution time. The blind actor relies
solely on a frame-stacked history of motor proprioception and past actions plus a 3D right-hand-rule
target angular velocity command ``omega_cmd_palm = [wx, wy, wz]`` in ``R_Palm_Link`` frame,
exploiting ALLEX's backdrivable tendons (``damping=0``, ``frictionloss=0.014-0.059 N m``, 5 g distal
links).

Asymmetric Actor-Critic contract ("See to Reach, Feel to Grasp" ALLEX hardware-mapped blind reflex)
    - **Actor (100% Blind, Real ALLEX Hardware Measurable)**: Multi-scale dilated temporal taps
      (default 12 taps over a 32-step ring buffer = 0.64 s at 50 Hz; 20 ms resolution on ``t-4..t``
      plus log-spaced taps back to ``t-31``) of the 60D contact-reflex & 20 kHz torque history frame
      ``[joint_pos_rel(15), joint_tracking_err(15), joint_vel(15), motor_torque_norm(15)]``,
      followed ONCE by 81D current-step blind extras ``[last_action(15), action_delta(15),
      fk_fingertip_pos_palm(15), fk_fingertip_vel_palm(15), fk_passive_joint_pos(5),
      fk_fingertip_pairwise_dist(10), gravity_palm(3), omega_cmd_palm(3)]`` where FK positions,
      velocities, passive joints and pairwise fingertip distances are computed strictly from
      noisy/biased encoder readings ``(q_meas, qdot_meas)`` (total dim ``num_taps * 60 + 81``:
      ``801`` for default 32-step / 12-tap, ``141`` for ``H=1``).
    - **Critic (Full Privileged)**: Clean current proprioception + palm gravity (93D) + hand,
      object-relative geometry & full 16-link ``c_full`` contact sensing including
      ``pen_to_fingertip_vectors(15)``, ``hand_link_contact_binary(16)`` and
      ``hand_link_contact_force(16)`` (72D) + full pen state in palm frame (16D) + 3D angular
      velocity command, transverse tracking & ``pen_in_hand_score(1)`` (10D) + normalized episode
      DR physics vector (:data:`DR_PRIVILEGED_DIM`) + ``disturbance_wrench_palm(6)`` +
      ``is_vanished(1)`` (total 294D).

Stateless observation invariant
    :class:`ProprioHistoryBuffer` (and :class:`TorchProprioHistoryBuffer`) MUST be updated via
    ``reset`` / ``push`` ONCE per simulator step — never inside observation assembly. Reading the
    stacked observation via ``read_flat()`` or :func:`assemble_blind_observations` is 100% pure and
    idempotent, making it safe for Isaac Lab ``reject_stateful_observations`` and terminal
    observation double-reads.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from typing import ClassVar, Final, Literal, Sequence

import numpy as np

from . import allex_hand as hand
from .dr_spec import (
    DR_PRIVILEGED_DIM,
    NOMINAL_DR,
    STANDARD_DR,
    EpisodeDRParams,
    PenSpinDRSpec,
    encode_dr_privileged,
    sample_dr_params,
)
from .pen import NOMINAL_PEN, PenSpec
from .rotations import matrix_to_quat, normalize, rotvec_to_matrix
from .task_spec import (
    CONTACT_FORCE_THRESHOLD_N,
    POSITION_BOUND_M,
    ObservationTerm,
    TimingSpec,
    assemble_observation,
    fingertip_pen_distance,
    gaussian_score,
)

# --- Canonical 3D command & action-mapping constants ----------------------------------------------
OMEGA_CMD_MAX_SPEED: Final = 4.0  # rad/s canonical command normalization ceiling
OMEGA_CMD_OBS_SCALE: Final = 1.0 / OMEGA_CMD_MAX_SPEED  # 0.25 -> O(1) inputs in [-1, 1]
DEFAULT_SPIN_CMD_SPEED: Final = 3.0  # rad/s fallback when lifting legacy scalar target_spin_dir

# Exact affine full-ROM constants shared between NumPy and mjlab / Isaac Lab Torch backends.
JOINT_ROM_MID: Final[np.ndarray] = 0.5 * (hand.JOINT_LOWER + hand.JOINT_UPPER)
JOINT_ROM_MID.flags.writeable = False
JOINT_ROM_HALF_RANGE: Final[np.ndarray] = 0.5 * (hand.JOINT_UPPER - hand.JOINT_LOWER)
JOINT_ROM_HALF_RANGE.flags.writeable = False
DEFAULT_POSE_AFFINE_ACTION: Final[np.ndarray] = (hand.DEFAULT_JOINT_POS - JOINT_ROM_MID) / JOINT_ROM_HALF_RANGE
DEFAULT_POSE_AFFINE_ACTION.flags.writeable = False

SpinCommandPreset = Literal["palm_normal", "tilted_3d"]

# --- Observation layouts --------------------------------------------------------------------------
BLIND_ACTOR_STEP_TERMS: Final[tuple[ObservationTerm, ...]] = (
    ObservationTerm("joint_pos_rel", hand.NUM_ACTIVE, scale=1.0, noise=0.002),
    ObservationTerm("joint_tracking_err", hand.NUM_ACTIVE, scale=2.0, noise=0.0, clip=(-2.0, 2.0)),
    ObservationTerm("joint_vel", hand.NUM_ACTIVE, scale=0.25, noise=0.04, clip=(-30.0, 30.0)),
    ObservationTerm("motor_torque_norm", hand.NUM_ACTIVE, scale=1.0, noise=0.005, clip=(-5.0, 5.0)),
)
# Encoder noise is applied before deriving tracking error and FK. Only torque needs a draw at assembly.
_MEASURED_STEP_TERMS: Final = tuple(
    replace(term, noise=0.0) if term.name in ("joint_pos_rel", "joint_vel") else term
    for term in BLIND_ACTOR_STEP_TERMS
)
BLIND_ACTOR_STEP_DIM: Final = sum(term.dim for term in BLIND_ACTOR_STEP_TERMS)  # 60


def _build_step_layout() -> dict[str, tuple[slice, float]]:
    layout: dict[str, tuple[slice, float]] = {}
    offset = 0
    for term in BLIND_ACTOR_STEP_TERMS:
        layout[term.name] = (slice(offset, offset + term.dim), float(term.scale))
        offset += term.dim
    return layout


# Exact (slice, scale) unpack map for the 60D blind actor proprioception frame.
BLIND_ACTOR_STEP_LAYOUT: Final[dict[str, tuple[slice, float]]] = _build_step_layout()

# Multi-scale temporal dilated history: 32-step ring buffer (0.64 s at 50 Hz) sampled at 12 taps
# with full 20 ms resolution on t-4..t and log-spaced memory back to t-31.
BLIND_DEFAULT_HISTORY_LEN: Final = 32
BLIND_DEFAULT_HISTORY_TAPS: Final[tuple[int, ...]] = (31, 25, 20, 15, 11, 8, 6, 4, 3, 2, 1, 0)
BLIND_DEFAULT_TAP_INDICES: Final[tuple[int, ...]] = tuple(
    BLIND_DEFAULT_HISTORY_LEN - 1 - age for age in BLIND_DEFAULT_HISTORY_TAPS
)

# Appended ONCE after the dilated history taps (100% real ALLEX hardware measurable: zero vision, zero tactile skin).
BLIND_ACTOR_CURRENT_TERMS: Final[tuple[ObservationTerm, ...]] = (
    ObservationTerm("last_action", hand.NUM_ACTIVE, scale=1.0, noise=0.0),
    ObservationTerm("action_delta", hand.NUM_ACTIVE, scale=1.0, noise=0.0),  # state.action - state.prev_action
    ObservationTerm("fk_fingertip_pos_palm", 5 * 3, scale=1.0, noise=0.0),
    ObservationTerm("fk_fingertip_vel_palm", 5 * 3, scale=0.5, noise=0.0, clip=(-5.0, 5.0)),
    ObservationTerm("fk_passive_joint_pos", hand.NUM_PASSIVE, scale=1.0, noise=0.0),
    ObservationTerm("fk_fingertip_pairwise_dist", hand.NUM_FINGERTIP_PAIRS, scale=5.0, noise=0.0, clip=(0.0, 0.25)),
    ObservationTerm("gravity_palm", 3, scale=1.0, noise=0.0),
    ObservationTerm("omega_cmd_palm", 3, scale=OMEGA_CMD_OBS_SCALE, noise=0.0),
)
BLIND_ACTOR_CURRENT_DIM: Final = sum(term.dim for term in BLIND_ACTOR_CURRENT_TERMS)  # 81

# Command slice kept as a named sub-layout (final 3 dims of BLIND_ACTOR_CURRENT_TERMS).
BLIND_ACTOR_CMD_TERMS: Final[tuple[ObservationTerm, ...]] = (
    ObservationTerm("omega_cmd_palm", 3, scale=OMEGA_CMD_OBS_SCALE, noise=0.0),
)
BLIND_ACTOR_CMD_DIM: Final = sum(term.dim for term in BLIND_ACTOR_CMD_TERMS)  # 3

# Auxiliary distillation target width: [pen_pos_bounded(3), pen_axis_palm(3), hand_link_contact_binary(16), pen_in_hand_score(1)].
BLIND_AUX_DIM: Final = 3 + 3 + hand.NUM_HAND_CONTACT_LINKS + 1  # 23


def blind_actor_obs_dim(history_len: int = BLIND_DEFAULT_HISTORY_LEN, num_taps: int | None = None) -> int:
    """Total blind actor observation dimension ``num_taps * 60 + 81``.

    Defaults to ``history_len=32`` with ``12`` multi-scale dilated taps (``801D``). When
    ``num_taps`` is ``None`` and ``history_len != 32``, every buffered step is read (e.g. ``141D``
    for ``history_len=1``, ``561D`` for ``history_len=8``).
    """
    if history_len < 1:
        raise ValueError(f"history_len must be >= 1, got {history_len}")
    if num_taps is None:
        taps = len(BLIND_DEFAULT_TAP_INDICES) if history_len == BLIND_DEFAULT_HISTORY_LEN else history_len
    else:
        if num_taps < 1:
            raise ValueError(f"num_taps must be >= 1, got {num_taps}")
        taps = int(num_taps)
    return taps * BLIND_ACTOR_STEP_DIM + BLIND_ACTOR_CURRENT_DIM


BLIND_ACTOR_DEFAULT_OBS_DIM: Final = blind_actor_obs_dim()  # 801

BLIND_CRITIC_OBSERVATIONS: Final[tuple[ObservationTerm, ...]] = (
    # Clean current proprioception + palm gravity (93)
    ObservationTerm("joint_pos_rel", hand.NUM_ACTIVE, scale=1.0),
    ObservationTerm("joint_vel", hand.NUM_ACTIVE, scale=0.25, clip=(-30.0, 30.0)),
    ObservationTerm("joint_tracking_err", hand.NUM_ACTIVE, scale=2.0, clip=(-2.0, 2.0)),
    ObservationTerm("motor_torque_norm", hand.NUM_ACTIVE, scale=1.0, clip=(-5.0, 5.0)),
    ObservationTerm("last_action", hand.NUM_ACTIVE, scale=1.0),
    ObservationTerm("prev_action", hand.NUM_ACTIVE, scale=1.0),
    ObservationTerm("gravity_palm", 3, scale=1.0),
    # Hand, object-relative geometry & full 16-link c_full contact sensing (72)
    ObservationTerm("passive_joint_pos", hand.NUM_PASSIVE, scale=1.0),
    ObservationTerm("fingertip_pos_palm", 5 * 3, scale=1.0),
    ObservationTerm("pen_to_fingertip_vectors", 5 * 3, scale=5.0, clip=(-0.25, 0.25)),
    ObservationTerm("fingertip_pen_dist", 5, scale=5.0, clip=(-0.05, 0.30)),
    ObservationTerm("hand_link_contact_binary", hand.NUM_HAND_CONTACT_LINKS, scale=1.0),  # 16-link c_full
    ObservationTerm("hand_link_contact_force", hand.NUM_HAND_CONTACT_LINKS, scale=0.2, clip=(0.0, 25.0)),  # N scaled to O(1)
    # Full ground-truth pen state in palm frame (16)
    ObservationTerm("pen_pos_palm", 3, scale=1.0, clip=(-0.5, 0.5)),
    ObservationTerm("pen_quat_palm", 4, scale=1.0),  # wxyz
    ObservationTerm("pen_axis_palm", 3, scale=1.0),
    ObservationTerm("pen_lin_vel_palm", 3, scale=1.0, clip=(-5.0, 5.0)),
    ObservationTerm("pen_ang_vel_palm", 3, scale=0.1, clip=(-50.0, 50.0)),
    # 3D right-hand-rule angular velocity command, transverse tracking & stable-grasp score (10)
    ObservationTerm("omega_cmd_palm", 3, scale=OMEGA_CMD_OBS_SCALE),
    ObservationTerm("pen_omega_perp_palm", 3, scale=OMEGA_CMD_OBS_SCALE, clip=(-50.0, 50.0)),
    ObservationTerm("omega_err_palm", 3, scale=OMEGA_CMD_OBS_SCALE, clip=(-50.0, 50.0)),
    ObservationTerm("pen_in_hand_score", 1, scale=1.0),
    # Normalized episode DR physics, disturbances & vanish event flag (DR_PRIVILEGED_DIM + 7 = 103)
    ObservationTerm("dr_params", DR_PRIVILEGED_DIM, scale=1.0),
    ObservationTerm("disturbance_wrench_palm", 6, scale=1.0, clip=(-5.0, 5.0)),
    ObservationTerm("is_vanished", 1, scale=1.0),
)
BLIND_CRITIC_OBS_DIM: Final = sum(term.dim for term in BLIND_CRITIC_OBSERVATIONS)

# Base orientation with pen local +X shaft lying along palm +Z (flat in the Y-Z palm plane).
_FLAT_PEN_BASE_ROT: Final = np.array(
    (
        (0.0, 0.0, -1.0),
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
    ),
    dtype=np.float64,
)
_FLAT_PEN_BASE_ROT.flags.writeable = False


# --- Dead-zone-free FlashSAC blind action mapping -------------------------------------------------
@dataclass(frozen=True)
class BlindActionSpec:
    """Dead-zone-free joint target mapping for bounded ``action in [-1, 1]`` (e.g. FlashSAC tanh).

    Affinely maps ``[-1, 1]`` onto ``[JOINT_LOWER, JOINT_UPPER]`` via ``q_mid + action * q_half_range`` with EMA
    smoothing ``ema_alpha``. Asymmetric joints such as ``Thumb_Yaw [-2.62, 0]`` and ``Finger_PIP [0, 1.92]`` have zero
    dead zone.
    """

    ema_alpha: float = 0.35

    def __post_init__(self) -> None:
        if not 0.0 < self.ema_alpha <= 1.0:
            raise ValueError(f"ema_alpha must be in (0, 1], got {self.ema_alpha}")

    @property
    def dim(self) -> int:
        return hand.NUM_ACTIVE

    @property
    def q_mid(self) -> np.ndarray:
        return JOINT_ROM_MID

    @property
    def q_half_range(self) -> np.ndarray:
        return JOINT_ROM_HALF_RANGE



def action_to_affine_rom_target(action: np.ndarray | Sequence[float]) -> np.ndarray:
    """Pure affine bijection from ``[-1, 1]`` onto ``[JOINT_LOWER, JOINT_UPPER]`` (zero dead zone)."""
    clipped = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    return np.clip(JOINT_ROM_MID + clipped * JOINT_ROM_HALF_RANGE, hand.JOINT_LOWER, hand.JOINT_UPPER)


def joint_pos_to_affine_action(joint_pos: np.ndarray | Sequence[float]) -> np.ndarray:
    """Exact inverse of :func:`action_to_affine_rom_target` mapping joint angles to ``[-1, 1]``."""
    q = np.asarray(joint_pos, dtype=np.float64)
    return np.clip((q - JOINT_ROM_MID) / JOINT_ROM_HALF_RANGE, -1.0, 1.0)


def init_blind_action_state(
    num_envs: int,
    initial_target: np.ndarray | Sequence[float] | None = None,
) -> np.ndarray:
    """Initialize per-env ``filtered`` joint targets ``(N, 15)`` for smooth warm-start after reset."""
    if num_envs < 1:
        raise ValueError(f"num_envs must be positive, got {num_envs}")
    if initial_target is None:
        return np.tile(hand.DEFAULT_JOINT_POS, (num_envs, 1)).astype(np.float64)
    arr = np.asarray(initial_target, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape != (hand.NUM_ACTIVE,):
            raise ValueError(f"initial_target has shape {arr.shape}, expected ({hand.NUM_ACTIVE},)")
        arr = np.tile(arr, (num_envs, 1))
    elif arr.shape != (num_envs, hand.NUM_ACTIVE):
        raise ValueError(f"initial_target has shape {arr.shape}, expected ({num_envs}, {hand.NUM_ACTIVE})")
    return np.clip(arr, hand.JOINT_LOWER, hand.JOINT_UPPER)


def compute_blind_joint_target(
    action: np.ndarray | Sequence[float],
    filtered: np.ndarray | Sequence[float] | None,
    spec: BlindActionSpec = BlindActionSpec(),
) -> tuple[np.ndarray, np.ndarray]:
    """Map bounded ``action in [-1, 1]`` to ``(joint_target, next_filtered)`` in radians.

    ``filtered`` stores the previous joint target in radians (initialized via
    :func:`init_blind_action_state` on episode reset so the first step warm-starts smoothly from
    ``DEFAULT_JOINT_POS``). Passing ``filtered=None`` yields the direct un-smoothed target.
    """
    clipped = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    raw_target = JOINT_ROM_MID + clipped * JOINT_ROM_HALF_RANGE
    if filtered is not None:
        prev = np.asarray(filtered, dtype=np.float64)
        raw_target = (1.0 - spec.ema_alpha) * prev + spec.ema_alpha * raw_target
    target = np.clip(raw_target, hand.JOINT_LOWER, hand.JOINT_UPPER)
    return target, target.copy()


# --- 3D Right-Hand-Rule Angular Velocity Command --------------------------------------------------
@dataclass(frozen=True)
class CradleBridgeSpec:
    """Require a consecutive stable hold before releasing a pending spin command."""

    enabled: bool = False
    min_hold_steps: int = 20  # 0.40 s at 50 Hz
    max_omega_rad_s: float = 0.50
    max_pos_offset_m: float = 0.035
    min_contacts: int = 2  # Active hand links, or distal tips when only those sensors are available.
    max_bridge_steps: int | None = None  # Only an explicit timeout permits an unverified release.
    # A bridge that waited this long is stuck (the pen is wedged and cannot restart): the episode fails.
    max_bridge_fail_steps: int | None = None
    # Penalty per second for a pen beyond ``max_pos_offset_m``: weight * min((excess / max_pos_offset_m)^2, 4).
    # It does not depend on ``enabled``, so data collected without the live gate can carry the same reward.
    drift_penalty_weight: float = 0.0
    # From one spin to another, bridge only if the axis turns by at least this much, so that a change of speed in the
    # same direction applies at once. A reversal turns it by 180 degrees. 0 bridges every change.
    min_bridge_axis_angle_deg: float = 0.0
    # Penalty per second for a spin command that the pen does not follow: weight * stall fraction, which falls from 1
    # (still or wrong way) to 0 at ``STALL_SPEED_FRACTION`` of the commanded speed. Hold commands never pay it.
    # Like the drift penalty, it does not depend on ``enabled``.
    spin_stall_penalty_weight: float = 0.0
    # Flat penalty, once per episode, on the step that ends it with one of ``PENALIZED_FAILURES``. It is a return, not a
    # rate: no control interval scales it. Timeouts pay nothing. Like the drift penalty, it does not depend on ``enabled``.
    failure_penalty: float = 0.0
    # A spin command that the pen does not follow for this many consecutive control steps fails the episode
    # (``spin_stuck``). None disables it. Followed means a rate along the command of at least
    # ``max(spin_stall_min_frac * |command|, spin_stall_min_rad_s)``. Holds, bridges and vanished pens never count, and
    # a new command starts the count again. Like the drift penalty, it does not depend on ``enabled``.
    max_spin_stall_steps: int | None = None
    spin_stall_min_frac: float = 0.20
    spin_stall_min_rad_s: float = 0.15
    # Blind proprioception-only Hold-gate thresholds (evaluated strictly on the noisy/biased 60D actor frame):
    # - ``max_joint_vel_l2``: maximum ||q_dot_meas||_2 (rad/s) to count as quiescent (rejects active spin & braking).
    # - ``min_hold_torque_l2``: minimum ||motor_torque_norm||_2 confirming sustained pen-holding load whenever the hand
    #   is actively micro-stabilizing (||q_dot_meas||_2 > static_joint_vel_l2), rejecting empty-hand policy hunting.
    # - ``static_joint_vel_l2``: below this ||q_dot_meas||_2 (rad/s, safely above the ~0.12 rad/s noisy-encoder floor),
    #   a genuinely stationary passive cradle (e.g. ``hold_action`` on ``ready`` or palm-supported ``synth_hold_cradle``)
    #   is accepted without requiring active squeeze torque.
    max_joint_vel_l2: float = 4.5
    min_hold_torque_l2: float = 0.20
    static_joint_vel_l2: float = 0.30

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a bool")
        optional = ("max_bridge_steps", "max_bridge_fail_steps", "max_spin_stall_steps")
        for name in ("min_hold_steps", "min_contacts", *optional):
            value = getattr(self, name)
            if name in optional and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.min_contacts > len(hand.FINGERS):
            raise ValueError(f"min_contacts cannot exceed {len(hand.FINGERS)}")
        for name in ("max_omega_rad_s", "max_pos_offset_m", "max_joint_vel_l2"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value!r}")
        for name in (
            "drift_penalty_weight",
            "spin_stall_penalty_weight",
            "failure_penalty",
            "spin_stall_min_rad_s",
            "min_hold_torque_l2",
            "static_joint_vel_l2",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and not negative, got {value!r}")
        fraction = self.spin_stall_min_frac
        if type(fraction) not in (int, float) or not 0 <= fraction <= 1:
            raise ValueError(f"spin_stall_min_frac must lie in [0, 1], got {fraction!r}")
        angle = self.min_bridge_axis_angle_deg
        if type(angle) not in (int, float) or not 0 <= angle <= 180:
            raise ValueError(f"min_bridge_axis_angle_deg must lie in [0, 180], got {angle!r}")

    @property
    def max_direct_axis_cos(self) -> float:
        """Largest cosine between the old and the new spin axis that still needs a bridge."""
        if self.min_bridge_axis_angle_deg <= 0:
            return math.inf
        return math.cos(math.radians(self.min_bridge_axis_angle_deg)) + 1e-6  # float32 commands round


SPIN_CMD_EPS_RAD_S: Final = 0.1  # A slower command is a hold.
PEN_DRIFT_CLIP: Final = 4.0  # Ceiling of the squared normalized excess offset in the drift penalty.
STALL_SPEED_FRACTION: Final = 0.35  # A spin at this fraction of the commanded speed no longer counts as stalled.
STALL_MIN_SPEED_RAD_S: Final = 0.25  # Floor of that speed for slow commands.
# Terminations that cost ``CradleBridgeSpec.failure_penalty``. A diverged simulation (``unstable``) alone does not.
PENALIZED_FAILURES: Final = ("dropped", "far_from_palm", "bridge_stuck", "spin_stuck")


def penalized_failures(conditions):
    """Rows of the termination ``conditions`` (NumPy arrays or tensors) that hold one of ``PENALIZED_FAILURES``."""
    first, *others = (conditions[name] for name in PENALIZED_FAILURES if name in conditions)
    for other in others:
        first = first | other
    return first


@dataclass(frozen=True)
class SpinCommandSpec:
    """3D right-hand-rule angular velocity command ``omega_cmd_palm = [wx, wy, wz]`` (rad/s).

    A single 3D vector in ``R_Palm_Link`` encodes:
        - Spin axis: ``u = omega_cmd / ||omega_cmd||``
        - Spin direction: right-hand rule around ``u`` (``+u`` vs ``-u`` flips CCW <-> CW)
        - Spin speed: ``||omega_cmd||`` in ``[0, max_cmd_speed_rad_s]`` (``0`` = stable hold)
    """

    preset: SpinCommandPreset = "palm_normal"
    speed_range_rad_s: tuple[float, float] = (1.5, OMEGA_CMD_MAX_SPEED)
    max_tilt_deg: float = 35.0  # Half-angle cone around palm +X for preset="tilted_3d"
    allow_reverse: bool = True  # Sample both +u (CCW) and -u (CW) hemispheres
    reverse_prob: float = 0.5
    hold_prob: float = 0.10  # Probability of zero-velocity hold command (0, 0, 0)
    resample_interval_steps: tuple[int, int] | None = (50, 120)  # 1.0-2.4 s at 50 Hz (~4 pivots / 400-step ep)
    max_cmd_speed_rad_s: float = OMEGA_CMD_MAX_SPEED
    cradle_bridge: CradleBridgeSpec = field(default_factory=CradleBridgeSpec)

    def __post_init__(self) -> None:
        if self.preset not in ("palm_normal", "tilted_3d"):
            raise ValueError(f"Unknown SpinCommandSpec preset {self.preset!r}")
        lo, hi = self.speed_range_rad_s
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo < 0.0 or hi < lo:
            raise ValueError(f"speed_range_rad_s must satisfy 0 <= lo <= hi, got {self.speed_range_rad_s}")
        if not 0.0 <= self.max_tilt_deg <= 90.0:
            raise ValueError(f"max_tilt_deg must be in [0, 90], got {self.max_tilt_deg}")
        if not 0.0 <= self.reverse_prob <= 1.0:
            raise ValueError(f"reverse_prob must be in [0, 1], got {self.reverse_prob}")
        if not 0.0 <= self.hold_prob <= 1.0:
            raise ValueError(f"hold_prob must be in [0, 1], got {self.hold_prob}")
        if not math.isfinite(self.max_cmd_speed_rad_s) or self.max_cmd_speed_rad_s <= 0.0:
            raise ValueError(f"max_cmd_speed_rad_s must be positive, got {self.max_cmd_speed_rad_s}")
        if self.resample_interval_steps is not None:
            r_lo, r_hi = self.resample_interval_steps
            if r_lo < 1 or r_hi < r_lo:
                raise ValueError(
                    f"resample_interval_steps must satisfy 1 <= lo <= hi, got {self.resample_interval_steps}"
                )


# One command per episode. Mid-episode switches, for example (50, 120) steps, wait until the student rarely drops the pen.
TILTED_3D_SPIN_CMD: Final = SpinCommandSpec(preset="tilted_3d", max_tilt_deg=35.0, resample_interval_steps=None)
PALM_CRADLE_HUB_CMD: Final = SpinCommandSpec(
    preset="palm_normal",
    speed_range_rad_s=(0.5, 4.5),
    max_cmd_speed_rad_s=4.5,  # Above OMEGA_CMD_MAX_SPEED, which stays the observation scale: 4.5 rad/s reads 1.125.
    allow_reverse=True,
    reverse_prob=0.5,
    hold_prob=0.05,
    resample_interval_steps=(100, 180),
    # Clean bridges finish in 15-60 steps; 125 steps (2.5 s) only catches stuck ones.
    # No negative stall or failure reward: with them, a drop beat a freeze, or a freeze beat any attempt. A spin that
    # does not start within 75 steps (1.5 s) ends the episode instead, so that a freeze cannot collect survival reward.
    cradle_bridge=CradleBridgeSpec(
        enabled=True, min_hold_steps=15, max_bridge_fail_steps=125, drift_penalty_weight=2.0,
        min_bridge_axis_angle_deg=30.0, spin_stall_penalty_weight=0.0, failure_penalty=0.0, max_spin_stall_steps=75,
    ),
)


def sample_omega_cmd(
    rng: np.random.Generator | None,
    count: int,
    spec: SpinCommandSpec = SpinCommandSpec(),
) -> np.ndarray:
    """Sample ``count`` 3D angular velocity commands ``(count, 3)`` float32 in ``R_Palm_Link`` frame."""
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    if count == 0:
        return np.empty((0, 3), dtype=np.float32)

    generator = rng if rng is not None else np.random.default_rng()
    if spec.preset == "palm_normal":
        axis = np.zeros((count, 3), dtype=np.float64)
        axis[:, 0] = 1.0
    elif spec.preset == "tilted_3d":
        max_tilt = math.radians(spec.max_tilt_deg)
        cos_theta = generator.uniform(math.cos(max_tilt), 1.0, size=count)
        sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta**2))
        phi = generator.uniform(-math.pi, math.pi, size=count)
        axis = np.stack((cos_theta, sin_theta * np.cos(phi), sin_theta * np.sin(phi)), axis=-1)
    else:
        raise ValueError(f"Unknown SpinCommandSpec preset {spec.preset!r}")

    if spec.allow_reverse and spec.reverse_prob > 0.0:
        flip = generator.random(count) < spec.reverse_prob
        axis[flip] = -axis[flip]

    lo, hi = spec.speed_range_rad_s
    speed = generator.uniform(lo, hi, size=count) if hi > lo else np.full(count, lo, dtype=np.float64)
    if spec.hold_prob > 0.0:
        hold = generator.random(count) < spec.hold_prob
        speed[hold] = 0.0

    omega_cmd = axis * speed[:, None]
    return omega_cmd.astype(np.float32)


def decompose_omega_cmd(
    omega_cmd_palm: np.ndarray,
    *,
    speed_eps: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(speed, unit_axis, is_spinning)`` for 3D commands ``(..., 3)``.

    For hold commands (``||omega_cmd|| <= speed_eps``), ``is_spinning`` is False and ``unit_axis``
    falls back cleanly to ``PALM_NORMAL = (1, 0, 0)`` so plane-alignment shaping keeps the pen flat.
    """
    omega = np.asarray(omega_cmd_palm, dtype=np.float64)
    speed = np.linalg.norm(omega, axis=-1)
    is_spinning = speed > speed_eps
    safe_speed = np.where(is_spinning, speed, 1.0)
    palm_normal = np.broadcast_to(np.asarray(hand.PALM_NORMAL, dtype=np.float64), omega.shape)
    unit_axis = np.where(is_spinning[..., None], omega / safe_speed[..., None], palm_normal)
    return speed, unit_axis, is_spinning


def _turns_axis(current: np.ndarray, target: np.ndarray, bridge: CradleBridgeSpec) -> np.ndarray:
    """Rows whose change between two spins turns the axis enough to need a bridge."""
    norms = np.linalg.norm(current, axis=1) * np.linalg.norm(target, axis=1)
    return (current * target).sum(axis=1) <= bridge.max_direct_axis_cos * np.maximum(norms, 1e-12)


def command_rows(env_ids):
    """Preserve the batch dimension for a single row and treat tuples as sequences of row IDs."""
    if env_ids is None:
        return slice(None)
    if isinstance(env_ids, (int, np.integer)):
        return [env_ids]
    if getattr(env_ids, "ndim", None) == 0:
        return env_ids.reshape(1)
    return list(env_ids) if isinstance(env_ids, tuple) else env_ids


class SpinCommandTracker:
    """Per-environment 3D spin command holder with mid-episode resampling schedule.

    Update via :meth:`reset` and :meth:`step` once per control step (never inside obs assembly).
    """

    def __init__(self, num_envs: int, spec: SpinCommandSpec = SpinCommandSpec()):
        if num_envs < 1:
            raise ValueError(f"num_envs must be positive, got {num_envs}")
        self.num_envs = int(num_envs)
        self.spec = spec
        self.omega_cmd_palm = np.zeros((self.num_envs, 3), dtype=np.float32)
        self.steps_until_resample = np.zeros(self.num_envs, dtype=np.int32)
        self.resampled_this_step = np.zeros(self.num_envs, dtype=bool)
        self.bridging = np.zeros(self.num_envs, dtype=bool)
        self.pending_omega_cmd_palm = np.zeros_like(self.omega_cmd_palm)
        self.cradle_streak = np.zeros(self.num_envs, dtype=np.int32)
        self.bridge_steps = np.zeros(self.num_envs, dtype=np.int32)
        self.bridges_completed = np.zeros(self.num_envs, dtype=np.int32)
        self.spin_stall_steps = np.zeros(self.num_envs, dtype=np.int32)
        self.stall_cmd_palm = np.zeros_like(self.omega_cmd_palm)  # The command that ``spin_stall_steps`` counts under.

    def _draw_intervals(self, rng: np.random.Generator, count: int) -> np.ndarray:
        if self.spec.resample_interval_steps is None:
            return np.full(count, -1, dtype=np.int32)
        lo, hi = self.spec.resample_interval_steps
        return rng.integers(lo, hi + 1, size=count, dtype=np.int32)

    def reset(
        self,
        rng: np.random.Generator,
        env_ids: np.ndarray | Sequence[int] | slice | None = None,
        *,
        initial_cmd: np.ndarray | None = None,
    ) -> np.ndarray:
        """Reset commands and resampling countdowns for selected environments."""
        if env_ids is None:
            idx: slice | np.ndarray = slice(None)
            count = self.num_envs
        elif isinstance(env_ids, slice):
            idx = env_ids
            count = len(range(*env_ids.indices(self.num_envs)))
        else:
            idx = np.asarray(env_ids, dtype=np.int64)
            if idx.size == 0:
                return self.omega_cmd_palm.copy()
            count = int(idx.size)

        if initial_cmd is None:
            cmds = sample_omega_cmd(rng, count, self.spec)
        else:
            arr = np.asarray(initial_cmd, dtype=np.float32)
            if arr.ndim == 1:
                if arr.shape != (3,):
                    raise ValueError(f"initial_cmd has shape {arr.shape}, expected (3,)")
                cmds = np.broadcast_to(arr[None, :], (count, 3)).copy()
            elif arr.shape == (count, 3):
                cmds = arr.copy()
            else:
                raise ValueError(f"initial_cmd has shape {arr.shape}, expected ({count}, 3)")

        self.omega_cmd_palm[idx] = cmds
        self.steps_until_resample[idx] = self._draw_intervals(rng, count)
        self.resampled_this_step[idx] = False
        self._clear_bridge(idx)
        self.bridges_completed[idx] = 0
        self.spin_stall_steps[idx] = 0
        self.stall_cmd_palm[idx] = 0
        return self.omega_cmd_palm.copy()

    @property
    def spin_stuck(self) -> np.ndarray:
        """Rows whose spin command went unfollowed for ``max_spin_stall_steps`` consecutive steps."""
        limit = self.spec.cradle_bridge.max_spin_stall_steps
        if limit is None:
            return np.zeros(self.num_envs, dtype=bool)
        return self.spin_stall_steps >= limit

    def update_spin_stall(self, omega_vec: np.ndarray, *, suppressed: np.ndarray | None = None) -> np.ndarray:
        """Count one simulated step and return ``spin_stuck``.

        Call once per control step, before :meth:`step` chooses the command of the next one. ``omega_vec`` ``(N, 3)`` is
        the rotation vector that the reward tracks. ``suppressed`` rows (a vanished pen) start the count again. A change
        of command starts it again too. It is read from the command itself, not from ``resampled_this_step``, which
        stays set while a caller with a fixed command does not step the schedule.
        """
        bridge = self.spec.cradle_bridge
        command = self.omega_cmd_palm.astype(np.float64)
        speed = np.linalg.norm(command, axis=1)
        counting = (speed > SPIN_CMD_EPS_RAD_S) & ~self.bridging
        if suppressed is not None:
            counting &= ~np.asarray(suppressed, dtype=bool)
        along = (np.asarray(omega_vec, dtype=np.float64) * command).sum(axis=1) / np.maximum(speed, SPIN_CMD_EPS_RAD_S)
        threshold = np.maximum(bridge.spin_stall_min_frac * speed, bridge.spin_stall_min_rad_s)
        changed = (self.omega_cmd_palm != self.stall_cmd_palm).any(axis=1)
        slow = counting & ~(along >= threshold)  # A rate that is not finite does not follow.
        self.spin_stall_steps[:] = np.where(slow, np.where(changed, 0, self.spin_stall_steps) + 1, 0)
        self.stall_cmd_palm[:] = self.omega_cmd_palm
        return self.spin_stuck

    @property
    def bridge_stuck(self) -> np.ndarray:
        """Rows that have bridged for ``max_bridge_fail_steps`` without a release. False once the bridge ends."""
        limit = self.spec.cradle_bridge.max_bridge_fail_steps
        if limit is None:
            return np.zeros(self.num_envs, dtype=bool)
        return self.bridging & (self.bridge_steps >= limit)

    def _clear_bridge(self, rows) -> None:
        self.bridging[rows] = False
        self.pending_omega_cmd_palm[rows] = 0
        self.cradle_streak[rows] = 0
        self.bridge_steps[rows] = 0

    def request_command(self, omega_cmd, env_ids=None, *, via_cradle: bool = True) -> None:
        """Retarget an ongoing hold without bypassing it or restarting its stable streak."""
        rows = command_rows(env_ids)
        current = self.omega_cmd_palm[rows]
        target = np.broadcast_to(check_omega_cmd(omega_cmd, len(current)), current.shape)
        wait = np.zeros(len(current), dtype=bool)
        if via_cradle and self.spec.cradle_bridge.enabled:
            spinning = np.linalg.norm(current, axis=1) > 0.1
            to_hold = np.linalg.norm(target, axis=1) <= 0.1
            changed = (current != target).any(axis=1) & (to_hold | _turns_axis(current, target, self.spec.cradle_bridge))
            wait = self.bridging[rows] | (spinning & changed)
        self.bridging[rows] = wait
        self.pending_omega_cmd_palm[rows] = np.where(wait[:, None], target, 0.0)
        self.omega_cmd_palm[rows] = np.where(wait[:, None], 0.0, target)
        self.cradle_streak[rows] *= wait
        self.bridge_steps[rows] *= wait

    def step(
        self,
        rng: np.random.Generator,
        *,
        suppress_mask: np.ndarray | None = None,
        is_cradled: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Advance resampling timers by one control step and return ``(omega_cmd_palm, resampled)``."""
        self.resampled_this_step[:] = False
        bridge = self.spec.cradle_bridge
        if self.spec.resample_interval_steps is None and not bridge.enabled:
            return self.omega_cmd_palm.copy(), self.resampled_this_step.copy()

        suppressed = (
            np.zeros(self.num_envs, dtype=bool)
            if suppress_mask is None
            else np.asarray(suppress_mask, dtype=bool)
        )
        active = ~suppressed
        if bridge.enabled:
            # A release starts a full new interval. Never count this frame against it.
            waiting = active & self.bridging
            active = active & ~self.bridging
            self.omega_cmd_palm[self.bridging] = 0
            self.bridge_steps[waiting] += 1
            stable = waiting & (False if is_cradled is None else np.asarray(is_cradled, dtype=bool))
            self.cradle_streak[:] = np.where(stable, self.cradle_streak + 1, 0)
            release = waiting & (self.cradle_streak >= bridge.min_hold_steps)
            if bridge.max_bridge_steps is not None:
                release |= waiting & (self.bridge_steps >= bridge.max_bridge_steps)
            if release.any():
                self.omega_cmd_palm[release] = self.pending_omega_cmd_palm[release]
                self._clear_bridge(release)
                self.bridges_completed[release] += 1
                self.steps_until_resample[release] = self._draw_intervals(rng, int(release.sum()))
                self.resampled_this_step[release] = True
            if self.spec.resample_interval_steps is None:
                return self.omega_cmd_palm.copy(), self.resampled_this_step.copy()
        self.steps_until_resample[active] -= 1
        due = active & (self.steps_until_resample <= 0)
        n_due = int(due.sum())
        if n_due > 0:
            target = sample_omega_cmd(rng, n_due, self.spec)
            if bridge.enabled:
                current = self.omega_cmd_palm[due]
                spinning = np.linalg.norm(current, axis=1) > 0.1
                wait = spinning & (np.linalg.norm(target, axis=1) > 0.1) & _turns_axis(current, target, bridge)
                self.bridging[due] = wait
                self.pending_omega_cmd_palm[due] = np.where(wait[:, None], target, 0.0)
                target = np.where(wait[:, None], 0.0, target)
            self.omega_cmd_palm[due] = target
            direct = due & ~self.bridging
            self.steps_until_resample[direct] = self._draw_intervals(rng, int(direct.sum()))
            self.resampled_this_step[due] = True
        return self.omega_cmd_palm.copy(), self.resampled_this_step.copy()


# --- Frame-stacked proprioception history ---------------------------------------------------------
def check_omega_cmd(omega_cmd: Sequence[float] | np.ndarray, rows: int = 1) -> np.ndarray:
    """``omega_cmd`` as float32 of shape ``(3,)``, or ``(rows, 3)`` for one command per row. Raises if it is neither."""
    omega = np.asarray(omega_cmd, dtype=np.float32)
    if omega.shape not in ((3,), (rows, 3)) or not np.isfinite(omega).all():
        raise ValueError(f"omega_cmd must contain 3 finite numbers, or {rows} rows of them, got {omega_cmd}")
    return omega


class TorchCommandLocks:
    """Commands that a user has set for some rows of a vectorized backend, on top of its sampled schedule.

    ``commands`` is the ``TorchSpinCommands`` of the backend. ``reset`` and ``step`` replace the methods of the same
    name: a locked row keeps its command through resampling and through new episodes. ``fixed`` is the command that
    the backend fixes for all rows, or None. The lock of a single row wins over it.
    """

    def __init__(self, commands):
        self.commands = commands
        self.omega = commands.omega.new_zeros(commands.omega.shape)
        self.locked = self.omega.new_zeros(len(self.omega), dtype=bool)
        self.state = (self.locked, self.omega)

    def set(self, omega_cmd, env_ids=None, *, lock: bool = True) -> tuple[float, ...] | None:
        """Request a command, optionally retaining the target across resets."""
        return self.request(omega_cmd, env_ids, lock=lock)

    def request(self, omega_cmd, env_ids=None, *, via_cradle: bool = True, lock: bool = False) -> tuple[float, ...] | None:
        """Lock the requested target, never the temporary zero command of a bridge."""
        target = self.commands.request_command(omega_cmd, env_ids, via_cradle=via_cradle)
        if not lock:
            return None
        if env_ids is None and target.ndim == 1:
            self.release()
            return tuple(target.tolist())
        rows = command_rows(env_ids)
        self.omega[rows], self.locked[rows] = target, True
        return None

    def release(self, env_ids=None) -> None:
        """Return rows to the schedule, which goes on from their current command."""
        self.locked[command_rows(env_ids)] = False

    def reset(self, env_ids, fixed=None) -> None:
        self.commands.reset(env_ids, fixed)
        omega = self.commands.omega
        omega[env_ids] = self.omega[env_ids].where(self.locked[env_ids, None], omega[env_ids])

    def step(self, active, is_cradled=None, *, fixed=None) -> None:
        # Locks suppress the automatic schedule, but a pending request still needs verification.
        if fixed is None:
            active = active & (~self.locked | self.commands.bridging)
        elif self.commands.spec.cradle_bridge.enabled:
            active = active & self.commands.bridging
        else:
            return
        self.commands.step(active, is_cradled=is_cradled)


@dataclass(frozen=True)
class BlindHistorySpec:
    """Layout of the blind actor's multi-scale dilated proprioception ring buffer."""

    history_len: int = BLIND_DEFAULT_HISTORY_LEN
    tap_indices: tuple[int, ...] | None = BLIND_DEFAULT_TAP_INDICES
    step_dim: int = BLIND_ACTOR_STEP_DIM
    current_dim: int = BLIND_ACTOR_CURRENT_DIM

    def __post_init__(self) -> None:
        if self.history_len < 1:
            raise ValueError(f"history_len must be >= 1, got {self.history_len}")
        if self.step_dim < 1:
            raise ValueError(f"step_dim must be >= 1, got {self.step_dim}")
        if self.current_dim < 0:
            raise ValueError(f"current_dim must be >= 0, got {self.current_dim}")
        if self.tap_indices is None or (
            self.history_len != BLIND_DEFAULT_HISTORY_LEN and self.tap_indices == BLIND_DEFAULT_TAP_INDICES
        ):
            resolved = tuple(range(self.history_len))
        else:
            resolved = tuple(int(i) for i in self.tap_indices)
        if not resolved:
            raise ValueError("tap_indices must contain at least one index")
        if any(i < 0 or i >= self.history_len for i in resolved):
            raise ValueError(f"tap_indices {resolved} out of range for history_len={self.history_len}")
        object.__setattr__(self, "tap_indices", resolved)

    @property
    def num_taps(self) -> int:
        assert self.tap_indices is not None
        return len(self.tap_indices)

    @property
    def flat_dim(self) -> int:
        """Flattened dilated history dimension ``num_taps * step_dim`` (720 for default 12 taps)."""
        return self.num_taps * self.step_dim

    @property
    def actor_obs_dim(self) -> int:
        """Total assembled blind actor dimension ``num_taps * step_dim + current_dim`` (801 default)."""
        return self.flat_dim + self.current_dim

    def window_s(self, control_dt: float = 0.02) -> float:
        return self.history_len * control_dt


class ProprioHistoryBuffer:
    """NumPy proprioception history buffer ordered oldest-to-newest along axis 1.

    Invariants:
        - Call :meth:`reset` on episode resets (fills all ``H`` slots with ``initial_frame``).
        - Call :meth:`push` ONCE per simulator step after physics advances.
        - :meth:`read`, :meth:`read_taps` and :meth:`read_flat` are strictly stateless and idempotent.
    """

    def __init__(self, num_envs: int, spec: BlindHistorySpec = BlindHistorySpec()):
        if num_envs < 1:
            raise ValueError(f"num_envs must be positive, got {num_envs}")
        self.num_envs = int(num_envs)
        self.spec = spec
        self._buf = np.zeros((self.num_envs, spec.history_len, spec.step_dim), dtype=np.float32)
        self._tap_indices = np.asarray(spec.tap_indices, dtype=np.int64)

    @property
    def history_len(self) -> int:
        return self.spec.history_len

    @property
    def tap_indices(self) -> tuple[int, ...]:
        assert self.spec.tap_indices is not None
        return self.spec.tap_indices

    @property
    def num_taps(self) -> int:
        return self.spec.num_taps

    @property
    def step_dim(self) -> int:
        return self.spec.step_dim

    @property
    def flat_dim(self) -> int:
        return self.spec.flat_dim

    def reset(
        self,
        env_ids: np.ndarray | Sequence[int] | slice | None = None,
        initial_frame: np.ndarray | None = None,
    ) -> None:
        """Reset selected environments by tiling ``initial_frame`` across all ``H`` history slots."""
        if env_ids is None:
            idx: slice | np.ndarray = slice(None)
            count = self.num_envs
        elif isinstance(env_ids, slice):
            idx = env_ids
            count = len(range(*env_ids.indices(self.num_envs)))
        else:
            idx = np.asarray(env_ids, dtype=np.int64)
            if idx.size == 0:
                return
            count = int(idx.size)

        if initial_frame is None:
            self._buf[idx] = 0.0
            return

        frame = np.asarray(initial_frame, dtype=np.float32)
        if frame.ndim == 1:
            if frame.shape != (self.step_dim,):
                raise ValueError(f"initial_frame has shape {frame.shape}, expected ({self.step_dim},)")
            frame = np.broadcast_to(frame[None, :], (count, self.step_dim))
        elif frame.shape != (count, self.step_dim):
            raise ValueError(f"initial_frame has shape {frame.shape}, expected ({count}, {self.step_dim})")
        self._buf[idx] = frame[:, None, :]

    def push(
        self,
        frame: np.ndarray,
        env_ids: np.ndarray | Sequence[int] | None = None,
    ) -> None:
        """Shift history by one step and write ``frame`` as the newest entry."""
        arr = np.asarray(frame, dtype=np.float32)
        if env_ids is None:
            if arr.shape != (self.num_envs, self.step_dim):
                raise ValueError(f"frame has shape {arr.shape}, expected ({self.num_envs}, {self.step_dim})")
            if self.history_len > 1:
                self._buf[:, :-1, :] = self._buf[:, 1:, :]
            self._buf[:, -1, :] = arr
            return

        idx = np.asarray(env_ids, dtype=np.int64)
        if idx.size == 0:
            return
        if arr.shape != (idx.size, self.step_dim):
            raise ValueError(f"frame has shape {arr.shape}, expected ({idx.size}, {self.step_dim})")
        if self.history_len > 1:
            self._buf[idx, :-1, :] = self._buf[idx, 1:, :]
        self._buf[idx, -1, :] = arr

    def read(self) -> np.ndarray:
        """Stateless copy of the full ring buffer with shape ``(N, history_len, step_dim)`` float32."""
        return self._buf.copy()

    def read_taps(self) -> np.ndarray:
        """Stateless copy of the selected temporal taps ``(N, num_taps, step_dim)`` float32."""
        return self._buf[:, self._tap_indices, :].copy()

    def read_flat(self) -> np.ndarray:
        """Stateless flat dilated history ``(N, num_taps * step_dim)`` float32 (oldest-to-newest)."""
        return self._buf[:, self._tap_indices, :].reshape(self.num_envs, self.flat_dim).copy()

    def read_flat_torch(self, device: str | object | None = None):
        """Return :meth:`read_flat` as a ``torch.Tensor`` (lazy-imports ``torch``)."""
        import torch

        tensor = torch.from_numpy(self.read_flat())
        return tensor.to(device=device) if device is not None else tensor

    def clone(self) -> ProprioHistoryBuffer:
        copy = ProprioHistoryBuffer(self.num_envs, self.spec)
        copy._buf[:] = self._buf
        return copy


class TorchProprioHistoryBuffer:
    """Optional PyTorch mirror of :class:`ProprioHistoryBuffer` for GPU-resident backends.

    Lazy-imports ``torch`` on instantiation so ``blind_spec`` stays pure NumPy when Torch is absent.
    Maintains the exact same update-once-per-step / stateless-read contract.
    """

    def __init__(self, num_envs: int, spec: BlindHistorySpec = BlindHistorySpec(), device: str | object = "cpu"):
        import torch

        if num_envs < 1:
            raise ValueError(f"num_envs must be positive, got {num_envs}")
        self._torch = torch
        self.num_envs = int(num_envs)
        self.spec = spec
        self.device = torch.device(device)
        self._buf = torch.zeros((self.num_envs, spec.history_len, spec.step_dim), dtype=torch.float32, device=self.device)
        self._tap_indices = torch.tensor(spec.tap_indices, dtype=torch.long, device=self.device)

    @property
    def history_len(self) -> int:
        return self.spec.history_len

    @property
    def tap_indices(self) -> tuple[int, ...]:
        assert self.spec.tap_indices is not None
        return self.spec.tap_indices

    @property
    def num_taps(self) -> int:
        return self.spec.num_taps

    @property
    def step_dim(self) -> int:
        return self.spec.step_dim

    @property
    def flat_dim(self) -> int:
        return self.spec.flat_dim

    def reset(self, env_ids=None, initial_frame=None) -> None:
        torch = self._torch
        if env_ids is None:
            if initial_frame is None:
                self._buf.zero_()
                return
            frame = torch.as_tensor(initial_frame, dtype=torch.float32, device=self.device)
            if frame.ndim == 1:
                if frame.shape != (self.step_dim,):
                    raise ValueError(f"initial_frame has shape {tuple(frame.shape)}, expected ({self.step_dim},)")
                frame = frame.unsqueeze(0).expand(self.num_envs, self.step_dim)
            elif frame.shape != (self.num_envs, self.step_dim):
                raise ValueError(
                    f"initial_frame has shape {tuple(frame.shape)}, expected ({self.num_envs}, {self.step_dim})"
                )
            self._buf.copy_(frame.unsqueeze(1).expand(-1, self.history_len, -1))
            return

        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if ids.numel() == 0:
            return
        if initial_frame is None:
            self._buf[ids] = 0.0
            return
        frame = torch.as_tensor(initial_frame, dtype=torch.float32, device=self.device)
        if frame.ndim == 1:
            if frame.shape != (self.step_dim,):
                raise ValueError(f"initial_frame has shape {tuple(frame.shape)}, expected ({self.step_dim},)")
            frame = frame.unsqueeze(0).expand(ids.numel(), self.step_dim)
        elif frame.shape != (ids.numel(), self.step_dim):
            raise ValueError(f"initial_frame has shape {tuple(frame.shape)}, expected ({ids.numel()}, {self.step_dim})")
        self._buf[ids] = frame.unsqueeze(1).expand(-1, self.history_len, -1)

    def push(self, frame, env_ids=None) -> None:
        torch = self._torch
        tensor = torch.as_tensor(frame, dtype=torch.float32, device=self.device)
        if env_ids is None:
            if tensor.shape != (self.num_envs, self.step_dim):
                raise ValueError(f"frame has shape {tuple(tensor.shape)}, expected ({self.num_envs}, {self.step_dim})")
            if self.history_len > 1:
                self._buf[:, :-1, :].copy_(self._buf[:, 1:, :].clone())
            self._buf[:, -1, :].copy_(tensor)
            return

        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if ids.numel() == 0:
            return
        if tensor.shape != (ids.numel(), self.step_dim):
            raise ValueError(f"frame has shape {tuple(tensor.shape)}, expected ({ids.numel()}, {self.step_dim})")
        if self.history_len > 1:
            shifted = self._buf[ids, 1:, :].clone()
            self._buf[ids, :-1, :] = shifted
        self._buf[ids, -1, :] = tensor

    def read(self):
        return self._buf.clone()

    def read_taps(self):
        return self._buf.index_select(1, self._tap_indices).clone()

    def read_flat(self):
        return self._buf.index_select(1, self._tap_indices).reshape(self.num_envs, self.flat_dim).clone()


# --- Vanish / Reappear training augmentation ------------------------------------------------------
@dataclass(frozen=True)
class VanishReappearSpec:
    """Formalizes the 'object vanishes from hand and reappears nearby' blind-dexterity augmentation.

    During a vanish event, the pen is teleported out of reach for ``vanish_duration_steps`` while
    the blind hand feels sudden zero contact force/torque, then reappears nearby with randomized
    position, yaw/tilt orientation and small initial velocity. Drop and workspace terminations are
    suppressed during the vanish window and for ``reappear_grace_steps`` after reappearance.
    """

    enabled: bool = True
    prob_per_step: float = 0.004  # ~1 event every 5 s at 50 Hz
    min_steps_before_first: int = 25  # 0.5 s initial contact before first vanish
    cooldown_steps: int = 50  # 1.0 s minimum between vanish events
    vanish_duration_steps: tuple[int, int] = (3, 12)  # inclusive [min, max] control steps (60-240 ms)
    reappear_grace_steps: int = 15  # 0.30 s post-reappear termination grace window
    vanish_park_pos_palm: tuple[float, float, float] = (0.0, 0.0, -5.0)
    reappear_pos_center_palm: tuple[float, float, float] = hand.READY_PEN_POS_PALM
    reappear_pos_jitter_m: tuple[float, float, float] = (0.012, 0.018, 0.018)
    reappear_yaw_range_rad: tuple[float, float] = (-math.pi, math.pi)
    reappear_tilt_max_rad: float = math.radians(20.0)
    reappear_lin_vel_max_m_s: float = 0.08
    reappear_ang_vel_max_rad_s: float = 1.5

    def __post_init__(self) -> None:
        if not 0.0 <= self.prob_per_step <= 1.0:
            raise ValueError(f"prob_per_step must be in [0, 1], got {self.prob_per_step}")
        if self.min_steps_before_first < 0 or self.cooldown_steps < 0 or self.reappear_grace_steps < 0:
            raise ValueError("min_steps_before_first, cooldown_steps and reappear_grace_steps must be >= 0")
        lo, hi = self.vanish_duration_steps
        if lo < 1 or hi < lo:
            raise ValueError(f"vanish_duration_steps must satisfy 1 <= lo <= hi, got {self.vanish_duration_steps}")
        if any(v < 0.0 for v in self.reappear_pos_jitter_m):
            raise ValueError("reappear_pos_jitter_m entries must be non-negative")
        yaw_lo, yaw_hi = self.reappear_yaw_range_rad
        if yaw_lo > yaw_hi:
            raise ValueError(f"reappear_yaw_range_rad must satisfy lo <= hi, got {self.reappear_yaw_range_rad}")
        if not 0.0 <= self.reappear_tilt_max_rad <= 0.5 * math.pi:
            raise ValueError(f"reappear_tilt_max_rad must be in [0, pi/2], got {self.reappear_tilt_max_rad}")
        if self.reappear_lin_vel_max_m_s < 0.0 or self.reappear_ang_vel_max_rad_s < 0.0:
            raise ValueError("reappear velocity bounds must be non-negative")


@dataclass(frozen=True)
class ReappearPose:
    """Sampled pen reappearance state in the ``R_Palm_Link`` frame."""

    pen_pos_palm: np.ndarray  # (K, 3) float32
    pen_quat_palm: np.ndarray  # (K, 4) float32, unit wxyz
    pen_axis_palm: np.ndarray  # (K, 3) float32, unit shaft direction
    pen_lin_vel_palm: np.ndarray  # (K, 3) float32
    pen_ang_vel_palm: np.ndarray  # (K, 3) float32


def sample_reappear_pose_palm(
    rng: np.random.Generator,
    count: int,
    spec: VanishReappearSpec = VanishReappearSpec(),
) -> ReappearPose:
    """Sample ``count`` randomized pen poses and velocities around the ready grasp in palm frame."""
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    if count == 0:
        return ReappearPose(
            pen_pos_palm=np.empty((0, 3), dtype=np.float32),
            pen_quat_palm=np.empty((0, 4), dtype=np.float32),
            pen_axis_palm=np.empty((0, 3), dtype=np.float32),
            pen_lin_vel_palm=np.empty((0, 3), dtype=np.float32),
            pen_ang_vel_palm=np.empty((0, 3), dtype=np.float32),
        )

    center = np.asarray(spec.reappear_pos_center_palm, dtype=np.float64)
    jitter = np.asarray(spec.reappear_pos_jitter_m, dtype=np.float64)
    pos = center[None, :] + rng.uniform(-jitter, jitter, size=(count, 3))

    # Yaw around palm normal (+X), followed by bounded tilt out of the Y-Z palm plane.
    yaw = rng.uniform(spec.reappear_yaw_range_rad[0], spec.reappear_yaw_range_rad[1], size=count)
    yaw_rotvec = np.zeros((count, 3), dtype=np.float64)
    yaw_rotvec[:, 0] = yaw
    r_yaw = rotvec_to_matrix(yaw_rotvec)

    tilt_angle = rng.uniform(0.0, spec.reappear_tilt_max_rad, size=count)
    tilt_az = rng.uniform(-math.pi, math.pi, size=count)
    tilt_rotvec = np.stack(
        (np.zeros(count, dtype=np.float64), tilt_angle * np.cos(tilt_az), tilt_angle * np.sin(tilt_az)),
        axis=-1,
    )
    r_tilt = rotvec_to_matrix(tilt_rotvec)

    rot = r_tilt @ r_yaw @ _FLAT_PEN_BASE_ROT
    quat = normalize(matrix_to_quat(rot))
    axis = normalize(rot[..., :, 0])

    lin_vel = rng.uniform(-spec.reappear_lin_vel_max_m_s, spec.reappear_lin_vel_max_m_s, size=(count, 3))
    ang_vel = rng.uniform(-spec.reappear_ang_vel_max_rad_s, spec.reappear_ang_vel_max_rad_s, size=(count, 3))

    return ReappearPose(
        pen_pos_palm=pos.astype(np.float32),
        pen_quat_palm=quat.astype(np.float32),
        pen_axis_palm=axis.astype(np.float32),
        pen_lin_vel_palm=lin_vel.astype(np.float32),
        pen_ang_vel_palm=ang_vel.astype(np.float32),
    )


@dataclass(frozen=True)
class VanishStepResult:
    """Per-step transition flags and sampled reappear poses for environments that just reappeared."""

    vanished_this_step: np.ndarray  # (N,) bool
    reappeared_this_step: np.ndarray  # (N,) bool
    is_vanished: np.ndarray  # (N,) bool
    suppress_drop_termination: np.ndarray  # (N,) bool
    reappear_env_ids: np.ndarray  # (K,) int64
    reappear_poses: ReappearPose


class VanishReappearTracker:
    """Per-environment state machine for vanish/reappear events and termination grace windows.

    Update via :meth:`reset` and :meth:`step` once per control step (never inside obs compute).
    """

    def __init__(self, num_envs: int, spec: VanishReappearSpec = VanishReappearSpec()):
        if num_envs < 1:
            raise ValueError(f"num_envs must be positive, got {num_envs}")
        self.num_envs = int(num_envs)
        self.spec = spec
        self.is_vanished = np.zeros(self.num_envs, dtype=bool)
        self.steps_remaining = np.zeros(self.num_envs, dtype=np.int32)
        self.grace_remaining = np.zeros(self.num_envs, dtype=np.int32)
        self.cooldown_remaining = np.full(self.num_envs, spec.min_steps_before_first, dtype=np.int32)
        self.vanished_this_step = np.zeros(self.num_envs, dtype=bool)
        self.reappeared_this_step = np.zeros(self.num_envs, dtype=bool)

    @property
    def suppress_drop_termination(self) -> np.ndarray:
        """True while the pen is deliberately vanished or inside the post-reappear grace window."""
        return self.is_vanished | (self.grace_remaining > 0) | self.reappeared_this_step

    def reset(self, env_ids: np.ndarray | Sequence[int] | slice | None = None) -> None:
        if env_ids is None:
            idx: slice | np.ndarray = slice(None)
        elif isinstance(env_ids, slice):
            idx = env_ids
        else:
            idx = np.asarray(env_ids, dtype=np.int64)
            if idx.size == 0:
                return
        self.is_vanished[idx] = False
        self.steps_remaining[idx] = 0
        self.grace_remaining[idx] = 0
        self.cooldown_remaining[idx] = self.spec.min_steps_before_first
        self.vanished_this_step[idx] = False
        self.reappeared_this_step[idx] = False

    def step(
        self,
        rng: np.random.Generator,
        *,
        force_vanish_mask: np.ndarray | None = None,
    ) -> VanishStepResult:
        """Advance vanish/reappear timers by one control step."""
        self.vanished_this_step[:] = False
        self.reappeared_this_step[:] = False

        # Decrement active grace timers before handling any new reappearances on this step.
        self.grace_remaining = np.maximum(self.grace_remaining - 1, 0)

        was_vanished = self.is_vanished.copy()
        if np.any(was_vanished):
            self.steps_remaining[was_vanished] -= 1
            reappearing = was_vanished & (self.steps_remaining <= 0)
            if np.any(reappearing):
                self.is_vanished[reappearing] = False
                self.steps_remaining[reappearing] = 0
                self.reappeared_this_step[reappearing] = True
                self.grace_remaining[reappearing] = self.spec.reappear_grace_steps
                self.cooldown_remaining[reappearing] = self.spec.cooldown_steps

        not_vanished = ~was_vanished
        eligible = not_vanished & (self.cooldown_remaining <= 0)
        self.cooldown_remaining[not_vanished] = np.maximum(self.cooldown_remaining[not_vanished] - 1, 0)

        if force_vanish_mask is not None:
            trigger = not_vanished & np.asarray(force_vanish_mask, dtype=bool)
        elif self.spec.enabled and self.spec.prob_per_step > 0.0:
            trigger = eligible & (rng.random(self.num_envs) < self.spec.prob_per_step)
        else:
            trigger = np.zeros(self.num_envs, dtype=bool)

        n_trigger = int(trigger.sum())
        if n_trigger > 0:
            lo, hi = self.spec.vanish_duration_steps
            self.steps_remaining[trigger] = rng.integers(lo, hi + 1, size=n_trigger, dtype=np.int32)
            self.is_vanished[trigger] = True
            self.vanished_this_step[trigger] = True
            self.grace_remaining[trigger] = 0

        reappear_ids = np.flatnonzero(self.reappeared_this_step)
        poses = sample_reappear_pose_palm(rng, int(reappear_ids.size), self.spec)
        return VanishStepResult(
            vanished_this_step=self.vanished_this_step.copy(),
            reappeared_this_step=self.reappeared_this_step.copy(),
            is_vanished=self.is_vanished.copy(),
            suppress_drop_termination=self.suppress_drop_termination.copy(),
            reappear_env_ids=reappear_ids,
            reappear_poses=poses,
        )


# --- State & Observations -------------------------------------------------------------------------
@dataclass(frozen=True)
class BlindPenSpinState:
    """Simulator state of ``N`` environments for blind pen spinning, in ``R_Palm_Link`` frame."""

    joint_pos: np.ndarray  # (N, 15) true active joint angles (rad)
    joint_vel: np.ndarray  # (N, 15) true active joint velocities (rad/s)
    joint_target: np.ndarray  # (N, 15) commanded active joint targets (rad)
    passive_joint_pos: np.ndarray  # (N, 5) passive coupled joint angles (rad)
    fingertip_pos_palm: np.ndarray  # (N, 5, 3) fingertip positions in palm frame (m)
    fingertip_contact_force: np.ndarray  # (N, 5) fingertip-pen contact force magnitudes (N) or [0,1] flags
    pen_pos_palm: np.ndarray  # (N, 3) pen center in palm frame (m)
    pen_quat_palm: np.ndarray  # (N, 4) pen quaternion in palm frame (wxyz)
    pen_axis_palm: np.ndarray  # (N, 3) unit pen shaft direction in palm frame
    pen_lin_vel_palm: np.ndarray  # (N, 3) pen linear velocity in palm frame (m/s)
    pen_ang_vel_palm: np.ndarray  # (N, 3) pen angular velocity in palm frame (rad/s)
    actuator_torque: np.ndarray  # (N, 15) actuator torque (N m)
    action: np.ndarray  # (N, 15) latest normalized action (last_action)
    prev_action: np.ndarray  # (N, 15) previous normalized action
    prev_prev_action: np.ndarray  # (N, 15) action two steps ago
    self_collisions: np.ndarray  # (N,) count of self-colliding finger links
    omega_cmd_palm: np.ndarray | None = None  # (N, 3) 3D right-hand-rule angular velocity command (rad/s)
    target_spin_dir: np.ndarray | None = None  # Optional legacy (N,) scalar +1/-1; auto-derived if omitted
    spin_progress: np.ndarray | None = None  # (N,) optional cumulative revolutions / progress metric
    pen_omega_ema_palm: np.ndarray | None = None  # Optional (N, 3) EMA of differentiated pen-axis rotation vector (rad/s)
    disturbance_wrench_palm: np.ndarray | None = None  # Optional (N, 6) external disturbance force+torque in palm frame
    is_vanished: np.ndarray | None = None  # Optional (N,) bool flag for vanish/reappear augmentation state
    hand_link_contact_force: np.ndarray | None = None  # Optional (N, 16) full 16-link hand-pen contact force magnitudes (N)

    def __post_init__(self) -> None:
        count = len(self.joint_pos)
        if self.omega_cmd_palm is None:
            if self.target_spin_dir is None:
                raise ValueError("BlindPenSpinState requires omega_cmd_palm (N, 3) or legacy target_spin_dir (N,)")
            dirs = np.asarray(self.target_spin_dir, dtype=np.float64)
            if dirs.shape != (count,):
                raise ValueError(f"target_spin_dir has shape {dirs.shape}, expected ({count},)")
            cmd = np.zeros((count, 3), dtype=np.float64)
            cmd[:, 0] = dirs * DEFAULT_SPIN_CMD_SPEED
            object.__setattr__(self, "omega_cmd_palm", cmd)
            object.__setattr__(self, "target_spin_dir", dirs)
        else:
            cmd = np.asarray(self.omega_cmd_palm, dtype=np.float64)
            if cmd.shape != (count, 3):
                raise ValueError(f"omega_cmd_palm has shape {cmd.shape}, expected ({count}, 3)")
            object.__setattr__(self, "omega_cmd_palm", cmd)
            if self.target_spin_dir is None:
                object.__setattr__(self, "target_spin_dir", np.sign(cmd[:, 0]))
        if self.pen_omega_ema_palm is not None:
            ema = np.asarray(self.pen_omega_ema_palm, dtype=np.float64)
            if ema.shape != (count, 3):
                raise ValueError(f"pen_omega_ema_palm has shape {ema.shape}, expected ({count}, 3)")
            object.__setattr__(self, "pen_omega_ema_palm", ema)
        if self.disturbance_wrench_palm is not None:
            wrench = np.asarray(self.disturbance_wrench_palm, dtype=np.float64)
            if wrench.shape != (count, 6):
                raise ValueError(f"disturbance_wrench_palm has shape {wrench.shape}, expected ({count}, 6)")
            object.__setattr__(self, "disturbance_wrench_palm", wrench)
        if self.is_vanished is not None:
            van = np.asarray(self.is_vanished, dtype=bool)
            if van.shape != (count,):
                raise ValueError(f"is_vanished has shape {van.shape}, expected ({count},)")
            object.__setattr__(self, "is_vanished", van)
        if self.hand_link_contact_force is not None:
            link_force = np.asarray(self.hand_link_contact_force, dtype=np.float64)
            if link_force.shape != (count, hand.NUM_HAND_CONTACT_LINKS):
                raise ValueError(
                    f"hand_link_contact_force has shape {link_force.shape}, expected ({count}, {hand.NUM_HAND_CONTACT_LINKS})"
                )
            object.__setattr__(self, "hand_link_contact_force", link_force)


def compute_axis_rotation_vector(
    prev_axis: np.ndarray | Sequence[float],
    cur_axis: np.ndarray | Sequence[float],
    dt: float,
) -> np.ndarray:
    """Differentiated 3D pen-axis rotation vector ``(angle / dt) * (a_prev x a_cur) / ||a_prev x a_cur||``.

    Measures pure transverse axis angular velocity from consecutive unit shaft directions over
    control interval ``dt`` (s). Bounded cleanly by ``pi / dt`` and completely immune to axial
    drill/roll and simulator contact-solver ``qvel`` explosions.
    """
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    prev = np.asarray(prev_axis, dtype=np.float64)
    cur = np.asarray(cur_axis, dtype=np.float64)
    prev_norm = np.linalg.norm(prev, axis=-1, keepdims=True)
    cur_norm = np.linalg.norm(cur, axis=-1, keepdims=True)
    a_prev = np.where(prev_norm > 1e-8, prev / np.maximum(prev_norm, 1e-8), 0.0)
    a_cur = np.where(cur_norm > 1e-8, cur / np.maximum(cur_norm, 1e-8), 0.0)
    cross = np.cross(a_prev, a_cur)
    cross_norm = np.linalg.norm(cross, axis=-1, keepdims=True)
    dot = np.clip(np.sum(a_prev * a_cur, axis=-1, keepdims=True), -1.0, 1.0)
    angle = np.arctan2(cross_norm, dot)
    unit_axis = np.where(cross_norm >= 1e-8, cross / np.maximum(cross_norm, 1e-8), 0.0)
    return (angle / dt) * unit_axis


def _resolve_omega_vec(state: BlindPenSpinState, axis_unit: np.ndarray | None = None) -> np.ndarray:
    """Return EMA differentiated axis rotation vector when present, else instantaneous transverse omega."""
    if state.pen_omega_ema_palm is not None:
        return np.asarray(state.pen_omega_ema_palm, dtype=np.float64)
    axis = normalize(np.asarray(state.pen_axis_palm, dtype=np.float64)) if axis_unit is None else axis_unit
    return compute_transverse_ang_vel(state.pen_ang_vel_palm, axis)


def is_blind_hold_stable(
    joint_vel: np.ndarray,
    motor_torque_norm: np.ndarray,
    spec: CradleBridgeSpec,
    *,
    joint_pos_rel: np.ndarray | None = None,
    joint_tracking_err: np.ndarray | None = None,
) -> np.ndarray:
    """100% blind proprioception-only cradle hold predicate over unscaled active joint readings ``(N, 15)``.

    A hand counts as stably holding the pen iff:
      1. All supplied proprioception channels are finite;
      2. Active joint velocity norm is quiescent: ``||joint_vel||_2 <= spec.max_joint_vel_l2``; and
      3. Either the hand is genuinely stationary (``||joint_vel||_2 <= spec.static_joint_vel_l2``, preserving
         passive palm-supported cradles with low tendon preload) or actively carrying sustained grasp load
         (``||motor_torque_norm||_2 >= spec.min_hold_torque_l2``, rejecting empty-hand policy hunting).
    """
    q_vel = np.asarray(joint_vel, dtype=np.float64)
    tau_norm = np.asarray(motor_torque_norm, dtype=np.float64)
    if q_vel.ndim != 2 or q_vel.shape[1] != hand.NUM_ACTIVE:
        raise ValueError(f"joint_vel has shape {q_vel.shape}, expected (N, {hand.NUM_ACTIVE})")
    if tau_norm.shape != q_vel.shape:
        raise ValueError(f"motor_torque_norm has shape {tau_norm.shape}, expected {q_vel.shape}")
    finite = np.isfinite(q_vel).all(axis=1) & np.isfinite(tau_norm).all(axis=1)
    for name, extra in (("joint_pos_rel", joint_pos_rel), ("joint_tracking_err", joint_tracking_err)):
        if extra is not None:
            arr = np.asarray(extra, dtype=np.float64)
            if arr.shape != q_vel.shape:
                raise ValueError(f"{name} has shape {arr.shape}, expected {q_vel.shape}")
            finite &= np.isfinite(arr).all(axis=1)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        vel_l2 = np.linalg.norm(q_vel, axis=1)
        tau_l2 = np.linalg.norm(tau_norm, axis=1)
        finite &= np.isfinite(vel_l2) & np.isfinite(tau_l2)
        quiescent = vel_l2 <= spec.max_joint_vel_l2
        supported = (tau_l2 >= spec.min_hold_torque_l2) | (vel_l2 <= spec.static_joint_vel_l2)
        return (finite & quiescent & supported).astype(bool)


def is_blind_hold_stable_from_frame(frame: np.ndarray, spec: CradleBridgeSpec) -> np.ndarray:
    """Evaluate :func:`is_blind_hold_stable` directly on the scaled 60D blind actor proprioception frame ``(N, 60)``."""
    arr = np.asarray(frame, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != BLIND_ACTOR_STEP_DIM:
        raise ValueError(f"frame has shape {arr.shape}, expected (N, {BLIND_ACTOR_STEP_DIM})")
    pos_sl, pos_scale = BLIND_ACTOR_STEP_LAYOUT["joint_pos_rel"]
    err_sl, err_scale = BLIND_ACTOR_STEP_LAYOUT["joint_tracking_err"]
    vel_sl, vel_scale = BLIND_ACTOR_STEP_LAYOUT["joint_vel"]
    tau_sl, tau_scale = BLIND_ACTOR_STEP_LAYOUT["motor_torque_norm"]
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return is_blind_hold_stable(
            arr[:, vel_sl] / vel_scale,
            arr[:, tau_sl] / tau_scale,
            spec,
            joint_pos_rel=arr[:, pos_sl] / pos_scale,
            joint_tracking_err=arr[:, err_sl] / err_scale,
        )


def is_pen_cradled(
    state: BlindPenSpinState,
    spec: CradleBridgeSpec,
    *,
    frame: np.ndarray | None = None,
) -> np.ndarray:
    """100% blind proprioception-only Hold gate. Reads zero simulator pen state, contact forces, or vanish flags.

    When ``frame`` (shape ``(N, 60)``) is supplied, evaluates directly on the exact noisy/biased sensor frame
    observed by the blind actor. Otherwise extracts only active joint proprioception from ``state``.
    """
    if frame is not None:
        if len(frame) != len(state.joint_pos):
            raise ValueError(f"frame has {len(frame)} rows, expected {len(state.joint_pos)}")
        return is_blind_hold_stable_from_frame(frame, spec)
    q = np.asarray(state.joint_pos, dtype=np.float64)
    q_target = np.asarray(state.joint_target, dtype=np.float64)
    q_vel = np.asarray(state.joint_vel, dtype=np.float64)
    tau_norm = np.asarray(state.actuator_torque, dtype=np.float64) / hand.EFFORT_LIMIT
    return is_blind_hold_stable(
        q_vel,
        tau_norm,
        spec,
        joint_pos_rel=q - hand.DEFAULT_JOINT_POS,
        joint_tracking_err=q_target - q,
    )


def compute_transverse_ang_vel(pen_ang_vel_palm: np.ndarray, pen_axis_palm: np.ndarray) -> np.ndarray:
    """3D transverse angular velocity ``omega_perp = omega - (omega . a_hat) * a_hat`` (rad/s).

    Identical to ``a_hat x a_hat_dot``: strips axial drill/roll along the pen shaft so axial
    twirling yields ``0`` for ANY 3D spin command axis, while flat spinning perpendicular to the
    rotation axis preserves the full angular velocity vector.
    """
    omega = np.asarray(pen_ang_vel_palm, dtype=np.float64)
    axis = normalize(np.asarray(pen_axis_palm, dtype=np.float64))
    axial = np.sum(omega * axis, axis=-1, keepdims=True)
    return omega - axial * axis


def compute_transverse_spin_rate(
    pen_ang_vel_palm: np.ndarray,
    pen_axis_palm: np.ndarray,
    axis_palm: np.ndarray | Sequence[float] | None = None,
) -> np.ndarray:
    """Scalar transverse spin rate (rad/s) projected onto ``axis_palm`` (default palm normal ``+X``)."""
    omega_perp = compute_transverse_ang_vel(pen_ang_vel_palm, pen_axis_palm)
    if axis_palm is None:
        return omega_perp[..., 0]
    axis = np.asarray(axis_palm, dtype=np.float64)
    norm = np.linalg.norm(axis, axis=-1, keepdims=True)
    safe_axis = np.where(norm > 1e-8, axis / np.maximum(norm, 1e-8), 0.0)
    return np.sum(omega_perp * safe_axis, axis=-1)


def _resolve_is_vanished(state: BlindPenSpinState, is_vanished: np.ndarray | None = None) -> np.ndarray:
    count = len(state.joint_pos)
    if is_vanished is not None:
        arr = np.asarray(is_vanished, dtype=bool)
        if arr.shape != (count,):
            raise ValueError(f"is_vanished has shape {arr.shape}, expected ({count},)")
        return arr
    if state.is_vanished is not None:
        return np.asarray(state.is_vanished, dtype=bool)
    return np.zeros(count, dtype=bool)


def _resolve_hand_link_contact_force(state: BlindPenSpinState) -> np.ndarray:
    """Return ``(N, 16)`` full hand-link contact forces, lifting distal forces when 16-link data is absent."""
    if state.hand_link_contact_force is not None:
        return np.asarray(state.hand_link_contact_force, dtype=np.float64)
    count = len(state.joint_pos)
    out = np.zeros((count, hand.NUM_HAND_CONTACT_LINKS), dtype=np.float64)
    out[:, hand.DISTAL_CONTACT_INDICES] = np.asarray(state.fingertip_contact_force, dtype=np.float64)
    return out


def compute_pen_in_hand_score(
    state: BlindPenSpinState,
    *,
    is_vanished: np.ndarray | None = None,
    retention_sigma_m: float = 0.055,
    target_contact_fingers: float = 2.0,
) -> np.ndarray:
    """Smooth retention x contact stability score ``(N,)`` in ``[0, 1]`` (Feel-to-Grasp stable-grasp score)."""
    ready_pos = np.asarray(hand.READY_PEN_POS_PALM, dtype=np.float64)
    pen_offset = np.linalg.norm(np.asarray(state.pen_pos_palm, dtype=np.float64) - ready_pos, axis=-1)
    retention = gaussian_score(pen_offset, retention_sigma_m)
    in_contact = np.asarray(state.fingertip_contact_force, dtype=np.float64) > CONTACT_FORCE_THRESHOLD_N
    contact_score = np.minimum(in_contact.sum(axis=-1), target_contact_fingers) / target_contact_fingers
    vanished = _resolve_is_vanished(state, is_vanished)
    score = retention * contact_score * (~vanished).astype(np.float64)
    return np.clip(np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)


def sample_blind_encoders(
    state: BlindPenSpinState,
    *,
    dr_params: EpisodeDRParams | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample one pair of active encoder readings for both the history frame and current FK."""
    q_meas = np.asarray(state.joint_pos, dtype=np.float64)
    q_dot_meas = np.asarray(state.joint_vel, dtype=np.float64)
    if dr_params is not None:
        q_meas = q_meas + dr_params.encoder_bias_rad
    if rng is not None:
        pos_noise = BLIND_ACTOR_STEP_TERMS[0].noise
        vel_noise = BLIND_ACTOR_STEP_TERMS[2].noise
        q_meas = q_meas + rng.uniform(-pos_noise, pos_noise, q_meas.shape)
        q_dot_meas = q_dot_meas + rng.uniform(-vel_noise, vel_noise, q_dot_meas.shape)
    return q_meas, q_dot_meas


def compute_blind_actor_step_terms(
    state: BlindPenSpinState,
    *,
    dr_params: EpisodeDRParams | None = None,
    encoders: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Unscaled 60D frame. The digital target contributes no independent measurement error."""
    q_meas, q_dot_meas = encoders if encoders is not None else sample_blind_encoders(state, dr_params=dr_params)
    return {
        "joint_pos_rel": q_meas - hand.DEFAULT_JOINT_POS,
        "joint_tracking_err": np.asarray(state.joint_target, dtype=np.float64) - q_meas,
        "joint_vel": q_dot_meas,
        "motor_torque_norm": np.asarray(state.actuator_torque, dtype=np.float64) / hand.EFFORT_LIMIT,
    }


def compute_blind_actor_step(
    state: BlindPenSpinState,
    *,
    dr_params: EpisodeDRParams | None = None,
    rng: np.random.Generator | None = None,
    encoders: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Assemble one 60D blind actor proprioception frame ``(N, 60)`` float32 for pushing to history."""
    if encoders is None:
        encoders = sample_blind_encoders(state, dr_params=dr_params, rng=rng)
    terms = compute_blind_actor_step_terms(state, encoders=encoders)
    return assemble_observation(terms, _MEASURED_STEP_TERMS, rng=rng)


def compute_blind_actor_current_terms(
    state: BlindPenSpinState,
    *,
    dr_params: EpisodeDRParams | None = None,
    coupling_mode: hand.CouplingMode = "quartic",
    rng: np.random.Generator | None = None,
    encoders: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Current-step 81D blind extras computed strictly from real ALLEX hardware sensors.

    ``fk_fingertip_pos_palm``, ``fk_fingertip_vel_palm``, ``fk_passive_joint_pos`` and
    ``fk_fingertip_pairwise_dist`` are evaluated analytically from noisy / encoder-biased active
    joint readings ``(q_meas, qdot_meas)`` — 100% blind, zero vision, zero tactile skin.
    """
    count = len(state.joint_pos)
    if encoders is None:
        encoders = sample_blind_encoders(state, dr_params=dr_params, rng=rng)
    q_meas, q_dot_meas = encoders

    fk_tips, fk_tip_vel = hand.fingertip_fk_and_vel_palm(q_meas, q_dot_meas, mode=coupling_mode)
    fk_passive = hand.eval_coupled_joints(q_meas, mode=coupling_mode)
    fk_pair_dist = hand.fingertip_pairwise_distances(fk_tips)
    action_delta = np.asarray(state.action, dtype=np.float64) - np.asarray(state.prev_action, dtype=np.float64)
    gravity_palm = np.broadcast_to(hand.gravity_dir_palm(), (count, 3)).copy()
    return {
        "last_action": np.asarray(state.action, dtype=np.float64),
        "action_delta": action_delta,
        "fk_fingertip_pos_palm": fk_tips.reshape(count, 15),
        "fk_fingertip_vel_palm": fk_tip_vel.reshape(count, 15),
        "fk_passive_joint_pos": fk_passive,
        "fk_fingertip_pairwise_dist": fk_pair_dist,
        "gravity_palm": gravity_palm,
        "omega_cmd_palm": np.asarray(state.omega_cmd_palm, dtype=np.float64),
    }


def compute_blind_actor_current(
    state: BlindPenSpinState,
    *,
    dr_params: EpisodeDRParams | None = None,
    coupling_mode: hand.CouplingMode = "quartic",
    rng: np.random.Generator | None = None,
    encoders: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Assemble the 81D current-step blind extras ``(N, 81)`` float32 appended once after history."""
    terms = compute_blind_actor_current_terms(
        state, dr_params=dr_params, coupling_mode=coupling_mode, rng=rng, encoders=encoders
    )
    return assemble_observation(terms, BLIND_ACTOR_CURRENT_TERMS, rng=rng)


def compute_blind_actor_cmd(state: BlindPenSpinState) -> np.ndarray:
    """Assemble the 3D scaled angular velocity command ``(N, 3)`` float32 (tail of current extras)."""
    return assemble_observation({"omega_cmd_palm": state.omega_cmd_palm}, BLIND_ACTOR_CMD_TERMS, rng=None)


def compute_blind_aux_targets(
    state: BlindPenSpinState,
    *,
    pen: PenSpec = NOMINAL_PEN,
    is_vanished: np.ndarray | None = None,
) -> np.ndarray:
    """Return ``(N, 23)`` float32 auxiliary distillation targets for Blind DAgger student supervision.

    Layout: ``[pen_pos_bounded(3), pen_axis_palm(3), hand_link_contact_binary(16), pen_in_hand_score(1)]``.
    """
    del pen  # Kept in signature for consistency with observation/reward APIs.
    vanished = _resolve_is_vanished(state, is_vanished)
    pen_pos_raw = np.nan_to_num(np.asarray(state.pen_pos_palm, dtype=np.float64), nan=0.0, posinf=1.0, neginf=-1.0)
    pen_pos_bounded = POSITION_BOUND_M * np.tanh(pen_pos_raw / POSITION_BOUND_M)

    axis_raw = np.nan_to_num(np.asarray(state.pen_axis_palm, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    axis_norm = np.linalg.norm(axis_raw, axis=-1, keepdims=True)
    pen_axis = np.where(axis_norm > 1e-8, axis_raw / np.maximum(axis_norm, 1e-8), 0.0)

    link_force_raw = _resolve_hand_link_contact_force(state)
    link_contact_binary = (
        (link_force_raw > CONTACT_FORCE_THRESHOLD_N) & (~vanished)[:, None]
    ).astype(np.float64)
    in_hand = compute_pen_in_hand_score(state, is_vanished=vanished)[:, None]
    return np.concatenate((pen_pos_bounded, pen_axis, link_contact_binary, in_hand), axis=-1).astype(np.float32)


def compute_blind_critic_terms(
    state: BlindPenSpinState,
    *,
    dr_params: EpisodeDRParams | None = None,
    dr_spec: PenSpinDRSpec = STANDARD_DR,
    pen: PenSpec = NOMINAL_PEN,
    is_vanished: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Clean ground-truth privileged critic terms (unscaled, zero sensor noise, zero encoder bias)."""
    count = len(state.joint_pos)
    q = np.asarray(state.joint_pos, dtype=np.float64)
    q_target = np.asarray(state.joint_target, dtype=np.float64)
    vanished = _resolve_is_vanished(state, is_vanished)
    present = (~vanished).astype(np.float64)[:, None]

    pen_pos_raw = np.asarray(state.pen_pos_palm, dtype=np.float64)
    pen_pos_bounded = POSITION_BOUND_M * np.tanh(pen_pos_raw / POSITION_BOUND_M)

    tips = np.asarray(state.fingertip_pos_palm, dtype=np.float64)
    pen_to_tips = (tips - pen_pos_raw[:, None, :]).reshape(count, 15)
    pen_dist = fingertip_pen_distance(tips, pen_pos_raw, state.pen_axis_palm, pen)
    pen_dist = np.clip(pen_dist, -0.05, 0.30)

    link_force_raw = _resolve_hand_link_contact_force(state)
    link_contact_binary = ((link_force_raw > CONTACT_FORCE_THRESHOLD_N) & (~vanished)[:, None]).astype(np.float64)
    link_contact_force = np.clip(link_force_raw, 0.0, 25.0) * present
    gravity_palm = np.broadcast_to(hand.gravity_dir_palm(), (count, 3)).copy()

    omega_cmd = np.asarray(state.omega_cmd_palm, dtype=np.float64)
    omega_vec = _resolve_omega_vec(state)
    omega_err = omega_vec - omega_cmd
    in_hand_score = compute_pen_in_hand_score(state, is_vanished=vanished)[:, None]

    resolved_dr = dr_params if dr_params is not None else sample_dr_params(NOMINAL_DR, count)
    dr_encoded = encode_dr_privileged(resolved_dr, dr_spec)
    disturbance_wrench = (
        np.zeros((count, 6), dtype=np.float64)
        if state.disturbance_wrench_palm is None
        else np.asarray(state.disturbance_wrench_palm, dtype=np.float64)
    )

    return {
        "joint_pos_rel": q - hand.DEFAULT_JOINT_POS,
        "joint_vel": np.asarray(state.joint_vel, dtype=np.float64),
        "joint_tracking_err": q_target - q,
        "motor_torque_norm": np.asarray(state.actuator_torque, dtype=np.float64) / hand.EFFORT_LIMIT,
        "last_action": np.asarray(state.action, dtype=np.float64),
        "prev_action": np.asarray(state.prev_action, dtype=np.float64),
        "gravity_palm": gravity_palm,
        "passive_joint_pos": np.asarray(state.passive_joint_pos, dtype=np.float64),
        "fingertip_pos_palm": tips.reshape(count, 15),
        "pen_to_fingertip_vectors": pen_to_tips,
        "fingertip_pen_dist": pen_dist,
        "hand_link_contact_binary": link_contact_binary,
        "hand_link_contact_force": link_contact_force,
        "pen_pos_palm": pen_pos_bounded,
        "pen_quat_palm": np.asarray(state.pen_quat_palm, dtype=np.float64),
        "pen_axis_palm": np.asarray(state.pen_axis_palm, dtype=np.float64),
        "pen_lin_vel_palm": np.asarray(state.pen_lin_vel_palm, dtype=np.float64),
        "pen_ang_vel_palm": np.asarray(state.pen_ang_vel_palm, dtype=np.float64),
        "omega_cmd_palm": omega_cmd,
        "pen_omega_perp_palm": omega_vec,
        "omega_err_palm": omega_err,
        "pen_in_hand_score": in_hand_score,
        "dr_params": dr_encoded,
        "disturbance_wrench_palm": disturbance_wrench,
        "is_vanished": vanished.astype(np.float64)[:, None],
    }


def assemble_blind_observations(
    state: BlindPenSpinState,
    history: ProprioHistoryBuffer,
    *,
    dr_params: EpisodeDRParams | None = None,
    dr_spec: PenSpinDRSpec = STANDARD_DR,
    pen: PenSpec = NOMINAL_PEN,
    coupling_mode: hand.CouplingMode = "quartic",
    rng: np.random.Generator | None = None,
    encoders: tuple[np.ndarray, np.ndarray] | None = None,
    is_vanished: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Pure, stateless assembly of ``{"actor": (N, num_taps*60 + 81), "critic": (N, BLIND_CRITIC_OBS_DIM)}``.

    The 81D current-step blind extras (including analytical FK positions/velocities/pairwise
    distances from ``(q_meas, qdot_meas)``, palm gravity and scaled ``omega_cmd_palm``) are
    appended ONCE after the dilated history taps (801D for default 32-step buffer / 12 taps; 141D
    for ``H=1``). Never mutates ``history``; repeated calls with ``rng=None`` are bit-for-bit
    idempotent. Pass the recorded encoders for an already noisy history. With an explicit RNG,
    preview a noisy current frame in the returned taps only, sharing its readings with FK.
    """
    if history.num_envs != len(state.joint_pos):
        raise ValueError(
            f"history has {history.num_envs} envs but state has {len(state.joint_pos)} envs"
        )
    actor_hist = history.read_flat()
    if encoders is None:
        encoders = sample_blind_encoders(state, dr_params=dr_params, rng=rng)
    if rng is not None and history.history_len - 1 in history.tap_indices:
        frame = compute_blind_actor_step(state, encoders=encoders, rng=rng)
        taps = actor_hist.reshape(history.num_envs, history.num_taps, history.step_dim)
        taps[:, np.asarray(history.tap_indices) == history.history_len - 1] = frame[:, None, :]
    actor_current = compute_blind_actor_current(state, coupling_mode=coupling_mode, encoders=encoders)
    actor_obs = np.concatenate((actor_hist, actor_current), axis=-1).astype(np.float32)
    critic_terms = compute_blind_critic_terms(
        state, dr_params=dr_params, dr_spec=dr_spec, pen=pen, is_vanished=is_vanished
    )
    critic_obs = assemble_observation(critic_terms, BLIND_CRITIC_OBSERVATIONS, rng=None)
    return {"actor": actor_obs, "critic": critic_obs}


# --- Demo-free 3D reactive pen-spinning rewards ---------------------------------------------------
@dataclass(frozen=True)
class BlindRewardSpec:
    """Weights per second for demo-free 3D blind pen spinning (v7.2).

    Tracks a 3D right-hand-rule target rotation vector ``omega_cmd_palm`` against the EMA of the
    differentiated pen-axis rotation vector via:
      - ``spin_axis_progress`` (10.0/s): shifted Laplacian 3D rotation-vector match
        ``clip((exp(-err/sigma) - exp(-||cmd||/sigma)) / (1 - exp(-||cmd||/sigma)), -0.5, 1.0)``
        for spin commands (0 on hold): exact 0 at ``omega_ema = 0``, exact 1 at ``omega_ema == omega_cmd``,
        negative for wrong-direction / off-axis error, non-vanishing gradient everywhere;
      - ``spin_vel_tracking`` (2.2/s): precision Gaussian vector-match bonus
        (``sigma=1.50`` spin; ``sigma=0.60`` scaled to ``1.2/s`` on hold so hold never outweighs spin);
      - gated on positive tracking by retention, anti-fling speed, and a flat-top in-plane gate
        (zero penalty for normal ``<= 17 deg`` finger-gaiting wobble, crushes conical north-pole whip).
    Step reward is ``control_dt * sum(weight * term)``. Max rate remains ``13.0/s`` (``0.26/step``).

    ``pen_drift`` is a penalty rate that ``CradleBridgeSpec.drift_penalty_weight`` sets (0 unless a task asks for it),
    so its weight here only carries the sign. ``pen_stall`` works the same way with
    ``CradleBridgeSpec.spin_stall_penalty_weight``. ``failure`` is ``CradleBridgeSpec.failure_penalty / control_dt`` on
    the failing step, so that the step reward loses exactly the penalty after ``control_dt`` scales it again.
    """

    spin_vel_tracking: float = 2.2
    spin_axis_progress: float = 10.0
    pen_retention: float = 0.25
    spin_plane_align: float = 0.20
    fingertip_proximity: float = 0.20
    fingertip_contact: float = 0.15
    action_rate: float = -0.005
    action_accel: float = -0.001
    torque: float = -0.05
    torque_excess: float = -0.5
    mech_power: float = -0.005
    self_collision: float = -0.02
    pen_drift: float = -1.0
    pen_stall: float = -1.0
    failure: float = -1.0

    omega_ema_alpha: float = 0.10  # Differentiated pen-axis rotation-vector EMA factor (tau = 0.20 s at 50 Hz)
    spin_laplacian_sigma_rad_s: float = 2.00  # Shifted Laplacian 3D rotation-vector error scale
    spin_vel_sigma_rad_s: float = 1.50  # Precision 3D rotation-vector match Gaussian width for spin commands
    spin_hold_sigma_rad_s: float = 0.60  # Precision 3D zero-velocity Gaussian width for hold commands
    spin_hold_scale: float = 1.2 / 2.2  # Hold tracking rate = 1.2/s (so spin remains ~2-5x richer than hold)
    cmd_speed_eps_rad_s: float = 0.1  # Commands with ||omega_cmd|| <= eps are treated as hold/freeze
    pen_retention_sigma_m: float = 0.055  # Allows 30mm finger-gaiting while gating 100mm flings to <4%
    spin_lin_vel_sigma_m_s: float = 0.15  # Anti-fling speed gate (0.05 m/s spin -> 0.90, 0.20 m/s fling -> 0.17)
    plane_align_deadband: float = 0.30  # Flat-top |a.u| deadband (~17.5 deg) so normal finger-gaiting pays 0 tax
    plane_align_sigma: float = 0.25  # Gaussian decay beyond deadband; crushes |a.u|=0.85..0.98 conical whip to <0.8%
    fingertip_prox_sigma_m: float = 0.045
    target_contact_fingers: float = 2.0
    contact_force_threshold: float = 0.05  # N (or >0 for binary contact flags)
    torque_excess_threshold: float = 0.85

    def __post_init__(self) -> None:
        if not 0.0 < self.omega_ema_alpha <= 1.0:
            raise ValueError(f"omega_ema_alpha must be in (0, 1], got {self.omega_ema_alpha}")

    TERMS: ClassVar[tuple[str, ...]] = (
        "spin_vel_tracking",
        "spin_axis_progress",
        "pen_retention",
        "spin_plane_align",
        "fingertip_proximity",
        "fingertip_contact",
        "action_rate",
        "action_accel",
        "torque",
        "torque_excess",
        "mech_power",
        "self_collision",
        "pen_drift",
        "pen_stall",
        "failure",
    )
    PEN_DEPENDENT_TERMS: ClassVar[tuple[str, ...]] = (
        "spin_vel_tracking",
        "spin_axis_progress",
        "pen_retention",
        "spin_plane_align",
        "fingertip_proximity",
        "fingertip_contact",
        "pen_drift",
        "pen_stall",
    )

    def weights(self) -> dict[str, float]:
        return {name: getattr(self, name) for name in self.TERMS}

    @property
    def max_rate(self) -> float:
        """Theoretical upper bound of the reward per second (13.0/s with default weights)."""
        return sum(weight for weight in self.weights().values() if weight > 0.0)

    def max_step_reward(self, control_dt: float = 0.02) -> float:
        """Theoretical upper bound for one control step (``max_rate * control_dt``)."""
        if not math.isfinite(control_dt) or control_dt <= 0.0:
            raise ValueError(f"control_dt must be positive, got {control_dt}")
        return self.max_rate * control_dt

    def max_episode_reward(self, num_steps: int, control_dt: float = 0.02) -> float:
        """Theoretical upper bound for an episode of ``num_steps`` control steps."""
        if num_steps < 0:
            raise ValueError(f"num_steps must be non-negative, got {num_steps}")
        return float(num_steps) * self.max_step_reward(control_dt)

    def reward_frac_of_max(
        self,
        episode_reward: float | np.ndarray,
        num_steps: int,
        control_dt: float = 0.02,
    ) -> float | np.ndarray:
        """Return ``episode_reward / max_episode_reward`` so logs immediately show % of ceiling."""
        ceiling = self.max_episode_reward(num_steps, control_dt)
        if ceiling <= 0.0:
            raise ValueError(f"max_episode_reward must be positive, got {ceiling}")
        if np.ndim(episode_reward) == 0:
            return float(episode_reward) / ceiling
        return np.asarray(episode_reward, dtype=np.float64) / ceiling


def reward_frac_of_max(
    episode_reward: float | np.ndarray,
    num_steps: int,
    *,
    spec: BlindRewardSpec = BlindRewardSpec(),
    control_dt: float = 0.02,
) -> float | np.ndarray:
    """Module-level convenience wrapper for :meth:`BlindRewardSpec.reward_frac_of_max`."""
    return spec.reward_frac_of_max(episode_reward, num_steps, control_dt)


def compute_blind_reward_terms(
    state: BlindPenSpinState,
    *,
    spec: BlindRewardSpec = BlindRewardSpec(),
    pen: PenSpec = NOMINAL_PEN,
    is_vanished: np.ndarray | None = None,
    bridge: CradleBridgeSpec = CradleBridgeSpec(),
    failed: np.ndarray | None = None,
    timing: TimingSpec = TimingSpec(),
) -> dict[str, np.ndarray]:
    """Unweighted 3D blind pen-spinning reward terms, each of shape ``(N,)``.

    ``bridge`` sets ``pen_drift``, ``pen_stall`` and ``failure``. ``failed`` marks the rows whose episode this step
    ends in failure (:func:`penalized_failures`).
    """
    axis_unit = normalize(np.asarray(state.pen_axis_palm, dtype=np.float64))
    omega_vec = _resolve_omega_vec(state, axis_unit)
    omega_cmd = np.asarray(state.omega_cmd_palm, dtype=np.float64)
    cmd_speed, u_cmd, is_spinning = decompose_omega_cmd(omega_cmd, speed_eps=spec.cmd_speed_eps_rad_s)

    # 1. Flat-top spin plane alignment: zero penalty for normal <=17.5 deg finger-gaiting wobble,
    #    steep Gaussian decay beyond deadband to crush conical north-pole whip hacks.
    plane_sin = np.abs(np.sum(axis_unit * u_cmd, axis=-1))
    plane_excess = np.maximum(0.0, plane_sin - spec.plane_align_deadband)
    spin_plane_align = gaussian_score(plane_excess, spec.plane_align_sigma)
    plane_gate = np.where(is_spinning, spin_plane_align, 1.0)

    # 2. Workspace retention + anti-fling speed gate + in-plane spin gate.
    ready_pos = np.asarray(hand.READY_PEN_POS_PALM, dtype=np.float64)
    pen_offset = np.linalg.norm(np.asarray(state.pen_pos_palm, dtype=np.float64) - ready_pos, axis=-1)
    retention = gaussian_score(pen_offset, spec.pen_retention_sigma_m)
    pen_lin_speed = np.linalg.norm(np.asarray(state.pen_lin_vel_palm, dtype=np.float64), axis=-1)
    spin_gate = retention * gaussian_score(pen_lin_speed, spec.spin_lin_vel_sigma_m_s) * plane_gate

    # 3. 3D rotation-vector difference reward (v7.2):
    #    - Shifted Laplacian vector-difference score on spin commands (exact 0 at omega_ema = 0,
    #      exact 1 at omega_ema == omega_cmd, negative in [-0.5, 0) for wrong-direction / off-axis error).
    #    - Precision Gaussian bonus (sigma=1.50 spin; sigma=0.60 scaled by spin_hold_scale on hold).
    omega_err_norm = np.linalg.norm(omega_vec - omega_cmd, axis=-1)
    safe_cmd_speed = np.maximum(cmd_speed, spec.cmd_speed_eps_rad_s)
    e_err = np.exp(-omega_err_norm / spec.spin_laplacian_sigma_rad_s)
    e_zero = np.exp(-safe_cmd_speed / spec.spin_laplacian_sigma_rad_s)
    # Keep symmetric negative floor (-0.5) so slow-forward / fast-snapback oscillations
    # (0 net rotation) cannot farm positive forward EMA reward while clipping the negative return phase.
    lap_score = np.clip((e_err - e_zero) / np.maximum(1.0 - e_zero, 1e-6), -0.5, 1.0)
    spin_axis_progress = np.where(is_spinning, np.where(lap_score > 0.0, spin_gate * lap_score, lap_score), 0.0)
    vel_sigma = np.where(is_spinning, spec.spin_vel_sigma_rad_s, spec.spin_hold_sigma_rad_s)
    vel_scale = np.where(is_spinning, 1.0, spec.spin_hold_scale)
    spin_vel_tracking = spin_gate * vel_scale * np.exp(-np.square(omega_err_norm / vel_sigma))

    # 4. Fingertip proximity and contact shaping.
    tip_dist = fingertip_pen_distance(state.fingertip_pos_palm, state.pen_pos_palm, axis_unit, pen)
    fingertip_prox = gaussian_score(np.maximum(tip_dist, 0.0), spec.fingertip_prox_sigma_m).mean(axis=-1)

    in_contact = np.asarray(state.fingertip_contact_force, dtype=np.float64) > spec.contact_force_threshold
    contact_score = np.minimum(in_contact.sum(axis=-1), spec.target_contact_fingers) / spec.target_contact_fingers

    # 5. ALLEX actuator & smoothness regularization.
    load = np.abs(state.actuator_torque) / hand.EFFORT_LIMIT
    excess = np.maximum(load - spec.torque_excess_threshold, 0.0) / (1.0 - spec.torque_excess_threshold)

    # 6. Cradle-boundary drift: exactly zero inside the gate radius, then quadratic in the excess offset.
    drift = np.maximum(pen_offset - bridge.max_pos_offset_m, 0.0) / bridge.max_pos_offset_m
    pen_drift = bridge.drift_penalty_weight * np.minimum(np.square(drift), PEN_DRIFT_CLIP)

    # 7. Anti-stall: a still pen must not live off the survival terms while a spin is commanded.
    spin_along = np.sum(omega_vec * u_cmd, axis=-1)
    min_active_speed = np.maximum(STALL_SPEED_FRACTION * cmd_speed, STALL_MIN_SPEED_RAD_S)
    stall_frac = np.clip(1.0 - np.maximum(spin_along, 0.0) / min_active_speed, 0.0, 1.0)
    pen_stall = np.where(is_spinning, bridge.spin_stall_penalty_weight * stall_frac, 0.0)

    terms = {
        "spin_vel_tracking": spin_vel_tracking,
        "spin_axis_progress": spin_axis_progress,
        "pen_retention": retention,
        "spin_plane_align": spin_plane_align,
        "fingertip_proximity": fingertip_prox,
        "fingertip_contact": contact_score,
        "action_rate": np.square(state.action - state.prev_action).sum(axis=-1),
        "action_accel": np.square(state.action - 2.0 * state.prev_action + state.prev_prev_action).sum(axis=-1),
        "torque": np.square(load).sum(axis=-1),
        "torque_excess": np.square(excess).sum(axis=-1),
        "mech_power": np.abs(state.actuator_torque * state.joint_vel).sum(axis=-1),
        "self_collision": np.asarray(state.self_collisions, dtype=np.float64),
        "pen_drift": pen_drift,
        "pen_stall": pen_stall,
        "failure": np.zeros_like(pen_stall)
        if failed is None
        else np.asarray(failed, dtype=np.float64) * (bridge.failure_penalty / timing.control_dt),
    }

    if is_vanished is not None:
        present = (~np.asarray(is_vanished, dtype=bool)).astype(np.float64)
        for name in spec.PEN_DEPENDENT_TERMS:
            terms[name] = terms[name] * present

    return terms


def compute_blind_rewards(
    state: BlindPenSpinState,
    *,
    spec: BlindRewardSpec = BlindRewardSpec(),
    timing: TimingSpec = TimingSpec(),
    pen: PenSpec = NOMINAL_PEN,
    is_vanished: np.ndarray | None = None,
    bridge: CradleBridgeSpec = CradleBridgeSpec(),
    failed: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return ``(step_reward, weighted_terms)``, both scaled by ``timing.control_dt``."""
    terms = compute_blind_reward_terms(
        state, spec=spec, pen=pen, is_vanished=is_vanished, bridge=bridge, failed=failed, timing=timing
    )
    weights = spec.weights()
    weighted = {name: timing.control_dt * weights[name] * terms[name] for name in spec.TERMS}
    return np.sum(list(weighted.values()), axis=0), weighted


# --- Terminations ---------------------------------------------------------------------------------
@dataclass(frozen=True)
class BlindTerminationSpec:
    drop_below_palm_m: float = 0.07  # along world gravity
    max_palm_distance_m: float = 0.14  # distance from READY_PEN_POS_PALM
    max_speed: float = 75.0  # pen m/s and joint rad/s


# Clips 010 and 011 open with the pen in free fall over a single thumb. Nobody can catch it from rest.
_FREEFALL_CLIPS: Final = ("clip_010", "clip_011")
_FREEFALL_FRAMES: Final = 80
_TIME_WARPED: Final = re.compile(r"_(spd\d+|\d+p\d+x)$")  # Slower and faster copies hold the poses of their originals.


def _grasp_frames(name: str, length: int) -> range:
    """Frames of a clip that can start an episode. The free fall of a reversed clip is at its end."""
    if _TIME_WARPED.search(name) or not name.startswith(("clip_", "synth_")):
        return range(0)
    skipped = min(_FREEFALL_FRAMES, length // 2) if name.startswith(_FREEFALL_CLIPS) else 0
    return range(length - skipped) if name.endswith("_rev") else range(skipped, length)


# Later additions to the palm-normal synthetic spins: new CCW postures and slower copies. They join a grasp pool only when ``include_clips`` names them, so
# adding them to the data does not change the start states of the tasks that take every clip.
OPT_IN_GRASP_CLIPS: Final = (
    "synth_palm_spin_ccw_fast_u", "synth_palm_spin_ccw_med_u",
    "synth_palm_spin_ccw_mid", "synth_palm_spin_cw_mid",
    "synth_palm_spin_ccw_slow", "synth_palm_spin_cw_slow",
)  # fmt: skip


def load_diverse_grasp_pool_weighted(
    coupling_mode: hand.CouplingMode = "quartic",
    *,
    include_ready: bool = True,
    max_samples: int | None = None,
    exclude_prefixes: tuple[str, ...] = (),
    include_clips: tuple[str, ...] | None = None,
    source_shares: tuple[tuple[str, float], ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """:func:`load_diverse_grasp_pool` and the probability ``(M,)`` float64 of starting from each row.

    The synthetic clips and the existing ones get equal shares. A share is split evenly among the clips of its kind,
    and then among the frames of a clip, so that long clips do not crowd out short ones and every frame can be drawn.
    The ready grasp counts as one more source: it has the probability ``1 / (number of clips + 1)``.

    ``source_shares`` fixes the probability of named sources, ``"ready"`` or a clip name. The rule above splits what is
    left among the other sources. A name that the pool does not hold raises.
    """
    from .. import paths
    from .motion import PenSpinMotionLibrary

    if max_samples is not None and max_samples < 1:
        raise ValueError(f"max_samples must be positive or None, got {max_samples}")
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    kinds: list[str] = []  # Of every source, in the order of ``parts``.
    names: list[str] = []  # Of every source too.
    if include_ready:
        parts.append(tuple(np.asarray(x)[None] for x in (hand.DEFAULT_JOINT_POS, hand.READY_PEN_POS_PALM, hand.READY_PEN_QUAT_PALM)))
        kinds.append("ready")
        names.append("ready")
    aug_dir = paths.REPO_ROOT / "data" / "allex_pen_spin_augmented"
    src_dir = aug_dir if (aug_dir / "index.json").exists() else paths.CLIP_DIR
    if (src_dir / "index.json").exists():
        lib = PenSpinMotionLibrary.load(src_dir, coupling_mode, verify=False)
        for name, first, length in zip(lib.names, lib.starts, lib.lengths, strict=True):
            left_out = name in OPT_IN_GRASP_CLIPS if include_clips is None else name not in include_clips
            if left_out or name.startswith(exclude_prefixes):
                continue
            frames = _grasp_frames(name, int(length))
            if len(frames):
                rows = slice(int(first) + frames.start, int(first) + frames.stop)
                parts.append(tuple(lib.arrays[key][rows] for key in ("joint_pos", "pen_pos_palm", "pen_quat_palm")))
                kinds.append("synthetic" if name.startswith("synth_") else "existing")
                names.append(str(name))
    if not parts:
        raise FileNotFoundError(f"No motion clips in {src_dir}, and include_ready is off")

    joints, pos, quat = (np.concatenate(arrays).astype(np.float32) for arrays in zip(*parts, strict=True))
    source = np.repeat(np.arange(len(parts)), [len(part[0]) for part in parts])
    if max_samples is not None and len(joints) > max_samples:
        pick = np.linspace(0, len(joints) - 1, max_samples).round().astype(np.int64)
        joints, pos, quat, source = joints[pick], pos[pick], quat[pick], source[pick]

    # Only what is left after ``max_samples`` shares the probability.
    frames_left = np.bincount(source, minlength=len(parts))
    fixed = dict(source_shares or ())
    if missing := sorted(name for name in fixed if name not in names or not frames_left[names.index(name)]):
        raise ValueError(f"source_shares names sources that the grasp pool does not hold: {missing}")
    if any(not 0.0 <= value <= 1.0 for value in fixed.values()) or sum(fixed.values()) > 1.0 + 1e-9:
        raise ValueError(f"source_shares must lie in [0, 1] and add up to at most 1, got {fixed}")
    alive = {
        kind: [i for i, k in enumerate(kinds) if k == kind and frames_left[i] and names[i] not in fixed]
        for kind in ("ready", "synthetic", "existing")
    }
    free = 1.0 - sum(fixed.values())
    ready = 1.0 / sum(map(len, alive.values())) if alive["ready"] else 0.0
    clip_kinds = [sources for kind, sources in alive.items() if kind != "ready" and sources]
    share = np.zeros(len(parts))
    share[alive["ready"]] = free * ready
    for sources in clip_kinds:
        share[sources] = free * (1.0 - ready) / (len(clip_kinds) * len(sources))
    for name, value in fixed.items():
        share[names.index(name)] = value
    weights = share[source] / frames_left[source]
    return joints, pos, quat, weights / weights.sum()


def load_diverse_grasp_pool(
    coupling_mode: hand.CouplingMode = "quartic",
    *,
    include_ready: bool = True,
    max_samples: int | None = None,
    exclude_prefixes: tuple[str, ...] = (),
    include_clips: tuple[str, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a 360-degree pool of ``(active_joint_pos (M,15), pen_pos_palm (M,3), pen_quat_palm (M,4))``.

    It holds the ready grasp in row 0 and then, clip by clip, every frame of the retargeted, reversed and synthetic
    (``synth_*``) clips, apart from the free fall of clips 010 and 011 and :data:`OPT_IN_GRASP_CLIPS`. Time-warped copies are left out, because they
    repeat the poses of their originals. The optional include_clips filter applies to exact clip names, independently
    of include_ready. ``max_samples`` keeps that many evenly spaced rows.

    Used solely for diverse phase reset initialization in demo-free reactive/blind spinning so every
    orientation in ``[0, 2*pi)`` is experienced from step 0 without exposing any clip to policy or reward.
    """
    return load_diverse_grasp_pool_weighted(
        coupling_mode, include_ready=include_ready, max_samples=max_samples, exclude_prefixes=exclude_prefixes,
        include_clips=include_clips,
    )[:3]


def compute_blind_terminations(
    state: BlindPenSpinState,
    episode_steps: np.ndarray | Sequence[int],
    *,
    spec: BlindTerminationSpec = BlindTerminationSpec(),
    timing: TimingSpec = TimingSpec(),
    suppress_drop: np.ndarray | VanishReappearTracker | None = None,
    bridge_stuck: np.ndarray | None = None,
    spin_stuck: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Return ``(terminated, truncated, conditions)`` with vanish/grace drop suppression.

    ``bridge_stuck`` (``SpinCommandTracker.bridge_stuck``) and ``spin_stuck``
    (``SpinCommandTracker.update_spin_stall``) add failures of those names. ``unstable`` is never suppressed.
    ``dropped``, ``far_from_palm``, ``bridge_stuck`` and ``spin_stuck`` are suppressed when
    ``suppress_drop`` is True (either a boolean array or a :class:`VanishReappearTracker`).
    """
    finite = np.logical_and.reduce(
        [
            np.isfinite(arr).reshape(len(arr), -1).all(axis=1)
            for arr in (
                state.joint_pos,
                state.joint_vel,
                state.pen_pos_palm,
                state.pen_quat_palm,
                state.pen_axis_palm,
                state.pen_lin_vel_palm,
                state.pen_ang_vel_palm,
            )
        ]
    )
    if suppress_drop is None:
        suppressed = np.zeros(len(state.joint_pos), dtype=bool)
    elif isinstance(suppress_drop, VanishReappearTracker):
        suppressed = suppress_drop.suppress_drop_termination
    else:
        suppressed = np.asarray(suppress_drop, dtype=bool)

    ready_pos = np.asarray(hand.READY_PEN_POS_PALM, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        fast = (np.abs(state.pen_lin_vel_palm) > spec.max_speed).any(-1) | (
            np.abs(state.joint_vel) > spec.max_speed
        ).any(-1)
        height = np.asarray(state.pen_pos_palm, dtype=np.float64) @ hand.palm_rotation_w()[2]
        palm_dist = np.linalg.norm(np.asarray(state.pen_pos_palm, dtype=np.float64) - ready_pos, axis=-1)
        conditions = {
            "unstable": ~finite | fast,
            "dropped": (height < -spec.drop_below_palm_m) & ~suppressed,
            "far_from_palm": (palm_dist > spec.max_palm_distance_m) & ~suppressed,
        }
    if bridge_stuck is not None:
        conditions["bridge_stuck"] = np.asarray(bridge_stuck, dtype=bool) & ~suppressed
    if spin_stuck is not None:
        conditions["spin_stuck"] = np.asarray(spin_stuck, dtype=bool) & ~suppressed
    terminated = np.logical_or.reduce(list(conditions.values()))
    conditions["time_out"] = np.asarray(episode_steps) >= timing.max_episode_steps
    truncated = conditions["time_out"] & ~terminated
    return terminated, truncated, conditions


@dataclass(frozen=True)
class BlindPenSpinTaskSpec:
    """Bundled blind proprioceptive pen-spinning task specification (Blind DAgger / DR Blind RLPD)."""

    timing: TimingSpec = field(default_factory=TimingSpec)
    action: BlindActionSpec = field(default_factory=BlindActionSpec)
    command: SpinCommandSpec = field(default_factory=SpinCommandSpec)
    history: BlindHistorySpec = field(default_factory=BlindHistorySpec)
    reward: BlindRewardSpec = field(default_factory=BlindRewardSpec)
    termination: BlindTerminationSpec = field(default_factory=BlindTerminationSpec)
    vanish_reappear: VanishReappearSpec = field(default_factory=VanishReappearSpec)
    dr: PenSpinDRSpec = STANDARD_DR
    pen: PenSpec = NOMINAL_PEN


DEFAULT_BLIND_TASK: Final = BlindPenSpinTaskSpec()
