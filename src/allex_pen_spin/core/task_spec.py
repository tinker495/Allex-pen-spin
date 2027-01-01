"""BeyondMimic pen-spinning task: timing, actions, observations, rewards and terminations.

This module is the contract between the Gymnasium, mjlab and Isaac Lab environments. The functions are
the NumPy reference. A Torch backend may reimplement them, but must match them numerically.

Clock
    ``k`` counts control steps. The observation at ``k`` contains reference frames ``k`` and ``k + 1``.
    The action taken there commands reference frame ``k + 1``, and the state after the physics steps is
    compared with frame ``k + 1`` in rewards and terminations. Manager-based environments advance their
    reference after computing rewards, so they must read frame ``time_step + 1`` in those terms.

Pen symmetry
    Neither rotation about the shaft nor swapping the two ends changes the dynamics of the uniform pen.
    The measured axis is therefore replaced by whichever of ``+axis`` and ``-axis`` is closer to the
    reference before it enters an observation, reward or termination. The angular error lies in
    [0, 90] degrees. Inside the 65 degree termination limit this equals the signed error of the Dex5s
    task for every episode that starts near the reference. It only differs if a pen is placed end for end.

    Count spins from the raw axis, never from the canonical one.

Every observation term is a pure function of the current state and reference. The previous actions are
part of the action state, not of an observation term. Everything is expressed in the frame of
``R_Palm_Link`` and arrays have a leading environment dimension.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import ClassVar, Final, Literal

import numpy as np

from . import allex_hand as hand
from .dr_spec import DR_PRIVILEGED_DIM, STANDARD_DR, EpisodeDRParams, PenSpinDRSpec, encode_dr_privileged
from .motion import AdaptiveSamplingSpec, ReferenceFrame
from .pen import NOMINAL_PEN, PenSpec

ActionMode = Literal["residual_ref", "default_pose"]
CONTACT_FORCE_THRESHOLD_N: Final = 0.05
CONTACT_DIST_THRESHOLD_M: Final = 0.0025


# --- Specification --------------------------------------------------------------------------------
@dataclass(frozen=True)
class TimingSpec:
    sim_dt: float = 0.002
    decimation: int = 10
    # Longest clip (17.6 s) after the longest initial hold (2.5 s).
    episode_length_s: float = 20.2

    @property
    def control_dt(self) -> float:
        return self.sim_dt * self.decimation

    @property
    def control_hz(self) -> float:
        return 1.0 / self.control_dt

    @property
    def max_episode_steps(self) -> int:
        return math.ceil(self.episode_length_s / self.control_dt - 1e-9)


@dataclass(frozen=True)
class ActionSpec:
    """Normalized joint position targets. ``ema_alpha`` weighs the new action."""

    mode: ActionMode = "residual_ref"
    ema_alpha: float = 0.3
    # Largest correction of the reference (rad). ABAD joints have less than a third of the range.
    residual_scale: tuple[float, ...] = (0.5, 0.5, 0.5, *(0.25, 0.5, 0.5) * 4)

    @property
    def dim(self) -> int:
        return hand.NUM_ACTIVE

    @property
    def scale(self) -> np.ndarray:
        if self.mode == "residual_ref":
            return np.asarray(self.residual_scale)
        if self.mode == "default_pose":  # Reaches every joint limit from the default pose.
            return np.maximum(hand.JOINT_UPPER - hand.DEFAULT_JOINT_POS, hand.DEFAULT_JOINT_POS - hand.JOINT_LOWER)
        raise ValueError(f"Unknown action mode {self.mode!r}")


@dataclass(frozen=True)
class ObservationTerm:
    """``noise`` is the half-width of uniform noise added to the raw value, before ``scale``."""

    name: str
    dim: int
    scale: float = 1.0
    noise: float | tuple[float, ...] = 0.0
    clip: tuple[float, float] | None = None


ACTOR_OBSERVATIONS: Final = (
    # Hardware proprioception (78)
    ObservationTerm("joint_pos_rel", 15, scale=1.0, noise=0.012),
    ObservationTerm("joint_vel", 15, scale=0.25, noise=0.04, clip=(-30.0, 30.0)),
    ObservationTerm("joint_tracking_err", 15, scale=2.0, noise=0.012, clip=(-2.0, 2.0)),
    ObservationTerm("actuator_torque_norm", 15, scale=1.0, noise=0.02, clip=(-5.0, 5.0)),
    ObservationTerm("last_action", 15),
    ObservationTerm("gravity_palm", 3, scale=1.0),
    # Privileged object & full 16-link c_full contact state (48)
    ObservationTerm("pen_pose_features", 6, noise=(0.002,) * 3 + (0.015,) * 3),
    ObservationTerm("pen_lin_vel_palm", 3, scale=1.0, noise=0.02, clip=(-5.0, 5.0)),
    ObservationTerm("pen_ang_vel_palm", 3, scale=0.1, noise=0.05, clip=(-50.0, 50.0)),
    ObservationTerm("fingertip_pos_palm", 15, scale=1.0),
    ObservationTerm("fingertip_pen_dist", 5, scale=5.0, clip=(-0.05, 0.30)),
    ObservationTerm("hand_link_contact_binary", hand.NUM_HAND_CONTACT_LINKS, scale=1.0),  # 16-link c_full (Palm + 5x Prox/Mid/Dist)
    # Reference & Multi-Horizon Lookahead (61)
    ObservationTerm("ref_active_joint_pos", 15),
    ObservationTerm("active_joint_pos_err", 15, scale=1.0, clip=(-3.0, 3.0)),
    ObservationTerm("ref_pen_pose_features", 6),
    ObservationTerm("ref_pen_pose_next", 6),
    ObservationTerm("ref_pen_pose_future5", 6),
    ObservationTerm("ref_pen_pose_future10", 6),
    ObservationTerm("ref_pen_ang_vel_palm", 3, scale=0.1, clip=(-50.0, 50.0)),
    ObservationTerm("pen_pos_err", 3, scale=5.0, clip=(-0.25, 0.25)),
    ObservationTerm("pen_axis_err", 1, scale=1.0),
)
# The critic observes the actor terms without noise (preserving clip bounds), followed by privileged terms.
PRIVILEGED_OBSERVATIONS: Final = (
    ObservationTerm("prev_action", 15),
    ObservationTerm("passive_joint_pos", 5),
    ObservationTerm("fingertip_pos_err", 15, scale=5.0, clip=(-0.25, 0.25)),
    ObservationTerm("hand_link_contact_force", hand.NUM_HAND_CONTACT_LINKS, scale=0.2, clip=(0.0, 25.0)),
    ObservationTerm("dr_params", DR_PRIVILEGED_DIM, scale=1.0),
    ObservationTerm("disturbance_wrench_palm", 6, scale=1.0, clip=(-5.0, 5.0)),
)
CRITIC_OBSERVATIONS: Final = tuple(
    ObservationTerm(term.name, term.dim, term.scale, clip=term.clip) for term in ACTOR_OBSERVATIONS
) + PRIVILEGED_OBSERVATIONS
ACTOR_OBS_DIM: Final = sum(term.dim for term in ACTOR_OBSERVATIONS)
CRITIC_OBS_DIM: Final = sum(term.dim for term in CRITIC_OBSERVATIONS)

POSITION_BOUND_M: Final = 0.25  # Saturation of the pen position features.


@dataclass(frozen=True)
class RewardSpec:
    """Weights per second. The step reward is ``control_dt * sum(weight * term)``.

    Tracking terms and their scales follow the Dex5s task. Its action penalties (-0.5 each) assume
    small Gaussian exploration noise. A maximum-entropy policy explores the full action range, where
    they would make the total reward negative and reward early termination, so they are smaller here.
    So is the self-collision penalty (-0.5), because adjacent fingers touch in the reference itself.
    """

    pen_pos: float = 2.5
    pen_axis: float = 8.0
    fingertip_pos: float = 1.2
    joint_pos: float = 0.8
    action_rate: float = -0.1
    action_accel: float = -0.02
    torque: float = -0.8
    torque_excess: float = -2.0
    mech_power: float = -0.02
    self_collision: float = -0.1

    pen_pos_sigma_m: float = 0.045
    pen_axis_point_radius_m: float = 0.1
    pen_axis_sigma_m: float = 0.04
    fingertip_sigma_m: float = 0.03
    joint_sigma: float = 0.12  # fraction of the joint range
    torque_excess_threshold: float = 0.85

    TERMS: ClassVar = (
        "pen_pos", "pen_axis", "fingertip_pos", "joint_pos", "action_rate",
        "action_accel", "torque", "torque_excess", "mech_power", "self_collision",
    )  # fmt: skip

    def weights(self) -> dict[str, float]:
        return {name: getattr(self, name) for name in self.TERMS}

    @property
    def max_rate(self) -> float:
        """Upper bound of the reward per second."""
        return sum(weight for weight in self.weights().values() if weight > 0)


@dataclass(frozen=True)
class TerminationSpec:
    pen_pos_err_m: float = 0.055
    pen_axis_err_rad: float = math.radians(65.0)
    drop_below_palm_m: float = 0.07  # along gravity
    max_speed: float = 75.0  # pen m/s and joint rad/s, detects a diverging simulation


@dataclass(frozen=True)
class PenSpinTaskSpec:
    timing: TimingSpec = field(default_factory=TimingSpec)
    action: ActionSpec = field(default_factory=ActionSpec)
    reward: RewardSpec = field(default_factory=RewardSpec)
    termination: TerminationSpec = field(default_factory=TerminationSpec)
    sampling: AdaptiveSamplingSpec = field(default_factory=AdaptiveSamplingSpec)
    pen: PenSpec = NOMINAL_PEN


DEFAULT_TASK: Final = PenSpinTaskSpec()


# --- State ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PenSpinState:
    """Simulator state of ``N`` environments, in the palm frame and canonical joint order."""

    joint_pos: np.ndarray  # (N, 15)
    joint_vel: np.ndarray  # (N, 15)
    passive_joint_pos: np.ndarray  # (N, 5)
    fingertip_pos_palm: np.ndarray  # (N, 5, 3)
    pen_pos_palm: np.ndarray  # (N, 3)
    pen_axis_palm: np.ndarray  # (N, 3), raw direction of the pen's local X axis
    pen_lin_vel_palm: np.ndarray  # (N, 3)
    pen_ang_vel_palm: np.ndarray  # (N, 3)
    actuator_torque: np.ndarray  # (N, 15), N m after clamping to the effort limit
    action: np.ndarray  # (N, 15), latest normalized action
    prev_action: np.ndarray  # (N, 15), zero after a reset
    prev_prev_action: np.ndarray  # (N, 15), zero after a reset
    self_collisions: np.ndarray  # (N,), number of finger links that touch another hand link
    joint_target: np.ndarray | None = None  # (N, 15), commanded joint target (rad); falls back to joint_pos
    fingertip_contact_force: np.ndarray | None = None  # (N, 5), fingertip-pen contact force magnitude (N)
    disturbance_wrench_palm: np.ndarray | None = None  # (N, 6), external force+torque in palm frame
    hand_link_contact_force: np.ndarray | None = None  # (N, 16), full 16-link hand-pen contact force magnitudes (N)


# --- Actions --------------------------------------------------------------------------------------
def compute_joint_target(action, filtered, ref_joint_pos, spec: ActionSpec = DEFAULT_TASK.action):
    """Return ``(joint targets, filtered offset)``. ``filtered`` is zero after a reset."""
    offset = np.clip(action, -1.0, 1.0) * spec.scale
    filtered = (1 - spec.ema_alpha) * np.asarray(filtered) + spec.ema_alpha * offset
    base = ref_joint_pos if spec.mode == "residual_ref" else hand.DEFAULT_JOINT_POS
    return np.clip(base + filtered, hand.JOINT_LOWER, hand.JOINT_UPPER), filtered


# --- Pen pose -------------------------------------------------------------------------------------
def align_pen_axis(axis, ref_axis) -> np.ndarray:
    """The one of ``+axis`` and ``-axis`` that is closer to ``ref_axis``."""
    axis = np.asarray(axis)
    flip = np.sum(axis * ref_axis, axis=-1, keepdims=True) < 0
    return np.where(flip, -axis, axis)


def pen_axis_error(axis, ref_axis) -> np.ndarray:
    """Angle between two shafts in [0, pi/2]. Accurate for small angles, unlike ``arccos``."""
    sine = np.linalg.norm(np.cross(axis, ref_axis), axis=-1)
    return np.arctan2(sine, np.abs(np.sum(np.asarray(axis) * ref_axis, axis=-1)))


def compute_pen_axis_point_score(pos, axis, ref_pos, ref_axis, radius_m: float = 0.1, sigma: float = 0.04) -> np.ndarray:
    """Gaussian score of the mean distance of two shaft points from their targets.

    The points lie ``radius_m`` to either side of the centre, so the score reacts to displacement and
    tilt. It ignores roll about the shaft and swapped ends.
    """
    displacement = np.asarray(pos) - ref_pos
    tilt = radius_m * (align_pen_axis(axis, ref_axis) - ref_axis)
    front = np.linalg.norm(displacement + tilt, axis=-1)
    back = np.linalg.norm(displacement - tilt, axis=-1)
    return gaussian_score(0.5 * (front + back), sigma)


def pen_pose_features(pos, axis) -> np.ndarray:
    bounded = POSITION_BOUND_M * np.tanh(np.asarray(pos) / POSITION_BOUND_M)
    return np.concatenate((bounded, axis), axis=-1)


def fingertip_pen_distance(fingertips, pen_pos, pen_axis, pen: PenSpec = NOMINAL_PEN) -> np.ndarray:
    """Distance ``(N, 5)`` from each fingertip to the pen surface, modelled as a capsule."""
    offset = np.asarray(fingertips) - np.asarray(pen_pos)[:, None]
    along = np.einsum("nfi,ni->nf", offset, pen_axis)
    along = np.clip(along, -pen.half_length, pen.half_length)
    return np.linalg.norm(offset - along[..., None] * np.asarray(pen_axis)[:, None], axis=-1) - pen.radius


# --- Observations ---------------------------------------------------------------------------------
def _resolve_hand_link_contacts(
    state: PenSpinState,
    tip_dist: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(link_force(N,16), link_binary(N,16), tip_force(N,5), tip_binary(N,5))``."""
    count = len(state.joint_pos)
    if state.hand_link_contact_force is not None:
        link_force = np.asarray(state.hand_link_contact_force, dtype=np.float64)
        if link_force.shape != (count, hand.NUM_HAND_CONTACT_LINKS):
            raise ValueError(
                f"hand_link_contact_force has shape {link_force.shape}, expected ({count}, {hand.NUM_HAND_CONTACT_LINKS})"
            )
        link_binary = (link_force > CONTACT_FORCE_THRESHOLD_N).astype(np.float64)
        tip_force = link_force[:, hand.DISTAL_CONTACT_INDICES]
        tip_binary = link_binary[:, hand.DISTAL_CONTACT_INDICES]
        return link_force, link_binary, tip_force, tip_binary

    if state.fingertip_contact_force is not None:
        tip_force = np.asarray(state.fingertip_contact_force, dtype=np.float64)
        if tip_force.shape != (count, len(hand.FINGERS)):
            raise ValueError(f"fingertip_contact_force has shape {tip_force.shape}, expected ({count}, 5)")
        link_force = np.zeros((count, hand.NUM_HAND_CONTACT_LINKS), dtype=np.float64)
        link_force[:, hand.DISTAL_CONTACT_INDICES] = tip_force
        link_binary = (link_force > CONTACT_FORCE_THRESHOLD_N).astype(np.float64)
        tip_binary = link_binary[:, hand.DISTAL_CONTACT_INDICES]
        return link_force, link_binary, tip_force, tip_binary

    link_force = np.zeros((count, hand.NUM_HAND_CONTACT_LINKS), dtype=np.float64)
    tip_force = np.zeros((count, len(hand.FINGERS)), dtype=np.float64)
    tip_binary = (tip_dist < CONTACT_DIST_THRESHOLD_M).astype(np.float64)
    link_binary = np.zeros((count, hand.NUM_HAND_CONTACT_LINKS), dtype=np.float64)
    link_binary[:, hand.DISTAL_CONTACT_INDICES] = tip_binary
    return link_force, link_binary, tip_force, tip_binary


def compute_observation_terms(
    state: PenSpinState,
    ref: ReferenceFrame,
    pen: PenSpec = NOMINAL_PEN,
    *,
    dr_params: EpisodeDRParams | None = None,
    dr_spec: PenSpinDRSpec = STANDARD_DR,
    encoder_bias_rad: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Every term by name, unscaled and without noise.

    Under domain randomization with joint encoder bias, pass ``encoder_bias_rad`` for the actor so
    ``joint_pos_rel``, ``joint_tracking_err`` (``q_target - q_meas``) and ``active_joint_pos_err``
    use biased measurements ``q_meas = q_true + encoder_bias_rad``, while calling with
    ``encoder_bias_rad=None`` (default) yields clean ground truth (``q_target - q_true``) for the
    privileged critic. When ``dr_params`` is ``None``, ``dr_params`` encodes to nominal zeros.
    """
    axis = align_pen_axis(state.pen_axis_palm, ref.pen_axis_palm)
    count = len(state.joint_pos)
    q_true = np.asarray(state.joint_pos, dtype=np.float64)
    q_meas = q_true if encoder_bias_rad is None else q_true + np.asarray(encoder_bias_rad, dtype=np.float64)
    q_target = q_true if state.joint_target is None else np.asarray(state.joint_target, dtype=np.float64)

    tip_dist = fingertip_pen_distance(state.fingertip_pos_palm, state.pen_pos_palm, state.pen_axis_palm, pen)
    link_force, link_binary, tip_force, tip_binary = _resolve_hand_link_contacts(state, tip_dist)
    gravity_palm = np.broadcast_to(hand.gravity_dir_palm(), (count, 3)).copy()

    dr_encoded = (
        encode_dr_privileged(dr_params, dr_spec)
        if dr_params is not None
        else np.zeros((count, DR_PRIVILEGED_DIM), dtype=np.float32)
    )
    disturbance_wrench = (
        np.zeros((count, 6), dtype=np.float64)
        if state.disturbance_wrench_palm is None
        else np.asarray(state.disturbance_wrench_palm, dtype=np.float64)
    )

    return {
        "joint_pos_rel": q_meas - hand.DEFAULT_JOINT_POS,
        "joint_vel": state.joint_vel,
        "joint_tracking_err": q_target - q_meas,
        "actuator_torque_norm": state.actuator_torque / hand.EFFORT_LIMIT,
        "last_action": state.action,
        "gravity_palm": gravity_palm,
        "pen_pose_features": pen_pose_features(state.pen_pos_palm, axis),
        "pen_lin_vel_palm": state.pen_lin_vel_palm,
        "pen_ang_vel_palm": state.pen_ang_vel_palm,
        "fingertip_pos_palm": state.fingertip_pos_palm.reshape(count, 15),
        "fingertip_pen_dist": tip_dist,
        "hand_link_contact_binary": link_binary,
        "ref_active_joint_pos": ref.joint_pos,
        "active_joint_pos_err": q_meas - ref.joint_pos,
        "ref_pen_pose_features": pen_pose_features(ref.pen_pos_palm, ref.pen_axis_palm),
        "ref_pen_pose_next": pen_pose_features(ref.next_pen_pos_palm, ref.next_pen_axis_palm),
        "ref_pen_pose_future5": pen_pose_features(ref.future5_pen_pos_palm, ref.future5_pen_axis_palm),
        "ref_pen_pose_future10": pen_pose_features(ref.future10_pen_pos_palm, ref.future10_pen_axis_palm),
        "ref_pen_ang_vel_palm": ref.pen_ang_vel_palm,
        "pen_pos_err": state.pen_pos_palm - ref.pen_pos_palm,
        "pen_axis_err": pen_axis_error(state.pen_axis_palm, ref.pen_axis_palm)[:, None],
        "prev_action": state.prev_action,
        "passive_joint_pos": state.passive_joint_pos,
        "fingertip_pos_err": (state.fingertip_pos_palm - ref.fingertip_pos_palm).reshape(count, 15),
        "hand_link_contact_force": link_force,
        "dr_params": dr_encoded,
        "disturbance_wrench_palm": disturbance_wrench,
        # Convenience distal slices kept in sync with hand_link_contact_*.
        "fingertip_contact_binary": tip_binary,
        "fingertip_contact_force": tip_force,
    }


def assemble_observation(terms: dict[str, np.ndarray], layout: tuple[ObservationTerm, ...], rng: np.random.Generator | None = None) -> np.ndarray:
    """Concatenate scaled terms in the order of ``layout``. ``rng`` enables the noise of the layout."""
    parts = []
    for term in layout:
        value = np.asarray(terms[term.name])
        if value.shape[1:] != (term.dim,):
            raise ValueError(f"{term.name} has shape {value.shape}, expected (N, {term.dim})")
        if term.clip is not None:
            lo, hi = term.clip
            value = np.clip(np.nan_to_num(value, nan=0.0, posinf=hi, neginf=lo), lo, hi)
        if rng is not None and np.any(term.noise):
            width = np.broadcast_to(term.noise, term.dim)
            value = value + rng.uniform(-width, width, value.shape)
        parts.append(term.scale * value)
    return np.concatenate(parts, axis=-1).astype(np.float32)


# --- Rewards --------------------------------------------------------------------------------------
def gaussian_score(error, sigma: float) -> np.ndarray:
    return np.exp(-np.square(np.asarray(error) / sigma))


def compute_reward_terms(state: PenSpinState, ref: ReferenceFrame, spec: RewardSpec = DEFAULT_TASK.reward) -> dict[str, np.ndarray]:
    """Unweighted reward terms, each of shape ``(N,)``."""
    load = np.abs(state.actuator_torque) / hand.EFFORT_LIMIT
    excess = np.maximum(load - spec.torque_excess_threshold, 0) / (1 - spec.torque_excess_threshold)
    joint_error = np.abs(state.joint_pos - ref.joint_pos) / (hand.JOINT_UPPER - hand.JOINT_LOWER)
    tip_error = np.linalg.norm(state.fingertip_pos_palm - ref.fingertip_pos_palm, axis=-1)
    return {
        "pen_pos": gaussian_score(np.linalg.norm(state.pen_pos_palm - ref.pen_pos_palm, axis=-1), spec.pen_pos_sigma_m),
        "pen_axis": compute_pen_axis_point_score(
            state.pen_pos_palm, state.pen_axis_palm, ref.pen_pos_palm, ref.pen_axis_palm,
            spec.pen_axis_point_radius_m, spec.pen_axis_sigma_m,
        ),
        "fingertip_pos": gaussian_score(tip_error, spec.fingertip_sigma_m).mean(axis=-1),
        "joint_pos": gaussian_score(joint_error, spec.joint_sigma).mean(axis=-1),
        "action_rate": np.square(state.action - state.prev_action).sum(axis=-1),
        "action_accel": np.square(state.action - 2 * state.prev_action + state.prev_prev_action).sum(axis=-1),
        "torque": np.square(load).sum(axis=-1),
        "torque_excess": np.square(excess).sum(axis=-1),
        "mech_power": np.abs(state.actuator_torque * state.joint_vel).sum(axis=-1),
        "self_collision": np.asarray(state.self_collisions, dtype=np.float64),
    }  # fmt: skip


def compute_rewards(state: PenSpinState, ref: ReferenceFrame, task: PenSpinTaskSpec = DEFAULT_TASK) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Step reward ``(N,)`` and the weighted contribution of each term, both scaled by ``control_dt``."""
    terms = compute_reward_terms(state, ref, task.reward)
    weights = task.reward.weights()
    weighted = {name: task.timing.control_dt * weights[name] * terms[name] for name in task.reward.TERMS}
    return np.sum(list(weighted.values()), axis=0), weighted


# --- Terminations ---------------------------------------------------------------------------------
def compute_terminations(state: PenSpinState, ref: ReferenceFrame, clip_completed, episode_steps, task: PenSpinTaskSpec = DEFAULT_TASK) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Return ``(terminated, truncated, conditions)``. A failure takes precedence over a truncation."""
    limits = task.termination
    finite = np.logical_and.reduce(
        [np.isfinite(a).reshape(len(a), -1).all(axis=1) for a in (
            state.joint_pos, state.joint_vel, state.pen_pos_palm, state.pen_axis_palm,
            state.pen_lin_vel_palm, state.pen_ang_vel_palm,
        )]
    )  # fmt: skip
    with np.errstate(invalid="ignore"):
        fast = (np.abs(state.pen_lin_vel_palm) > limits.max_speed).any(-1) | (np.abs(state.joint_vel) > limits.max_speed).any(-1)
        height = state.pen_pos_palm @ hand.palm_rotation_w()[2]
        conditions = {
            "unstable": ~finite | fast,
            "pen_pos_limit": np.linalg.norm(state.pen_pos_palm - ref.pen_pos_palm, axis=-1) > limits.pen_pos_err_m,
            "pen_axis_limit": pen_axis_error(state.pen_axis_palm, ref.pen_axis_palm) >= limits.pen_axis_err_rad,
            "dropped": height < -limits.drop_below_palm_m,
        }
    terminated = np.logical_or.reduce(list(conditions.values()))
    conditions["clip_completed"] = np.asarray(clip_completed, dtype=bool)
    conditions["time_out"] = np.asarray(episode_steps) >= task.timing.max_episode_steps
    truncated = (conditions["clip_completed"] | conditions["time_out"]) & ~terminated
    return terminated, truncated, conditions
