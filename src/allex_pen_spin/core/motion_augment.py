"""Clip augmentation (velocity-capped time-warp, time-reversal) and scripted synthetic pen-spin clips.

Reuses :class:`PenSpinClip`, :mod:`allex_hand` and :class:`HandPenModel` so every generated clip
obeys ALLEX active joint limits, exact quartic (and linear) distal coupling, URDF joint velocity
limits and low hand-pen / self penetration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

import numpy as np

from .. import paths
from . import allex_hand as hand
from .motion import FRAME_DT, PenSpinClip
from .retarget import HandPenModel
from .rotations import (
    angular_velocity,
    continuous_quats,
    finite_difference,
    matrix_to_quat,
    normalize,
    quat_to_matrix,
    rotvec_to_matrix,
)

# Base orientation with pen local +X shaft along palm +Z (flat in the Y-Z palm plane).
_FLAT_PEN_BASE_ROT: Final = np.array(
    (
        (0.0, 0.0, -1.0),
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
    ),
    dtype=np.float64,
)


def _slerp_quats(q0: np.ndarray, q1: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Vectorized shortest-arc spherical linear interpolation for ``wxyz`` quaternions."""
    q0 = normalize(np.asarray(q0, dtype=np.float64))
    q1 = normalize(np.asarray(q1, dtype=np.float64))
    alpha = np.asarray(alpha, dtype=np.float64)[..., None]

    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)

    near = dot > 0.999995
    theta = np.arccos(np.where(near, 1.0, dot))
    sin_theta = np.sin(theta)
    w0 = np.where(near, 1.0 - alpha, np.sin((1.0 - alpha) * theta) / np.where(near, 1.0, sin_theta))
    w1 = np.where(near, alpha, np.sin(alpha * theta) / np.where(near, 1.0, sin_theta))
    return normalize(w0 * q0 + w1 * q1)


def _smooth_1d(values: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.0 or len(values) < 3:
        return values.copy()
    radius = int(math.ceil(3.0 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.concatenate((np.repeat(values[:1], radius), values, np.repeat(values[-1:], radius)))
    return np.convolve(padded, kernel, mode="valid")


def build_clip_from_trajectory(
    name: str,
    dt: float,
    joint_pos: np.ndarray,
    pen_pos_palm: np.ndarray,
    pen_quat_palm: np.ndarray,
    model: HandPenModel,
) -> PenSpinClip:
    """Assemble a complete :class:`PenSpinClip` with consistent velocities, couplings and fingertips."""
    lower = hand.JOINT_LOWER.astype(np.float32)
    upper = hand.JOINT_UPPER.astype(np.float32)
    q = np.clip(np.asarray(joint_pos, dtype=np.float32), lower, upper)
    p = np.asarray(pen_pos_palm, dtype=np.float32)
    quat = continuous_quats(normalize(np.asarray(pen_quat_palm, dtype=np.float64))).astype(np.float32)

    # Compute velocities from the exact stored float32 trajectories (matching Retargeter.to_clip).
    q_vel = finite_difference(q.astype(np.float64), dt).astype(np.float32)
    p_vel = finite_difference(p.astype(np.float64), dt).astype(np.float32)
    w_vel = angular_velocity(quat.astype(np.float64), dt).astype(np.float32)

    return PenSpinClip(
        name=name,
        dt=float(dt),
        joint_pos=q,
        joint_vel=q_vel,
        passive_joint_pos=hand.eval_coupled_joints(q, "quartic").astype(np.float32),
        passive_joint_pos_linear=hand.eval_coupled_joints(q, "linear").astype(np.float32),
        fingertip_pos_palm=model.fingertip_trajectory(q, "quartic").astype(np.float32),
        fingertip_pos_palm_linear=model.fingertip_trajectory(q, "linear").astype(np.float32),
        pen_pos_palm=p,
        pen_quat_palm=quat,
        pen_lin_vel_palm=p_vel,
        pen_ang_vel_palm=w_vel,
    )


# --- Family A: Augmentations of existing retargeted clips -----------------------------------------
def reverse_clip(clip: PenSpinClip, model: HandPenModel, *, name: str | None = None) -> PenSpinClip:
    """Time-reverse a clip and recompute consistent joint/pen velocities and coupled kinematics."""
    out_name = name or f"{clip.name}_rev"
    return build_clip_from_trajectory(
        name=out_name,
        dt=clip.dt,
        joint_pos=clip.joint_pos[::-1].copy(),
        pen_pos_palm=clip.pen_pos_palm[::-1].copy(),
        pen_quat_palm=clip.pen_quat_palm[::-1].copy(),
        model=model,
    )


def time_warp_clip(
    clip: PenSpinClip,
    speed_factor: float,
    model: HandPenModel,
    *,
    name: str | None = None,
    max_vel_fraction: float = 0.95,
    smooth_sigma: float = 2.0,
) -> PenSpinClip:
    """Time-warp a clip by ``speed_factor`` while capping local speed to stay within URDF velocity limits.

    ``speed_factor < 1.0`` slows down the clip; ``speed_factor > 1.0`` speeds it up wherever active
    joint velocities remain below ``max_vel_fraction * hand.VELOCITY_LIMIT``, smoothly throttling
    around brief peak-speed bursts so zero frames violate rated joint speeds.
    """
    if speed_factor <= 0.0:
        raise ValueError(f"speed_factor must be positive, got {speed_factor}")
    if not 0.0 < max_vel_fraction <= 1.0:
        raise ValueError(f"max_vel_fraction must be in (0, 1], got {max_vel_fraction}")

    src_q = clip.joint_pos.astype(np.float64)
    src_p = clip.pen_pos_palm.astype(np.float64)
    src_quat = continuous_quats(normalize(clip.pen_quat_palm.astype(np.float64)))
    num_src = clip.num_frames
    last_idx = num_src - 1

    # Local instantaneous velocity fraction of URDF limits on each source interval.
    src_vel = np.diff(src_q, axis=0) / clip.dt
    src_frac = np.max(np.abs(src_vel) / hand.VELOCITY_LIMIT, axis=1)

    # Cap local warp speed with a safety margin for float32 rounding.
    safe_limit = max_vel_fraction * 0.97
    local_speed = np.minimum(speed_factor, safe_limit / np.maximum(src_frac, 1e-6))
    # Smooth transitions into throttled intervals without ever raising local_speed above the cap.
    local_speed = np.minimum(local_speed, _smooth_1d(local_speed, smooth_sigma))
    local_speed = np.clip(local_speed, 0.05, speed_factor)

    # Integrate monotonically increasing source frame coordinates tau[k].
    taus = [0.0]
    t = 0.0
    while t < last_idx - 1e-9:
        i0 = min(int(math.floor(t)), last_idx - 1)
        step = float(local_speed[i0])
        t_candidate = min(t + step, float(last_idx))
        # Ensure we do not step over a slower interval faster than its safe cap.
        i1 = min(int(math.floor(t_candidate)), last_idx - 1)
        span_min = float(local_speed[i0 : i1 + 1].min())
        t_next = min(t + span_min, float(last_idx))
        if last_idx - t_next < 0.25 * span_min and t_next < last_idx:
            # Check whether stretching straight to last_idx stays safe; otherwise take one more step.
            if (last_idx - t) <= float(local_speed[i0:].min()) * 1.01:
                t_next = float(last_idx)
        taus.append(t_next)
        t = t_next

    tau = np.asarray(taus, dtype=np.float64)
    idx0 = np.clip(np.floor(tau).astype(np.int64), 0, last_idx - 1)
    idx1 = idx0 + 1
    alpha = np.clip(tau - idx0, 0.0, 1.0)

    warped_q = (1.0 - alpha[:, None]) * src_q[idx0] + alpha[:, None] * src_q[idx1]
    warped_p = (1.0 - alpha[:, None]) * src_p[idx0] + alpha[:, None] * src_p[idx1]
    warped_quat = _slerp_quats(src_quat[idx0], src_quat[idx1], alpha)

    tag = f"{int(round(speed_factor * 100)):03d}"
    out_name = name or f"{clip.name}_spd{tag}"
    return build_clip_from_trajectory(
        name=out_name,
        dt=clip.dt,
        joint_pos=warped_q,
        pen_pos_palm=warped_p,
        pen_quat_palm=warped_quat,
        model=model,
    )


# --- Family B: Scripted synthetic continuous looping pen-spin clips -------------------------------
@dataclass(frozen=True)
class SyntheticSpinSpec:
    """Analytic specification of a continuous looping pen-spin clip about any 3D axis in palm frame."""

    direction: int = 1  # +1 CCW / -1 CW by right-hand rule around ``axis_palm``
    revolutions: int = 4
    period_s: float = 2.0  # Seconds per full 360-degree revolution (~3.14 rad/s)
    dt: float = FRAME_DT
    axis_palm: tuple[float, float, float] = (1.0, 0.0, 0.0)  # Spin axis in R_Palm_Link frame
    pen_center_palm: tuple[float, float, float] = (0.043, 0.000, -0.074)
    pen_orbit_amp_m: tuple[float, float, float] = (0.0020, 0.0045, 0.0035)
    pen_tilt_amp_rad: float = 0.055  # Slight smooth nutation out of the commanded spin plane
    retract_clearance_m: float = 0.015
    speed_limit_fraction: float = 0.75
    lm_iterations: int = 28

    def __post_init__(self) -> None:
        if self.direction not in (-1, 1):
            raise ValueError(f"direction must be +1 or -1, got {self.direction}")
        if self.revolutions < 1:
            raise ValueError(f"revolutions must be >= 1, got {self.revolutions}")
        if self.period_s <= 0.0 or self.dt <= 0.0:
            raise ValueError("period_s and dt must be positive")
        axis = np.asarray(self.axis_palm, dtype=np.float64)
        if axis.shape != (3,) or not np.isfinite(axis).all() or float(np.linalg.norm(axis)) < 1e-6:
            raise ValueError(f"axis_palm must be a finite non-zero 3-vector, got {self.axis_palm}")

    @property
    def unit_axis_palm(self) -> np.ndarray:
        axis = np.asarray(self.axis_palm, dtype=np.float64)
        return axis / float(np.linalg.norm(axis))

    @property
    def target_omega_palm(self) -> np.ndarray:
        """Nominal right-hand-rule angular velocity vector (rad/s) in ``R_Palm_Link`` frame."""
        return (self.direction * (2.0 * math.pi / self.period_s)) * self.unit_axis_palm

    @property
    def frames_per_rev(self) -> int:
        # Even frame count enables exact 2-frame pairing for the periodic block-pentadiagonal solver.
        return max(16, 2 * int(round(self.period_s / (2.0 * self.dt))))


def _rotation_from_x_to_axis(unit_axis: np.ndarray) -> np.ndarray:
    """Minimal rotation matrix in SO(3) mapping ``(1, 0, 0)`` onto ``unit_axis``."""
    u = normalize(np.asarray(unit_axis, dtype=np.float64))
    e_x = np.array((1.0, 0.0, 0.0), dtype=np.float64)
    cross = np.cross(e_x, u)
    sine = float(np.linalg.norm(cross))
    cosine = float(np.dot(e_x, u))
    if sine < 1e-10:
        return np.eye(3, dtype=np.float64) if cosine >= 0.0 else np.diag((-1.0, 1.0, -1.0))
    angle = math.atan2(sine, cosine)
    return rotvec_to_matrix(angle * (cross / sine))


# Nominal fingertip home locations in R_Palm_Link frame (Thumb, Index, Middle, Ring, Little).
# Positioned around the pen cradle center (0.043, 0.000, -0.074) within each ALLEX finger's reach.
_FINGER_HOME_PALM: Final = np.array(
    (
        (0.032, -0.025, -0.068),  # Thumb
        (0.034, -0.032, -0.095),  # Index
        (0.044, -0.009, -0.088),  # Middle
        (0.048, 0.014, -0.074),  # Ring
        (0.046, 0.032, -0.062),  # Little
    ),
    dtype=np.float64,
)

# Staggered half-turn contact phases (in radians over 2*theta) and duty cycles so >=2 fingers
# continuously support & drive the pen while the remaining fingers retract and reset underneath.
_FINGER_PHASE_OFFSET: Final = np.array((0.0, 2.2, 0.4, 3.54, 1.4), dtype=np.float64)
_FINGER_CONTACT_DUTY: Final = np.array((0.58, 0.56, 0.66, 0.66, 0.54), dtype=np.float64)


def _smooth_duty_weight(phase: np.ndarray, center: float, duty: float) -> np.ndarray:
    """Smooth C1 periodic window in [0, 1] centered at ``center`` with fraction ``duty`` active."""
    delta = np.angle(np.exp(1j * (phase - center)))  # wrapped to [-pi, pi]
    half_width = math.pi * duty
    edge = 0.28 * math.pi
    inner = max(0.0, half_width - 0.5 * edge)
    dist = np.abs(delta)
    u = np.clip((dist - inner) / max(edge, 1e-6), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(math.pi * u))


def _analytic_spin_period(spec: SyntheticSpinSpec, pen_radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate one periodic revolution of pen poses and alternating 5-finger pad targets.

    Supports arbitrary 3D spin axes via ``spec.axis_palm``; reduces identically to palm-normal
    spinning when ``axis_palm == (1, 0, 0)``.
    Returns ``(pen_pos, pen_rot, tip_targets, contact_weights)`` over ``T = frames_per_rev`` frames.
    """
    n = spec.frames_per_rev
    u = np.arange(n, dtype=np.float64) / n  # [0, 1) strictly periodic
    theta = spec.direction * 2.0 * math.pi * u
    phase2 = 2.0 * math.pi * 2.0 * u  # 2 cycles per full revolution (pi-symmetric pen)

    u_hat = spec.unit_axis_palm
    r_align = _rotation_from_x_to_axis(u_hat)
    # Palmar-outward spin-plane normal so finger push/retract always stays on the palmar side.
    u_palm = u_hat if u_hat[0] >= 0.0 else -u_hat

    center = np.asarray(spec.pen_center_palm, dtype=np.float64)
    amp = np.asarray(spec.pen_orbit_amp_m, dtype=np.float64)
    orbit_local = np.stack(
        (
            amp[0] * np.cos(phase2),
            amp[1] * np.sin(phase2) * spec.direction,
            amp[2] * np.cos(phase2 + 0.5 * math.pi),
        ),
        axis=-1,
    )
    pen_pos = center[None, :] + orbit_local @ r_align.T

    # Pure rotation around local +X + slight smooth nutation tilt, then rotated onto u_hat.
    yaw_vec = np.zeros((n, 3), dtype=np.float64)
    yaw_vec[:, 0] = theta
    r_yaw = rotvec_to_matrix(yaw_vec)

    tilt_vec = np.stack(
        (
            np.zeros(n, dtype=np.float64),
            spec.pen_tilt_amp_rad * np.sin(phase2),
            spec.pen_tilt_amp_rad * np.cos(phase2) * spec.direction,
        ),
        axis=-1,
    )
    r_tilt = rotvec_to_matrix(tilt_vec)
    pen_rot_local = r_tilt @ r_yaw @ _FLAT_PEN_BASE_ROT
    pen_rot = np.einsum("ij,njk->nik", r_align, pen_rot_local)
    pen_axis = normalize(pen_rot[..., :, 0])  # (n, 3)

    tip_targets = np.empty((n, 5, 3), dtype=np.float64)
    contact_weights = np.empty((n, 5), dtype=np.float64)
    omega_dir = float(spec.direction) * u_hat
    is_palm_normal = float(np.linalg.norm(u_palm - np.array((1.0, 0.0, 0.0)))) < 1e-10

    for f in range(5):
        home = _FINGER_HOME_PALM[f]
        # Nearest point along the rotating pen shaft to finger f's natural workspace.
        rel = home[None, :] - pen_pos
        s = np.clip(np.sum(rel * pen_axis, axis=-1), -0.068, 0.068)
        # During the active stroke, bias lever arm slightly outward so fingers exert clean spin torque.
        s_signed = np.where(np.abs(s) < 0.012, np.where(s >= 0.0, 0.012, -0.012), s)
        shaft_pt = pen_pos + s[:, None] * pen_axis

        # Local tangential motion of the shaft at lever s_signed under spin omega_dir.
        tang = np.cross(omega_dir[None, :], s_signed[:, None] * pen_axis)
        tang_norm = np.linalg.norm(tang, axis=-1, keepdims=True)
        tang_hat = tang / np.maximum(tang_norm, 1e-6)

        # Contact target sits on the palmar (-u_palm) and pushing (-tang_hat) side of the pen cylinder.
        # Note: ALLEX fingertip sites lie ON the fingertip pad surface, so radius = pen_radius touches cleanly.
        push_normal = normalize(-0.88 * u_palm[None, :] - 0.47 * tang_hat)
        contact_pt = shaft_pt + (pen_radius + 0.0005) * push_normal
        # Blend gently toward home in the plane perpendicular to u_palm so fingers never over-stretch.
        home_delta = home[None, :] - contact_pt
        home_in_plane = home_delta - np.sum(home_delta * u_palm[None, :], axis=-1, keepdims=True) * u_palm[None, :]
        contact_pt = contact_pt + 0.35 * home_in_plane

        # Retract target drops cleanly below the pen (-u_palm) and resets toward home + slight trailing arc.
        if is_palm_normal:
            retract_pt = np.empty_like(contact_pt)
            retract_pt[:, 0] = pen_pos[:, 0] - (pen_radius + spec.retract_clearance_m)
            retract_pt[:, 1:] = home[None, 1:] - 0.006 * tang_hat[:, 1:]
        else:
            retract_lat = home[None, :] - 0.006 * tang_hat - shaft_pt
            retract_in_plane = retract_lat - np.sum(retract_lat * u_palm[None, :], axis=-1, keepdims=True) * u_palm[None, :]
            retract_pt = shaft_pt + retract_in_plane - (pen_radius + spec.retract_clearance_m) * u_palm[None, :]

        # Phase-modulated alternating contact duty cycle, synced with 2*theta.
        phase_f = phase2 if spec.direction > 0 else (-phase2)
        w = _smooth_duty_weight(phase_f, float(_FINGER_PHASE_OFFSET[f]), float(_FINGER_CONTACT_DUTY[f]))
        contact_weights[:, f] = w
        tip_targets[:, f, :] = w[:, None] * contact_pt + (1.0 - w[:, None]) * retract_pt

    return pen_pos, pen_rot, tip_targets, contact_weights


def _solve_periodic_pentadiagonal(
    hessians: np.ndarray,
    gradient: np.ndarray,
    vel_w: np.ndarray,
    acc_w: np.ndarray,
    speed_w: np.ndarray,
    free: np.ndarray,
    damping: float,
) -> np.ndarray:
    """Solve the periodic block-pentadiagonal Gauss-Newton system in pure NumPy.

    Pairs adjacent frames into ``M = T // 2`` blocks of size ``2d`` so the system becomes periodic
    block-tridiagonal, then solves it exactly via one batched block-Thomas sweep plus a ``4d x 4d``
    Woodbury correction for the wrap-around block coupling pair ``M - 1`` to pair ``0``.
    """
    n_frames, d = gradient.shape
    if n_frames % 2 != 0:
        raise ValueError(f"Periodic pentadiagonal solver requires an even frame count, got {n_frames}")

    link = vel_w[None, :] + speed_w  # (T, d), coupling between t and (t + 1) % T
    a = acc_w  # (d,)

    diag_smooth = link + np.roll(link, 1, axis=0) + 6.0 * a[None, :]
    first = -(link + 4.0 * a[None, :])  # coupling (t, (t + 1) % T)
    second = np.broadcast_to(a[None, :], (n_frames, d)).copy()  # coupling (t, (t + 2) % T)

    mask = free.astype(np.float64)
    first *= mask * np.roll(mask, -1, axis=0)
    second *= mask * np.roll(mask, -2, axis=0)

    diag_idx = np.arange(d)
    blocks = hessians * (mask[:, :, None] * mask[:, None, :])
    blocks[:, diag_idx, diag_idx] += (
        diag_smooth * (1.0 + damping) + damping * blocks[:, diag_idx, diag_idx]
    ) * mask + (1.0 - mask)

    pairs = n_frames // 2
    b = 2 * d
    main = np.zeros((pairs, b, b), dtype=np.float64)
    main[:, :d, :d] = blocks[0::2]
    main[:, d:, d:] = blocks[1::2]
    main[:, diag_idx, d + diag_idx] = first[0::2]
    main[:, d + diag_idx, diag_idx] = first[0::2]

    upper = np.zeros((pairs, b, b), dtype=np.float64)  # From pair k to pair (k + 1) % pairs.
    upper[:, diag_idx, diag_idx] = second[0::2]
    upper[:, d + diag_idx, diag_idx] = first[1::2]
    upper[:, d + diag_idx, d + diag_idx] = second[1::2]

    # Separate the periodic wrap-around block W = upper[-1] (couples pair M-1 to pair 0).
    wrap = upper[-1].copy()
    rhs_vec = (-gradient * mask).reshape(pairs, b)

    # Solve open block-tridiagonal A_open @ [y, Z0, Z1] = [rhs, E0, E_{M-1}] in one sweep.
    num_rhs = 1 + 2 * b
    sol = np.zeros((pairs, b, num_rhs), dtype=np.float64)
    sol[:, :, 0] = rhs_vec
    sol[0, :, 1 : 1 + b] = np.eye(b)
    sol[-1, :, 1 + b :] = np.eye(b)

    factor = np.empty((pairs - 1, b, b), dtype=np.float64)
    cur_main = main[0].copy()
    for k in range(pairs):
        if k > 0:
            cur_main = main[k] - upper[k - 1].T @ factor[k - 1]
            sol[k] -= upper[k - 1].T @ sol[k - 1]
        if k < pairs - 1:
            combined = np.linalg.solve(cur_main, np.hstack((upper[k], sol[k])))
            factor[k] = combined[:, :b]
            sol[k] = combined[:, b:]
        else:
            sol[k] = np.linalg.solve(cur_main, sol[k])
    for k in range(pairs - 2, -1, -1):
        sol[k] -= factor[k] @ sol[k + 1]

    y = sol[:, :, 0]
    z = sol[:, :, 1:]  # (pairs, b, 2b)

    # Exact Woodbury update: A = A_open + V M_wrap V^T, solve (I + V^T Z M_wrap) u = V^T y.
    m_wrap = np.zeros((2 * b, 2 * b), dtype=np.float64)
    m_wrap[:b, b:] = wrap.T
    m_wrap[b:, :b] = wrap

    vt_y = np.concatenate((y[0], y[-1]))
    vt_z = np.concatenate((z[0], z[-1]), axis=0)  # (2b, 2b)
    u = np.linalg.solve(np.eye(2 * b) + vt_z @ m_wrap, vt_y)
    correction = np.einsum("pij,j->pi", z, m_wrap @ u)
    return (y - correction).reshape(n_frames, d)


def generate_synthetic_spin_clip(
    name: str,
    spec: SyntheticSpinSpec = SyntheticSpinSpec(),
    model: HandPenModel | None = None,
    scene: Path = paths.PEN_SCENE_MJCF,
    axis_palm: tuple[float, float, float] | None = None,
) -> PenSpinClip:
    """Construct a smooth, continuous looping synthetic pen-spin clip via ALLEX 15+5 kinematics.

    Solves a periodic Gauss-Newton / Levenberg-Marquardt trajectory over one complete revolution
    using MuJoCo fingertip Jacobians, exact quartic coupling gradients, hand-pen collision distance
    barriers, hand self-penetration barriers, and URDF joint velocity limits, then tiles the exact
    periodic loop for ``spec.revolutions`` full turns.

    Pass ``axis_palm`` (defaulting to ``spec.axis_palm``, i.e. ``(1.0, 0.0, 0.0)``) to synthesize
    tilted-axis 3D spins in the ``R_Palm_Link`` frame.
    """
    if axis_palm is not None:
        spec = replace(spec, axis_palm=axis_palm)
    hand_model = model if model is not None else HandPenModel(scene)
    pen_pos_rev, pen_rot_rev, tip_targets, contact_weights = _analytic_spin_period(spec, hand_model.pen_radius)
    n_frames = len(pen_pos_rev)

    # Tip site parent bodies for fast fingertip Jacobians.
    tip_bodies = [int(hand_model.model.site_bodyid[s]) for s in hand_model.tip_sites]
    distal_links = {3 * f + 2 for f in range(5)}

    lower = hand.JOINT_LOWER.astype(np.float64)
    upper = hand.JOINT_UPPER.astype(np.float64)
    rest_pose = hand.DEFAULT_JOINT_POS.astype(np.float64)

    # Residual scales
    tip_scale_contact = 0.0045  # m
    tip_scale_retract = 0.010  # m
    contact_pull_scale = 0.0025  # m
    penetration_scale = 0.00025  # m
    self_pen_scale = 0.00045  # m
    rest_scale = 1.4  # rad
    vel_w = np.full(hand.NUM_ACTIVE, (1.0 / 0.09) ** 2, dtype=np.float64)
    acc_w = np.full(hand.NUM_ACTIVE, (1.0 / 0.018) ** 2, dtype=np.float64)
    speed_penalty_w = (1.0 / 0.002) ** 2
    step_limit = spec.speed_limit_fraction * hand.VELOCITY_LIMIT * spec.dt

    def frame_linearize(t: int, q: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        hand_model.set_state(q, pen_pos_rev[t], pen_rot_rev[t])
        grad = np.zeros(hand.NUM_ACTIVE, dtype=np.float64)
        hess = np.zeros((hand.NUM_ACTIVE, hand.NUM_ACTIVE), dtype=np.float64)
        cost = 0.0

        # 1. Fingertip target tracking (tight during contact/push, softer during retract).
        tip_world = hand_model.data.site_xpos[hand_model.tip_sites]
        tips_palm = hand_model.to_palm(tip_world)
        for f in range(5):
            w = float(contact_weights[t, f])
            scale = tip_scale_contact * w + tip_scale_retract * (1.0 - w)
            err = (tips_palm[f] - tip_targets[t, f]) / scale
            jac = hand_model.jacobian(tip_bodies[f], tip_world[f]) / scale
            cost += float(err @ err)
            grad += jac.T @ err
            hess += jac.T @ jac

        # 2. Exact MuJoCo pen-hand penetration barrier + active-finger contact closeness.
        nearest_distal: dict[int, tuple] = {}
        for geom, dist, on_hand, on_pen in hand_model.pen_distances(0.028):
            link = hand_model.geom_link.get(geom)
            if link in distal_links and (link not in nearest_distal or dist < nearest_distal[link][1]):
                nearest_distal[link] = (geom, dist, on_hand, on_pen)
            if dist < 0.0:
                row = hand_model.distance_gradient(geom, dist, on_hand, on_pen)
                if row is not None:
                    j_q = row[: hand.NUM_ACTIVE]
                    inv_s2 = 1.0 / (penetration_scale**2)
                    cost += (dist / penetration_scale) ** 2
                    grad += dist * inv_s2 * j_q
                    hess += inv_s2 * np.outer(j_q, j_q)

        for link, query in nearest_distal.items():
            f = link // 3
            w = float(contact_weights[t, f])
            if query[1] > 0.0 and w > 0.65:
                row = hand_model.distance_gradient(*query)
                if row is not None:
                    j_q = row[: hand.NUM_ACTIVE]
                    eff_w = (w - 0.65) / 0.35
                    inv_s2 = eff_w / (contact_pull_scale**2)
                    cost += eff_w * (query[1] / contact_pull_scale) ** 2
                    grad += query[1] * inv_s2 * j_q
                    hess += inv_s2 * np.outer(j_q, j_q)

        # 3. Hand self-penetration barrier.
        for depth, row in hand_model.self_penetrations():
            j_q = row[: hand.NUM_ACTIVE]
            inv_s2 = 1.0 / (self_pen_scale**2)
            cost += (depth / self_pen_scale) ** 2
            grad += depth * inv_s2 * j_q
            hess += inv_s2 * np.outer(j_q, j_q)

        # 4. Gentle posture prior near ALLEX ready grasp to keep nullspace natural.
        prior_err = (q - rest_pose) / rest_scale
        cost += float(prior_err @ prior_err)
        grad += prior_err / rest_scale
        hess[np.diag_indices(hand.NUM_ACTIVE)] += 1.0 / (rest_scale**2)
        return cost, grad, hess

    def periodic_smoothness(q_traj: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        vel = np.roll(q_traj, -1, axis=0) - q_traj
        acc = np.roll(q_traj, -2, axis=0) - 2.0 * np.roll(q_traj, -1, axis=0) + q_traj
        dv = vel_w[None, :] * vel
        da = acc_w[None, :] * acc

        grad = np.zeros_like(q_traj)
        grad -= dv
        grad += np.roll(dv, 1, axis=0)
        grad += da
        grad -= 2.0 * np.roll(da, 1, axis=0)
        grad += np.roll(da, 2, axis=0)
        cost = float(np.sum(dv * vel) + np.sum(da * acc))

        excess = np.sign(vel) * np.maximum(np.abs(vel) - step_limit[None, :], 0.0)
        cost += float(np.sum(speed_penalty_w * excess**2))
        sp_g = speed_penalty_w * excess
        grad -= sp_g
        grad += np.roll(sp_g, 1, axis=0)
        speed_w = np.where(excess != 0.0, speed_penalty_w, 0.0)
        return cost, grad, speed_w

    # Warm start: solve per-frame damped IK sequentially around the loop.
    q_traj = np.tile(rest_pose, (n_frames, 1))
    q_cur = rest_pose.copy()
    for t in range(n_frames):
        for _ in range(18 if t == 0 else 4):
            _, g, h = frame_linearize(t, q_cur)
            if t > 0:
                g = g + vel_w * (q_cur - q_traj[t - 1])
                h = h + np.diag(vel_w)
            free = ~(((q_cur <= lower) & (g > 0.0)) | ((q_cur >= upper) & (g < 0.0)))
            if np.any(free):
                damped = h[np.ix_(free, free)] + 2e-2 * np.diag(np.maximum(np.diag(h)[free], 1e-6))
                step = np.zeros(hand.NUM_ACTIVE, dtype=np.float64)
                step[free] = -np.linalg.solve(damped, g[free])
                scale = min(1.0, 0.25 / max(float(np.abs(step).max()), 1e-9))
                q_cur = np.clip(q_cur + scale * step, lower, upper)
        q_traj[t] = q_cur

    # Whole-period periodic Levenberg-Marquardt refinement.
    def evaluate(cand: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        per_frame = [frame_linearize(t, cand[t]) for t in range(n_frames)]
        sm_cost, sm_grad, sp_w = periodic_smoothness(cand)
        total_cost = sum(item[0] for item in per_frame) + sm_cost
        total_grad = np.array([item[1] for item in per_frame]) + sm_grad
        hessians = np.array([item[2] for item in per_frame])
        return total_cost, total_grad, hessians, sp_w

    cost, grad, hessians, speed_w = evaluate(q_traj)
    damping = 1e-2
    for _ in range(spec.lm_iterations):
        free = ~(((q_traj <= lower[None, :]) & (grad > 0.0)) | ((q_traj >= upper[None, :]) & (grad < 0.0)))
        step = _solve_periodic_pentadiagonal(hessians, grad, vel_w, acc_w, speed_w, free, damping)
        cand = np.clip(q_traj + np.clip(step, -0.2, 0.2), lower[None, :], upper[None, :])
        new_eval = evaluate(cand)
        if new_eval[0] < cost:
            rel_gain = (cost - new_eval[0]) / max(cost, 1e-9)
            q_traj, (cost, grad, hessians, speed_w) = cand, new_eval
            damping = max(damping / 4.0, 1e-6)
            if rel_gain < 1e-4:
                break
        else:
            damping *= 8.0
            if damping > 1e4:
                break

    # Tile for spec.revolutions full turns (+1 closing frame so the last frame equals frame 0).
    tiled_q = np.concatenate((np.tile(q_traj, (spec.revolutions, 1)), q_traj[:1]), axis=0)
    tiled_p = np.concatenate((np.tile(pen_pos_rev, (spec.revolutions, 1)), pen_pos_rev[:1]), axis=0)
    # Tile quaternions via rotation matrices so continuous_quats stays seamless across 2*pi wraps.
    tiled_rot = np.concatenate((np.tile(pen_rot_rev, (spec.revolutions, 1, 1)), pen_rot_rev[:1]), axis=0)
    tiled_quat = continuous_quats(matrix_to_quat(tiled_rot))

    return build_clip_from_trajectory(
        name=name,
        dt=spec.dt,
        joint_pos=tiled_q,
        pen_pos_palm=tiled_p,
        pen_quat_palm=tiled_quat,
        model=hand_model,
    )


def measure_clip_diagnostics(
    clip: PenSpinClip,
    model: HandPenModel,
    *,
    axis_palm: tuple[float, float, float] = (1.0, 0.0, 0.0),
) -> dict[str, float]:
    """Measure standalone geometric and kinematic quality metrics for any clip."""
    pen_rot = quat_to_matrix(clip.pen_quat_palm)
    penetration = np.zeros(clip.num_frames, dtype=np.float64)
    self_pen = np.zeros(clip.num_frames, dtype=np.float64)
    touching = np.zeros(clip.num_frames, dtype=np.int32)
    touch_m = 0.002

    for frame in range(clip.num_frames):
        model.set_state(clip.joint_pos[frame].astype(np.float64), clip.pen_pos_palm[frame], pen_rot[frame])
        link_min: dict[int, float] = {}
        for geom, dist, _, _ in model.pen_distances(0.03):
            if dist < 0.0:
                penetration[frame] = max(penetration[frame], -dist)
            link = model.geom_link.get(geom)
            if link is not None:
                link_min[link] = min(link_min.get(link, 0.03), dist)
        touching[frame] = sum(1 for d in link_min.values() if d < touch_m)
        self_pen[frame] = max((-depth for depth, _ in model.self_penetrations()), default=0.0)

    speed_frac = np.abs(clip.joint_vel) / hand.VELOCITY_LIMIT
    axis = pen_rot[..., :, 0]
    axis_travel_rev = float(np.degrees(np.linalg.norm(np.diff(axis, axis=0), axis=1)).sum() / 360.0)
    omega = clip.pen_ang_vel_palm.astype(np.float64)
    mean_omega = omega.mean(axis=0)
    u_ref = normalize(np.asarray(axis_palm, dtype=np.float64))
    mean_omega_axis = float(np.dot(mean_omega, u_ref))
    mean_abs_axis_plane_sin = float(np.abs(np.sum(axis * u_ref[None, :], axis=-1)).mean())
    # Check joint limits and quartic coupling consistency.
    lower_margin = float((clip.joint_pos - hand.JOINT_LOWER).min())
    upper_margin = float((hand.JOINT_UPPER - clip.joint_pos).min())
    coupling_err = float(np.abs(clip.passive_joint_pos - hand.eval_coupled_joints(clip.joint_pos, "quartic")).max())

    return {
        "frames": int(clip.num_frames),
        "duration_s": float((clip.num_frames - 1) * clip.dt),
        "pen_penetration_mm_p99": float(1e3 * np.quantile(penetration, 0.99)),
        "pen_penetration_mm_max": float(1e3 * penetration.max()),
        "hand_self_penetration_mm_p99": float(1e3 * np.quantile(self_pen, 0.99)),
        "hand_self_penetration_mm_max": float(1e3 * self_pen.max()),
        "frames_with_contact": float((touching >= 1).mean()),
        "frames_with_two_or_more_links": float((touching >= 2).mean()),
        "pen_axis_travel_rev": axis_travel_rev,
        "mean_spin_omega_x_rad_s": float(mean_omega[0]),
        "mean_spin_omega_y_rad_s": float(mean_omega[1]),
        "mean_spin_omega_z_rad_s": float(mean_omega[2]),
        "mean_spin_omega_norm_rad_s": float(np.linalg.norm(mean_omega)),
        "mean_spin_omega_axis_rad_s": mean_omega_axis,
        "mean_abs_plane_sin": float(np.abs(axis[:, 0]).mean()),
        "mean_abs_axis_plane_sin": mean_abs_axis_plane_sin,
        "joint_speed_max_rad_s": float(np.abs(clip.joint_vel).max()),
        "joint_speed_max_fraction_of_limit": float(speed_frac.max()),
        "joint_limit_min_margin_rad": float(min(lower_margin, upper_margin)),
        "quartic_coupling_max_err_rad": coupling_err,
    }
