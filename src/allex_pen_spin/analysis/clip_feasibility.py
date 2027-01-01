"""Physical feasibility verifier for ALLEX pen-spinning reference clips.

Audits geometric penetration, contact support, airborne streaks, linear acceleration,
URDF velocity margins, palm height, and cradle-pocket reachability for any
:class:`~allex_pen_spin.core.motion.PenSpinClip` or :class:`~allex_pen_spin.core.motion.PenSpinMotionLibrary`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Final

import numpy as np

from .. import paths
from ..core import allex_hand as hand
from ..core.motion import PenSpinClip
from ..core.retarget import HandPenModel
from ..core.rotations import normalize, quat_to_matrix


@dataclass(frozen=True)
class FeasibilityThresholds:
    """Configurable acceptance thresholds for clip physical feasibility."""

    pen_pen_max_mm: float = 2.0
    self_pen_max_mm: float = 2.0
    max_zero_contact_frac: float = 0.005
    max_airborne_streak: int = 2
    max_pen_acc_m_s2: float = 20.0
    max_pen_acc_reversed_m_s2: float = 12.0
    max_vel_frac: float = 0.98
    min_height_mm: float = 0.0
    max_ready_median_mm: float = 42.0
    contact_distance_m: float = 0.0025
    upward_normal_cos: float = 0.2


DEFAULT_FEASIBILITY_THRESHOLDS: Final = FeasibilityThresholds()
SYNTHETIC_FEASIBILITY_THRESHOLDS: Final = FeasibilityThresholds(
    pen_pen_max_mm=0.8,
    max_ready_median_mm=14.0,
)


@dataclass(frozen=True)
class ClipFeasibilityReport:
    """Full physical feasibility audit metrics and pass/fail verdict for a single clip."""

    name: str
    frames: int
    duration_s: float
    pen_penetration_mm_max: float
    pen_penetration_mm_p99: float
    self_penetration_mm_max: float
    self_penetration_mm_p99: float
    zero_contact_frac: float
    one_or_fewer_contact_frac: float
    two_or_more_contact_frac: float
    max_airborne_streak: int
    no_upward_support_frac: float
    pen_lin_acc_max_m_s2: float
    joint_vel_max_frac: float
    pen_dist_from_ready_median_mm: float
    pen_dist_from_ready_max_mm: float
    min_height_mm: float
    mean_omega_palm: tuple[float, float, float]
    mean_omega_axis_rad_s: float | None
    is_reversed: bool
    is_synthetic: bool
    feasible: bool
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["mean_omega_palm"] = list(self.mean_omega_palm)
        payload["reasons"] = list(self.reasons)
        return payload


def _max_true_streak(mask: np.ndarray) -> int:
    """Longest contiguous run of ``True`` entries in a 1D boolean array."""
    best = 0
    current = 0
    for flag in np.asarray(mask, dtype=bool):
        if flag:
            current += 1
            if current > best:
                best = current
        else:
            current = 0
    return best


def audit_clip_feasibility(
    clip: PenSpinClip,
    model: HandPenModel | None = None,
    *,
    axis_palm: Sequence[float] | np.ndarray | None = None,
    thresholds: FeasibilityThresholds | None = None,
    is_reversed: bool | None = None,
    is_synthetic: bool | None = None,
) -> ClipFeasibilityReport:
    """Audit the physical feasibility of a single :class:`PenSpinClip`.

    When ``thresholds`` is omitted, synthetic clips (``clip.name.startswith("synth_")`` or
    ``is_synthetic=True``) are evaluated against :data:`SYNTHETIC_FEASIBILITY_THRESHOLDS` and
    other clips against :data:`DEFAULT_FEASIBILITY_THRESHOLDS`.
    """
    hand_model = model if model is not None else HandPenModel(paths.PEN_SCENE_MJCF)
    inferred_synthetic = clip.name.startswith("synth_") if is_synthetic is None else bool(is_synthetic)
    inferred_reversed = (
        (clip.name.endswith("_rev") and not inferred_synthetic)
        if is_reversed is None
        else bool(is_reversed)
    )
    limits = (
        thresholds
        if thresholds is not None
        else (SYNTHETIC_FEASIBILITY_THRESHOLDS if inferred_synthetic else DEFAULT_FEASIBILITY_THRESHOLDS)
    )

    n_frames = clip.num_frames
    pen_pos = clip.pen_pos_palm.astype(np.float64)
    pen_vel = clip.pen_lin_vel_palm.astype(np.float64)
    pen_rot = quat_to_matrix(clip.pen_quat_palm.astype(np.float64))
    pen_axis = normalize(pen_rot[..., :, 0])
    joint_pos = clip.joint_pos.astype(np.float64)
    joint_vel = clip.joint_vel.astype(np.float64)

    up_palm = hand.palm_rotation_w()[2]  # World +Z expressed in R_Palm_Link frame.
    ready_pos = np.asarray(hand.READY_PEN_POS_PALM, dtype=np.float64)

    pen_penetration = np.zeros(n_frames, dtype=np.float64)
    self_penetration = np.zeros(n_frames, dtype=np.float64)
    contact_counts = np.zeros(n_frames, dtype=np.int32)
    no_upward_support = np.zeros(n_frames, dtype=bool)
    query_limit = max(0.03, limits.contact_distance_m + 0.005)
    contact_thresh = limits.contact_distance_m

    for frame in range(n_frames):
        hand_model.set_state(joint_pos[frame], pen_pos[frame], pen_rot[frame])
        link_min: dict[int, float] = {}
        has_upward_support = False

        for geom, dist, on_hand, on_pen in hand_model.pen_distances(query_limit):
            if dist < 0.0:
                pen_penetration[frame] = max(pen_penetration[frame], -dist)
            link = hand_model.geom_link.get(geom)
            if link is not None:
                prev = link_min.get(link)
                if prev is None or dist < prev:
                    link_min[link] = dist
            if dist < contact_thresh:
                delta_palm = hand_model.palm_rot.T @ (on_pen - on_hand)
                delta_norm = float(np.linalg.norm(delta_palm))
                if delta_norm > 1e-7:
                    # Outward push normal from hand toward pen (accounts for mj_geomDistance inversion when dist < 0).
                    push_dir = (delta_palm / delta_norm) * (1.0 if dist >= 0.0 else -1.0)
                else:
                    # Exact surface contact fallback: inward radial direction from pen surface to shaft axis.
                    rel = hand_model.to_palm(on_pen) - pen_pos[frame]
                    radial = rel - float(np.dot(rel, pen_axis[frame])) * pen_axis[frame]
                    rad_norm = float(np.linalg.norm(radial))
                    push_dir = (-radial / rad_norm) if rad_norm > 1e-7 else np.zeros(3, dtype=np.float64)
                if float(np.dot(push_dir, up_palm)) > limits.upward_normal_cos:
                    has_upward_support = True

        n_contacts = sum(1 for d in link_min.values() if d < contact_thresh)
        contact_counts[frame] = n_contacts
        if n_contacts < 2 and not has_upward_support:
            no_upward_support[frame] = True
        self_penetration[frame] = max((-depth for depth, _ in hand_model.self_penetrations()), default=0.0)

    # Linear acceleration of pen CoM (check both second finite difference of position and velocity derivative).
    acc_pos = (
        float(np.linalg.norm(np.diff(pen_pos, n=2, axis=0) / (clip.dt**2), axis=-1).max())
        if n_frames >= 3
        else 0.0
    )
    acc_vel = (
        float(np.linalg.norm(np.diff(pen_vel, axis=0)[:-1] / clip.dt, axis=-1).max())
        if n_frames >= 3
        else float(np.linalg.norm(np.diff(pen_vel, axis=0) / clip.dt, axis=-1).max())
    )
    pen_lin_acc_max = max(acc_pos, acc_vel)

    # Active joint speed fraction against URDF limits (check stored velocity and finite difference).
    vel_frac_stored = float((np.abs(joint_vel) / hand.VELOCITY_LIMIT).max())
    vel_frac_diff = float((np.abs(np.diff(joint_pos, axis=0) / clip.dt) / hand.VELOCITY_LIMIT).max())
    joint_vel_max_frac = max(vel_frac_stored, vel_frac_diff)

    ready_dist_mm = np.linalg.norm(pen_pos - ready_pos[None, :], axis=-1) * 1e3
    height_mm = (pen_pos @ up_palm) * 1e3

    pen_pen_max_mm = float(1e3 * pen_penetration.max())
    pen_pen_p99_mm = float(1e3 * np.quantile(pen_penetration, 0.99))
    self_pen_max_mm = float(1e3 * self_penetration.max())
    self_pen_p99_mm = float(1e3 * np.quantile(self_penetration, 0.99))
    zero_contact_mask = contact_counts == 0
    zero_contact_frac = float(zero_contact_mask.mean())
    one_or_fewer_frac = float((contact_counts <= 1).mean())
    two_or_more_frac = float((contact_counts >= 2).mean())
    max_airborne_streak = _max_true_streak(zero_contact_mask)
    no_upward_support_frac = float(no_upward_support.mean())
    ready_median_mm = float(np.median(ready_dist_mm))
    ready_max_mm = float(ready_dist_mm.max())
    min_height_mm = float(height_mm.min())

    mean_omega = clip.pen_ang_vel_palm.astype(np.float64).mean(axis=0)
    mean_omega_axis: float | None = None
    if axis_palm is not None:
        u_ref = normalize(np.asarray(axis_palm, dtype=np.float64))
        mean_omega_axis = float(np.dot(mean_omega, u_ref))

    reasons: list[str] = []
    if pen_pen_max_mm > limits.pen_pen_max_mm:
        reasons.append(f"pen_penetration_mm_max={pen_pen_max_mm:.2f} > {limits.pen_pen_max_mm:.2f}")
    if self_pen_max_mm > limits.self_pen_max_mm:
        reasons.append(f"self_penetration_mm_max={self_pen_max_mm:.2f} > {limits.self_pen_max_mm:.2f}")
    if zero_contact_frac > limits.max_zero_contact_frac:
        reasons.append(f"zero_contact_frac={zero_contact_frac:.4f} > {limits.max_zero_contact_frac:.4f}")
    if max_airborne_streak > limits.max_airborne_streak:
        reasons.append(f"max_airborne_streak={max_airborne_streak} > {limits.max_airborne_streak}")
    acc_limit = limits.max_pen_acc_reversed_m_s2 if inferred_reversed else limits.max_pen_acc_m_s2
    if pen_lin_acc_max > acc_limit:
        reasons.append(f"pen_lin_acc_max_m_s2={pen_lin_acc_max:.2f} > {acc_limit:.2f}")
    if joint_vel_max_frac > limits.max_vel_frac:
        reasons.append(f"joint_vel_max_frac={joint_vel_max_frac:.3f} > {limits.max_vel_frac:.3f}")
    if min_height_mm < limits.min_height_mm:
        reasons.append(f"min_height_mm={min_height_mm:.2f} < {limits.min_height_mm:.2f}")
    if ready_median_mm > limits.max_ready_median_mm:
        reasons.append(f"pen_dist_from_ready_median_mm={ready_median_mm:.2f} > {limits.max_ready_median_mm:.2f}")

    return ClipFeasibilityReport(
        name=clip.name,
        frames=int(n_frames),
        duration_s=float((n_frames - 1) * clip.dt),
        pen_penetration_mm_max=pen_pen_max_mm,
        pen_penetration_mm_p99=pen_pen_p99_mm,
        self_penetration_mm_max=self_pen_max_mm,
        self_penetration_mm_p99=self_pen_p99_mm,
        zero_contact_frac=zero_contact_frac,
        one_or_fewer_contact_frac=one_or_fewer_frac,
        two_or_more_contact_frac=two_or_more_frac,
        max_airborne_streak=int(max_airborne_streak),
        no_upward_support_frac=no_upward_support_frac,
        pen_lin_acc_max_m_s2=pen_lin_acc_max,
        joint_vel_max_frac=joint_vel_max_frac,
        pen_dist_from_ready_median_mm=ready_median_mm,
        pen_dist_from_ready_max_mm=ready_max_mm,
        min_height_mm=min_height_mm,
        mean_omega_palm=(float(mean_omega[0]), float(mean_omega[1]), float(mean_omega[2])),
        mean_omega_axis_rad_s=mean_omega_axis,
        is_reversed=inferred_reversed,
        is_synthetic=inferred_synthetic,
        feasible=len(reasons) == 0,
        reasons=reasons,
    )
