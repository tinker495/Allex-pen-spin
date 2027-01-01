"""Generate augmented and scripted synthetic ALLEX pen-spinning clips into ``data/allex_pen_spin_augmented/``.

Produces:
    1. Originals (copied cleanly so the output directory is a self-contained drop-in library, while
       leaving ``data/allex_pen_spin/`` untouched).
    2. Velocity-capped time-warped variants (``0.75x`` and ``1.20x``) and time-reversed variants
       (``reverse``) of every retargeted clip in ``data/allex_pen_spin/``.
    3. Scripted synthetic continuous looping pen-spin clips and a stationary cradle hold:
       - Palm-normal fast CCW/CW (``synth_palm_spin_ccw``, ``synth_palm_spin_cw``, ~3.14 rad/s)
       - Palm-normal medium CCW/CW (``synth_palm_spin_ccw_med``, ``synth_palm_spin_cw_med``, ~1.80 rad/s)
       - Palm-normal CW at two more speeds (``synth_palm_spin_cw_mid``, ~2.45 rad/s and ``synth_palm_spin_cw_slow``,
         ~0.92 rad/s), retimed from the fast CW loop
       - Palm-normal CCW with a firm five-finger grip in one posture at four speeds (``synth_palm_spin_ccw_fast_u``,
         ``_mid``, ``_med_u`` and ``_slow``, ~3.14 / 2.45 / 1.78 / 0.92 rad/s), from the fast CCW loop
       - Balanced 20-deg tilted-axis CCW/CW (``synth_tilted_spin_ccw``, ``synth_tilted_spin_cw``)
       - Orthogonal opposite-Y 20-deg tilted-axis CCW/CW in the natural cradle pocket
         (``synth_tilted_spin_ccw_pos``, ``synth_tilted_spin_cw_pos``)
       - Micro-stabilized stationary cradle hold (``synth_hold_cradle``, 0.0 rad/s, 201 frames)
    4. Valid ``index.json`` matching ``allex_pen_clips:1`` and ``augment_report.json`` diagnostics
       including physical feasibility audits for every generated clip.
    5. Optional verification MP4+GIF rendering via ``--render-video`` (run under the mjlab venv
       which provides PIL + imageio + imageio_ffmpeg + MuJoCo EGL).

``--only-retimed [NAME ...]`` adds or refreshes just the retimed clips and their rows in ``index.json``. It leaves every
other file and row as it is, so start states and cradle bridges that do not use a named clip stay valid. The audits lie in
the clip metadata.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from allex_pen_spin import paths
from allex_pen_spin.analysis.clip_feasibility import audit_clip_feasibility
from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.core.cradle_hub import measure_frame
from allex_pen_spin.core.motion import FRAME_DT, INDEX_SCHEMA, PenSpinClip, PenSpinMotionLibrary, sha256_file
from allex_pen_spin.core.motion_augment import (
    SyntheticSpinSpec,
    _analytic_spin_period,
    _solve_periodic_pentadiagonal,
    build_clip_from_trajectory,
    generate_synthetic_spin_clip,
    measure_clip_diagnostics,
    reverse_clip,
    time_warp_clip,
)
from allex_pen_spin.core.retarget import HandPenModel
from allex_pen_spin.core.rotations import continuous_quats, matrix_to_quat, normalize, quat_to_matrix, rotvec_to_matrix

DEFAULT_OUT_DIR = paths.REPO_ROOT / "data" / "allex_pen_spin_augmented"
DEFAULT_VIDEO_DIR = paths.DOCS_DIR / "videos"

# 20-degree tilt around palm Y/Z: follows ALLEX's natural arch with zero palm collision.
_TILT_20_RAD = math.radians(20.0)
TILTED_SPIN_AXIS_PALM: tuple[float, float, float] = (
    math.cos(_TILT_20_RAD),
    -math.sin(_TILT_20_RAD) / math.sqrt(2.0),
    -math.sin(_TILT_20_RAD) / math.sqrt(2.0),
)
# Orthogonal / opposite-Y-hemisphere 20-degree tilt (+Y, -Z) avoids palm/thumb collision while
# remaining strictly orthogonal in the palm Y-Z plane to TILTED_SPIN_AXIS_PALM.
TILTED_SPIN_AXIS_POS_PALM: tuple[float, float, float] = (
    math.cos(_TILT_20_RAD),
    math.sin(_TILT_20_RAD) / math.sqrt(2.0),
    -math.sin(_TILT_20_RAD) / math.sqrt(2.0),
)
# Refined cradle-pocket center (11.6 mm median from READY_PEN_POS_PALM, <0.25 mm pen penetration).
TILTED_SPIN_POS_CENTER_PALM: tuple[float, float, float] = (0.048, -0.006, -0.0765)
MEDIUM_SPIN_PERIOD_S: float = 3.5  # ~1.80 rad/s, bridges human demo speeds
HOLD_CRADLE_FRAMES: int = 201  # 4.0 s at 50 Hz
HOLD_CRADLE_YAW_DEG: float = -25.0  # Places hold shaft midway between human and synthetic clip end-axes


def generate_hold_cradle_clip(
    name: str,
    model: HandPenModel,
    *,
    num_frames: int = HOLD_CRADLE_FRAMES,
    dt: float = FRAME_DT,
    yaw_offset_deg: float = HOLD_CRADLE_YAW_DEG,
    breathing_amp_m: float = 0.0004,
) -> PenSpinClip:
    """Synthesize a periodic micro-stabilized stationary cradle hold around ``READY_PEN_POS_PALM``.

    Solves penetration-free damped Gauss-Newton cradle postures with >=3 distal fingertips in
    clean contact around the pen, then applies a gentle C-infinity periodic breathing modulation
    with zero pen rotation (exact 0.0 rad/s angular velocity), the reference for ``omega_cmd = (0, 0, 0)``.
    """
    lower = hand.JOINT_LOWER.astype(np.float64)
    upper = hand.JOINT_UPPER.astype(np.float64)
    q_default = hand.DEFAULT_JOINT_POS.astype(np.float64)
    p_ready = np.asarray(hand.READY_PEN_POS_PALM, dtype=np.float64)
    rot_ready = quat_to_matrix(normalize(np.asarray(hand.READY_PEN_QUAT_PALM, dtype=np.float64)))
    rot_hold = rotvec_to_matrix(np.array((math.radians(yaw_offset_deg), 0.0, 0.0))) @ rot_ready
    quat_hold = matrix_to_quat(rot_hold)
    p_center = p_ready + np.array((0.002, 0.000, -0.0005), dtype=np.float64)
    distal_links = {3 * f + 2 for f in range(5)}

    def solve_cradle_pose(p_target: np.ndarray, q_init: np.ndarray, q_prior: np.ndarray, s_prior: float, iters: int) -> np.ndarray:
        q = q_init.copy()

        def eval_pose(qv: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
            model.set_state(qv, p_target, rot_hold)
            cost = 0.0
            grad = np.zeros(hand.NUM_ACTIVE, dtype=np.float64)
            hess = np.zeros((hand.NUM_ACTIVE, hand.NUM_ACTIVE), dtype=np.float64)
            nearest_distal: dict[int, tuple] = {}
            for geom, dist, on_hand, on_pen in model.pen_distances(0.05):
                link = model.geom_link.get(geom)
                if link in distal_links and (link not in nearest_distal or dist < nearest_distal[link][1]):
                    nearest_distal[link] = (geom, dist, on_hand, on_pen)
                if dist < 0.0:
                    row = model.distance_gradient(geom, dist, on_hand, on_pen)
                    if row is not None:
                        jq = row[: hand.NUM_ACTIVE]
                        s = 0.00015
                        cost += (dist / s) ** 2
                        grad += (dist / (s * s)) * jq
                        hess += np.outer(jq, jq) / (s * s)
            for link, query in nearest_distal.items():
                finger = link // 3
                if finger in (0, 1, 2, 3) and query[1] > 0.0004:
                    row = model.distance_gradient(*query)
                    if row is not None:
                        jq = row[: hand.NUM_ACTIVE]
                        s = 0.0025
                        err = query[1] - 0.0004
                        cost += (err / s) ** 2
                        grad += (err / (s * s)) * jq
                        hess += np.outer(jq, jq) / (s * s)
            for depth, row in model.self_penetrations():
                jq = row[: hand.NUM_ACTIVE]
                s = 0.0003
                cost += (depth / s) ** 2
                grad += (depth / (s * s)) * jq
                hess += np.outer(jq, jq) / (s * s)
            prior_err = (qv - q_prior) / s_prior
            cost += float(prior_err @ prior_err)
            grad += prior_err / s_prior
            hess[np.diag_indices(hand.NUM_ACTIVE)] += 1.0 / (s_prior * s_prior)
            return cost, grad, hess

        cost, grad, hess = eval_pose(q)
        damping = 1e-2
        for _ in range(iters):
            free = ~(((q <= lower) & (grad > 0.0)) | ((q >= upper) & (grad < 0.0)))
            step = np.zeros(hand.NUM_ACTIVE, dtype=np.float64)
            if np.any(free):
                damped = hess[np.ix_(free, free)] + damping * np.diag(np.maximum(np.diag(hess)[free], 1e-6))
                step[free] = -np.linalg.solve(damped, grad[free])
                step *= min(1.0, 0.12 / max(float(np.abs(step).max()), 1e-9))
            cand = np.clip(q + step, lower, upper)
            new_cost, new_grad, new_hess = eval_pose(cand)
            if new_cost < cost:
                rel = (cost - new_cost) / max(cost, 1e-9)
                q, cost, grad, hess = cand, new_cost, new_grad, new_hess
                damping = max(damping / 3.0, 1e-6)
                if rel < 1e-5:
                    break
            else:
                damping *= 5.0
                if damping > 1e5:
                    break
        return q

    offset_vec = np.array((breathing_amp_m, 0.0, 0.0), dtype=np.float64)
    q_mid = solve_cradle_pose(p_center, q_default, q_default, s_prior=1.2, iters=100)
    q_hi = solve_cradle_pose(p_center + offset_vec, q_mid, q_mid, s_prior=0.15, iters=40)
    q_lo = solve_cradle_pose(p_center - offset_vec, q_mid, q_mid, s_prior=0.15, iters=40)

    u = np.arange(num_frames, dtype=np.float64) / max(num_frames - 1, 1)
    cos_phase = np.cos(2.0 * math.pi * u)
    p_traj = p_center[None, :] + cos_phase[:, None] * offset_vec[None, :]
    w_hi = 0.5 * cos_phase * (cos_phase + 1.0)
    w_mid = 1.0 - cos_phase * cos_phase
    w_lo = 0.5 * cos_phase * (cos_phase - 1.0)
    q_traj = w_hi[:, None] * q_hi[None, :] + w_mid[:, None] * q_mid[None, :] + w_lo[:, None] * q_lo[None, :]
    quat_traj = np.tile(quat_hold, (num_frames, 1))
    return build_clip_from_trajectory(name, dt, q_traj, p_traj, quat_traj, model)


@dataclass(frozen=True)
class PolishSpec:
    """Limits of ``polish_periodic_fingers``. ``press_m`` above zero makes the fingertips that already touch press in by it."""

    allowed_m: float = 3e-4  # penetration that costs nothing
    penetration_scale_m: float = 1.2e-4
    self_penetration_scale_m: float = 3e-4
    near_scale_rad: float = 0.05  # distance to the source posture
    acc_scale_rad: float = 0.05  # per frame^2
    speed_fraction: float = 0.90
    iterations: int = 40
    tolerance: float = 1e-4
    press_m: float = 0.0
    press_scale_m: float = 1.5e-4
    press_full_m: float = 1.0e-3  # Fingertips of the source within this distance get the whole press,
    press_none_m: float = 2.5e-3  # and those beyond this one none. It is the contact distance of the audits.


# In the loops of ``generate_synthetic_spin_clip`` many fingertips that count as contacts only graze the pen or hover above it.
# This presses them on.
FIRM_GRIP = PolishSpec(penetration_scale_m=3e-5, self_penetration_scale_m=1.5e-4, near_scale_rad=0.10, acc_scale_rad=0.012, speed_fraction=0.80, iterations=80, tolerance=1e-5, press_m=2e-4)


@dataclass(frozen=True)
class RetimedSpin:
    """A palm-normal spin at another speed, with the finger posture of an existing loop.

    ``generate_synthetic_spin_clip`` starts from a frame-by-frame solution, and the thumb settles in one of several local
    minima. Which one depends on the period alone: the mean thumb yaw of CCW loops jumps between -1.94 rad (2.0 s),
    -1.12 rad (2.56 s), -1.55 rad (2.60 s) and -1.17 rad (3.5 s). Retiming a loop by phase keeps its posture instead.
    """

    direction: int
    period_s: float
    revolutions: int
    source: str
    polish: PolishSpec = PolishSpec()

    @property
    def spec(self) -> SyntheticSpinSpec:
        return SyntheticSpinSpec(direction=self.direction, period_s=self.period_s, revolutions=self.revolutions)


# The CCW loops of ``generate_synthetic_spin_clip`` differ in posture from speed to speed, and ``ccw_med`` keeps the thumb off
# the pen for three quarters of the time. All four CCW spins here have the five-finger cradle of the fast loop ``ccw``. Only
# the fast one is pressed on, and the others retime it. Pressing again at each speed would make the fingers jerk.
# The fast CW loop played backwards has as many contacts, but the 15M teacher drops it, so it cannot record start states on it.
# ``ccw`` and ``ccw_med`` stay on disk for the datasets and the mixed cradle hub that record their hashes.
RETIMED_SPINS: dict[str, RetimedSpin] = {
    "synth_palm_spin_ccw_fast_u": RetimedSpin(+1, 2.00, 3, "synth_palm_spin_ccw", polish=FIRM_GRIP),
    "synth_palm_spin_ccw_mid": RetimedSpin(+1, 2.56, 3, "synth_palm_spin_ccw_fast_u"),
    "synth_palm_spin_ccw_med_u": RetimedSpin(+1, 3.50, 2, "synth_palm_spin_ccw_fast_u"),
    "synth_palm_spin_ccw_slow": RetimedSpin(+1, 6.80, 1, "synth_palm_spin_ccw_fast_u"),
    "synth_palm_spin_cw_mid": RetimedSpin(-1, 2.56, 3, "synth_palm_spin_cw"),
    "synth_palm_spin_cw_slow": RetimedSpin(-1, 6.80, 1, "synth_palm_spin_cw"),
}


def polish_periodic_fingers(q_ref: np.ndarray, pen_pos: np.ndarray, pen_rot: np.ndarray, model: HandPenModel, polish: PolishSpec = PolishSpec()) -> np.ndarray:
    """Cap the penetration and joint speed of one revolution of finger joints, staying close to ``q_ref``.

    The fingers may press into the pen by ``allowed_m``. A policy that aims at the clip gets its grip from there.
    """
    lower, upper = hand.JOINT_LOWER.astype(np.float64), hand.JOINT_UPPER.astype(np.float64)
    step_limit = polish.speed_fraction * hand.VELOCITY_LIMIT * FRAME_DT
    allowed, pen_scale, self_scale, near_scale = polish.allowed_m, polish.penetration_scale_m, polish.self_penetration_scale_m, polish.near_scale_rad
    speed_w, acc_w = 0.002**-2, np.full(hand.NUM_ACTIVE, polish.acc_scale_rad**-2)
    vel_w = np.zeros(hand.NUM_ACTIVE)
    press_weight = np.zeros((len(q_ref), 5))
    if polish.press_m > 0:
        quats = matrix_to_quat(pen_rot)
        gaps = np.array([measure_frame(model, q, pos, quat).distal_gap_m for q, pos, quat in zip(q_ref, pen_pos, quats, strict=True)])
        s = np.clip((polish.press_none_m - gaps) / (polish.press_none_m - polish.press_full_m), 0, 1)
        press_weight = np.sqrt(s * s * (3 - 2 * s))

    def frame_terms(t: int, q: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        model.set_state(q, pen_pos[t], pen_rot[t])
        rows, nearest = [], {}
        for query in model.pen_distances(0.005):
            if query[1] < -allowed and (row := model.distance_gradient(*query)) is not None:
                rows.append(((query[1] + allowed) / pen_scale, row[: hand.NUM_ACTIVE] / pen_scale))
            link = model.geom_link.get(query[0])
            if link is not None and link % 3 == 2 and (link not in nearest or query[1] < nearest[link][1]):
                nearest[link] = query
        for link, query in nearest.items():
            weight = press_weight[t, link // 3] / polish.press_scale_m
            if weight > 0 and query[1] > -polish.press_m and (row := model.distance_gradient(*query)) is not None:
                rows.append((weight * (query[1] + polish.press_m), weight * row[: hand.NUM_ACTIVE]))
        rows += [(depth / self_scale, row[: hand.NUM_ACTIVE] / self_scale) for depth, row in model.self_penetrations()]
        near = (q - q_ref[t]) / near_scale
        cost, grad, hess = float(near @ near), near / near_scale, np.eye(hand.NUM_ACTIVE) / near_scale**2
        for value, row in rows:
            cost, grad, hess = cost + value**2, grad + value * row, hess + np.outer(row, row)
        return cost, grad, hess

    def evaluate(q: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        costs, grads, hessians = zip(*(frame_terms(t, q[t]) for t in range(len(q))), strict=True)
        vel = np.roll(q, -1, axis=0) - q
        acc = np.roll(vel, -1, axis=0) - vel
        excess = np.sign(vel) * np.maximum(np.abs(vel) - step_limit, 0.0)
        pull, bend = speed_w * excess, acc_w * acc
        grad = np.array(grads) + np.roll(pull, 1, axis=0) - pull
        grad += bend - 2 * np.roll(bend, 1, axis=0) + np.roll(bend, 2, axis=0)
        cost = sum(costs) + float(np.sum(pull * excess) + np.sum(bend * acc))
        return cost, grad, np.array(hessians), np.where(excess != 0.0, speed_w, 0.0)

    q = np.clip(q_ref, lower, upper)
    cost, grad, hessians, active = evaluate(q)
    damping = 1e-3
    for _ in range(polish.iterations):
        free = ~(((q <= lower) & (grad > 0.0)) | ((q >= upper) & (grad < 0.0)))
        step = _solve_periodic_pentadiagonal(hessians, grad, vel_w, acc_w, active, free, damping)
        candidate = np.clip(q + np.clip(step, -0.1, 0.1), lower, upper)
        new = evaluate(candidate)
        if new[0] < cost:
            done = cost - new[0] < polish.tolerance * cost
            q, (cost, grad, hessians, active) = candidate, new
            damping = max(damping / 4.0, 1e-7)
            if done:
                break
        else:
            damping *= 8.0
            if damping > 1e4:
                break
    return q


def generate_retimed_spin_clip(name: str, retimed: RetimedSpin, source: PenSpinClip, source_revolutions: int, model: HandPenModel) -> PenSpinClip:
    """The fingers of one source loop, resampled by phase around the exact pen path at the new speed."""
    spec = retimed.spec
    pen_pos, pen_rot, _, _ = _analytic_spin_period(spec, model.pen_radius)
    count, source_count = len(pen_pos), (source.num_frames - 1) // source_revolutions
    loop = source.joint_pos[: source_count + 1].astype(np.float64)
    loop[-1] = loop[0]
    joints = CubicSpline(np.arange(source_count + 1) / source_count, loop, bc_type="periodic")(np.arange(count) / count)
    joints = polish_periodic_fingers(joints, pen_pos, pen_rot, model, retimed.polish)

    def tile(values: np.ndarray) -> np.ndarray:
        return np.concatenate((np.tile(values, (spec.revolutions, *[1] * (values.ndim - 1))), values[:1]))

    return build_clip_from_trajectory(name, spec.dt, tile(joints), tile(pen_pos), continuous_quats(matrix_to_quat(tile(pen_rot))), model)


def write_retimed_clip(name: str, out_dir: Path, model: HandPenModel) -> tuple[dict, dict]:
    """Write one of ``RETIMED_SPINS``. Returns its rows for ``index.json`` and ``augment_report.json``."""
    retimed = RETIMED_SPINS[name]
    source_path = out_dir / f"{retimed.source}.npz"
    with np.load(source_path, allow_pickle=False) as archive:
        source_revolutions = json.loads(str(archive["metadata_json"]))["spec"]["revolutions"]
    clip = generate_retimed_spin_clip(name, retimed, PenSpinClip.load(source_path), source_revolutions, model)
    spec, path = retimed.spec, out_dir / f"{name}.npz"
    about = {
        "generation_method": f"phase_retimed_from_{retimed.source}",
        "direction": spec.direction,
        "axis_palm": [float(v) for v in spec.unit_axis_palm],
        "spin_direction_axis_palm": [float(spec.direction * v) for v in spec.unit_axis_palm],
        "target_omega_palm": [float(v) for v in spec.target_omega_palm],
        "pen_center_palm": [float(v) for v in spec.pen_center_palm],
    }
    diagnostics = measure_clip_diagnostics(clip, model, axis_palm=spec.axis_palm)
    feasibility = audit_clip_feasibility(clip, model, axis_palm=spec.axis_palm, is_reversed=False, is_synthetic=True)
    row = {"kind": "synthetic", **diagnostics, "feasibility": feasibility.to_dict(), **about, "mean_thumb_yaw_rad": float(clip.joint_pos[:, 0].mean())}
    clip.save(path, {"augmentation": "synthetic_palm_spin", **about, "spec": asdict(spec), "audit": row})
    entry = {"clip_id": name, "file": path.name, "frames": clip.num_frames, "kind": "synthetic", "sha256": sha256_file(path)}
    print(
        f"[synth] {name} ({about['generation_method']}): frames={clip.num_frames}, w_axis={diagnostics['mean_spin_omega_axis_rad_s']:+.2f} rad/s, "
        f"thumb_yaw={row['mean_thumb_yaw_rad']:+.2f} rad, pen_pen max={feasibility.pen_penetration_mm_max:.2f} mm, "
        f"self_pen max={feasibility.self_penetration_mm_max:.2f} mm, rMed/max={feasibility.pen_dist_from_ready_median_mm:.1f}/"
        f"{feasibility.pen_dist_from_ready_max_mm:.1f} mm, contacts>=2: {feasibility.two_or_more_contact_frac:.1%}, "
        f"vel_frac={feasibility.joint_vel_max_frac:.3f}, feasible={feasibility.feasible}",
        flush=True,
    )
    return entry, row


def summarize(entries: Sequence[dict], clips: dict[str, dict]) -> dict:
    """Counts of ``augment_report.json``."""
    feasible = [name for name, row in clips.items() if row["feasibility"]["feasible"]]
    return {
        "clip_count": len(entries),
        "total_frames": int(sum(e["frames"] for e in entries)),
        "counts_by_kind": {k: sum(e["kind"] == k for e in entries) for k in ("original", "time_warp", "reverse", "synthetic")},
        "feasible_clip_count": len(feasible),
        "infeasible_clip_count": len(clips) - len(feasible),
        "feasible_synthetic_count": sum(clips[name]["kind"] == "synthetic" for name in feasible),
        "max_joint_speed_fraction_of_limit": float(max(row["joint_speed_max_fraction_of_limit"] for row in clips.values())),
    }


def update_retimed_clips(out_dir: Path, names: Sequence[str] = ()) -> None:
    """Add ``RETIMED_SPINS``, or only ``names`` of them, to an existing dataset. Of the other files, only ``index.json`` changes."""
    index_path = out_dir / "index.json"
    index, model = json.loads(index_path.read_text(encoding="utf-8")), HandPenModel(paths.PEN_SCENE_MJCF)
    entries = {row["clip_id"]: row for row in index["clips"]}
    for name in names or RETIMED_SPINS:
        entries[name], _ = write_retimed_clip(name, out_dir, model)
    index["clips"], index["clip_count"] = list(entries.values()), len(entries)
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    PenSpinMotionLibrary.load(out_dir, coupling_mode="quartic", verify=True)  # Checks the hash of every clip.


def render_synthetic_video(
    clip_path: Path,
    out_dir: Path,
    *,
    omega_cmd_palm: Sequence[float] | np.ndarray | None = None,
    stride: int = 2,
    width: int = 480,
    height: int = 400,
) -> tuple[Path, Path]:
    """Render side-by-side closeup + top view MP4 and GIF with 3D spin-axis overlay via MuJoCo EGL."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    from allex_pen_spin.analysis.clip_quality import set_clip_state
    from allex_pen_spin.viz.ghost import add_spin_axis_to_scene

    def overlay_label(frame: np.ndarray, text: str) -> np.ndarray:
        img = Image.fromarray(frame)
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default(size=max(14, frame.shape[0] // 24))
        left, top, right, bottom = draw.textbbox((10, 8), text, font=font)
        draw.rectangle((left - 6, top - 4, right + 6, bottom + 4), fill=(20, 24, 30))
        draw.text((10, 8), text, fill=(255, 255, 255), font=font)
        return np.asarray(img)

    clip = PenSpinClip.load(clip_path)
    if omega_cmd_palm is None:
        with np.load(clip_path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata_json"]))
        if "target_omega_palm" in meta:
            omega_overlay = np.asarray(meta["target_omega_palm"], dtype=np.float64)
        else:
            omega_overlay = clip.pen_ang_vel_palm.mean(axis=0).astype(np.float64)
    else:
        omega_overlay = np.asarray(omega_cmd_palm, dtype=np.float64)

    omega_norm = float(np.linalg.norm(omega_overlay))
    tilt_deg = (
        math.degrees(math.acos(np.clip(abs(float(omega_overlay[0])) / max(omega_norm, 1e-8), 0.0, 1.0)))
        if omega_norm > 1e-6
        else 0.0
    )

    model = mujoco.MjModel.from_xml_path(str(paths.PEN_SCENE_MJCF))
    data = mujoco.MjData(model)
    frames: list[np.ndarray] = []

    with mujoco.Renderer(model, height, width) as renderer:
        for idx in range(0, clip.num_frames, stride):
            set_clip_state(model, data, clip, idx)
            mujoco.mj_forward(model, data)
            w = clip.pen_ang_vel_palm[idx]
            renderer.update_scene(data, "closeup")
            add_spin_axis_to_scene(renderer.scene, clip.pen_pos_palm[idx], omega_overlay)
            left = overlay_label(
                renderer.render(),
                f"{clip.name} | t={idx * clip.dt:.2f}s | w=({w[0]:+.1f},{w[1]:+.1f},{w[2]:+.1f}) rad/s",
            )
            renderer.update_scene(data, "top")
            add_spin_axis_to_scene(renderer.scene, clip.pen_pos_palm[idx], omega_overlay)
            right = overlay_label(
                renderer.render(),
                f"top view | 3D axis tilt={tilt_deg:.1f} deg | 15+5 quartic",
            )
            frames.append(np.hstack((left, right)))

    fps = max(1, round((1.0 / clip.dt) / stride))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / clip.name
    mp4_path = stem.with_suffix(".mp4")
    gif_path = stem.with_suffix(".gif")

    h, w = frames[0].shape[:2]
    h2, w2 = h - (h % 2), w - (w % 2)
    even_frames = [f[:h2, :w2] for f in frames]

    with imageio.get_writer(
        str(mp4_path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        quality=8,
        macro_block_size=None,
    ) as writer:
        for frame in even_frames:
            writer.append_data(frame)

    gif_scale = 0.75
    gif_w = max(2, int(round(w2 * gif_scale)))
    gif_h = max(2, int(round(h2 * gif_scale)))
    pil_frames = [
        Image.fromarray(f)
        .resize((gif_w, gif_h), Image.Resampling.LANCZOS)
        .convert("P", palette=Image.Palette.ADAPTIVE, colors=160)
        for f in even_frames
    ]
    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=int(round(1000 / fps)),
        loop=0,
        optimize=True,
    )
    return mp4_path, gif_path


def generate_dataset(
    source_dir: Path = paths.CLIP_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    speed_factors: tuple[float, ...] = (0.75, 1.20),
    max_vel_fraction: float = 0.95,
    include_originals: bool = True,
    revolutions: int = 4,
    period_s: float = 2.0,
) -> dict:
    """Build the complete augmented + synthetic dataset and verify it with ``PenSpinMotionLibrary.load``."""
    began = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    model = HandPenModel(paths.PEN_SCENE_MJCF)

    source_index = json.loads((source_dir / "index.json").read_text(encoding="utf-8"))
    source_rows = source_index["clips"]

    index_entries: list[dict] = []
    report_clips: dict[str, dict] = {}

    def record_clip(
        clip: PenSpinClip,
        out_path: Path,
        kind: str,
        metadata: dict,
        *,
        measure_geom: bool = False,
        axis_palm: tuple[float, float, float] = (1.0, 0.0, 0.0),
    ) -> None:
        clip.save(out_path, metadata)
        entry = {
            "clip_id": clip.name,
            "file": out_path.name,
            "frames": clip.num_frames,
            "kind": kind,
            "sha256": sha256_file(out_path),
        }
        index_entries.append(entry)
        if measure_geom:
            diag = measure_clip_diagnostics(clip, model, axis_palm=axis_palm)
        else:
            speed_frac = np.abs(clip.joint_vel) / hand.VELOCITY_LIMIT
            diag = {
                "frames": int(clip.num_frames),
                "duration_s": float((clip.num_frames - 1) * clip.dt),
                "mean_spin_omega_x_rad_s": float(clip.pen_ang_vel_palm[:, 0].mean()),
                "joint_speed_max_rad_s": float(np.abs(clip.joint_vel).max()),
                "joint_speed_max_fraction_of_limit": float(speed_frac.max()),
                "quartic_coupling_max_err_rad": float(
                    np.abs(clip.passive_joint_pos - hand.eval_coupled_joints(clip.joint_pos, "quartic")).max()
                ),
            }
        feas = audit_clip_feasibility(
            clip,
            model,
            axis_palm=axis_palm if kind == "synthetic" else None,
            is_reversed=(kind == "reverse"),
            is_synthetic=(kind == "synthetic"),
        )
        report_clips[clip.name] = {"kind": kind, **diag, "feasibility": feas.to_dict()}

    # Family A: Augmentations of retargeted human clips (+ clean copy of originals).
    for row in source_rows:
        src_name = row["clip_id"]
        src_path = source_dir / row["file"]
        src_clip = PenSpinClip.load(src_path)

        if include_originals:
            dst_orig = out_dir / src_path.name
            shutil.copy2(src_path, dst_orig)
            index_entries.append(
                {
                    "clip_id": src_clip.name,
                    "file": dst_orig.name,
                    "frames": src_clip.num_frames,
                    "kind": "original",
                    "sha256": sha256_file(dst_orig),
                }
            )
            speed_frac = np.abs(src_clip.joint_vel) / hand.VELOCITY_LIMIT
            feas = audit_clip_feasibility(src_clip, model, is_reversed=False, is_synthetic=False)
            report_clips[src_clip.name] = {
                "kind": "original",
                "frames": int(src_clip.num_frames),
                "duration_s": float((src_clip.num_frames - 1) * src_clip.dt),
                "mean_spin_omega_x_rad_s": float(src_clip.pen_ang_vel_palm[:, 0].mean()),
                "joint_speed_max_rad_s": float(np.abs(src_clip.joint_vel).max()),
                "joint_speed_max_fraction_of_limit": float(speed_frac.max()),
                "feasibility": feas.to_dict(),
            }

        for factor in speed_factors:
            warped = time_warp_clip(src_clip, factor, model, max_vel_fraction=max_vel_fraction)
            record_clip(
                warped,
                out_dir / f"{warped.name}.npz",
                "time_warp",
                {"source_clip": src_name, "augmentation": "time_warp", "speed_factor": factor},
                measure_geom=False,
            )

        reversed_clip = reverse_clip(src_clip, model)
        record_clip(
            reversed_clip,
            out_dir / f"{reversed_clip.name}.npz",
            "reverse",
            {"source_clip": src_name, "augmentation": "reverse"},
            measure_geom=False,
        )
        print(
            f"[aug] {src_name}: generated {len(speed_factors)} speed warps + reverse "
            f"(max_vel_frac={max(report_clips[f'{src_name}_spd{int(round(f*100)):03d}']['joint_speed_max_fraction_of_limit'] for f in speed_factors):.3f})",
            flush=True,
        )

    # Family B: Curated physically-verified 3D + Multi-Speed + Hold synthetic suite,
    # all centered inside ALLEX's natural cradle pocket (<= 12 mm median from READY_PEN_POS_PALM).
    med_revolutions = max(1, int(round(revolutions * period_s / MEDIUM_SPIN_PERIOD_S)))
    synthetic_clips: dict[str, PenSpinClip] = {}
    synthetic_configs: tuple[
        tuple[
            str,
            int,
            tuple[float, float, float],
            float,
            int,
            tuple[float, float, float] | None,
            str | None,
            dict | None,
        ],
        ...,
    ] = (
        ("synth_palm_spin_ccw", +1, (1.0, 0.0, 0.0), period_s, revolutions, None, None, None),
        ("synth_palm_spin_cw", -1, (1.0, 0.0, 0.0), period_s, revolutions, None, None, None),
        ("synth_palm_spin_ccw_med", +1, (1.0, 0.0, 0.0), MEDIUM_SPIN_PERIOD_S, med_revolutions, None, None, None),
        ("synth_palm_spin_cw_med", -1, (1.0, 0.0, 0.0), MEDIUM_SPIN_PERIOD_S, med_revolutions, None, None, None),
        ("synth_tilted_spin_ccw", +1, TILTED_SPIN_AXIS_PALM, period_s, revolutions, None, None, None),
        ("synth_tilted_spin_cw", -1, TILTED_SPIN_AXIS_PALM, period_s, revolutions, None, "synth_tilted_spin_ccw", None),
        (
            "synth_tilted_spin_ccw_pos",
            +1,
            TILTED_SPIN_AXIS_POS_PALM,
            period_s,
            revolutions,
            TILTED_SPIN_POS_CENTER_PALM,
            None,
            None,
        ),
        (
            # Direct periodic LM solve (direction=-1) with tighter velocity cap & extra LM polish
            # eliminates the time-reversed Little-PIP spike while keeping <0.25mm pen / <0.5mm self pen.
            "synth_tilted_spin_cw_pos",
            -1,
            TILTED_SPIN_AXIS_POS_PALM,
            period_s,
            revolutions,
            TILTED_SPIN_POS_CENTER_PALM,
            None,
            {"speed_limit_fraction": 0.42, "lm_iterations": 48},
        ),
    )
    for (
        synth_name,
        direction,
        axis_palm,
        clip_period_s,
        clip_revs,
        center_override,
        reverse_from,
        spec_overrides,
    ) in synthetic_configs:
        t0 = time.monotonic()
        spec_kwargs: dict = {
            "direction": direction,
            "revolutions": clip_revs,
            "period_s": clip_period_s,
            "axis_palm": axis_palm,
        }
        if center_override is not None:
            spec_kwargs["pen_center_palm"] = center_override
        if spec_overrides is not None:
            spec_kwargs.update(spec_overrides)
        spec = SyntheticSpinSpec(**spec_kwargs)
        if reverse_from is not None:
            synth_clip = reverse_clip(synthetic_clips[reverse_from], model, name=synth_name)
            gen_method = f"time_reversed_from_{reverse_from}"
        else:
            synth_clip = generate_synthetic_spin_clip(synth_name, spec=spec, model=model, axis_palm=axis_palm)
            gen_method = "periodic_lm_solve"
        synthetic_clips[synth_name] = synth_clip

        unit_axis_list = [float(v) for v in spec.unit_axis_palm]
        target_omega_list = [float(v) for v in spec.target_omega_palm]
        spin_dir_axis_list = [float(direction * v) for v in spec.unit_axis_palm]
        record_clip(
            synth_clip,
            out_dir / f"{synth_name}.npz",
            "synthetic",
            {
                "augmentation": "synthetic_palm_spin",
                "generation_method": gen_method,
                "direction": int(direction),
                "axis_palm": unit_axis_list,
                "spin_direction_axis_palm": spin_dir_axis_list,
                "target_omega_palm": target_omega_list,
                "pen_center_palm": [float(v) for v in spec.pen_center_palm],
                "spec": asdict(spec),
            },
            measure_geom=True,
            axis_palm=axis_palm,
        )
        report_clips[synth_name].update(
            {
                "generation_method": gen_method,
                "direction": int(direction),
                "axis_palm": unit_axis_list,
                "spin_direction_axis_palm": spin_dir_axis_list,
                "target_omega_palm": target_omega_list,
                "pen_center_palm": [float(v) for v in spec.pen_center_palm],
            }
        )
        d = report_clips[synth_name]
        feas = d["feasibility"]
        print(
            f"[synth] {synth_name} ({gen_method}): frames={d['frames']}, rev={d['pen_axis_travel_rev']:.2f}, "
            f"mean_w=({d['mean_spin_omega_x_rad_s']:+.2f},{d['mean_spin_omega_y_rad_s']:+.2f},{d['mean_spin_omega_z_rad_s']:+.2f}) rad/s, "
            f"w_axis={d['mean_spin_omega_axis_rad_s']:+.2f} rad/s, "
            f"pen_pen p99={d['pen_penetration_mm_p99']:.2f} max={d['pen_penetration_mm_max']:.2f} mm, "
            f"self_pen max={d['hand_self_penetration_mm_max']:.2f} mm, "
            f"rMed={feas['pen_dist_from_ready_median_mm']:.1f} mm, "
            f"contacts>=1: {d['frames_with_contact']:.0%}, >=2: {d['frames_with_two_or_more_links']:.0%}, "
            f"vel_frac={d['joint_speed_max_fraction_of_limit']:.3f}, feasible={feas['feasible']} ({time.monotonic() - t0:.1f}s)",
            flush=True,
        )

    for name in RETIMED_SPINS:
        entry, report_clips[name] = write_retimed_clip(name, out_dir, model)
        index_entries.append(entry)

    # Last synthetic clip: stationary micro-stabilized cradle hold (0.0 rad/s).
    t0 = time.monotonic()
    hold_name = "synth_hold_cradle"
    hold_clip = generate_hold_cradle_clip(hold_name, model)
    synthetic_clips[hold_name] = hold_clip
    hold_center = [float(v) for v in hold_clip.pen_pos_palm.mean(axis=0)]
    record_clip(
        hold_clip,
        out_dir / f"{hold_name}.npz",
        "synthetic",
        {
            "augmentation": "synthetic_hold_cradle",
            "generation_method": "periodic_cradle_lm_solve",
            "direction": 0,
            "axis_palm": [1.0, 0.0, 0.0],
            "spin_direction_axis_palm": [0.0, 0.0, 0.0],
            "target_omega_palm": [0.0, 0.0, 0.0],
            "pen_center_palm": hold_center,
            "hold_yaw_offset_deg": float(HOLD_CRADLE_YAW_DEG),
        },
        measure_geom=True,
        axis_palm=(1.0, 0.0, 0.0),
    )
    report_clips[hold_name].update(
        {
            "generation_method": "periodic_cradle_lm_solve",
            "direction": 0,
            "axis_palm": [1.0, 0.0, 0.0],
            "spin_direction_axis_palm": [0.0, 0.0, 0.0],
            "target_omega_palm": [0.0, 0.0, 0.0],
            "pen_center_palm": hold_center,
        }
    )
    d = report_clips[hold_name]
    feas = d["feasibility"]
    print(
        f"[synth] {hold_name} (periodic_cradle_lm_solve): frames={d['frames']}, "
        f"mean_w=({d['mean_spin_omega_x_rad_s']:+.2f},{d['mean_spin_omega_y_rad_s']:+.2f},{d['mean_spin_omega_z_rad_s']:+.2f}) rad/s, "
        f"pen_pen max={d['pen_penetration_mm_max']:.2f} mm, self_pen max={d['hand_self_penetration_mm_max']:.2f} mm, "
        f"rMed={feas['pen_dist_from_ready_median_mm']:.1f} mm, "
        f"contacts>=2: {d['frames_with_two_or_more_links']:.0%}, "
        f"vel_frac={d['joint_speed_max_fraction_of_limit']:.3f}, feasible={feas['feasible']} ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )

    index_doc = {
        "schema": INDEX_SCHEMA,
        "frame_dt": FRAME_DT,
        "frame": hand.PALM_LINK_NAME,
        "quaternion_order": "wxyz",
        "attribution": (
            "Augmented from allex_pen_spin retargeted clips (unitree_dex5s_pen_spin, BSD-3-Clause) "
            "plus analytically scripted ALLEX synthetic continuous pen-spin and cradle-hold clips."
        ),
        "clip_count": len(index_entries),
        "clips": index_entries,
    }
    (out_dir / "index.json").write_text(json.dumps(index_doc, indent=2) + "\n", encoding="utf-8")

    # End-to-end verification using PenSpinMotionLibrary.load(..., verify=True).
    lib_q = PenSpinMotionLibrary.load(out_dir, coupling_mode="quartic", verify=True)
    lib_l = PenSpinMotionLibrary.load(out_dir, coupling_mode="linear", verify=True)
    assert lib_q.num_clips == len(index_entries) == lib_l.num_clips

    summary = summarize(index_entries, report_clips) | {"elapsed_s": float(time.monotonic() - began)}
    report = {"schema": "allex_augment_report:1", "summary": summary, "clips": report_clips}
    (out_dir / "augment_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=paths.CLIP_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--speed-factors", type=float, nargs="+", default=[0.75, 1.20])
    parser.add_argument("--max-vel-fraction", type=float, default=0.95)
    parser.add_argument("--no-originals", action="store_true")
    parser.add_argument("--revolutions", type=int, default=4)
    parser.add_argument("--period-s", type=float, default=2.0)
    parser.add_argument("--only-retimed", nargs="*", metavar="NAME", choices=[*RETIMED_SPINS, []], help="Only add or refresh the retimed clips, or those named, in --out-dir.")
    parser.add_argument("--render-video", action="store_true", help="Render synthetic clip MP4+GIF with 3D axis overlay.")
    parser.add_argument("--render-only", action="store_true", help="Only render synthetic clip MP4+GIF without regenerating clips.")
    parser.add_argument(
        "--render-clips",
        nargs="+",
        default=["synth_tilted_spin_ccw"],
        help="Synthetic clip names (without .npz) to render when --render-video or --render-only is set.",
    )
    parser.add_argument("--video-dir", type=Path, default=DEFAULT_VIDEO_DIR)
    args = parser.parse_args()

    if args.only_retimed is not None:
        update_retimed_clips(args.out_dir, args.only_retimed)
    elif not args.render_only:
        generate_dataset(
            source_dir=args.source,
            out_dir=args.out_dir,
            speed_factors=tuple(args.speed_factors),
            max_vel_fraction=args.max_vel_fraction,
            include_originals=not args.no_originals,
            revolutions=args.revolutions,
            period_s=args.period_s,
        )

    if args.render_video or args.render_only:
        for clip_name in args.render_clips:
            mp4, gif = render_synthetic_video(args.out_dir / f"{clip_name}.npz", args.video_dir)
            print(f"MP4: {mp4} ({mp4.stat().st_size / 1024:.0f} KB)")
            print(f"GIF: {gif} ({gif.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
