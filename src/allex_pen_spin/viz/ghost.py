"""Reusable MuJoCo scene ghost-target pen & 3D spin-axis visual overlays (zero physics cost)."""

from __future__ import annotations

import mujoco
import numpy as np

from ..core import allex_hand as hand
from ..core.pen import NOMINAL_PEN
from ..core.rotations import quat_multiply, quat_to_matrix


def add_ghost_pen_to_scene(
    scene: mujoco.MjvScene,
    ref_pos_palm: np.ndarray,
    ref_quat_palm: np.ndarray,
    *,
    alpha: float = 0.36,
) -> None:
    """Inject a semi-transparent green ghost target pen (with orange/blue caps) into ``scene``."""
    palm_rot = hand.palm_rotation_w()
    pen_pos_w = np.asarray(hand.PALM_POS_W, dtype=np.float64) + palm_rot @ np.asarray(ref_pos_palm, dtype=np.float64)
    pen_quat_w = quat_multiply(
        np.asarray(hand.PALM_QUAT_W, dtype=np.float64),
        np.asarray(ref_quat_palm, dtype=np.float64),
    )
    pen_rot_w = quat_to_matrix(pen_quat_w)
    x_axis, y_axis, z_axis = pen_rot_w[:, 0], pen_rot_w[:, 1], pen_rot_w[:, 2]
    cyl_rot = np.column_stack((y_axis, z_axis, x_axis)).astype(np.float64)

    r = NOMINAL_PEN.radius * 1.06
    half = NOMINAL_PEN.half_length
    cap_half = 0.014
    shaft_half = half - 2.0 * cap_half

    parts = (
        (pen_pos_w, np.array([r, shaft_half, 0.0]), np.array([0.15, 0.95, 0.55, alpha], dtype=np.float32)),
        (
            pen_pos_w + x_axis * (half - cap_half),
            np.array([r * 1.03, cap_half, 0.0]),
            np.array([1.0, 0.45, 0.10, min(0.55, alpha + 0.15)], dtype=np.float32),
        ),
        (
            pen_pos_w - x_axis * (half - cap_half),
            np.array([r * 1.03, cap_half, 0.0]),
            np.array([0.15, 0.55, 1.0, min(0.55, alpha + 0.15)], dtype=np.float32),
        ),
    )
    for pos, size, rgba in parts:
        if scene.ngeom >= scene.maxgeom:
            break
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            size,
            pos,
            cyl_rot.reshape(9),
            rgba,
        )
        geom.category = mujoco.mjtCatBit.mjCAT_DECOR
        scene.ngeom += 1


def add_spin_axis_to_scene(
    scene: mujoco.MjvScene,
    origin_palm: np.ndarray,
    omega_cmd_palm: np.ndarray,
    *,
    max_speed: float = 4.0,
    alpha: float = 0.70,
) -> None:
    """Draw a 3D right-hand-rule target angular-velocity arrow & spin plane ring in ``scene``."""
    omega = np.asarray(omega_cmd_palm, dtype=np.float64)
    speed = float(np.linalg.norm(omega))
    if speed < 1e-4 or scene.ngeom >= scene.maxgeom:
        return
    palm_rot = hand.palm_rotation_w()
    origin_w = np.asarray(hand.PALM_POS_W, dtype=np.float64) + palm_rot @ np.asarray(origin_palm, dtype=np.float64)
    axis_w = palm_rot @ (omega / speed)
    length = 0.045 + 0.065 * min(speed / max(max_speed, 1e-3), 1.5)
    tip_w = origin_w + axis_w * length

    # Arrow along right-hand-rule rotation axis (cyan for +palm-normal, gold/magenta for reversed/tilted)
    is_ccw = float(omega[0]) >= 0.0
    rgba = np.array([0.15, 0.85, 1.0, alpha] if is_ccw else [1.0, 0.65, 0.15, alpha], dtype=np.float32)
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_ARROW,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).reshape(9),
        rgba,
    )
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.0045, origin_w, tip_w)
    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1

    # Translucent ring perpendicular to axis_w (drawn as 16 short capsule segments)
    ref_vec = np.array([0.0, 1.0, 0.0]) if abs(axis_w[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(axis_w, ref_vec)
    u /= np.linalg.norm(u)
    v = np.cross(axis_w, u)
    ring_r = 0.055
    ring_rgba = np.array([rgba[0], rgba[1], rgba[2], 0.30], dtype=np.float32)
    n_seg = 16
    for i in range(n_seg):
        if scene.ngeom >= scene.maxgeom:
            break
        a0 = 2.0 * np.pi * i / n_seg
        a1 = 2.0 * np.pi * (i + 1) / n_seg
        p0 = origin_w + ring_r * (np.cos(a0) * u + np.sin(a0) * v)
        p1 = origin_w + ring_r * (np.cos(a1) * u + np.sin(a1) * v)
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).reshape(9), ring_rgba)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0018, p0, p1)
        g.category = mujoco.mjtCatBit.mjCAT_DECOR
        scene.ngeom += 1
