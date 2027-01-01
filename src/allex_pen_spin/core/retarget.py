"""Retarget the human pen-spinning keypoints of ``unitree_dex5s_pen_spin`` to the ALLEX right hand.

Conventions of the source clips
    ``raw_hand_keypoints (T, 21, 3)`` and ``raw_object_pose (T, 7)`` are expressed in the wrist frame:
    ``+X`` along the fingers, ``+Y`` to the thumb, ``-Z`` out of the palm. Quaternions are ``wxyz`` and
    the pen axis is the local ``X`` axis.

Method
    ALLEX fingers are about 13 percent shorter than the recorded ones, so the solver follows the
    direction of every human phalanx instead of absolute fingertip positions. The raw pen overlaps the
    recorded fingers by up to a centimetre. The solver therefore also keeps the human contact pattern
    (which phalanx touches the pen, where, and from which side), forbids penetration of the ALLEX
    collision meshes, and estimates a smooth correction of the pen pose.

    A warm-started damped least-squares pass solves the frames in order. A Gauss-Newton pass over the
    whole clip then minimizes the same objective together with velocity and acceleration costs. Three
    different starts are compared and the one with the lowest cost is kept. A final polish trades the
    recorded offsets for less penetration. The distal joints are always computed from the coupling polynomial and are never free variables.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import mujoco
import numpy as np

from .. import paths
from . import allex_hand as hand
from .pen import PEN_GEOM_NAME, PEN_JOINT_NAME
from .motion import FRAME_DT, PenSpinClip
from .rotations import angular_velocity, continuous_quats, finite_difference, matrix_to_quat, normalize, quat_to_matrix, rotvec_to_matrix

# Rows are the ALLEX palm axes in the source wrist frame. The determinant is +1, so a right hand stays one.
RAW_TO_PALM = np.array(((0.0, 0.0, -1.0), (0.0, -1.0, 0.0), (-1.0, 0.0, 0.0)))

# Source keypoints: wrist, then CMC/MCP, MCP/PIP, IP/DIP and tip of thumb, index, middle, ring, little.
_CHAIN = np.arange(1, 21).reshape(5, 4)
FINGER_MCP_KEYPOINTS = _CHAIN[1:, 0]

NUM_X = hand.NUM_ACTIVE + 6  # active joints, pen translation, pen rotation vector


@dataclass(frozen=True)
class RetargetConfig:
    """Scales of the residuals. Each error is divided by its scale before squaring."""

    bone_direction_scale: float = 0.25  # rad, approximately
    thumb_tip_scale_m: float = 0.015
    joint_rest_scale: float = 2.5  # rad, resolves otherwise free directions
    # Offset between a phalanx and the pen axis, which preserves the side on which it touches the pen.
    offset_scale_m: float = 0.010
    offset_contact_m: float = 0.0155  # smallest target length: pen radius plus half a finger
    offset_ambiguous_m: float = 0.006  # shorter recorded offsets have no reliable direction
    offset_fade_m: tuple[float, float] = (0.020, 0.035)
    contact_scale_m: float = 0.003
    penetration_scale_m: float = 0.0004
    self_penetration_scale_m: float = 0.0008
    pen_offset_scale_m: float = 0.006
    pen_rotation_scale: float = 0.12
    joint_velocity_scale: float = 0.12  # rad per frame
    joint_acceleration_scale: float = 0.015  # rad per frame^2
    pen_velocity_scale_m: float = 0.0025
    pen_acceleration_scale_m: float = 0.0005
    pen_rotation_velocity_scale: float = 0.05
    pen_rotation_acceleration_scale: float = 0.012
    # Human bone-to-pen-axis distance at which a contact counts fully and not at all.
    contact_near_m: float = 0.014
    contact_far_m: float = 0.022
    query_range_m: float = 0.030
    raw_smoothing_frames: float = 1.5
    speed_limit_fraction: float = 0.9
    first_frame_iterations: int = 60
    frame_iterations: int = 3
    selection_iterations: int = 6  # per starting solution
    trajectory_iterations: int = 25  # in total for the selected solution
    # The search follows the recorded offsets closely to find the right side of the pen. The last
    # iterations then relax them in favour of clean contact.
    polish_offset_scale_m: float = 0.040
    polish_penetration_scale_m: float = 0.0002
    polish_self_penetration_scale_m: float = 0.0004
    polish_iterations: int = 15


@dataclass
class HumanClip:
    """Source motion in the ALLEX palm frame, aligned at the knuckles."""

    name: str
    dt: float
    keypoints: np.ndarray  # (T, 21, 3)
    pen_pos: np.ndarray  # (T, 3)
    pen_rot: np.ndarray  # (T, 3, 3)
    alignment: dict[str, float] = field(default_factory=dict)


def _gaussian_smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return values
    radius = int(np.ceil(3 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.concatenate((np.repeat(values[:1], radius, 0), values, np.repeat(values[-1:], radius, 0)))
    flat = padded.reshape(len(padded), -1)
    smooth = np.stack([np.convolve(column, kernel, mode="valid") for column in flat.T], axis=1)
    return smooth.reshape(values.shape)


# --- MuJoCo model of the hand and pen --------------------------------------------------------------
class HandPenModel:
    """Kinematics, Jacobians and signed distances in the palm frame."""

    def __init__(self, scene: Path = paths.PEN_SCENE_MJCF):
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        m = self.model
        names = [m.joint(i).name for i in range(hand.NUM_JOINTS)]
        if names != list(hand.JOINT_NAMES):
            raise ValueError("The scene must list the hand joints first and in canonical order")
        self.palm = m.body(hand.PALM_LINK_NAME).id
        self.pen_geom = m.geom(PEN_GEOM_NAME).id
        self.pen_qpos = m.joint(PEN_JOINT_NAME).qposadr[0]
        self.pen_radius, self.pen_half = m.geom_size[self.pen_geom, :2]
        # Start of each phalanx: joint origins, then a point near the end of the distal link.
        self.chain = []
        self.link_geoms: list[list[int]] = []
        for finger in hand.FINGERS:
            bodies = [m.body(f"R_{finger}_{part}_Link").id for part in ("Proximal", "Middle", "Distal")]
            end = (0.0, -0.022, 0.0) if finger == "Thumb" else (0.0, 0.0, -0.022)
            self.chain.append([(body, np.zeros(3)) for body in bodies] + [(bodies[2], np.array(end))])
            for body in bodies:
                self.link_geoms.append([g for g in range(m.ngeom) if m.geom_bodyid[g] == body and m.geom_contype[g]])
        self.hand_geoms = [g for g in range(m.ngeom) if m.geom_contype[g] == 1]
        self.geom_link = {geom: link for link, geoms in enumerate(self.link_geoms) for geom in geoms}
        self.tip_sites = [m.site(name).id for name in hand.FINGERTIP_NAMES]
        mujoco.mj_kinematics(m, self.data)
        self.palm_pos = self.data.xpos[self.palm].copy()
        self.palm_rot = self.data.xmat[self.palm].reshape(3, 3).copy()
        self._jacobian = np.zeros((3, m.nv))

    def set_state(self, active: np.ndarray, pen_pos: np.ndarray, pen_rot: np.ndarray) -> None:
        data = self.data
        data.qpos[: hand.NUM_JOINTS] = hand.expand_joints(active)
        data.qpos[self.pen_qpos : self.pen_qpos + 3] = self.palm_pos + self.palm_rot @ pen_pos
        data.qpos[self.pen_qpos + 3 : self.pen_qpos + 7] = matrix_to_quat(self.palm_rot @ pen_rot)
        mujoco.mj_kinematics(self.model, data)
        mujoco.mj_comPos(self.model, data)
        gradient = hand.coupled_joint_gradient(active)
        self._expand = np.zeros((hand.NUM_JOINTS, hand.NUM_ACTIVE))
        self._expand[hand.ACTIVE_IN_FULL, range(hand.NUM_ACTIVE)] = 1.0
        self._expand[hand.PASSIVE_IN_FULL, hand.COUPLING_PARENT] = gradient
        self._pen_pos = np.asarray(pen_pos)

    def to_palm(self, world: np.ndarray) -> np.ndarray:
        return (world - self.palm_pos) @ self.palm_rot

    def jacobian(self, body: int, world_point: np.ndarray) -> np.ndarray:
        """Palm-frame Jacobian of a hand point with respect to the active joints."""
        mujoco.mj_jac(self.model, self.data, self._jacobian, None, world_point, body)
        return self.palm_rot.T @ self._jacobian[:, : hand.NUM_JOINTS] @ self._expand

    def chain_points(self) -> list[list[tuple[int, np.ndarray]]]:
        """World position of the four chain points of every finger."""
        xpos, xmat = self.data.xpos, self.data.xmat
        return [[(b, xpos[b] + xmat[b].reshape(3, 3) @ p) for b, p in finger] for finger in self.chain]

    def fingertips(self) -> np.ndarray:
        return self.to_palm(self.data.site_xpos[self.tip_sites])

    def fingertip_trajectory(self, active: np.ndarray, mode: hand.CouplingMode) -> np.ndarray:
        """Palm-frame fingertips ``(T, 5, 3)``."""
        result = np.empty((len(active), 5, 3))
        for frame, joints in enumerate(hand.expand_joints(np.asarray(active, dtype=np.float64), mode)):
            self.data.qpos[: hand.NUM_JOINTS] = joints
            mujoco.mj_kinematics(self.model, self.data)
            result[frame] = self.fingertips()
        return result

    def pen_distances(self, limit: float) -> list[tuple[int, float, np.ndarray, np.ndarray]]:
        """``(geom, distance, hand point, pen point)`` for hand geoms within ``limit`` of the pen."""
        m, d = self.model, self.data
        center, axis = d.geom_xpos[self.pen_geom], d.geom_xmat[self.pen_geom].reshape(3, 3)[:, 2]
        offsets = d.geom_xpos[self.hand_geoms] - center
        along = np.clip(offsets @ axis, -self.pen_half, self.pen_half)
        gap = np.linalg.norm(offsets - along[:, None] * axis, axis=1) - m.geom_rbound[self.hand_geoms] - self.pen_radius
        result, segment = [], np.zeros(6)
        for index in np.flatnonzero(gap < limit):
            geom = self.hand_geoms[index]
            distance = mujoco.mj_geomDistance(m, d, geom, self.pen_geom, limit, segment)
            if distance < limit:
                result.append((geom, distance, segment[:3].copy(), segment[3:].copy()))
        return result

    def distance_gradient(self, geom: int, distance: float, on_hand: np.ndarray, on_pen: np.ndarray) -> np.ndarray | None:
        """Gradient of a signed distance with respect to the retargeting variables."""
        delta = self.palm_rot.T @ (on_pen - on_hand)
        length = np.linalg.norm(delta)
        if length < 1e-7:
            return None
        normal = delta / length * (1.0 if distance > 0 else -1.0)
        gradient = np.empty(NUM_X)
        gradient[:15] = -normal @ self.jacobian(self.model.geom_bodyid[geom], on_hand)
        gradient[15:18] = normal
        gradient[18:21] = np.cross(self.to_palm(on_pen) - self._pen_pos, normal)
        return gradient

    def self_penetrations(self) -> list[tuple[float, np.ndarray]]:
        """Depth and gradient of every overlap between two hand links."""
        m, d = self.model, self.data
        mujoco.mj_collision(m, d)
        result = []
        for contact in d.contact[: d.ncon]:
            if contact.dist >= 0 or self.pen_geom in (contact.geom1, contact.geom2):
                continue
            if 1 != m.geom_contype[contact.geom1] or 1 != m.geom_contype[contact.geom2]:
                continue
            normal = self.palm_rot.T @ contact.frame[:3]
            first, second = (self.jacobian(m.geom_bodyid[g], contact.pos) for g in (contact.geom1, contact.geom2))
            gradient = np.zeros(NUM_X)
            gradient[:15] = normal @ (second - first)
            result.append((contact.dist, gradient))
        return result


# --- Source motion --------------------------------------------------------------------------------
def load_human_clip(path: Path, model: HandPenModel, config: RetargetConfig) -> HumanClip:
    """Read a source clip, map it to the palm frame and align the knuckles."""
    with np.load(path, allow_pickle=False) as archive:
        keypoints = archive["raw_hand_keypoints"].astype(np.float64)
        pen = archive["raw_object_pose"].astype(np.float64)
    if keypoints.shape[1:] != (21, 3) or pen.shape != (len(keypoints), 7):
        raise ValueError(f"Unexpected raw arrays in {path}: {keypoints.shape}, {pen.shape}")
    keypoints = keypoints @ RAW_TO_PALM.T
    pen_pos = pen[:, :3] @ RAW_TO_PALM.T
    pen_rot = RAW_TO_PALM @ quat_to_matrix(pen[:, 3:])

    model.set_state(np.zeros(hand.NUM_ACTIVE), np.zeros(3), np.eye(3))
    robot = np.array([model.to_palm(finger[0][1]) for finger in model.chain_points()[1:]])
    human = keypoints[:, FINGER_MCP_KEYPOINTS].mean(axis=0)
    # The pen is not scaled, so neither is the hand. The knuckle spread shows that this is adequate.
    shift = robot.mean(axis=0) - human.mean(axis=0)
    centred_robot, centred_human = robot - robot.mean(0), human - human.mean(0)
    residual = np.linalg.norm(robot - human - shift, axis=1)
    alignment = {
        "scale": 1.0,
        "knuckle_width_ratio_allex_to_human": float(np.linalg.norm(robot[3] - robot[0]) / np.linalg.norm(human[3] - human[0])),
        "knuckle_best_fit_scale": float(np.sum(centred_robot * centred_human) / np.sum(centred_human**2)),
        "knuckle_residual_mm": float(1e3 * residual.max()),
        "translation_m": [float(v) for v in shift],
    }
    keypoints, pen_pos = keypoints + shift, pen_pos + shift

    sigma = config.raw_smoothing_frames
    keypoints, pen_pos = _gaussian_smooth(keypoints, sigma), _gaussian_smooth(pen_pos, sigma)
    quats = normalize(_gaussian_smooth(continuous_quats(matrix_to_quat(pen_rot)), sigma))
    return HumanClip(path.stem, FRAME_DT, keypoints, pen_pos, quat_to_matrix(quats), alignment)


@dataclass
class Targets:
    """Per-frame quantities that do not depend on the solution."""

    directions: np.ndarray  # (T, 5, 3, 3) unit phalanx directions
    thumb_tip: np.ndarray  # (T, 3)
    contact: np.ndarray  # (T, 15) weight of each phalanx in the contact pattern
    fraction: np.ndarray  # (T, 15) point along each phalanx that is nearest to the pen
    along: np.ndarray  # (T, 15) coordinate of the nearest point on the pen axis
    offset: np.ndarray  # (T, 15, 3) from that pen point to the phalanx point
    offset_weight: np.ndarray  # (T, 15)
    pen_pos: np.ndarray  # (T, 3)
    pen_rot: np.ndarray  # (T, 3, 3)


def nearest_to_pen(chains: np.ndarray, pen_pos: np.ndarray, pen_axis: np.ndarray, half: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closest points of 15 phalanges and the pen axis, for chain points ``(T, 5, 4, 3)``.

    Returns the fraction along each phalanx, the coordinate along the pen, and the offset vector from
    the pen point to the phalanx point.
    """
    start, end = chains[:, :, :3].reshape(-1, 15, 3), chains[:, :, 1:].reshape(-1, 15, 3)
    fraction = np.linspace(0, 1, 41)
    points = start[:, :, None] + fraction[:, None] * (end - start)[:, :, None]
    relative = points - pen_pos[:, None, None]
    along = np.clip(np.einsum("tbsi,ti->tbs", relative, pen_axis), -half, half)
    offset = relative - along[..., None] * pen_axis[:, None, None]
    nearest = np.linalg.norm(offset, axis=-1).argmin(axis=-1)[..., None]
    return (
        fraction[nearest[..., 0]],
        np.take_along_axis(along, nearest, -1)[..., 0],
        np.take_along_axis(offset, nearest[..., None], 2)[:, :, 0],
    )


def build_targets(clip: HumanClip, model: HandPenModel, config: RetargetConfig) -> Targets:
    joints = clip.keypoints[:, _CHAIN]  # (T, 5, 4, 3)
    directions = normalize(np.diff(joints, axis=2))
    starts, ends = joints[:, :, :3].reshape(-1, 15, 3), joints[:, :, 1:].reshape(-1, 15, 3)
    axis = clip.pen_rot[..., 0]
    fraction, along, offset = nearest_to_pen(joints, clip.pen_pos, axis, model.pen_half)
    distance = np.linalg.norm(offset, axis=-1)
    span = config.contact_far_m - config.contact_near_m
    contact = np.clip((config.contact_far_m - distance) / span, 0, 1)

    near, far = config.offset_fade_m
    offset_weight = np.clip(distance / config.offset_ambiguous_m, 0, 1) * np.clip((far - distance) / (far - near), 0, 1)
    offset = offset * (np.maximum(distance, config.offset_contact_m) / np.maximum(distance, 1e-6))[..., None]

    # Move the pen with the phalanges it touches, which end elsewhere on the shorter ALLEX fingers.
    model.set_state(np.zeros(hand.NUM_ACTIVE), np.zeros(3), np.eye(3))
    chains = model.chain_points()
    lengths = np.array([[np.linalg.norm(c[i + 1][1] - c[i][1]) for i in range(3)] for c in chains])
    bases = np.array([model.to_palm(c[0][1]) for c in chains])
    bases[0] = joints[:, 0, 0].mean(axis=0)
    steps = directions * lengths[..., None]
    robot_starts = bases[None, :, None] + np.concatenate((np.zeros_like(steps[:, :, :1]), np.cumsum(steps, 2)[:, :, :2]), axis=2)
    robot_points = (robot_starts + fraction.reshape(-1, 5, 3)[..., None] * steps).reshape(-1, 15, 3)
    human_points = starts + fraction[..., None] * (ends - starts)
    weight = contact[..., None]
    shift = np.sum(weight * (robot_points - human_points), axis=1) / (np.sum(weight, axis=1) + 0.5)
    pen_pos = clip.pen_pos + _gaussian_smooth(shift, 5.0)

    human_thumb = np.linalg.norm(np.diff(joints[:, 0], axis=1), axis=-1).sum(-1).mean()
    reach = lengths[0].sum() / human_thumb
    thumb_tip = joints[:, 0, 0] + reach * (joints[:, 0, 3] - joints[:, 0, 0])
    return Targets(directions, thumb_tip, contact, fraction, along, offset, offset_weight, pen_pos, clip.pen_rot)


# --- Optimization ---------------------------------------------------------------------------------
class Retargeter:
    _speed_weight = (1 / 0.002) ** 2  # 1 / rad^2 per frame

    def __init__(self, scene: Path = paths.PEN_SCENE_MJCF, config: RetargetConfig = RetargetConfig()):
        self.model = HandPenModel(scene)
        self.config = config
        self.lower = np.concatenate((hand.JOINT_LOWER, np.full(6, -np.inf)))
        self.upper = np.concatenate((hand.JOINT_UPPER, np.full(6, np.inf)))
        c = config
        self.velocity_weight = 1 / np.array([c.joint_velocity_scale] * 15 + [c.pen_velocity_scale_m] * 3 + [c.pen_rotation_velocity_scale] * 3) ** 2
        self.acceleration_weight = 1 / np.array([c.joint_acceleration_scale] * 15 + [c.pen_acceleration_scale_m] * 3 + [c.pen_rotation_acceleration_scale] * 3) ** 2
        self.prior_weight = 1 / np.array([c.joint_rest_scale] * 15 + [c.pen_offset_scale_m] * 3 + [c.pen_rotation_scale] * 3) ** 2
        self.prior = np.concatenate((0.5 * (hand.JOINT_LOWER + hand.JOINT_UPPER), np.zeros(6)))
        self.prior[3:15:3] = 0.0

    def pen_pose(self, targets: Targets, frame: int, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return targets.pen_pos[frame] + x[15:18], rotvec_to_matrix(x[18:21]) @ targets.pen_rot[frame]

    def linearize(self, targets: Targets, frame: int, x: np.ndarray, config: RetargetConfig | None = None) -> tuple[float, np.ndarray, np.ndarray]:
        """Cost, half gradient and Gauss-Newton Hessian of the terms that involve a single frame."""
        config, model = config or self.config, self.model
        pen_pos, pen_rot = self.pen_pose(targets, frame, x)
        model.set_state(x[:15], pen_pos, pen_rot)
        chains = model.chain_points()
        points = np.array([[model.to_palm(point) for _, point in chain] for chain in chains])
        jacobians = np.array([[model.jacobian(body, point) for body, point in chain] for chain in chains])

        # Direction of every phalanx, and the position of the thumb tip.
        bones, bone_jacobians = np.diff(points, axis=1), np.diff(jacobians, axis=1)
        lengths = np.linalg.norm(bones, axis=-1, keepdims=True)
        scale = 1 / (lengths * config.bone_direction_scale)
        residual = np.concatenate((
            (scale * (bones - lengths * targets.directions[frame])).ravel(),
            (points[0, 3] - targets.thumb_tip[frame]) / config.thumb_tip_scale_m,
        ))  # fmt: skip
        rows = np.concatenate((
            (scale[..., None] * bone_jacobians).reshape(-1, 15),
            jacobians[0, 3] / config.thumb_tip_scale_m,
        ))  # fmt: skip
        gradient, hessian = np.zeros(NUM_X), np.zeros((NUM_X, NUM_X))
        gradient[:15] = rows.T @ residual
        hessian[:15, :15] = rows.T @ rows
        cost = residual @ residual

        # Offset of nearby phalanges from the pen axis.
        near = np.flatnonzero(targets.offset_weight[frame] > 0)
        if len(near):
            finger, bone = near // 3, near % 3
            fraction = targets.fraction[frame, near, None]
            lever = targets.along[frame, near, None] * pen_rot[:, 0]
            touch = points[finger, bone] + fraction * bones[finger, bone]
            scale = np.sqrt(targets.offset_weight[frame, near, None]) / config.offset_scale_m
            residual = (scale * (touch - pen_pos - lever - targets.offset[frame, near])).ravel()
            rows = np.zeros((len(near), 3, NUM_X))
            rows[..., :15] = jacobians[finger, bone] + fraction[..., None] * bone_jacobians[finger, bone]
            rows[..., 15:18] = -np.eye(3)
            rows[..., 18:21] = np.cross(np.eye(3), lever[:, None])  # Rotation of the pen point.
            rows = (scale[..., None] * rows).reshape(-1, NUM_X)
            gradient += rows.T @ residual
            hessian += rows.T @ rows
            cost += residual @ residual

        nearest: dict[int, tuple] = {}
        active: list[tuple[float, float, np.ndarray]] = []
        for geom, distance, on_hand, on_pen in model.pen_distances(config.query_range_m):
            link = model.geom_link.get(geom)
            if link is not None and (link not in nearest or distance < nearest[link][1]):
                nearest[link] = (geom, distance, on_hand, on_pen)
            if distance < 0:
                row = model.distance_gradient(geom, distance, on_hand, on_pen)
                if row is not None:
                    active.append((distance, config.penetration_scale_m, row))
        for link, query in nearest.items():
            weight = targets.contact[frame, link]
            if query[1] > 0 and weight > 0:
                row = model.distance_gradient(*query)
                if row is not None:
                    active.append((query[1], config.contact_scale_m / np.sqrt(weight), row))
        active += [(depth, config.self_penetration_scale_m, row) for depth, row in model.self_penetrations()]
        for value, scale, row in active:
            cost += (value / scale) ** 2
            gradient += value / scale**2 * row
            hessian += np.outer(row, row) / scale**2

        error = x - self.prior
        cost += error @ (self.prior_weight * error)
        gradient += self.prior_weight * error
        hessian[np.diag_indices(NUM_X)] += self.prior_weight
        return cost, gradient, hessian

    def _free(self, x: np.ndarray, gradient: np.ndarray) -> np.ndarray:
        """Variables that are not held at a joint limit by the gradient."""
        return ~(((x <= self.lower) & (gradient > 0)) | ((x >= self.upper) & (gradient < 0)))

    def solve_sequential(self, targets: Targets, initial: np.ndarray, *, reverse: bool = False) -> np.ndarray:
        """Damped least squares per frame, warm-started from and tied to the frame solved before it."""
        config = self.config
        frames = len(targets.pen_pos)
        solution = np.empty((frames, NUM_X))
        x = self.prior.copy()
        x[:15] = initial
        step_limit = config.speed_limit_fraction * hand.VELOCITY_LIMIT * FRAME_DT
        previous = None
        for frame in reversed(range(frames)) if reverse else range(frames):
            for _ in range(config.first_frame_iterations if previous is None else config.frame_iterations):
                _, gradient, hessian = self.linearize(targets, frame, x)
                if previous is not None:
                    gradient = gradient + self.velocity_weight * (x - previous)
                    hessian = hessian + np.diag(self.velocity_weight)
                free = self._free(x, gradient)
                damped = hessian[np.ix_(free, free)] + 1e-2 * np.diag(np.diag(hessian)[free])
                step = np.zeros(NUM_X)
                step[free] = -np.linalg.solve(damped, gradient[free])
                x = np.clip(x + step * min(1.0, 0.3 / np.abs(step[:15]).max(initial=1e-9)), self.lower, self.upper)
            if previous is not None:
                x[:15] = np.clip(x[:15], previous[:15] - step_limit, previous[:15] + step_limit)
            solution[frame] = previous = x
        return solution

    def _smoothness(self, x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Cost, half gradient, and the joint steps that exceed the speed limit."""
        velocity, acceleration = np.diff(x, axis=0), np.diff(x, 2, axis=0)
        gradient = np.zeros_like(x)
        dv, da = self.velocity_weight * velocity, self.acceleration_weight * acceleration
        gradient[1:] += dv
        gradient[:-1] -= dv
        gradient[2:] += da
        gradient[1:-1] -= 2 * da
        gradient[:-2] += da
        cost = float(np.sum(dv * velocity) + np.sum(da * acceleration))
        # Speed limits as a one-sided penalty, active on few frames.
        limit = self.config.speed_limit_fraction * hand.VELOCITY_LIMIT * FRAME_DT
        excess = np.sign(velocity[:, :15]) * np.maximum(np.abs(velocity[:, :15]) - limit, 0)
        cost += float(np.sum(self._speed_weight * excess**2))
        gradient[1:, :15] += self._speed_weight * excess
        gradient[:-1, :15] -= self._speed_weight * excess
        return cost, gradient, excess != 0

    def _solve_banded(self, hessians, gradient, speeding, free, damping: float) -> np.ndarray:
        """Solve the block pentadiagonal Gauss-Newton system by pairing frames into tridiagonal blocks."""
        frames = len(gradient)
        padded = frames + frames % 2
        n = NUM_X
        speed = np.zeros((frames - 1, n))
        speed[:, :15] = self._speed_weight * speeding
        link = self.velocity_weight + speed
        diagonal = np.zeros((padded, n))
        first, second = np.zeros((padded, n)), np.zeros((padded, n))  # Couplings to t+1 and t+2.
        diagonal[1:frames] += link
        diagonal[: frames - 1] += link
        first[: frames - 1] -= link
        a = self.acceleration_weight
        diagonal[2:frames] += a
        diagonal[1 : frames - 1] += 4 * a
        diagonal[: frames - 2] += a
        first[: frames - 2] -= 2 * a
        first[1 : frames - 1] -= 2 * a
        second[: frames - 2] += a

        mask = np.zeros((padded, n))
        mask[:frames] = free
        first[:-1] *= mask[:-1] * mask[1:]
        second[:-2] *= mask[:-2] * mask[2:]
        rhs = np.zeros((padded, n))
        rhs[:frames] = -gradient * free
        index = np.arange(n)
        blocks = np.zeros((padded, n, n))
        blocks[:frames] = hessians * mask[:frames, :, None] * mask[:frames, None, :]
        blocks[:, index, index] += (diagonal * (1 + damping) + damping * blocks[:, index, index]) * mask + (1 - mask)

        pairs = padded // 2
        main = np.zeros((pairs, 2 * n, 2 * n))
        main[:, :n, :n], main[:, n:, n:] = blocks[0::2], blocks[1::2]
        main[:, index, n + index] = main[:, n + index, index] = first[0::2]
        upper = np.zeros((pairs, 2 * n, 2 * n))  # From pair k to pair k + 1.
        upper[:, index, index] = second[0::2]
        upper[:, n + index, index] = first[1::2]
        upper[:, n + index, n + index] = second[1::2]
        right = rhs.reshape(pairs, 2 * n)
        factor = np.empty_like(main)
        for k in range(pairs):  # Block Thomas elimination.
            if k:
                main[k] -= upper[k - 1].T @ factor[k - 1]
                right[k] -= upper[k - 1].T @ right[k - 1]
            solved = np.linalg.solve(main[k], np.column_stack((upper[k], right[k])))
            factor[k], right[k] = solved[:, :-1], solved[:, -1]
        for k in range(pairs - 2, -1, -1):
            right[k] -= factor[k] @ right[k + 1]
        return right.reshape(padded, n)[:frames]

    def refine(
        self, targets: Targets, x: np.ndarray, iterations: int, config: RetargetConfig | None = None
    ) -> tuple[np.ndarray, list[float]]:
        """Levenberg-Marquardt over the whole clip."""
        frames, damping, history = len(x), 1e-2, []

        def evaluate(candidate):
            terms = [self.linearize(targets, t, candidate[t], config) for t in range(frames)]
            smooth_cost, smooth_gradient, speeding = self._smoothness(candidate)
            cost = sum(term[0] for term in terms) + smooth_cost
            return cost, np.array([t[1] for t in terms]) + smooth_gradient, np.array([t[2] for t in terms]), speeding

        cost, gradient, hessians, speeding = evaluate(x)
        for _ in range(iterations):
            history.append(float(cost))
            step = self._solve_banded(hessians, gradient, speeding, self._free(x, gradient), damping)
            candidate = np.clip(x + np.clip(step, -0.2, 0.2), self.lower, self.upper)
            new = evaluate(candidate)
            if new[0] < cost:
                improvement = (cost - new[0]) / cost
                x, (cost, gradient, hessians, speeding) = candidate, new
                damping = max(damping / 4, 1e-6)
                if improvement < 1e-4:
                    break
            else:
                damping *= 8
                if damping > 1e4:
                    break
        history.append(float(cost))
        return x, history

    def solve(self, targets: Targets) -> tuple[np.ndarray, list[float]]:
        """Refine the most promising of three sequential solutions.

        On which side a fingertip passes the pen is a discrete choice, so the objective has local minima.
        A forward pass from two poses and a backward pass make this choice differently.
        """
        config = self.config
        starts = ((hand.DEFAULT_JOINT_POS, False), (self.prior[:15], False), (hand.DEFAULT_JOINT_POS, True))
        candidates = [
            self.refine(targets, self.solve_sequential(targets, pose, reverse=reverse), config.selection_iterations)
            for pose, reverse in starts
        ]
        x, first = min(candidates, key=lambda candidate: candidate[1][-1])
        x, rest = self.refine(targets, x, config.trajectory_iterations - config.selection_iterations)
        relaxed = replace(
            config,
            offset_scale_m=config.polish_offset_scale_m,
            penetration_scale_m=config.polish_penetration_scale_m,
            self_penetration_scale_m=config.polish_self_penetration_scale_m,
        )
        x, _ = self.refine(targets, x, config.polish_iterations, relaxed)
        return x, first[:-1] + rest

    def to_clip(self, targets: Targets, x: np.ndarray, name: str, dt: float) -> PenSpinClip:
        """Convert a solution to the stored clip format."""
        joint_pos = x[:, :15].astype(np.float32).clip(hand.JOINT_LOWER.astype(np.float32), hand.JOINT_UPPER.astype(np.float32))
        poses = [self.pen_pose(targets, frame, x[frame]) for frame in range(len(x))]
        pen_pos = np.array([pose[0] for pose in poses])
        pen_quat = continuous_quats(matrix_to_quat(np.array([pose[1] for pose in poses])))
        return PenSpinClip(
            name=name,
            dt=dt,
            joint_pos=joint_pos,
            joint_vel=finite_difference(joint_pos, dt),
            pen_pos_palm=pen_pos,
            pen_quat_palm=pen_quat,
            pen_lin_vel_palm=finite_difference(pen_pos, dt),
            pen_ang_vel_palm=angular_velocity(pen_quat, dt),
            **{
                f"passive_joint_pos{suffix}": hand.eval_coupled_joints(joint_pos, mode)
                for mode, suffix in (("quartic", ""), ("linear", "_linear"))
            },
            **{
                f"fingertip_pos_palm{suffix}": self.model.fingertip_trajectory(joint_pos, mode)
                for mode, suffix in (("quartic", ""), ("linear", "_linear"))
            },
        )

    def retarget(self, path: Path) -> tuple[PenSpinClip, HumanClip, Targets, np.ndarray, list[float]]:
        human = load_human_clip(path, self.model, self.config)
        targets = build_targets(human, self.model, self.config)
        x, history = self.solve(targets)
        return self.to_clip(targets, x, human.name, human.dt), human, targets, x, history
