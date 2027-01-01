"""Canonical ALLEX right-hand specification shared by every backend.

The numbers are copied from ``third_party/allex_model`` (MJCF v0.2.0, velocity limits from the URDF)
so that this module imports without the upstream clone or a simulator. The unit tests compare them
with the compiled upstream model.

Palm frame (``R_Palm_Link``): ``+X`` is the palmar normal, ``-Z`` points along the fingers and ``-Y``
points to the thumb side. The origin lies on the surface of the palm pad.

Quaternions in this package are ``wxyz``.
"""

from __future__ import annotations

import math
from typing import Any, Final, Literal

import numpy as np

from .rotations import quat_to_matrix

CouplingMode = Literal["quartic", "linear"]

FINGERS: Final = ("Thumb", "Index", "Middle", "Ring", "Little")

# --- Joint order ----------------------------------------------------------------------------------
ACTIVE_JOINT_NAMES: Final[tuple[str, ...]] = (
    "R_Thumb_Yaw_Joint",
    "R_Thumb_CMC_Joint",
    "R_Thumb_MCP_Joint",
    *(f"R_{finger}_{joint}_Joint" for finger in FINGERS[1:] for joint in ("ABAD", "MCP", "PIP")),
)
PASSIVE_JOINT_NAMES: Final[tuple[str, ...]] = (
    "R_Thumb_IP_Joint",
    *(f"R_{finger}_DIP_Joint" for finger in FINGERS[1:]),
)
# Kinematic-tree order: the three active joints of a finger, then its passive joint. This is also the
# qpos order of the generated MJCF. Backends that reorder joints must map them by name.
JOINT_NAMES: Final[tuple[str, ...]] = tuple(
    name
    for finger in range(5)
    for name in (*ACTIVE_JOINT_NAMES[3 * finger : 3 * finger + 3], PASSIVE_JOINT_NAMES[finger])
)
ACTUATOR_NAMES: Final[tuple[str, ...]] = tuple(
    name.replace("_Joint", "_Position") for name in ACTIVE_JOINT_NAMES
)

NUM_ACTIVE: Final = len(ACTIVE_JOINT_NAMES)
NUM_PASSIVE: Final = len(PASSIVE_JOINT_NAMES)
NUM_JOINTS: Final = len(JOINT_NAMES)

ACTIVE_IN_FULL: Final = tuple(JOINT_NAMES.index(name) for name in ACTIVE_JOINT_NAMES)
PASSIVE_IN_FULL: Final = tuple(JOINT_NAMES.index(name) for name in PASSIVE_JOINT_NAMES)
# Position of the driving joint (thumb MCP, finger PIP) in the active order.
COUPLING_PARENT: Final = tuple(3 * finger + 2 for finger in range(5))

# --- Bodies and sites -----------------------------------------------------------------------------
PALM_LINK_NAME: Final = "R_Palm_Link"
PALM_SITE_NAME: Final = "R_Palm_Center"
# Sites in the MJCF and links in the URDF. Each origin lies on the surface of the fingertip pad.
FINGERTIP_NAMES: Final[tuple[str, ...]] = tuple(f"R_{finger}_Fingertip" for finger in FINGERS)
# Canonical 16-link hand contact map matching every collision body under R_Palm_Link (Palm + 5x Proximal/Middle/Distal).
HAND_CONTACT_LINK_NAMES: Final[tuple[str, ...]] = (
    PALM_LINK_NAME,
    *(f"R_{finger}_{seg}_Link" for finger in FINGERS for seg in ("Proximal", "Middle", "Distal")),
)
NUM_HAND_CONTACT_LINKS: Final = len(HAND_CONTACT_LINK_NAMES)  # 16
DISTAL_CONTACT_INDICES: Final[tuple[int, ...]] = tuple(3 + 3 * i for i in range(len(FINGERS)))  # (3, 6, 9, 12, 15)
HAND_CONTACT_LINK_PATTERN: Final = f"R_(Palm|({'|'.join(FINGERS)})_(Proximal|Middle|Distal))_Link"
FINGERTIP_PAIR_INDICES: Final[tuple[tuple[int, int], ...]] = (
    (0, 1), (0, 2), (0, 3), (0, 4),
    (1, 2), (1, 3), (1, 4),
    (2, 3), (2, 4),
    (3, 4),
)  # fmt: skip
NUM_FINGERTIP_PAIRS: Final = len(FINGERTIP_PAIR_INDICES)  # 10
_PAIR_I: Final[tuple[int, ...]] = tuple(i for i, _ in FINGERTIP_PAIR_INDICES)
_PAIR_J: Final[tuple[int, ...]] = tuple(j for _, j in FINGERTIP_PAIR_INDICES)
MOUNT_LINK_NAME: Final = "allex_hand_mount"
MOUNT_CHAIN: Final = ("R_Forearm_Link", "R_Wrist_Roll_Link", "R_Wrist_Pitch_Link", PALM_LINK_NAME)

# --- Distal coupling ------------------------------------------------------------------------------
# passive = c0 + c1 q + c2 q^2 + c3 q^3 + c4 q^4. One row per finger, thumb first.
_THUMB_QUARTIC = (-0.0015, 0.6651, 0.0186, 0.1224, -0.0696)
_FINGER_QUARTIC = (-0.003849, 0.4269, 0.06589, 0.136, -0.04621)
_THUMB_LINEAR = (0.0, 0.731884995, 0.0, 0.0, 0.0)
_FINGER_LINEAR = (0.0, 0.656296489, 0.0, 0.0, 0.0)
COUPLING_POLYCOEF: Final[dict[str, tuple[tuple[float, ...], ...]]] = {
    "quartic": (_THUMB_QUARTIC, *(_FINGER_QUARTIC,) * 4),  # MJCF, exact linkage
    "linear": (_THUMB_LINEAR, *(_FINGER_LINEAR,) * 4),  # URDF and USD mimic joints
}

# Solver parameters of the MuJoCo equality constraints. The upstream defaults make the coupling a spring
# of about 0.04 N m/rad, because MuJoCo scales the constraint with the tiny inertia of the distal link.
# One newton at a fingertip then bends the distal joint by 16 degrees, unlike a mechanical linkage.
COUPLING_SOLREF: Final = (0.004, 1.0)
COUPLING_SOLIMP: Final = (0.99, 0.999, 0.001, 0.5, 2.0)

# --- Active joint parameters ----------------------------------------------------------------------
_ABAD_LIMIT = 0.523599


def _per_joint(thumb: tuple[float, float, float], finger: tuple[float, float, float]) -> np.ndarray:
    values = np.array((*thumb, *finger * 4), dtype=np.float64)
    values.flags.writeable = False
    return values


JOINT_LOWER: Final = _per_joint((-2.617994, 0.0, 0.0), (-_ABAD_LIMIT, -0.174532, 0.0))
JOINT_UPPER: Final = _per_joint((0.0, 1.570796, 1.570796), (_ABAD_LIMIT, 1.570796, 1.9198622))
KP: Final = _per_joint((40.0, 40.0, 20.0), (20.0, 40.0, 20.0))  # N m / rad
KV: Final = _per_joint((1.0, 1.0, 0.5), (0.5, 1.0, 0.5))  # N m s / rad
EFFORT_LIMIT: Final = _per_joint((1.5, 4.5, 3.0), (3.5, 5.0, 3.0))  # N m
ARMATURE: Final = _per_joint((0.00801347, 0.00339975, 0.00154476), (1.53134e-4, 0.00388912, 0.00154476))
FRICTIONLOSS: Final = _per_joint((0.03874, 0.05879, 0.01850), (0.01379956, 0.04563921, 0.02103825))
# Only the URDF declares these. MuJoCo does not enforce a joint velocity limit.
VELOCITY_LIMIT: Final = _per_joint((5.0, 8.0, 8.0), (8.0, 8.0, 10.0))  # rad / s

# --- Fixed mount ----------------------------------------------------------------------------------
# The fingers point to world +X and droop by 10 degrees, so the palmar normal is 10 degrees from +Z.
# This reproduces the direction of gravity in the palm frame of the Dex5s task the clips come from.
MOUNT_TILT_DEG: Final = 10.0
PALM_POS_W: Final = (0.0, 0.0, 0.30)
_HALF_PITCH = -0.5 * math.radians(90.0 - MOUNT_TILT_DEG)
PALM_QUAT_W: Final = (math.cos(_HALF_PITCH), 0.0, math.sin(_HALF_PITCH), 0.0)
# Sum of the upstream link offsets with both wrist joints at zero. The frames stay parallel.
PALM_POS_IN_FOREARM: Final = (0.0095, 0.0, -0.3925)

# --- Ready grasp ----------------------------------------------------------------------------------
# Close to the first frame of clip_007, with about 0.15 rad more flexion, which presses the thumb and fingers on the pen.
# Commanded as position targets, it holds the nominal pen at the pose below. It is also the origin of
# the relative joint observation and of the ``default_pose`` action mode.
DEFAULT_JOINT_POS: Final = np.array(
    (-1.69, 1.08, 0.15, -0.02, 0.44, 0.15, 0.25, 0.90, 0.15, 0.33, 1.33, 0.17, 0.44, 1.55, 0.23)
)
DEFAULT_JOINT_POS.flags.writeable = False
READY_PEN_POS_PALM: Final = (0.0379, -0.0066, -0.0745)
READY_PEN_QUAT_PALM: Final = (0.6915, 0.2237, -0.5600, 0.3978)

PALM_NORMAL: Final = (1.0, 0.0, 0.0)
FINGER_DIRECTION: Final = (0.0, 0.0, -1.0)


def palm_rotation_w() -> np.ndarray:
    """Rotation matrix that maps palm-frame vectors to the world frame."""
    tilt = math.radians(MOUNT_TILT_DEG)
    s, c = math.sin(tilt), math.cos(tilt)
    return np.array(((s, 0.0, -c), (0.0, 1.0, 0.0), (c, 0.0, s)))


def forearm_pos_w() -> np.ndarray:
    """World position of ``R_Forearm_Link``, whose orientation equals that of the palm."""
    return np.asarray(PALM_POS_W) - palm_rotation_w() @ np.asarray(PALM_POS_IN_FOREARM)


_GRAVITY_DIR_PALM: Final[np.ndarray] = palm_rotation_w().T @ np.array((0.0, 0.0, -1.0), dtype=np.float64)
_GRAVITY_DIR_PALM.flags.writeable = False


def gravity_dir_palm() -> np.ndarray:
    """Unit world gravity vector ``[0, 0, -1]`` expressed in ``R_Palm_Link`` (matches torso IMU + arm FK)."""
    return _GRAVITY_DIR_PALM


def eval_coupled_joints(active, mode: CouplingMode = "quartic") -> np.ndarray:
    """Passive joint angles ``(..., 5)`` for active joint angles ``(..., 15)``."""
    parent = np.asarray(active)[..., COUPLING_PARENT]
    c0, c1, c2, c3, c4 = np.asarray(COUPLING_POLYCOEF[mode], dtype=parent.dtype).T
    return c0 + parent * (c1 + parent * (c2 + parent * (c3 + parent * c4)))


def coupled_joint_gradient(active, mode: CouplingMode = "quartic") -> np.ndarray:
    """Derivative ``(..., 5)`` of each passive joint with respect to its driving joint."""
    parent = np.asarray(active)[..., COUPLING_PARENT]
    _, c1, c2, c3, c4 = np.asarray(COUPLING_POLYCOEF[mode], dtype=parent.dtype).T
    return c1 + parent * (2 * c2 + parent * (3 * c3 + parent * 4 * c4))


def expand_joints(active, mode: CouplingMode = "quartic") -> np.ndarray:
    """All 20 joint angles, in :data:`JOINT_NAMES` order, for the 15 active ones."""
    active = np.asarray(active)
    full = np.empty((*active.shape[:-1], NUM_JOINTS), dtype=active.dtype)
    full[..., ACTIVE_IN_FULL] = active
    full[..., PASSIVE_IN_FULL] = eval_coupled_joints(active, mode)
    return full


# --- Analytical fingertip forward kinematics relative to R_Palm_Link ------------------------------
# Exact link transforms, joint axes and fingertip site offsets extracted from ``ALLEX.xml`` (v0.2.0)
# in proximal-to-distal order for each of the 5 fingers (Thumb, Index, Middle, Ring, Little).
# Storing them as frozen NumPy constants keeps blind proprioceptive FK simulator-free and zero-vision.
_IDENTITY_QUAT = (1.0, 0.0, 0.0, 0.0)
_FINGER_TAIL_POS = (
    (-0.003817, 0.0, -0.0061246),
    (0.0, 0.0, -0.052),
    (0.0019932, 0.0, -0.0188952),
)
_FINGER_TAIL_QUAT = (
    (0.9848078, 0.0, 0.1736482, 0.0),
    _IDENTITY_QUAT,
    _IDENTITY_QUAT,
)
_FINGER_AXES = (
    (1.0, 0.0, 0.0),
    (0.0, -1.0, 0.0),
    (0.0, -1.0, 0.0),
    (0.0, -1.0, 0.0),
)

FK_LINK_POS: Final[np.ndarray] = np.array(
    (
        # Thumb: Yaw -> Proximal -> Middle -> Distal
        (
            (0.0098263, -0.0210097, 0.0360889),
            (0.0, -0.0139985, -0.0323434),
            (0.0, -0.0501371, 0.0137939),
            (0.0, -0.022, 0.0),
        ),
        # Index: Roll -> Proximal -> Middle -> Distal
        ((-0.0186259, -0.0330567, -0.0383928), *_FINGER_TAIL_POS),
        # Middle
        ((-0.0197378, -0.0111686, -0.0403088), *_FINGER_TAIL_POS),
        # Ring
        ((-0.0197763, 0.0108314, -0.0403090), *_FINGER_TAIL_POS),
        # Little
        ((-0.0185852, 0.0327196, -0.0383938), *_FINGER_TAIL_POS),
    ),
    dtype=np.float64,
)
FK_LINK_POS.flags.writeable = False

_RAW_FK_LINK_QUAT = np.array(
    (
        (
            (0.9948891, -0.0466857, 0.0607223, 0.0657952),
            (0.9910033, 0.1338374, 0.0, 0.0),
            _IDENTITY_QUAT,
            _IDENTITY_QUAT,
        ),
        ((0.983335, -0.0474832, -0.172299, 0.0333266), *_FINGER_TAIL_QUAT),
        ((0.9848078, 0.0, -0.1736482, 0.0), *_FINGER_TAIL_QUAT),
        ((0.983335, 0.0474832, -0.172299, -0.0333266), *_FINGER_TAIL_QUAT),
        ((0.9789237, 0.0947675, -0.1682582, -0.0664584), *_FINGER_TAIL_QUAT),
    ),
    dtype=np.float64,
)
FK_LINK_QUAT: Final[np.ndarray] = _RAW_FK_LINK_QUAT / np.linalg.norm(_RAW_FK_LINK_QUAT, axis=-1, keepdims=True)
FK_LINK_QUAT.flags.writeable = False

FK_JOINT_AXIS: Final[np.ndarray] = np.array(
    (
        ((0.0, 0.0, -1.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
        _FINGER_AXES,
        _FINGER_AXES,
        _FINGER_AXES,
        _FINGER_AXES,
    ),
    dtype=np.float64,
)
FK_JOINT_AXIS.flags.writeable = False

FK_FINGERTIP_POS: Final[np.ndarray] = np.array(
    (
        (0.0, -0.011, -0.006),
        (0.0075, 0.0, -0.011),
        (0.0075, 0.0, -0.011),
        (0.0075, 0.0, -0.011),
        (0.0075, 0.0, -0.011),
    ),
    dtype=np.float64,
)
FK_FINGERTIP_POS.flags.writeable = False

_FK_LINK_ROT: Final[np.ndarray] = quat_to_matrix(FK_LINK_QUAT).astype(np.float64)
_FK_LINK_ROT.flags.writeable = False
_FK_LINK_ROT_T: Final[np.ndarray] = np.swapaxes(_FK_LINK_ROT, -2, -1).copy()
_FK_LINK_ROT_T.flags.writeable = False

_TORCH_FK_CACHE: dict[tuple[Any, Any], tuple[Any, ...]] = {}
_TORCH_COUPLING_CACHE: dict[tuple[str, Any, Any], Any] = {}
_TORCH_PAIR_CACHE: dict[Any, tuple[Any, Any]] = {}


def _cross_np(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.stack(
        (
            u[..., 1] * v[..., 2] - u[..., 2] * v[..., 1],
            u[..., 2] * v[..., 0] - u[..., 0] * v[..., 2],
            u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0],
        ),
        axis=-1,
    )


def _cross_torch(u, v):
    import torch

    return torch.stack(
        (
            u[..., 1] * v[..., 2] - u[..., 2] * v[..., 1],
            u[..., 2] * v[..., 0] - u[..., 0] * v[..., 2],
            u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0],
        ),
        dim=-1,
    )


def fingertip_fk_palm(active_joint_pos, mode: CouplingMode = "quartic") -> np.ndarray:
    """Analytical fingertip positions ``(..., 5, 3)`` in ``R_Palm_Link`` from motor angles alone.

    Uses only the 15 active encoder angles ``active_joint_pos`` plus the mechanical distal linkage
    model :func:`eval_coupled_joints` (zero vision, zero object state, zero simulator dependency).
    """
    q_active = np.asarray(active_joint_pos, dtype=np.float64)
    if q_active.ndim < 1 or q_active.shape[-1] != NUM_ACTIVE:
        raise ValueError(f"active_joint_pos must have shape (..., {NUM_ACTIVE}), got {q_active.shape}")
    batch = q_active.shape[:-1]
    q_passive = eval_coupled_joints(q_active, mode)
    q_finger = np.concatenate((q_active.reshape(*batch, 5, 3), q_passive[..., None]), axis=-1)

    v = np.broadcast_to(FK_FINGERTIP_POS, (*batch, 5, 3)).astype(np.float64, copy=True)
    for k in (3, 2, 1, 0):
        angle = q_finger[..., :, k : k + 1]
        c = np.cos(angle)
        s = np.sin(angle)
        u = FK_JOINT_AXIS[:, k, :]
        u_dot_v = np.sum(u * v, axis=-1, keepdims=True)
        v = v * c + _cross_np(u, v) * s + u * (u_dot_v * (1.0 - c))
        v = np.einsum("fij,...fj->...fi", _FK_LINK_ROT[:, k], v) + FK_LINK_POS[:, k]
    return v


def fingertip_fk_and_vel_palm(
    active_joint_pos,
    active_joint_vel,
    mode: CouplingMode = "quartic",
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical fingertip positions and linear velocities ``(..., 5, 3)`` in ``R_Palm_Link``.

    Uses only motor encoder angles and velocities ``(q_active, qdot_active)`` plus the distal
    linkage polynomial and its analytical derivative (zero vision, zero simulator dependency).
    """
    q_active = np.asarray(active_joint_pos, dtype=np.float64)
    qdot_active = np.asarray(active_joint_vel, dtype=np.float64)
    if q_active.ndim < 1 or q_active.shape[-1] != NUM_ACTIVE:
        raise ValueError(f"active_joint_pos must have shape (..., {NUM_ACTIVE}), got {q_active.shape}")
    if qdot_active.shape != q_active.shape:
        raise ValueError(
            f"active_joint_vel shape {qdot_active.shape} does not match active_joint_pos shape {q_active.shape}"
        )
    batch = q_active.shape[:-1]
    q_passive = eval_coupled_joints(q_active, mode)
    qdot_passive = coupled_joint_gradient(q_active, mode) * qdot_active[..., COUPLING_PARENT]
    q_finger = np.concatenate((q_active.reshape(*batch, 5, 3), q_passive[..., None]), axis=-1)
    qdot_finger = np.concatenate((qdot_active.reshape(*batch, 5, 3), qdot_passive[..., None]), axis=-1)

    p = np.broadcast_to(FK_FINGERTIP_POS, (*batch, 5, 3)).astype(np.float64, copy=True)
    v = np.zeros_like(p)
    for k in (3, 2, 1, 0):
        angle = q_finger[..., :, k : k + 1]
        omega = qdot_finger[..., :, k : k + 1]
        c = np.cos(angle)
        s = np.sin(angle)
        one_minus_c = 1.0 - c
        u = FK_JOINT_AXIS[:, k, :]
        p_rot = p * c + _cross_np(u, p) * s + u * (np.sum(u * p, axis=-1, keepdims=True) * one_minus_c)
        v_rot = v * c + _cross_np(u, v) * s + u * (np.sum(u * v, axis=-1, keepdims=True) * one_minus_c)
        v_rot = v_rot + omega * _cross_np(u, p_rot)
        rot = _FK_LINK_ROT[:, k]
        p = np.einsum("fij,...fj->...fi", rot, p_rot) + FK_LINK_POS[:, k]
        v = np.einsum("fij,...fj->...fi", rot, v_rot)
    return p, v


def fingertip_pairwise_distances(fingertips_palm) -> np.ndarray:
    """Pairwise Euclidean distances ``(..., 10)`` across all 10 fingertip pairs in :data:`FINGERTIP_PAIR_INDICES`."""
    tips = np.asarray(fingertips_palm, dtype=np.float64)
    if tips.ndim < 2 or tips.shape[-2:] != (len(FINGERS), 3):
        raise ValueError(f"fingertips_palm must have shape (..., 5, 3), got {tips.shape}")
    diff = tips[..., _PAIR_I, :] - tips[..., _PAIR_J, :]
    return np.sqrt(np.sum(diff * diff, axis=-1) + 1e-12)


def _get_torch_coupling_coeffs(mode: CouplingMode, device: Any, dtype: Any):
    import torch

    if mode not in COUPLING_POLYCOEF:
        raise ValueError(f"Unknown coupling mode {mode!r}")
    key = (mode, device, dtype)
    cached = _TORCH_COUPLING_CACHE.get(key)
    if cached is None:
        coeffs = torch.tensor(COUPLING_POLYCOEF[mode], dtype=dtype, device=device)  # (5, 5)
        parent_idx = torch.tensor(COUPLING_PARENT, dtype=torch.long, device=device)
        cached = (coeffs, parent_idx)
        _TORCH_COUPLING_CACHE[key] = cached
    return cached


def eval_coupled_joints_torch(active_joint_pos, mode: CouplingMode = "quartic"):
    """PyTorch mirror of :func:`eval_coupled_joints` running vectorized on CPU/CUDA with zero sync."""
    import torch

    if isinstance(active_joint_pos, torch.Tensor):
        q = active_joint_pos if active_joint_pos.is_floating_point() else active_joint_pos.to(torch.float32)
    else:
        q = torch.as_tensor(active_joint_pos, dtype=torch.float32)
    if q.ndim < 1 or q.shape[-1] != NUM_ACTIVE:
        raise ValueError(f"active_joint_pos must have shape (..., {NUM_ACTIVE}), got {tuple(q.shape)}")
    coeffs, parent_idx = _get_torch_coupling_coeffs(mode, q.device, q.dtype)
    parent = q.index_select(-1, parent_idx)
    c0, c1, c2, c3, c4 = coeffs.unbind(-1)
    return c0 + parent * (c1 + parent * (c2 + parent * (c3 + parent * c4)))


def coupled_joint_gradient_torch(active_joint_pos, mode: CouplingMode = "quartic"):
    """PyTorch GPU-safe mirror of :func:`coupled_joint_gradient` with cached polynomial coefficients."""
    import torch

    if isinstance(active_joint_pos, torch.Tensor):
        q = active_joint_pos if active_joint_pos.is_floating_point() else active_joint_pos.to(torch.float32)
    else:
        q = torch.as_tensor(active_joint_pos, dtype=torch.float32)
    if q.ndim < 1 or q.shape[-1] != NUM_ACTIVE:
        raise ValueError(f"active_joint_pos must have shape (..., {NUM_ACTIVE}), got {tuple(q.shape)}")
    coeffs, parent_idx = _get_torch_coupling_coeffs(mode, q.device, q.dtype)
    parent = q.index_select(-1, parent_idx)
    _, c1, c2, c3, c4 = coeffs.unbind(-1)
    return c1 + parent * (2.0 * c2 + parent * (3.0 * c3 + parent * (4.0 * c4)))


def _get_torch_fk_constants(device: Any, dtype: Any):
    import torch

    key = (device, dtype)
    cached = _TORCH_FK_CACHE.get(key)
    if cached is None:
        cached = (
            torch.tensor(FK_LINK_POS, dtype=dtype, device=device),
            torch.tensor(_FK_LINK_ROT_T, dtype=dtype, device=device),
            torch.tensor(FK_JOINT_AXIS, dtype=dtype, device=device),
            torch.tensor(FK_FINGERTIP_POS, dtype=dtype, device=device),
        )
        _TORCH_FK_CACHE[key] = cached
    return cached


def fingertip_fk_palm_torch(active_joint_pos, mode: CouplingMode = "quartic"):
    """PyTorch mirror of :func:`fingertip_fk_palm`, vectorized on CPU/CUDA with zero host sync."""
    import torch

    if isinstance(active_joint_pos, torch.Tensor):
        q_active = active_joint_pos if active_joint_pos.is_floating_point() else active_joint_pos.to(torch.float32)
    else:
        q_active = torch.as_tensor(active_joint_pos, dtype=torch.float32)
    if q_active.ndim < 1 or q_active.shape[-1] != NUM_ACTIVE:
        raise ValueError(f"active_joint_pos must have shape (..., {NUM_ACTIVE}), got {tuple(q_active.shape)}")

    batch = q_active.shape[:-1]
    q_passive = eval_coupled_joints_torch(q_active, mode)
    q_finger = torch.cat((q_active.reshape(*batch, 5, 3), q_passive.unsqueeze(-1)), dim=-1)
    link_pos, link_rot_t, joint_axis, tip_pos = _get_torch_fk_constants(q_active.device, q_active.dtype)

    v = tip_pos.expand(*batch, 5, 3)
    for k in (3, 2, 1, 0):
        angle = q_finger[..., :, k : k + 1]
        c = torch.cos(angle)
        s = torch.sin(angle)
        u = joint_axis[:, k, :]
        u_dot_v = (u * v).sum(dim=-1, keepdim=True)
        v = v * c + _cross_torch(u, v) * s + u * (u_dot_v * (1.0 - c))
        v = torch.matmul(v.unsqueeze(-2), link_rot_t[:, k]).squeeze(-2) + link_pos[:, k]
    return v


def fingertip_fk_and_vel_palm_torch(
    active_joint_pos,
    active_joint_vel,
    mode: CouplingMode = "quartic",
):
    """PyTorch mirror of :func:`fingertip_fk_and_vel_palm`, vectorized on CPU/CUDA with zero host sync."""
    import torch

    if isinstance(active_joint_pos, torch.Tensor):
        q_active = active_joint_pos if active_joint_pos.is_floating_point() else active_joint_pos.to(torch.float32)
    else:
        q_active = torch.as_tensor(active_joint_pos, dtype=torch.float32)
    if isinstance(active_joint_vel, torch.Tensor):
        qdot_active = active_joint_vel.to(device=q_active.device, dtype=q_active.dtype)
    else:
        qdot_active = torch.as_tensor(active_joint_vel, device=q_active.device, dtype=q_active.dtype)
    if q_active.ndim < 1 or q_active.shape[-1] != NUM_ACTIVE:
        raise ValueError(f"active_joint_pos must have shape (..., {NUM_ACTIVE}), got {tuple(q_active.shape)}")
    if qdot_active.shape != q_active.shape:
        raise ValueError(
            f"active_joint_vel shape {tuple(qdot_active.shape)} does not match active_joint_pos shape {tuple(q_active.shape)}"
        )

    batch = q_active.shape[:-1]
    _, parent_idx = _get_torch_coupling_coeffs(mode, q_active.device, q_active.dtype)
    q_passive = eval_coupled_joints_torch(q_active, mode)
    qdot_passive = coupled_joint_gradient_torch(q_active, mode) * qdot_active.index_select(-1, parent_idx)
    q_finger = torch.cat((q_active.reshape(*batch, 5, 3), q_passive.unsqueeze(-1)), dim=-1)
    qdot_finger = torch.cat((qdot_active.reshape(*batch, 5, 3), qdot_passive.unsqueeze(-1)), dim=-1)
    link_pos, link_rot_t, joint_axis, tip_pos = _get_torch_fk_constants(q_active.device, q_active.dtype)

    p = tip_pos.expand(*batch, 5, 3)
    v = torch.zeros_like(p)
    for k in (3, 2, 1, 0):
        angle = q_finger[..., :, k : k + 1]
        omega = qdot_finger[..., :, k : k + 1]
        c = torch.cos(angle)
        s = torch.sin(angle)
        one_minus_c = 1.0 - c
        u = joint_axis[:, k, :]
        p_rot = p * c + _cross_torch(u, p) * s + u * ((u * p).sum(dim=-1, keepdim=True) * one_minus_c)
        v_rot = v * c + _cross_torch(u, v) * s + u * ((u * v).sum(dim=-1, keepdim=True) * one_minus_c)
        v_rot = v_rot + omega * _cross_torch(u, p_rot)
        rot_t = link_rot_t[:, k]
        p = torch.matmul(p_rot.unsqueeze(-2), rot_t).squeeze(-2) + link_pos[:, k]
        v = torch.matmul(v_rot.unsqueeze(-2), rot_t).squeeze(-2)
    return p, v


def fingertip_pairwise_distances_torch(fingertips_palm):
    """PyTorch mirror of :func:`fingertip_pairwise_distances`, vectorized on CPU/CUDA with zero host sync."""
    import torch

    if isinstance(fingertips_palm, torch.Tensor):
        tips = fingertips_palm if fingertips_palm.is_floating_point() else fingertips_palm.to(torch.float32)
    else:
        tips = torch.as_tensor(fingertips_palm, dtype=torch.float32)
    if tips.ndim < 2 or tips.shape[-2:] != (len(FINGERS), 3):
        raise ValueError(f"fingertips_palm must have shape (..., 5, 3), got {tuple(tips.shape)}")
    pair_idx = _TORCH_PAIR_CACHE.get(tips.device)
    if pair_idx is None:
        pair_idx = (
            torch.tensor(_PAIR_I, dtype=torch.long, device=tips.device),
            torch.tensor(_PAIR_J, dtype=torch.long, device=tips.device),
        )
        _TORCH_PAIR_CACHE[tips.device] = pair_idx
    idx_i, idx_j = pair_idx
    diff = tips.index_select(-2, idx_i) - tips.index_select(-2, idx_j)
    return torch.sqrt((diff * diff).sum(dim=-1) + 1e-12)
