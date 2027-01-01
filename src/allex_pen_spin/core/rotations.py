"""Small NumPy rotation helpers. Quaternions are ``wxyz`` and all functions broadcast."""

from __future__ import annotations

import numpy as np


def normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector)
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def quat_to_matrix(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(normalize(quat), -1, 0)
    rows = (
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    )  # fmt: skip
    return np.stack(rows, axis=-1).reshape(*w.shape, 3, 3)


def matrix_to_quat(matrix: np.ndarray) -> np.ndarray:
    """Unit quaternion with ``w >= 0``. Uses the largest component for numerical stability."""
    m = np.asarray(matrix)
    xx, yy, zz = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    squares = np.stack((1 + xx + yy + zz, 1 + xx - yy - zz, 1 - xx + yy - zz, 1 - xx - yy + zz), axis=-1)
    x, y, z = m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]
    xy, xz, yz = m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1]
    candidates = np.stack(
        (
            np.stack((squares[..., 0], x, y, z), axis=-1),
            np.stack((x, squares[..., 1], xy, xz), axis=-1),
            np.stack((y, xy, squares[..., 2], yz), axis=-1),
            np.stack((z, xz, yz, squares[..., 3]), axis=-1),
        ),
        axis=-2,
    )
    best = np.argmax(squares, axis=-1)[..., None, None]
    quat = normalize(np.take_along_axis(candidates, best, axis=-2)[..., 0, :])
    return np.where(quat[..., :1] < 0, -quat, quat)


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(np.asarray(a), -1, 0)
    bw, bx, by, bz = np.moveaxis(np.asarray(b), -1, 0)
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def quat_conjugate(quat: np.ndarray) -> np.ndarray:
    return np.asarray(quat) * np.array((1.0, -1.0, -1.0, -1.0))


def rotvec_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    rotvec = np.asarray(rotvec, dtype=np.float64)
    angle = np.linalg.norm(rotvec, axis=-1)[..., None, None]
    x, y, z = np.moveaxis(rotvec, -1, 0)
    zero = np.zeros_like(x)
    skew = np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=-1).reshape(*x.shape, 3, 3)
    # np.sinc keeps both factors finite at zero angle.
    return np.eye(3) + np.sinc(angle / np.pi) * skew + 0.5 * np.sinc(angle / (2 * np.pi)) ** 2 * skew @ skew


def continuous_quats(quats: np.ndarray) -> np.ndarray:
    """Flip signs along the first axis so that neighbouring quaternions are close."""
    quats = np.array(quats)
    dots = np.sum(quats[1:] * quats[:-1], axis=-1)
    quats[1:] *= np.cumprod(np.where(dots < 0, -1.0, 1.0))[:, None]
    return quats


def finite_difference(values: np.ndarray, dt: float) -> np.ndarray:
    """Forward difference per frame, with the last estimate repeated at the end."""
    values = np.asarray(values)
    if len(values) < 2:
        return np.zeros_like(values)
    velocity = np.diff(values, axis=0) / dt
    return np.concatenate((velocity, velocity[-1:]))


def angular_velocity(quats: np.ndarray, dt: float) -> np.ndarray:
    """Angular velocity in the parent frame, forward differenced like :func:`finite_difference`."""
    quats = np.asarray(quats)
    if len(quats) < 2:
        return np.zeros((len(quats), 3))
    delta = quat_multiply(quats[1:], quat_conjugate(quats[:-1]))
    delta = np.where(delta[..., :1] < 0, -delta, delta)
    sine = np.linalg.norm(delta[..., 1:], axis=-1, keepdims=True)
    angle = 2 * np.arctan2(sine, delta[..., :1])
    velocity = delta[..., 1:] / np.maximum(sine, 1e-12) * angle / dt
    return np.concatenate((velocity, velocity[-1:]))
