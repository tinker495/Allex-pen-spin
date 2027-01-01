"""Star graph of palm-normal clips around one cradle hold, with penetration-free bridges.

There is no edge between two spokes. A motion always leaves a spoke for the hub, rests there, and enters the next spoke::

    A[..exit] -> bridge_in_A -> synth_hold_cradle[0..dwell] -> bridge_out_B -> B[entry..]

A bridge joins one spoke frame to ``hub[0]``. The pen is a cylinder, so a pose is only defined up to a turn about the
shaft and an end-for-end swap. Bridges pick the hub pose of this family that is nearest to the spoke, and
``compose_hub_chain`` carries the choice along as a constant body-frame rotation. The pen therefore never jumps by 180
degrees, and its palm-frame velocities stay those of the clips.

A policy that observes the directed shaft does not share this symmetry, so all bridges join poses that point the same
way. A spoke that starts at rest with the pen the other way round is entered through half a turn of a synthetic spin
(``bridges_with_turn``), which is part of its bridge.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np

from ..analysis.clip_feasibility import ClipFeasibilityReport, FeasibilityThresholds, audit_clip_feasibility
from . import allex_hand as hand
from .blind_spec import TILTED_3D_SPIN_CMD, compute_transverse_ang_vel
from .motion import PenSpinClip, sha256_file
from .motion_augment import build_clip_from_trajectory
from .retarget import HandPenModel
from .rotations import matrix_to_quat, normalize, quat_conjugate, quat_multiply, quat_to_matrix, rotvec_to_matrix
from .task_spec import align_pen_axis, pen_axis_error

PALM_CRADLE_HUB_CLIP: Final = "synth_hold_cradle"
PALM_CRADLE_SPOKE_CLIPS: Final = (
    "clip_001", "clip_004", "clip_006", "clip_007",
    "synth_palm_spin_ccw", "synth_palm_spin_cw",
    "synth_palm_spin_ccw_med", "synth_palm_spin_cw_med",
)  # fmt: skip
PALM_CRADLE_CLIPS: Final = (*PALM_CRADLE_SPOKE_CLIPS, PALM_CRADLE_HUB_CLIP)
# Synthetic spins only, from fast to slow. All start with the pen the way round of the hub, so no bridge needs a turn.
SYNTH_SPEEDS: Final = ("", "_mid", "_med", "_slow")


def synth_spin(direction: str, speed: str) -> str:
    """Clip of the synthetic hub for ``"ccw"`` or ``"cw"`` at one of ``SYNTH_SPEEDS``.

    The CCW clips share one five-finger posture. At two speeds they are ``ccw_fast_u`` and ``ccw_med_u``, because ``ccw`` and
    ``ccw_med`` are other clips, with other postures.
    """
    unified = {"": "_fast_u", "_med": "_med_u"} if direction == "ccw" else {}
    return f"synth_palm_spin_{direction}{unified.get(speed, speed)}"


PALM_SYNTH_SPOKE_CLIPS: Final = tuple(synth_spin(direction, speed) for speed in SYNTH_SPEEDS for direction in ("ccw", "cw"))

MANIFEST_SCHEMA: Final = "allex_cradle_hub:1"
MANIFEST_NAME: Final = "cradle_hub.json"
Direction = Literal["in", "out"]
DIRECTIONS: Final[tuple[Direction, ...]] = ("in", "out")

# Stricter than the audit defaults of the source clips.
BRIDGE_THRESHOLDS: Final = FeasibilityThresholds(
    pen_pen_max_mm=0.5, self_pen_max_mm=0.5, max_zero_contact_frac=0.0, max_airborne_streak=0, max_vel_frac=0.90
)
MIN_SPIN_FRAMES: Final = 150  # Spin that a chain keeps before it leaves a spoke and after it enters one.
# Many retargeted frames have a single fingertip on the pen, and a bridge must end on such a frame as it is. The two
# fingertips that hold the pen elsewhere on a bridge may therefore let go this many frames from the spoke.
SPOKE_BLEND_FRAMES: Final = 8
ACTIVE_SPIN_RAD_S: Final = 0.5  # Slower frames do not count toward the nominal spin, as in train_blind_dagger.py.
_DISTAL: Final = np.arange(2, 15, 3)  # Distal rows of the 15 phalanges of HandPenModel.
_QUERY_M: Final = 0.03


@dataclass(frozen=True)
class BridgeSpec:
    """Search ranges and residual scales of the bridge solver."""

    durations: tuple[int, ...] = (25, 30, 35, 40, 45)  # frame intervals
    max_anchors: int = 10
    # Anchor matching.
    match_pos_m: float = 0.015
    match_axis_rad: float = 0.35
    match_joint_rad: float = 1.0  # norm over all joints
    anchor_gap: int = 5  # frames between two ranked anchors
    anchor_penetration_m: float = 0.00045
    anchor_vel_frac: float = 0.85
    # Finger trajectory.
    contact_m: float = 0.0020  # largest gap of a supporting fingertip
    contact_target_m: float = 0.0006
    contact_scale_m: float = 0.0004
    clearance_m: float = 0.0001
    penetration_scale_m: float = 0.00012
    self_penetration_scale_m: float = 0.00015
    vel_scale: float = 0.10  # rad per frame
    acc_scale: float = 0.020  # rad per frame^2
    speed_fraction: float = 0.85
    speed_scale: float = 0.002  # rad per frame
    iterations: int = 60


DEFAULT_BRIDGE: Final = BridgeSpec()


# --- Pen symmetry -------------------------------------------------------------------------------------
def pen_axis(quat: np.ndarray) -> np.ndarray:
    return quat_to_matrix(np.asarray(quat, dtype=np.float64))[..., :, 0]


def _rotvec_to_quat(rotvec: np.ndarray) -> np.ndarray:
    return matrix_to_quat(rotvec_to_matrix(rotvec))


def _quat_to_rotvec(quat: np.ndarray) -> np.ndarray:
    quat = np.where(np.asarray(quat)[..., :1] < 0, -quat, quat)
    sine = np.linalg.norm(quat[..., 1:], axis=-1, keepdims=True)
    return quat[..., 1:] * np.where(sine > 1e-12, 2 * np.arctan2(sine, quat[..., :1]) / np.maximum(sine, 1e-12), 2.0)


def symmetric_hub_quat(spoke_quat: np.ndarray, hub_quat: np.ndarray, roll: float = 0.0) -> tuple[np.ndarray, bool]:
    """Hub pose of the same cylinder that the spoke reaches by the shortest swing of its shaft, and if it swaps ends.

    ``roll`` adds a turn about the shaft, for a pen that still rolls while it comes to rest.
    """
    source, hub = pen_axis(spoke_quat), pen_axis(hub_quat)
    target = align_pen_axis(hub, source)
    cross = np.cross(source, target)
    sine = np.linalg.norm(cross)
    swing = cross / max(sine, 1e-12) * np.arctan2(sine, source @ target)
    quat = quat_multiply(_rotvec_to_quat(swing), normalize(np.asarray(spoke_quat, dtype=np.float64)))
    return normalize(quat_multiply(quat, np.array((np.cos(roll / 2), np.sin(roll / 2), 0.0, 0.0)))), bool(target @ hub < 0)


def body_symmetry(quat: np.ndarray, reference: np.ndarray, tolerance_rad: float = 1e-3) -> np.ndarray:
    """Constant ``g`` with ``quat * g == reference``. Fails unless ``g`` maps the cylinder onto itself."""
    if (error := float(pen_axis_error(pen_axis(quat), pen_axis(reference)))) > tolerance_rad:
        raise ValueError(f"The shafts differ by {np.degrees(error):.3f} deg, which no pen symmetry explains")
    return normalize(quat_multiply(quat_conjugate(normalize(np.asarray(quat, np.float64))), normalize(np.asarray(reference, np.float64))))


# --- Frame checks and anchors ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FrameContact:
    distal_gap_m: np.ndarray  # (5,) signed distance of each distal link to the pen
    pen_penetration_m: float
    self_penetration_m: float


def measure_frame(model: HandPenModel, joint_pos: np.ndarray, pen_pos: np.ndarray, pen_quat: np.ndarray) -> FrameContact:
    model.set_state(np.asarray(joint_pos, np.float64), np.asarray(pen_pos, np.float64), quat_to_matrix(np.asarray(pen_quat, np.float64)))
    gaps, deepest = np.full(15, _QUERY_M), 0.0
    for geom, distance, _, _ in model.pen_distances(_QUERY_M):
        deepest = max(deepest, -distance)
        if (link := model.geom_link.get(geom)) is not None:
            gaps[link] = min(gaps[link], distance)
    overlap = max((-depth for depth, _ in model.self_penetrations()), default=0.0)
    return FrameContact(gaps[_DISTAL], deepest, overlap)


def distal_contact_counts(clip: PenSpinClip, model: HandPenModel, distance_m: float = BRIDGE_THRESHOLDS.contact_distance_m) -> np.ndarray:
    """Distal links per frame within ``distance_m`` of the pen."""
    return np.array([
        int((measure_frame(model, clip.joint_pos[t], clip.pen_pos_palm[t], clip.pen_quat_palm[t]).distal_gap_m < distance_m).sum())
        for t in range(clip.num_frames)
    ])  # fmt: skip


@dataclass(frozen=True)
class AnchorCandidate:
    """One spoke frame that can be joined to ``hub[0]``. ``cost`` is the mismatch, zero at best."""

    frame: int
    cost: float
    axis_err_deg: float
    pos_err_mm: float
    joint_err_rad: float
    flipped: bool


@dataclass(frozen=True)
class SpokeCradleAnchor:
    spoke: str
    exit: AnchorCandidate
    entry: AnchorCandidate

    @property
    def exit_frame(self) -> int:
        return self.exit.frame

    @property
    def entry_frame(self) -> int:
        return self.entry.frame


def anchor_window(num_frames: int, direction: Direction) -> range:
    """Frames of a spoke that may be joined to the hub. Both sides keep at least ``MIN_SPIN_FRAMES`` of a long clip.

    The human clips spin at about 1 rad/s and need some 150 frames for half a turn. The entry window covers more than
    that, so that it holds a frame where the pen points the same way as in the hub.
    """
    if direction == "in":
        return range(min(MIN_SPIN_FRAMES, num_frames // 2), num_frames - 19)
    return range(0, min(240, num_frames // 2) + 1)


def _motion(values: np.ndarray, frame: int, dt: float, max_acc: float = np.inf) -> tuple[np.ndarray, np.ndarray]:
    """Central velocity and acceleration of a trajectory at one frame."""
    values = np.asarray(values, dtype=np.float64)
    if frame == 0:
        return (values[1] - values[0]) / dt, np.zeros_like(values[0])
    before, now, after = values[frame - 1 : frame + 2]
    acc = (after - 2 * now + before) / dt**2
    return (after - before) / (2 * dt), acc * min(1.0, max_acc / max(float(np.linalg.norm(acc)), 1e-9))


def _spin_at(clip: PenSpinClip, frame: int) -> np.ndarray:
    """Central angular velocity. The clips store forward differences."""
    omega = clip.pen_ang_vel_palm.astype(np.float64)
    return omega[frame] if frame == 0 else 0.5 * (omega[frame - 1] + omega[frame])


def rank_spoke_cradle_anchors(
    spoke: PenSpinClip, hub: PenSpinClip, direction: Direction, model: HandPenModel | None = None, spec: BridgeSpec = DEFAULT_BRIDGE
) -> list[AnchorCandidate]:
    """Motion matching of a spoke against ``hub[0]``, best frame first.

    Compares the pen position, the shaft up to an end swap, and the joints. Only frames that could end a clean bridge
    take part: little penetration, a fingertip on the pen, and a margin below the joint speed limits.

    Frames where the pen points the other way than in the hub are dropped, unless there are no others. An end swap is
    harmless for the pen, but a policy that observes the directed reference axis drops the pen on a swapped clip.
    """
    model = model or HandPenModel()
    hub_q, hub_p, hub_quat = (np.asarray(a[0], np.float64) for a in (hub.joint_pos, hub.pen_pos_palm, hub.pen_quat_palm))
    window = anchor_window(spoke.num_frames, direction)
    speed = np.max(np.abs(spoke.joint_vel) / hand.VELOCITY_LIMIT, axis=1)
    found = []
    for frame in window:
        if speed[max(frame - 1, 0) : frame + 1].max() > spec.anchor_vel_frac:
            continue
        contact = measure_frame(model, spoke.joint_pos[frame], spoke.pen_pos_palm[frame], spoke.pen_quat_palm[frame])
        if max(contact.pen_penetration_m, contact.self_penetration_m) > spec.anchor_penetration_m:
            continue
        if contact.distal_gap_m.min() >= spec.contact_m:
            continue
        quat = spoke.pen_quat_palm[frame]
        axis_error = float(pen_axis_error(pen_axis(quat), pen_axis(hub_quat)))
        shift = float(np.linalg.norm(hub_p - spoke.pen_pos_palm[frame]))
        joints = float(np.linalg.norm(hub_q - spoke.joint_pos[frame]))
        flipped = symmetric_hub_quat(quat, hub_quat)[1]
        cost = axis_error / spec.match_axis_rad + shift / spec.match_pos_m + joints / spec.match_joint_rad
        found.append(AnchorCandidate(
            frame, cost, float(np.degrees(axis_error)), 1e3 * shift, joints, flipped
        ))  # fmt: skip
    if not found:
        raise ValueError(f"{spoke.name} has no frame from which a clean bridge ({direction}) could start")
    found = [candidate for candidate in found if not candidate.flipped] or found
    return spread_anchors(sorted(found, key=lambda c: c.cost), spec.anchor_gap)


def spread_anchors(ranked: Sequence[AnchorCandidate], gap: int = DEFAULT_BRIDGE.anchor_gap) -> list[AnchorCandidate]:
    """The anchors that lie at least ``gap`` frames from every better one."""
    kept: list[AnchorCandidate] = []
    for candidate in ranked:
        if all(abs(candidate.frame - other.frame) >= gap for other in kept):
            kept.append(candidate)
    return kept


def match_spoke_cradle_anchors(
    spoke: PenSpinClip, hub: PenSpinClip, model: HandPenModel | None = None, spec: BridgeSpec = DEFAULT_BRIDGE
) -> SpokeCradleAnchor:
    """Best frame to leave the spoke for the hub, and best frame to enter it from there."""
    model = model or HandPenModel()
    leave, enter = (rank_spoke_cradle_anchors(spoke, hub, direction, model, spec)[0] for direction in DIRECTIONS)
    return SpokeCradleAnchor(spoke.name, leave, enter)


# --- Bridge trajectories --------------------------------------------------------------------------------
def quintic_hermite(
    count: int, duration: float, start: Sequence[np.ndarray], end: Sequence[np.ndarray]
) -> np.ndarray:
    """``count`` samples between two ``(position, velocity, acceleration)`` triples."""
    p0, v0, a0 = (np.asarray(v, np.float64) for v in start)
    p1, v1, a1 = (np.asarray(v, np.float64) for v in end)
    s = np.linspace(0, 1, count).reshape(-1, *([1] * p0.ndim))
    v0, v1, a0, a1 = v0 * duration, v1 * duration, a0 * duration**2, a1 * duration**2
    return (
        p0 * (1 - 10 * s**3 + 15 * s**4 - 6 * s**5) + p1 * (10 * s**3 - 15 * s**4 + 6 * s**5)
        + v0 * (s - 6 * s**3 + 8 * s**4 - 3 * s**5) + v1 * (-4 * s**3 + 7 * s**4 - 3 * s**5)
        + a0 * (0.5 * s**2 - 1.5 * s**3 + 1.5 * s**4 - 0.5 * s**5) + a1 * (0.5 * s**3 - s**4 + 0.5 * s**5)
    )  # fmt: skip


@dataclass(frozen=True)
class _Boundary:
    """Spoke side of a bridge."""

    joint_pos: np.ndarray
    joint_vel: np.ndarray
    joint_beyond: np.ndarray  # neighbour of the anchor on the spoke, outside the bridge
    pen_pos: np.ndarray
    pen_vel: np.ndarray
    pen_acc: np.ndarray
    pen_quat: np.ndarray
    omega: np.ndarray

    @classmethod
    def of(cls, spoke: PenSpinClip, frame: int, direction: Direction) -> _Boundary:
        velocity, acceleration = _motion(spoke.pen_pos_palm, frame, spoke.dt, max_acc=4.0)
        return cls(
            joint_pos=spoke.joint_pos[frame].astype(np.float64),
            joint_vel=_motion(spoke.joint_pos, frame, spoke.dt)[0],
            joint_beyond=spoke.joint_pos[max(frame - 1, 0) if direction == "in" else frame + 1].astype(np.float64),
            pen_pos=spoke.pen_pos_palm[frame].astype(np.float64),
            pen_vel=velocity,
            pen_acc=acceleration,
            pen_quat=normalize(spoke.pen_quat_palm[frame].astype(np.float64)),
            omega=_spin_at(spoke, frame),
        )


def bridge_pen_trajectory(
    spoke: PenSpinClip, frame: int, hub: PenSpinClip, direction: Direction, intervals: int
) -> tuple[np.ndarray, np.ndarray]:
    """Pen path ``(T, 3)`` and ``(T, 4)`` between a spoke frame and rest at ``hub[0]``, C1 at both ends.

    The rotation is a quintic in the rotation vector relative to the spoke pose. If the spoke turns about the axis of the
    shortest arc, this is a slerp along that arc whose speed ramps to zero at the hub.
    """
    edge = _Boundary.of(spoke, frame, direction)
    duration, sign = intervals * spoke.dt, 1.0 if direction == "in" else -1.0
    zero = np.zeros(3)
    # Shaft roll is free, so let it run out instead of turning it back.
    roll = float(np.clip(sign * (edge.omega @ pen_axis(edge.pen_quat)) * duration / 2, -1.0, 1.0))
    hub_quat, _ = symmetric_hub_quat(edge.pen_quat, hub.pen_quat_palm[0], roll)
    arc = _quat_to_rotvec(quat_multiply(hub_quat, quat_conjugate(edge.pen_quat)))
    ends_pos = [(edge.pen_pos, edge.pen_vel, edge.pen_acc), (hub.pen_pos_palm[0], zero, zero)]
    ends_rot = [(zero, edge.omega, zero), (arc, zero, zero)]
    if direction == "out":
        ends_pos.reverse()
        ends_rot.reverse()
    position = quintic_hermite(intervals + 1, duration, *ends_pos)
    rotvec = quintic_hermite(intervals + 1, duration, *ends_rot)
    return position, normalize(quat_multiply(_rotvec_to_quat(rotvec), edge.pen_quat))


class _FingerSolver:
    """Levenberg-Marquardt over the finger joints of all inner frames, for a given pen path."""

    def __init__(
        self, model: HandPenModel, pen_pos: np.ndarray, pen_quat: np.ndarray, before: np.ndarray, after: np.ndarray, dt: float, spec: BridgeSpec, direction: Direction
    ):  # fmt: skip
        self.model, self.pen_pos, self.pen_rot, self.spec = model, pen_pos, quat_to_matrix(pen_quat), spec
        self.before, self.after = before, after  # frames next to the bridge, for C1 joints
        self.step_limit = spec.speed_fraction * hand.VELOCITY_LIMIT * dt
        count = len(pen_pos)
        # A fingertip that is off the pen on the spoke frame comes back gradually, not within one frame.
        from_spoke = np.arange(count) if direction == "in" else np.arange(count)[::-1]
        s = np.clip(from_spoke / SPOKE_BLEND_FRAMES, 0, 1)
        self.contact_weight = s * s * (3 - 2 * s)
        eye = np.eye(count + 2)
        self.d1, self.d2 = np.diff(eye, axis=0), np.diff(eye, 2, axis=0)

    def frame_terms(self, t: int, q: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        spec, model = self.spec, self.model
        model.set_state(q, self.pen_pos[t], self.pen_rot[t])
        rows: list[tuple[float, float, np.ndarray]] = []
        nearest: dict[int, tuple] = {}
        for query in model.pen_distances(_QUERY_M):
            geom, distance = query[:2]
            link = model.geom_link.get(geom)
            if link is not None and link % 3 == 2 and (link not in nearest or distance < nearest[link][1]):
                nearest[link] = query
            if distance < spec.clearance_m and (row := model.distance_gradient(*query)) is not None:
                rows.append((distance - spec.clearance_m, spec.penetration_scale_m, row))
        # The two nearest fingertips must hold the pen, whichever they are. The third is only encouraged to.
        for rank, query in enumerate(sorted(nearest.values(), key=lambda query: query[1])[:3]):
            if query[1] > spec.contact_target_m and (row := model.distance_gradient(*query)) is not None:
                rows.append((query[1] - spec.contact_target_m, spec.contact_scale_m * (1 if rank < 2 else 8) / self.contact_weight[t], row))
        rows += [(depth, spec.self_penetration_scale_m, row) for depth, row in model.self_penetrations()]
        if not rows:
            return 0.0, np.zeros(hand.NUM_ACTIVE), np.zeros((hand.NUM_ACTIVE, hand.NUM_ACTIVE))
        residual = np.array([value / scale for value, scale, _ in rows])
        jacobian = np.array([row[: hand.NUM_ACTIVE] / scale for _, scale, row in rows])
        return float(residual @ residual), jacobian.T @ residual, jacobian.T @ jacobian

    def evaluate(self, q: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Cost, half gradient and Gauss-Newton matrix over the flattened inner frames."""
        spec, count, joints = self.spec, len(q), hand.NUM_ACTIVE
        inner = count - 2
        terms = [self.frame_terms(t, q[t]) for t in range(1, count - 1)]
        padded = np.concatenate((self.before[None], q, self.after[None]))
        velocity, acceleration = self.d1 @ padded, self.d2 @ padded
        excess = np.sign(velocity) * np.maximum(np.abs(velocity) - self.step_limit, 0)
        cost = sum(term[0] for term in terms) + float(
            np.sum((velocity / spec.vel_scale) ** 2) + np.sum((acceleration / spec.acc_scale) ** 2) + np.sum((excess / spec.speed_scale) ** 2)
        )
        gradient = self.d1.T @ (velocity / spec.vel_scale**2 + excess / spec.speed_scale**2) + self.d2.T @ acceleration / spec.acc_scale**2
        gradient = gradient[2:-2] + np.array([term[1] for term in terms])
        hessian = np.zeros((inner, joints, inner, joints))
        free = slice(2, -2)
        smooth = self.d1.T @ self.d1 / spec.vel_scale**2 + self.d2.T @ self.d2 / spec.acc_scale**2
        for joint in range(joints):
            speeding = self.d1.T @ ((excess[:, joint] != 0)[:, None] * self.d1) / spec.speed_scale**2
            hessian[:, joint, :, joint] = (smooth + speeding)[free, free]
        for t, term in enumerate(terms):
            hessian[t, :, t, :] += term[2]
        return cost, gradient.ravel(), hessian.reshape(inner * joints, inner * joints)

    def solve(self, q: np.ndarray) -> tuple[np.ndarray, float]:
        lower, upper = hand.JOINT_LOWER, hand.JOINT_UPPER
        cost, gradient, hessian = self.evaluate(q)
        damping, small = 1e-3, 0
        for _ in range(self.spec.iterations):
            inner = q[1:-1]
            slope = gradient.reshape(inner.shape)
            free = ~(((inner <= lower) & (slope > 0)) | ((inner >= upper) & (slope < 0))).ravel()
            system = hessian[np.ix_(free, free)]
            system[np.diag_indices(len(system))] *= 1 + damping
            step = np.zeros(inner.size)
            step[free] = -np.linalg.solve(system, gradient[free])
            candidate = q.copy()
            candidate[1:-1] = np.clip(inner + np.clip(step.reshape(inner.shape), -0.2, 0.2), lower, upper)
            new = self.evaluate(candidate)
            if new[0] < cost:
                small = small + 1 if cost - new[0] < 1e-3 * cost else 0
                q, (cost, gradient, hessian) = candidate, new
                damping = max(damping / 4, 1e-7)
                if small >= 3:
                    break
            else:
                damping *= 6
                if damping > 1e5:
                    break
        return q, cost


@dataclass(frozen=True)
class Turn:
    """Frames ``first..last`` of a synthetic spin inside a bridge, which turn the pen by about half a revolution."""

    clip: str
    first: int
    last: int


@dataclass(frozen=True)
class BridgeResult:
    clip: PenSpinClip
    direction: Direction
    anchor: AnchorCandidate
    report: ClipFeasibilityReport
    min_distal_contacts: int  # outside the blend next to the spoke
    solver_cost: float
    via: Turn | None = None

    @property
    def feasible(self) -> bool:
        return not self.problems

    @property
    def problems(self) -> list[str]:
        found = list(self.report.reasons)
        if self.min_distal_contacts < 2:
            found.append(f"min_distal_contacts={self.min_distal_contacts} < 2")
        return found


def bridge_name(spoke: str, direction: Direction) -> str:
    return f"bridge_{direction}_{spoke}"


def solve_cradle_bridge(
    spoke: PenSpinClip,
    hub: PenSpinClip,
    anchor: AnchorCandidate,
    direction: Direction,
    intervals: int,
    model: HandPenModel | None = None,
    spec: BridgeSpec = DEFAULT_BRIDGE,
) -> PenSpinClip:
    """Bridge of ``intervals + 1`` frames. Its end frames equal the spoke frame and ``hub[0]`` (up to pen symmetry)."""
    return _solve(spoke, hub, anchor, direction, intervals, model or HandPenModel(), spec)[0]


def _solve(spoke, hub, anchor, direction, intervals, model, spec) -> tuple[PenSpinClip, float]:
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
    edge = _Boundary.of(spoke, anchor.frame, direction)
    position, quat = bridge_pen_trajectory(spoke, anchor.frame, hub, direction, intervals)
    rest = hub.joint_pos[0].astype(np.float64)
    zero = np.zeros(hand.NUM_ACTIVE)
    ends = [(edge.joint_pos, edge.joint_vel, zero), (rest, zero, zero)]
    outside = [edge.joint_beyond, rest]
    if direction == "out":
        ends.reverse()
        outside.reverse()
    q = np.clip(quintic_hermite(intervals + 1, intervals * spoke.dt, *ends), hand.JOINT_LOWER, hand.JOINT_UPPER)
    q[0], q[-1] = ends[0][0], ends[1][0]
    q, cost = _FingerSolver(model, position, quat, *outside, spoke.dt, spec, direction).solve(q)
    clip = build_clip_from_trajectory(bridge_name(spoke.name, direction), spoke.dt, q, position, quat, model)
    # The last forward difference has no successor. Use the motion of the clip that follows.
    follower = {
        name: np.concatenate((getattr(clip, name)[:-1], value[None].astype(np.float32)))
        for name, value in (
            (("joint_vel", hub.joint_vel[0]), ("pen_lin_vel_palm", hub.pen_lin_vel_palm[0]), ("pen_ang_vel_palm", hub.pen_ang_vel_palm[0]))
            if direction == "in"
            else tuple((name, getattr(spoke, name)[anchor.frame]) for name in ("joint_vel", "pen_lin_vel_palm", "pen_ang_vel_palm"))
        )
    }
    return replace(clip, **follower), cost


def audit_bridge(clip: PenSpinClip, direction: Direction, anchor: AnchorCandidate, model: HandPenModel, cost: float = float("nan")) -> BridgeResult:
    report = audit_clip_feasibility(clip, model, thresholds=BRIDGE_THRESHOLDS, is_reversed=False, is_synthetic=True)
    held = slice(SPOKE_BLEND_FRAMES, None) if direction == "in" else slice(0, -SPOKE_BLEND_FRAMES)
    return BridgeResult(clip, direction, anchor, report, int(distal_contact_counts(clip, model)[held].min()), cost)


def bridges_at_anchor(
    spoke: PenSpinClip, hub: PenSpinClip, anchor: AnchorCandidate, direction: Direction,
    model: HandPenModel | None = None, spec: BridgeSpec = DEFAULT_BRIDGE,
) -> list[BridgeResult]:  # fmt: skip
    """One audited bridge per duration, feasible or not."""
    model = model or HandPenModel()
    solved = (_solve(spoke, hub, anchor, direction, intervals, model, spec) for intervals in spec.durations)
    return [audit_bridge(clip, direction, anchor, model, cost) for clip, cost in solved]


def turn_clip_for(spoke: PenSpinClip, hub: PenSpinClip, spins: Sequence[PenSpinClip]) -> PenSpinClip | None:
    """The spin nearest to the command of a spoke that starts at rest, but with the pen the other way round than the hub."""
    at_rest = np.linalg.norm(spoke.pen_ang_vel_palm[0]) < 0.1 and np.linalg.norm(spoke.pen_lin_vel_palm[0]) < 0.02
    if not at_rest or not symmetric_hub_quat(spoke.pen_quat_palm[0], hub.pen_quat_palm[0])[1]:
        return None
    command = nominal_spin_command(spoke)
    return min(spins, key=lambda spin: float(np.linalg.norm(nominal_spin_command(spin) - command)))


def rank_turns(spoke: PenSpinClip, hub: PenSpinClip, spin: PenSpinClip, model: HandPenModel | None = None, spec: BridgeSpec = DEFAULT_BRIDGE) -> list[Turn]:
    """Parts of ``spin`` that lead from the direction of the hub to that of the first spoke frame, best match first."""
    goal = pen_axis(spoke.pen_quat_palm[0])
    turns = []
    for start in rank_spoke_cradle_anchors(spin, hub, "out", model, spec)[:3]:
        ends = []
        # Up to three quarters of a turn, so that the pen arrives with the shaft pointing the right way.
        angle = np.cumsum(np.linalg.norm(spin.pen_ang_vel_palm[start.frame :], axis=1)) * spin.dt
        for frame in range(start.frame + 1, start.frame + int(np.searchsorted(angle, 1.5 * np.pi))):
            if frame > spin.num_frames - 2 or (aligned := float(pen_axis(spin.pen_quat_palm[frame]) @ goal)) <= 0:
                continue
            cost = np.arccos(min(aligned, 1.0)) / spec.match_axis_rad
            cost += np.linalg.norm(spin.pen_pos_palm[frame] - spoke.pen_pos_palm[0]) / spec.match_pos_m
            cost += np.linalg.norm(spin.joint_pos[frame] - spoke.joint_pos[0]) / spec.match_joint_rad
            ends.append((start.cost + float(cost), Turn(spin.name, start.frame, frame)))
        kept: list[tuple[float, Turn]] = []
        for cost, turn in sorted(ends, key=lambda end: end[0]):
            if len(kept) < 2 and all(abs(turn.last - other.last) >= spec.anchor_gap for _, other in kept):
                kept.append((cost, turn))
        turns += kept
    return [turn for _, turn in sorted(turns, key=lambda item: item[0])]


def bridges_with_turn(
    spoke: PenSpinClip, hub: PenSpinClip, spin: PenSpinClip, turn: Turn, model: HandPenModel | None = None, spec: BridgeSpec = DEFAULT_BRIDGE
) -> list[BridgeResult]:
    """Audited bridges ``hub[0] -> spin[first..last] -> spoke[0]``, one per duration of the last part.

    The spins meet looser limits than a bridge, so the fingers are solved once more for the whole pen path.
    """
    model = model or HandPenModel()

    def link(goal: PenSpinClip, frame: int, direction: Direction) -> list[BridgeResult]:
        return bridges_at_anchor(spin, goal, AnchorCandidate(frame, 0.0, 0.0, 0.0, 0.0, False), direction, model, spec)

    starts = [result for result in link(hub, turn.first, "out") if result.feasible]
    if not starts:
        return []
    start = min(starts, key=lambda result: result.solver_cost)
    # The spoke is at rest on its first frame, just like the hub.
    results = []
    for end in link(spoke, turn.last, "in"):
        parts = [
            _Part(hub.name, _poses(hub, slice(0, 1)), _REST),
            _Part(start.clip.name, _poses(start.clip), _REST, True),
            _Part(spin.name, _poses(spin, slice(turn.first, turn.last + 1)), _REST),
            _Part(end.clip.name, _poses(end.clip), _REST, True),
            _Part(spoke.name, _poses(spoke, slice(0, 1)), _REST),
        ]
        clip = _stitch(bridge_name(spoke.name, "out"), parts, spoke.dt, model).clip
        # End on the body frame of the spoke, as other bridges do.
        fit = body_symmetry(clip.pen_quat_palm[-1], spoke.pen_quat_palm[0])
        quat = normalize(quat_multiply(clip.pen_quat_palm.astype(np.float64), fit))
        position, ends = clip.pen_pos_palm.astype(np.float64), [rest.joint_pos[0].astype(np.float64) for rest in (hub, spoke)]
        polish = _FingerSolver(model, position, quat, *ends, spoke.dt, replace(spec, iterations=15), "out")
        q, cost = polish.solve(clip.joint_pos.astype(np.float64))
        clip = build_clip_from_trajectory(clip.name, spoke.dt, q, position, quat, model)
        clip = replace(clip, **{
            name: np.concatenate((getattr(clip, name)[:-1], getattr(spoke, name)[:1]))
            for name in ("joint_vel", "pen_lin_vel_palm", "pen_ang_vel_palm")
        })  # fmt: skip
        axis_error = float(pen_axis_error(pen_axis(spin.pen_quat_palm[turn.last]), pen_axis(spoke.pen_quat_palm[0])))
        anchor = AnchorCandidate(
            frame=0, cost=0.0, axis_err_deg=float(np.degrees(axis_error)),
            pos_err_mm=1e3 * float(np.linalg.norm(spin.pen_pos_palm[turn.last] - spoke.pen_pos_palm[0])),
            joint_err_rad=float(np.linalg.norm(spin.joint_pos[turn.last] - spoke.joint_pos[0])),
            flipped=bool(pen_axis(quat[0]) @ pen_axis(hub.pen_quat_palm[0]) < 0),
        )  # fmt: skip
        results.append(replace(audit_bridge(clip, "out", anchor, model, cost), via=turn))
    return results


def search_cradle_bridge(
    spoke: PenSpinClip, hub: PenSpinClip, direction: Direction, model: HandPenModel | None = None, spec: BridgeSpec = DEFAULT_BRIDGE
) -> BridgeResult:
    """Smoothest feasible bridge from the best matching anchor that has one.

    All durations of an anchor are compared by the solver cost. Later anchors are only tried when none of them passes.
    Without any feasible bridge, the result with the fewest problems is returned. Check ``feasible``.
    ``scripts/build_cradle_hub.py`` goes further and plays all feasible bridges with a policy before it picks one.
    """
    model = model or HandPenModel()
    failed: list[BridgeResult] = []
    for anchor in rank_spoke_cradle_anchors(spoke, hub, direction, model, spec)[: spec.max_anchors]:
        results = bridges_at_anchor(spoke, hub, anchor, direction, model, spec)
        if clean := [result for result in results if result.feasible]:
            return min(clean, key=lambda result: result.solver_cost)
        failed += results
    return min(failed, key=lambda result: (len(result.problems), result.solver_cost))


# --- Manifest -------------------------------------------------------------------------------------------
def nominal_spin_command(clip: PenSpinClip) -> np.ndarray:
    """Spin command of a clip as in ``clip_3d_commands`` of the blind student: mean spin while it turns, zero for a hold."""
    spin = compute_transverse_ang_vel(clip.pen_ang_vel_palm, pen_axis(clip.pen_quat_palm))
    active = np.linalg.norm(spin, axis=1) > ACTIVE_SPIN_RAD_S
    mean = spin[active].mean(axis=0) if active.any() else spin.mean(axis=0)
    speed = float(np.linalg.norm(mean))
    if clip.name == PALM_CRADLE_HUB_CLIP or speed < 1e-6:
        return np.zeros(3, dtype=np.float32)
    return (mean / speed * np.clip(speed, *TILTED_3D_SPIN_CMD.speed_range_rad_s)).astype(np.float32)


def pure_palm_command(clip: PenSpinClip) -> np.ndarray:
    """Spin command ``(wx, 0, 0)`` of a palm-normal clip, as the deployed policy gets it: exact zeros off the palm normal.

    ``wx`` is the mean spin while the clip turns. It is not clipped, in contrast to ``nominal_spin_command``, which commands
    at least 1.5 rad/s even for a slower clip.
    """
    spin = compute_transverse_ang_vel(clip.pen_ang_vel_palm, pen_axis(clip.pen_quat_palm))
    active = np.linalg.norm(spin, axis=1) > ACTIVE_SPIN_RAD_S
    command = np.zeros(3, dtype=np.float32)
    if clip.name != PALM_CRADLE_HUB_CLIP and active.any():
        command[0] = spin[active, 0].mean()
    return command


def spin_command(clip: PenSpinClip, pure_palm_cmd: bool = False) -> np.ndarray:
    return pure_palm_command(clip) if pure_palm_cmd else nominal_spin_command(clip)


@dataclass(frozen=True)
class BridgeRecord:
    """One edge of the star. ``spoke_frame`` is the last spoke frame before the bridge or the first one after it."""

    spoke: str
    direction: Direction
    file: str
    sha256: str
    frames: int
    spoke_frame: int
    flipped: bool
    metrics: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def of(cls, result: BridgeResult, spoke: str, path: Path) -> BridgeRecord:
        report = result.report
        metrics = {
            "pen_penetration_mm_max": report.pen_penetration_mm_max,
            "self_penetration_mm_max": report.self_penetration_mm_max,
            "joint_vel_max_frac": report.joint_vel_max_frac,
            "pen_lin_acc_max_m_s2": report.pen_lin_acc_max_m_s2,
            "two_or_more_contact_frac": report.two_or_more_contact_frac,
            "min_distal_contacts": result.min_distal_contacts,
            "duration_s": report.duration_s,
            "feasible": result.feasible,
            "problems": result.problems,
            "anchor": asdict(result.anchor),
            "via": asdict(result.via) if result.via else None,
        }
        return cls(spoke, result.direction, path.name, sha256_file(path), result.clip.num_frames, result.anchor.frame, result.anchor.flipped, metrics)


@dataclass(frozen=True)
class CradleHubManifest:
    """The star graph on disk. Bridges lie in ``directory``, the clips they join in ``directory / clip_dir``.

    ``pure_palm_cmd`` makes chains command ``pure_palm_command`` instead of ``nominal_spin_command``.
    """

    directory: Path
    bridges: tuple[BridgeRecord, ...]
    clip_sha256: Mapping[str, str]
    hub: str = PALM_CRADLE_HUB_CLIP
    clip_dir: str = ".."
    pure_palm_cmd: bool = False

    def __post_init__(self) -> None:
        edges = [(record.spoke, record.direction) for record in self.bridges]
        if self.hub in self.spokes:
            raise ValueError("The hub cannot be a spoke")
        if sorted(edges) != sorted((spoke, direction) for spoke in self.spokes for direction in DIRECTIONS):
            raise ValueError("Every spoke needs exactly one bridge to the hub and one from it")
        if set(self.clip_sha256) != {self.hub, *self.spokes}:
            raise ValueError("The manifest must hash the hub and every spoke")

    @property
    def spokes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(record.spoke for record in self.bridges))

    @property
    def edges(self) -> tuple[tuple[str, str], ...]:
        """Directed edges between clips. One end is always the hub."""
        return tuple((r.spoke, self.hub) if r.direction == "in" else (self.hub, r.spoke) for r in self.bridges)

    def record(self, spoke: str, direction: Direction) -> BridgeRecord:
        for record in self.bridges:
            if (record.spoke, record.direction) == (spoke, direction):
                return record
        raise ValueError(f"{spoke!r} is not a spoke, expected one of {self.spokes}")

    def clip_path(self, name: str) -> Path:
        return self.directory / self.clip_dir / f"{name}.npz"

    def clip(self, name: str) -> PenSpinClip:
        return PenSpinClip.load(self.clip_path(name))

    def bridge(self, spoke: str, direction: Direction) -> PenSpinClip:
        return PenSpinClip.load(self.directory / self.record(spoke, direction).file)

    def save(self) -> Path:
        path = self.directory / MANIFEST_NAME
        content = {
            "schema": MANIFEST_SCHEMA,
            "hub": self.hub,
            "clip_dir": self.clip_dir,
            "pure_palm_cmd": self.pure_palm_cmd,
            "clip_sha256": dict(self.clip_sha256),
            "edges": [list(edge) for edge in self.edges],
            "bridges": [asdict(record) for record in self.bridges],
        }
        path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path | str, *, verify: bool = True) -> CradleHubManifest:
        """``path`` is the manifest or its directory. ``verify`` compares the hash of every clip and bridge."""
        path = Path(path)
        path = path / MANIFEST_NAME if path.is_dir() else path
        content = json.loads(path.read_text(encoding="utf-8"))
        if content.get("schema") != MANIFEST_SCHEMA:
            raise ValueError(f"{path} requires schema {MANIFEST_SCHEMA}")
        manifest = cls(
            path.parent, tuple(BridgeRecord(**row) for row in content["bridges"]), content["clip_sha256"], content["hub"], content["clip_dir"],
            content.get("pure_palm_cmd", False),
        )
        if verify:
            files = {manifest.clip_path(name): digest for name, digest in manifest.clip_sha256.items()}
            files |= {manifest.directory / record.file: record.sha256 for record in manifest.bridges}
            for file, digest in files.items():
                if sha256_file(file) != digest:
                    raise ValueError(f"SHA-256 mismatch for {file}. Rebuild with scripts/build_cradle_hub.py")
        return manifest


# --- Chains ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class HubChain:
    """A stitched motion. ``phase_names[i]`` names the frames ``segment_slices[i]``, which partition the clip."""

    clip: PenSpinClip
    omega_cmd_palm: np.ndarray  # (T, 3) float32, rad/s
    phase_names: tuple[str, ...]
    segment_slices: tuple[slice, ...]

    def segment_at(self, frame: int) -> int:
        return next(i for i, part in enumerate(self.segment_slices) if part.start <= frame < part.stop)

    def save(self, path: Path, metadata: dict[str, Any] | None = None) -> None:
        """Clip archive with the extra array ``omega_cmd_palm``. ``PenSpinClip.load`` reads it as a plain clip."""
        segments = [[name, part.start, part.stop] for name, part in zip(self.phase_names, self.segment_slices, strict=True)]
        self.clip.save(path, {"segments": segments, **(metadata or {})})
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        np.savez_compressed(path, **arrays, omega_cmd_palm=self.omega_cmd_palm)

    @classmethod
    def load(cls, path: Path) -> HubChain:
        with np.load(path, allow_pickle=False) as archive:
            omega, segments = archive["omega_cmd_palm"], json.loads(str(archive["metadata_json"]))["segments"]
        return cls(PenSpinClip.load(path), omega, tuple(s[0] for s in segments), tuple(slice(s[1], s[2]) for s in segments))


def _slerp(start: np.ndarray, end: np.ndarray, weight: np.ndarray) -> np.ndarray:
    arc = _quat_to_rotvec(quat_multiply(end, quat_conjugate(start)))
    return quat_multiply(_rotvec_to_quat(weight[:, None] * arc), start)


def hub_dwell(hub: PenSpinClip, frames: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(joints, pen positions, pen quaternions)`` of ``hub[0..frames]``, repeated if longer than the hub.

    The hold drifts by a fraction of a millimetre. The last frames ease back to ``hub[0]``, where the next bridge starts.
    """
    rows = np.arange(frames) % (hub.num_frames - 1)
    ease = min(10, frames // 2)
    s = np.clip((np.arange(frames) - (frames - 1 - ease)) / max(ease, 1), 0, 1) if ease else np.zeros(frames)
    weight = s * s * (3 - 2 * s)
    q, p, quat = (a[rows].astype(np.float64) for a in (hub.joint_pos, hub.pen_pos_palm, hub.pen_quat_palm))
    q += weight[:, None] * (hub.joint_pos[0] - q)
    p += weight[:, None] * (hub.pen_pos_palm[0] - p)
    return q, p, _slerp(normalize(quat), np.broadcast_to(normalize(hub.pen_quat_palm[0].astype(np.float64)), quat.shape), weight)


def _poses(clip: PenSpinClip, part: slice = slice(None)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return clip.joint_pos[part], clip.pen_pos_palm[part], clip.pen_quat_palm[part].astype(np.float64)


@dataclass(frozen=True)
class _Part:
    """One segment to stitch. The end frames of a bridge belong to its neighbours and are left out."""

    name: str
    poses: tuple[np.ndarray, np.ndarray, np.ndarray]
    command: np.ndarray
    is_bridge: bool = False


def _stitch(name: str, parts: Sequence[_Part], dt: float, model: HandPenModel | None) -> HubChain:
    joined: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    omega, slices, end, boundary = [], [], 0, None
    for part in parts:
        q, p, quat = part.poses
        # Same cylinder pose, maybe with swapped ends or another roll: turn the body frame of the whole segment.
        if boundary is not None:
            quat = quat_multiply(quat, body_symmetry(quat[0], boundary))
        boundary = quat[-1]
        kept = slice(1, len(q) - 1) if part.is_bridge else slice(0, len(q))
        joined.append((q[kept], p[kept], quat[kept]))
        count = kept.stop - kept.start
        omega.append(np.broadcast_to(part.command, (count, 3)))
        slices.append(slice(end, end + count))
        end += count
    q, p, quat = (np.concatenate(arrays) for arrays in zip(*joined, strict=True))
    clip = build_clip_from_trajectory(name, dt, q, p, quat, model or HandPenModel())
    return HubChain(clip, np.concatenate(omega).astype(np.float32), tuple(part.name for part in parts), tuple(slices))


_REST: Final = np.zeros(3, dtype=np.float32)


def compose_bridge_leg(
    spoke: PenSpinClip, hub: PenSpinClip, bridge: PenSpinClip, spoke_frame: int, direction: Direction,
    dwell_frames: int = 40, model: HandPenModel | None = None, pure_palm_cmd: bool = False,
) -> HubChain:  # fmt: skip
    """Half a chain, to test one bridge: ``spoke -> hub`` (``"in"``) or ``hub -> spoke`` (``"out"``)."""
    command = spin_command(spoke, pure_palm_cmd)
    rest = _Part(hub.name, hub_dwell(hub, dwell_frames), _REST)
    if direction == "in":
        parts = [_Part(spoke.name, _poses(spoke, slice(0, spoke_frame + 1)), command), _Part(bridge.name, _poses(bridge), _REST, True), rest]
    else:
        parts = [rest, _Part(bridge.name, _poses(bridge), command, True), _Part(spoke.name, _poses(spoke, slice(spoke_frame, None)), command)]
    return _stitch(f"leg_{direction}_{spoke.name}", parts, spoke.dt, model)


def compose_hub_chain(
    spokes: Sequence[str],
    manifest: CradleHubManifest,
    dwell_frames: int = 40,
    model: HandPenModel | None = None,
    max_frames: int | None = None,
) -> HubChain:
    """Stitch ``A -> hub -> B -> hub -> ...`` into one clip. The first spoke starts at 0 and the last one plays out.

    Neighbouring segments share their boundary frame, which is stored once: with the spoke where one is involved, else
    with the hub. The hub segment therefore has exactly ``dwell_frames`` frames.

    ``max_frames`` cuts the end of the last spoke, but never below ``MIN_SPIN_FRAMES``. The first spoke is not cut,
    because a hand can only take over a pen on the first frame of a clip.
    """
    spokes = tuple(spokes)
    if len(spokes) < 2:
        raise ValueError("A chain needs at least two spokes")
    if dwell_frames < 1:
        raise ValueError("The chain must rest in the hub, so dwell_frames must be positive")
    if unknown := [name for name in spokes if name not in manifest.spokes]:
        raise ValueError(f"{unknown} are not spokes, expected some of {manifest.spokes}")

    clips = {name: manifest.clip(name) for name in dict.fromkeys(spokes)}
    dwell = hub_dwell(manifest.clip(manifest.hub), dwell_frames)
    parts: list[_Part] = []
    for index, name in enumerate(spokes):
        clip, command = clips[name], spin_command(clips[name], manifest.pure_palm_cmd)
        first, last = 0, clip.num_frames - 1
        if index > 0:
            first = manifest.record(name, "out").spoke_frame
            parts.append(_Part(manifest.hub, dwell, _REST))
            parts.append(_Part(bridge_name(name, "out"), _poses(manifest.bridge(name, "out")), command, True))
        if index < len(spokes) - 1:
            last = manifest.record(name, "in").spoke_frame
        elif max_frames is not None:
            before = sum(len(part.poses[0]) - 2 * part.is_bridge for part in parts)
            last = min(last, first + max_frames - before - 1)
            if last - first + 1 < MIN_SPIN_FRAMES:
                raise ValueError(f"{spokes} leaves {last - first + 1} frames of {name} within {max_frames}, fewer than {MIN_SPIN_FRAMES}")
        if last <= first:
            raise ValueError(f"{name} would leave at frame {last}, before it enters at {first}")
        parts.append(_Part(name, _poses(clip, slice(first, last + 1)), command))
        if index < len(spokes) - 1:
            parts.append(_Part(bridge_name(name, "in"), _poses(manifest.bridge(name, "in")), _REST, True))
    return _stitch("chain_" + "__".join(spokes), parts, clips[spokes[0]].dt, model)


__all__ = [
    "BRIDGE_THRESHOLDS", "DEFAULT_BRIDGE", "DIRECTIONS", "MANIFEST_NAME", "MIN_SPIN_FRAMES", "PALM_CRADLE_CLIPS",
    "PALM_CRADLE_HUB_CLIP", "PALM_CRADLE_SPOKE_CLIPS", "PALM_SYNTH_SPOKE_CLIPS", "SYNTH_SPEEDS", "SPOKE_BLEND_FRAMES", "AnchorCandidate", "BridgeRecord", "BridgeResult", "BridgeSpec", "CradleHubManifest",
    "HubChain", "SpokeCradleAnchor", "Turn", "anchor_window", "audit_bridge", "body_symmetry", "bridge_name",
    "bridge_pen_trajectory", "bridges_at_anchor", "bridges_with_turn", "compose_bridge_leg", "compose_hub_chain",
    "distal_contact_counts", "hub_dwell", "match_spoke_cradle_anchors", "nominal_spin_command", "pen_axis",
    "pure_palm_command", "rank_spoke_cradle_anchors", "rank_turns", "search_cradle_bridge", "solve_cradle_bridge", "spin_command", "spread_anchors",
    "symmetric_hub_quat",
    "turn_clip_for", "synth_spin",
]  # fmt: skip
