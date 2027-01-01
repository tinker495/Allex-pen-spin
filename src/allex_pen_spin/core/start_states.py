"""The physical state in which an episode starts, for every frame of the clips.

The poses of a retargeted clip only touch the pen. A hand that is placed on such a pose in the middle of a spin holds
nothing, and often drops the pen before it can close. ``StartStates.load`` therefore replaces them with states that a
trained teacher passed through while it held the pen (``scripts/record_start_states.py``). A state includes the action
filter, because the grip comes from joint targets that lie inside the pen.

The first frame of a clip, and the hold before it, always start on the clip itself. This is how a hand starts that is
given a pen at rest. Without a recording, every frame does.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Final

import numpy as np

from . import allex_hand as hand
from .motion import PenSpinMotionLibrary

SCHEMA: Final = "allex_start_states:1"
FILE_NAME: Final = "start_states.npz"  # Next to the clips that the states belong to.
_PARENT: Final = list(hand.COUPLING_PARENT)

# Array name -> width. Poses and velocities are in the palm frame, quaternions are wxyz.
POSE_ARRAYS: Final[dict[str, int]] = {
    "joint_pos": hand.NUM_ACTIVE,
    "joint_vel": hand.NUM_ACTIVE,
    "passive_joint_pos": hand.NUM_PASSIVE,
    "passive_joint_vel": hand.NUM_PASSIVE,
    "pen_pos_palm": 3,
    "pen_quat_palm": 4,
    "pen_lin_vel_palm": 3,
    "pen_ang_vel_palm": 3,
}
# Joint target, filtered offset from the clip (both rad) and the latest three actions of the Mimic task.
ACTION_ARRAYS: Final[dict[str, int]] = dict.fromkeys(
    ("joint_target", "filtered", "action", "prev_action", "prev_prev_action"), hand.NUM_ACTIVE
)
ARRAYS: Final[dict[str, int]] = POSE_ARRAYS | ACTION_ARRAYS
VELOCITIES: Final = tuple(name for name in POSE_ARRAYS if "_vel" in name)
_GOLDEN: Final = 0.5 * (5**0.5 - 1)


def settled(pose: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Complete a pose with a hand that has not acted yet: the drives aim at the pose, and missing velocities are zero."""
    joints = np.asarray(pose["joint_pos"])
    rest = {name: np.zeros((*joints.shape[:-1], width)) for name, width in ARRAYS.items()}
    return rest | pose | {"joint_target": joints}


def evaluation_start(index: Any, lengths: Any) -> tuple[Any, Any]:
    """``(clip ids, frames)`` of numbered evaluation episodes, the same for every policy.

    Rounds over all clips alternate between the first frame and frames spread evenly inside the clip. NumPy arrays and
    tensors both work. The frames are whole numbers of a floating-point type.
    """
    clips, rounds = index % len(lengths), index // len(lengths)
    fraction = ((rounds // 2 + 1) * _GOLDEN) % 1.0
    return clips, (rounds % 2) * ((1 + fraction * (lengths[clips] - 2)) // 1)


def clip_digest(library: PenSpinMotionLibrary, clip: int) -> str:
    """Identifies the motion of a clip, whatever the coupling of the passive joints."""
    rows, digest = slice(library.starts[clip], library.ends[clip]), hashlib.sha256()
    for name in ("joint_pos", "pen_pos_palm", "pen_quat_palm"):
        digest.update(np.ascontiguousarray(library.arrays[name][rows], dtype=np.float32).tobytes())
    return digest.hexdigest()


class StartStates:
    """``count[f]`` states per frame ``f`` of the library, in the rows ``first[f]`` and after of all ``arrays``."""

    def __init__(self, library: PenSpinMotionLibrary, frames: np.ndarray, arrays: dict[str, np.ndarray]):
        """``frames`` are the library rows (``library.frame_ids``) of the states. The first frame of a clip needs one."""
        order, total = np.argsort(frames, kind="stable"), int(library.ends[-1])
        self.library = library
        self.arrays = {name: np.asarray(arrays[name], dtype=np.float64)[order] for name in ARRAYS}
        self.count = np.bincount(frames, minlength=total)
        self.first = np.cumsum(self.count) - self.count
        if not self.count[library.starts].all():
            raise ValueError("Every clip needs a state for its first frame")
        recorded = np.where(self.count > 0, np.arange(total), 0)
        # Step of the latest frame up to each frame that has a state.
        self.nearest = np.maximum.accumulate(recorded) - np.repeat(library.starts, library.lengths)

    @classmethod
    def from_clips(cls, library: PenSpinMotionLibrary) -> StartStates:
        """The poses of the clips, one per frame."""
        arrays = {name: library.arrays[name].astype(np.float64) for name in POSE_ARRAYS if name in library.arrays}
        joints, mode = arrays["joint_pos"], library.coupling_mode
        arrays["passive_joint_pos"] = hand.eval_coupled_joints(joints, mode)
        arrays["passive_joint_vel"] = hand.coupled_joint_gradient(joints, mode) * arrays["joint_vel"][:, _PARENT]
        return cls(library, np.arange(len(joints)), settled(arrays))

    @classmethod
    def load(cls, path: Path | str, library: PenSpinMotionLibrary) -> StartStates:
        """Recorded states for all frames but the first of every clip in the library."""
        path, clips = Path(path), cls.from_clips(library)
        hint = "Record them with scripts/record_start_states.py, or pass start_states=None to start on the clips"
        if not path.is_file():
            raise FileNotFoundError(f"No start states in {path}. {hint}")
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata_json"]))
            if metadata.get("schema") != SCHEMA:
                raise ValueError(f"{path} requires schema {SCHEMA}")
            clip_of, step, arrays = archive["clip"], archive["step"], {name: archive[name] for name in ARRAYS}
        digests = metadata["clips"]
        for clip, name in enumerate(library.names):
            if digests.get(name) != clip_digest(library, clip):
                raise ValueError(f"{path} has no start states for the present motion of {name}. {hint}")
        # Rows of the file for the clips of this library, in its order.
        position = {name: clip for clip, name in enumerate(library.names)}
        lookup = np.array([position.get(name, -1) for name in digests])
        rows = np.flatnonzero(lookup[clip_of] >= 0)
        arrays = {name: array[rows].astype(np.float64) for name, array in arrays.items()}
        if library.coupling_mode != "quartic":
            # Recorded with quartic coupling. Keep the deflection under load, but follow the joints of this model.
            joints, speeds = arrays["joint_pos"], arrays["joint_vel"][:, _PARENT]
            for sign, mode in ((1, library.coupling_mode), (-1, "quartic")):
                arrays["passive_joint_pos"] += sign * hand.eval_coupled_joints(joints, mode)
                arrays["passive_joint_vel"] += sign * hand.coupled_joint_gradient(joints, mode) * speeds
        frames = np.concatenate((library.starts, library.frame_ids(lookup[clip_of[rows]], step[rows])))
        return cls(library, frames, {name: np.concatenate((clips.arrays[name][library.starts], arrays[name])) for name in ARRAYS})

    @staticmethod
    def save(path: Path | str, library: PenSpinMotionLibrary, clip: np.ndarray, step: np.ndarray, arrays: dict[str, np.ndarray], **metadata: Any) -> None:
        """``step`` starts at 1, since the first frame of a clip is never replaced."""
        if library.coupling_mode != "quartic" or step.min() < 1 or (step >= library.lengths[clip]).any():
            raise ValueError("Start states need quartic coupling and frames after the first of their clip")
        for name, width in ARRAYS.items():
            if arrays[name].shape != (len(clip), width) or not np.isfinite(arrays[name]).all():
                raise ValueError(f"{name} must hold {len(clip)} finite rows of {width}")
        content = {"schema": SCHEMA, "clips": {name: clip_digest(library, i) for i, name in enumerate(library.names)}, **metadata}
        np.savez_compressed(
            path, metadata_json=np.array(json.dumps(content, sort_keys=False)), clip=clip.astype(np.int16), step=step.astype(np.int16),
            **{name: arrays[name].astype(np.float32) for name in ARRAYS},
        )  # fmt: skip

    @property
    def varied(self) -> bool:
        """Whether some frame has several states, so that a start needs a random number."""
        return bool(self.count.max() > 1)

    def nearest_step(self, clip_ids: np.ndarray, steps: np.ndarray) -> np.ndarray:
        """``steps``, moved back to a frame with a state where there is none. Negative steps hold the first frame."""
        return np.where(np.asarray(steps) > 0, self.nearest[self.library.frame_ids(clip_ids, steps)], steps)

    def lookup(self, clip_ids: np.ndarray, steps: np.ndarray, choice: np.ndarray | float = 0.0) -> dict[str, np.ndarray]:
        """States of frames from ``nearest_step``. ``choice`` in ``[0, 1)`` selects among those of a frame."""
        frames = self.library.frame_ids(clip_ids, steps)
        rows = self.first[frames] + (np.asarray(choice) * self.count[frames]).astype(np.int64)
        values = {name: array[rows] for name, array in self.arrays.items()}
        moving = (np.asarray(steps) >= 0)[:, None]
        return values | {name: values[name] * moving for name in VELOCITIES}


__all__ = ["ACTION_ARRAYS", "ARRAYS", "FILE_NAME", "POSE_ARRAYS", "StartStates", "clip_digest", "evaluation_start", "settled"]
