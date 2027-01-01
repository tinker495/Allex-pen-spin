"""Reference clips, reference state initialization (RSI) and adaptive start sampling.

:class:`AdaptiveStartSampler` is the NumPy reference for the failure-rate sampler of BeyondMimic as
implemented by ``unitree_dex5s_pen_spin/tasks/pen_spin/sampling.py``. GPU backends must reproduce
``record``, ``tick`` and ``probabilities`` exactly. Only the random draws may differ.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Final

import numpy as np

from . import allex_hand as hand
from .rotations import quat_to_matrix

INDEX_SCHEMA: Final = "allex_pen_clips:1"
FRAME_DT: Final = 0.02

# Array name -> shape after the frame axis. All arrays are float32 and expressed in the palm frame.
CLIP_ARRAYS: Final[dict[str, tuple[int, ...]]] = {
    "joint_pos": (hand.NUM_ACTIVE,),
    "joint_vel": (hand.NUM_ACTIVE,),
    "passive_joint_pos": (hand.NUM_PASSIVE,),
    "passive_joint_pos_linear": (hand.NUM_PASSIVE,),
    "fingertip_pos_palm": (5, 3),
    "fingertip_pos_palm_linear": (5, 3),
    "pen_pos_palm": (3,),
    "pen_quat_palm": (4,),  # wxyz
    "pen_lin_vel_palm": (3,),
    "pen_ang_vel_palm": (3,),
}


@dataclass(frozen=True)
class PenSpinClip:
    """One retargeted clip. ``*_linear`` arrays hold for backends with linear mimic joints."""

    name: str
    dt: float
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    passive_joint_pos: np.ndarray
    passive_joint_pos_linear: np.ndarray
    fingertip_pos_palm: np.ndarray
    fingertip_pos_palm_linear: np.ndarray
    pen_pos_palm: np.ndarray
    pen_quat_palm: np.ndarray
    pen_lin_vel_palm: np.ndarray
    pen_ang_vel_palm: np.ndarray

    def __post_init__(self) -> None:
        frames = len(self.joint_pos)
        if frames < 2:
            raise ValueError(f"{self.name}: a clip needs at least two frames")
        for name, shape in CLIP_ARRAYS.items():
            array = getattr(self, name)
            if array.shape != (frames, *shape):
                raise ValueError(f"{self.name}: {name} has shape {array.shape}, expected {(frames, *shape)}")
            if not np.isfinite(array).all():
                raise ValueError(f"{self.name}: {name} has non-finite values")

    @property
    def num_frames(self) -> int:
        return len(self.joint_pos)

    @classmethod
    def load(cls, path: Path) -> PenSpinClip:
        with np.load(path, allow_pickle=False) as archive:
            for key, names in (
                ("joint_names", hand.ACTIVE_JOINT_NAMES),
                ("passive_joint_names", hand.PASSIVE_JOINT_NAMES),
                ("fingertip_names", hand.FINGERTIP_NAMES),
            ):
                if tuple(archive[key]) != names:
                    raise ValueError(f"{path}: {key} does not match the canonical order")
            metadata = json.loads(str(archive["metadata_json"]))
            arrays = {name: archive[name].astype(np.float32) for name in CLIP_ARRAYS}
        return cls(name=Path(path).stem, dt=float(metadata["frame_dt"]), **arrays)

    def save(self, path: Path, metadata: dict) -> None:
        np.savez_compressed(
            path,
            joint_names=np.array(hand.ACTIVE_JOINT_NAMES),
            passive_joint_names=np.array(hand.PASSIVE_JOINT_NAMES),
            fingertip_names=np.array(hand.FINGERTIP_NAMES),
            metadata_json=np.array(json.dumps({"frame_dt": self.dt, **metadata}, sort_keys=True)),
            **{name: getattr(self, name).astype(np.float32) for name in CLIP_ARRAYS},
        )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class ReferenceFrame:
    """Reference quantities for ``N`` environments.

    ``next_*`` belong to ``time_steps + 1`` (20 ms ahead), ``future5_*`` to ``time_steps + 5``
    (100 ms ahead), and ``future10_*`` to ``time_steps + 10`` (200 ms ahead).
    """

    joint_pos: np.ndarray
    joint_vel: np.ndarray
    passive_joint_pos: np.ndarray
    fingertip_pos_palm: np.ndarray
    pen_pos_palm: np.ndarray
    pen_quat_palm: np.ndarray
    pen_axis_palm: np.ndarray
    pen_lin_vel_palm: np.ndarray
    pen_ang_vel_palm: np.ndarray
    next_pen_pos_palm: np.ndarray
    next_pen_axis_palm: np.ndarray
    future5_pen_pos_palm: np.ndarray
    future5_pen_axis_palm: np.ndarray
    future10_pen_pos_palm: np.ndarray
    future10_pen_axis_palm: np.ndarray


class PenSpinMotionLibrary:
    """All clips concatenated along time, addressed by ``(clip id, time step)``."""

    def __init__(self, clips: list[PenSpinClip], coupling_mode: hand.CouplingMode = "quartic"):
        if not clips:
            raise ValueError("The motion library needs at least one clip")
        if len({clip.dt for clip in clips}) != 1:
            raise ValueError("All clips must share one frame interval")
        if coupling_mode not in hand.COUPLING_POLYCOEF:
            raise ValueError(f"Unknown coupling mode {coupling_mode!r}")
        self.names = tuple(clip.name for clip in clips)
        self.dt = clips[0].dt
        self.coupling_mode = coupling_mode
        self.lengths = np.array([clip.num_frames for clip in clips])
        self.ends = np.cumsum(self.lengths)
        self.starts = self.ends - self.lengths
        suffix = "_linear" if coupling_mode == "linear" else ""

        def join(name: str) -> np.ndarray:
            return np.concatenate([getattr(clip, name) for clip in clips])

        self.arrays = {name: join(name) for name in CLIP_ARRAYS if not name.endswith("_linear")}
        for name in ("passive_joint_pos", "fingertip_pos_palm"):
            self.arrays[name] = join(name + suffix)
        self.arrays["pen_axis_palm"] = quat_to_matrix(self.arrays["pen_quat_palm"])[..., 0].astype(np.float32)

    @classmethod
    def load(cls, directory: Path, coupling_mode: hand.CouplingMode = "quartic", *, verify: bool = True) -> PenSpinMotionLibrary:
        directory = Path(directory)
        index = json.loads((directory / "index.json").read_text(encoding="utf-8"))
        if index.get("schema") != INDEX_SCHEMA:
            raise ValueError(f"{directory / 'index.json'} requires schema {INDEX_SCHEMA}")
        clips = []
        for row in index["clips"]:
            path = directory / row["file"]
            if verify and sha256_file(path) != row["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {path}")
            clips.append(PenSpinClip.load(path))
        return cls(clips, coupling_mode)

    @property
    def num_clips(self) -> int:
        return len(self.names)

    def frame_ids(self, clip_ids: np.ndarray, time_steps: np.ndarray) -> np.ndarray:
        """Row in the concatenated arrays. Steps outside the clip hold its first or last frame."""
        clip_ids = np.asarray(clip_ids)
        return self.starts[clip_ids] + np.clip(time_steps, 0, self.lengths[clip_ids] - 1)

    def reference(self, clip_ids: np.ndarray, time_steps: np.ndarray) -> ReferenceFrame:
        """Reference at ``time_steps``. Velocities are zero while a negative step holds the first frame."""
        steps = np.asarray(time_steps)
        frame = self.frame_ids(clip_ids, steps)
        following = self.frame_ids(clip_ids, steps + 1)
        future5 = self.frame_ids(clip_ids, steps + 5)
        future10 = self.frame_ids(clip_ids, steps + 10)
        values = {
            field.name: self.arrays[field.name][frame]
            for field in fields(ReferenceFrame)
            if not field.name.startswith(("next_", "future"))
        }
        moving = (steps >= 0)[:, None]
        for name in ("joint_vel", "pen_lin_vel_palm", "pen_ang_vel_palm"):
            values[name] = values[name] * moving
        return ReferenceFrame(
            **values,
            next_pen_pos_palm=self.arrays["pen_pos_palm"][following],
            next_pen_axis_palm=self.arrays["pen_axis_palm"][following],
            future5_pen_pos_palm=self.arrays["pen_pos_palm"][future5],
            future5_pen_axis_palm=self.arrays["pen_axis_palm"][future5],
            future10_pen_pos_palm=self.arrays["pen_pos_palm"][future10],
            future10_pen_axis_palm=self.arrays["pen_axis_palm"][future10],
        )

    def completed(self, clip_ids: np.ndarray, time_steps: np.ndarray) -> np.ndarray:
        return np.asarray(time_steps) >= self.lengths[clip_ids] - 1


@dataclass(frozen=True)
class AdaptiveSamplingSpec:
    """Parameters of the start sampler. Values are those of the Dex5s pen-spin task."""

    bin_seconds: float = 0.5
    ema_decay: float = 0.99  # Retained per trial, not per update.
    uniform_mix: float = 0.2
    update_steps: int = 40  # Control steps between updates of the failure scores.
    kernel_size: int = 1
    kernel_decay: float = 0.8
    # Some episodes first hold frame 0 with zero reference velocity.
    init_hold_prob: float = 0.15
    init_hold_s: tuple[float, float] = (0.4, 2.5)

    def __post_init__(self) -> None:
        if not 0 <= self.ema_decay < 1 or not 0 <= self.uniform_mix <= 1 or not 0 <= self.kernel_decay <= 1:
            raise ValueError("ema_decay must be in [0, 1) and uniform_mix and kernel_decay in [0, 1]")
        if not 0 < self.bin_seconds < math.inf or self.update_steps < 1 or self.kernel_size < 1:
            raise ValueError("bin_seconds, update_steps and kernel_size must be positive")


class AdaptiveStartSampler:
    """Sample RSI starts from fixed windows, in proportion to their failure rate.

    A window counts one trial for every episode that entered it and one failure for every episode that
    failed inside it. Starting before a hard section therefore still credits the hard section.
    """

    def __init__(self, lengths: np.ndarray, dt: float, spec: AdaptiveSamplingSpec = AdaptiveSamplingSpec()):
        self.spec, self.dt = spec, dt
        self.stride = max(1, round(spec.bin_seconds / dt))
        self.slots = np.maximum(np.asarray(lengths, dtype=np.int64) - 1, 1)  # A start needs a successor.
        counts = (self.slots + self.stride - 1) // self.stride
        ends = np.cumsum(counts)
        self.first = ends - counts
        self.clips = np.repeat(np.arange(len(counts)), counts)
        bins = np.arange(len(self.clips))
        self.starts = (bins - self.first[self.clips]) * self.stride
        self.widths = np.minimum(self.slots[self.clips] - self.starts, self.stride)
        offsets = np.arange(spec.kernel_size)
        self.neighbors = np.minimum(bins[:, None] + offsets, ends[self.clips, None] - 1)
        weights = spec.kernel_decay**offsets
        self.weights = weights / weights.sum()
        self.scores = np.zeros(len(bins))
        self.trials, self.failures = np.zeros(len(bins)), np.zeros(len(bins))
        self.steps = 0

    @property
    def num_bins(self) -> int:
        return len(self.clips)

    def bin_ids(self, clip_ids: np.ndarray, time_steps: np.ndarray) -> np.ndarray:
        local = np.minimum(np.maximum(time_steps, 0), self.slots[clip_ids] - 1)
        return self.first[clip_ids] + local // self.stride

    def record(self, clip_ids: np.ndarray, start_steps: np.ndarray, end_steps: np.ndarray, failed: np.ndarray) -> None:
        """Credit finished episodes. ``failed`` is a termination, not a time-out or a completed clip."""
        if not len(clip_ids):
            return
        begin, last = self.bin_ids(clip_ids, start_steps), self.bin_ids(clip_ids, end_steps)
        delta = np.zeros(self.num_bins + 1)
        np.add.at(delta, begin, 1.0)
        np.add.at(delta, last + 1, -1.0)
        self.trials += np.cumsum(delta[:-1])
        np.add.at(self.failures, last, np.asarray(failed, dtype=np.float64))

    def tick(self) -> None:
        """Advance one control step and fold the pending trials into the scores when due."""
        self.steps += 1
        if self.steps < self.spec.update_steps:
            return
        retention = self.spec.ema_decay**self.trials
        observed = self.failures / np.maximum(self.trials, 1)
        self.scores = self.scores * retention + (1 - retention) * observed
        self.trials[:], self.failures[:] = 0, 0
        self.steps = 0

    def probabilities(self) -> np.ndarray:
        smoothed = (self.scores[self.neighbors] * self.weights).sum(axis=1)
        total, uniform = smoothed.sum(), 1.0 / self.num_bins
        if total <= 0:
            return np.full(self.num_bins, uniform)
        return (1 - self.spec.uniform_mix) * smoothed / total + self.spec.uniform_mix * uniform

    def sample(self, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Draw ``(clip ids, time steps)``. Negative steps hold the first frame of the clip."""
        bins = rng.choice(self.num_bins, size=count, p=self.probabilities())
        steps = self.starts[bins] + (rng.random(count) * self.widths[bins]).astype(np.int64)
        held = rng.random(count) < self.spec.init_hold_prob
        low, high = (round(seconds / self.dt) for seconds in self.spec.init_hold_s)
        steps[held] = -rng.integers(low, high + 1, size=int(held.sum()))
        return self.clips[bins], steps
