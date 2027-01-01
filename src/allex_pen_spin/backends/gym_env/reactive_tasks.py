"""Options and task table of the blind reactive 3D spin tasks, shared by the Gymnasium and mjlab backends.

This module imports no simulator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Final, Literal

import numpy as np

from ...core import allex_hand as hand
from ...core.blind_spec import (
    BLIND_ACTOR_CURRENT_DIM,
    BLIND_CRITIC_OBS_DIM,
    BLIND_DEFAULT_HISTORY_LEN,
    DEFAULT_BLIND_TASK,
    DEFAULT_SPIN_CMD_SPEED,
    PALM_CRADLE_HUB_CMD,
    TILTED_3D_SPIN_CMD,
    BlindActionSpec,
    BlindHistorySpec,
    BlindPenSpinTaskSpec,
    SpinCommandSpec,
    joint_pos_to_affine_action,
    load_diverse_grasp_pool_weighted,
)
from ...core.dr_spec import NOMINAL_DR, PenSpinDRSpec, resolve_dr_spec
from .resources import PALM_SYNTH_CLIPS

Vector3 = tuple[float, float, float]

CRITIC_OBS_DIM: Final = BLIND_CRITIC_OBS_DIM

# A vanished pen waits here, above the floor and out of view. The default of ``VanishReappearSpec`` lies 0.57 m below
# the floor plane of the MuJoCo scene, whose contact would launch the pen.
_PARK_POS_W: Final = (5.0, 0.0, 1.0)
PARK_POS_PALM: Final[Vector3] = tuple(
    float(x) for x in hand.palm_rotation_w().T @ (np.array(_PARK_POS_W) - hand.PALM_POS_W)
)


@dataclass(frozen=True)
class ReactiveOptions:
    """Keyword arguments of the blind reactive 3D spin environments of all backends.

    By default, an episode starts from any frame of the existing and synthetic clips, whose pens point in all
    directions (:func:`load_diverse_grasp_pool_weighted`), and follows 3D commands that change every 1.0 to 2.4 seconds
    while the episode goes on. ``init_grasp_pool=False`` starts from the ready grasp instead. In both cases, the pen is
    displaced by up to ``pos_jitter_m`` per axis and ``yaw_jitter_rad`` about the palm normal.

    ``fixed_omega_cmd`` (rad/s, palm frame) replaces the sampled commands. ``enable_vanish_reappear=None`` follows
    ``dr_spec``, and ``action_spec=None`` follows ``task_spec``. ``history_len`` defaults to 32 steps (12 multi-scale
    dilated taps = 720D) followed by 81D current-step blind extras (801D total; ``60 * H + 81`` when ``H != 32``).
    """

    history_len: int = BLIND_DEFAULT_HISTORY_LEN
    cmd_spec: SpinCommandSpec = TILTED_3D_SPIN_CMD
    dr_spec: PenSpinDRSpec = NOMINAL_DR  # Also accepts a preset name from a serialized recipe.
    enable_vanish_reappear: bool | None = None
    fixed_omega_cmd: Vector3 | None = None
    obs_noise: bool = True
    pos_jitter_m: float = 0.001
    yaw_jitter_rad: float = 0.02
    show_spin_axis: bool = False
    coupling_mode: hand.CouplingMode = "quartic"
    task_spec: BlindPenSpinTaskSpec = DEFAULT_BLIND_TASK
    action_spec: BlindActionSpec | None = None
    init_grasp_pool: bool = True
    grasp_exclude_prefixes: tuple[str, ...] = ()
    grasp_include_clips: tuple[str, ...] | None = None
    grasp_source_shares: tuple[tuple[str, float], ...] | None = None  # Fixed probabilities of named grasp sources.

    def __post_init__(self) -> None:
        object.__setattr__(self, "dr_spec", resolve_dr_spec(self.dr_spec))
        if self.history_len < 1:
            raise ValueError(f"history_len must be >= 1, got {self.history_len}")
        if self.fixed_omega_cmd is not None and (
            len(self.fixed_omega_cmd) != 3 or not all(math.isfinite(x) for x in self.fixed_omega_cmd)
        ):
            raise ValueError(f"fixed_omega_cmd must contain 3 finite numbers, got {self.fixed_omega_cmd}")
        if min(self.pos_jitter_m, self.yaw_jitter_rad) < 0:
            raise ValueError("pos_jitter_m and yaw_jitter_rad must not be negative")

    @property
    def actor_layout(self) -> dict[str, int]:
        """Widths of the blind actor terms in order: 801D default (720 + 81), or ``60 * H + 81`` for ``H != 32``."""
        history = BlindHistorySpec(self.history_len)
        return {"proprio_history": history.flat_dim, "current_proprio": BLIND_ACTOR_CURRENT_DIM}

    @property
    def actor_obs_dim(self) -> int:
        return sum(self.actor_layout.values())

    def resolve(self) -> BlindPenSpinTaskSpec:
        """``task_spec`` with the action, command, history, randomization and vanish events of these options."""
        vanish = self.dr_spec.enable_vanish_reappear if self.enable_vanish_reappear is None else self.enable_vanish_reappear
        return replace(
            self.task_spec,
            action=self.task_spec.action if self.action_spec is None else self.action_spec,
            command=self.cmd_spec,
            history=BlindHistorySpec(self.history_len),
            dr=self.dr_spec,
            vanish_reappear=replace(self.task_spec.vanish_reappear, enabled=vanish, vanish_park_pos_palm=PARK_POS_PALM),
        )


@dataclass(frozen=True)
class StartGrasps:
    """Grasps at rest from which episodes start, one per row, with pen poses in the palm frame.

    ``joint_pos`` is both the pose and the first joint target, so ``hold_action``, with which
    the action history of a new episode is filled, moves nothing. An episode starts from
    row ``i`` with the probability ``sample_weights[i]``, by default the same for all rows. The mjlab backend keeps the
    same fields as tensors.
    """

    joint_pos: np.ndarray  # (M, 15) active joints
    all_joint_pos: np.ndarray  # (M, 20) with the coupled joints, in ``JOINT_NAMES`` order
    pen_pos: np.ndarray  # (M, 3)
    pen_quat: np.ndarray  # (M, 4)
    hold_action: np.ndarray  # (M, 15)
    sample_weights: np.ndarray | None = None  # (M,), adds up to 1

    def __post_init__(self) -> None:
        count = len(self.joint_pos)
        if self.sample_weights is None:
            object.__setattr__(self, "sample_weights", np.full(count, 1.0 / count))
        elif len(self.sample_weights) != count:
            raise ValueError(f"{count} grasps need as many sample_weights, got {len(self.sample_weights)}")

    def __len__(self) -> int:
        return len(self.joint_pos)


def start_grasps(options: ReactiveOptions) -> StartGrasps:
    """The ready grasp alone, or the whole pool with ``init_grasp_pool``."""
    grasps = (hand.DEFAULT_JOINT_POS[None], (hand.READY_PEN_POS_PALM,), (hand.READY_PEN_QUAT_PALM,), (1.0,))
    if options.init_grasp_pool:
        grasps = load_diverse_grasp_pool_weighted(
            options.coupling_mode, exclude_prefixes=options.grasp_exclude_prefixes, include_clips=options.grasp_include_clips,
            source_shares=options.grasp_source_shares,
        )
        if len(grasps[0]) < 2:  # Without clips, the pool is the ready grasp, and training would not notice.
            raise FileNotFoundError("init_grasp_pool needs the motion clips in data/")
    joint_pos, pen_pos, pen_quat, weights = (np.asarray(value, dtype=np.float64) for value in grasps)
    joint_pos = np.clip(joint_pos, hand.JOINT_LOWER, hand.JOINT_UPPER)  # The pool is rounded to single precision.
    return StartGrasps(
        joint_pos=joint_pos,
        all_joint_pos=hand.expand_joints(joint_pos, options.coupling_mode),
        pen_pos=pen_pos,
        pen_quat=pen_quat,
        hold_action=joint_pos_to_affine_action(joint_pos),
        sample_weights=weights,
    )


# --- Task table -----------------------------------------------------------------------------------
# Starts from every frame of the clips, with one command about a tilted axis per episode.
_RING: Final = {"history_len": BLIND_DEFAULT_HISTORY_LEN, "cmd_spec": TILTED_3D_SPIN_CMD, "init_grasp_pool": True}
VARIANTS: Final[dict[str, dict[str, Any]]] = {
    "Blind": {"dr_spec": NOMINAL_DR, **_RING},
    # Starts only from synthetic palm-normal grasps and the ready grasp: no inter-finger grasp of a human clip,
    # no tilted or reversed clip.
    "BlindCradleHub": {
        **_RING, "dr_spec": NOMINAL_DR, "cmd_spec": PALM_CRADLE_HUB_CMD,
        "grasp_exclude_prefixes": ("synth_tilted_", "clip_"), "grasp_include_clips": PALM_SYNTH_CLIPS,
        # More launches from the ready grasp, where a deployed policy starts. The eight spin clips share the other 0.75.
        "grasp_source_shares": (("ready", 0.15), ("synth_hold_cradle", 0.10)),
    },
}
# Only Blind-Play fixes its command. CradleHub-Play keeps the switching schedule.
PLAY_COMMANDS: Final[dict[str, Vector3]] = {"Blind": (DEFAULT_SPIN_CMD_SPEED, 0.0, 0.0)}


def play_options(options: dict[str, Any], omega_cmd: Vector3 | None = None) -> dict[str, Any]:
    """The same task without noise and jitter, always from the ready grasp, with a visible command.

    The command is fixed if ``omega_cmd`` gives one (see ``PLAY_COMMANDS``).
    These are only defaults: ``gym.make(play_id, init_grasp_pool=True, fixed_omega_cmd=(0, 0, 2))`` replaces them, and
    ``set_omega_cmd`` changes the command of a running episode.
    """
    play = {
        **options,
        "init_grasp_pool": False,
        "obs_noise": False,
        "pos_jitter_m": 0.0,
        "yaw_jitter_rad": 0.0,
        "show_spin_axis": True,
    }
    if omega_cmd is not None:
        play["fixed_omega_cmd"] = omega_cmd
    return play


def reactive_tasks(backend: Literal["Gym", "Mjlab"]) -> dict[str, dict[str, Any]]:
    """Train and Play task IDs for each blind variant of ``backend``."""
    tasks: dict[str, dict[str, Any]] = {}
    for name, options in VARIANTS.items():
        tasks[f"AllexPenSpin-{name}-{backend}-v0"] = dict(options)
        tasks[f"AllexPenSpin-{name}-{backend}-Play-v0"] = play_options(options, PLAY_COMMANDS.get(name))
    return tasks
