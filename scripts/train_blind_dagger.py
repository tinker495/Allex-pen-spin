"""Distill a Mimic (187D) teacher into a Feel-to-Grasp Blind student (801D) by online DAgger.

The Mimic teacher observes the full 187D privileged tracking state (including motor torque, palm
gravity, full 16-link ``hand_link_contact_binary``, and multi-horizon lookahead ``future5/10``) while
tracking one clip per episode. Use ``--clips palm_synth --hub-chains-dir DIR`` for the nine pure-synthetic
palm-normal clips plus stitched Cradle-Hub chains, ``--clips palm_normal`` for the set with four human clips,
or ``--clips multi_axis`` for the twelve multi-axis clips. The blind
student observes ONLY real ALLEX hardware-measurable proprioception:

- **Blind Feel-to-Grasp (default 801D)**: 32-step ring buffer sampled at 12 multi-scale dilated
  taps of the 60D contact-reflex frame ``[joint_pos_rel(15), joint_tracking_err(15), joint_vel(15),
  motor_torque_norm(15)]`` (720D) + 81D current-step blind extras ``[last_action(15),
  action_delta(15), fk_fingertip_pos_palm(15), fk_fingertip_vel_palm(15), fk_passive_joint_pos(5),
  fk_fingertip_pairwise_dist(10), gravity_palm(3), omega_cmd_palm(3)]`` where all analytical FK
  quantities are computed strictly from noisy/biased motor encoder angles/velocities. Any custom
  ``--history H`` is also supported via ``BlindHistorySpec(history_len=H)`` (e.g. ``H=16`` ->
  1041D, ``H=8`` -> 561D, ``H=1`` -> 141D).

Key upgrades:
1. **See to Reach, Feel to Grasp Auxiliary Heads (``--aux-loss-weight``, default 0.2)**: training-only
   linear head on top of the FlashSAC ``post_norm`` penultimate feature predicting the 23D privileged
   target ``[pen_pos_bounded(3), pen_axis_palm(3), hand_link_contact_binary(16),
   pen_in_hand_score(1)]``. Discarded cleanly on export so checkpoints have the exact standard
   FlashSAC actor architecture.
2. **Direct Online-DAgger -> RLPD Export (``--save-rlpd-dataset``)**: records 100% Bellman-consistent
   executed transitions ``(actor_obs (801D), critic_obs (294D), a_executed, v7.2 reward,
   next_actor_obs, next_critic_obs, terminated, truncated)`` in episode-contiguous order with
   balanced beta-strata retention, loadable directly by ``jaxbl.core.offline_data.load_offline_dataset``.

The exported FlashSAC checkpoint is saved to ``<out>/params`` + ``<out>/run.json`` (best standalone
evaluation) and ``<out>/last`` (final iteration). Both ``load_flashsac_policy`` and
``jaxbl.FlashSAC(..., init_actor_params=...)`` read them directly.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, Final, NamedTuple, Protocol

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # The simulator shares the GPU.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from allex_pen_spin.viz.eval_policy import (
    _ensure_jax_baseline_importable,
    load_flashsac_policy,
)

_ensure_jax_baseline_importable()

# None of these imports starts a JAX, Torch or Warp device, so ``configure_device`` can still choose one.
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import optax
import torch
from jaxbl.core.checkpoint import make_checkpoint_scaffold
from jaxbl.core.checkpoint_state import CheckpointState
from jaxbl.FlashSAC.flashsac import FlashSACCheckpointParams
from jaxbl.math.param_updates import project_unit_norm_params
from torch import Tensor

from allex_pen_spin import paths
from allex_pen_spin.backends.gym_env import MULTI_AXIS_OPTIONS
from allex_pen_spin.backends.gym_env.reactive_env import AllexReactiveGymEnv
from allex_pen_spin.backends.gym_env.reactive_tasks import (
    CRITIC_OBS_DIM,
    VARIANTS,
    ReactiveOptions,
    StartGrasps,
    start_grasps,
)
from allex_pen_spin.backends.gym_env.resources import (
    CURATED_CLIPS,
    MULTI_AXIS,
    PALM_NORMAL,
    PALM_SYNTH,
    load_library,
    load_start_states,
)
from allex_pen_spin.backends.mjlab_env.reactive_torch_task import (
    TorchBlindState,
    TorchReactiveTask,
    transverse_velocity,
)
from allex_pen_spin.backends.mjlab_env.torch_task import (
    TorchMotionLibrary,
    TorchStartSampler,
    TorchStartStates,
    TorchTask,
)
from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.core import blind_spec as blind
from allex_pen_spin.core import task_spec as task
from allex_pen_spin.core.dr_spec import NOMINAL_DR
from allex_pen_spin.core.motion import (
    CLIP_ARRAYS,
    AdaptiveSamplingSpec,
    PenSpinClip,
    PenSpinMotionLibrary,
    ReferenceFrame,
)
from allex_pen_spin.core.rotations import quat_to_matrix
from allex_pen_spin.core.start_states import StartStates, settled
from allex_pen_spin.registration import register_all
from allex_pen_spin.training.checkpoint import FileCheckpointStore
from allex_pen_spin.training.flashsac_model import (
    Encoder,
    FlashSACNetworkConfig,
    make_flashsac_model_builder,
)

FRAME_DIM: Final = blind.BLIND_ACTOR_STEP_DIM  # 60
CURRENT_DIM: Final = blind.BLIND_ACTOR_CURRENT_DIM  # 81
AUX_DIM: Final = blind.BLIND_AUX_DIM  # 23
MIMIC_OBS_DIM: Final = task.ACTOR_OBS_DIM  # 187
ACTIVE_SPIN: Final = 0.5  # rad/s. Slower frames (e.g. pauses) do not count toward a clip's nominal spin axis.
DEFAULT_AUGMENTED_DIR: Final = paths.REPO_ROOT / "data" / "allex_pen_spin_augmented"
PALM_SELECTIONS: Final = (PALM_NORMAL, PALM_SYNTH)  # Curated sets whose commands lie on the palm normal.
PALM_SYNTH_STATES: Final = "start_states_palm_synth.npz"  # Recorded starts of the pure-synthetic clips.
FREEFALL_FRAMES: Final = {"clip_010": 76, "clip_011": 76}  # Nothing holds the pen here, see docs/REWARD_CEILINGS.md.
OBS_KEY, CRITIC_KEY = "actor_obs", "critic_obs"  # Names under which jax-baseline stores the observation groups.
OBS_CLIP, OBS_EPSILON = 10.0, 1e-8  # Of ``viz.eval_policy._apply_obs_rms``.
UPDATES_PER_CALL: Final = 50  # Gradient steps in one compiled call.
# Only the teacher's limits end a DAgger rollout episode inside the simulator wrapper; true blind terminations
# are evaluated separately via ``TorchReactiveTask.terminations`` for Bellman-consistent RLPD recording.
ENDLESS: Final = replace(
    blind.DEFAULT_BLIND_TASK,
    termination=blind.BlindTerminationSpec(drop_below_palm_m=1e3, max_palm_distance_m=1e3, max_speed=1e6),
)


def configure_device(device: str) -> None:
    """Keep every library off the GPU if ``device`` is the CPU. Call it before the first computation."""
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"], os.environ["JAX_PLATFORMS"] = "", "cpu"
        jax.config.update("jax_platforms", "cpu")
    elif not device.startswith("cuda"):
        raise ValueError(f"device must be 'cpu' or 'cuda:<index>', got {device!r}")


def jax_device(device: str) -> jax.Device:
    return jax.devices("cpu")[0] if device == "cpu" else jax.devices("gpu")[int((device.split(":") + ["0"])[1])]


# --- Actions --------------------------------------------------------------------------------------
class ActionInverse:
    """The bounded student action whose ``BlindActionSpec`` step lands on a joint target, or as near as bounds allow.

    ``direct`` inverts the affine map alone and lets the filter smooth the target once more, which lags behind it.
    """

    def __init__(self, spec: blind.BlindActionSpec, device: str | torch.device = "cpu", *, direct: bool = False):
        self.spec, self.direct = spec, direct
        self.middle, self.half_range = (
            torch.as_tensor(np.array(value), dtype=torch.float32, device=device) for value in (spec.q_mid, spec.q_half_range)
        )

    def __call__(self, target: Tensor, filtered: Tensor) -> Tensor:
        alpha = self.spec.ema_alpha
        raw = target if self.direct else (target - (1 - alpha) * filtered) / alpha
        return ((raw - self.middle) / self.half_range).clamp(-1, 1)

    def hold(self, joint_pos: Tensor) -> Tensor:
        """Action that stays at ``joint_pos``. New episodes fill their action history with it."""
        return self(joint_pos, joint_pos)


# --- Policies -------------------------------------------------------------------------------------
_ACTIVATIONS: Final[dict[str, Callable[[Tensor], Tensor]]] = {
    "relu": torch.relu, "tanh": torch.tanh, "sigmoid": torch.sigmoid, "elu": torch.nn.functional.elu,
    "silu": torch.nn.functional.silu, "leaky_relu": torch.nn.functional.leaky_relu,
    "gelu": partial(torch.nn.functional.gelu, approximate="tanh"), "identity": lambda x: x,
}  # fmt: skip


class TorchActor:
    """``tanh(mean)`` of a FlashSAC actor on the device of the simulator, without a copy through the host."""

    def __init__(self, variables: Mapping[str, Any], activation: str, rms: Mapping[str, Any] | None, device: str | torch.device):
        def tensors(tree):
            if isinstance(tree, Mapping):
                return {name: tensors(value) for name, value in tree.items()}
            return torch.as_tensor(np.array(tree), dtype=torch.float32, device=device)

        params, stats = tensors(variables["params"]["act"]), tensors(variables["batch_stats"]["act"])
        self.params, self.encoder, self.stats = params, params["Encoder_0"], stats["Encoder_0"]
        self.activation = _ACTIVATIONS[activation]
        self.rms: dict[str, Tensor] | None = None
        self.rms_epsilon = OBS_EPSILON
        if rms:
            mean_map = rms.get("mean", rms.get("means", {}))
            var_map = rms.get("var", rms.get("vars", {}))
            rms_key = next((k for k in (OBS_KEY, "unified_obs") if k in mean_map and k in var_map), None)
            if rms_key is not None:
                self.rms = tensors({"mean": mean_map[rms_key], "var": var_map[rms_key]})
                self.rms_epsilon = float(np.asarray(rms.get("epsilon", OBS_EPSILON)).item())
        self.obs_dim = len(self.encoder["input_norm"]["scale"])

    @classmethod
    def load(cls, checkpoint: str | Path, device: str | torch.device) -> TorchActor:
        policy = load_flashsac_policy(checkpoint)
        return cls(policy.policy_params, policy.activation, policy.obs_rms_state, device)

    def _norm(self, name: str, x: Tensor) -> Tensor:
        params, stats = self.encoder[name], self.stats[name]
        return (x - stats["mean"]) * torch.rsqrt(stats["var"] + 1e-5) * params["scale"] + params["bias"]

    def __call__(self, obs: Tensor) -> Tensor:
        encoder, act = self.encoder, self.activation
        if self.rms is not None:
            obs = ((obs - self.rms["mean"]) / torch.sqrt(self.rms["var"] + self.rms_epsilon)).clamp(-OBS_CLIP, OBS_CLIP)
        x, block = self._norm("input_norm", obs) @ encoder["embed"]["kernel"], 0
        while f"block_{block}_expand" in encoder:
            if (project := f"block_{block}_project") in encoder:
                x = x @ encoder[project]["kernel"]
            wide = act(self._norm(f"block_{block}_norm1", x @ encoder[f"block_{block}_expand"]["kernel"]))
            x = x + act(self._norm(f"block_{block}_norm2", wide @ encoder[f"block_{block}_contract"]["kernel"]))
            block += 1
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * encoder["post_norm"]["scale"]
        return torch.tanh(x @ self.params["mean"]["kernel"] + self.params["mean"]["bias"])


class Teacher:
    """Mimic (187D) teacher policy with the exact action state and observations of ``AllexPenSpin-*-v0``."""

    def __init__(self, actor: Callable[[Tensor], Tensor], num_envs: int, device: str | torch.device):
        self.actor, self.task = actor, TorchTask(task.DEFAULT_TASK, device)
        # Normalized previous action, and the filtered offset from the reference (rad).
        self.last_action, self.filtered = torch.zeros((2, num_envs, hand.NUM_ACTIVE), device=device)
        self._proposal = (self.last_action, self.filtered, self.filtered)  # Action, offset and joint target.

    def reset(self, env_ids: Tensor, start: Mapping[str, Tensor]) -> None:
        self.last_action[env_ids], self.filtered[env_ids] = start["action"], start["filtered"]

    def observe(
        self,
        state: TorchBlindState,
        ref: ReferenceFrame,
        *,
        encoder_bias: Tensor | None = None,
        pen_radius: Tensor | None = None,
        pen_half_length: Tensor | None = None,
    ) -> Tensor:
        """Exact noise-free Mimic actor observation ``(N, 187)`` matching ``AllexPenSpinGymEnv`` bit-for-bit."""
        q_target = state.joint_target
        if encoder_bias is not None:
            q_target = torch.clamp(q_target - encoder_bias, self.task.lower, self.task.upper)
        terms = self.task.observation_terms(
            replace(state, action=self.last_action, joint_target=q_target),
            ref,
            encoder_bias=None,
            pen_radius=pen_radius,
            pen_half_length=pen_half_length,
        )
        parts: list[Tensor] = []
        for term in task.ACTOR_OBSERVATIONS:
            val = terms[term.name]
            if term.clip is not None:
                lo, hi = term.clip
                val = torch.nan_to_num(val, nan=0.0, posinf=hi, neginf=lo).clamp(lo, hi)
            else:
                val = torch.nan_to_num(val, nan=0.0, posinf=0.0, neginf=0.0)
            parts.append(term.scale * val)
        return torch.cat(parts, dim=1)

    def joint_target(
        self,
        state: TorchBlindState,
        ref: ReferenceFrame,
        next_joint_pos: Tensor,
        *,
        encoder_bias: Tensor | None = None,
        pen_radius: Tensor | None = None,
        pen_half_length: Tensor | None = None,
    ) -> Tensor:
        """Joint target (rad) for the next step, as ``AllexPenSpin-*-v0`` would command it."""
        obs = self.observe(
            state, ref, encoder_bias=encoder_bias, pen_radius=pen_radius, pen_half_length=pen_half_length
        )
        action = self.actor(obs)
        target, filtered = self.task.joint_target(action, self.filtered, next_joint_pos)
        self._proposal = action, filtered, target
        return target

    def settle(self, executed: Tensor) -> None:
        """Continue from the joint target that was ``executed`` in place of the last answer.

        The difference enters the action history as if the teacher had asked for it. Without one, this is exactly the
        update of the Mimic environment, also where the joint limits cut the target off.
        """
        action, filtered, target = self._proposal
        spec, scale, deviation = self.task.spec.action, self.task.action_scale, executed - target
        self.last_action.copy_((action + deviation / (spec.ema_alpha * scale)).clamp(-1, 1))
        self.filtered.copy_(torch.clamp(filtered + deviation, -scale, scale))


def compute_blind_aux_targets_torch(state: TorchBlindState, reactive_task: TorchReactiveTask) -> Tensor:
    """Torch mirror of :func:`core.blind_spec.compute_blind_aux_targets` returning ``(N, 23)`` float32.

    Layout: ``[pen_pos_bounded(3), pen_axis_palm(3), hand_link_contact_binary(16), pen_in_hand_score(1)]``.
    """
    return reactive_task.aux_targets(state)


# --- Reference clips ------------------------------------------------------------------------------
def _clip_paths(
    clips: Sequence[str] | str | None = None,
    exclude: Sequence[str] = (),
    *,
    clip_dir: Path | str | None = None,
) -> list[Path]:
    """Resolve a curated set, names or indices to the verified clip archives in training order."""
    if clips in tuple(CURATED_CLIPS):
        directory = DEFAULT_AUGMENTED_DIR if clip_dir is None else Path(clip_dir)
        selected = load_library(clips, clip_dir=directory).names
        names = [name for name in selected if name not in exclude]
    else:
        directory = paths.CLIP_DIR if clip_dir is None else Path(clip_dir)
        known = load_library(None, clip_dir=directory).names
        if clips is None:
            chosen = [
                name for name in known
                if clip_dir is None or name in FREEFALL_FRAMES or not name.startswith(tuple(FREEFALL_FRAMES))
            ]
        else:
            chosen = [known[int(clip)] if clip.isdigit() and int(clip) < len(known) else clip for clip in clips]
        if unknown := {*chosen, *exclude} - set(known):
            raise ValueError(f"Unknown clips {sorted(unknown)}, expected some of {known}")
        names = [name for name in dict.fromkeys(chosen) if name not in exclude]
    if not names:
        raise ValueError("No clip is left to track")
    return [directory / f"{name}.npz" for name in names]


def _read_clip(path: Path) -> PenSpinClip:
    clip, first = PenSpinClip.load(path), FREEFALL_FRAMES.get(path.stem, 0)
    return replace(clip, **{array: getattr(clip, array)[first:] for array in CLIP_ARRAYS})


def load_clips(
    clips: Sequence[str] | str | None = None,
    exclude: Sequence[str] = (),
    *,
    clip_dir: Path | str | None = None,
) -> PenSpinMotionLibrary:
    """Load selected clips without the free fall of ``clip_010``/``clip_011``."""
    return PenSpinMotionLibrary([_read_clip(path) for path in _clip_paths(clips, exclude, clip_dir=clip_dir)])


def load_training_motion(
    args: argparse.Namespace, spec: blind.SpinCommandSpec
) -> tuple[PenSpinMotionLibrary, StartStates, np.ndarray]:
    """Use recorded starts for curated motions and the clip poses for appended chains.

    ``--start-states`` replaces the recording that goes with the curated set. Palm-normal commands without axis jitter
    are projected onto the palm normal, as the deployed student receives them.
    """
    files = _clip_paths(args.clips, args.exclude_clips, clip_dir=args.clip_dir)
    clips = [_read_clip(path) for path in files]
    base = PenSpinMotionLibrary(clips)
    states = args.start_states
    if states is None and args.clips in tuple(CURATED_CLIPS) and (
        args.clip_dir is None or Path(args.clip_dir).resolve() == DEFAULT_AUGMENTED_DIR.resolve()
    ):
        states = DEFAULT_AUGMENTED_DIR / PALM_SYNTH_STATES if args.clips == PALM_SYNTH else MULTI_AXIS_OPTIONS["start_states"]
    starts = load_start_states(base, states)
    library = base
    if args.hub_chains_dir is not None:
        chain_files = _clip_paths(clip_dir=args.hub_chains_dir)
        chains = [_read_clip(path) for path in chain_files]
        files.extend(chain_files)
        library = PenSpinMotionLibrary(clips + chains)
        # Recorded frames may have zero or several states. Keep those counts and their sampling order.
        poses = StartStates.from_clips(PenSpinMotionLibrary(chains))
        counts = np.concatenate((starts.count, poses.count))
        starts = StartStates(
            library, np.repeat(np.arange(len(counts)), counts),
            {name: np.concatenate((array, poses.arrays[name])) for name, array in starts.arrays.items()},
        )

    fallback = clip_3d_commands(library, spec) if args.omega_cmd == "clip" else np.tile(args.omega_cmd, (library.num_clips, 1))
    commands = np.repeat(fallback.astype(np.float32), library.lengths, axis=0)
    for path, start, end in zip(files, library.starts, library.ends, strict=True):
        with np.load(path, allow_pickle=False) as archive:
            if "omega_cmd_palm" not in archive:
                continue
            omega = archive["omega_cmd_palm"].astype(np.float32)
        first = FREEFALL_FRAMES.get(path.stem, 0)
        if omega.shape != (end - start + first, 3) or not np.isfinite(omega).all():
            raise ValueError(f"{path}: omega_cmd_palm must contain three finite values per frame")
        commands[start:end] = omega[first:]
    if spec.preset == "palm_normal" and args.cmd_axis_jitter_deg == 0.0:
        commands[:, 1:] = 0.0  # Chain frames carry the small measured tilt of their clips.
    return library, starts, commands


def mean_spin(library: PenSpinMotionLibrary) -> np.ndarray:
    """Mean angular velocity ``(clips, 3)`` of the pen axis in the palm frame (rad/s), without the roll of the pen."""
    spin = blind.compute_transverse_ang_vel(library.arrays["pen_ang_vel_palm"], library.arrays["pen_axis_palm"])
    return np.stack([spin[start:end].mean(axis=0) for start, end in zip(library.starts, library.ends, strict=True)])


def clip_3d_commands(
    library: PenSpinMotionLibrary,
    spec: blind.SpinCommandSpec = blind.TILTED_3D_SPIN_CMD,
) -> np.ndarray:
    """Exact 3D ``omega_cmd_palm`` ``(clips, 3)`` from each clip's active transverse angular velocity frames.

    Static hold clips (e.g. ``synth_hold_cradle``) yield ``(0.0, 0.0, 0.0)``.
    """
    spin = blind.compute_transverse_ang_vel(library.arrays["pen_ang_vel_palm"], library.arrays["pen_axis_palm"])
    active = np.linalg.norm(spin, axis=1) > ACTIVE_SPIN
    commands = np.zeros((library.num_clips, 3), dtype=np.float64)
    for row, (start, end) in enumerate(zip(library.starts, library.ends, strict=True)):
        frames = spin[start:end][active[start:end]]
        mean = frames.mean(axis=0) if len(frames) else spin[start:end].mean(axis=0)
        if spec.preset == "palm_normal":
            mean = mean * np.array((1.0, 0.0, 0.0))
        speed = float(np.linalg.norm(mean))
        if speed > 1e-6:
            axis = mean / speed
            commands[row] = float(np.clip(speed, *spec.speed_range_rad_s)) * axis
    return commands


def perturb_omega_commands(
    nominal: Tensor,
    *,
    axis_jitter_deg: float = 0.0,
    speed_jitter: float = 0.0,
    max_tilt_deg: float = 35.0,
    speed_range: tuple[float, float] = (1.5, 4.0),
    allow_reverse: bool = True,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Perturb 3D spin commands ``(B, 3)`` within a cone around each nominal axis; keeps Hold ``(0,0,0)`` exact."""
    if axis_jitter_deg <= 0.0 and speed_jitter <= 0.0:
        return nominal.clone()
    device, dtype = nominal.device, nominal.dtype
    count = len(nominal)
    if count == 0:
        return nominal.clone()
    speed = torch.linalg.vector_norm(nominal, dim=1)
    active = speed > 1e-6
    u0 = nominal / speed.clamp(min=1e-6).unsqueeze(1)
    u = u0
    if axis_jitter_deg > 0.0:
        ref = torch.zeros_like(u0)
        use_z = u0[:, 2].abs() < 0.9
        ref[:, 2] = torch.where(use_z, 1.0, 0.0)
        ref[:, 1] = torch.where(use_z, 0.0, 1.0)
        e1 = torch.nn.functional.normalize(torch.linalg.cross(ref, u0, dim=1), dim=1)
        e2 = torch.nn.functional.normalize(torch.linalg.cross(u0, e1, dim=1), dim=1)
        cos_max = math.cos(math.radians(min(axis_jitter_deg, 180.0)))
        cos_d = cos_max + (1.0 - cos_max) * torch.rand(count, device=device, dtype=dtype, generator=generator)
        sin_d = torch.sqrt((1.0 - cos_d * cos_d).clamp(min=0.0))
        phi = (2.0 * math.pi) * torch.rand(count, device=device, dtype=dtype, generator=generator) - math.pi
        tangent = torch.cos(phi).unsqueeze(1) * e1 + torch.sin(phi).unsqueeze(1) * e2
        u = torch.nn.functional.normalize(cos_d.unsqueeze(1) * u0 + sin_d.unsqueeze(1) * tangent, dim=1)
        sx = torch.where(u0[:, 0] >= 0.0, 1.0, -1.0) if allow_reverse else torch.ones(count, device=device, dtype=dtype)
        max_tilt_rad = math.radians(max(0.0, min(max_tilt_deg, 90.0)))
        perp_norm = torch.linalg.vector_norm(u[:, 1:], dim=1)
        tilt = torch.atan2(perp_norm, sx * u[:, 0])
        over = tilt > max_tilt_rad
        if over.any():
            if max_tilt_deg <= 0.0:
                clamped = torch.stack((sx, torch.zeros_like(sx), torch.zeros_like(sx)), dim=1)
            else:
                yz = u[:, 1:] / perp_norm.clamp(min=1e-8).unsqueeze(1) * math.sin(max_tilt_rad)
                clamped = torch.cat(((sx * math.cos(max_tilt_rad)).unsqueeze(1), yz), dim=1)
            u = torch.where(over.unsqueeze(1), clamped, u)
    if speed_jitter > 0.0:
        delta = (2.0 * torch.rand(count, device=device, dtype=dtype, generator=generator) - 1.0) * speed_jitter
        new_speed = (speed + delta).clamp(min=speed_range[0], max=speed_range[1])
    else:
        new_speed = speed
    return torch.where(active.unsqueeze(1), u * new_speed.unsqueeze(1), nominal)


def nearest_start(library: PenSpinMotionLibrary) -> int | None:
    """The clip whose first pen pose is closest to the ready grasp. None if the teacher would give up there."""
    limits, axis = task.DEFAULT_TASK.termination, quat_to_matrix(np.array(hand.READY_PEN_QUAT_PALM))[:, 0]
    offset = np.linalg.norm(library.arrays["pen_pos_palm"][library.starts] - hand.READY_PEN_POS_PALM, axis=1)
    angle = task.pen_axis_error(library.arrays["pen_axis_palm"][library.starts], axis)
    error = np.maximum(offset / limits.pen_pos_err_m, angle / limits.pen_axis_err_rad)
    return int(error.argmin()) if error.min() < 0.5 else None


# --- Simulators -----------------------------------------------------------------------------------
class Simulator(Protocol):
    """Reactive Blind environments with exact 801D actor obs, 294D critic obs, and v7.2 rewards."""

    num_envs: int

    @property
    def state(self) -> TorchBlindState: ...
    @property
    def student_obs(self) -> Tensor: ...
    @property
    def critic_obs(self) -> Tensor: ...
    @property
    def encoder_bias(self) -> Tensor: ...
    @property
    def pen_radius(self) -> Tensor: ...
    @property
    def pen_half_length(self) -> Tensor: ...
    def reset(self, env_ids: Tensor, start: Mapping[str, Tensor]) -> None:
        """``start`` has one row per id: the arrays of ``core.start_states`` and ``omega_cmd_palm``."""

    def set_command(self, env_ids: Tensor, omega_cmd: Tensor) -> None:
        """Update commands and cached observations without advancing history or drawing noise."""

    def step(self, action: Tensor) -> Tensor:
        """Advance one control step and return the true ``BlindRewardSpec`` v7.2 step rewards ``(N,)``."""


def student_options(
    history: int = blind.BLIND_DEFAULT_HISTORY_LEN, *, obs_noise: bool = True, palm_normal: bool = False
) -> ReactiveOptions:
    """Options of the Feel-to-Grasp Blind student's training task, with starts/commands controlled by Collector."""
    variant = dict(VARIANTS["BlindCradleHub" if palm_normal else "Blind"])
    # Chain frames already include the bridge and dwell. Only standalone evaluation runs the live gate.
    # The recorded rewards must still be those of the RL task, so its drift, anti-stall and failure penalties stay.
    penalties = ("drift_penalty_weight", "spin_stall_penalty_weight", "failure_penalty")
    live = variant["cmd_spec"].cradle_bridge
    bridge = blind.CradleBridgeSpec(**{name: getattr(live, name) for name in penalties})
    variant["cmd_spec"] = replace(variant["cmd_spec"], resample_interval_steps=None, cradle_bridge=bridge)
    variant.update(
        init_grasp_pool=False,
        history_len=history,
        enable_vanish_reappear=False,  # The Mimic teacher has no answer for a pen that is not there.
        fixed_omega_cmd=(0.0, 0.0, 0.0),  # Replaced at every reset.
        obs_noise=obs_noise,
        pos_jitter_m=0.0,
        yaw_jitter_rad=0.0,
        task_spec=ENDLESS,
    )
    return ReactiveOptions(**variant)


class _GymEnv(AllexReactiveGymEnv):
    """``AllexReactiveGymEnv`` that starts in a given state, which may be in motion."""

    def start_at(self, start: Mapping[str, np.ndarray], hold: np.ndarray, seed: int | None) -> dict[str, np.ndarray]:
        joints, full = start["joint_pos"], np.empty(hand.NUM_JOINTS)
        full[list(hand.ACTIVE_IN_FULL)], full[list(hand.PASSIVE_IN_FULL)] = joints, start["passive_joint_pos"]
        self.grasps = StartGrasps(*(x[None] for x in (joints, full, start["pen_pos_palm"], start["pen_quat_palm"], hold)))
        self.fixed_omega_cmd, self._start = tuple(start["omega_cmd_palm"]), start
        return self.reset(seed=seed)[0]

    def _write_grasp(self) -> None:
        start, dofs = self._start, self._joint_dofs
        self._episode.filtered[0] = np.clip(start["joint_target"], hand.JOINT_LOWER, hand.JOINT_UPPER)
        super()._write_grasp()
        self.data.qvel[dofs[list(hand.ACTIVE_IN_FULL)]] = start["joint_vel"]
        self.data.qvel[dofs[list(hand.PASSIVE_IN_FULL)]] = start["passive_joint_vel"]
        self._write_pen(*(start[name] for name in ("pen_pos_palm", "pen_quat_palm", "pen_lin_vel_palm", "pen_ang_vel_palm")))
        mujoco.mj_forward(self.model, self.data)

    @property
    def encoder_bias(self) -> np.ndarray:
        return self._episode.dr.encoder_bias_rad[0]


class GymSimulator:
    """CPU MuJoCo reactive environments with exact 801D actor obs, 294D critic obs, and v7.2 rewards."""

    def __init__(self, options: ReactiveOptions, num_envs: int, seed: int):
        self.num_envs, self._seed = num_envs, seed
        self._envs = [_GymEnv(**vars(options)) for _ in range(num_envs)]
        self._obs = [np.zeros(options.actor_obs_dim, np.float32)] * num_envs
        self._critic_obs = [np.zeros(CRITIC_OBS_DIM, np.float32)] * num_envs
        self._seeded = [False] * num_envs

    @staticmethod
    def _stack(rows: Sequence[np.ndarray], *, dtype: torch.dtype = torch.float32) -> Tensor:
        return torch.as_tensor(np.stack(rows), dtype=dtype)

    @property
    def state(self) -> TorchBlindState:
        states = [env.get_state() for env in self._envs]
        kwargs: dict[str, Tensor] = {}
        for name in TorchBlindState.__dataclass_fields__:
            vals = [getattr(s, name)[0] for s in states]
            if name == "is_vanished":
                kwargs[name] = self._stack(vals, dtype=torch.bool)
            elif name == "self_collisions":
                kwargs[name] = self._stack(vals, dtype=torch.long)
            else:
                kwargs[name] = self._stack(vals, dtype=torch.float32)
        return TorchBlindState(**kwargs)

    @property
    def student_obs(self) -> Tensor:
        return self._stack(self._obs)

    @property
    def critic_obs(self) -> Tensor:
        return self._stack(self._critic_obs)

    @property
    def encoder_bias(self) -> Tensor:
        return self._stack([env.encoder_bias for env in self._envs])

    @property
    def pen_radius(self) -> Tensor:
        return torch.tensor([float(env._episode.pen.radius) for env in self._envs], dtype=torch.float32)

    @property
    def pen_half_length(self) -> Tensor:
        return torch.tensor([float(env._episode.pen.half_length) for env in self._envs], dtype=torch.float32)

    def reset(self, env_ids: Tensor, start: Mapping[str, Tensor]) -> None:
        arrays = {name: value.double().numpy() for name, value in start.items()}
        hold = blind.joint_pos_to_affine_action(np.clip(arrays["joint_target"], hand.JOINT_LOWER, hand.JOINT_UPPER))
        for row, index in enumerate(env_ids.tolist()):
            seed = None if self._seeded[index] else self._seed + index
            self._seeded[index] = True
            obs = self._envs[index].start_at({name: value[row] for name, value in arrays.items()}, hold[row], seed)
            self._obs[index] = obs["actor"]
            self._critic_obs[index] = obs["critic"]

    def set_command(self, env_ids: Tensor, omega_cmd: Tensor) -> None:
        for index, omega in zip(env_ids.tolist(), omega_cmd.detach().cpu().numpy(), strict=True):
            env = self._envs[index]
            env.set_omega_cmd(omega, lock=False)
            obs = env._observe()
            self._obs[index], self._critic_obs[index] = obs["actor"], obs["critic"]

    def step(self, action: Tensor) -> Tensor:
        rewards = np.empty(self.num_envs, dtype=np.float32)
        for i, (env, row) in enumerate(zip(self._envs, action.detach().cpu().numpy(), strict=True)):
            obs, rew, _, _, _ = env.step(row)
            self._obs[i] = obs["actor"]
            self._critic_obs[i] = obs["critic"]
            rewards[i] = float(rew) if math.isfinite(float(rew)) else 0.0
        return torch.from_numpy(rewards)


def make_mjlab_simulator(options: ReactiveOptions, num_envs: int, seed: int, device: str) -> Simulator:
    """MuJoCo Warp reactive environments with exact 801D actor obs, 294D critic obs, and v7.2 rewards."""
    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv

    from allex_pen_spin.backends.mjlab_env.reactive_cfg import make_reactive_env_cfg
    from allex_pen_spin.backends.mjlab_env.reactive_mdp import (
        ACTION,
        COMMAND,
        SpinCommandTerm,
        SpinCommandTermCfg,
    )
    from allex_pen_spin.backends.mjlab_env.scene import HAND

    class StartTerm(SpinCommandTerm):
        """``SpinCommandTerm`` whose episodes start in given states, which may be in motion."""

        start: Mapping[str, Tensor]  # Rows of the reset in progress.

        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            dofs = [int(env.sim.mj_model.joint(f"{HAND}/{name}").dofadr[0]) for name in hand.PASSIVE_JOINT_NAMES]
            self._passive_dofs = torch.tensor(dofs, device=self.device)
            self._inverse = ActionInverse(self.spec.action, self.device)

        def _resample_command(self, env_ids: Tensor) -> None:
            super()._resample_command(env_ids)
            self.commands.omega[env_ids] = self.start["omega_cmd_palm"]

        def _write_grasp(self, env_ids: Tensor) -> None:
            start, data, rows = self.start, self._env.sim.data, env_ids[:, None]
            action = self._env.action_manager.get_term(ACTION)
            held = torch.clamp(start["joint_target"], self.task.lower, self.task.upper)
            names = ("pen_pos_palm", "pen_quat_palm", "pen_lin_vel_palm", "pen_ang_vel_palm")
            data.qpos[rows, self._pen_qpos], data.qvel[rows, self._pen_dofs] = self._pen_state(*(start[name] for name in names))
            data.qpos[rows, self._active_qpos], data.qpos[rows, self._passive_qpos] = start["joint_pos"], start["passive_joint_pos"]
            data.qvel[rows, self._active_dofs], data.qvel[rows, self._passive_dofs] = start["joint_vel"], start["passive_joint_vel"]
            data.xfrc_applied[env_ids, self._pen_body] = 0.0
            action.start(env_ids, held, self._inverse.hold(held))
            target = self.drive(action.filtered)[env_ids]
            self._env.scene[HAND].set_joint_position_target(target, joint_ids=self._target_ids, env_ids=env_ids)

    class StartTermCfg(SpinCommandTermCfg):
        def build(self, env):
            return StartTerm(self, env)

    class MjlabSimulator:
        def __init__(self):
            cfg = make_reactive_env_cfg(**vars(options))
            cfg.scene.num_envs, cfg.seed, cfg.auto_reset = num_envs, seed, False
            cfg.commands = {COMMAND: StartTermCfg(options=options)}
            # Keep ``cfg.rewards`` and ``cfg.observations["critic"]`` intact so every step invokes
            # ``SpinCommandTerm.outcome()`` (updating contact forces, kinematics, ``_omega_ema``, v7.2 rewards,
            # and exact 294D critic observations).
            cfg.terminations, cfg.metrics = {}, {}
            self.env = ManagerBasedRlEnv(cfg, device=device)
            self.num_envs, self._term = num_envs, self.env.command_manager.get_term(COMMAND)
            self.student_obs = torch.zeros((num_envs, options.actor_obs_dim), device=device)
            self.critic_obs = torch.zeros((num_envs, CRITIC_OBS_DIM), device=device)
            self._command_terms = {}
            offset = 0
            for term in blind.BLIND_CRITIC_OBSERVATIONS:
                if term.name in ("omega_cmd_palm", "omega_err_palm"):
                    self._command_terms[term.name] = (slice(offset, offset + term.dim), term.scale)
                offset += term.dim

        @property
        def state(self) -> TorchBlindState:
            state = self._term._read_state()  # Clone fields that alias simulator buffers overwritten next step.
            return replace(
                state,
                joint_target=state.joint_target.clone(),
                fingertip_contact_force=state.fingertip_contact_force.clone(),
                hand_link_contact_force=(
                    state.hand_link_contact_force.clone() if state.hand_link_contact_force is not None else None
                ),
                action=state.action.clone(),
                omega_cmd_palm=state.omega_cmd_palm.clone(),
                pen_omega_ema_palm=state.pen_omega_ema_palm.clone() if state.pen_omega_ema_palm is not None else None,
                disturbance_wrench_palm=(
                    state.disturbance_wrench_palm.clone() if state.disturbance_wrench_palm is not None else None
                ),
            )

        @property
        def encoder_bias(self) -> Tensor:
            return self._term.dr["encoder_bias_rad"]

        @property
        def pen_radius(self) -> Tensor:
            return self._term.dr.radius

        @property
        def pen_half_length(self) -> Tensor:
            return self._term.dr.half_length

        def reset(self, env_ids: Tensor, start: Mapping[str, Tensor]) -> None:
            self._term.start = start
            obs = self.env.reset(env_ids=env_ids)[0]
            self.student_obs = obs["actor"].clone()
            self.critic_obs = obs["critic"].clone()

        def set_command(self, env_ids: Tensor, omega_cmd: Tensor) -> None:
            self._term.set_omega_cmd(omega_cmd, env_ids, lock=False)
            cmd = slice(-blind.BLIND_ACTOR_CMD_DIM, None)
            self.student_obs[env_ids, cmd] = self._term.observed("actor", "current_proprio")[env_ids, cmd]
            for name, (columns, scale) in self._command_terms.items():
                self.critic_obs[env_ids, columns] = self._term.observed("critic", name)[env_ids] * scale

        def step(self, action: Tensor) -> Tensor:
            obs, reward, _, _, _ = self.env.step(action)
            self.student_obs = obs["actor"].clone()
            self.critic_obs = obs["critic"].clone()
            return torch.nan_to_num(reward.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)

    return MjlabSimulator()


# --- RLPD Bellman-Consistent Episode-Contiguous Dataset Buffer ------------------------------------
def _beta_stratum(beta: float) -> str:
    if beta >= 0.5:
        return "high_beta"
    if beta > 0.0:
        return "mid_beta"
    return "low_beta"


class _CompactEpisode(NamedTuple):
    """Compact contiguous episode storing ``L+1`` obs rows so ``obs=arr[:-1], next_obs=arr[1:]``."""

    actor_seq: np.ndarray  # (L + 1, actor_dim) float32
    critic_seq: np.ndarray  # (L + 1, critic_dim) float32
    actions: np.ndarray  # (L, 15) float32 (actual executed actions!)
    rewards: np.ndarray  # (L,) float32 (true BlindRewardSpec v7.2 rewards!)
    terminated: np.ndarray  # (L,) bool
    truncated: np.ndarray  # (L,) bool
    stratum: str

    @property
    def length(self) -> int:
        return len(self.rewards)


class RLPDDatasetBuffer:
    """Collects 100% Bellman-consistent executed transitions in episode-contiguous order for RLPD.

    Maintains per-env open episodes across DAgger rollouts and retains completed episodes in balanced
    beta strata (``high_beta >= 0.5``, ``0 < mid_beta < 0.5``, ``low_beta == 0``) up to ``max_transitions``
    so the exported ``.npz`` covers both teacher demonstrations and student recovery/drop trajectories.
    """

    STRATA: Final[tuple[str, ...]] = ("high_beta", "mid_beta", "low_beta")

    def __init__(
        self,
        num_envs: int,
        actor_dim: int,
        critic_dim: int,
        *,
        max_transitions: int = 500_000,
        action_dim: int = hand.NUM_ACTIVE,
    ):
        if num_envs < 1 or max_transitions < 1:
            raise ValueError(f"num_envs and max_transitions must be positive, got ({num_envs}, {max_transitions})")
        self.num_envs = int(num_envs)
        self.actor_dim = int(actor_dim)
        self.critic_dim = int(critic_dim)
        self.action_dim = int(action_dim)
        self.max_transitions = int(max_transitions)
        # Keep up to ``max_transitions`` compact transitions per stratum so RAM stays bounded even on 10M runs.
        self._per_stratum_cap = int(max_transitions)
        self._strata: dict[str, deque[_CompactEpisode]] = {s: deque() for s in self.STRATA}
        self._strata_counts: dict[str, int] = {s: 0 for s in self.STRATA}
        self._open: list[dict[str, list[Any]]] = [self._empty_open() for _ in range(self.num_envs)]
        self._open_stratum: list[str] = ["high_beta"] * self.num_envs
        self.total_recorded = 0

    @staticmethod
    def _empty_open() -> dict[str, list[Any]]:
        return {"actor": [], "critic": [], "action": [], "reward": [], "term": [], "trunc": [], "last_next_actor": [], "last_next_critic": []}

    def _push_completed(self, ep: _CompactEpisode) -> None:
        if ep.length <= 0:
            return
        q = self._strata[ep.stratum]
        q.append(ep)
        self._strata_counts[ep.stratum] += ep.length
        while self._strata_counts[ep.stratum] > self._per_stratum_cap and len(q) > 1:
            dropped = q.popleft()
            self._strata_counts[ep.stratum] -= dropped.length

    def _finalize_env(self, env_idx: int, *, force_truncate: bool = False) -> _CompactEpisode | None:
        buf = self._open[env_idx]
        length = len(buf["reward"])
        if length == 0:
            return None
        actor_seq = np.stack([*buf["actor"], buf["last_next_actor"][-1]], axis=0).astype(np.float32, copy=False)
        critic_seq = np.stack([*buf["critic"], buf["last_next_critic"][-1]], axis=0).astype(np.float32, copy=False)
        actions = np.stack(buf["action"], axis=0).astype(np.float32, copy=False)
        rewards = np.asarray(buf["reward"], dtype=np.float32)
        terminated = np.asarray(buf["term"], dtype=bool)
        truncated = np.asarray(buf["trunc"], dtype=bool)
        if force_truncate and not terminated[-1]:
            truncated[-1] = True
        # Ensure strict episode boundary cleanliness: interior steps are never terminal.
        if length > 1:
            terminated[:-1] = False
            truncated[:-1] = False
        ep = _CompactEpisode(
            actor_seq=np.nan_to_num(actor_seq, nan=0.0, posinf=0.0, neginf=0.0),
            critic_seq=np.nan_to_num(critic_seq, nan=0.0, posinf=0.0, neginf=0.0),
            actions=np.clip(np.nan_to_num(actions, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0),
            rewards=np.nan_to_num(rewards, nan=0.0, posinf=0.0, neginf=0.0),
            terminated=terminated,
            truncated=truncated,
            stratum=self._open_stratum[env_idx],
        )
        self._open[env_idx] = self._empty_open()
        return ep

    def add_step(
        self,
        *,
        actor_obs: np.ndarray,
        critic_obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_actor_obs: np.ndarray,
        next_critic_obs: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        beta: float,
    ) -> None:
        """Append one vectorized control step across all ``num_envs`` workers."""
        stratum = _beta_stratum(beta)
        for i in range(self.num_envs):
            buf = self._open[i]
            if buf["reward"] and stratum != self._open_stratum[i]:
                # Split seamlessly at beta-stratum boundaries with truncated=True (Bellman bootstrap intact)
                # so long episodes preserve pure high/mid/low-beta strata in RLPD exports.
                ep = self._finalize_env(i, force_truncate=True)
                if ep is not None:
                    self._push_completed(ep)
                buf = self._open[i]
            if not buf["reward"]:
                self._open_stratum[i] = stratum
            buf["actor"].append(np.asarray(actor_obs[i], dtype=np.float32))
            buf["critic"].append(np.asarray(critic_obs[i], dtype=np.float32))
            buf["action"].append(np.asarray(actions[i], dtype=np.float32))
            buf["reward"].append(float(rewards[i]))
            term_i = bool(terminated[i])
            trunc_i = bool(truncated[i]) and not term_i
            buf["term"].append(term_i)
            buf["trunc"].append(trunc_i)
            buf["last_next_actor"] = [np.asarray(next_actor_obs[i], dtype=np.float32)]
            buf["last_next_critic"] = [np.asarray(next_critic_obs[i], dtype=np.float32)]
            self.total_recorded += 1
            if term_i or trunc_i:
                ep = self._finalize_env(i, force_truncate=False)
                if ep is not None:
                    self._push_completed(ep)

    def flush_open_episodes(self) -> None:
        """Finalize any still-open episodes with ``truncated[-1] = True`` (if not terminated)."""
        for i in range(self.num_envs):
            ep = self._finalize_env(i, force_truncate=True)
            if ep is not None:
                self._push_completed(ep)

    def _select_episodes(self) -> list[_CompactEpisode]:
        """Select episode-contiguous subsets across non-empty strata up to ``max_transitions``."""
        available = {s: list(self._strata[s]) for s in self.STRATA if self._strata[s]}
        if not available:
            return []
        totals = {s: sum(ep.length for ep in eps) for s, eps in available.items()}
        if sum(totals.values()) <= self.max_transitions:
            selected: list[_CompactEpisode] = []
            for s in self.STRATA:
                selected.extend(available.get(s, ()))
            return selected

        # Water-filling balanced quotas across non-empty strata so small strata keep 100% and large strata fill the rest.
        remaining_budget = self.max_transitions
        quotas: dict[str, int] = {}
        active = list(available.keys())
        while active and remaining_budget > 0:
            share = remaining_budget // len(active)
            if share == 0:
                for s in active[:remaining_budget]:
                    quotas[s] = quotas.get(s, 0) + 1
                remaining_budget = 0
                break
            saturated: list[str] = []
            for s in active:
                if totals[s] <= share:
                    quotas[s] = totals[s]
                    remaining_budget -= totals[s]
                    saturated.append(s)
            if not saturated:
                rem = remaining_budget - share * len(active)
                for idx, s in enumerate(active):
                    quotas[s] = share + (1 if idx < rem else 0)
                remaining_budget = 0
                break
            active = [s for s in active if s not in saturated]

        selected = []
        for s in self.STRATA:
            quota = quotas.get(s, 0)
            if quota <= 0 or s not in available:
                continue
            # Prefer the most recent episodes inside each stratum while preserving chronological order.
            picked: list[_CompactEpisode] = []
            used = 0
            for ep in reversed(available[s]):
                if used + ep.length <= quota:
                    picked.append(ep)
                    used += ep.length
                elif used == 0 and quota > 0:
                    # Single episode exceeds stratum quota: cleanly truncate its prefix to fit.
                    k = quota
                    term = ep.terminated[:k].copy()
                    trunc = ep.truncated[:k].copy()
                    if not term[-1]:
                        trunc[-1] = True
                    picked.append(
                        _CompactEpisode(
                            actor_seq=ep.actor_seq[: k + 1],
                            critic_seq=ep.critic_seq[: k + 1],
                            actions=ep.actions[:k],
                            rewards=ep.rewards[:k],
                            terminated=term,
                            truncated=trunc,
                            stratum=ep.stratum,
                        )
                    )
                    used = k
                    break
            selected.extend(reversed(picked))
        return selected

    def save(self, path: Path, metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Atomically save episode-contiguous RLPD transitions to ``path`` (``.npz``)."""
        self.flush_open_episodes()
        episodes = self._select_episodes()
        if not episodes:
            raise ValueError("RLPDDatasetBuffer has no transitions to export")

        actor_obs = np.ascontiguousarray(np.concatenate([ep.actor_seq[:-1] for ep in episodes], axis=0), dtype=np.float32)
        next_actor_obs = np.ascontiguousarray(np.concatenate([ep.actor_seq[1:] for ep in episodes], axis=0), dtype=np.float32)
        critic_obs = np.ascontiguousarray(np.concatenate([ep.critic_seq[:-1] for ep in episodes], axis=0), dtype=np.float32)
        next_critic_obs = np.ascontiguousarray(np.concatenate([ep.critic_seq[1:] for ep in episodes], axis=0), dtype=np.float32)
        actions = np.ascontiguousarray(np.concatenate([ep.actions for ep in episodes], axis=0), dtype=np.float32)
        rewards = np.ascontiguousarray(np.concatenate([ep.rewards for ep in episodes], axis=0), dtype=np.float32)
        terminated = np.ascontiguousarray(np.concatenate([ep.terminated for ep in episodes], axis=0), dtype=bool)
        truncated = np.ascontiguousarray(np.concatenate([ep.truncated for ep in episodes], axis=0), dtype=bool)
        if not terminated[-1]:
            truncated[-1] = True

        strata_summary: dict[str, int] = {s: 0 for s in self.STRATA}
        for ep in episodes:
            strata_summary[ep.stratum] += ep.length

        meta_out: dict[str, Any] = {
            "schema": "allex_dagger_rlpd:1",
            "created_at": datetime.now(UTC).isoformat(),
            "num_transitions": len(rewards),
            "num_episodes": len(episodes),
            "total_recorded_transitions": int(self.total_recorded),
            "actor_obs_dim": int(actor_obs.shape[1]),
            "critic_obs_dim": int(critic_obs.shape[1]),
            "action_dim": int(actions.shape[1]),
            "terminated_count": int(terminated.sum()),
            "truncated_count": int(truncated.sum()),
            "mean_reward": float(rewards.mean()),
            "strata_transitions": strata_summary,
            **(dict(metadata) if metadata is not None else {}),
        }

        target = Path(path)
        if target.suffix != ".npz":
            target = target.with_suffix(".npz")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f".{target.stem}.{os.getpid()}.tmp.npz")
        try:
            np.savez(
                tmp_path,
                actor_obs=actor_obs,
                critic_obs=critic_obs,
                actions=actions,
                rewards=rewards,
                next_actor_obs=next_actor_obs,
                next_critic_obs=next_critic_obs,
                terminated=terminated,
                truncated=truncated,
                metadata_json=np.asarray(json.dumps(meta_out, sort_keys=True)),
            )
            os.replace(tmp_path, target)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        return {**meta_out, "path": str(target)}


# --- Data collection ------------------------------------------------------------------------------
class ObsStatistics:
    """Running mean and variance of the student observation, in the layouts of both readers of a checkpoint."""

    def __init__(self, dim: int, device: str | torch.device):
        self.mean, self.sum_squares = torch.zeros((2, dim), dtype=torch.float64, device=device)
        self.count = 0

    def update(self, obs: Tensor) -> None:
        obs, count, total = obs.double(), self.count, self.count + len(obs)
        mean = obs.mean(0)
        delta = mean - self.mean
        self.mean += delta * len(obs) / total
        self.sum_squares += (obs - mean).square().sum(0) + delta.square() * count * len(obs) / total
        self.count = total

    def to_state(self) -> dict[str, Any]:
        """``load_flashsac_policy`` reads ``mean`` and ``var``, and ``RunningMeanStd.from_state`` ``means`` and ``vars``.

        The former skips the normalization without a warning if its names are missing.
        """
        mean = {OBS_KEY: self.mean.float().cpu().numpy()}
        var = {OBS_KEY: (self.sum_squares / max(self.count, 1)).float().cpu().numpy()}
        return {
            "mean": mean, "var": var, "means": mean, "vars": var,
            "count": np.asarray(self.count, np.float64), "epsilon": np.asarray(OBS_EPSILON, np.float64),
        }  # fmt: skip


class Chunk(NamedTuple):
    """``T`` steps of ``N`` environments. Dilated history taps are reconstructed on the fly when sampled."""

    frames: np.ndarray  # (T, N, 60), the newest proprioception frame of each observation.
    extras: np.ndarray  # (T, N, E), current-step blind extras (81D) or mimic tail (127D).
    starts: np.ndarray  # (T, N), step at which the episode started, counted over all chunks.
    labels: np.ndarray  # (T, N, 15), the action of the teacher.
    aux_targets: np.ndarray  # (T, N, 23), [pen_pos_bounded(3), pen_axis_palm(3), hand_link_contact_binary(16), pen_in_hand(1)].


@dataclass(frozen=True)
class CollectStats:
    """What happened in one chunk. Angles are in rad."""

    beta: float
    episodes: int
    mean_episode_steps: float
    completed_frac: float
    first_frame_episodes: int  # From the first frame of a clip or the ready grasp, as a deployed student starts.
    first_frame_completed_frac: float
    mid_clip_episodes: int  # From a state inside a clip.
    mid_clip_completed_frac: float
    ends: dict[str, int]
    label_rmse: float | None  # Student against teacher, on states that were not yet in the data. None if it never acted.
    target_rmse: float  # Executed joint target against that of the teacher.
    saturated_frac: float  # Labels on their bound, where the action space cannot follow the teacher.
    spin_rad_s: float  # Mean signed spin along the command (active spinning workers).
    mean_v72_reward: float = 0.0  # Mean per-step BlindRewardSpec v7.2 reward observed during rollout.


def spin_sources(library: PenSpinMotionLibrary, x: np.ndarray) -> np.ndarray:
    """Name of the spin clip that every frame belongs to. ``x`` is the palm-normal command of every frame.

    A chain ``chain_A__B`` shows A until its command first stops, and B from there on.
    """
    sources = []
    for name, start, end in zip(library.names, library.starts, library.ends, strict=True):
        frames = np.full(end - start, name, dtype=object)
        if name.startswith("chain_") and "__" in name:
            first, second = name.removeprefix("chain_").split("__", 1)
            stopped = np.cumsum(x[start:end] == 0) > 0
            frames[:] = np.where(stopped, second, first)
        sources.append(frames)
    return np.concatenate(sources).astype(str)


class PalmStartSampler(TorchStartSampler):
    """Draw both palm spin directions and, within each, every spin clip equally often.

    The adaptive failure weights choose the frame within a clip.
    """

    def __init__(
        self, library: PenSpinMotionLibrary, sampling: AdaptiveSamplingSpec, device: str | torch.device, commands: Tensor
    ):
        super().__init__(library.lengths, library.dt, sampling, device)
        # A bin can straddle a command switch. Give each possible frame its share of the bin.
        bins = torch.arange(self.num_bins, device=device)
        frames = bins.repeat_interleave(self.widths)
        offsets = torch.arange(len(frames), device=device) - (self.widths.cumsum(0) - self.widths)[frames]
        self.rows = torch.cat((frames, bins))
        self.steps_at_start = torch.cat((self.starts[frames] + offsets, -torch.ones_like(bins)))
        self.clip_at_start = self.clips[self.rows]
        first = torch.as_tensor(library.starts, device=device)[self.clip_at_start]
        x = commands[first + self.steps_at_start.clamp(min=0), 0]
        # Rest starts always track frame zero, even when the bin belongs to Spin B.
        rest = sampling.init_hold_prob
        mass = torch.cat(((1 - rest) / self.widths[frames], torch.full_like(self.scores, rest)))
        self.mass = torch.stack((x < 0, x > 0)) * mass
        frame_sources = spin_sources(library, commands[:, 0].cpu().numpy())
        _, ids = np.unique(frame_sources, return_inverse=True)
        self.source_at_start = torch.as_tensor(ids, device=device)[first + self.steps_at_start.clamp(min=0)]
        self.num_sources = int(ids.max()) + 1
        self.balanced = bool(self.mass.sum(1).gt(0).all())
        self.cw_prob = 0.5

    def sample(self, count: int) -> tuple[Tensor, Tensor]:
        if not self.balanced:
            return super().sample(count)
        weights = self.mass * self.probabilities()[self.rows]
        # Long clips and clips that fail often must not crowd out the other speeds.
        total = weights.new_zeros((2, self.num_sources)).index_add_(1, self.source_at_start, weights)
        weights = weights / total.gather(1, self.source_at_start.expand(2, -1)).clamp(min=torch.finfo(weights.dtype).tiny)
        cw, ccw = torch.multinomial(weights, count, replacement=True)
        # Stratify each batch. A random offset keeps odd batches and isolated resets unbiased.
        rank = torch.randperm(count, device=cw.device) + torch.rand((), device=cw.device)
        pick = torch.where(rank < count * self.cw_prob, cw, ccw)
        return self.clip_at_start[pick], self.steps_at_start[pick]


READY_HOLD_STEPS = 2  # Frames of the hub dwell that a launch from the ready grasp holds before the bridge out.


class ReadyAnchors(NamedTuple):
    """Launches from rest, one row each."""

    anchors: Tensor  # (N, 2), clip and step at which the teacher starts to track.
    weights: Tensor  # (N,)
    lead: Tensor  # (N,), steps before the clip commands the spin. The student is commanded to spin from step 0.
    from_rest: Tensor  # (N,), whether the episode starts on the ready grasp, not on the pose of the clip.


def ready_anchors(library: PenSpinMotionLibrary, commands: Tensor, palm_normal: bool) -> ReadyAnchors | None:
    """Return the launches from rest and their sampling weights.

    A launch from the ready grasp of a spin that a chain bridges out to tracks that chain from the last frames of its hub
    dwell, so that the teacher holds, bridges out and spins. A spin without such a chain starts on its own clip (step -1),
    as does the cradle hold. A chain also starts from its own pose in the dwell before its second spin. Each outgoing
    direction has the same weight, divided between the two kinds of launch in the same way, and within a kind evenly
    over the spin clips.
    """
    direct, dwell = [], []  # (clip, direction, source) and (clip, first bridge-out frame, direction, source).
    if palm_normal:
        x = commands[:, 0].cpu().numpy()
        frame_sources = spin_sources(library, x)
        for i, name in enumerate(library.names):
            spin = x[library.starts[i]:library.ends[i]]
            # Every synthetic clip starts on the ready grasp. Of the human clips, only clip_007 does.
            if name == "clip_007" or name.startswith("synth_"):
                direct.append((i, np.sign(spin[0]), name))
            # Hub chains command zero through the dwell, then Spin B from the first bridge-out frame.
            if name.startswith("chain_"):
                for out in np.flatnonzero((spin[:-1] == 0) & (spin[1:] != 0)) + 1:
                    if out >= 12 and not spin[out - 12:out].any():
                        dwell.append((i, int(out), np.sign(spin[out]), frame_sources[library.starts[i] + out]))
    routed = {source for *_, source in dwell}
    # Rows of (clip, step, lead, from_rest, direction, source).
    rows = [(i, -1, 0, True, sign, source) for i, sign, source in direct if not (sign and source in routed)]
    for i, out, sign, source in dwell:
        rows.append((i, out - 12, 0, False, sign, source))
        rows.append((i, out - READY_HOLD_STEPS, READY_HOLD_STEPS, True, sign, source))
    if not rows:
        closest = nearest_start(library)
        if closest is None:
            return None
        rows = [(closest, -1, 0, True, 0, library.names[closest])]
    keys = [(sign, from_rest, source) for *_, from_rest, sign, source in rows]
    per_key, clips_of_kind = Counter(keys), Counter(key[:2] for key in set(keys))
    # From rest a spin counts once, however many chains lead into it, and in a dwell every chain counts.
    counted = (*{key for key in keys if key[1]}, *(key for key in keys if not key[1]))
    share = Counter(from_rest for sign, from_rest, _ in counted if sign)  # Of the spin launches of each kind.
    total = {sign: sum(share[kind] for other, kind in clips_of_kind if other == sign) for sign in {key[0] for key in keys}}
    # Hold workers already supply most zero commands. Reserve a small share for the standalone cradle.
    weights = [
        (share[from_rest] / total[sign] if sign else 0.1) / clips_of_kind[sign, from_rest] / per_key[sign, from_rest, source]
        for sign, from_rest, source in keys
    ]
    device = commands.device
    return ReadyAnchors(
        torch.tensor([row[:2] for row in rows], device=device),
        torch.tensor(weights, device=device),
        torch.tensor([row[2] for row in rows], device=device),
        torch.tensor([row[3] for row in rows], device=device),
    )


class Collector:
    """Rolls out a mixture of Mimic teacher and Blind student, labeling every state with teacher actions and 23D aux targets."""

    def __init__(
        self,
        simulator: Simulator,
        library: PenSpinMotionLibrary,
        teacher: Teacher,
        inverse: ActionInverse,
        *,
        commands: np.ndarray | Tensor,
        command_jitter: float = 0.0,
        cmd_axis_jitter_deg: float = 0.0,
        cmd_speed_jitter: float | None = None,
        cmd_spec: blind.SpinCommandSpec = blind.TILTED_3D_SPIN_CMD,
        hold_workers: int = 0,
        hold_options: ReactiveOptions | None = None,
        hold_max_steps: int = 200,
        rest_start_prob: float = 0.3,
        ready_start_prob: float = 0.1,
        history_spec: blind.BlindHistorySpec | int = blind.BLIND_DEFAULT_HISTORY_LEN,
        starts: StartStates | None = None,
        device: str | torch.device = "cpu",
    ):
        """``commands`` supplies one 3D angular velocity per clip or per frame (rad/s).

        Episodes inside a clip begin in ``starts``, by default on the poses of the clip.
        """
        self.sim, self.teacher, self.inverse, self.device = simulator, teacher, inverse, torch.device(device)
        self.history_spec = (
            blind.BlindHistorySpec(history_len=history_spec) if isinstance(history_spec, int) else history_spec
        )
        self.history = self.history_spec.history_len
        self.motion, self.task = TorchMotionLibrary(library, device), teacher.task
        self.starts = TorchStartStates(starts or StartStates.from_clips(library), device)
        self._reactive_task = TorchReactiveTask(blind.DEFAULT_BLIND_TASK, device)
        # Step -1 holds the first frame for one step without velocity. That is how a deployed student starts.
        sampling = AdaptiveSamplingSpec(init_hold_prob=rest_start_prob, init_hold_s=(library.dt, library.dt))
        self.frame_commands = torch.as_tensor(commands, dtype=torch.float32, device=device)
        if self.frame_commands.shape == (library.num_clips, 3):
            self.frame_commands = self.frame_commands.repeat_interleave(self.motion.lengths, dim=0)
        elif self.frame_commands.shape != (library.ends[-1], 3):
            raise ValueError("commands must have shape (num_clips, 3) or (total_frames, 3)")
        self.nominal = torch.zeros((simulator.num_envs, 3), device=device)
        self.command_jitter = command_jitter
        self.cmd_axis_jitter_deg = cmd_axis_jitter_deg
        self.cmd_speed_jitter = command_jitter if cmd_speed_jitter is None else cmd_speed_jitter
        self.cmd_spec = cmd_spec
        self.ready_start_prob = ready_start_prob
        palm_normal = cmd_spec.preset == PALM_NORMAL
        self.sampler = (
            PalmStartSampler(library, sampling, device, self.frame_commands)
            if palm_normal else TorchStartSampler(library.lengths, library.dt, sampling, device)
        )
        self.ready_anchors = ready_anchors(library, self.frame_commands, palm_normal)
        ready = settled({
            "joint_pos": hand.DEFAULT_JOINT_POS, "passive_joint_pos": hand.eval_coupled_joints(hand.DEFAULT_JOINT_POS),
            "pen_pos_palm": np.array(hand.READY_PEN_POS_PALM), "pen_quat_palm": np.array(hand.READY_PEN_QUAT_PALM),
        })  # fmt: skip
        self._ready = {name: torch.as_tensor(np.array(value), dtype=torch.float32, device=device) for name, value in ready.items()}
        count = simulator.num_envs
        if not 0 <= hold_workers < count:
            raise ValueError(f"hold_workers must lie in [0, {count - 1}], got {hold_workers}")
        self.holding = torch.arange(count, device=device) >= count - hold_workers
        self.hold_max_steps = hold_max_steps
        self.hold_joint_pos = torch.zeros((count, hand.NUM_ACTIVE), device=device)
        self.hold_pen_pos = torch.zeros((count, 3), device=device)
        self.hold_steps = torch.zeros(count, dtype=torch.long, device=device)
        self._up_palm = torch.as_tensor(hand.palm_rotation_w()[2], dtype=torch.float32, device=device)
        self._hold_pool: dict[str, Tensor] | None = None
        self._hold_count = 0
        if hold_workers > 0:
            pool_opts = replace(hold_options or ReactiveOptions(), init_grasp_pool=True)
            pool = start_grasps(pool_opts)
            self._hold_count = len(pool)
            arrays = settled({
                "joint_pos": pool.joint_pos, "passive_joint_pos": pool.all_joint_pos[:, list(hand.PASSIVE_IN_FULL)],
                "pen_pos_palm": pool.pen_pos, "pen_quat_palm": pool.pen_quat,
            })  # fmt: skip
            self._hold_pool = {name: torch.as_tensor(array, dtype=torch.float32, device=device) for name, array in arrays.items()}
            self._hold_pool["omega_cmd_palm"] = torch.zeros((self._hold_count, 3), device=device)

        # Clip, frame of the current observation, first frame of the episode, episode start step, total episode steps.
        self.clip_ids, self.time_steps, self.first_frames, self.started, self.ep_steps = torch.zeros((5, count), dtype=torch.long, device=device)
        # Earliest frame whose command the student may get, and whether the episode started on the ready grasp.
        self.command_from = torch.zeros(count, dtype=torch.long, device=device)
        self.from_rest = torch.zeros(count, dtype=torch.bool, device=device)
        self.total_steps, self._begun = 0, False

    def _sample_spin_commands(self, clip_ids: Tensor) -> Tensor:
        return self._sample_spin_commands_from_nominal(self.frame_commands[self.motion.starts[clip_ids]])

    def _sample_spin_commands_from_nominal(self, nominal: Tensor) -> Tensor:
        if self.cmd_axis_jitter_deg > 0.0 or self.cmd_spec.preset == PALM_NORMAL:
            return perturb_omega_commands(
                nominal,
                axis_jitter_deg=self.cmd_axis_jitter_deg,
                speed_jitter=self.cmd_speed_jitter,
                max_tilt_deg=self.cmd_spec.max_tilt_deg,
                speed_range=self.cmd_spec.speed_range_rad_s,
                allow_reverse=self.cmd_spec.allow_reverse,
            )
        active = torch.linalg.vector_norm(nominal, dim=1, keepdim=True) > 1e-6
        jitter = self.command_jitter * (2 * torch.rand_like(nominal) - 1)
        return torch.where(active, nominal + jitter, nominal)

    def _reset(self, env_ids: Tensor) -> None:
        count = len(env_ids)
        if isinstance(self.sampler, PalmStartSampler) and self.sampler.balanced:
            # Longer surviving episodes otherwise dominate the exported transitions. Fill the
            # shortfall among live spin workers, without changing commands in ongoing episodes.
            live = self.nominal[:, 0].sign().masked_fill(self.holding, 0)
            live[env_ids] = 0
            slots = (~self.holding[env_ids]).sum().clamp(min=1)
            self.sampler.cw_prob = (0.5 + 0.5 * live.sum() / slots).clamp(0, 1)
        clip_ids, steps = self.sampler.sample(count)
        lead = torch.zeros(count, dtype=torch.long, device=self.device)
        settled_ready = torch.zeros(count, dtype=torch.bool, device=self.device)
        if self.ready_anchors is not None and self.ready_start_prob:
            rows = torch.multinomial(self.ready_anchors.weights, count, replacement=True)
            ids, frames = self.ready_anchors.anchors[rows].T
            ready = torch.rand(count, device=self.device) < self.ready_start_prob
            clip_ids, steps = torch.where(ready, ids, clip_ids), torch.where(ready, frames, steps)
            lead = torch.where(ready, self.ready_anchors.lead[rows], lead)
            settled_ready = ready & self.ready_anchors.from_rest[rows]
        steps, start = self.starts.choose(clip_ids, steps)
        # Interior anchors have their own cradle pose and teacher state at the chosen dwell frame.
        start = {name: torch.where(settled_ready[:, None], value, start[name]) for name, value in self._ready.items()}
        # A deployed student is commanded to spin at once, while the teacher still holds the pen before the bridge.
        command_from = torch.where(lead > 0, steps + lead, 0)
        self.command_from[env_ids], self.from_rest[env_ids] = command_from, settled_ready
        nominal = self.frame_commands[self.motion.frame_ids(clip_ids, torch.maximum(steps, command_from))]
        self.nominal[env_ids] = nominal
        start["omega_cmd_palm"] = self._sample_spin_commands_from_nominal(nominal)
        held_mask = self.holding[env_ids]
        if held_mask.any() and self._hold_pool is not None:
            hold_rows = torch.randint(self._hold_count, (count,), device=self.device)
            start = {name: torch.where(held_mask[:, None], self._hold_pool[name][hold_rows], value) for name, value in start.items()}
            self.hold_joint_pos[env_ids] = torch.where(held_mask[:, None], start["joint_pos"], self.hold_joint_pos[env_ids])
            self.hold_pen_pos[env_ids] = torch.where(held_mask[:, None], start["pen_pos_palm"], self.hold_pen_pos[env_ids])
            self.hold_steps[env_ids] = 0
        self.clip_ids[env_ids], self.time_steps[env_ids], self.first_frames[env_ids] = clip_ids, steps, steps
        self.started[env_ids] = self.total_steps
        self.ep_steps[env_ids] = 0
        self.teacher.reset(env_ids, start)
        self.sim.reset(env_ids, start)

    def label(self, state: TorchBlindState) -> tuple[Tensor, Tensor]:
        """``(student action, joint target)`` of the teacher in ``state``."""
        ref = self.motion.reference(self.clip_ids, self.time_steps)
        following = self.motion.lookup(self.clip_ids, self.time_steps + 1)["joint_pos"]
        target = self.teacher.joint_target(
            state,
            ref,
            following,
            encoder_bias=self.sim.encoder_bias,
            pen_radius=self.sim.pen_radius,
            pen_half_length=self.sim.pen_half_length,
        )
        action = self.inverse(target + self.sim.encoder_bias, state.joint_target)
        if self.holding.any():
            hold_target = self.hold_joint_pos
            hold_action = self.inverse(hold_target + self.sim.encoder_bias, state.joint_target)
            action = torch.where(self.holding[:, None], hold_action, action)
            target = torch.where(self.holding[:, None], hold_target, target)
        return action, target

    def _hold_terminations(self, state: TorchBlindState) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        limits = blind.DEFAULT_BLIND_TASK.termination
        fast = torch.cat((state.pen_lin_vel_palm, state.joint_vel), dim=1)
        pose = (state.joint_pos, state.pen_pos_palm, state.pen_quat_palm, state.pen_axis_palm, state.pen_ang_vel_palm)
        finite = torch.isfinite(torch.cat((fast, *pose), dim=1)).all(dim=1)
        conditions = {
            "unstable": ~finite | (fast.abs() > limits.max_speed).any(dim=1),
            "dropped": state.pen_pos_palm @ self._up_palm < -limits.drop_below_palm_m,
            "far_from_palm": torch.linalg.vector_norm(state.pen_pos_palm - self.hold_pen_pos, dim=1) > limits.max_palm_distance_m,
        }
        failed = torch.stack(tuple(conditions.values())).any(dim=0)
        timed_out = (self.hold_steps >= self.hold_max_steps) & ~failed
        conditions["hold_time_out"] = timed_out
        return failed, timed_out, conditions

    @torch.no_grad()
    def collect(
        self,
        steps: int,
        beta: float,
        student: Callable[[Tensor], Tensor] | None,
        statistics: ObsStatistics,
        *,
        rlpd_buffer: RLPDDatasetBuffer | None = None,
    ) -> tuple[Chunk, CollectStats]:
        """``steps`` more steps of every environment. Episodes continue from the previous call."""
        if student is None and beta < 1:
            raise ValueError("beta < 1 needs a student")
        count, device, split = self.sim.num_envs, self.device, self.history_spec.flat_dim
        if not self._begun:
            self._reset(torch.arange(count, device=device))
            self._begun = True
        extras = self.sim.student_obs.shape[1] - split
        frames, extra, labels, aux = (
            torch.empty((steps, count, dim), device=device) for dim in (FRAME_DIM, extras, hand.NUM_ACTIVE, AUX_DIM)
        )
        starts = torch.empty((steps, count), dtype=torch.long, device=device)
        # Sums: [action_sqerr, target_sqerr, saturated, spin_sum, spin_count, reward_sum]
        sums = torch.zeros(6, dtype=torch.float64, device=device)
        ends: Counter[str] = Counter()
        episodes = episode_steps = 0
        by_start = torch.zeros((2, 2), dtype=torch.long, device=device)  # [first frame, mid clip] x [episodes, completed]
        blind_limit = blind.DEFAULT_BLIND_TASK.timing.max_episode_steps
        for step in range(steps):
            state = self.sim.state
            obs = self.sim.student_obs
            critic_before = self.sim.critic_obs.clone() if rlpd_buffer is not None else None
            obs_before = obs.clone() if rlpd_buffer is not None else None
            statistics.update(obs)
            aux_t = compute_blind_aux_targets_torch(state, self._reactive_task)
            label, target = self.label(state)
            frames[step], extra[step], starts[step], labels[step], aux[step] = (
                obs[:, split - FRAME_DIM : split],
                obs[:, split:],
                self.started,
                label,
                aux_t,
            )
            action = label
            if student is not None:
                own = student(obs)
                action = torch.where(torch.rand((count, 1), device=device) < beta, label, own)
                sums[0] += (own - label).square().mean()
            executed_action = action.clamp(-1.0, 1.0)
            bias = self.sim.encoder_bias.clone()  # Of the episode that this step belongs to.
            reward_t = self.sim.step(executed_action)
            sums[5] += reward_t.double().mean()
            self.total_steps += 1
            self.ep_steps += 1
            spinning_mask = ~self.holding
            self.time_steps += spinning_mask.long()
            self.hold_steps += self.holding.long()

            state = self.sim.state
            executed = torch.clamp(state.joint_target - bias, self.task.lower, self.task.upper)  # As the drive does.
            self.teacher.settle(executed)
            sums[1] += (executed - target).square().mean()
            sums[2] += (label.abs() >= 1).float().mean()
            cmd_norm = torch.linalg.vector_norm(state.omega_cmd_palm, dim=1)
            active_spin = spinning_mask & (cmd_norm > 0.1)
            if active_spin.any():
                command_dir = state.omega_cmd_palm[active_spin] / cmd_norm[active_spin, None]
                rates = torch.nan_to_num((transverse_velocity(state)[active_spin] * command_dir).sum(1), 0.0, 0.0, 0.0)
                sums[3] += rates.double().sum()
                sums[4] += float(active_spin.sum().item())

            # Reward and spin belong to the old command. Both next observations must show the new one.
            nominal = self.frame_commands[self.motion.frame_ids(self.clip_ids, torch.maximum(self.time_steps, self.command_from))]
            changed_ids = (spinning_mask & (nominal != self.nominal).any(dim=1)).nonzero().flatten()
            if len(changed_ids):
                self.nominal[changed_ids] = nominal[changed_ids]
                self.sim.set_command(changed_ids, self._sample_spin_commands_from_nominal(nominal[changed_ids]))

            ref = self.motion.reference(self.clip_ids, self.time_steps)
            completed = self.motion.completed(self.clip_ids, self.time_steps)
            length = self.ep_steps
            # Beyond these limits, the teacher has never been trained and its answers are worthless.
            failed, truncated, conditions = self.task.terminations(
                state, ref, completed, self.ep_steps, task.DEFAULT_TASK.timing.max_episode_steps
            )
            if self.holding.any():
                h_failed, h_trunc, h_cond = self._hold_terminations(state)
                failed = torch.where(self.holding, h_failed, failed)
                truncated = torch.where(self.holding, h_trunc, truncated)
                merged: dict[str, Tensor] = {}
                for name in (*conditions.keys(), *h_cond.keys()):
                    c_spin = conditions.get(name, torch.zeros_like(failed))
                    c_hold = h_cond.get(name, torch.zeros_like(failed))
                    merged[name] = torch.where(self.holding, c_hold, c_spin)
                conditions = merged

            # True Blind environment terminations (unstable | dropped | far_from_palm) for Bellman-consistent RLPD.
            blind_failed, _, blind_conditions = self._reactive_task.terminations(state, self.ep_steps, blind_limit, suppressed=None)
            done = failed | truncated | blind_failed

            self.sampler.record(self.clip_ids, self.first_frames, self.time_steps, failed, done & spinning_mask)
            self.sampler.tick()

            # Capture the pre-reset ``next_obs`` so interior steps satisfy ``next_obs[t] == obs[t+1]``
            # bit-for-bit AND terminal steps preserve the true pre-reset terminal observations.
            if rlpd_buffer is not None:
                assert obs_before is not None and critic_before is not None
                rlpd_term = blind_failed
                rlpd_trunc = done & ~blind_failed
                # The simulator's own limits are out of reach (``ENDLESS``), so the failure penalty of the RL task is paid here.
                penalty = self.cmd_spec.cradle_bridge.failure_penalty
                rlpd_reward = reward_t - penalty * blind.penalized_failures(blind_conditions).to(reward_t.dtype)
                rlpd_buffer.add_step(
                    actor_obs=obs_before.cpu().numpy(),
                    critic_obs=critic_before.cpu().numpy(),
                    actions=executed_action.cpu().numpy(),
                    rewards=rlpd_reward.cpu().numpy(),
                    next_actor_obs=self.sim.student_obs.cpu().numpy(),
                    next_critic_obs=self.sim.critic_obs.cpu().numpy(),
                    terminated=rlpd_term.cpu().numpy(),
                    truncated=rlpd_trunc.cpu().numpy(),
                    beta=beta,
                )

            if len(env_ids := done.nonzero().flatten()):
                episodes, episode_steps = episodes + len(env_ids), episode_steps + int(length[env_ids].sum())
                for name, value in conditions.items():
                    ends[name] += int(value[env_ids].sum())
                deployed = self.from_rest | (self.first_frames <= 0)
                for row, inside in enumerate((deployed, ~deployed)):
                    ended = done & spinning_mask & inside
                    by_start[row] += torch.stack((ended.sum(), (ended & conditions["clip_completed"]).sum()))
                self._reset(env_ids)

        chunk = Chunk(*(x.cpu().numpy() for x in (frames, extra, starts, labels, aux)))
        own_error, target_error, saturated = (sums[:3] / steps).tolist()
        spin = float((sums[3] / sums[4].clamp(min=1.0)).item()) if float(sums[4].item()) > 0.0 else 0.0
        mean_rew = float((sums[5] / steps).item())
        completed_count = ends["clip_completed"] + ends["hold_time_out"]
        (first, first_completed), (mid, mid_completed) = by_start.tolist()
        stats = CollectStats(
            beta=beta,
            episodes=episodes,
            mean_episode_steps=episode_steps / max(episodes, 1),
            completed_frac=completed_count / max(episodes, 1),
            first_frame_episodes=first,
            first_frame_completed_frac=first_completed / max(first, 1),
            mid_clip_episodes=mid,
            mid_clip_completed_frac=mid_completed / max(mid, 1),
            ends={name: n for name, n in ends.items() if n},
            label_rmse=None if student is None else math.sqrt(own_error),
            target_rmse=math.sqrt(target_error),
            saturated_frac=saturated,
            spin_rad_s=spin,
            mean_v72_reward=mean_rew,
        )
        return chunk, stats


# --- Learning -------------------------------------------------------------------------------------
def _tap_offsets_for(history_spec: blind.BlindHistorySpec | int) -> jax.Array:
    spec = blind.BlindHistorySpec(history_len=history_spec) if isinstance(history_spec, int) else history_spec
    assert spec.tap_indices is not None
    return jnp.asarray([idx - (spec.history_len - 1) for idx in spec.tap_indices], dtype=jnp.int32)


def stack_observation(
    data: Chunk,
    steps: jax.Array,
    envs: jax.Array,
    history: blind.BlindHistorySpec | int,
) -> jax.Array:
    """Observations ``(B, num_taps * 60 + E)`` of the given rows, matching ``ProprioHistoryBuffer`` bit-for-bit.

    A reset fills the entire ring buffer with the first frame, so older dilated tap slots clamp at ``starts``.
    """
    offsets = _tap_offsets_for(history)
    slots = jnp.maximum(steps[:, None] + offsets[None, :], data.starts[steps, envs][:, None])
    frames = data.frames[slots, envs[:, None]]
    return jnp.concatenate((frames.reshape(len(steps), -1), data.extras[steps, envs]), axis=1)


def updates_per_iteration(samples: int, epochs: int, batch_size: int) -> int:
    """Gradient steps for ``epochs`` passes, rounded up to whole compiled calls."""
    updates = math.ceil(epochs * samples / batch_size)
    return updates if updates <= UPDATES_PER_CALL else UPDATES_PER_CALL * math.ceil(updates / UPDATES_PER_CALL)


def _compute_aux_loss_and_acc(aux_logits: jax.Array, aux_targets: jax.Array) -> tuple[jax.Array, jax.Array]:
    """See-to-Reach, Feel-to-Grasp 23D auxiliary loss & full 16-link ``c_full`` contact accuracy.

    Layout of ``aux_targets``:
        - ``[0:3]``: ``pen_pos_bounded`` (scaled MSE in ``POSITION_BOUND_M`` units)
        - ``[3:6]``: ``pen_axis_palm`` (sign-invariant ``1 - (hat_a . a)^2``)
        - ``[6:22]``: ``hand_link_contact_binary`` (16-link ``c_full`` binary cross-entropy with logits + accuracy)
        - ``[22:23]``: ``pen_in_hand_score`` (MSE on sigmoid)
    """
    contact_end = 6 + hand.NUM_HAND_CONTACT_LINKS  # 22
    pred_pos = aux_logits[:, 0:3]
    tgt_pos = aux_targets[:, 0:3]
    pos_loss = jnp.square((pred_pos - tgt_pos) / task.POSITION_BOUND_M).mean()

    pred_axis_raw = aux_logits[:, 3:6]
    tgt_axis = aux_targets[:, 3:6]
    pred_axis = pred_axis_raw / jnp.sqrt(jnp.sum(jnp.square(pred_axis_raw), axis=-1, keepdims=True) + 1e-6)
    tgt_valid = (jnp.sum(jnp.square(tgt_axis), axis=-1) > 0.25).astype(jnp.float32)
    cos_sq = jnp.square(jnp.sum(pred_axis * tgt_axis, axis=-1))
    axis_loss = jnp.sum((1.0 - cos_sq) * tgt_valid) / jnp.maximum(jnp.sum(tgt_valid), 1.0)

    pred_contact_logits = aux_logits[:, 6:contact_end]
    tgt_contact = aux_targets[:, 6:contact_end]
    contact_loss = optax.sigmoid_binary_cross_entropy(pred_contact_logits, tgt_contact).mean()
    contact_acc = ((pred_contact_logits > 0.0) == (tgt_contact > 0.5)).astype(jnp.float32).mean()

    pred_in_hand = jax.nn.sigmoid(aux_logits[:, contact_end : contact_end + 1])
    tgt_in_hand = aux_targets[:, contact_end : contact_end + 1]
    in_hand_loss = jnp.square(pred_in_hand - tgt_in_hand).mean()

    aux_loss = 0.25 * (pos_loss + axis_loss + contact_loss + in_hand_loss)
    return aux_loss, contact_acc


class FitStats(NamedTuple):
    loss: float
    fit_rmse: float
    aux_loss: float
    contact_acc: float


class StudentTrainer:
    """FlashSAC residual actor fitted to DAgger labels + optional training-only 23D Feel-to-Grasp aux head."""

    def __init__(
        self,
        *,
        obs_dim: int,
        history: blind.BlindHistorySpec | int = blind.BLIND_DEFAULT_HISTORY_LEN,
        hidden: tuple[int, ...],
        capacity: tuple[int, int],
        batch_size: int,
        total_updates: int,
        critic_obs_dim: int = CRITIC_OBS_DIM,
        learning_rate: float = 3e-4,
        weight_decay: float = 1e-4,
        loss: str = "mse",
        aux_loss_weight: float = 0.2,
        seed: int = 0,
        device: jax.Device | None = None,
    ):
        """``capacity`` is ``(steps, environments)`` over all iterations."""
        if batch_size < 2:
            raise ValueError("The batch normalization of FlashSAC needs a batch of at least 2")
        if aux_loss_weight < 0.0 or not math.isfinite(aux_loss_weight):
            raise ValueError(f"aux_loss_weight must be finite and >= 0, got {aux_loss_weight}")
        self.device = device or jax.devices()[0]
        self.network = FlashSACNetworkConfig(blocks=tuple(int(h) for h in hidden), activation="relu")
        self.batch_size = batch_size
        self.history_spec = blind.BlindHistorySpec(history_len=history) if isinstance(history, int) else history
        self.history = self.history_spec.history_len
        self.obs_dim, self.critic_obs_dim, self.filled, self.updates = obs_dim, critic_obs_dim, 0, 0
        self.aux_loss_weight = float(aux_loss_weight)
        steps, envs = capacity
        extras = obs_dim - self.history_spec.flat_dim
        if extras < 0:
            raise ValueError(f"obs_dim={obs_dim} is smaller than history flat_dim={self.history_spec.flat_dim}")
        with jax.default_device(self.device):
            key, aux_key, self._key = jax.random.split(jax.random.key(seed), 3)
            builder = make_flashsac_model_builder(
                actor_blocks=self.network.blocks, critic_blocks=self.network.blocks, activation=self.network.activation
            )
            shapes = {OBS_KEY: (obs_dim,), CRITIC_KEY: (critic_obs_dim,)}
            self._actor, _, variables, self.critic = builder(shapes, (hand.NUM_ACTIVE,), None)(key)
            self._encoder = Encoder(self.network)
            # Initialize FlashSAC's std bias near sigma~0.08 so RL fine-tuning starts with calm exploration.
            init_std_bias = jnp.full((hand.NUM_ACTIVE,), math.atanh((math.log(0.08) + 4.0) / 6.0), dtype=jnp.float32)
            variables = dict(variables)
            variables["params"] = {
                **variables["params"],
                "act": {
                    **variables["params"]["act"],
                    "std": {**variables["params"]["act"]["std"], "bias": init_std_bias},
                },
            }
            # Lightweight training-only linear head on top of ``post_norm`` penultimate hidden feature ``h``.
            # Kept strictly outside ``params`` so exported FlashSAC checkpoints NEVER contain aux weights.
            feat_dim = self.network.blocks[-1]
            aux_params = {
                "kernel": jax.nn.initializers.orthogonal()(aux_key, (feat_dim, AUX_DIM), jnp.float32),
                "bias": jnp.zeros((AUX_DIM,), dtype=jnp.float32),
            }
            schedule = optax.cosine_decay_schedule(learning_rate, max(total_updates, 1), alpha=0.05)
            self._optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=weight_decay))
            opt_state = self._optimizer.init((variables["params"], aux_params))
            self._state = variables["params"], aux_params, variables["batch_stats"], opt_state
            self._data = Chunk(
                frames=jnp.zeros((steps, envs, FRAME_DIM)),
                extras=jnp.zeros((steps, envs, extras)),
                starts=jnp.zeros((steps, envs), jnp.int32),
                labels=jnp.zeros((steps, envs, hand.NUM_ACTIVE)),
                aux_targets=jnp.zeros((steps, envs, AUX_DIM)),
            )
            self._tap_offsets = _tap_offsets_for(self.history_spec)
        self._loss = {"mse": lambda error: jnp.square(error), "huber": lambda error: 2 * optax.huber_loss(error, delta=0.1)}[loss]
        self._append = jax.jit(
            lambda data, chunk, at: jax.tree.map(lambda x, new: jax.lax.dynamic_update_slice_in_dim(x, new.astype(x.dtype), at, 0), data, chunk),
            donate_argnums=0,
        )
        self._run = jax.jit(self._updates, static_argnames="count", donate_argnums=0)
        self._predict = jax.jit(self._sampled_metrics)

    @property
    def variables(self) -> dict[str, Any]:
        """Host copy of the exact standard FlashSAC ``policy_params`` (strictly excludes aux head weights)."""
        params, _aux_params, stats, _opt = self._state
        return jax.device_get({"params": params, "batch_stats": stats})

    def append(self, chunk: Chunk) -> None:
        chunk = chunk._replace(starts=chunk.starts.astype(np.int32))
        self._data = self._append(self._data, jax.device_put(chunk, self.device), self.filled)
        self.filled += len(chunk.frames)

    def _batch(
        self, data: Chunk, filled: jax.Array, key: jax.Array, rms, size: int
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        step_key, env_key = jax.random.split(key)
        steps = jax.random.randint(step_key, (size,), 0, filled)
        envs = jax.random.randint(env_key, (size,), 0, data.frames.shape[1])
        slots = jnp.maximum(steps[:, None] + self._tap_offsets[None, :], data.starts[steps, envs][:, None])
        frames = data.frames[slots, envs[:, None]]
        obs = jnp.concatenate((frames.reshape(size, -1), data.extras[steps, envs]), axis=1)
        if rms is not None:
            mean, var = rms
            obs = jnp.clip((obs - mean) / jnp.sqrt(var + OBS_EPSILON), -OBS_CLIP, OBS_CLIP)
        return obs, data.labels[steps, envs], data.aux_targets[steps, envs]

    def _forward_trunk(
        self, params: Mapping[str, Any], stats: Mapping[str, Any], obs: jax.Array, training: bool
    ) -> tuple[jax.Array, jax.Array, jax.Array, Mapping[str, Any]]:
        """Run the exact FlashSAC residual trunk and return ``(mean, log_std, post_norm_h, new_stats)``."""
        act_p = params["act"]
        h, new_enc = self._encoder.apply(
            {"params": act_p["Encoder_0"], "batch_stats": stats["act"]["Encoder_0"]},
            obs,
            training,
            mutable=["batch_stats"],
        )
        mean = h @ act_p["mean"]["kernel"] + act_p["mean"]["bias"]
        raw_log_std = h @ act_p["std"]["kernel"] + act_p["std"]["bias"]
        log_std = -10.0 + 6.0 * (1.0 + jnp.tanh(raw_log_std))
        new_stats = {**stats, "act": {**stats["act"], "Encoder_0": new_enc["batch_stats"]}}
        return mean, log_std, h, new_stats

    def _updates(self, state, data: Chunk, filled: jax.Array, key: jax.Array, rms, count: int):
        use_aux = self.aux_loss_weight > 0.0
        aux_weight = self.aux_loss_weight

        def loss_fn(both_params, stats, obs, labels, aux_targets):
            params, aux_params = both_params
            mean, log_std, h, new_stats = self._forward_trunk(params, stats, obs, True)
            action_loss = self._loss(jnp.tanh(mean) - labels).mean()
            # Calibrate stochastic std head near sigma~0.08 so RL fine-tuning starts with calm exploration.
            std_loss = jnp.square(log_std - math.log(0.08)).mean()
            total_loss = action_loss + 0.05 * std_loss
            if use_aux:
                aux_logits = h @ aux_params["kernel"] + aux_params["bias"]
                aux_loss, _ = _compute_aux_loss_and_acc(aux_logits, aux_targets)
                total_loss = total_loss + aux_weight * aux_loss
            return total_loss, new_stats

        def update(state, key):
            params, aux_params, stats, optimizer = state
            obs, labels, aux_targets = self._batch(data, filled, key, rms, self.batch_size)
            (loss, stats), (p_grads, aux_grads) = jax.value_and_grad(loss_fn, has_aux=True)(
                (params, aux_params), stats, obs, labels, aux_targets
            )
            (p_updates, aux_updates), optimizer = self._optimizer.update(
                (p_grads, aux_grads), optimizer, (params, aux_params)
            )
            # FlashSAC keeps actor kernels at unit norm after every step (aux head stays unconstrained).
            new_params = project_unit_norm_params(optax.apply_updates(params, p_updates))
            new_aux = optax.apply_updates(aux_params, aux_updates) if use_aux else aux_params
            return (new_params, new_aux, stats, optimizer), loss

        state, losses = jax.lax.scan(update, state, jax.random.split(key, count))
        return state, losses.mean()

    def _sampled_metrics(self, state, data: Chunk, filled: jax.Array, key: jax.Array, rms) -> tuple[jax.Array, jax.Array, jax.Array]:
        params, aux_params, stats, _ = state
        obs, labels, aux_targets = self._batch(data, filled, key, rms, 4096)
        mean, _, h, _ = self._forward_trunk(params, stats, obs, False)
        fit_rmse = jnp.sqrt(jnp.square(jnp.tanh(mean) - labels).mean())
        if self.aux_loss_weight > 0.0:
            aux_logits = h @ aux_params["kernel"] + aux_params["bias"]
            aux_loss, contact_acc = _compute_aux_loss_and_acc(aux_logits, aux_targets)
        else:
            aux_loss = jnp.asarray(0.0, dtype=jnp.float32)
            contact_acc = jnp.asarray(0.0, dtype=jnp.float32)
        return fit_rmse, aux_loss, contact_acc

    def fit(self, epochs: int, rms_state: Mapping[str, Any] | None) -> FitStats:
        """Fit for ``epochs`` passes and return ``FitStats(loss, fit_rmse, aux_loss, contact_acc)``."""
        updates = updates_per_iteration(self.filled * self._data.frames.shape[1], epochs, self.batch_size)
        size, loss = min(updates, UPDATES_PER_CALL), None
        rms = None if rms_state is None else jax.device_put((rms_state["mean"][OBS_KEY], rms_state["var"][OBS_KEY]), self.device)
        for _ in range(updates // size if size else 0):
            self._key, key = jax.random.split(self._key)
            self._state, loss = self._run(self._state, self._data, self.filled, key, rms, count=size)
            self.updates += size
        self._key, key = jax.random.split(self._key)
        fit_rmse, aux_loss, contact_acc = self._predict(self._state, self._data, self.filled, key, rms)
        return FitStats(
            loss=float("nan") if loss is None else float(loss),
            fit_rmse=float(fit_rmse),
            aux_loss=float(aux_loss),
            contact_acc=float(contact_acc),
        )


# --- Checkpoints ----------------------------------------------------------------------------------
def write_json(path: Path, content: Mapping[str, Any]) -> None:
    """Write it whole or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial_file = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    partial_file.write_text(json.dumps(content, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    os.replace(partial_file, path)


def checkpoint_state(trainer: StudentTrainer, rms_state: Mapping[str, Any] | None) -> CheckpointState:
    """Exact FlashSAC ``CheckpointState`` containing ONLY standard actor/critic weights (zero aux weights)."""
    policy, critic = trainer.variables, jax.device_get(trainer.critic)
    schedule = make_checkpoint_scaffold(
        use_checkpointing=False, checkpoint_start_fraction=0.15, max_eps_before_checkpointing=10,
        initial_checkpoint_window=1, ckpt_baseline_mode="quantile", ckpt_baseline_q=None, snapshot=lambda: None,
    )  # fmt: skip
    return CheckpointState(
        params=FlashSACCheckpointParams(policy, critic, critic, np.asarray(math.log(0.01), np.float32)),
        train_steps_count=np.asarray(trainer.updates, np.int64),
        ckpt_residual=np.asarray(0.0, np.float32),
        controller_state=schedule.to_state(),
        obs_rms_state=None if rms_state is None else dict(rms_state),
    )


def _is_palm_normal_run(args: argparse.Namespace) -> bool:
    if args.clips in PALM_SELECTIONS or args.hub_chains_dir is not None:
        return True
    if args.clip_dir is None or args.clips == MULTI_AXIS:
        return False
    # A generated chain directory can also be the entire training set.
    index = args.clip_dir / "index.json"
    if not index.is_file():
        return False
    rows = json.loads(index.read_text(encoding="utf-8"))["clips"]
    return bool(rows) and all(row.get("kind") == "cradle_chain" for row in rows)


def _student_task(args: argparse.Namespace) -> str:
    return "BlindCradleHub" if args.palm_normal else "Blind"


def run_metadata(
    args: argparse.Namespace,
    trainer: StudentTrainer,
    distillation: Mapping[str, Any],
) -> dict[str, Any]:
    """The parts of jax-baseline's ``run.json`` that tools read, and a ``distillation`` section."""
    backend = {"mjlab": "Mjlab", "gym": "Gym"}[args.backend]
    env_id = f"AllexPenSpin-{_student_task(args)}-{backend}-v0"
    environment = {
        "env_id": env_id,
        "env_type": "mjlab" if args.backend == "mjlab" else "gymnasium",
        "observation_space": {OBS_KEY: [trainer.obs_dim], CRITIC_KEY: [trainer.critic_obs_dim]},
        "action_size": [hand.NUM_ACTIVE],
        "action_type": "continuous",
        "worker_num": args.num_envs,
    }
    model = trainer.network.to_model_dict()
    arguments = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}
    return {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "command": sys.argv,
        "working_directory": str(Path.cwd()),
        "arguments": {
            **arguments,
            "algo": "FlashSAC",
            "env": environment["env_id"],
            "env_backend": args.backend,
            "env_share_actor_obs": False,
            "env_observation_key": None,
            "obs_rms_norm": bool(getattr(args, "obs_rms_norm", True)),
        },
        "models": {"actor_model": model, "critic_model": model},
        "environments": {"training": [environment], "evaluation": None},
        "distillation": dict(distillation),
    }


def save_student(directory: Path, state: CheckpointState, metadata: Mapping[str, Any]) -> None:
    write_json(directory / "run.json", metadata)
    FileCheckpointStore().save(str(directory / "params"), state)


# --- Standalone evaluation ------------------------------------------------------------------------
@dataclass(frozen=True)
class StandaloneResult:
    start: str
    steps: int
    horizon: int
    net_rev: float  # Signed, about the commanded axis.
    path_rev: float  # Length of the path of the pen axis, whatever its direction.
    mean_torque_norm: float
    end: str
    return_frac: float = 0.0  # v7.2 episode return fraction of max.
    mean_axis_norm: float | None = None  # ||mean(pen_axis_palm)|| anti-hack check (low ~0.1 for 360° planar spin, high ~0.7+ for conical wobble/still).


MULTI_AXIS_EVAL_COMMANDS: Final[tuple[tuple[str, tuple[float, float, float]], ...]] = (
    ("CCW", (2.5, 0.0, 0.0)),
    ("CW", (-2.5, 0.0, 0.0)),
    ("TiltA", (2.35, -0.60, -0.60)),
    ("TiltB", (2.35, 0.60, -0.60)),
    ("Hold", (0.0, 0.0, 0.0)),
)
MULTI_AXIS_PIVOT_PHASES: Final[tuple[tuple[float, float, float], ...]] = (
    (2.5, 0.0, 0.0),
    (2.35, -0.60, -0.60),
    (0.0, 0.0, 0.0),
    (2.35, 0.60, -0.60),
    (-2.5, 0.0, 0.0),
)
PALM_NORMAL_EVAL_COMMANDS: Final = tuple(pair for pair in MULTI_AXIS_EVAL_COMMANDS if pair[0] in ("CCW", "CW", "Hold"))
PALM_NORMAL_PIVOT_PHASES: Final = ((2.5, 0.0, 0.0), (-2.5, 0.0, 0.0), (2.5, 0.0, 0.0))


def score(results: Sequence[StandaloneResult]) -> float:
    """Mean net revolutions, each weighted by the part of the horizon survived unless it is negative.

    Survival alone earns nothing: a hand that holds still keeps the pen for 500 steps from most starts.
    """
    return float(np.mean([min(result.net_rev, result.net_rev * result.steps / result.horizon) for result in results]))


def multi_axis_score(results: Sequence[StandaloneResult]) -> float:
    """Anti-hack multi-axis ``NET rev * survival`` score across ``CCW, CW, TiltA, TiltB, Hold, Pivot``.

    - Combines spin/pivot modes with a concave power-1/2 mean so a 1-axis (e.g. CCW-only) policy cannot outscore
      a genuine multi-axis 3D spinning + pivoting student, while preserving ``NET rev * survival`` units.
    - Attenuates positive ``net_rev`` when ``||mean(pen_axis)||`` exceeds the physical planar rotation bound
      ``min(1, 1/(pi * net_rev)) + margin``, defeating conical-whip reward hacks without penalizing genuine
      360-deg planar spins or short eval horizons.
    - Rewards clean ``Hold`` (high survival, low ``path_rev``) only in proportion to active spinning, so a
      still hand always scores ``0.0``.
    """
    if not results:
        return 0.0
    spin_scores: list[float] = []
    hold_qualities: list[float] = []
    for result in results:
        survival = result.steps / max(result.horizon, 1)
        if result.start == "Hold":
            hold_qualities.append(survival * math.exp(-2.0 * max(result.path_rev, 0.0)))
            continue
        weighted_rev = min(result.net_rev, result.net_rev * survival)
        if weighted_rev > 0.0 and result.mean_axis_norm is not None:
            margin = 0.40 if result.start == "Pivot" else 0.25
            planar_bound = min(1.0, 1.0 / (math.pi * max(result.net_rev, 1e-6))) + margin
            excess = max(0.0, result.mean_axis_norm - planar_bound)
            weighted_rev *= max(0.1, 1.0 - excess / 0.40)
        spin_scores.append(weighted_rev)
    if not spin_scores:
        return 0.0
    pos_part = (sum(math.sqrt(max(s, 0.0)) for s in spin_scores) / len(spin_scores)) ** 2
    neg_part = sum(min(s, 0.0) for s in spin_scores) / len(spin_scores)
    hold_bonus = (0.20 * (sum(hold_qualities) / len(hold_qualities)) * min(1.0, pos_part)) if hold_qualities else 0.0
    return float(pos_part + neg_part + hold_bonus)


def evaluate_multi_axis_student(
    policy: Callable[[Any], np.ndarray],
    *,
    steps: int = 400,
    history: int = blind.BLIND_DEFAULT_HISTORY_LEN,
    seed: int = 0,
    palm_normal: bool = False,
) -> list[StandaloneResult]:
    """Evaluate fixed commands and a live pivot, using the cradle gate for palm-normal reversals."""
    commands = PALM_NORMAL_EVAL_COMMANDS if palm_normal else MULTI_AXIS_EVAL_COMMANDS
    phases = PALM_NORMAL_PIVOT_PHASES if palm_normal else MULTI_AXIS_PIVOT_PHASES
    cmd_spec = blind.PALM_CRADLE_HUB_CMD if palm_normal else blind.TILTED_3D_SPIN_CMD
    dt = blind.DEFAULT_BLIND_TASK.timing.control_dt
    timing = replace(blind.DEFAULT_BLIND_TASK.timing, episode_length_s=float(steps) * dt)
    task_spec = replace(blind.DEFAULT_BLIND_TASK, timing=timing)
    options = ReactiveOptions(
        history_len=history,
        cmd_spec=replace(cmd_spec, resample_interval_steps=None),
        dr_spec=NOMINAL_DR,
        enable_vanish_reappear=False,
        fixed_omega_cmd=None,
        obs_noise=False,
        pos_jitter_m=0.0,
        yaw_jitter_rad=0.0,
        init_grasp_pool=False,
        task_spec=task_spec,
    )
    env = AllexReactiveGymEnv(**vars(options))
    results: list[StandaloneResult] = []
    speed_eps = env.task_spec.reward.cmd_speed_eps_rad_s
    try:
        for idx, (label, cmd) in enumerate(commands):
            env.fixed_omega_cmd = cmd
            obs, info = env.reset(seed=seed + idx)
            spin = torque = cum_reward = 0.0
            axis_sum = np.zeros(3, dtype=np.float64)
            axis_count = 0
            count, done = 0, False
            is_spinning = math.hypot(*cmd) > speed_eps
            while not done and count < steps:
                obs, reward, terminated, truncated, info = env.step(policy(obs))
                done, count = terminated or truncated, count + 1
                cum_reward += float(reward)
                if is_spinning:
                    spin += dt * float(info["spin_rate_along_cmd"])
                st = env._episode.state
                torque += float(np.abs(st.actuator_torque[0] / hand.EFFORT_LIMIT).mean())
                axis_vec = st.pen_axis_palm[0]
                if np.isfinite(axis_vec).all():
                    axis_sum += axis_vec
                    axis_count += 1
            end = next((name for name, flag in env.conditions.items() if flag), "horizon")
            ret_frac = cum_reward / max(env.max_possible_return, 1e-8)
            mean_axis = float(np.linalg.norm(axis_sum / axis_count)) if axis_count > 0 else 1.0
            results.append(
                StandaloneResult(
                    label, count, steps, spin / math.tau, info["pen_spin_rad"] / math.tau,
                    torque / max(count, 1), end, ret_frac, mean_axis,
                )
            )

        # Change commands within one episode so the hand must retain the pen through each pivot.
        env.fixed_omega_cmd = phases[0]
        obs, info = env.reset(seed=seed + len(commands))
        spin = torque = cum_reward = 0.0
        axis_sum = np.zeros(3, dtype=np.float64)
        axis_count = 0
        count, done = 0, False
        phase_len = max(1, math.ceil(steps / len(phases)))
        current_phase = 0
        while not done and count < steps:
            phase_idx = min(count // phase_len, len(phases) - 1)
            if phase_idx != current_phase:
                current_phase = phase_idx
                if palm_normal:
                    env.request_omega_cmd(phases[phase_idx], via_cradle=True)
                else:
                    env.set_omega_cmd(phases[phase_idx], lock=True)
                obs = env._observe()
            cmd_active = env.omega_cmd_palm
            obs, reward, terminated, truncated, info = env.step(policy(obs))
            done, count = terminated or truncated, count + 1
            cum_reward += float(reward)
            if float(np.linalg.norm(cmd_active)) > speed_eps:
                spin += dt * float(info["spin_rate_along_cmd"])
            st = env._episode.state
            torque += float(np.abs(st.actuator_torque[0] / hand.EFFORT_LIMIT).mean())
            axis_vec = st.pen_axis_palm[0]
            if np.isfinite(axis_vec).all():
                axis_sum += axis_vec
                axis_count += 1
        end = next((name for name, flag in env.conditions.items() if flag), "horizon")
        ret_frac = cum_reward / max(env.max_possible_return, 1e-8)
        mean_axis = float(np.linalg.norm(axis_sum / axis_count)) if axis_count > 0 else 1.0
        results.append(
            StandaloneResult(
                "Pivot", count, steps, spin / math.tau, info["pen_spin_rad"] / math.tau,
                torque / max(count, 1), end, ret_frac, mean_axis,
            )
        )
    finally:
        env.close()
    return results


def evaluate_standalone(
    policy: Callable[[Any], np.ndarray],
    *,
    steps: int = 500,
    clips: Sequence[str] = ("clip_001",),
    omega_cmd: Sequence[float] | None = None,
    history: int = blind.BLIND_DEFAULT_HISTORY_LEN,
    clip_dir: Path | str | None = None,
) -> list[StandaloneResult]:
    """Run ``policy`` alone in CPU MuJoCo from the ready grasp and from the first pose of each clip."""
    import gymnasium as gym

    register_all("gymnasium")
    env = gym.make("AllexPenSpin-Blind-Gym-Play-v0", disable_env_checker=True, history_len=history).unwrapped
    inverse, ready, results = ActionInverse(env.task_spec.action), env.grasps, []
    default_cmd = tuple(float(x) for x in omega_cmd) if omega_cmd is not None else env.fixed_omega_cmd
    try:
        for start in ("ready", *clips):
            env.grasps = ready
            env.fixed_omega_cmd = default_cmd
            if start != "ready":
                clip_lib = load_clips([start], clip_dir=clip_dir)
                first = {name: array[:1].astype(np.float64) for name, array in clip_lib.arrays.items()}
                joints = np.clip(first["joint_pos"], hand.JOINT_LOWER, hand.JOINT_UPPER)
                hold = inverse.hold(torch.as_tensor(joints, dtype=torch.float32)).double().numpy()
                env.grasps = StartGrasps(joints, hand.expand_joints(joints), first["pen_pos_palm"], first["pen_quat_palm"], hold)
                if omega_cmd is None:
                    env.fixed_omega_cmd = tuple(float(x) for x in clip_3d_commands(clip_lib, blind.TILTED_3D_SPIN_CMD)[0])
            obs, info = env.reset(seed=0)
            spin = torque = 0.0
            count, done = 0, False
            while not done and count < steps:
                obs, _, terminated, truncated, info = env.step(policy(obs))
                done, count = terminated or truncated, count + 1
                spin += env.task_spec.timing.control_dt * info["spin_rate_along_cmd"]
                torque += float(np.abs(env._episode.state.actuator_torque[0] / hand.EFFORT_LIMIT).mean())
            end = next((name for name, value in env.conditions.items() if value), "horizon")
            results.append(StandaloneResult(start, count, steps, spin / math.tau, info["pen_spin_rad"] / math.tau, torque / max(count, 1), end))
    finally:
        env.close()
    return results


# --- Command line ---------------------------------------------------------------------------------
def _numbers(convert: Callable[[str], Any]) -> Callable[[str], tuple]:
    return lambda text: tuple(convert(part) for part in text.split(",") if part)


def _parse_clips_arg(text: str) -> str | tuple[str, ...]:
    return text if text in tuple(CURATED_CLIPS) else _numbers(str)(text)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument
    add("--teacher", type=Path, required=True, help=f"Run directory of a Mimic ({MIMIC_OBS_DIM}D) FlashSAC checkpoint")
    add("--out", type=Path, required=True, help="Run directory of the student")
    add("--dr", choices=("none",), default="none", help=argparse.SUPPRESS)  # Older nominal commands.
    add("--overwrite", action="store_true", help="Replace the checkpoint in --out")
    add("--affine-label", choices=("exact", "direct"), default="exact", help="Invert the action filter, or only the affine map")
    add("--obs-rms-norm", action=argparse.BooleanOptionalAction, default=True,
        help="Normalize student observations with running mean/var (use --no-obs-rms-norm to rely on FlashSAC input_norm)")  # fmt: skip
    add("--backend", choices=("mjlab", "gym"), default="mjlab")
    add("--device", default="cuda:0", help="'cpu' or 'cuda:<index>', for the simulator and the learner")
    add("--num-envs", type=int, default=256)
    add("--dagger-iters", type=int, default=20)
    add("--rollout-steps", type=int, default=400, help="Steps per environment and iteration")
    add("--betas", type=_numbers(float), default=(1.0, 0.5, 0.2, 0.0), help="Share of teacher actions per iteration, the last value repeats")
    add("--train-epochs", type=int, default=4, help="Passes over all data so far, per iteration")
    add("--batch-size", type=int, default=2048)
    add("--learning-rate", type=float, default=3e-4)
    add("--weight-decay", type=float, default=1e-4)
    add("--loss", choices=("mse", "huber"), default="mse")
    add("--aux-loss-weight", type=float, default=0.2,
        help=f"Weight of training-only {AUX_DIM}D Feel-to-Grasp auxiliary privileged head (0.0 disables)")  # fmt: skip
    add("--save-rlpd-dataset", type=Path, default=None,
        help="Optional output .npz path for Bellman-consistent RLPD transitions (actor_obs, critic_obs, a_executed, v7.2 rewards)")  # fmt: skip
    add("--rlpd-max-transitions", type=int, default=500_000,
        help="Max balanced transitions saved to --save-rlpd-dataset across beta strata (default: 500000)")  # fmt: skip
    add("--rlpd-min-iter", type=int, default=0,
        help="First DAgger iteration (0-indexed) whose transitions are recorded to --save-rlpd-dataset (default: 0)")  # fmt: skip
    add("--hidden", type=_numbers(int), default=(256, 256), help="Width of each residual block")
    add("--history", type=int, default=blind.BLIND_DEFAULT_HISTORY_LEN,
        help=f"History buffer length of the blind student (default: {blind.BLIND_DEFAULT_HISTORY_LEN} = 12 dilated taps -> {blind.BLIND_ACTOR_DEFAULT_OBS_DIM}D)")  # fmt: skip
    add("--clip-dir", type=Path, default=None, help="Directory of motion clips (default: data/allex_pen_spin)")
    add("--clips", type=_parse_clips_arg, default=None,
        help="Names, indices, 'multi_axis', 'palm_normal' or 'palm_synth'. All by default")  # fmt: skip
    add("--start-states", type=Path, default=None,
        help="Recorded start states of the clips. By default, those that go with a curated set")  # fmt: skip
    add("--hub-chains-dir", type=Path, default=None, help="Append stitched chains with per-frame omega_cmd_palm commands")
    add("--exclude-clips", type=_numbers(str), default=())
    add("--omega-cmd", type=lambda text: "clip" if text == "clip" else _numbers(float)(text), default=None,
        help="Fallback for clips without frame commands, in rad/s. 'clip' uses the clip's measured spin")  # fmt: skip
    add("--omega-jitter", type=float, default=0.5, help="Half-width in rad/s (speed only for palm-normal or cone jitter)")
    add("--cmd-axis-jitter-deg", type=float, default=None,
        help="Max 3D cone axis jitter (deg) around each clip's spin axis (default: 8.0 for multi-axis, 0.0 otherwise)")  # fmt: skip
    add("--hold-fraction", type=float, default=0.10, help="Share of dedicated hold workers with omega_cmd=(0,0,0)")
    add("--eval-standalone", action=argparse.BooleanOptionalAction, default=True, help="Test the student alone and keep the best one")
    add("--eval-every", type=int, default=1, help="Iterations between two evaluations. The last iteration always has one")
    add("--eval-steps", type=int, default=500)
    add("--eval-clips", type=_numbers(str), default=("clip_001",),
        help="Clips whose first pose starts an episode, besides the ready grasp, or 'all'")  # fmt: skip
    add("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.clips in tuple(CURATED_CLIPS) and args.clip_dir is None:
        args.clip_dir = DEFAULT_AUGMENTED_DIR
    args.palm_normal = _is_palm_normal_run(args)
    multi_axis = args.clip_dir is not None or args.hub_chains_dir is not None
    if args.omega_cmd is None:
        args.omega_cmd = "clip" if multi_axis else (2.5, 0.0, 0.0)
    if args.cmd_axis_jitter_deg is None:
        args.cmd_axis_jitter_deg = 8.0 if multi_axis and not args.palm_normal else 0.0
    if args.betas and args.betas[0] != 1.0:
        parser.error("The first of --betas must be 1, because there is no student yet")
    if not args.betas or not all(0 <= beta <= 1 for beta in args.betas):
        parser.error("--betas must lie in [0, 1]")
    if not 0.0 <= args.cmd_axis_jitter_deg <= 90.0:
        parser.error("--cmd-axis-jitter-deg must lie in [0, 90]")
    if not 0.0 <= args.hold_fraction < 1.0:
        parser.error("--hold-fraction must lie in [0, 1)")
    if not math.isfinite(args.aux_loss_weight) or args.aux_loss_weight < 0.0:
        parser.error("--aux-loss-weight must be finite and >= 0")
    if args.rlpd_max_transitions < 1 or args.rlpd_min_iter < 0:
        parser.error("--rlpd-max-transitions must be >= 1 and --rlpd-min-iter must be >= 0")
    if args.eval_clips == ("all",):
        curated = CURATED_CLIPS.get(args.clips) if isinstance(args.clips, str) else None
        args.eval_clips = curated or load_library(None, clip_dir=args.clip_dir).names
    if args.omega_cmd != "clip" and len(args.omega_cmd) != 3:
        parser.error("--omega-cmd needs three numbers or 'clip'")
    if min(args.num_envs, args.dagger_iters, args.rollout_steps, args.train_epochs, args.eval_every, args.eval_steps, args.history) < 1:
        parser.error("Counts must be positive")
    if (args.out / "params").exists() and not args.overwrite:
        parser.error(f"{args.out / 'params'} exists. Choose another --out or pass --overwrite")
    return args


def train(args: argparse.Namespace) -> dict[str, Any]:
    configure_device(args.device)
    torch.manual_seed(args.seed)
    multi_axis = args.clip_dir is not None or args.hub_chains_dir is not None
    actor = TorchActor.load(args.teacher, args.device)
    if actor.obs_dim != MIMIC_OBS_DIM:
        raise ValueError(f"--teacher observes {actor.obs_dim} numbers, expected Mimic teacher width {MIMIC_OBS_DIM}")

    rlpd_buffer: RLPDDatasetBuffer | None = None
    options = student_options(args.history, palm_normal=args.palm_normal)
    library, starts, commands = load_training_motion(args, options.cmd_spec)
    if args.backend == "mjlab":
        simulator = make_mjlab_simulator(options, args.num_envs, args.seed, args.device)
    elif args.device == "cpu":
        simulator = GymSimulator(options, args.num_envs, args.seed)
    else:
        raise ValueError("--backend gym needs --device cpu")
    spins = mean_spin(library)
    spec = options.resolve()
    history_spec = spec.history
    hold_workers = min(args.num_envs - 1, max(1, round(args.hold_fraction * args.num_envs))) if (args.hold_fraction > 0 and args.num_envs > 1) else 0
    collector = Collector(
        simulator, library, Teacher(actor, args.num_envs, args.device),
        ActionInverse(spec.action, args.device, direct=args.affine_label == "direct"),
        commands=commands, command_jitter=args.omega_jitter, cmd_axis_jitter_deg=args.cmd_axis_jitter_deg,
        cmd_spec=spec.command,
        hold_workers=hold_workers, hold_options=options,
        history_spec=history_spec, starts=starts, device=args.device,
    )  # fmt: skip
    actor_obs_dim, critic_obs_dim = options.actor_obs_dim, CRITIC_OBS_DIM
    eff_aux_weight = float(args.aux_loss_weight)
    eval_command = spins.mean(axis=0) if (args.omega_cmd == "clip" and not multi_axis) else None
    header = (
        f"Student {_student_task(args)} ({actor_obs_dim} -> {hand.NUM_ACTIVE}, H={history_spec.history_len}/{history_spec.num_taps}taps), "
        f"aux={eff_aux_weight:.2f}, hold_workers={hold_workers}, "
        f"axis_jitter={args.cmd_axis_jitter_deg:.1f}deg, {library.num_clips} clips whose pens spin at "
        f"{spins[:, 0].min():.2f} to {spins[:, 0].max():.2f} rad/s"
    )
    if args.save_rlpd_dataset is not None:
        rlpd_buffer = RLPDDatasetBuffer(
            num_envs=args.num_envs,
            actor_dim=actor_obs_dim,
            critic_dim=critic_obs_dim,
            max_transitions=args.rlpd_max_transitions,
        )

    statistics = ObsStatistics(actor_obs_dim, args.device)
    samples = args.rollout_steps * args.num_envs
    plan = [updates_per_iteration(samples * (i + 1), args.train_epochs, args.batch_size) for i in range(args.dagger_iters)]
    trainer = StudentTrainer(
        obs_dim=actor_obs_dim,
        history=history_spec,
        hidden=args.hidden,
        batch_size=args.batch_size,
        total_updates=sum(plan),
        critic_obs_dim=critic_obs_dim,
        capacity=(args.dagger_iters * args.rollout_steps, args.num_envs),
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        loss=args.loss,
        aux_loss_weight=eff_aux_weight,
        seed=args.seed,
        device=jax_device(args.device),
    )
    row_floats = FRAME_DIM + (actor_obs_dim - history_spec.flat_dim) + hand.NUM_ACTIVE + AUX_DIM + 1
    size = 4 * samples * args.dagger_iters * row_floats / 2**30
    print(
        f"{header}\n"
        f"Plan: {args.dagger_iters} iterations of {samples:,} labels ({size:.2f} GiB in total), {sum(plan):,} gradient steps",
        flush=True,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    student: TorchActor | None = None
    best, history_log, begin = -math.inf, [], time.monotonic()
    for iteration in range(args.dagger_iters):
        tick = time.monotonic()
        beta = args.betas[min(iteration, len(args.betas) - 1)]
        active_rlpd = rlpd_buffer if (rlpd_buffer is not None and iteration >= args.rlpd_min_iter) else None
        chunk, stats = collector.collect(args.rollout_steps, beta, student, statistics, rlpd_buffer=active_rlpd)
        rolled = time.monotonic()
        trainer.append(chunk)
        rms_state = statistics.to_state() if args.obs_rms_norm else None
        fit = trainer.fit(args.train_epochs, rms_state)
        if not math.isfinite(fit.loss):
            raise FloatingPointError(f"The loss of iteration {iteration} is {fit.loss}")
        student = TorchActor(trainer.variables, trainer.network.activation, rms_state, args.device)
        trained = time.monotonic()
        last = iteration == args.dagger_iters - 1
        record: dict[str, Any] = {
            "iteration": iteration,
            "labels": samples * (iteration + 1),
            "updates": trainer.updates,
            "loss": fit.loss,
            "fit_rmse": fit.fit_rmse,
            "aux_loss": fit.aux_loss,
            "contact_acc": fit.contact_acc,
            **asdict(stats),
        }
        state = checkpoint_state(trainer, rms_state)
        evaluated = args.eval_standalone and (last or (iteration + 1) % args.eval_every == 0)
        results: list[StandaloneResult] = []
        if evaluated:
            # Evaluate the files, not the arrays in memory. This is what gets deployed.
            save_student(args.out / "last", state, run_metadata(args, trainer, record))
            policy = load_flashsac_policy(args.out / "last")
            if multi_axis:
                results = evaluate_multi_axis_student(
                    policy, steps=args.eval_steps, history=args.history, palm_normal=args.palm_normal
                )
                eval_score = multi_axis_score(results)
            else:
                results = evaluate_standalone(
                    policy, steps=args.eval_steps, clips=args.eval_clips,
                    omega_cmd=eval_command, history=args.history, clip_dir=args.clip_dir,
                )  # fmt: skip
                eval_score = score(results)
            record |= {"score": eval_score, "standalone": [asdict(result) for result in results]}
        if improved := (record["score"] > best if evaluated else not args.eval_standalone):
            best = record.get("score", best)
            save_student(args.out, state, run_metadata(args, trainer, record))
        now = time.monotonic()
        record |= {"rollout_s": rolled - tick, "train_s": trained - rolled, "eval_s": now - trained}
        history_log.append(record)
        with (args.out / "dagger_log.jsonl").open("w" if iteration == 0 else "a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")
        _report(
            iteration,
            args.dagger_iters,
            stats,
            record,
            results,
            improved,
            now - begin,
            show_aux=eff_aux_weight > 0.0,
        )

    rlpd_summary: dict[str, Any] | None = None
    if rlpd_buffer is not None and args.save_rlpd_dataset is not None:
        rlpd_summary = rlpd_buffer.save(
            args.save_rlpd_dataset,
            metadata={
                "teacher": str(args.teacher),
                "out": str(args.out),
                "history_len": args.history,
                "dagger_iters": args.dagger_iters,
                "betas": list(args.betas),
                "rlpd_min_iter": args.rlpd_min_iter,
                "rlpd_max_transitions": args.rlpd_max_transitions,
            },
        )
        print(
            f"RLPD dataset: {rlpd_summary['path']} ({rlpd_summary['num_transitions']:,} transitions, "
            f"{rlpd_summary['num_episodes']:,} episodes, mean_rew={rlpd_summary['mean_reward']:.4f}, "
            f"strata={rlpd_summary['strata_transitions']})",
            flush=True,
        )

    return {
        "best_score": best if args.eval_standalone else None,
        "history": history_log,
        "out": str(args.out),
        "rlpd_dataset": rlpd_summary,
    }


def _report(
    iteration: int,
    total: int,
    stats: CollectStats,
    record: Mapping[str, Any],
    results: Sequence[StandaloneResult],
    improved: bool,
    elapsed: float,
    *,
    show_aux: bool = False,
) -> None:
    done = iteration + 1
    remaining = elapsed / done * (total - done)
    own = "-" if stats.label_rmse is None else f"{stats.label_rmse:.3f}"
    aux_str = f" | aux {record['aux_loss']:.3f}, contact {record['contact_acc']:.1%}" if show_aux else ""
    print(
        f"[{done}/{total}] beta {stats.beta:.2f} | student vs teacher {own}, after fit {record['fit_rmse']:.3f}{aux_str} | "
        f"target off by {1e3 * stats.target_rmse:.1f} mrad, {stats.saturated_frac:.1%} saturated | {stats.episodes} episodes of "
        f"{stats.mean_episode_steps:.0f} steps, {stats.completed_frac:.0%} complete (first frame {stats.first_frame_completed_frac:.0%}, "
        f"mid clip {stats.mid_clip_completed_frac:.0%}), {stats.spin_rad_s:+.2f} rad/s | "
        f"{elapsed:.0f} s, at least {remaining:.0f} s left",
        flush=True,
    )
    for result in results:
        axis_str = f", ||mean(a)|| {result.mean_axis_norm:.2f}" if result.mean_axis_norm is not None else ""
        ret_str = f", ret {result.return_frac:.1%}" if result.return_frac != 0.0 else ""
        print(
            f"    alone from {result.start}: {result.steps}/{result.horizon} steps ({result.end}), net {result.net_rev:+.2f} rev, "
            f"path {result.path_rev:.2f} rev{axis_str}, torque {result.mean_torque_norm:.1%}{ret_str}",
            flush=True,
        )
    if results:
        print(f"    score {record['score']:.3f}{' (best, saved)' if improved else ''}", flush=True)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    summary = train(args)
    print(f"Student: {summary['out']}", flush=True)
    return summary


if __name__ == "__main__":
    main()
